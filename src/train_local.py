"""Run a shared-notebook experiment locally, without its UI cells."""

import argparse
import ast
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--variant", choices=("extended", "crop"), default="extended")
    parser.add_argument("--wandb-mode", choices=("online", "offline"), default="offline")
    parser.add_argument("--wandb-entity")
    args = parser.parse_args()
    src = Path(__file__).resolve().parent
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "process.pid").write_text(str(os.getpid()) + "\n")
    os.chdir(src)
    os.environ.setdefault("WANDB_DATA_DIR", str(output / "wandb-data"))
    os.environ.setdefault("WANDB_CACHE_DIR", str(output / "wandb-cache"))
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))

    import torch
    from experiments import run_experiment, comparison_table

    if not torch.backends.mps.is_available() and not torch.cuda.is_available():
        raise RuntimeError("No GPU available; refusing to start a full CPU training run.")
    print("Device:", "cuda" if torch.cuda.is_available() else "mps", flush=True)
    print("Output:", output, "| W&B:", args.wandb_mode, flush=True)
    print("Variant:", args.variant, flush=True)

    # Execute only the notebook's original definitions/imports/constants, before
    # its optional detection/setup/UI section. No alternate preprocessing logic.
    notebook = json.loads((src / "project.ipynb").read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if c["cell_type"] == "code" and "def build_datasets(" in "".join(c["source"]))
    nodes = ast.parse(source).body
    stop = next(i for i, node in enumerate(nodes)
                if isinstance(node, ast.If) and "EXPERIMENT" in ast.unparse(node.test))
    definitions = ast.Module(body=nodes[:stop], type_ignores=[])
    namespace = {"__name__": "__main__"}
    exec(compile(definitions, str(src / "project.ipynb"), "exec"), namespace)
    if args.variant == "crop":
        import shutil
        from hand_crop import HandDetector, compute_boxes as detect_boxes
        from PIL import Image

        # Fail before starting a pool if MediaPipe or its model cannot initialize.
        detector = HandDetector()
        try:
            sample = next(namespace["TRAIN_DIR"].glob("A/*.jpg"))
            with Image.open(sample) as image:
                detector.detect_box(image)
            print("MediaPipe preflight passed; preparing hand crops on CPU.", flush=True)
        finally:
            detector.close()

        def backup_cache(path):
            shutil.copy2(path, output / "hand_boxes.json")
            print("Hand cache saved locally.", flush=True)

        def compute_boxes(paths, cache_path):
            return detect_boxes(paths, cache_path, num_workers=2, save_every=2000,
                                on_save=backup_cache)

        namespace["compute_boxes"] = compute_boxes
    train_tf, eval_tf = namespace["build_transforms"](img_size=160)
    loaders, classes = namespace["build_loaders"](
        train_tf, eval_tf, batch_size=128, seed=42,
        augmentation=False, extraData=args.variant == "extended",
        crop_hands=args.variant == "crop", crop_margin=0.25)
    assert len(classes) == 24
    print("Split sizes:", {k: len(v.dataset) for k, v in loaders.items()}, flush=True)
    result = run_experiment(args.variant, loaders, classes, output, epochs=10,
                            wandb_entity=args.wandb_entity, wandb_mode=args.wandb_mode)
    comparison_table(output)
    print("FINISHED", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
