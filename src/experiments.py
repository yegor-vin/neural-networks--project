"""Comparable ResNet-18 experiments used by project.ipynb."""

import gc
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.models import ResNet18_Weights, resnet18
from tqdm.auto import tqdm
import wandb


def run_experiment(name, loaders, classes, output_dir, *, epochs=10,
                   seed=42, wandb_project="asl-generalisation", wandb_entity=None,
                   wandb_mode="online"):
    """Select on Pugeault A-B; test once on ASL and Pugeault C-E."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    for loader in loaders.values():
        if not len(loader.dataset):
            raise ValueError(f"{name}: empty dataset")
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"resnet18_{name}.pt"
    result_path = output_dir / f"resnet18_{name}.json"
    if checkpoint.exists() or result_path.exists():
        raise FileExistsError(f"Existing {name} results in {output_dir}; choose a new run directory")
    config = dict(variant=name, architecture="resnet18", weights="IMAGENET1K_V1",
                  epochs=epochs, seed=seed, lr=0.0001, weight_decay=0.01,
                  batch_size=loaders["train"].batch_size, image_size=160,
                  checkpoint_selection="valid_pug_accuracy", classes=list(classes),
                  augmentation=(name == "aug"), crop_hands=(name == "crop"),
                  extra_data=(name == "extended"),
                  split_sizes={k: len(v.dataset) for k, v in loaders.items()})
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0)
    criterion = nn.CrossEntropyLoss()

    def run_epoch(loader, train=False):
        model.train(train)
        loss_sum, total, correct = 0.0, 0, 0
        targets, predictions = [], []
        with torch.set_grad_enabled(train):
            for xb, yb in tqdm(loader, leave=False):
                xb, yb = xb.to(device), yb.to(device)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                if train:
                    loss.backward()
                    optimizer.step()
                pred = logits.argmax(1)
                loss_sum += loss.item() * len(yb)
                total += len(yb)
                correct += (pred == yb).sum().item()
                targets.extend(yb.detach().cpu().tolist())
                predictions.extend(pred.detach().cpu().tolist())
        return dict(loss=loss_sum / total, accuracy=correct / total,
                    macro_f1=f1_score(targets, predictions, labels=list(range(len(classes))),
                                      average="macro", zero_division=0), n=total)

    history, best_accuracy, best_epoch = [], -1.0, None
    with wandb.init(project=wandb_project, entity=wandb_entity, name=f"resnet18_{name}",
                    config=config, mode=wandb_mode, dir=str(output_dir)) as run:
        for epoch in range(1, epochs + 1):
            row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"])
            for split in ("train", "valid", "valid_pug"):
                metrics = run_epoch(loaders[split], train=(split == "train"))
                row.update({f"{split}/{k}": v for k, v in metrics.items()})
            if row["valid_pug/accuracy"] > best_accuracy:
                best_accuracy, best_epoch = row["valid_pug/accuracy"], epoch
                torch.save(model.state_dict(), checkpoint)
            scheduler.step()
            history.append(row)
            pd.DataFrame(history).to_csv(output_dir / f"resnet18_{name}_history.csv", index=False)
            run.log(row, step=epoch)
            if wandb_mode != "disabled":
                backup = wandb.Artifact(f"resnet18_{name}_epoch", type="model",
                                        metadata={"epoch": epoch, "best_epoch": best_epoch})
                backup.add_file(str(checkpoint))
                backup.add_file(str(output_dir / f"resnet18_{name}_history.csv"))
                logged = run.log_artifact(backup)
                if wandb_mode == "online":
                    logged.wait()
                    print("Checkpoint a história zálohované vo W&B.")
                else:
                    print("Checkpoint a história uložené lokálne pre W&B sync.")
            print(f"{name} epoch {epoch}/{epochs}: train={row['train/accuracy']:.4f}, "
                  f"valid={row['valid/accuracy']:.4f}, Pugeault A-B={row['valid_pug/accuracy']:.4f}")
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        result = dict(variant=name, best_epoch=best_epoch,
                      best_valid_pug_accuracy=best_accuracy, checkpoint=checkpoint.name,
                      wandb_url=run.url, config=config)
        for split in ("valid", "valid_pug", "test", "test_pug"):
            metrics = run_epoch(loaders[split])
            result.update({f"{split}_{k}": v for k, v in metrics.items()})
        run.summary.update({k: v for k, v in result.items() if k != "config"})
        result_path.write_text(json.dumps(result, indent=2))
        if wandb_mode != "disabled":
            artifact = wandb.Artifact(f"resnet18_{name}", type="model", metadata=config)
            artifact.add_file(str(checkpoint))
            artifact.add_file(str(result_path))
            logged = run.log_artifact(artifact)
            if wandb_mode == "online":
                logged.wait()
    del model, optimizer, scheduler
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def comparison_table(output_dir):
    rows = [json.loads(p.read_text()) for p in sorted(Path(output_dir).glob("resnet18_*.json"))]
    if not rows:
        raise ValueError("No completed experiments found")
    columns = ["variant", "best_epoch", "valid_accuracy", "valid_pug_accuracy",
               "test_accuracy", "test_macro_f1", "test_n", "test_pug_accuracy",
               "test_pug_macro_f1", "test_pug_n", "wandb_url"]
    table = pd.DataFrame(rows)[columns]
    if "base" in set(table.variant):
        baseline = table.loc[table.variant == "base", "test_pug_accuracy"].iloc[0]
        table["pug_gain_pp"] = 100 * (table.test_pug_accuracy - baseline)
    table.to_csv(Path(output_dir) / "comparison.csv", index=False)
    return table
