# ASL Fingerspelling Classifier

Course project for *Introduction to Neural Networks* (FIIT, zneus-2026, [assignment 2 – classification](https://github.com/fiit-ba/zneus-2026/blob/main/project/2_classification.md)).

A ResNet-18 classifies static American Sign Language letters (24 classes: A–Y without J and Z, which need motion) from a single image. The project measures how well the model generalises from the ASL Alphabet dataset to the unseen people and backgrounds of the Pugeault dataset, tests which preprocessing choices close that gap, uses Grad-CAM to show where the models look, and includes a live webcam demo.

## Results

Checkpoints are chosen on Pugeault persons A–B; the final test is on Pugeault persons C–E (39,329 images), which the models never see during training or checkpoint selection.

| Model | What changes vs. `base` | Pugeault C–E accuracy |
|---|---|---|
| `base` | original ASL Alphabet images | 10.0 % |
| `crop` | hand cropped with MediaPipe | 12.6 % |
| `aug` | strong data augmentation | 16.4 % |
| `extended` | + synthetic ASL images | 18.5 % |
| **combined** (best) | crop + augmentation + synthetic data | **49.4 %** |

The four single-change models are verified runs from `eval_results/comparison/comparison.csv`. In-distribution validation accuracy is above 99 % for every model, and the official ASL test set (24 images) is 100 %. Live webcam tests with the combined model reached 78.4 % and 79.7 % (74 trials each, in `eval_results/`). Identical training runs differ by about ±3 percentage points, so smaller differences are noise.

## Repository layout

```
├── src/
│   ├── project.ipynb      # main notebook: data, experiments, best model, Grad-CAM
│   ├── experiments.py     # run_experiment() / comparison_table() for the ablation models
│   ├── hand_crop.py       # MediaPipe hand detection, box cache, HandCropDataset
│   ├── grad_cam.py        # Grad-CAM, model comparison plots, hand-energy metric
│   ├── live_demo.py       # webcam demo and live evaluation
│   ├── prepare_data.py    # downloads the datasets into data/
│   ├── train_local.py     # runs one experiment from the command line
│   └── resnet18_best.pt   # trained combined (best) model
├── hand_landmarker.task   # MediaPipe hand-landmark model
├── data/                  # datasets (not in git, created by prepare_data.py)
├── eval_results/          # live-demo results, experiment results, comparison table
└── pyproject.toml, uv.lock
```

## Setup

Requires Python 3.12–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # CPU build; also uses the Apple Silicon GPU (MPS)
uv sync --no-group cpu --group cu130     # NVIDIA GPU, CUDA 13.0
uv sync --no-group cpu --group cu126     # NVIDIA GPU, CUDA 12.6 (older drivers)
```

Training is logged to Weights & Biases, so log in once with `uv run wandb login`.

### Data

```bash
uv run python src/prepare_data.py               # ASL Alphabet (train + test) and Pugeault RGB
uv run python src/prepare_data.py --extra-data  # also the synthetic ASL dataset (for extended / combined)
```

This creates the expected layout under `data/`:

| Path | Dataset | Used for |
|---|---|---|
| `data/asl_alphabet_train/` | ASL Alphabet, 3,000 images per letter | training and in-distribution validation (80/20 split) |
| `data/asl_alphabet_test/` | ASL Alphabet official test set | in-distribution test (24 images after filtering) |
| `data/Train_Alphabet/` | Synthetic ASL Alphabet | extra training data (`extended`, `combined`) |
| `data/pugeault/dataset5/A–E/` | Pugeault & Bowden, RGB only | out-of-distribution: A–B for checkpoint selection, C–E for the final test |
| `data/hand_boxes.json` | hand-box cache | created on the first `crop` / `combined` run |

ASL datasets are downloaded through `kagglehub`; the Pugeault archive (several GB) is downloaded from the University of Surrey and only its colour images are extracted.

## Running the notebook

Open `src/project.ipynb` (Jupyter, VS Code or PyCharm, from the repository root or from `src/`). **Each run of the notebook trains one model**, selected in the first code cell:

```python
EXPERIMENT = "base"          # base | aug | extended | crop | combined
PREPARE_CROP_ONLY = False    # True: only run hand detection (crop / combined), no training
CACHE_ARTIFACT = ""          # W&B artifact to restore hand_boxes.json from, e.g. "entity/asl-generalisation/asl-hand-boxes:latest"
WANDB_PROJECT = "asl-generalisation"
WANDB_ENTITY = None          # your W&B user or team; None = your default
```

Then *Run All*. Cells that don't belong to the chosen experiment print a "Preskakujem…" (skipping) message.

### What each section does

| Cells | Section | What it does |
|---|---|---|
| 1 | Settings and setup | Chooses the experiment. In Colab it clones the repository and installs packages. |
| 2 | Data preparation | Logs in to W&B and downloads the data needed for the chosen experiment (`prepare_data`). |
| 3 | Datasets and loaders | Defines the transforms (resize to 160 px, ImageNet normalisation, augmentation), the dataset classes, the train/valid split, Pugeault A–B / C–E splits and the optional hand crop. Builds the loaders for the chosen experiment. |
| 4 | Data sources | Prints how many images come from each dataset in every split. |
| 5 | Hand crops | Shows original images next to their MediaPipe hand crops (crop / combined only). |
| 6 | Augmentation preview | Shows several augmented versions of the same images (aug / combined only). |
| 7–13 | Single-change experiments | Trains `base`, `aug`, `crop` or `extended` with `run_experiment()`: fresh ImageNet ResNet-18, AdamW (lr 1e-4, weight decay 0.01), cosine schedule, 10 epochs, batch 128, seed 42. The best epoch is chosen on Pugeault A–B, then the model is tested once on the ASL test set and Pugeault C–E. Results, checkpoints and the comparison table go to `eval_results/experiments/<run id>/` and W&B. |
| 14 | Colab download | Zips the run folder and downloads it (Colab only). |
| 15–17 | Combined (best) model | Trains the model with all changes together (same settings as above), logs it to W&B and saves the best epoch to `src/resnet18_best.pt`. **Overwrites the existing best model.** |
| 18 | Grad-CAM | Heatmaps of where the best model looks on the ASL test set, Pugeault test images and misclassified Pugeault images. |
| 19 | Class comparison | Grad-CAM of one image for the true class and the two most likely wrong classes. |
| 20 | Mean Grad-CAM per class | Average heatmap per letter on validation and Pugeault test data. |
| 21–22 | Grad-CAM of all models | Loads the four experiment checkpoints and shows them next to the best model on the same images, plus their mean heatmaps per class. |
| 23 | Hand energy | For every model, the share of Grad-CAM inside the detected hand box. Compare the `ratio` column (energy ÷ box area): the hand fills most of a crop, so raw energy is naturally higher for cropped models. |

Cells 15–23 run only with `EXPERIMENT = "combined"`. The all-models comparison (cells 21–23) needs the four experiment checkpoints in `eval_results/experiments/`, so run the four single-change experiments first.

### Typical workflows

- **Reproduce the comparison table:** run the notebook four times with `EXPERIMENT = "base"`, `"aug"`, `"crop"` and `"extended"`.
- **Train the best model and create the Grad-CAMs:** run it with `EXPERIMENT = "combined"`.
- **Run time:** about 7–10 minutes per epoch on an Apple Silicon Mac; one model takes about 1.5–3 hours. A sleeping computer pauses training, so keep it awake (`caffeinate -i` on macOS).

### Google Colab

1. Choose a runtime. Hand detection runs on the CPU, training needs a GPU.
2. For `crop` / `combined` on a fresh runtime, first run with a **CPU runtime** and `PREPARE_CROP_ONLY = True`. This detects the hands once and backs up `hand_boxes.json` to W&B as the artifact `asl-hand-boxes`.
3. Switch to a **GPU runtime**, set `PREPARE_CROP_ONLY = False` and `CACHE_ARTIFACT = "<entity>/asl-generalisation/asl-hand-boxes:latest"`, and *Run All*.
4. Colab files are temporary: download the results ZIP (cell 14) and check the W&B backup before disconnecting.

### Command line (without the notebook)

```bash
uv run python src/train_local.py --variant extended --output-dir outputs/extended
uv run python src/train_local.py --variant crop --output-dir outputs/crop --wandb-mode online
```

Runs one experiment (`extended` or `crop`) with exactly the notebook's data code. W&B is offline by default; upload later with `wandb sync`.

## Live demo

Recognises letters from the webcam with the same hand crop as in training:

```bash
uv run python src/live_demo.py                       # uses src/resnet18_best.pt
uv run python src/live_demo.py --camera 1            # another camera
uv run python src/live_demo.py --weights other.pt    # another checkpoint
```

Keys: `q` / `Esc` quit, `m` toggles the mirrored preview. Other options: `--smooth` (frames averaged, default 5), `--threshold` (below this confidence `?` is shown, default 0.5), `--margin` (hand-crop margin, default 0.25), `--no-crop-preview`.

### Live evaluation

```bash
uv run python src/live_demo.py --eval --person alice --shots 3
uv run python src/live_demo.py --summarize eval_results     # combined accuracy over all saved sessions
```

The target letter is shown on screen; the person shows it and you press `Space` to record one trial. After `--shots` trials the target moves to the next letter. Keys in eval mode: `A`–`Z` jump to a letter, `Space` records, `Backspace` undoes the last trial, `Tab` mirrors, `Esc` finishes. Each session is saved as CSV/JSON in `eval_results/` with overall accuracy (95 % Wilson interval), per-letter accuracy and the most common confusions.

## Experiment tracking

All runs are logged to the W&B project `asl-generalisation` (per-epoch metrics, final test metrics, model checkpoints as artifacts). Links to the verified single-change runs are in `eval_results/comparison/comparison.csv`.
