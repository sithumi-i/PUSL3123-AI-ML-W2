# PUSL3123 Assessment 2 - Facial Expression Recognition (FER2013)

## Project structure

```
src/
  config.py       Paths, image size, random seed
  data.py         Dataset extraction, decoding/caching, stratified split, preprocessing
  model.py        BaselineCNN architecture
  engine.py       Training loop, evaluation loop, early stopping
  evaluation.py   Metrics (accuracy/precision/recall/F1), confusion matrices, plots
task1_baseline.py Task 1: data pipeline + baseline CNN training and evaluation
```

## Team conventions

- **Shared code**: all tasks import from `src/`; each task has its own entry script
  (`task1_baseline.py`, `task2_*.py`, `task3_*.py`).
- **Do not change baseline defaults**: `BaselineCNN` defaults, `SEED`, the 0.15 validation
  fraction and the training-set normalisation. Task 2 variations must be added as new
  arguments whose defaults reproduce the baseline, so each ablation changes one thing.
- **Same validation set**: always build data with `prepare_data()` using the default seed;
  `outputs/task1_baseline/split_indices.npz` can be used to confirm the split is identical.
- **Checkpoint format**: save models as a dict with `model_state`, `model_kwargs`, `classes`,
  `mean` and `std` (as in `task1_baseline.py`) so Task 3 can load any model and apply the
  matching preprocessing.
- **Versioned models**: only `outputs/task1_baseline/baseline_cnn.pt` and the final selected
  model in `outputs/final_model/` are committed; other checkpoints are git-ignored.
- **Git workflow**: work on a feature branch per task and merge via pull request.

## Setup

Python 3.10+ is required.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

For an NVIDIA GPU, install the CUDA build of `torch`/`torchvision` instead; the code
uses the GPU automatically when available.

## Task 1 - Data pipeline and baseline CNN

First run (extracts `train.zip` / `test.zip` into `data/` and caches decoded images):

```powershell
python task1_baseline.py --zip-dir "C:\path\to\W2 Dataset-20261115"
```

Subsequent runs reuse `data/` and the cache:

```powershell
python task1_baseline.py
```

Useful options: `--epochs`, `--batch-size`, `--lr`, `--patience`, `--val-fraction`,
`--seed`, `--output-dir` (see `python task1_baseline.py --help`).

### Data partitions

- **Train / validation**: the provided `train` folder (28,709 images) is split 85/15,
  stratified by class, with a fixed seed. Validation is used for early stopping and
  model selection.
- **Test**: the provided `test` folder (7,178 images) is used only for the final evaluation.
- Normalisation mean/std are computed from the training partition only.

### Outputs (`outputs/task1_baseline/`)

| File | Content |
| --- | --- |
| `class_distribution.csv/.png` | Per-class counts and percentages for train/val/test |
| `sample_images.png` | Example images per class |
| `training_history.csv`, `training_curves.png` | Loss and accuracy per epoch (train vs validation) |
| `{val,test}_classification_report.csv` | Per-class precision, recall, F1 |
| `{val,test}_confusion_matrix*.png/.csv` | Confusion matrices (counts and row-normalised) |
| `{val,test}_top_confusions.csv` | Most frequent misclassifications |
| `metrics_summary.json` | Headline metrics and hyperparameters |
| `split_indices.npz` | Train/validation indices (reused for Task 2 comparisons) |
| `baseline_cnn.pt` | Trained weights + class names + normalisation stats |
