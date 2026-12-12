# PUSL3123 Assessment 2 - Facial Expression Recognition (FER2013)

## Project structure

```
src/
  config.py       Paths, image size, random seed
  data.py         Dataset extraction, decoding/caching, stratified split, preprocessing
  model.py        BaselineCNN architecture
  engine.py       Training loop, evaluation loop, early stopping
  evaluation.py   Metrics (accuracy/precision/recall/F1), confusion matrices, plots
task1_baseline.py      Task 1: data pipeline + baseline CNN training and evaluation
task2_improvements.py  Task 2: controlled CNN improvement ablations and model selection
task3_webcam.py        Task 3: real-time OpenCV webcam facial expression recognition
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

## Task 3 - Real-time facial expression recognition (webcam)

Runs live face detection (OpenCV Haar cascade) and real-time facial expression inference
using the selected final model (`outputs/final_model/dropout_25.pt` by default). Each
detected face is cropped from the un-equalised greyscale frame, resized to 48×48, scaled
to `[0, 1]`, and standardised with the training-partition `mean` and `std` stored inside
the checkpoint so inference preprocessing matches training exactly.

### Running the webcam app

```powershell
python task3_webcam.py
```

Useful options:

```powershell
# Compare live against the Task 1 baseline CNN
python task3_webcam.py --checkpoint outputs/task1_baseline/baseline_cnn.pt

# Use a different camera index or disable temporal smoothing
python task3_webcam.py --camera 1 --no-smooth

# Record an annotated MP4 clip and log per-frame confidences to CSV
python task3_webcam.py --record outputs/task3_webcam/recordings/demo.mp4 --log-csv outputs/task3_webcam/predictions.csv

# Test offline on a static image or pre-recorded video (no webcam required)
python task3_webcam.py --image path/to/photo.jpg --save-output outputs/task3_webcam/annotated.png
python task3_webcam.py --video path/to/clip.mp4 --record outputs/task3_webcam/recordings/annotated.mp4 --no-display
```

### Interactive keyboard controls

| Key | Action |
| --- | --- |
| `Q` or `Esc` | Quit cleanly |
| `S` | Toggle per-face EMA temporal smoothing (`EMA` vs raw frame-by-frame probabilities) |
| `P` | Show/hide the 7-class live probability bar panel |
| `I` | Show/hide the 48×48 greyscale CNN input preview inset |
| `M` | Toggle horizontal mirror flip |
| `Space` | Save an annotated PNG snapshot to `outputs/task3_webcam/snapshots/` |
| `R` | Start/stop recording an annotated MP4 clip to `outputs/task3_webcam/recordings/` |

> **Interpretation note:** Predictions represent classifications of visible facial expressions
> learned from FER2013 rather than definitive assessments of a person's internal emotional state.
