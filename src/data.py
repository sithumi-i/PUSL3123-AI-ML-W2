"""FER2013 data pipeline: extraction, loading, partitioning and preprocessing.

Pipeline overview
-----------------
1. The provided ``train.zip`` / ``test.zip`` archives are extracted to ``data/``
   (one sub-folder per expression class).
2. Every JPEG is decoded once to a 1x48x48 greyscale uint8 tensor and cached to
   disk, so later runs skip the slow decoding of ~36k small files.
3. The official training set is split (stratified) into training and validation
   partitions. The official test set is never used for training, model selection
   or normalisation statistics; it is only used for the final evaluation.
4. At load time each image is converted to float32 in [0, 1] and standardised
   with the mean/std of the training partition.
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2

from src.config import CACHE_DIR, DATA_DIR, IMAGE_SIZE, NUM_CHANNELS, SEED

SPLITS = ("train", "test")

# Applied once while building the cache. Grayscale and Resize are no-ops for
# well-formed FER2013 files but guarantee a consistent 1x48x48 shape if any
# image is stored in RGB or at a different resolution.
DECODE_TRANSFORM = v2.Compose([
    v2.Grayscale(num_output_channels=NUM_CHANNELS),
    v2.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
    v2.PILToTensor(),
])


def extract_dataset(zip_dir: Path, data_dir: Path = DATA_DIR) -> None:
    """Extract ``train.zip`` and ``test.zip`` from ``zip_dir`` unless already extracted."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        if (data_dir / split).is_dir():
            continue
        archive = Path(zip_dir) / f"{split}.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"Expected dataset archive not found: {archive}")
        print(f"Extracting {archive} -> {data_dir}")
        # Staging folder prevents an interrupted extraction leaving a partial data/<split>.
        staging = data_dir / f".extracting_{split}"
        shutil.rmtree(staging, ignore_errors=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(staging)
        if not (staging / split).is_dir():
            raise FileNotFoundError(f"{archive} does not contain a top-level '{split}/' folder")
        (staging / split).rename(data_dir / split)
        shutil.rmtree(staging)


def _decode_split(split_dir: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Decode every image in an ImageFolder directory into stacked uint8 tensors."""
    folder = datasets.ImageFolder(split_dir, transform=DECODE_TRANSFORM)
    loader = DataLoader(folder, batch_size=1024, shuffle=False, num_workers=0)
    images, labels = [], []
    for batch_images, batch_labels in loader:
        images.append(batch_images)
        labels.append(batch_labels)
    return torch.cat(images), torch.cat(labels), folder.classes


def load_split(split: str, data_dir: Path = DATA_DIR,
               cache_dir: Path = CACHE_DIR) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Return ``(images[N,1,48,48] uint8, labels[N] int64, class_names)`` for a split."""
    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"{split_dir} does not exist. Run with --zip-dir pointing at the folder "
            "containing train.zip and test.zip to extract the dataset first."
        )

    cache_file = cache_dir / f"{split}_{IMAGE_SIZE}px.pt"
    if cache_file.is_file():
        cached = torch.load(cache_file)
        return cached["images"], cached["labels"], cached["classes"]

    print(f"Decoding images in {split_dir} (one-off, result is cached)...")
    images, labels, classes = _decode_split(split_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_suffix(".tmp")
    torch.save({"images": images, "labels": labels, "classes": classes}, tmp_file)
    tmp_file.replace(cache_file)
    return images, labels, classes


def class_distribution(labels_by_partition: dict[str, torch.Tensor],
                       classes: list[str]) -> pd.DataFrame:
    """Tabulate per-class counts and percentages for each data partition."""
    table = pd.DataFrame(index=classes)
    for name, labels in labels_by_partition.items():
        counts = np.bincount(labels.numpy(), minlength=len(classes))
        table[f"{name}_count"] = counts
        table[f"{name}_pct"] = np.round(100 * counts / counts.sum(), 2)
    table.index.name = "class"
    return table


def stratified_split(labels: torch.Tensor, val_fraction: float,
                     seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into train/validation while preserving class proportions.

    Stratification matters here because FER2013 is heavily imbalanced
    ("disgust" is ~1.5% of the data); a random split could leave the
    validation set with too few minority-class examples to measure recall.
    """
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(
        indices, test_size=val_fraction, stratify=labels.numpy(), random_state=seed
    )
    return np.sort(train_idx), np.sort(val_idx)


def compute_mean_std(images: torch.Tensor) -> tuple[float, float]:
    """Pixel mean/std of uint8 images after scaling to [0, 1]."""
    pixels = images.float().div_(255.0)
    return pixels.mean().item(), pixels.std().item()


def build_transform(mean: float, std: float, augmentation: v2.Transform | None = None) -> v2.Compose:
    """Per-sample preprocessing: optional augmentation, scale to [0, 1], standardise.

    ``augmentation`` is left as a hook for the Task 2 experiments; the baseline
    uses no augmentation.
    """
    steps = [augmentation] if augmentation is not None else []
    steps += [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[mean], std=[std]),
    ]
    return v2.Compose(steps)


class FERTensorDataset(Dataset):
    """In-memory dataset over pre-decoded uint8 image tensors."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, transform: v2.Compose):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(self.images[idx]), self.labels[idx]


@dataclass
class FERData:
    """Everything a training run needs: datasets, class names and normalisation stats."""

    train: FERTensorDataset
    val: FERTensorDataset
    test: FERTensorDataset
    classes: list[str]
    mean: float
    std: float
    distribution: pd.DataFrame
    train_indices: np.ndarray
    val_indices: np.ndarray


def prepare_data(val_fraction: float = 0.15, seed: int = SEED,
                 train_augmentation: v2.Transform | None = None) -> FERData:
    """Load FER2013, create the train/val/test partitions and preprocessing."""
    train_images, train_labels, classes = load_split("train")
    test_images, test_labels, test_classes = load_split("test")
    if classes != test_classes:
        raise ValueError(f"Class folders differ between train {classes} and test {test_classes}")

    train_idx, val_idx = stratified_split(train_labels, val_fraction, seed)

    # Normalisation statistics come from the training partition only so that
    # no information from validation or test images leaks into preprocessing.
    mean, std = compute_mean_std(train_images[train_idx])

    eval_transform = build_transform(mean, std)
    train_transform = build_transform(mean, std, train_augmentation)

    distribution = class_distribution(
        {"train": train_labels[train_idx], "val": train_labels[val_idx], "test": test_labels},
        classes,
    )

    return FERData(
        train=FERTensorDataset(train_images[train_idx], train_labels[train_idx], train_transform),
        val=FERTensorDataset(train_images[val_idx], train_labels[val_idx], eval_transform),
        test=FERTensorDataset(test_images, test_labels, eval_transform),
        classes=classes,
        mean=mean,
        std=std,
        distribution=distribution,
        train_indices=train_idx,
        val_indices=val_idx,
    )
