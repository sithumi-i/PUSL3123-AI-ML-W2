"""Classification metrics and the figures used in the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src.engine import History


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    """Accuracy plus macro- and weighted-averaged precision/recall/F1.

    Macro averages weight every class equally, so they expose poor performance
    on minority classes (e.g. "disgust") that overall accuracy hides. Weighted
    averages reflect performance on the class mix actually present in the data.
    """
    labels = list(range(len(classes)))
    metrics = {"accuracy": accuracy_score(y_true, y_pred)}
    for average in ("macro", "weighted"):
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=average, zero_division=0
        )
        metrics.update({f"{average}_precision": p, f"{average}_recall": r, f"{average}_f1": f1})
    return {k: float(v) for k, v in metrics.items()}


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> pd.DataFrame:
    report = classification_report(
        y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    return pd.DataFrame(report).T.round(4)


def top_confusions(cm: np.ndarray, classes: list[str], k: int = 8) -> pd.DataFrame:
    """Most frequent off-diagonal (true -> predicted) errors, with rate relative to the true class."""
    rows = []
    for t in range(len(classes)):
        for p in range(len(classes)):
            if t != p and cm[t, p] > 0:
                rows.append({
                    "true": classes[t],
                    "predicted": classes[p],
                    "count": int(cm[t, p]),
                    "pct_of_true_class": round(100 * cm[t, p] / cm[t].sum(), 2),
                })
    table = pd.DataFrame(rows, columns=["true", "predicted", "count", "pct_of_true_class"])
    return table.sort_values("count", ascending=False).head(k).reset_index(drop=True)


def plot_class_distribution(distribution: pd.DataFrame, path: Path) -> None:
    count_cols = [c for c in distribution.columns if c.endswith("_count")]
    plot_df = distribution[count_cols].rename(columns=lambda c: c.replace("_count", ""))
    ax = plot_df.plot(kind="bar", figsize=(10, 5), width=0.8)
    ax.set_title("FER2013 class distribution per partition")
    ax.set_xlabel("Expression class")
    ax.set_ylabel("Number of images")
    ax.tick_params(axis="x", rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_sample_images(images: torch.Tensor, labels: torch.Tensor, classes: list[str],
                       path: Path, per_class: int = 6, seed: int = 0) -> None:
    """Grid of raw example images, one row per class."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 1.3, len(classes) * 1.4))
    for row, name in enumerate(classes):
        class_idx = np.flatnonzero(labels.numpy() == row)
        chosen = rng.choice(class_idx, size=min(per_class, len(class_idx)), replace=False)
        for col in range(per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(chosen):
                ax.imshow(images[chosen[col], 0].numpy(), cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(name, loc="left", fontsize=9)
    plt.suptitle("Example training images per class")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_training_curves(history: History, path: Path) -> None:
    epochs = np.arange(1, len(history.train_loss) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(epochs, history.train_loss, "o-", ms=3, label="Training")
    ax_loss.plot(epochs, history.val_loss, "o-", ms=3, label="Validation")
    ax_loss.set_title("Cross-entropy loss")
    ax_loss.set_ylabel("Loss")

    ax_acc.plot(epochs, history.train_acc, "o-", ms=3, label="Training")
    ax_acc.plot(epochs, history.val_acc, "o-", ms=3, label="Validation")
    ax_acc.set_title("Classification accuracy")
    ax_acc.set_ylabel("Accuracy")

    for ax in (ax_loss, ax_acc):
        ax.axvline(history.best_epoch, color="grey", ls="--", lw=1,
                   label=f"Selected epoch ({history.best_epoch})")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], path: Path,
                          normalize: bool, title: str) -> None:
    """Confusion matrix; when ``normalize`` each row sums to 1 (i.e. diagonal = per-class recall)."""
    data = cm / cm.sum(axis=1, keepdims=True) if normalize else cm
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(data, annot=True, fmt=".2f" if normalize else "d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, cbar=True, square=True)
    plt.title(title)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def build_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
