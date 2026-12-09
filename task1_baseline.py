"""Task 1: FER2013 data pipeline and baseline CNN.

Steps
-----
1. Extract/load the provided FER2013 train and test folders and examine the class distribution.
2. Split the official training set into stratified train/validation partitions
   (the official test set is held out until the final evaluation).
3. Preprocess: greyscale, 48x48 resize, conversion to tensors, standardisation.
4. Train the baseline CNN with cross-entropy loss and Adam, using early stopping on
   validation loss for model selection.
5. Evaluate on the validation and test sets (accuracy, precision, recall, F1),
   and save training curves, confusion matrices and the most common errors.

Example
-------
    python task1_baseline.py --zip-dir "C:/path/to/W2 Dataset-20261115"
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import OUTPUT_DIR, SEED
from src.data import extract_dataset, prepare_data
from src.engine import evaluate, fit, set_seed
from src.evaluation import (build_confusion_matrix, compute_metrics, per_class_report,
                            plot_class_distribution, plot_confusion_matrix, plot_sample_images,
                            plot_training_curves, top_confusions)
from src.model import BaselineCNN, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the Task 1 baseline CNN on FER2013.")
    parser.add_argument("--zip-dir", type=Path, default=None,
                        help="Folder containing train.zip and test.zip (only needed for the first run).")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "task1_baseline")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum number of epochs.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--patience", type=int, default=6,
                        help="Early-stopping patience (epochs without validation-loss improvement).")
    parser.add_argument("--val-fraction", type=float, default=0.15,
                        help="Fraction of the official training set held out for validation.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("--epochs, --batch-size and --patience must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    if args.zip_dir is not None and not args.zip_dir.is_dir():
        parser.error(f"--zip-dir {args.zip_dir} is not a directory")
    return args


def evaluate_and_report(name: str, model: nn.Module, loader: DataLoader, criterion: nn.Module,
                        device: torch.device, classes: list[str], out_dir: Path) -> dict:
    """Compute metrics for one partition and save its report, confusion matrices and top errors."""
    result = evaluate(model, loader, criterion, device)
    metrics = compute_metrics(result.y_true, result.y_pred, classes)
    metrics["loss"] = result.loss

    report = per_class_report(result.y_true, result.y_pred, classes)
    report.to_csv(out_dir / f"{name}_classification_report.csv")

    cm = build_confusion_matrix(result.y_true, result.y_pred, len(classes))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / f"{name}_confusion_matrix.csv")
    plot_confusion_matrix(cm, classes, out_dir / f"{name}_confusion_matrix.png", normalize=False,
                          title=f"Baseline CNN - {name} confusion matrix (counts)")
    plot_confusion_matrix(cm, classes, out_dir / f"{name}_confusion_matrix_normalised.png",
                          normalize=True,
                          title=f"Baseline CNN - {name} confusion matrix (row-normalised)")

    confusions = top_confusions(cm, classes)
    confusions.to_csv(out_dir / f"{name}_top_confusions.csv", index=False)

    print(f"\n=== {name.upper()} SET ===")
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    print(report.to_string())
    print("\nMost frequent misclassifications:")
    print(confusions.to_string(index=False))
    return metrics


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.zip_dir is not None:
        extract_dataset(args.zip_dir)
    data = prepare_data(val_fraction=args.val_fraction, seed=args.seed)
    classes = data.classes

    print(f"\nClasses: {classes}")
    print(f"Partition sizes: train={len(data.train)}, val={len(data.val)}, test={len(data.test)}")
    print(f"Training-partition pixel mean={data.mean:.4f}, std={data.std:.4f}")
    print("\nClass distribution:\n" + data.distribution.to_string())
    imbalance = data.distribution["train_count"].max() / data.distribution["train_count"].min()
    print(f"Largest/smallest class ratio in training partition: {imbalance:.1f}x")

    data.distribution.to_csv(out_dir / "class_distribution.csv")
    plot_class_distribution(data.distribution, out_dir / "class_distribution.png")
    plot_sample_images(data.train.images, data.train.labels, classes, out_dir / "sample_images.png")
    # Saved so Task 2 experiments can verify they use exactly the same validation set.
    np.savez(out_dir / "split_indices.npz", train=data.train_indices, val=data.val_indices)

    loader_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(data.train, batch_size=args.batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(data.val, batch_size=256, shuffle=False)
    test_loader = DataLoader(data.test, batch_size=256, shuffle=False)

    model = BaselineCNN(num_classes=len(classes)).to(device)
    print(f"\n{model}\nTrainable parameters: {count_parameters(model):,}")

    # Cross-entropy is the standard loss for single-label multi-class problems.
    # Adam (lr=1e-3) adapts per-parameter step sizes and converges reliably on a
    # network without batch norm, without needing lr tuning.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("\nTraining...")
    start = time.perf_counter()
    history = fit(model, train_loader, val_loader, criterion, optimizer, device,
                  epochs=args.epochs, patience=args.patience)
    train_minutes = (time.perf_counter() - start) / 60
    print(f"Training finished in {train_minutes:.1f} min; best epoch = {history.best_epoch}")

    pd.DataFrame({k: v for k, v in asdict(history).items() if isinstance(v, list)},
                 index=pd.RangeIndex(1, len(history.train_loss) + 1, name="epoch")
                 ).to_csv(out_dir / "training_history.csv")
    plot_training_curves(history, out_dir / "training_curves.png")

    torch.save({
        "model_state": model.state_dict(),
        "model_kwargs": {"num_classes": len(classes)},
        "classes": classes,
        "mean": data.mean,
        "std": data.std,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }, out_dir / "baseline_cnn.pt")

    val_metrics = evaluate_and_report("val", model, val_loader, criterion, device, classes, out_dir)
    test_metrics = evaluate_and_report("test", model, test_loader, criterion, device, classes, out_dir)

    summary = {
        "best_epoch": history.best_epoch,
        "epochs_run": len(history.train_loss),
        "training_minutes": round(train_minutes, 2),
        "trainable_parameters": count_parameters(model),
        "train_acc_at_best_epoch": history.train_acc[history.best_epoch - 1],
        "val": val_metrics,
        "test": test_metrics,
        "hyperparameters": {
            "optimizer": "Adam", "lr": args.lr, "batch_size": args.batch_size,
            "max_epochs": args.epochs, "patience": args.patience,
            "val_fraction": args.val_fraction, "seed": args.seed, "loss": "CrossEntropyLoss",
        },
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAll outputs written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
