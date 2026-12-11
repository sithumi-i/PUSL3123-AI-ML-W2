"""Task 2: controlled ablations for improving the FER2013 baseline CNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from src.config import SEED
from src.data import prepare_data
from src.engine import evaluate, fit, set_seed
from src.evaluation import (
    build_confusion_matrix,
    compute_metrics,
    per_class_report,
    plot_confusion_matrix,
    plot_training_curves,
)
from src.model import BaselineCNN, count_parameters


PROJECT_ROOT = Path(__file__).resolve().parent
TASK1_OUTPUT = PROJECT_ROOT / "outputs" / "task1_baseline"
EXPERIMENT_OUTPUT = PROJECT_ROOT / "outputs" / "task2_experiments"
FINAL_OUTPUT = PROJECT_ROOT / "outputs" / "final_model"


EXPERIMENTS = (
    "baseline",
    "augmentation",
    "weight_decay_1e4",
    "weight_decay_1e3",
    "dropout_25",
    "dropout_50",
    "batch_norm",
    "lr_5e4",
    "class_weights",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one controlled Task 2 FER2013 experiment."
    )
    parser.add_argument(
        "--experiment",
        choices=EXPERIMENTS,
        default="baseline",
        help="One controlled experiment; defaults to the baseline configuration.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Maximum number of epochs. Baseline default: 40.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size. Baseline default: 64.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Adam learning rate. The lr_5e4 experiment overrides this to 5e-4.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=6,
        help="Early-stopping patience. Baseline default: 6.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Validation fraction. Baseline default: 0.15.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--zip-dir",
        type=Path,
        default=None,
        help="Folder containing train.zip and test.zip for first-run extraction.",
    )
    parser.add_argument(
        "--finalize-from",
        type=Path,
        default=None,
        help=(
            "Only after validation selection, evaluate this experiment checkpoint "
            "once on the test set and copy it to outputs/final_model/."
        ),
    )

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


def verify_split(data_train_indices: np.ndarray, data_val_indices: np.ndarray) -> None:
    split_file = TASK1_OUTPUT / "split_indices.npz"
    if not split_file.is_file():
        raise FileNotFoundError(
            f"Missing baseline split file: {split_file}. "
            "Task 2 requires outputs/task1_baseline/split_indices.npz."
        )

    saved = np.load(split_file)
    train_saved = saved["train"]
    val_saved = saved["val"]
    if not np.array_equal(data_train_indices, train_saved):
        raise RuntimeError("Task 2 train indices differ from the baseline split.")
    if not np.array_equal(data_val_indices, val_saved):
        raise RuntimeError("Task 2 validation indices differ from the baseline split.")


def build_augmentation(experiment: str) -> v2.Transform | None:
    if experiment != "augmentation":
        return None
    return v2.Compose([
        v2.RandomRotation(degrees=10),
        v2.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    ])


def build_model(experiment: str, num_classes: int) -> BaselineCNN:
    dropout = 0.0
    batch_norm = False

    if experiment == "dropout_25":
        dropout = 0.25
    elif experiment == "dropout_50":
        dropout = 0.50
    elif experiment == "batch_norm":
        batch_norm = True

    return BaselineCNN(
        num_classes=num_classes,
        channels=(32, 64, 128),
        fc_units=256,
        dropout=dropout,
        batch_norm=batch_norm,
    )


def build_criterion(experiment: str, train_labels: torch.Tensor,
                    num_classes: int, device: torch.device) -> nn.Module:
    if experiment != "class_weights":
        return nn.CrossEntropyLoss()

    counts = torch.bincount(train_labels, minlength=num_classes).float()
    weights = counts.sum() / (counts * num_classes)
    weights = weights / weights.mean()
    return nn.CrossEntropyLoss(weight=weights.to(device))


def experiment_settings(experiment: str, args: argparse.Namespace) -> dict:
    lr = args.lr
    weight_decay = 0.0

    if experiment == "lr_5e4":
        lr = 5e-4
    elif experiment == "weight_decay_1e4":
        weight_decay = 1e-4
    elif experiment == "weight_decay_1e3":
        weight_decay = 1e-3

    dropout = 0.25 if experiment == "dropout_25" else 0.50 if experiment == "dropout_50" else 0.0
    batch_norm = experiment == "batch_norm"
    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "batch_norm": batch_norm,
        "augmentation": experiment == "augmentation",
        "class_weighted_loss": experiment == "class_weights",
    }


def save_validation_outputs(
    experiment: str,
    history,
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    classes: list[str],
    out_dir: Path,
) -> dict:
    val_result = evaluate(model, val_loader, criterion, device)
    metrics = compute_metrics(val_result.y_true, val_result.y_pred, classes)
    metrics["loss"] = val_result.loss

    report = per_class_report(val_result.y_true, val_result.y_pred, classes)
    report.to_csv(out_dir / "val_classification_report.csv")

    cm = build_confusion_matrix(val_result.y_true, val_result.y_pred, len(classes))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(
        out_dir / "val_confusion_matrix.csv"
    )
    plot_confusion_matrix(
        cm,
        classes,
        out_dir / "val_confusion_matrix_normalised.png",
        normalize=True,
        title=f"Task 2 - {experiment} validation confusion matrix",
    )

    pd.DataFrame(
        {
            "train_loss": history.train_loss,
            "train_acc": history.train_acc,
            "val_loss": history.val_loss,
            "val_acc": history.val_acc,
            "epoch_time": history.epoch_time,
        },
        index=pd.RangeIndex(1, len(history.train_loss) + 1, name="epoch"),
    ).to_csv(out_dir / "training_history.csv")
    plot_training_curves(history, out_dir / "training_curves.png")

    return metrics


def update_comparison(experiment: str, val_metrics: dict,
                      settings: dict, history, params: int) -> None:
    comparison_file = EXPERIMENT_OUTPUT / "comparison.csv"
    row = {
        "experiment": experiment,
        "best_epoch": history.best_epoch,
        "epochs_run": len(history.train_loss),
        "trainable_parameters": params,
        "accuracy": val_metrics["accuracy"],
        "macro_precision": val_metrics["macro_precision"],
        "macro_recall": val_metrics["macro_recall"],
        "macro_f1": val_metrics["macro_f1"],
        "val_loss": val_metrics["loss"],
        **settings,
    }

    if comparison_file.is_file():
        table = pd.read_csv(comparison_file)
        table = table[table["experiment"] != experiment]
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    else:
        table = pd.DataFrame([row])
    table = table.sort_values("macro_f1", ascending=False)
    table.to_csv(comparison_file, index=False)


def plot_comparison() -> None:
    comparison_file = EXPERIMENT_OUTPUT / "comparison.csv"
    if not comparison_file.is_file():
        return
    table = pd.read_csv(comparison_file)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    table.sort_values("macro_f1").plot(
        x="experiment", y="macro_f1", kind="barh", ax=axes[0], legend=False
    )
    axes[0].set_title("Validation macro F1")
    axes[0].set_xlabel("Macro F1")
    table.sort_values("accuracy").plot(
        x="experiment", y="accuracy", kind="barh", ax=axes[1], legend=False
    )
    axes[1].set_title("Validation accuracy")
    axes[1].set_xlabel("Accuracy")
    plt.tight_layout()
    fig.savefig(EXPERIMENT_OUTPUT / "comparison.png", dpi=150)
    plt.close(fig)


def finalize_test_checkpoint(checkpoint_path: Path) -> None:
    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Selected experiment checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from src.data import extract_dataset

    if args.zip_dir is not None:
        extract_dataset(args.zip_dir)
    data = prepare_data(val_fraction=args.val_fraction, seed=args.seed)
    verify_split(data.train_indices, data.val_indices)

    test_loader = DataLoader(data.test, batch_size=256, shuffle=False)
    model = BaselineCNN(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    test_result = evaluate(model, test_loader, criterion, device)
    test_metrics = compute_metrics(test_result.y_true, test_result.y_pred, data.classes)
    test_metrics["loss"] = test_result.loss

    report = per_class_report(test_result.y_true, test_result.y_pred, data.classes)
    cm = build_confusion_matrix(test_result.y_true, test_result.y_pred, len(data.classes))

    FINAL_OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = FINAL_OUTPUT / checkpoint_path.name
    torch.save({
        "model_state": ckpt["model_state"],
        "model_kwargs": ckpt["model_kwargs"],
        "classes": ckpt["classes"],
        "mean": ckpt["mean"],
        "std": ckpt["std"],
    }, destination)

    report.to_csv(FINAL_OUTPUT / "test_classification_report.csv")
    pd.DataFrame(cm, index=data.classes, columns=data.classes).to_csv(
        FINAL_OUTPUT / "test_confusion_matrix.csv"
    )
    plot_confusion_matrix(
        cm,
        data.classes,
        FINAL_OUTPUT / "test_confusion_matrix_normalised.png",
        normalize=True,
        title="Final selected Task 2 model - test confusion matrix",
    )
    (FINAL_OUTPUT / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2)
    )
    print(json.dumps(test_metrics, indent=2))
    print(f"Final checkpoint written to {destination}")


def main() -> None:
    args = parse_args()
    if args.finalize_from is not None:
        finalize_test_checkpoint(args.finalize_from)
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.zip_dir is not None:
        from src.data import extract_dataset

        extract_dataset(args.zip_dir)

    augmentation = build_augmentation(args.experiment)
    data = prepare_data(
        val_fraction=args.val_fraction,
        seed=args.seed,
        train_augmentation=augmentation,
    )
    verify_split(data.train_indices, data.val_indices)

    train_loader = DataLoader(
        data.train,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(data.val, batch_size=256, shuffle=False)

    model = build_model(args.experiment, len(data.classes)).to(device)
    criterion = build_criterion(
        args.experiment, data.train.labels, len(data.classes), device
    )
    settings = experiment_settings(args.experiment, args)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )

    print(f"\nExperiment: {args.experiment}")
    print(f"Classes: {data.classes}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    history = fit(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs=args.epochs,
        patience=args.patience,
    )

    out_dir = EXPERIMENT_OUTPUT / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    val_metrics = save_validation_outputs(
        args.experiment,
        history,
        model,
        val_loader,
        criterion,
        device,
        data.classes,
        out_dir,
    )

    model_kwargs = {
        "num_classes": len(data.classes),
        "channels": (32, 64, 128),
        "fc_units": 256,
        "dropout": settings["dropout"],
        "batch_norm": settings["batch_norm"],
    }
    checkpoint_path = out_dir / f"{args.experiment}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "model_kwargs": model_kwargs,
        "classes": data.classes,
        "mean": data.mean,
        "std": data.std,
    }, checkpoint_path)

    summary = {
        "experiment": args.experiment,
        "best_epoch": history.best_epoch,
        "epochs_run": len(history.train_loss),
        "trainable_parameters": count_parameters(model),
        "val": val_metrics,
        "hyperparameters": {
            "optimizer": "Adam",
            "lr": settings["lr"],
            "weight_decay": settings["weight_decay"],
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "patience": args.patience,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "dropout": settings["dropout"],
            "batch_norm": settings["batch_norm"],
            "augmentation": settings["augmentation"],
            "class_weighted_loss": settings["class_weighted_loss"],
            "loss": "CrossEntropyLoss",
        },
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    update_comparison(
        args.experiment,
        val_metrics,
        settings,
        history,
        count_parameters(model),
    )
    plot_comparison()

    print(f"\nExperiment outputs written to {out_dir}")
    print(json.dumps(val_metrics, indent=2))


if __name__ == "__main__":
    main()
