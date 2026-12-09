"""Generic PyTorch training and evaluation loops."""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, device: torch.device) -> tuple[float, float]:
    """Run one pass over ``loader`` updating the weights; return (mean loss, accuracy)."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


@dataclass
class EvalResult:
    loss: float
    accuracy: float
    y_true: np.ndarray
    y_pred: np.ndarray
    probabilities: np.ndarray


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> EvalResult:
    """Return loss, accuracy and per-sample predictions for ``loader``."""
    model.eval()
    total_loss, labels_all, probs_all = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        probs_all.append(torch.softmax(logits, dim=1).cpu())
        labels_all.append(labels.cpu())

    probabilities = torch.cat(probs_all).numpy()
    y_true = torch.cat(labels_all).numpy()
    y_pred = probabilities.argmax(axis=1)
    return EvalResult(
        loss=total_loss / len(y_true),
        accuracy=float((y_pred == y_true).mean()),
        y_true=y_true,
        y_pred=y_pred,
        probabilities=probabilities,
    )


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)
    best_epoch: int = 0


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
        criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device,
        epochs: int, patience: int,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None) -> History:
    """Train for up to ``epochs`` epochs with early stopping on validation loss.

    The weights from the epoch with the lowest validation loss are restored at
    the end, so the returned model is the one selected using the validation set
    only (the test set plays no part in model selection).
    """
    history = History()
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val = evaluate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()
        elapsed = time.perf_counter() - start

        if not (math.isfinite(train_loss) and math.isfinite(val.loss)):
            raise RuntimeError(f"Training diverged at epoch {epoch} (loss is NaN/inf); "
                               "try a lower learning rate.")

        history.train_loss.append(train_loss)
        history.train_acc.append(train_acc)
        history.val_loss.append(val.loss)
        history.val_acc.append(val.accuracy)
        history.epoch_time.append(elapsed)

        improved = val.loss < best_val_loss
        if improved:
            best_val_loss = val.loss
            best_state = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch:3d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val.loss:.4f} acc {val.accuracy:.4f} | {elapsed:5.1f}s"
              f"{'  *best*' if improved else ''}")

        if epochs_without_improvement >= patience:
            print(f"Early stopping: no validation-loss improvement for {patience} epochs.")
            break

    model.load_state_dict(best_state)
    return history
