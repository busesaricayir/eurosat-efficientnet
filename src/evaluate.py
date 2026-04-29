"""
evaluate.py — Evaluate a trained EfficientNet-B0 checkpoint on the EuroSAT test set.

Usage:
    python src/evaluate.py --checkpoint checkpoints/best_model.pth --data_dir data/eurosat
"""

import argparse
import os

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

from dataset import get_dataloaders
from model   import build_model, get_optimizer
from utils   import get_device, load_checkpoint, plot_confusion_matrix, set_seed


@torch.no_grad()
def predict(model, loader, device):
    """Run inference and return all true labels and predictions."""
    model.eval()
    all_labels, all_preds = [], []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


def evaluate(args):
    set_seed(args.seed)
    device = get_device()

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\nLoading dataset...")
    dataloaders, dataset_sizes, class_names = get_dataloaders(
        data_dir    = args.data_dir,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        seed        = args.seed,
    )
    print(f"  Test samples: {dataset_sizes['test']}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\nLoading model checkpoint...")
    model     = build_model(num_classes=len(class_names)).to(device)
    optimizer = get_optimizer(model)  # needed for load_checkpoint signature
    load_checkpoint(model, optimizer, args.checkpoint, device)

    # ── Inference ─────────────────────────────────────────────────────────────
    print("\nRunning inference on test set...")
    y_true, y_pred = predict(model, dataloaders["test"], device)

    # ── Metrics ───────────────────────────────────────────────────────────────
    overall_acc = 100.0 * accuracy_score(y_true, y_pred)
    macro_f1    = f1_score(y_true, y_pred, average="macro")

    print("\n" + "="*60)
    print(f"  Overall Accuracy : {overall_acc:.2f}%")
    print(f"  Macro-avg F1     : {macro_f1:.4f}")
    print("="*60)

    # Per-class report (matches Table 1 in the paper)
    print("\nPer-Class Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(
        cm, class_names,
        save_path=os.path.join(args.results_dir, "confusion_matrix.png")
    )

    # ── Save numeric results ───────────────────────────────────────────────────
    results_txt = os.path.join(args.results_dir, "test_results.txt")
    os.makedirs(args.results_dir, exist_ok=True)
    with open(results_txt, "w") as f:
        f.write(f"Overall Accuracy : {overall_acc:.2f}%\n")
        f.write(f"Macro-avg F1     : {macro_f1:.4f}\n\n")
        f.write(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    print(f"\nResults saved → {results_txt}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate EfficientNet-B0 on EuroSAT test set")
    parser.add_argument("--checkpoint",  type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--data_dir",    type=str, default="data/eurosat")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--batch_size",  type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed",        type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
