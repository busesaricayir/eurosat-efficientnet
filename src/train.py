"""
train.py — EfficientNet-B0 training script for EuroSAT classification.

Usage:
    python src/train.py --data_dir data/eurosat --epochs 30 --batch_size 64
"""

import argparse
import os
import time

import torch
import torch.nn as nn

from dataset import get_dataloaders
from model   import build_model, get_optimizer, get_scheduler
from utils   import get_device, plot_training_curves, save_checkpoint, set_seed


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc  = 100.0 * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc  = 100.0 * correct / total
    return epoch_loss, epoch_acc


def train(args):
    set_seed(args.seed)
    device = get_device()

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\nLoading dataset...")
    dataloaders, dataset_sizes, class_names = get_dataloaders(
        data_dir   = args.data_dir,
        batch_size = args.batch_size,
        num_workers= args.num_workers,
        seed       = args.seed,
    )
    print(f"  Train: {dataset_sizes['train']}  Val: {dataset_sizes['val']}  "
          f"Test: {dataset_sizes['test']}  Classes: {len(class_names)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    print("\nBuilding EfficientNet-B0...")
    model     = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_scheduler(optimizer, num_epochs=args.epochs)

    # ── Training loop ─────────────────────────────────────────────────────────
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []
    best_val_acc = 0.0

    print(f"\nStarting training for {args.epochs} epochs...\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, dataloaders["train"],
                                                criterion, optimizer, device)
        val_loss,   val_acc   = validate(model, dataloaders["val"],
                                         criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:02d}/{args.epochs}]  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.2f}%  "
              f"({elapsed:.1f}s)")

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, optimizer, epoch, val_acc,
                path=os.path.join(args.checkpoint_dir, "best_model.pth")
            )

    # Save last checkpoint
    save_checkpoint(
        model, optimizer, args.epochs, val_acc,
        path=os.path.join(args.checkpoint_dir, "last_model.pth")
    )

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        save_path=os.path.join(args.results_dir, "training_curves.png")
    )

    print(f"\nTraining complete. Best Val Acc: {best_val_acc:.2f}%")


def parse_args():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 on EuroSAT")
    parser.add_argument("--data_dir",       type=str,   default="data/eurosat")
    parser.add_argument("--checkpoint_dir", type=str,   default="checkpoints")
    parser.add_argument("--results_dir",    type=str,   default="results")
    parser.add_argument("--epochs",         type=int,   default=30)
    parser.add_argument("--batch_size",     type=int,   default=64)
    parser.add_argument("--lr",             type=float, default=1e-4)
    parser.add_argument("--weight_decay",   type=float, default=1e-5)
    parser.add_argument("--num_workers",    type=int,   default=4)
    parser.add_argument("--seed",           type=int,   default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
