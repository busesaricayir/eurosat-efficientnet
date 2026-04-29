import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless rendering for servers without a display


def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def get_device() -> torch.device:
    """Return GPU if available, else CPU. Prints which device is used."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    return device


def save_checkpoint(model, optimizer, epoch, val_acc, path: str):
    """Save model checkpoint with metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":     epoch,
        "val_acc":   val_acc,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, path)
    print(f"  Checkpoint saved → {path}  (val_acc={val_acc:.4f})")


def load_checkpoint(model, optimizer, path: str, device: torch.device):
    """Load a saved checkpoint into model and optimizer."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch   = checkpoint["epoch"]
    val_acc = checkpoint["val_acc"]
    print(f"Loaded checkpoint from epoch {epoch}  (val_acc={val_acc:.4f})")
    return epoch, val_acc


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path: str):
    """
    Plot and save loss & accuracy curves side by side.
    Mirrors the figures shown in the CMIS-2025 paper.
    """
    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Loss ---
    axes[0].plot(epochs, train_losses, label="Train Loss", linewidth=2)
    axes[0].plot(epochs, val_losses,   label="Val Loss",   linewidth=2, linestyle="--")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # --- Accuracy ---
    axes[1].plot(epochs, train_accs, label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, val_accs,   label="Val Accuracy",   linewidth=2, linestyle="--")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curves saved → {save_path}")


def plot_confusion_matrix(cm, class_names: list, save_path: str):
    """
    Plot and save a normalized confusion matrix.
    Mirrors Figure 7 in the CMIS-2025 paper.
    """
    import seaborn as sns

    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("Confusion Matrix (Normalized)", fontsize=14, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label",      fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved → {save_path}")
