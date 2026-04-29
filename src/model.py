import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights

NUM_CLASSES = 10


def build_model(num_classes: int = NUM_CLASSES, freeze_backbone: bool = False) -> nn.Module:
    """
    Load EfficientNet-B0 with ImageNet pretrained weights and replace the
    final classification head with a new Linear layer for num_classes outputs.

    Architecture overview (from the paper):
    - 7 MBConv stages with Squeeze-and-Excitation (SE) optimization
    - Depth-wise separable convolutions for computational efficiency
    - Global Average Pooling → Dropout → Linear(num_classes)

    Args:
        num_classes:      Number of output classes (10 for EuroSAT).
        freeze_backbone:  If True, freeze all layers except the classifier head.
                          Useful for a quick first-pass fine-tune.

    Returns:
        model: nn.Module ready for training.
    """
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the default 1000-class head with a 10-class head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    return model


def get_optimizer(model: nn.Module, lr: float = 1e-4, weight_decay: float = 1e-5):
    """Adam optimizer — applied only to parameters that require gradients."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def get_scheduler(optimizer, num_epochs: int):
    """CosineAnnealingLR: smoothly decays lr to near-zero over training."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)


if __name__ == "__main__":
    model = build_model()
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:     {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(model.classifier)
