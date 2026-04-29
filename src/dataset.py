import os
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake"
]

# ImageNet mean & std — used because we start from ImageNet pretrained weights
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(split: str) -> transforms.Compose:
    """
    Return augmentation pipeline for train / val / test.
    EuroSAT images are 64x64; we resize to 224 to match EfficientNet-B0 expected input.
    Training set gets light augmentation to prevent overfitting.
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def get_dataloaders(
    data_dir: str,
    batch_size: int = 64,
    num_workers: int = 4,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    """
    Load EuroSAT from data_dir using ImageFolder, then split into
    train / val / test with the given ratios (default 70/15/15).

    torchvision.datasets.EuroSAT downloads to data_dir/eurosat automatically
    if not already present; this function expects the extracted folder structure:
        data_dir/
            AnnualCrop/  Forest/  ...

    Returns:
        dataloaders : dict with keys 'train', 'val', 'test'
        dataset_sizes : dict with sample counts per split
        class_names : list of class label strings
    """
    import torch

    # We apply transforms per split, but random_split operates on indices.
    # Load the full dataset with no-augmentation transform first for splitting,
    # then wrap each subset with the correct transform via a thin Subset wrapper.
    full_dataset = datasets.ImageFolder(root=data_dir)
    class_names  = full_dataset.classes

    total        = len(full_dataset)
    n_train      = int(total * train_ratio)
    n_val        = int(total * val_ratio)
    n_test       = total - n_train - n_val

    generator    = torch.Generator().manual_seed(seed)
    train_subset, val_subset, test_subset = random_split(
        full_dataset, [n_train, n_val, n_test], generator=generator
    )

    # Wrap subsets so each gets the right transform
    train_ds = TransformSubset(train_subset, get_transforms("train"))
    val_ds   = TransformSubset(val_subset,   get_transforms("val"))
    test_ds  = TransformSubset(test_subset,  get_transforms("test"))

    dataloaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True),
        "val":   DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True),
        "test":  DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True),
    }
    dataset_sizes = {"train": n_train, "val": n_val, "test": n_test}

    return dataloaders, dataset_sizes, class_names


class TransformSubset:
    """Wraps a Subset and applies a given transform, overriding the parent dataset's transform."""

    def __init__(self, subset, transform):
        self.subset    = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        # subset returns PIL image because parent dataset has no transform set
        if self.transform:
            img = self.transform(img)
        return img, label
