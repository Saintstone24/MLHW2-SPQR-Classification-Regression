import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np

# Import Dataset
from src.Datasets.spqr_regression_dataset import SpqrRegressionSet
from src.local_paths import ANNOTATIONS_FILE, IMG_DIR


def compute_stats():
    print(f"Computing statistics for dataset at: {IMG_DIR}")

    # Use ToTensor only - we need raw [0,1] float values to compute stats
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    # Initialize Dataset
    dataset = SpqrRegressionSet(
        annotations_file=ANNOTATIONS_FILE,
        img_dir=IMG_DIR,
        transform=transform,
        scale=False,
        simplify=False
    )

    # Create Loader
    # Batch size can be large for stats computation
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=8,
        collate_fn=dataset.get_collate_fn()
    )

    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_samples = 0

    print(f"Processing {len(dataset)} images...")

    for i, (images, _, _) in enumerate(loader):
        # images shape: (Batch, 3, H, W)
        batch_samples = images.size(0)

        # Flatten H and W dimensions: (Batch, 3, H*W)
        images = images.view(batch_samples, 3, -1)

        # Compute sum of means and sum of stds for this batch
        # Note: This is an approximation (averaging batch means).
        # For exact std, we'd need two passes, but this is standard practice for large datasets.
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)

        total_samples += batch_samples

        if (i+1) % 10 == 0:
            print(f"Processed batch {i+1}...")

    # Finalize
    mean /= total_samples
    std /= total_samples

    print("\n" + "="*40)
    print("DATASET STATISTICS")
    print("="*40)
    print(f"Mean: {mean.tolist()}")
    print(f"Std:  {std.tolist()}")
    print("="*40)

    # Format for copy-paste
    print("\nCopy-paste format:")
    print(f"mean={mean.tolist()},")
    print(f"std={std.tolist()}")

if __name__ == "__main__":
    compute_stats()
