import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from torchvision import models
import torch
import numpy as np

# Import your dataset class
from src.Datasets.spqr_classification_set import SpqrClassificationSet
from src.local_paths import ANNOTATIONS_FILE, IMG_DIR

def get_augmentation_transforms_list():
    """
    Extrapolates the list of augmentation transforms using the default values
    (see raytuner.py)
    Returns a LIST of transforms (not composed).
    """
    # Default values extracted from raytuner.py
    p_flip = 0.5
    deg = 15
    transl = 0.1
    aff_s_min, aff_s_max = 0.9, 1.1
    j_bri, j_con, j_sat, j_hue = 0.3, 0.3, 0.3, 0.1
    p_blur = 0.2
    crop_min, crop_max = 0.8, 1.0

    return [
        transforms.RandomHorizontalFlip(p=p_flip),
        transforms.RandomAffine(
            degrees=deg,
            translate=(transl, transl),
            scale=(aff_s_min, aff_s_max)
        ),
        transforms.ColorJitter(
            brightness=j_bri,
            contrast=j_con,
            saturation=j_sat,
            hue=j_hue
        ),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=p_blur),
        transforms.RandomResizedCrop(224, scale=(crop_min, crop_max)),
    ]

def combine_transforms_logic(base_transform, aug_transforms_list):
    """
    Replicates the logic from RayTuner.combine_transforms:
    Inserts augmentation transforms into the base list BEFORE ToTensor.
    """
    transform_list = []

    # Extract transforms from the base composition
    if hasattr(base_transform, 'transforms'):
        transform_list.extend(base_transform.transforms)
    elif isinstance(base_transform, transforms.Compose):
        transform_list.extend(base_transform.transforms)
    else:
        transform_list.append(base_transform)

    # Find where ToTensor is
    totensor_index = -1
    for i, t in enumerate(transform_list):
        if isinstance(t, transforms.ToTensor):
            totensor_index = i
            break

    # Insert augmentations
    if totensor_index >= 0:
        transform_list[totensor_index:totensor_index] = aug_transforms_list
    else:
        transform_list = aug_transforms_list + transform_list

    return transforms.Compose(transform_list)

def normalize_for_display(img_data):
    """
    Helper to normalize tensor data (C, H, W) -> (H, W, C) [0, 1] for matplotlib.
    """
    if isinstance(img_data, torch.Tensor):
        img_data = img_data.permute(1, 2, 0).numpy()

    # Min-max normalization
    img_data = img_data - img_data.min()
    return img_data / (img_data.max() - img_data.min())

def main():
    # 2. INSTANTIATE DATASET
    dataset = SpqrClassificationSet(
        annotations_file=ANNOTATIONS_FILE,
        img_dir=IMG_DIR,
        transform=None # No transform initially to get raw images
    )

    # 3. POLL 4 IMAGES
    indices = [0, 1, 2, 3]
    raw_samples = [dataset[i][0] for i in indices]

    # 4. DEFINE TRANSFORMS
    # A. Augmentation List
    aug_list = get_augmentation_transforms_list()
    # Augmentation Only Transform (add ToTensor for visualization)
    aug_transform_viz = transforms.Compose(aug_list + [transforms.ToTensor()])

    # B. AlexNet Default Transform
    alexnet_transform = models.AlexNet_Weights.DEFAULT.transforms()

    # C. Combined ("Sum") Transform
    # Logic: AlexNet defaults with Augmentation injected before ToTensor
    combined_transform = combine_transforms_logic(alexnet_transform, aug_list)

    # 5. GENERATE 4x4 GRID
    fig, axs = plt.subplots(4, 4, figsize=(16, 16))
    plt.subplots_adjust(wspace=0.1, hspace=0.2)

    cols = ["Original", "Data Augmentation", "AlexNet Default", "Combined (Sum)"]

    for i, raw_img in enumerate(raw_samples):
        # -- Column 1: Original --
        axs[i, 0].imshow(raw_img)
        axs[i, 0].axis('off')

        # -- Column 2: Data Augmentation --
        aug_tensor = aug_transform_viz(raw_img)
        axs[i, 1].imshow(normalize_for_display(aug_tensor))
        axs[i, 1].axis('off')

        # -- Column 3: AlexNet Transforms --
        alex_tensor = alexnet_transform(raw_img)
        axs[i, 2].imshow(normalize_for_display(alex_tensor))
        axs[i, 2].axis('off')

        # -- Column 4: Combined ("Sum") Transforms --
        # See raytuner.py
        combined_tensor = combined_transform(raw_img)
        axs[i, 3].imshow(normalize_for_display(combined_tensor))
        axs[i, 3].axis('off')

    # Add headers
    for ax, col in zip(axs[0], cols):
        ax.set_title(col, fontsize=12, fontweight='bold')

    print("Displaying 4x4 grid...")
    plt.savefig("Image-Grid-Alexnet")
    plt.show()

if __name__ == "__main__":
    main()
