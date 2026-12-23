import os
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

class SpqrClassificationSet(torch.utils.data.Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.bboxes = self.img_labels[['xmin','ymin','xmax','ymax']].astype(int).values
        self.img_labels = self.img_labels[['filename', 'class']]
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform
        self.classes = self.img_labels.iloc[:, 1].unique().tolist()
        # Keep consistent class ordering
        # I'm scared to add this now i do not want to mess up the original order
        # self.classes = sorted(self.img_labels.iloc[:, 1].unique().tolist()) # Suggest sorting for consistency
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.idx_to_class = {idx: cls_name for idx, cls_name in enumerate(self.classes)}
        # Convert string labels (e.g., 'ball') to integer indices (e.g., 0)
        self.targets = [self.class_to_idx[x] for x in self.img_labels['class']]

    def decode_class(self, idx):
        return self.idx_to_class.get(idx, f"Unknown class index: {idx}")

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        # Get the image
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = Image.open(img_path).convert('RGB')

        # Crop it to bounding box size
        xmin, ymin, xmax, ymax = self.bboxes[idx]
        image = image.crop((xmin, ymin, xmax, ymax))

        # Get the label and send
        label_str = self.img_labels.iloc[idx,1]
        label = self.class_to_idx[label_str]  # Convert string to integer
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label


def test_dataset():
    from src.local_paths import ANNOTATIONS_FILE, IMG_DIR
    # Create dataset (adjust paths as needed)
    dataset = SpqrClassificationSet(

        annotations_file=ANNOTATIONS_FILE,
        img_dir=IMG_DIR,
        transform=transforms.Compose([
            transforms.Resize((224, 224)),  # Optional: resize for consistency
            transforms.ToTensor(),           # Converts PIL Image to tensor
            # See https://docs.pytorch.org/vision/main/auto_examples/transforms/plot_transforms_getting_started.html
            ##ransforms.Normalize([0.485, 0.456, 0.406],
                                 ##[0.229, 0.224, 0.225])
        ])
    )

    print(f"Dataset size: {len(dataset)}")

    # Get first sample
    image, label = dataset[0]
    print(f"Label: {label}")
    print(f"Image type: {type(image)}")
    print(f"Image shape: {image.shape if isinstance(image, torch.Tensor) else image.size}")

    # Visualize some images
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for i, ax in enumerate(axes.flat):
        if i >= len(dataset):
            break

        img, lbl = dataset[i]

        # Convert tensor back to PIL for display
        if isinstance(img, torch.Tensor):
            # Neems denormalization if it was used
            img = transforms.ToPILImage()(img)

        ax.imshow(img)
        ax.set_title(f"Label: {lbl}\nSize: {img.size}")
        ax.axis('off')

    plt.tight_layout()
    plt.show()

    # Test DataLoader (batches)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)

    for batch_idx, (images, labels) in enumerate(dataloader):
        print(f"\nBatch {batch_idx}:")
        print(f"  Images shape: {images.shape}")  # Should be [batch_size, channels, height, width]
        print(f"  Labels: {labels}")

        if batch_idx >= 2:  # Just check first 3 batches
            break

if __name__ == "__main__":
    test_dataset()
