import os
import pandas as pd
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class SpqrRegressionSet(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, scale=True, simplify=False, output_size=(224, 224)):
        """
        A regression dataset for SPQR that handles grouping by image and class.

        Args:
            annotations_file (str): Path to CSV containing bounding box annotations.
            img_dir (str): Directory containing the images.
            transform (callable, optional): Transform to be applied on a sample.
            scale (bool): If True, explicitly upscales 'lower' resolution images by 2x.
                          If False, explicitly downscales 'upper' resolution images by 0.5x.
            simplify (bool): If True, excludes samples with > 1 object of the same class.
            output_size (tuple): Deprecated in favor of relative scaling logic.
        """
        self.img_dir = img_dir
        self.transform = transform
        self.scale = scale
        self.simplify = simplify

        # 1. Load and parse CSV
        df = pd.read_csv(annotations_file)

        # Calculate Centers: (xmin + xmax) / 2, (ymin + ymax) / 2
        df['cx'] = (df['xmin'] + df['xmax']) / 2.0
        df['cy'] = (df['ymin'] + df['ymax']) / 2.0

        # 2. Setup Classes (Sorted for consistency)
        self.classes = sorted(df['class'].unique().tolist())
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.idx_to_class = {i: cls_name for i, cls_name in enumerate(self.classes)}

        # 3. Group by (filename, class)
        # This creates a structure where we have all centers for a specific image+class pair
        grouped = df.groupby(['filename', 'class'])

        self.samples = []
        for (filename, class_name), group in grouped:
            centers = group[['cx', 'cy']].values.tolist()

            # Simplify Logic: Skip if multiple objects exist and simplify is True
            if self.simplify and len(centers) > 1:
                continue

            self.samples.append({
                'filename': filename,
                'class_name': class_name,
                'class_idx': self.class_to_idx[class_name],
                'centers': centers
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        filename = sample['filename']
        centers = np.array(sample['centers'], dtype=np.float32)

        # 1. Load Image
        img_path = os.path.join(self.img_dir, filename)
        image = Image.open(img_path).convert('RGB')

        # 2. Logic: Resolution Handling
        if self.scale:
            # Case A: High Resolution Mode (scale=True)
            # "Upper" images are kept as is (High Res).
            # "Lower" images are Upscaled x2 to match High Res.
            if "lower" in filename:
                w, h = image.size
                image = image.resize((w * 2, h * 2), resample=Image.BILINEAR)
                centers = centers * 2.0
        else:
            # Case B: Low Resolution Mode (scale=False)
            # "Lower" images are kept as is (Low Res).
            # "Upper" images (those NOT containing "lower") are Downscaled x0.5 to match Low Res.
            if "lower" not in filename:
                w, h = image.size
                image = image.resize((w // 2, h // 2), resample=Image.BILINEAR)
                centers = centers * 0.5

        # 3. Apply Transforms (ToTensor, Normalize, etc.)
        if self.transform:
            image = self.transform(image)

        # Return: Image, Class Index, Center Coordinates
        # Note: centers is variable length, so we return it as a tensor
        return image, sample['class_idx'], torch.tensor(centers)

    def get_collate_fn(self):
        """
        Returns a collate function to handle variable number of centers.
        """
        def collate_fn(batch):
            images = torch.stack([b[0] for b in batch], 0)
            class_indices = torch.tensor([b[1] for b in batch])
            targets = [b[2] for b in batch] # List of tensors (variable length)
            return images, class_indices, targets
        return collate_fn
