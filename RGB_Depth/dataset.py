"""
dataset.py
==========
PyTorch Dataset for RGBD semantic segmentation.
Handles 4-channel (RGB + Depth) input with augmentation.
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import random


class RGBDSegmentationDataset(Dataset):
    """
    RGBD Semantic Segmentation Dataset.

    Each sample has:
        - rgbd: (4, H, W) tensor — RGB (0-1) + normalized depth
        - mask: (H, W) long tensor — class indices (0 to num_classes-1)
    """

    def __init__(self, data_dir, split="train", img_size=512, augment=True, num_classes=6):
        self.data_dir = os.path.join(data_dir, split)
        self.img_size = img_size
        self.augment = augment and (split == "train")
        self.num_classes = num_classes

        # Find all RGBD samples
        self.rgbd_files = sorted(glob.glob(
            os.path.join(self.data_dir, "rgbd", "*.npy")
        ))
        self.mask_dir = os.path.join(self.data_dir, "masks")

        if len(self.rgbd_files) == 0:
            raise FileNotFoundError(f"No RGBD files found in {self.data_dir}/rgbd/")

        print(f"  [{split}] Loaded {len(self.rgbd_files)} samples")

    def __len__(self):
        return len(self.rgbd_files)

    def __getitem__(self, idx):
        # Load RGBD (H, W, 4) float32
        rgbd = np.load(self.rgbd_files[idx]).astype(np.float32)

        # Load mask
        name = os.path.splitext(os.path.basename(self.rgbd_files[idx]))[0]
        mask_path = os.path.join(self.mask_dir, f"{name}.png")

        if os.path.exists(mask_path):
            mask = np.array(Image.open(mask_path)).astype(np.int64)
        else:
            # No mask — return zeros (for inference)
            mask = np.zeros((rgbd.shape[0], rgbd.shape[1]), dtype=np.int64)

        # Clamp mask values
        mask = np.clip(mask, 0, self.num_classes - 1)

        # Convert to tensors
        rgbd_tensor = torch.from_numpy(rgbd).permute(2, 0, 1)  # (4, H, W)
        mask_tensor = torch.from_numpy(mask).long()  # (H, W)

        # Augmentation
        if self.augment:
            rgbd_tensor, mask_tensor = self._augment(rgbd_tensor, mask_tensor)

        return rgbd_tensor, mask_tensor

    def _augment(self, rgbd, mask):
        """Apply random augmentations to both image and mask."""
        # Random horizontal flip
        if random.random() > 0.5:
            rgbd = TF.hflip(rgbd)
            mask = TF.hflip(mask.unsqueeze(0)).squeeze(0)

        # Random rotation (-15 to +15 degrees)
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            rgbd = TF.rotate(rgbd, angle, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask.unsqueeze(0), angle, interpolation=TF.InterpolationMode.NEAREST).squeeze(0)

        # Color jitter (only on RGB channels, not depth)
        if random.random() > 0.5:
            rgb = rgbd[:3]
            rgb = TF.adjust_brightness(rgb, random.uniform(0.8, 1.2))
            rgb = TF.adjust_contrast(rgb, random.uniform(0.8, 1.2))
            rgb = TF.adjust_saturation(rgb, random.uniform(0.8, 1.2))
            rgbd = torch.cat([rgb, rgbd[3:]], dim=0)

        # Random crop
        if random.random() > 0.5:
            crop_size = int(self.img_size * random.uniform(0.7, 1.0))
            i, j, h, w = torch.randint(0, self.img_size - crop_size + 1, (4,)).tolist()
            h, w = crop_size, crop_size
            rgbd = TF.resized_crop(rgbd, i, j, h, w, [self.img_size, self.img_size])
            mask = TF.resized_crop(
                mask.unsqueeze(0).float(), i, j, h, w,
                [self.img_size, self.img_size],
                interpolation=TF.InterpolationMode.NEAREST
            ).squeeze(0).long()

        return rgbd, mask

    def get_class_weights(self):
        """Compute inverse-frequency class weights for loss balancing."""
        print("  Computing class weights...")
        counts = np.zeros(self.num_classes, dtype=np.float64)

        for i in range(min(len(self), 50)):  # sample max 50 for speed
            _, mask = self[i]
            for c in range(self.num_classes):
                counts[c] += (mask == c).sum().item()

        total = counts.sum()
        weights = total / (self.num_classes * counts + 1e-6)
        weights = weights / weights.sum() * self.num_classes  # normalize

        print(f"  Class weights: {weights.round(3)}")
        return torch.FloatTensor(weights)
