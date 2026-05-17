import os
import glob
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
import random
import rasterio
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

class SatelliteSegmentationDataset(Dataset):
    def __init__(self, data_root: str, split: str = 'train', augment: bool = False):
        """
        Args:
            data_root (str): The root directory of the split dataset.
            split (str): 'train', 'val', or 'test'.
            augment (bool): Whether to apply random functional augmentations.
        """
        self.data_root = Path(data_root)
        self.split = split
        self.augment = augment
        
        self.image_dir = self.data_root / split / "images"
        self.mask_dir = self.data_root / split / "masks"
        
        self.image_paths = sorted(glob.glob(str(self.image_dir / "*_Img.tif")))
        if not self.image_paths:
            print(f"Warning: No images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        
        # Determine matching mask path
        img_filename = os.path.basename(img_path)
        mask_filename = img_filename.replace('_Img.tif', '_Mask.tif')
        mask_path = self.mask_dir / mask_filename
        
        # Load image and mask using rasterio natively
        with rasterio.open(img_path) as src:
            image_np = src.read().astype(np.float32) 
            
            # Sentinel imagery is typically scaled by 10000. Normalize to [0, 1] to prevent exploding gradients
            image_np = np.clip(image_np / 10000.0, 0.0, 1.0)
            
        with rasterio.open(mask_path) as src:
            # Read first band for the mask -> [H, W]
            mask_np = src.read(1).astype(np.int64) 
            
        image = torch.from_numpy(image_np)
        mask = torch.from_numpy(mask_np)
        
        # Apply random functional augmentations simultaneously
        if self.augment:
            if random.random() > 0.5:
                image = F.hflip(image)
                mask = F.hflip(mask)
            if random.random() > 0.5:
                image = F.vflip(image)
                mask = F.vflip(mask)

        return image, mask
