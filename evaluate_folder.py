"""
Evaluate a folder of satellite images and save predictions as TIFF masks 
plus side-by-side PNG visualizations.

Usage:
    conda run -n torch python evaluate_folder.py --image_dir /path/to/images --output_dir /path/to/output
"""
import argparse
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from tqdm import tqdm
from unet import UNet


def get_mask_cmap():
    """Return a class-to-color map for mask visualization."""
    return ListedColormap([
        '#000000',  # 0: background / unknown
        '#006400',  # 1: Greenery
        '#FFD700',  # 2: Sand
        '#00008B',  # 3: Water
        '#808080',  # 4: Cement / Infrastructure
    ])


def to_rgb(image_np):
    """Convert a multispectral tensor in CHW format to a displayable RGB image."""
    if image_np.shape[0] >= 4:
        rgb = np.stack([image_np[3], image_np[2], image_np[1]], axis=-1)
    else:
        channels = [image_np[i] for i in range(min(3, image_np.shape[0]))]
        while len(channels) < 3:
            channels.append(channels[-1])
        rgb = np.stack(channels[:3], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def predict_without_channel_0(logits: torch.Tensor) -> torch.Tensor:
    """Drop the background channel before the final class selection."""
    if logits.size(1) <= 1:
        return torch.argmax(logits, dim=1)
    return torch.argmax(logits[:, 1:, ...], dim=1) + 1


class ImageFolderDataset(Dataset):
    """Load all TIFF images from a folder."""
    def __init__(self, image_dir: str):
        self.image_dir = Path(image_dir)
        self.image_paths = sorted(self.image_dir.glob('*_Img.tif'))
        if not self.image_paths:
            # Also try without suffix pattern
            self.image_paths = sorted(self.image_dir.glob('*.tif'))
        
        if not self.image_paths:
            raise ValueError(f"No TIFF images found in {image_dir}")
        
        print(f"Found {len(self.image_paths)} images in {image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        with rasterio.open(img_path) as src:
            image_np = src.read().astype(np.float32)
            profile = src.profile
            # Normalize Sentinel imagery (typically scaled by 10000)
            image_np = np.clip(image_np / 10000.0, 0.0, 1.0)
        
        image = torch.from_numpy(image_np)
        return {
            'image': image,
            'name': img_path.stem.replace('_Img', ''),
            'path': str(img_path),
            'profile': profile
        }


def save_mask_tiff(output_path: Path, mask: np.ndarray, profile: dict):
    """Save predicted mask as TIFF file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    out_profile = profile.copy()
    out_profile.update({
        'count': 1,
        'dtype': 'uint8'
    })
    
    mask_uint8 = mask.astype(np.uint8)
    with rasterio.open(output_path, 'w', **out_profile) as dst:
        dst.write(mask_uint8, 1)


def save_comparison_png(output_path: Path, image_np: np.ndarray, pred_np: np.ndarray, sample_name: str):
    """Save original image and predicted mask side-by-side as PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_cmap = get_mask_cmap()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Original image
    axes[0].imshow(to_rgb(image_np))
    axes[0].set_title(f'{sample_name} (Original)')
    axes[0].axis('off')
    
    # Predicted mask
    axes[1].imshow(pred_np, cmap=mask_cmap, vmin=0, vmax=4, interpolation='nearest')
    axes[1].set_title('Predicted Mask')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate folder of satellite images")
    parser.add_argument('--image_dir', type=str, required=True, help='Path to folder containing images')
    parser.add_argument('--output_dir', type=str, default='evaluation_output', help='Output directory for results')
    parser.add_argument('--model_path', type=str, default='experiments/unet_sce_plateau_16/best_model.pth',
                        help='Path to trained model checkpoint')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--in_channels', type=int, default=12, help='Number of input channels')
    parser.add_argument('--num_classes', type=int, default=5, help='Number of output classes')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    masks_dir = output_dir / 'masks'
    pngs_dir = output_dir / 'visualizations'
    
    print(f"Using device: {device}")
    print(f"Loading model from {args.model_path}...")
    
    model = UNet(in_channels=args.in_channels, num_classes=args.num_classes).to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    print("Model loaded!")
    
    # Load dataset
    print(f"Loading images from {args.image_dir}...")
    dataset = ImageFolderDataset(args.image_dir)

    # Custom collate to stack image tensors and keep metadata as lists
    def collate_fn(batch):
        images = torch.stack([b['image'] for b in batch], dim=0)
        names = [b['name'] for b in batch]
        paths = [b['path'] for b in batch]
        profiles = [b['profile'] for b in batch]
        return {
            'image': images,
            'name': names,
            'path': paths,
            'profile': profiles,
        }

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)
    
    # Evaluate
    print("\nProcessing images...")
    with torch.no_grad():
        for batch in tqdm(loader):
            images = batch['image'].to(device)
            names = batch['name']
            paths = batch['path']
            profiles = batch['profile']
            
            # Forward pass
            logits = model(images)
            preds = predict_without_channel_0(logits)
            
            # Save results for each image in batch
            for i, sample_name in enumerate(names):
                pred_mask = preds[i].detach().cpu().numpy()
                img_np = images[i].detach().cpu().numpy()
                
                # Save mask as TIFF
                mask_path = masks_dir / f"{sample_name}_Mask.tif"
                save_mask_tiff(mask_path, pred_mask, profiles[i])
                
                # Save side-by-side PNG
                png_path = pngs_dir / f"{sample_name}_comparison.png"
                save_comparison_png(png_path, img_np, pred_mask, sample_name)
    
    print(f"\n✓ Masks saved to: {masks_dir}")
    print(f"✓ Visualizations saved to: {pngs_dir}")
    print(f"✓ Total processed: {len(dataset)} images")


if __name__ == '__main__':
    main()
