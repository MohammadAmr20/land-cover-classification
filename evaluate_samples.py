"""
Evaluation script for UNet model on prepared samples.
Computes mIoU and generates a full classification report.
"""
import os
import torch
import argparse
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from tqdm import tqdm
from unet import UNet
from metrics import SegmentationMetrics


def predict_without_channel_0(logits):
    """Drop the background channel before the final class selection."""
    if logits.size(1) <= 1:
        return torch.argmax(logits, dim=1)

    return torch.argmax(logits[:, 1:, ...], dim=1) + 1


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


def get_mask_cmap():
    """Return a class-to-color map for mask visualization."""
    return ListedColormap([
        '#000000',  # 0: background / unknown
        '#006400',  # 1: Greenery
        '#FFD700',  # 2: Sand
        '#00008B',  # 3: Water
        '#808080',  # 4: Cement / Infrastructure
    ])


def save_prediction_png(output_path, image_np, mask_np, pred_np, sample_name):
    """Save the input image, ground-truth mask, and predicted mask as a PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_cmap = get_mask_cmap()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(to_rgb(image_np))
    axes[0].set_title(f'{sample_name} Image')
    axes[0].axis('off')

    axes[1].imshow(mask_np, cmap=mask_cmap, vmin=0, vmax=4, interpolation='nearest')
    axes[1].set_title('Ground Truth Mask')
    axes[1].axis('off')

    axes[2].imshow(pred_np, cmap=mask_cmap, vmin=0, vmax=4, interpolation='nearest')
    axes[2].set_title('Predicted Mask')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


class PreparedSamplesDataset(Dataset):
    """
    Dataset loader for samples in samples_prepared folder.
    Expects structure like:
    samples_prepared/
        CairoUniv/
            CairoUniv_Spectral.tif
            CairoUniv_Mask.tif
        IconicTower/
            ...
    """
    def __init__(self, samples_root: str = 'samples_prepared'):
        self.samples_root = Path(samples_root)
        self.samples = []
        
        # Find all sample folders
        for sample_dir in sorted(self.samples_root.iterdir()):
            if not sample_dir.is_dir():
                continue
            
            sample_name = sample_dir.name
            
            # Look for _Spectral.tif and _Mask.tif files
            spectral_files = list(sample_dir.glob(f'*_Spectral.tif'))
            mask_files = list(sample_dir.glob(f'*_Mask.tif'))
            
            if spectral_files and mask_files:
                self.samples.append({
                    'name': sample_name,
                    'image_path': spectral_files[0],
                    'mask_path': mask_files[0]
                })
        
        if not self.samples:
            raise ValueError(f"No samples found in {self.samples_root}")
        
        print(f"Found {len(self.samples)} samples in {self.samples_root}")
        for s in self.samples:
            print(f"  - {s['name']}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        sample_name = sample['name']
        
        # Load image using rasterio
        with rasterio.open(sample['image_path']) as src:
            image_np = src.read().astype(np.float32)
            # Normalize Sentinel imagery (typically scaled by 10000)
            image_np = np.clip(image_np / 10000.0, 0.0, 1.0)
        
        # Load mask using rasterio
        with rasterio.open(sample['mask_path']) as src:
            mask_np = src.read(1).astype(np.int64)
        
        image = torch.from_numpy(image_np)
        mask = torch.from_numpy(mask_np)
        
        return {
            'image': image,
            'mask': mask,
            'name': sample_name
        }


def evaluate_model(model, dataloader, device, num_classes=5, class_names=None, png_dir=None):
    """
    Evaluates the model on the provided dataloader.
    Returns mIoU and classification report.
    """
    if class_names is None:
        class_names = ['Unknown', 'Greenery', 'Sand', 'Water', 'Cement']
    
    model.eval()
    metrics = SegmentationMetrics(num_classes=num_classes, ignore_index=0, class_names=class_names)
    
    print("\nEvaluating model...")
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluation")
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            names = batch['name']
            
            # Forward pass
            logits = model(images)
            preds = predict_without_channel_0(logits)

            if png_dir is not None:
                for i, sample_name in enumerate(names):
                    save_prediction_png(
                        png_dir / f"{sample_name}.png",
                        images[i].detach().cpu().numpy(),
                        masks[i].detach().cpu().numpy(),
                        preds[i].detach().cpu().numpy(),
                        sample_name,
                    )
            
            # Update metrics
            metrics.update(preds, masks)
    
    # Generate report
    report, miou = metrics.get_classification_report()
    
    return report, miou, metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate UNet on prepared samples")
    parser.add_argument('--model_path', type=str, default='experiments/unet_sce_plateau_16/best_model.pth',
                        help='Path to the trained model checkpoint')
    parser.add_argument('--samples_root', type=str, default='samples_prepared',
                        help='Root directory containing prepared samples')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for evaluation')
    parser.add_argument('--in_channels', type=int, default=12,
                        help='Number of input image channels')
    parser.add_argument('--num_classes', type=int, default=5,
                        help='Number of output classes')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--output_file', type=str, default='evaluation_results.txt',
                        help='File to save evaluation results')
    parser.add_argument('--png_dir', type=str, default='evaluation_pngs',
                        help='Directory to save per-sample PNG visualizations')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.model_path}...")
    model = UNet(in_channels=args.in_channels, num_classes=args.num_classes)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    print("Model loaded successfully!")
    
    # Load dataset
    print(f"\nLoading samples from {args.samples_root}...")
    dataset = PreparedSamplesDataset(args.samples_root)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    png_dir = Path(args.png_dir)
    png_dir.mkdir(parents=True, exist_ok=True)
    
    # Class names
    class_names = ['Unknown', 'Greenery', 'Sand', 'Water', 'Cement']
    
    # Evaluate
    report, miou, metrics = evaluate_model(
        model,
        dataloader,
        device,
        args.num_classes,
        class_names,
        png_dir=png_dir,
    )
    
    # Print results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(report)
    print(f"Final mIoU: {miou*100:.2f}%")
    print("="*70)
    
    # Save results to file
    if args.output_file:
        with open(args.output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("EVALUATION RESULTS ON PREPARED SAMPLES\n")
            f.write("="*70 + "\n")
            f.write(f"Model: {args.model_path}\n")
            f.write(f"Dataset: {args.samples_root}\n")
            f.write(f"Batch Size: {args.batch_size}\n")
            f.write(f"Number of Samples: {len(dataset)}\n")
            f.write("="*70 + "\n\n")
            f.write(report)
            f.write(f"\nFinal mIoU: {miou*100:.2f}%\n")
            f.write("="*70 + "\n")
        print(f"\nResults saved to {args.output_file}")


if __name__ == '__main__':
    main()
