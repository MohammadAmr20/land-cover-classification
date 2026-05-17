import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau
from factory import get_model
from trainer import SegmentationTrainer
from dataset import SatelliteSegmentationDataset
from unet import UNet
from metrics import SegmentationMetrics
from losses import SymmetricCrossEntropyLoss

def save_training_curves(train_losses, val_losses, val_mious, output_path='checkpoints/training_curves.png'):
    """Generates and saves a plot of the training curves."""
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Losses
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', marker='o', label='Train Loss')
    plt.plot(epochs, val_losses, 'r-', marker='o', label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Plot mIoU
    plt.subplot(1, 2, 2)
    plt.plot(epochs, [m * 100 for m in val_mious], 'g-', marker='o', label='Val mIoU')
    plt.title('Validation mIoU')
    plt.xlabel('Epochs')
    plt.ylabel('mIoU (%)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Train UNet on Satellite Segmentation Data")
    parser.add_argument('--data_root', type=str, default='dataset/splits_processed_256',
                        help='Path to the root of the split dataset')
    parser.add_argument('--exp_name', type=str, default='default_exp', help='Name of the experiment')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--patience', type=int, default=10, help='Patience for early stopping')
    parser.add_argument('--in_channels', type=int, default=12, help='Number of input image channels')
    parser.add_argument('--num_classes', type=int, default=5, help='Number of classes in the mask')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to train on (cuda vs cpu)')
    parser.add_argument('--model_name', type=str, default='unet', help='Which architecture to use')
    args = parser.parse_args()

    print("Setting up DataLoaders...")
    train_dataset = SatelliteSegmentationDataset(args.data_root, split='train', augment=True)
    val_dataset = SatelliteSegmentationDataset(args.data_root, split='val')
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # 2. Model, Loss, Optimizer
    model = get_model(args.model_name, args.in_channels, args.num_classes)
    criterion = SymmetricCrossEntropyLoss(alpha=0.1, beta=1.0, num_classes=args.num_classes, ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- NEW: Initialize the Scheduler ---
    # mode='max' because we want to maximize mIoU
    # factor=0.5 halves the learning rate when triggered
    # patience=4 triggers the reduction 1 epoch before early stopping (if early stopping is 5)
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='max', 
        factor=0.5, 
        patience=4, 
        verbose=False # We handle printing the LR in the trainer
    )

    # 3. Initialize Trainer and Run
    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=args.device,
        args=args,
        scheduler = scheduler
    )
    
    trainer.run()

if __name__ == '__main__':
    main()
