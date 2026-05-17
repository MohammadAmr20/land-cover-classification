import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SatelliteSegmentationDataset
from unet import UNet


def predict_without_channel_0(logits):
    """Drop the background channel before the final class selection."""
    if logits.size(1) <= 1:
        return torch.argmax(logits, dim=1)

    return torch.argmax(logits[:, 1:, ...], dim=1) + 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='dataset/splits_processed_256')
    parser.add_argument('--exp_name', type=str, default='default_exp')
    parser.add_argument('--in_channels', type=int, default=12)
    parser.add_argument('--num_classes', type=int, default=5)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    exp_dir = os.path.join('experiments', args.exp_name)
    model_path = os.path.join(exp_dir, 'best_model.pth')
    out_dir = os.path.join(exp_dir, 'error_analysis')
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Did the experiment finish training?")
        return

    dataset = SatelliteSegmentationDataset(args.data_root, split='val', augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = UNet(in_channels=args.in_channels, num_classes=args.num_classes).to(args.device)
    model.load_state_dict(torch.load(model_path, map_location=args.device))
    model.eval()

    class_names = ['Unknown', 'Greenery', 'Sand', 'Water', 'Cement']
    cm = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    
    # Store records per class
    # class_records[class_idx] = list of { 'iou': float, 'idx': int, 'image':..., 'target':..., 'pred':... }
    class_records = {i: [] for i in range(1, 5)} # Skip Unknown (0)

    print(f"Running Error Analysis for Experiment: {args.exp_name}")
    with torch.no_grad():
        for idx, (image, mask) in enumerate(tqdm(loader)):
            img_gpu = image.to(args.device)

            logits = model(img_gpu)
            pred = predict_without_channel_0(logits)

            p_flat = pred.cpu().numpy().flatten()
            t_flat = mask.numpy().flatten()

            for t, p in zip(t_flat, p_flat):
                cm[t, p] += 1

            for c_idx in range(1, 5):
                tp = ((p_flat == c_idx) & (t_flat == c_idx)).sum()
                fp = ((p_flat == c_idx) & (t_flat != c_idx)).sum()
                fn = ((p_flat != c_idx) & (t_flat == c_idx)).sum()
                
                # Only care if the class is actually present in GT or Prediction
                if (tp + fp + fn) > 0:
                    iou = tp / (tp + fp + fn + 1e-8)
                    class_records[c_idx].append({
                        'iou': iou,
                        'idx': idx,
                        'image': image[0].cpu().numpy(),
                        'target': mask[0].cpu().numpy(),
                        'pred': pred[0].cpu().numpy()
                    })

    # Plot Confusion Matrix
    print("Generating Confusion Matrix...")
    plt.figure(figsize=(10, 8))
    cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-8)
    sns.heatmap(cm_normalized * 100, annot=True, fmt='.1f', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.title(f'Pixel-wise Confusion Matrix (%) - {args.exp_name}')
    plt.savefig(os.path.join(out_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Generate Top 5 worst overlays per class
    for c_idx in range(1, 5):
        c_name = class_names[c_idx]
        class_out_dir = os.path.join(out_dir, c_name)
        os.makedirs(class_out_dir, exist_ok=True)
        
        records = class_records[c_idx]
        if not records:
            continue
            
        print(f"Generating worst 5 qualitative overlays for {c_name}...")
        records.sort(key=lambda x: x['iou'])
        worst_5 = records[:5]

        for i, record in enumerate(worst_5):
            img = record['image']
            target = record['target']
            pred = record['pred']
            iou = record['iou']

            rgb = np.stack([img[3], img[2], img[1]], axis=-1)
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)

            fig, axs = plt.subplots(1, 4, figsize=(20, 5))
            
            axs[0].imshow(rgb)
            axs[0].set_title('Original RGB (Bands 4,3,2)')
            axs[0].axis('off')

            axs[1].imshow(target, cmap='Set1', vmin=0, vmax=4)
            axs[1].set_title('Ground Truth Mask')
            axs[1].axis('off')

            axs[2].imshow(pred, cmap='Set1', vmin=0, vmax=4)
            axs[2].set_title(f'Prediction ({c_name} IoU: {iou*100:.1f}%)')
            axs[2].axis('off')

            error_map = np.zeros_like(target)
            error_map[(target == c_idx) & (pred == c_idx)] = 1 # TP
            error_map[(target == c_idx) & (pred != c_idx)] = 2 # FN
            error_map[(target != c_idx) & (pred == c_idx)] = 3 # FP
            
            cmap = ListedColormap(['#ffffff', '#00ff00', '#0000ff', '#ff0000'])
            axs[3].imshow(error_map, cmap=cmap, vmin=0, vmax=3)
            axs[3].set_title(f'{c_name} Error Map\n(Green=TP, Blue=Miss, Red=False)')
            axs[3].axis('off')

            plt.tight_layout()
            plt.savefig(os.path.join(class_out_dir, f'worst_{c_name}_iou_{i+1}.png'), dpi=300, bbox_inches='tight')
            plt.close()

    print(f"Error Analysis Complete! Check the {out_dir}/ folder.")

if __name__ == '__main__':
    main()
