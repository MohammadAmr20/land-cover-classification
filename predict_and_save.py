"""
Predict a mask for a single image using the trained UNet and save the result.

Usage example:
  conda run -n torch python predict_and_save.py \
    --image samples_prepared/CairoUniv/CairoUniv_Spectral.tif \
    --model_path experiments/unet_sce_plateau_16/best_model.pth \
    --output samples_prepared/CairoUniv/CairoUniv_pred_mask.tif
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import rasterio
from unet import UNet


def predict_without_channel_0(logits: torch.Tensor) -> torch.Tensor:
    """Drop the 0-th channel and return predicted class indices.

    Returns a LongTensor of shape [B, H, W] with class indices in 1..C-1
    (keeps same numbering by adding +1 after argmax on channels 1:).
    """
    if logits.dim() == 4 and logits.size(1) > 1:
        preds = torch.argmax(logits[:, 1:, ...], dim=1) + 1
        return preds
    return torch.argmax(logits, dim=1)


def load_image(path: Path, in_channels: int):
    with rasterio.open(path) as src:
        bands = tuple(range(1, min(in_channels, src.count) + 1))
        img = src.read(bands).astype(np.float32)
        profile = src.profile
    # Normalize (Sentinel scaled by 10000 in this project)
    img = np.clip(img / 10000.0, 0.0, 1.0)
    return img, profile


def save_mask(path: Path, mask: np.ndarray, profile: dict):
    # Ensure single band
    out_profile = profile.copy()
    out_profile.update({
        'count': 1,
        'dtype': 'uint8'
    })
    # Cast to uint8
    mask_uint8 = mask.astype(np.uint8)
    with rasterio.open(path, 'w', **out_profile) as dst:
        dst.write(mask_uint8, 1)


def main():
    parser = argparse.ArgumentParser(description='Predict and save mask for a single image.')
    parser.add_argument('--image', type=str, required=True, help='Path to input spectral image (.tif)')
    parser.add_argument('--model_path', type=str, default='experiments/unet_sce_plateau_16/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--output', type=str, required=True, help='Path to write predicted mask (.tif)')
    parser.add_argument('--in_channels', type=int, default=12, help='Number of input channels expected')
    parser.add_argument('--num_classes', type=int, default=5, help='Number of output classes (including Unknown)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    image_path = Path(args.image)
    out_path = Path(args.output)

    device = torch.device(args.device)
    print(f'Using device: {device}')

    print(f'Loading model from {args.model_path}...')
    model = UNet(in_channels=args.in_channels, num_classes=args.num_classes)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device).eval()

    print(f'Loading image {image_path}...')
    img_np, profile = load_image(image_path, args.in_channels)

    # Convert to torch tensor [B, C, H, W]
    img_t = torch.from_numpy(img_np).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(img_t)
        preds = predict_without_channel_0(logits)

    # preds shape [B, H, W]
    pred_np = preds[0].cpu().numpy().astype(np.int32)

    print(f'Saving predicted mask to {out_path}...')
    save_mask(out_path, pred_np, profile)
    print('Done.')


if __name__ == '__main__':
    main()
