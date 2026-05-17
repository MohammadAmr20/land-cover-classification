import os
import glob
import rasterio
from rasterio.windows import Window
from pathlib import Path
from tqdm import tqdm

def process_splits(input_root, output_root, target_size=(256, 256)):
    in_root = Path(input_root)
    out_root = Path(output_root)
    
    splits = ['train', 'val', 'test']
    for split in splits:
        img_dir = in_root / split / 'images'
        mask_dir = in_root / split / 'masks'
        
        if not img_dir.exists() or not mask_dir.exists():
            continue
            
        out_img_dir = out_root / split / 'images'
        out_mask_dir = out_root / split / 'masks'
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir.mkdir(parents=True, exist_ok=True)
        
        img_paths = sorted(glob.glob(str(img_dir / '*_Img.tif')))
        if not img_paths:
            continue
            
        print(f"Processing {split} split...")
        for img_path in tqdm(img_paths):
            basename = os.path.basename(img_path)
            mask_name = basename.replace('_Img.tif', '_Mask.tif')
            mask_path = mask_dir / mask_name
            
            if not mask_path.exists():
                continue
                
            # Read Image
            with rasterio.open(img_path) as src:
                height = src.height
                width = src.width
                
                # Calculate center crop window
                row_off = max(0, (height - target_size[0]) // 2)
                col_off = max(0, (width - target_size[1]) // 2)
                
                window = Window(col_off, row_off, target_size[1], target_size[0])
                
                # Extract first 12 bands using window
                bands = tuple(range(1, min(13, src.count + 1)))
                img_crop = src.read(bands, window=window)
                
                # Scrub physical NaNs out before saving to disk
                import numpy as np
                img_crop = np.nan_to_num(img_crop, nan=0.0, posinf=0.0, neginf=0.0)
                
                profile = src.profile.copy()
                profile.update({
                    'height': target_size[0],
                    'width': target_size[1],
                    'count': len(bands)
                })
                
                # Write
                with rasterio.open(out_img_dir / basename, 'w', **profile) as dst:
                    dst.write(img_crop)
                    
            # Read Mask
            with rasterio.open(mask_path) as src:
                mask_crop = src.read(1, window=window)
                profile = src.profile.copy()
                profile.update({
                    'height': target_size[0],
                    'width': target_size[1],
                })
                
                with rasterio.open(out_mask_dir / mask_name, 'w', **profile) as dst:
                    dst.write(mask_crop, 1)

if __name__ == '__main__':
    process_splits('dataset/splits_by_city_seed123', 'dataset/splits_processed_256')
    print("Pre-processing complete!")
