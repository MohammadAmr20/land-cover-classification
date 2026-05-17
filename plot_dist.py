import argparse
import glob
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

def generate_plot(split: str):
    mask_files = glob.glob(f'dataset/splits_by_city/{split}/masks/*.tif')
    
    if not mask_files:
        print(f"No mask files found for split: {split}!")
        return

    print(f"Counting pixels across {len(mask_files)} masks for '{split}' split...")
    
    # Class names and colors
    classes = [0, 1, 2, 3, 4]
    class_names = ['Unknown (0)', 'Greenery (1)', 'Sand (2)', 'Water (3)', 'Cement (4)']
    colors = ['#808080', '#2ca02c', '#e3c276', '#1f77b4', '#7f7f7f'] # Gray, Green, Sand, Blue, Dark Gray
    
    counts = {c: 0 for c in classes}
    
    for i, f in enumerate(mask_files):
        if i % 500 == 0:
            print(f"Processed {i}/{len(mask_files)}")
        img = Image.open(f)
        arr = np.array(img)
        unique, unique_counts = np.unique(arr, return_counts=True)
        for u, c in zip(unique, unique_counts):
            if u in counts:
                counts[u] += c
                
    total_pixels = sum(counts.values())
    if total_pixels == 0:
        print("Total pixels is 0. Exiting.")
        return
        
    # Calculate percentages
    percentages = [counts[c] / total_pixels * 100 for c in classes]
    count_values = [counts[c] for c in classes]
    
    # Plot nicely
    sns.set_theme(style="whitegrid", context="talk")
    plt.figure(figsize=(10, 6))
    
    # Using hue as required by newer seaborn versions to avoid warning
    ax = sns.barplot(x=class_names, y=percentages, hue=class_names, palette=colors, legend=False)
    
    split_title = split.capitalize()
    plt.title(f'Pixel Class Distribution in {split_title} Split', fontsize=18, fontweight='bold', pad=20)
    plt.ylabel('Percentage of Total Pixels (%)', fontsize=14)
    plt.xlabel('Land Cover Classes', fontsize=14)
    
    # Add precise values on top of bars
    for i, p in enumerate(percentages):
        ax.annotate(f"{p:.2f}%\n({count_values[i]:,})", 
                    (i, p), 
                    ha='center', va='bottom', 
                    xytext=(0, 5), 
                    textcoords='offset points',
                    fontsize=12, fontweight='bold')
                    
    sns.despine(left=True, bottom=True)
    plt.ylim(0, max(percentages) * 1.15) # Leave room for annotations
    plt.tight_layout()
    
    output_path = f'/home/moamr/Code/4th year/Second Term/Satelite Imagery/Project/{split}_class_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved successfully to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot class distribution for a dataset split.")
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'], 
                        help="Dataset split to evaluate (train, val, test)")
    args = parser.parse_args()
    
    generate_plot(args.split)
