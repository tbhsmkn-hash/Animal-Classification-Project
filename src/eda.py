"""
==============================================================================
EDA.PY - Exploratory Data Analysis
Animal Classification Project
==============================================================================
Author      : Ridwan- and bantuan deepseek https://chat.deepseek.com/a/chat/s/d19701e9-62c4-429d-bf3c-cfb2526fcb40
Created     : 2026-06-27
Description : EDA lengkap untuk dataset Animal-10
==============================================================================
"""

import os
import sys
import random
from pathlib import Path
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from PIL import Image, ImageStat
from tqdm import tqdm
import cv2
from collections import Counter
import hashlib
from skimage import exposure

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================
# Path dataset
DATASET_PATH = r"C:\Users\micro\Downloads\dataset_animal_multiclass\raw-img"

# Class mapping
CLASS_MAPPING = {
    "cane": "Dog",
    "cavallo": "Horse",
    "elefante": "Elephant",
    "farfalla": "Butterfly",
    "gallina": "Chicken",
    "gatto": "Cat",
    "mucca": "Cow",
    "pecora": "Sheep",
    "ragno": "Spider",
    "scoiattolo": "Squirrel"
}

# Output folder
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
COLORS = sns.color_palette("husl", 10)


# ============================================================================
# 1. DATASET OVERVIEW
# ============================================================================
def dataset_overview():
    """Menampilkan overview dataset"""
    
    print("\n" + "="*70)
    print("1. DATASET OVERVIEW")
    print("="*70)
    
    dataset_path = Path(DATASET_PATH)
    class_folders = sorted([d for d in dataset_path.iterdir() 
                           if d.is_dir() and not d.name.startswith('.')])
    
    print(f"\nPath: {dataset_path}")
    print(f"Jumlah Kelas: {len(class_folders)}")
    
    data = []
    for class_folder in class_folders:
        images = list(class_folder.glob('*.[jp][pn][g]*'))
        data.append({
            'Class': CLASS_MAPPING.get(class_folder.name, class_folder.name),
            'Folder': class_folder.name,
            'Count': len(images)
        })
    
    df = pd.DataFrame(data)
    total_images = df['Count'].sum()
    print(f"Total Gambar: {total_images}")
    
    return df


# ============================================================================
# 2. CLASS DISTRIBUTION
# ============================================================================
def plot_class_distribution(df):
    """Plot distribusi kelas"""
    
    print("\n" + "="*70)
    print("2. CLASS DISTRIBUTION")
    print("="*70)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar plot
    bars = axes[0].bar(df['Class'], df['Count'], color=COLORS, edgecolor='black')
    axes[0].set_title('Class Distribution - Animal-10 Dataset', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Class', fontsize=12)
    axes[0].set_ylabel('Number of Images', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, count in zip(bars, df['Count']):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 20,
                    str(count), ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Pie chart
    wedges, texts, autotexts = axes[1].pie(
        df['Count'], labels=df['Class'], autopct='%1.1f%%',
        colors=COLORS, startangle=90, explode=[0.02]*len(df)
    )
    axes[1].set_title('Class Proportion', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '01_class_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    print("\nStatistik Distribusi:")
    print(f"  Mean: {df['Count'].mean():.1f}")
    print(f"  Std:  {df['Count'].std():.1f}")
    print(f"  Min:  {df['Count'].min()} ({df.loc[df['Count'].idxmin(), 'Class']})")
    print(f"  Max:  {df['Count'].max()} ({df.loc[df['Count'].idxmax(), 'Class']})")
    
    # Check imbalance
    max_count = df['Count'].max()
    min_count = df['Count'].min()
    imbalance_ratio = max_count / min_count
    print(f"  Imbalance Ratio: {imbalance_ratio:.2f}:1")
    
    if imbalance_ratio > 2:
        print("  ⚠️ Dataset IMBALANCE (ratio > 2:1)")
    else:
        print("  ✅ Dataset cukup seimbang")


# ============================================================================
# 3. SAMPLE IMAGES
# ============================================================================
def plot_sample_images():
    """Plot contoh gambar dari setiap kelas"""
    
    print("\n" + "="*70)
    print("3. SAMPLE IMAGES PER CLASS")
    print("="*70)
    
    dataset_path = Path(DATASET_PATH)
    class_folders = sorted([d for d in dataset_path.iterdir() 
                           if d.is_dir() and not d.name.startswith('.')])
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for idx, class_folder in enumerate(class_folders):
        images = list(class_folder.glob('*.[jp][pn][g]*'))
        if images:
            sample = random.choice(images)
            img = Image.open(sample)
            axes[idx].imshow(img)
            class_name = CLASS_MAPPING.get(class_folder.name, class_folder.name)
            axes[idx].set_title(f'{class_name}\n({len(images)} images)', 
                               fontsize=11, fontweight='bold')
            axes[idx].axis('off')
    
    plt.suptitle('Sample Images from Each Class - Animal-10 Dataset', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '02_sample_images.png', dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# 4. IMAGE SIZE ANALYSIS
# ============================================================================
def analyze_image_sizes():
    """Analisis ukuran gambar"""
    
    print("\n" + "="*70)
    print("4. IMAGE SIZE ANALYSIS")
    print("="*70)
    
    dataset_path = Path(DATASET_PATH)
    all_images = list(dataset_path.glob('*/*.[jp][pn][g]*'))
    
    print(f"Analyzing {min(5000, len(all_images))} images...")
    
    widths, heights = [], []
    for img_path in tqdm(random.sample(all_images, min(5000, len(all_images)))):
        try:
            with Image.open(img_path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception:
            continue
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Width histogram
    axes[0, 0].hist(widths, bins=50, color=COLORS[0], edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.mean(widths), color='red', linestyle='--', label=f'Mean: {np.mean(widths):.0f}')
    axes[0, 0].set_title('Image Width Distribution', fontweight='bold')
    axes[0, 0].set_xlabel('Width (pixels)')
    axes[0, 0].legend()
    
    # Height histogram
    axes[0, 1].hist(heights, bins=50, color=COLORS[1], edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(np.mean(heights), color='red', linestyle='--', label=f'Mean: {np.mean(heights):.0f}')
    axes[0, 1].set_title('Image Height Distribution', fontweight='bold')
    axes[0, 1].set_xlabel('Height (pixels)')
    axes[0, 1].legend()
    
    # Scatter plot
    axes[1, 0].scatter(widths, heights, alpha=0.3, c=COLORS[2], s=5)
    axes[1, 0].set_xlabel('Width (pixels)')
    axes[1, 0].set_ylabel('Height (pixels)')
    axes[1, 0].set_title('Width vs Height', fontweight='bold')
    
    # Aspect ratio
    aspect_ratios = [w/h for w, h in zip(widths, heights)]
    axes[1, 1].hist(aspect_ratios, bins=50, color=COLORS[3], edgecolor='black', alpha=0.7)
    axes[1, 1].axvline(1.0, color='red', linestyle='--', label='Square (1:1)')
    axes[1, 1].set_title('Aspect Ratio Distribution', fontweight='bold')
    axes[1, 1].set_xlabel('Aspect Ratio (W/H)')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '03_image_sizes.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nUkuran Gambar:")
    print(f"  Width  - Mean: {np.mean(widths):.0f}, Std: {np.std(widths):.0f}")
    print(f"  Height - Mean: {np.mean(heights):.0f}, Std: {np.std(heights):.0f}")
    print(f"  Aspect Ratio - Mean: {np.mean(aspect_ratios):.2f}")
    print(f"  Resolusi target: 224x224 (recommended)")


# ============================================================================
# 5. PIXEL INTENSITY & BRIGHTNESS
# ============================================================================
def analyze_pixel_intensity():
    """Analisis intensitas pixel dan brightness"""
    
    print("\n" + "="*70)
    print("5. PIXEL INTENSITY & BRIGHTNESS ANALYSIS")
    print("="*70)
    
    dataset_path = Path(DATASET_PATH)
    all_images = list(dataset_path.glob('*/*.[jp][pn][g]*'))
    samples = random.sample(all_images, min(500, len(all_images)))
    
    brightness_values = []
    pixel_means = []
    pixel_stds = []
    
    print("Analyzing pixel intensity...")
    for img_path in tqdm(samples):
        try:
            img = cv2.imread(str(img_path))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                brightness_values.append(np.mean(img_gray))
                pixel_means.append(np.mean(img_rgb, axis=(0, 1)))
                pixel_stds.append(np.std(img_rgb, axis=(0, 1)))
        except Exception:
            continue
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Brightness distribution
    axes[0, 0].hist(brightness_values, bins=50, color=COLORS[4], edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.mean(brightness_values), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(brightness_values):.1f}')
    axes[0, 0].set_title('Brightness Distribution', fontweight='bold')
    axes[0, 0].set_xlabel('Mean Pixel Intensity')
    axes[0, 0].legend()
    
    # RGB channel means
    pixel_means = np.array(pixel_means)
    for i, channel in enumerate(['Red', 'Green', 'Blue']):
        axes[0, 1].hist(pixel_means[:, i], bins=50, alpha=0.5, label=channel)
    axes[0, 1].set_title('RGB Channel Mean Distribution', fontweight='bold')
    axes[0, 1].set_xlabel('Mean Pixel Value')
    axes[0, 1].legend()
    
    # Boxplot brightness
    axes[1, 0].boxplot(brightness_values, vert=True)
    axes[1, 0].set_title('Brightness Boxplot', fontweight='bold')
    axes[1, 0].set_ylabel('Mean Pixel Intensity')
    
    # Histogram of a sample image
    sample_img_path = random.choice(samples)
    img = cv2.imread(str(sample_img_path))
    if img is not None:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        colors = ('red', 'green', 'blue')
        for i, color in enumerate(colors):
            hist = cv2.calcHist([img_rgb], [i], None, [256], [0, 256])
            axes[1, 1].plot(hist, color=color)
        axes[1, 1].set_title('Pixel Histogram - Sample Image', fontweight='bold')
        axes[1, 1].set_xlabel('Pixel Value')
        axes[1, 1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '04_pixel_intensity.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nBrightness Statistics:")
    print(f"  Mean: {np.mean(brightness_values):.1f}")
    print(f"  Std:  {np.std(brightness_values):.1f}")
    print(f"  Min:  {np.min(brightness_values):.1f}")
    print(f"  Max:  {np.max(brightness_values):.1f}")


# ============================================================================
# 6. MISSING & CORRUPT IMAGES
# ============================================================================
def check_missing_corrupt():
    """Cek missing dan corrupt images"""
    
    print("\n" + "="*70)
    print("6. MISSING & CORRUPT IMAGE CHECK")
    print("="*70)
    
    dataset_path = Path(DATASET_PATH)
    class_folders = sorted([d for d in dataset_path.iterdir() 
                           if d.is_dir() and not d.name.startswith('.')])
    
    corrupt_files = []
    total_checked = 0
    
    for class_folder in class_folders:
        images = list(class_folder.glob('*'))
        for img_path in tqdm(images, desc=f"Checking {class_folder.name}"):
            try:
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    with Image.open(img_path) as img:
                        img.verify()
                    total_checked += 1
                else:
                    corrupt_files.append((str(img_path), 'Invalid extension'))
            except Exception as e:
                corrupt_files.append((str(img_path), str(e)))
    
    print(f"\nTotal checked: {total_checked}")
    print(f"Corrupt files: {len(corrupt_files)}")
    
    if corrupt_files:
        print("\nFirst 5 corrupt files:")
        for f, err in corrupt_files[:5]:
            print(f"  - {f}: {err}")


# ============================================================================
# 7. DUPLICATE IMAGES
# ============================================================================
def check_duplicates():
    """Cek duplicate images dengan MD5 hash"""
    
    print("\n" + "="*70)
    print("7. DUPLICATE IMAGE CHECK")
    print("="*70)
    
    dataset_path = Path(DATASET_PATH)
    all_images = list(dataset_path.glob('*/*.[jp][pn][g]*'))
    samples = random.sample(all_images, min(3000, len(all_images)))
    
    hash_dict = {}
    duplicates = []
    
    print("Checking for duplicates...")
    for img_path in tqdm(samples):
        try:
            with open(img_path, 'rb') as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            
            if file_hash in hash_dict:
                duplicates.append((str(img_path), hash_dict[file_hash]))
            else:
                hash_dict[file_hash] = str(img_path)
        except Exception:
            continue
    
    print(f"\nSamples checked: {len(samples)}")
    print(f"Duplicates found: {len(duplicates)}")
    
    if duplicates:
        print(f"Duplicate rate: {len(duplicates)/len(samples)*100:.2f}%")
        for dup, orig in duplicates[:3]:
            print(f"  Duplicate: {dup}")
            print(f"  Original:  {orig}\n")


# ============================================================================
# 8. IMBALANCE ANALYSIS
# ============================================================================
def analyze_imbalance(df):
    """Analisis imbalance kelas dengan visualisasi"""
    
    print("\n" + "="*70)
    print("8. CLASS IMBALANCE ANALYSIS")
    print("="*70)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar plot dengan mean line
    mean_val = df['Count'].mean()
    bars = axes[0].bar(df['Class'], df['Count'], color=COLORS, edgecolor='black')
    axes[0].axhline(y=mean_val, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_val:.0f}')
    axes[0].set_title('Class Distribution with Mean', fontweight='bold')
    axes[0].set_ylabel('Number of Images')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].legend()
    
    # Highlight imbalance
    for bar, count in zip(bars, df['Count']):
        if count > mean_val * 1.2:
            bar.set_color('lightgreen')
        elif count < mean_val * 0.8:
            bar.set_color('salmon')
    
    # Deviation from mean
    df_copy = df.copy()
    df_copy['Deviation'] = df_copy['Count'] - mean_val
    df_copy['Deviation_pct'] = (df_copy['Deviation'] / mean_val) * 100
    df_copy = df_copy.sort_values('Deviation')
    
    colors_dev = ['salmon' if x < 0 else 'lightgreen' for x in df_copy['Deviation']]
    axes[1].barh(df_copy['Class'], df_copy['Deviation_pct'], color=colors_dev, edgecolor='black')
    axes[1].axvline(x=0, color='black', linewidth=1)
    axes[1].set_title('Deviation from Mean (%)', fontweight='bold')
    axes[1].set_xlabel('Deviation (%)')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '05_imbalance_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nImbalance Analysis:")
    print(f"  Mean images per class: {mean_val:.0f}")
    print(f"  Coefficient of Variation: {df['Count'].std()/df['Count'].mean()*100:.1f}%")


# ============================================================================
# 9. AUGMENTATION VISUALIZATION
# ============================================================================
def visualize_augmentation():
    """Visualisasi data augmentation"""
    
    print("\n" + "="*70)
    print("9. DATA AUGMENTATION VISUALIZATION")
    print("="*70)
    
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    dataset_path = Path(DATASET_PATH)
    all_images = list(dataset_path.glob('*/*.[jp][pn][g]*'))
    sample_img = cv2.imread(str(random.choice(all_images)))
    sample_img = cv2.cvtColor(sample_img, cv2.COLOR_BGR2RGB)
    sample_img = cv2.resize(sample_img, (224, 224))
    sample_img = np.expand_dims(sample_img, 0).astype('float32')
    
    # Augmentation generator
    datagen = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )
    
    # Generate augmented images
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    # Original
    axes[0, 0].imshow(sample_img[0].astype('uint8'))
    axes[0, 0].set_title('Original', fontweight='bold')
    axes[0, 0].axis('off')
    
    # Augmented
    aug_iter = datagen.flow(sample_img, batch_size=1)
    aug_names = ['Rotation', 'Shift', 'Shear', 'Zoom', 'Flip', 
                 'Brightness Up', 'Brightness Down', 'Combined']
    
    for i in range(8):
        aug_img = next(aug_iter)[0].astype('uint8')
        row, col = (i + 1) // 3, (i + 1) % 3
        axes[row, col].imshow(aug_img)
        axes[row, col].set_title(aug_names[i], fontsize=10)
        axes[row, col].axis('off')
    
    plt.suptitle('Data Augmentation Examples', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / '06_augmentation.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nAugmentation techniques visualized:")
    print("  ✓ Rotation (±30°)")
    print("  ✓ Width/Height Shift (±20%)")
    print("  ✓ Shear (±20%)")
    print("  ✓ Zoom (±20%)")
    print("  ✓ Horizontal Flip")
    print("  ✓ Brightness (0.7-1.3x)")


# ============================================================================
# 10. SUMMARY
# ============================================================================
def generate_summary(df):
    """Generate summary report"""
    
    print("\n" + "="*70)
    print("10. EDA SUMMARY")
    print("="*70)
    
    summary = f"""
╔══════════════════════════════════════════════════════════════════╗
║              EXPLORATORY DATA ANALYSIS SUMMARY                  ║
╠══════════════════════════════════════════════════════════════════╣
║ Dataset    : Animal-10 (Kaggle)                                 ║
║ Total Images : {df['Count'].sum():>5}                                          ║
║ Number of Classes : {len(df):>2}                                          ║
║ Image Size (target) : 224×224                                   ║
║ Format     : JPEG                                                ║
╠══════════════════════════════════════════════════════════════════╣
║ Classes    : Dog, Horse, Elephant, Butterfly, Chicken,          ║
║              Cat, Cow, Sheep, Spider, Squirrel                  ║
╠══════════════════════════════════════════════════════════════════╣
║ Mean images/class : {df['Count'].mean():.0f}                                        ║
║ Std images/class  : {df['Count'].std():.0f}                                        ║
║ Imbalance ratio   : {df['Count'].max()/df['Count'].min():.2f}:1                                     ║
╠══════════════════════════════════════════════════════════════════╣
║ Preprocessing Steps:                                             ║
║  1. Resize to 224×224                                           ║
║  2. Normalization [0, 1]                                        ║
║  3. Label Encoding                                              ║
║  4. Train/Val/Test Split (70:20:10)                             ║
║  5. Data Augmentation                                           ║
╚══════════════════════════════════════════════════════════════════╝
"""
    
    print(summary)
    
    # Save summary
    with open(OUTPUT_DIR / 'eda_summary.txt', 'w') as f:
        f.write(summary)
    
    # Save statistics
    stats = {
        'total_images': int(df['Count'].sum()),
        'num_classes': len(df),
        'class_distribution': dict(zip(df['Class'], df['Count'].tolist())),
        'mean_per_class': float(df['Count'].mean()),
        'std_per_class': float(df['Count'].std()),
        'imbalance_ratio': float(df['Count'].max() / df['Count'].min())
    }
    
    import json
    with open(OUTPUT_DIR / 'eda_statistics.json', 'w') as f:
        json.dump(stats, f, indent=4)
    
    print(f"\n✅ Semua figure disimpan di: {OUTPUT_DIR}")
    print(f"✅ Statistics disimpan di: {OUTPUT_DIR}/eda_statistics.json")


# ============================================================================
# MAIN
# ============================================================================
def main():
    """Main EDA function"""
    
    print("\n" + "="*70)
    print("🐾 EXPLORATORY DATA ANALYSIS - ANIMAL-10 DATASET")
    print("="*70)
    
    # 1. Dataset Overview
    df = dataset_overview()
    
    # 2. Class Distribution
    plot_class_distribution(df)
    
    # 3. Sample Images
    plot_sample_images()
    
    # 4. Image Size Analysis
    analyze_image_sizes()
    
    # 5. Pixel Intensity
    analyze_pixel_intensity()
    
    # 6. Missing & Corrupt
    check_missing_corrupt()
    
    # 7. Duplicate Check
    check_duplicates()
    
    # 8. Imbalance Analysis
    analyze_imbalance(df)
    
    # 9. Augmentation Visualization
    visualize_augmentation()
    
    # 10. Summary
    generate_summary(df)
    
    print("\n" + "="*70)
    print("✅ EDA COMPLETED!")
    print("="*70)


if __name__ == "__main__":
    main()