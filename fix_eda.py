"""
==============================================================================
FIX EDA - Perbaikan encoding & summary
==============================================================================
"""

import sys
sys.path.insert(0, 'src')

import pandas as pd
from pathlib import Path
from eda import generate_summary

# Path dataset
DATASET_PATH = r"C:\Users\micro\Downloads\dataset_animal_multiclass\raw-img"

# Hitung ulang statistik dari folder asli
dataset_path = Path(DATASET_PATH)
class_folders = sorted([d for d in dataset_path.iterdir() 
                       if d.is_dir() and not d.name.startswith('.')])

CLASS_MAPPING = {
    "cane": "Dog", "cavallo": "Horse", "elefante": "Elephant",
    "farfalla": "Butterfly", "gallina": "Chicken", "gatto": "Cat",
    "mucca": "Cow", "pecora": "Sheep", "ragno": "Spider",
    "scoiattolo": "Squirrel"
}

data = []
for class_folder in class_folders:
    images = list(class_folder.glob('*.[jp][pn][g]*'))
    data.append({
        'Class': CLASS_MAPPING.get(class_folder.name, class_folder.name),
        'Count': len(images)
    })

df = pd.DataFrame(data)

print("="*60)
print("DATASET STATISTICS (FROM ACTUAL FILES)")
print("="*60)
print(f"Total Images: {df['Count'].sum()}")
print(f"Number of Classes: {len(df)}")
print(f"Mean per class: {df['Count'].mean():.0f}")
print(f"Std per class: {df['Count'].std():.0f}")
print(f"Max: {df['Count'].max()} ({df.loc[df['Count'].idxmax(), 'Class']})")
print(f"Min: {df['Count'].min()} ({df.loc[df['Count'].idxmin(), 'Class']})")
print(f"Imbalance Ratio: {df['Count'].max()/df['Count'].min():.2f}:1")
print("\nPer Class:")
for _, row in df.iterrows():
    print(f"  {row['Class']:12s}: {row['Count']:5d} images")

# Generate summary
generate_summary(df)

print("\nDONE! Cek reports/figures/ untuk hasil EDA.")