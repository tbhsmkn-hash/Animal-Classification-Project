"""
==============================================================================
PREPROCESSING.PY - Data Preprocessing
Animal Classification Project
==============================================================================
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from pathlib import Path
import pickle

# Path dataset
DATASET_PATH = r"C:\Users\micro\Downloads\dataset_animal_multiclass\raw-img"

# Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1
RANDOM_SEED = 42

# Class names
CLASS_NAMES = [
    "cane", "cavallo", "elefante", "farfalla", "gallina",
    "gatto", "mucca", "pecora", "ragno", "scoiattolo"
]

def create_data_generators():
    """Create train/val/test data generators"""
    
    print("="*60)
    print("PREPROCESSING DATA")
    print("="*60)
    
    # Full dataset generator (no split dulu)
    full_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=VALIDATION_SPLIT + TEST_SPLIT
    )
    
    # Load all data
    print("\nLoading dataset...")
    full_generator = full_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=RANDOM_SEED,
        subset='training'
    )
    
    val_test_generator = full_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=RANDOM_SEED,
        subset='validation'
    )
    
    print(f"\nClasses: {full_generator.class_indices}")
    print(f"Training samples: {full_generator.samples}")
    print(f"Val/Test samples: {val_test_generator.samples}")
    
    # Save class indices
    with open('models/class_indices.pkl', 'wb') as f:
        pickle.dump(full_generator.class_indices, f)
    
    return full_generator, val_test_generator


def create_augmented_generator():
    """Create augmented training generator"""
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest',
        validation_split=0.3  # 30% for val+test
    )
    
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        seed=RANDOM_SEED
    )
    
    # Validation (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.3
    )
    
    val_generator = val_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        seed=RANDOM_SEED
    )
    
    return train_generator, val_generator


if __name__ == "__main__":
    train_gen, val_gen = create_augmented_generator()
    print("\nPreprocessing complete!")
    print(f"Train: {train_gen.samples} images")
    print(f"Val: {val_gen.samples} images")