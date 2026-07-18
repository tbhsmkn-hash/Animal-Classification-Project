"""
==============================================================================
TRAIN_TRANSFER.PY - Transfer Learning Training
Animal Classification Project
==============================================================================
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
)
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================
DATASET_PATH = r"C:\Users\micro\Downloads\dataset_animal_multiclass\raw-img"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 25
RANDOM_SEED = 42
NUM_CLASSES = 10

MODEL_SAVE_PATH = "models/saved_models/"
HISTORY_PATH = "models/history/"
CHECKPOINT_PATH = "models/checkpoints/"

os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(HISTORY_PATH, exist_ok=True)
os.makedirs(CHECKPOINT_PATH, exist_ok=True)

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ============================================================================
# DATA GENERATORS
# ============================================================================
def create_data_generators():
    """Create data generators with augmentation"""
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.3
    )
    
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.3
    )
    
    print("\nLoading data...")
    
    train_gen = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        seed=RANDOM_SEED
    )
    
    val_gen = val_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        seed=RANDOM_SEED
    )
    
    print(f"Train: {train_gen.samples}, Val: {val_gen.samples}")
    
    return train_gen, val_gen


# ============================================================================
# TRANSFER LEARNING MODEL - MobileNetV3Small
# ============================================================================
def create_transfer_model():
    """Create transfer learning model with MobileNetV3Small"""
    
    # Base model
    base_model = MobileNetV3Small(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model, base_model


# ============================================================================
# TRAIN
# ============================================================================
def train_transfer_model():
    """Train transfer learning model"""
    
    print("\n" + "="*60)
    print("TRANSFER LEARNING - MobileNetV3Small")
    print("="*60)
    
    # Data
    train_gen, val_gen = create_data_generators()
    
    # Model
    model, base_model = create_transfer_model()
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
        ModelCheckpoint(f'{CHECKPOINT_PATH}transfer_best.h5', monitor='val_accuracy', 
                       save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        CSVLogger(f'{HISTORY_PATH}transfer_history.csv')
    ]
    
    # Train Phase 1 (frozen base)
    print("\n" + "-"*40)
    print("PHASE 1: Training classifier (base frozen)")
    print("-"*40)
    
    start_time = datetime.now()
    
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=10,
        callbacks=callbacks,
        workers=2,
        use_multiprocessing=False,
        verbose=1
    )
    
    # Fine-tuning Phase 2
    print("\n" + "-"*40)
    print("PHASE 2: Fine-tuning (unfreezing base)")
    print("-"*40)
    
    base_model.trainable = True
    
    # Freeze first 100 layers
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        initial_epoch=len(history1.history['loss']),
        callbacks=callbacks,
        workers=2,
        use_multiprocessing=False,
        verbose=1
    )
    
    training_time = datetime.now() - start_time
    
    # Combine history
    history = {}
    for key in history1.history:
        history[key] = history1.history[key] + history2.history[key]
    
    # Save model
    model.save(f'{MODEL_SAVE_PATH}transfer_learning.h5')
    print(f"\nModel saved: {MODEL_SAVE_PATH}transfer_learning.h5")
    
    # Save history
    with open(f'{HISTORY_PATH}transfer_history.json', 'w') as f:
        history_serializable = {}
        for k, v in history.items():
            history_serializable[k] = [float(x) for x in v]
        json.dump(history_serializable, f, indent=4)
    
    # Plot
    plot_history(history, "Transfer Learning")
    
    # Best results
    best_acc = max(history['val_accuracy'])
    print(f"\nBest Val Accuracy: {best_acc:.4f}")
    print(f"Training Time: {training_time}")
    
    return model, history


def plot_history(history, title):
    """Plot training history"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Val', linewidth=2)
    axes[0].set_title(f'{title} - Accuracy', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['loss'], label='Train', linewidth=2)
    axes[1].plot(history['val_loss'], label='Val', linewidth=2)
    axes[1].set_title(f'{title} - Loss', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'reports/figures/transfer_training.png', dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    model, history = train_transfer_model()
    print("\nTransfer Learning Complete!")