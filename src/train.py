"""
==============================================================================
TRAIN.PY - Model Training
Animal Classification Project
==============================================================================
"""

import os
import sys
import json
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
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
EPOCHS = 30
RANDOM_SEED = 42
NUM_CLASSES = 10

MODEL_SAVE_PATH = "models/saved_models/"
HISTORY_PATH = "models/history/"
CHECKPOINT_PATH = "models/checkpoints/"

os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(HISTORY_PATH, exist_ok=True)
os.makedirs(CHECKPOINT_PATH, exist_ok=True)

# Set random seed
tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ============================================================================
# DATA GENERATORS
# ============================================================================
def create_data_generators():
    """Create train and validation data generators"""
    
    # Training generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.3
    )
    
    # Validation generator (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.3
    )
    
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)
    
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        seed=RANDOM_SEED
    )
    
    val_generator = val_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        seed=RANDOM_SEED
    )
    
    print(f"\nTrain: {train_generator.samples} images")
    print(f"Val: {val_generator.samples} images")
    print(f"Classes: {train_generator.class_indices}")
    
    # Save class indices
    with open('models/class_indices.pkl', 'wb') as f:
        pickle.dump(train_generator.class_indices, f)
    
    return train_generator, val_generator


# ============================================================================
# BASELINE CNN MODEL
# ============================================================================
def create_baseline_cnn():
    """Create baseline CNN model"""
    
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', input_shape=(224, 224, 3)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 4
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Classifier
        layers.GlobalAveragePooling2D(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model


# ============================================================================
# CALLBACKS
# ============================================================================
def create_callbacks(model_name="baseline"):
    """Create training callbacks"""
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=f'{CHECKPOINT_PATH}{model_name}_best.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        CSVLogger(
            f'{HISTORY_PATH}{model_name}_history.csv'
        )
    ]
    
    return callbacks


# ============================================================================
# PLOT HISTORY
# ============================================================================
def plot_training_history(history, model_name="baseline"):
    """Plot training history"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_title(f'{model_name} - Accuracy', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history['loss'], label='Train', linewidth=2)
    axes[1].plot(history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title(f'{model_name} - Loss', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'reports/figures/{model_name}_training.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print best results
    best_epoch = np.argmax(history['val_accuracy'])
    print(f"\nBest Epoch: {best_epoch + 1}")
    print(f"Best Val Accuracy: {history['val_accuracy'][best_epoch]:.4f}")
    print(f"Best Val Loss: {history['val_loss'][best_epoch]:.4f}")


# ============================================================================
# TRAIN
# ============================================================================
def train_model(model, train_gen, val_gen, model_name="baseline", epochs=30):
    """Train the model"""
    
    print("\n" + "="*60)
    print(f"TRAINING: {model_name}")
    print("="*60)
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {BATCH_SIZE}")
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Model summary
    model.summary()
    
    # Callbacks
    callbacks = create_callbacks(model_name)
    
    # Train
    start_time = datetime.now()
    
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
        workers=2,
        use_multiprocessing=False,
        verbose=1
    )
    
    training_time = datetime.now() - start_time
    
    # Save model
    model.save(f'{MODEL_SAVE_PATH}{model_name}.h5')
    print(f"\nModel saved: {MODEL_SAVE_PATH}{model_name}.h5")
    
    # Save history
    with open(f'{HISTORY_PATH}{model_name}_history.json', 'w') as f:
        json.dump(history.history, f, indent=4)
    
    # Plot
    plot_training_history(history.history, model_name)
    
    print(f"\nTraining Time: {training_time}")
    
    return model, history


# ============================================================================
# MAIN
# ============================================================================
def main():
    """Main training function"""
    
    print("\n" + "="*60)
    print("ANIMAL CLASSIFICATION - MODEL TRAINING")
    print("="*60)
    
    # Create data generators
    train_gen, val_gen = create_data_generators()
    
    # Create model
    print("\n" + "="*60)
    print("CREATING BASELINE CNN")
    print("="*60)
    model = create_baseline_cnn()
    
    # Train
    model, history = train_model(model, train_gen, val_gen, "baseline_cnn", EPOCHS)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    
    return model, history

if __name__ == "__main__":
    model, history = main()