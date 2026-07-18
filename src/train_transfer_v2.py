"""
==============================================================================
TRAIN_TRANSFER_V2.PY - Optimized Transfer Learning
Strategy: Progressive unfreezing + stronger regularization
==============================================================================
"""

import os, json, numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger
from datetime import datetime
import matplotlib.pyplot as plt

# Config
DATASET_PATH = r"C:\Users\micro\Downloads\dataset_animal_multiclass\raw-img"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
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

def create_data_generators():
    """Data generators with augmentation"""
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.3
    )
    
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.3
    )
    
    train_gen = train_datagen.flow_from_directory(
        DATASET_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='training', seed=RANDOM_SEED
    )
    
    val_gen = val_datagen.flow_from_directory(
        DATASET_PATH, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='validation', seed=RANDOM_SEED
    )
    
    print(f"Train: {train_gen.samples}, Val: {val_gen.samples}")
    return train_gen, val_gen


def create_model():
    """EfficientNetB0 with better regularization"""
    
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False
    
    # Add L2 regularization and more Dropout
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        layers.Dense(512, kernel_regularizer=keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(256, kernel_regularizer=keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model, base_model


def train():
    """Two-phase training with careful fine-tuning"""
    
    print("\n" + "="*60)
    print("OPTIMIZED TRANSFER LEARNING - EfficientNetB0")
    print("="*60)
    
    train_gen, val_gen = create_data_generators()
    model, base_model = create_model()
    
    # PHASE 1: Train classifier only
    print("\n--- Phase 1: Training classifier ---")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks1 = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(f'{CHECKPOINT_PATH}transfer_v2_phase1.h5', monitor='val_accuracy', 
                       save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        CSVLogger(f'{HISTORY_PATH}transfer_v2_phase1.csv')
    ]
    
    start_time = datetime.now()
    
    history1 = model.fit(
        train_gen, validation_data=val_gen,
        epochs=15, callbacks=callbacks1,
        workers=2, use_multiprocessing=False, verbose=1
    )
    
    # PHASE 2: Fine-tune top layers only
    print("\n--- Phase 2: Fine-tuning (top layers only) ---")
    
    base_model.trainable = True
    
    # Freeze all BatchNormalization layers
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    
    # Only unfreeze last 30 layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.00005),  # Very low LR
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks2 = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(f'{CHECKPOINT_PATH}transfer_v2_best.h5', monitor='val_accuracy', 
                       save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        CSVLogger(f'{HISTORY_PATH}transfer_v2_phase2.csv')
    ]
    
    history2 = model.fit(
        train_gen, validation_data=val_gen,
        epochs=10, initial_epoch=len(history1.history['loss']),
        callbacks=callbacks2,
        workers=2, use_multiprocessing=False, verbose=1
    )
    
    training_time = datetime.now() - start_time
    
    # Combine history
    history = {}
    for key in history1.history:
        history[key] = history1.history[key] + history2.history[key]
    
    # Save
    model.save(f'{MODEL_SAVE_PATH}transfer_learning_v2.h5')
    
    with open(f'{HISTORY_PATH}transfer_v2_history.json', 'w') as f:
        json.dump({k: [float(x) for x in v] for k, v in history.items()}, f, indent=4)
    
    # Results
    best_acc = max(history['val_accuracy'])
    print(f"\n{'='*60}")
    print(f"Best Val Accuracy: {best_acc:.4f}")
    print(f"Training Time: {training_time}")
    print(f"Model saved: {MODEL_SAVE_PATH}transfer_learning_v2.h5")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history['accuracy'], label='Train')
    axes[0].plot(history['val_accuracy'], label='Val')
    axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(history['loss'], label='Train')
    axes[1].plot(history['val_loss'], label='Val')
    axes[1].set_title('Loss'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/figures/transfer_v2_training.png', dpi=150)
    plt.show()
    
    return model, history


if __name__ == "__main__":
    model, history = train()