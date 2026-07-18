"""
==============================================================================
TRAIN_IMPROVED.PY - Improved CNN with proven techniques
Animal Classification Project
==============================================================================
"""

import os, json, numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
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
    """Data generators with moderate augmentation"""
    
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


def create_improved_cnn():
    """
    Improved CNN architecture
    - Deeper than baseline
    - More filters
    - Moderate dropout (not too aggressive)
    - No L2 regularization (BatchNorm is enough)
    """
    
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', input_shape=(224, 224, 3)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.ReLU(),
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
        layers.Dropout(0.4),
        
        # Classifier
        layers.GlobalAveragePooling2D(),
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.4),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model


def train():
    """Train improved CNN"""
    
    print("\n" + "="*60)
    print("IMPROVED CNN TRAINING")
    print("="*60)
    
    train_gen, val_gen = create_data_generators()
    model = create_improved_cnn()
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
        ModelCheckpoint(f'{CHECKPOINT_PATH}improved_best.h5', monitor='val_accuracy',
                       save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1),
        CSVLogger(f'{HISTORY_PATH}improved_history.csv')
    ]
    
    start_time = datetime.now()
    
    history = model.fit(
        train_gen, validation_data=val_gen,
        epochs=40, callbacks=callbacks,
        workers=2, use_multiprocessing=False, verbose=1
    )
    
    training_time = datetime.now() - start_time
    
    # Save
    model.save(f'{MODEL_SAVE_PATH}improved_cnn.h5')
    
    with open(f'{HISTORY_PATH}improved_history.json', 'w') as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=4)
    
    # Results
    best_acc = max(history.history['val_accuracy'])
    best_epoch = np.argmax(history.history['val_accuracy']) + 1
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"Best Val Accuracy: {best_acc:.4f} (Epoch {best_epoch})")
    print(f"Final Train Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Training Time: {training_time}")
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val', linewidth=2)
    axes[0].set_title(f'Accuracy (Best: {best_acc:.2%})'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val', linewidth=2)
    axes[1].set_title('Loss'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/figures/improved_training.png', dpi=150)
    plt.show()
    
    return model, history


if __name__ == "__main__":
    model, history = train()