"""
Konfigurasi terpusat untuk Animal Classification Project
"""
import os
import pickle
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras

# Base paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
SAVED_MODELS_DIR = MODELS_DIR / "saved_models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
HISTORY_DIR = MODELS_DIR / "history"
DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"

# Model configurations
MODEL_PATHS = {
    'baseline_cnn': SAVED_MODELS_DIR / "baseline_cnn.h5",
    'improved_cnn': SAVED_MODELS_DIR / "improved_cnn.h5",
    'transfer_learning': SAVED_MODELS_DIR / "transfer_learning.h5",
}

CHECKPOINT_PATHS = {
    'baseline_best': CHECKPOINTS_DIR / "baseline_cnn_best.h5",
    'improved_best': CHECKPOINTS_DIR / "improved_best.h5",
    'transfer_best': CHECKPOINTS_DIR / "transfer_best.h5",
    'transfer_v2_phase1': CHECKPOINTS_DIR / "transfer_v2_phase1.h5",
}

# Class configuration
CLASS_INDICES_PATH = MODELS_DIR / "class_indices.pkl"

def load_class_names():
    """Load class names dari class_indices.pkl"""
    if not CLASS_INDICES_PATH.exists():
        raise FileNotFoundError(f"❌ class_indices.pkl tidak ditemukan di {CLASS_INDICES_PATH}")
    
    with open(CLASS_INDICES_PATH, 'rb') as f:
        class_indices = pickle.load(f)
    
    # Convert dict ke list dengan urutan yang benar
    class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
    return class_names, class_indices

# Load class names
try:
    CLASS_NAMES, CLASS_INDICES = load_class_names()
    NUM_CLASSES = len(CLASS_NAMES)
    print(f"✅ Config loaded: {NUM_CLASSES} classes detected")
    print(f"   Classes: {CLASS_NAMES}")
except Exception as e:
    print(f"❌ Error loading class names: {e}")
    CLASS_NAMES = ['cane', 'cavallo', 'elefante', 'farfalla', 'gallina', 'gatto', 'mucca', 'pecora', 'ragno', 'scoiattolo']
    CLASS_INDICES = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    NUM_CLASSES = len(CLASS_NAMES)

# Default image size
DEFAULT_IMAGE_SIZE = (224, 224)

def get_model_input_size(model_path):
    """Deteksi input size dari model secara otomatis"""
    try:
        model = keras.models.load_model(model_path, compile=False)
        input_shape = model.input_shape
        del model  # Clear memory
        keras.backend.clear_session()
        return (input_shape[1], input_shape[2])
    except Exception as e:
        print(f"⚠️ Tidak bisa deteksi input size: {e}")
        return DEFAULT_IMAGE_SIZE

# Auto-detect image sizes dari model yang tersedia
IMAGE_SIZES = {}
for model_name, model_path in MODEL_PATHS.items():
    if model_path.exists():
        IMAGE_SIZES[model_name] = get_model_input_size(model_path)
        print(f"   {model_name}: {IMAGE_SIZES[model_name]}")
    else:
        IMAGE_SIZES[model_name] = DEFAULT_IMAGE_SIZE

# Class labels dalam bahasa Indonesia
CLASS_LABELS_ID = {
    'cane': 'Anjing',
    'cavallo': 'Kuda',
    'elefante': 'Gajah',
    'farfalla': 'Kupu-kupu',
    'gallina': 'Ayam',
    'gatto': 'Kucing',
    'mucca': 'Sapi',
    'pecora': 'Domba',
    'ragno': 'Laba-laba',
    'scoiattolo': 'Tupai'
}

# Preprocessing configurations
PREPROCESSING = {
    'rescale': 1./255,
}

# Streamlit configurations
STREAMLIT_DIR = BASE_DIR / "streamlit"
STREAMLIT_ASSETS = STREAMLIT_DIR / "assets"
STREAMLIT_DATA = STREAMLIT_DIR / "data"

# Create directories if not exists
for dir_path in [RESULTS_DIR, STREAMLIT_ASSETS, STREAMLIT_DATA]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Print config summary
if __name__ == "__main__":
    print(f"\n📁 Configuration Summary:")
    print(f"   Base Directory: {BASE_DIR}")
    print(f"   Models Directory: {MODELS_DIR}")
    print(f"   Available Models: {[k for k, v in MODEL_PATHS.items() if v.exists()]}")
    print(f"   Available Checkpoints: {[k for k, v in CHECKPOINT_PATHS.items() if v.exists()]}")
    print(f"   Image Sizes: {IMAGE_SIZES}")