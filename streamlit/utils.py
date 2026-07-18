"""
Utility functions untuk Streamlit App
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import tensorflow as tf
from tensorflow import keras
from datetime import datetime
import json
import os

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from src.config import *

class ModelLoader:
    """Class untuk load dan manage model"""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
        self.current_model_name = None
        
    def load_model(self, model_name: str = 'improved_cnn') -> keras.Model:
        """Load model dan cache"""
        if model_name not in self.models:
            model_path = MODEL_PATHS.get(model_name)
            if model_path and model_path.exists():
                print(f"Loading {model_name}...")
                self.models[model_name] = keras.models.load_model(model_path, compile=False)
                print(f"✅ {model_name} loaded!")
            else:
                raise FileNotFoundError(f"Model {model_name} tidak ditemukan")
        
        self.current_model = self.models[model_name]
        self.current_model_name = model_name
        return self.current_model
    
    def get_image_size(self) -> tuple:
        """Get input size dari current model"""
        if self.current_model:
            return (self.current_model.input_shape[1], self.current_model.input_shape[2])
        return DEFAULT_IMAGE_SIZE

def preprocess_image(image: Image.Image, target_size: tuple) -> np.ndarray:
    """
    Preprocess image untuk model
    
    Parameters:
    -----------
    image : PIL.Image
        Input image
    target_size : tuple
        Target size (width, height)
    
    Returns:
    --------
    np.ndarray : Preprocessed image (1, H, W, C)
    """
    # Convert ke RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize
    image = image.resize(target_size)
    
    # Convert ke array dan normalize
    img_array = np.array(image, dtype=np.float32) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_image(model: keras.Model, image: Image.Image, image_size: tuple) -> dict:
    """
    Predict single image
    
    Returns:
    --------
    dict : {
        'class_name': str,
        'class_name_id': str,
        'confidence': float,
        'all_probs': dict,
        'top3': list
    }
    """
    # Preprocess
    processed = preprocess_image(image, image_size)
    
    # Predict
    predictions = model.predict(processed, verbose=0)[0]
    
    # Get top 3
    top3_idx = np.argsort(predictions)[-3:][::-1]
    
    result = {
        'class_name': CLASS_NAMES[np.argmax(predictions)],
        'class_name_id': CLASS_LABELS_ID[CLASS_NAMES[np.argmax(predictions)]],
        'confidence': float(np.max(predictions)),
        'all_probs': {
            CLASS_NAMES[i]: float(predictions[i]) 
            for i in range(len(CLASS_NAMES))
        },
        'top3': [
            {
                'class': CLASS_NAMES[idx],
                'class_id': CLASS_LABELS_ID[CLASS_NAMES[idx]],
                'confidence': float(predictions[idx])
            }
            for idx in top3_idx
        ]
    }
    
    return result

def save_prediction_history(prediction: dict, image_path: str = None):
    """Save prediction history ke JSON"""
    history_file = STREAMLIT_DATA / "prediction_history.json"
    
    # Load existing history
    if history_file.exists():
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = []
    
    # Add new prediction
    history.append({
        'timestamp': datetime.now().isoformat(),
        'image_path': image_path,
        'prediction': prediction['class_name_id'],
        'confidence': prediction['confidence'],
        'top3': prediction['top3']
    })
    
    # Keep only last 50 predictions
    if len(history) > 50:
        history = history[-50:]
    
    # Save
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)

def load_prediction_history() -> list:
    """Load prediction history"""
    history_file = STREAMLIT_DATA / "prediction_history.json"
    
    if history_file.exists():
        with open(history_file, 'r') as f:
            return json.load(f)
    return []

def get_class_emoji(class_name: str) -> str:
    """Get emoji untuk setiap class"""
    emoji_map = {
        'cane': '🐕',
        'cavallo': '🐴',
        'elefante': '🐘',
        'farfalla': '🦋',
        'gallina': '🐔',
        'gatto': '🐱',
        'mucca': '🐄',
        'pecora': '🐑',
        'ragno': '🕷️',
        'scoiattolo': '🐿️'
    }
    return emoji_map.get(class_name, '🤔')