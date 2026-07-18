"""
Utility functions untuk Streamlit App - ONNX Version
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import json
import os
from datetime import datetime
import streamlit as st
import onnxruntime as ort

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from src.config import *

# Google Drive File IDs untuk model ONNX
GDRIVE_FILE_IDS = {
    'baseline_cnn': '1xhiPLXBv2YLeyHBEMSIXAwlac9eGgftM',
    'improved_cnn': '1rO5U9RqxUFPz4890j7aj0YMaT-py58oH',
    'transfer_learning': '1Iebh8s7ivP-m4IqdJDwuoy0hRcXHxJvO',
}

@st.cache_resource
def download_model_from_gdrive(model_name: str) -> str:
    """Download model ONNX dari Google Drive"""
    import gdown
    
    onnx_path = MODEL_PATHS[model_name].with_suffix('.onnx')
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not onnx_path.exists():
        file_id = GDRIVE_FILE_IDS.get(model_name)
        if not file_id:
            st.error(f"❌ File ID tidak ditemukan untuk {model_name}")
            return None
        
        with st.spinner(f"📥 Downloading {model_name}.onnx..."):
            try:
                url = f"https://drive.google.com/uc?id={file_id}"
                gdown.download(url, str(onnx_path), quiet=False)
                st.success(f"✅ {model_name}.onnx downloaded!")
            except Exception as e:
                st.error(f"❌ Gagal download: {e}")
                return None
    
    return str(onnx_path)

class ModelLoader:
    """Class untuk load dan manage ONNX model"""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
        self.current_model_name = None
        self.image_sizes = {}
    
    def load_model(self, model_name: str = 'improved_cnn'):
        """Load ONNX model"""
        if model_name not in self.models:
            onnx_path = download_model_from_gdrive(model_name)
            
            if onnx_path and os.path.exists(onnx_path):
                session = ort.InferenceSession(onnx_path)
                self.models[model_name] = session
                
                input_shape = session.get_inputs()[0].shape
                self.image_sizes[model_name] = (input_shape[1], input_shape[2])
                
                print(f"✅ {model_name} loaded! Input: {self.image_sizes[model_name]}")
            else:
                raise FileNotFoundError(f"Model {model_name} tidak ditemukan")
        
        self.current_model = self.models[model_name]
        self.current_model_name = model_name
        return self.current_model
    
    def get_image_size(self) -> tuple:
        if self.current_model_name and self.current_model_name in self.image_sizes:
            return self.image_sizes[self.current_model_name]
        return DEFAULT_IMAGE_SIZE

def preprocess_image(image: Image.Image, target_size: tuple) -> np.ndarray:
    """Preprocess image untuk ONNX inference"""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    image = image.resize(target_size)
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def softmax(x):
    """Softmax function"""
    exp_x = np.exp(x - np.max(x))
    return exp_x / exp_x.sum()

def predict_image(session: ort.InferenceSession, image: Image.Image, image_size: tuple) -> dict:
    """Predict dengan ONNX Runtime"""
    processed = preprocess_image(image, image_size)
    
    input_name = session.get_inputs()[0].name
    predictions = session.run(None, {input_name: processed})[0][0]
    
    # Apply softmax
    predictions = softmax(predictions)
    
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
    history_file = STREAMLIT_DATA / "prediction_history.json"
    if history_file.exists():
        with open(history_file, 'r') as f:
            history = json.load(f)
    else:
        history = []
    
    history.append({
        'timestamp': datetime.now().isoformat(),
        'image_path': image_path,
        'prediction': prediction['class_name_id'],
        'confidence': prediction['confidence'],
        'top3': prediction['top3']
    })
    
    if len(history) > 50:
        history = history[-50:]
    
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=2)

def load_prediction_history() -> list:
    history_file = STREAMLIT_DATA / "prediction_history.json"
    if history_file.exists():
        with open(history_file, 'r') as f:
            return json.load(f)
    return []

def get_class_emoji(class_name: str) -> str:
    emoji_map = {
        'cane': '🐕', 'cavallo': '🐴', 'elefante': '🐘',
        'farfalla': '🦋', 'gallina': '🐔', 'gatto': '🐱',
        'mucca': '🐄', 'pecora': '🐑', 'ragno': '🕷️', 'scoiattolo': '🐿️'
    }
    return emoji_map.get(class_name, '🤔')