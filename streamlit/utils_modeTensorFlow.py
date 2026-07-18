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
import streamlit as st

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from src.config import *

# Google Drive File IDs
GDRIVE_FILE_IDS = {
    'baseline_cnn': '1A1Bk4lbTxqeNKFIJen03MHRufpmYjMOs',  # GANTI dengan file ID asli
    'improved_cnn': '1WCMd7YLJd5U6nua0RHJmOHE44HvHPAnb',  # GANTI dengan file ID asli
    'transfer_learning': '1gq9le01MJTrfcpd8TABRwSsFI_zNQ6F_',  # GANTI dengan file ID asli
}

@st.cache_resource
def download_model_from_gdrive(model_name: str) -> str:
    """
    Download model dari Google Drive jika belum ada
    
    Parameters:
    -----------
    model_name : str
        Nama model ('baseline_cnn', 'improved_cnn', 'transfer_learning')
    
    Returns:
    --------
    str : Path ke model yang sudah di-download
    """
    import gdown
    
    model_path = MODEL_PATHS[model_name]
    
    # Buat folder jika belum ada
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Download jika belum ada
    if not model_path.exists():
        file_id = GDRIVE_FILE_IDS.get(model_name)
        if not file_id:
            st.error(f"❌ File ID tidak ditemukan untuk {model_name}")
            return None
        
        with st.spinner(f"📥 Downloading {model_name}..."):
            try:
                url = f"https://drive.google.com/uc?id={file_id}"
                gdown.download(url, str(model_path), quiet=False)
                st.success(f"✅ {model_name} downloaded!")
            except Exception as e:
                st.error(f"❌ Gagal download {model_name}: {e}")
                return None
    else:
        st.success(f"✅ {model_name} sudah ada di lokal")
    
    return str(model_path)

class ModelLoader:
    """Class untuk load dan manage model"""
    
    def __init__(self):
        self.models = {}
        self.current_model = None
        self.current_model_name = None
        
    def load_model(self, model_name: str = 'improved_cnn') -> keras.Model:
        """Load model dengan auto-download dari Google Drive"""
        if model_name not in self.models:
            # Download dulu jika belum ada
            model_path = download_model_from_gdrive(model_name)
            
            if model_path and os.path.exists(model_path):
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

# ... (sisanya sama seperti sebelumnya)
# 
@st.cache_resource
def download_model_from_gdrive():
    import gdown
    url = "https://drive.google.com/drive/folders/1NFhrfSjYNlhGAwYbaw_gm16W_t0VJEtl?usp=sharing"
    output = "models/saved_models/improved_cnn.h5"
    if not os.path.exists(output):
        gdown.download(url, output, quiet=False)