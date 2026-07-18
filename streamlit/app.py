"""
Animal Classification - Streamlit App
"""
import streamlit as st
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import pandas as pd
import time
import os

# Setup path
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

# Import config
from src.config import CLASS_NAMES, CLASS_LABELS_ID, CLASS_INDICES, STREAMLIT_DATA

# Page config HARUS di paling atas setelah import
st.set_page_config(
    page_title="🐾 Animal Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import modul lokal
from utils import (
    ModelLoader, predict_image, save_prediction_history,
    load_prediction_history, get_class_emoji
)

# Coba import plotly
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    st.warning("Plotly tidak terinstall. Grafik tidak akan ditampilkan.")

# Coba import gradcam
try:
    from gradcam import make_gradcam_heatmap, display_gradcam, find_last_conv_layer
    GRADCAM_AVAILABLE = True
except Exception as e:
    GRADCAM_AVAILABLE = False
    st.warning(f"Grad-CAM tidak tersedia: {e}")

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 20px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
        text-align: center;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
        font-size: 1.3rem;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
        font-size: 1.3rem;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
        font-size: 1.3rem;
    }
    .emoji-large {
        font-size: 4rem;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_loader' not in st.session_state:
    st.session_state.model_loader = ModelLoader()
if 'history' not in st.session_state:
    st.session_state.history = load_prediction_history()
if 'current_prediction' not in st.session_state:
    st.session_state.current_prediction = None
if 'current_image' not in st.session_state:
    st.session_state.current_image = None

def main():
    # Header
    st.markdown('<p class="main-header">🐾 Animal Classification</p>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem;">Klasifikasi 10 Jenis Hewan menggunakan Deep Learning</p>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection
        model_name = st.selectbox(
            "Pilih Model",
            ['improved_cnn', 'baseline_cnn', 'transfer_learning'],
            index=0,
            help="Pilih model yang akan digunakan untuk prediksi"
        )
        
        # Load model button
        if st.button("🔄 Load Model", use_container_width=True):
            with st.spinner("Loading model..."):
                try:
                    model = st.session_state.model_loader.load_model(model_name)
                    image_size = st.session_state.model_loader.get_image_size()
                    st.success(f"✅ Model loaded! Input size: {image_size}")
                except Exception as e:
                    st.error(f"❌ Error loading model: {e}")
        
        st.divider()
        
        # Grad-CAM option
        show_gradcam = st.checkbox("🎯 Tampilkan Grad-CAM", value=False,
                                   help="Visualisasi area yang mempengaruhi prediksi")
        
        st.divider()
        
        # Class information
        st.subheader("📋 10 Kelas Hewan")
        for class_name in CLASS_NAMES:
            emoji = get_class_emoji(class_name)
            label_id = CLASS_LABELS_ID[class_name]
            st.markdown(f"{emoji} **{label_id}** ({class_name})")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📸 Upload Gambar")
        
        uploaded_file = st.file_uploader(
            "Drag & drop atau klik untuk upload",
            type=['jpg', 'jpeg', 'png'],
            help="Support: JPG, JPEG, PNG"
        )
        
        image = None
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Gambar yang diupload", use_column_width=True)
            except Exception as e:
                st.error(f"Error membuka gambar: {e}")
        
        if image is None:
            st.info("👆 Upload gambar hewan untuk memulai prediksi")
            
            # Tampilkan emoji class
            st.subheader("Contoh Hewan:")
            sample_cols = st.columns(5)
            for i, class_name in enumerate(CLASS_NAMES[:5]):
                with sample_cols[i]:
                    emoji = get_class_emoji(class_name)
                    st.markdown(f'<p class="emoji-large">{emoji}</p>', unsafe_allow_html=True)
                    st.caption(CLASS_LABELS_ID[class_name])
    
    with col2:
        st.subheader("🔮 Hasil Prediksi")
        
        if image is not None and st.session_state.model_loader.current_model is not None:
            # Predict button
            if st.button("🔍 Prediksi", type="primary", use_container_width=True):
                with st.spinner("Menganalisis gambar..."):
                    try:
                        # Get image size
                        image_size = st.session_state.model_loader.get_image_size()
                        model = st.session_state.model_loader.current_model
                        
                        # Predict
                        prediction = predict_image(model, image, image_size)
                        st.session_state.current_prediction = prediction
                        st.session_state.current_image = image
                        
                        # Save history
                        save_prediction_history(prediction)
                        st.session_state.history = load_prediction_history()
                        
                        st.success("✅ Prediksi berhasil!")
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
            
            # Display prediction if available
            if st.session_state.current_prediction is not None:
                pred = st.session_state.current_prediction
                emoji = get_class_emoji(pred['class_name'])
                confidence = pred['confidence']
                
                # Confidence level
                if confidence > 0.8:
                    conf_class = "confidence-high"
                    conf_label = "🔴 Tinggi"
                elif confidence > 0.5:
                    conf_class = "confidence-medium"
                    conf_label = "🟡 Sedang"
                else:
                    conf_class = "confidence-low"
                    conf_label = "🔴 Rendah"
                
                # Display prediction box
                st.markdown(f"""
                <div class="prediction-box">
                    <h2>{emoji} {pred['class_name_id']}</h2>
                    <p>Confidence: <span class="{conf_class}">{confidence:.1%}</span></p>
                    <p>Level: {conf_label}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Top 3 predictions
                if PLOTLY_AVAILABLE:
                    st.subheader("📊 Top 3 Prediksi")
                    
                    top3_data = pd.DataFrame([
                        {
                            'Class': f"{get_class_emoji(p['class'])} {p['class_id']}",
                            'Confidence': p['confidence'] * 100
                        }
                        for p in pred['top3']
                    ])
                    
                    fig = px.bar(
                        top3_data,
                        x='Confidence',
                        y='Class',
                        orientation='h',
                        color='Confidence',
                        color_continuous_scale='Blues',
                        text='Confidence'
                    )
                    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                    fig.update_layout(
                        xaxis_range=[0, 100],
                        height=250,
                        showlegend=False,
                        margin=dict(l=0, r=0, t=20, b=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Grad-CAM
                if show_gradcam and GRADCAM_AVAILABLE:
                    st.subheader("🎯 Grad-CAM Visualization")
                    try:
                        last_conv = find_last_conv_layer(st.session_state.model_loader.current_model)
                        if last_conv:
                            with st.spinner("Generating..."):
                                from utils import preprocess_image
                                img_array = preprocess_image(image, image_size)
                                pred_idx = CLASS_INDICES[pred['class_name']]
                                heatmap = make_gradcam_heatmap(img_array, model, last_conv, pred_index=pred_idx)
                                superimposed = display_gradcam(image, heatmap)
                                st.image(superimposed, caption="Area penting untuk prediksi", use_column_width=True)
                    except Exception as e:
                        st.warning(f"Grad-CAM error: {e}")
        else:
            if image is not None and st.session_state.model_loader.current_model is None:
                st.warning("⚠️ Silakan load model terlebih dahulu di sidebar!")
            else:
                st.info("Hasil prediksi akan muncul di sini")
    
    # History
    st.divider()
    st.subheader("📜 History Prediksi")
    
    if len(st.session_state.history) > 0:
        history_df = pd.DataFrame(st.session_state.history)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(
                history_df[['timestamp', 'prediction', 'confidence']].tail(10),
                use_container_width=True,
                hide_index=True
            )
        
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            history_file = STREAMLIT_DATA / "prediction_history.json"
            if history_file.exists():
                history_file.unlink()
            st.rerun()
    else:
        st.info("Belum ada history prediksi")

if __name__ == "__main__":
    main()