"""
Convert TensorFlow .h5 models ke ONNX format
"""
import os
import sys
from pathlib import Path
import tensorflow as tf
import tf2onnx
import onnx

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import MODEL_PATHS, SAVED_MODELS_DIR

def convert_model(model_name: str):
    """Convert single model ke ONNX"""
    h5_path = MODEL_PATHS[model_name]
    onnx_path = SAVED_MODELS_DIR / f"{model_name}.onnx"
    
    if not h5_path.exists():
        print(f"❌ Model tidak ditemukan: {h5_path}")
        return
    
    print(f"\n{'='*50}")
    print(f"Converting: {model_name}")
    print(f"  Input: {h5_path}")
    print(f"  Output: {onnx_path}")
    
    # Load model
    print("  Loading model...")
    model = tf.keras.models.load_model(h5_path, compile=False)
    
    # Convert
    print("  Converting to ONNX...")
    spec = (tf.TensorSpec(model.input_shape, tf.float32, name="input"),)
    model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
    
    # Save
    onnx.save_model(model_proto, str(onnx_path))
    
    # Verify
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    
    print(f"✅ Converted: {onnx_path}")
    print(f"   Size: {onnx_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    return onnx_path

def main():
    print("="*60)
    print("🔄 CONVERT MODELS TO ONNX")
    print("="*60)
    
    models = ['baseline_cnn', 'improved_cnn', 'transfer_learning']
    
    for model_name in models:
        try:
            convert_model(model_name)
        except Exception as e:
            print(f"❌ Error converting {model_name}: {e}")
    
    print(f"\n✅ Selesai! Model ONNX disimpan di: {SAVED_MODELS_DIR}")
    print("\n📤 Upload file .onnx ke Google Drive untuk Streamlit Cloud")

if __name__ == "__main__":
    main()