"""
Script Testing dan Evaluasi Model
Fungsi:
1. Load model (.h5)
2. Predict single image
3. Batch prediction
4. Visualisasi hasil
5. Evaluasi model pada test set
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Tuple, Dict, Union, List
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import cv2
from PIL import Image
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path(__file__).parent))

# Import config dengan try-except untuk debugging
try:
    from config import *
    print(f"✅ Config loaded: {NUM_CLASSES} classes detected")
    print(f"   Classes: {CLASS_NAMES}")
except Exception as e:
    print(f"❌ Error importing config: {e}")
    raise

class ModelTester:
    """Class untuk testing dan evaluasi model"""
    
    def __init__(self, model_name: str = 'improved_cnn'):
        """
        Inisialisasi ModelTester
        
        Parameters:
        -----------
        model_name : str
            Nama model ('baseline_cnn', 'improved_cnn', 'transfer_learning')
        """
        self.model_name = model_name
        self.model_path = MODEL_PATHS.get(model_name)
        
        # Get checkpoint path
        checkpoint_key = f"{model_name.replace('_cnn', '')}_best"
        self.checkpoint_path = CHECKPOINT_PATHS.get(checkpoint_key)
        
        # Get image size dari config
        self.image_size = IMAGE_SIZES.get(model_name, DEFAULT_IMAGE_SIZE)
        
        self.model = None
        self.history = None
        
        # Validasi model path
        if self.model_path is None:
            raise ValueError(f"❌ Model '{model_name}' tidak dikenal")
        
        if not self.model_path.exists():
            print(f"⚠️ Model tidak ditemukan di {self.model_path}")
            if self.checkpoint_path and self.checkpoint_path.exists():
                self.model_path = self.checkpoint_path
                self.image_size = IMAGE_SIZES.get(checkpoint_key, DEFAULT_IMAGE_SIZE)
                print(f"   ✅ Menggunakan checkpoint: {self.checkpoint_path}")
            else:
                raise FileNotFoundError(f"❌ Model tidak ditemukan: {self.model_path}")
        
        print(f"\n{'='*60}")
        print(f"🔍 Model Tester Initialized")
        print(f"   Model: {model_name}")
        print(f"   Image Size: {self.image_size}")
        print(f"   Model Path: {self.model_path}")
        print(f"{'='*60}\n")
        
    def load_model(self, use_checkpoint: bool = False) -> keras.Model:
        """Load model dari saved_models atau checkpoints"""
        if use_checkpoint and self.checkpoint_path and self.checkpoint_path.exists():
            model_path = self.checkpoint_path
            self.image_size = IMAGE_SIZES.get(
                f"{self.model_name.replace('_cnn', '')}_best", DEFAULT_IMAGE_SIZE
            )
        else:
            model_path = self.model_path
        
        if not model_path.exists():
            raise FileNotFoundError(f"❌ Model tidak ditemukan: {model_path}")
        
        try:
            print(f"📥 Loading model dari: {model_path.name}")
            self.model = keras.models.load_model(model_path, compile=False)
            
            # Update image size berdasarkan model yang diload
            actual_input_size = (self.model.input_shape[1], self.model.input_shape[2])
            if actual_input_size != self.image_size:
                print(f"⚠️ Image size disesuaikan: {self.image_size} -> {actual_input_size}")
                self.image_size = actual_input_size
            
            print(f"✅ Model loaded!")
            print(f"   Input shape: {self.model.input_shape}")
            print(f"   Output shape: {self.model.output_shape}")
            print(f"   Using image size: {self.image_size}")
            return self.model
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def load_history(self) -> Dict:
        """Load training history"""
        possible_names = [
            f"{self.model_name.replace('_cnn', '')}_history.json",
            f"{self.model_name}_history.json",
        ]
        
        for hist_name in possible_names:
            history_file = HISTORY_DIR / hist_name
            if history_file.exists():
                with open(history_file, 'r') as f:
                    self.history = json.load(f)
                print(f"✅ History loaded: {history_file.name}")
                return self.history
        
        print(f"⚠️ History tidak ditemukan")
        return None
    
    def preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """Preprocess image untuk inference"""
        # Load image jika path diberikan
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"❌ Image not found: {image}")
            img = cv2.imread(image)
            if img is None:
                raise ValueError(f"❌ Cannot read image: {image}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            img = np.array(image.convert('RGB'))
        else:
            img = image.copy() if isinstance(image, np.ndarray) else np.array(image)
        
        # Resize ke ukuran yang sesuai dengan model
        if img.shape[:2] != self.image_size:
            img = cv2.resize(img, self.image_size)
        
        # Normalize
        img = img.astype('float32') / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def predict_single(self, image: Union[str, np.ndarray], verbose: int = 0) -> Dict:
        """Predict single image"""
        if self.model is None:
            self.load_model()
        
        # Preprocess
        processed_img = self.preprocess_image(image)
        
        # Predict
        predictions = self.model.predict(processed_img, verbose=verbose)
        
        # Get top 3
        top_3_idx = np.argsort(predictions[0])[-3:][::-1]
        top_3_scores = predictions[0][top_3_idx]
        top_3_labels = [CLASS_NAMES[i] for i in top_3_idx]
        top_3_labels_id = [CLASS_LABELS_ID.get(label, label) for label in top_3_labels]
        
        # Get predicted class
        pred_idx = np.argmax(predictions[0])
        
        result = {
            'predicted_class': CLASS_NAMES[pred_idx],
            'predicted_class_id': CLASS_LABELS_ID.get(CLASS_NAMES[pred_idx], CLASS_NAMES[pred_idx]),
            'confidence': float(predictions[0][pred_idx]),
            'top_3': {
                'labels': top_3_labels,
                'labels_id': top_3_labels_id,
                'scores': [float(s) for s in top_3_scores]
            },
            'all_probabilities': predictions[0].tolist()
        }
        
        return result
    
    def predict_batch(self, image_paths: List[str]) -> pd.DataFrame:
        """Predict batch of images"""
        results = []
        
        print(f"\n📊 Predicting {len(image_paths)} images...")
        for i, img_path in enumerate(image_paths, 1):
            try:
                result = self.predict_single(img_path)
                result['image_path'] = str(img_path)
                results.append(result)
                print(f"   [{i}/{len(image_paths)}] {os.path.basename(img_path)}: "
                      f"{result['predicted_class_id']} ({result['confidence']:.1%})")
            except Exception as e:
                print(f"   [{i}/{len(image_paths)}] ❌ Error: {os.path.basename(img_path)} - {e}")
        
        return pd.DataFrame(results)
    
    def evaluate_on_directory(self, test_dir: str) -> Tuple[Dict, List, List, List]:
        """Evaluate model pada directory test set"""
        if self.model is None:
            self.load_model()
        
        y_true = []
        y_pred = []
        image_paths = []
        
        print(f"\n📊 Evaluasi pada: {test_dir}")
        
        for class_name in CLASS_NAMES:
            class_dir = Path(test_dir) / class_name
            if not class_dir.exists():
                print(f"   ⚠️ Directory tidak ada: {class_dir}")
                continue
            
            # Get all images
            images = (list(class_dir.glob('*.jpg')) + 
                     list(class_dir.glob('*.jpeg')) + 
                     list(class_dir.glob('*.png')))
            print(f"   📁 {class_name}: {len(images)} images")
            
            for img_path in images:
                try:
                    result = self.predict_single(str(img_path))
                    y_true.append(class_name)
                    y_pred.append(result['predicted_class'])
                    image_paths.append(str(img_path))
                except Exception as e:
                    print(f"      ❌ Error: {img_path.name} - {e}")
        
        if len(y_true) == 0:
            print("❌ Tidak ada gambar yang berhasil diproses!")
            return None, [], [], []
        
        # Hitung metrik
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
        cm = confusion_matrix(y_true, y_pred)
        
        evaluation_results = {
            'model_name': self.model_name,
            'accuracy': float(accuracy),
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'total_samples': len(y_true),
            'timestamp': datetime.now().isoformat()
        }
        
        # Print results
        print(f"\n{'='*60}")
        print(f"📈 Hasil Evaluasi")
        print(f"{'='*60}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Total Samples: {len(y_true)}")
        print(f"\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
        
        return evaluation_results, y_true, y_pred, image_paths
    
    def plot_confusion_matrix(self, y_true: List, y_pred: List, save: bool = True):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        # Gunakan label Indonesia
        display_labels = [CLASS_LABELS_ID.get(c, c) for c in CLASS_NAMES]
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=display_labels,
                   yticklabels=display_labels)
        plt.title(f'Confusion Matrix - {self.model_name}', fontsize=16)
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save:
            save_path = RESULTS_DIR / "figures" / f"confusion_matrix_{self.model_name}.png"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 Saved: {save_path}")
        
        plt.show()
    
    def plot_prediction(self, image: Union[str, np.ndarray], save: bool = False) -> Dict:
        """Visualisasi prediksi single image"""
        result = self.predict_single(image)
        
        # Load image untuk display
        if isinstance(image, str):
            img = cv2.imread(image)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image, np.ndarray):
            img = image.copy()
        else:
            img = np.array(image)
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Show image
        ax1.imshow(img)
        ax1.axis('off')
        
        # Add prediction text
        pred_class = result['predicted_class_id']
        confidence = result['confidence']
        color = 'green' if confidence > 0.7 else 'orange' if confidence > 0.5 else 'red'
        ax1.set_title(f'{pred_class}\nConfidence: {confidence:.1%}', 
                      color=color, fontsize=14, fontweight='bold')
        
        # Bar chart top-3
        top_labels = result['top_3']['labels_id']
        top_scores = result['top_3']['scores']
        colors = ['green' if i == 0 else 'lightblue' for i in range(len(top_labels))]
        
        bars = ax2.barh(range(len(top_labels)), top_scores, color=colors)
        ax2.set_yticks(range(len(top_labels)))
        ax2.set_yticklabels(top_labels)
        ax2.set_xlabel('Confidence Score', fontsize=12)
        ax2.set_title('Top 3 Predictions', fontsize=14, fontweight='bold')
        ax2.set_xlim([0, 1])
        
        # Add value labels
        for bar, score in zip(bars, top_scores):
            ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{score:.1%}', va='center', fontsize=11)
        
        plt.tight_layout()
        
        if save:
            save_path = RESULTS_DIR / "figures" / f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 Saved: {save_path}")
        
        plt.show()
        
        return result
    
    def save_evaluation_results(self, results: Dict, filename: str = None):
        """Save evaluation results ke JSON"""
        if filename is None:
            filename = f"evaluation_{self.model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        save_dir = RESULTS_DIR / "evaluations"
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / filename
        
        with open(save_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"💾 Hasil evaluasi disimpan: {save_path}")
        return save_path


def main():
    """Main function untuk testing"""
    print("="*60)
    print("🐾 ANIMAL CLASSIFICATION - MODEL TESTING")
    print("="*60)
    
    # 1. Test improved_cnn
    print("\n[1/3] Testing improved_cnn...")
    tester = ModelTester(model_name='improved_cnn')
    tester.load_model()
    
    # 2. Test single prediction
    print("\n[2/3] Single Image Prediction Test...")
    
    # Cari sample image dari dataset/raw
    sample_found = False
    if RAW_DIR.exists():
        for class_name in CLASS_NAMES[:3]:  # Coba 3 class pertama
            class_dir = RAW_DIR / class_name
            if class_dir.exists():
                images = (list(class_dir.glob('*.jpg')) + 
                         list(class_dir.glob('*.jpeg')) + 
                         list(class_dir.glob('*.png')))
                if images:
                    sample_image = str(images[0])
                    print(f"📷 Sample: {os.path.basename(sample_image)}")
                    result = tester.plot_prediction(sample_image, save=True)
                    
                    print(f"\n📊 Detail Prediksi:")
                    print(f"   Class: {result['predicted_class_id']}")
                    print(f"   Confidence: {result['confidence']:.4f}")
                    print(f"   Top 3:")
                    for i, (label, score) in enumerate(zip(result['top_3']['labels_id'], 
                                                          result['top_3']['scores'])):
                        print(f"      {i+1}. {label}: {score:.4f}")
                    sample_found = True
                    break
        if not sample_found:
            print("⚠️ Tidak ada sample image ditemukan")
    else:
        print(f"⚠️ Dataset directory tidak ditemukan: {RAW_DIR}")
        print("   Mencoba test dengan numpy array...")
        
        # Test dengan dummy image
        dummy_img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        result = tester.predict_single(dummy_img)
        print(f"✅ Dummy test berhasil")
        print(f"   Predicted: {result['predicted_class_id']}")
        print(f"   Confidence: {result['confidence']:.4f}")
    
    # 3. Summary
    print(f"\n{'='*60}")
    print(f"✅ Testing selesai!")
    print(f"{'='*60}")
    print(f"\n📌 Model siap digunakan untuk:")
    print(f"   1. Streamlit app")
    print(f"   2. Batch inference")
    print(f"   3. API deployment")
    print(f"\n📁 File yang dihasilkan:")
    print(f"   - src/config.py (konfigurasi)")
    print(f"   - src/test_model.py (testing script)")


if __name__ == "__main__":
    main()