"""
Generate Reports untuk Animal Classification Project
- Classification Report
- Confusion Matrix
- Training History
- Model Comparison
"""
import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path(__file__).parent))
from config import *

class ReportGenerator:
    """Class untuk generate reports"""
    
    def __init__(self):
        self.reports_dir = REPORTS_DIR
        self.figures_dir = REPORTS_DIR / "figures"
        self.tables_dir = REPORTS_DIR / "tables"
        
        # Create directories
        for d in [self.reports_dir, self.figures_dir, self.tables_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # Class labels
        self.class_names = CLASS_NAMES
        self.class_labels_id = CLASS_LABELS_ID
    
    def load_all_histories(self) -> Dict:
        """Load semua training history"""
        histories = {}
        
        history_files = {
            'baseline_cnn': HISTORY_DIR / 'baseline_cnn_history.json',
            'improved_cnn': HISTORY_DIR / 'improved_history.json',
            'transfer_learning': HISTORY_DIR / 'transfer_history.json',
        }
        
        for name, path in history_files.items():
            if path.exists():
                with open(path, 'r') as f:
                    histories[name] = json.load(f)
                print(f"✅ Loaded: {name} history")
            else:
                print(f"⚠️ Not found: {path}")
        
        return histories
    
    def plot_training_history(self, history: Dict, model_name: str, save: bool = True):
        """Plot training history (accuracy & loss)"""
        if not history:
            print(f"⚠️ No history data for {model_name}")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        model_title = model_name.replace('_', ' ').title()
        
        # Plot accuracy
        ax1 = axes[0]
        if 'accuracy' in history:
            ax1.plot(history['accuracy'], label='Train Accuracy', linewidth=2, marker='o', markersize=3)
        if 'val_accuracy' in history:
            ax1.plot(history['val_accuracy'], label='Val Accuracy', linewidth=2, marker='s', markersize=3)
        ax1.set_title(f'{model_title} - Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot loss
        ax2 = axes[1]
        if 'loss' in history:
            ax2.plot(history['loss'], label='Train Loss', linewidth=2, marker='o', markersize=3)
        if 'val_loss' in history:
            ax2.plot(history['val_loss'], label='Val Loss', linewidth=2, marker='s', markersize=3)
        ax2.set_title(f'{model_title} - Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            save_path = self.figures_dir / f'training_history_{model_name}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 Saved: {save_path}")
        
        plt.show()
    
    def plot_combined_history(self, histories: Dict, save: bool = True):
        """Plot perbandingan training history semua model"""
        if not histories:
            print("⚠️ No history data available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        colors = {'baseline_cnn': 'blue', 'improved_cnn': 'green', 'transfer_learning': 'orange'}
        
        # Val Accuracy comparison
        ax1 = axes[0, 0]
        for name, history in histories.items():
            if 'val_accuracy' in history:
                label = name.replace('_', ' ').title()
                ax1.plot(history['val_accuracy'], label=label, color=colors.get(name, 'black'), 
                        linewidth=2, marker='o', markersize=2)
        ax1.set_title('Validation Accuracy Comparison', fontsize=13, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Best validation accuracy
        best_acc = {}
        for name, history in histories.items():
            if 'val_accuracy' in history:
                best_acc[name] = max(history['val_accuracy'])
        
        ax2 = axes[0, 1]
        names = [n.replace('_', ' ').title() for n in best_acc.keys()]
        values = list(best_acc.values())
        bars = ax2.bar(names, values, color=[colors.get(n, 'gray') for n in best_acc.keys()])
        ax2.set_title('Best Validation Accuracy', fontsize=13, fontweight='bold')
        ax2.set_ylabel('Accuracy')
        ax2.set_ylim([0, 1])
        for bar, val in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.3f}', ha='center', fontweight='bold')
        
        # Val Loss comparison
        ax3 = axes[1, 0]
        for name, history in histories.items():
            if 'val_loss' in history:
                label = name.replace('_', ' ').title()
                ax3.plot(history['val_loss'], label=label, color=colors.get(name, 'black'), 
                        linewidth=2, marker='s', markersize=2)
        ax3.set_title('Validation Loss Comparison', fontsize=13, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Best validation loss
        best_loss = {}
        for name, history in histories.items():
            if 'val_loss' in history:
                best_loss[name] = min(history['val_loss'])
        
        ax4 = axes[1, 1]
        names = [n.replace('_', ' ').title() for n in best_loss.keys()]
        values = list(best_loss.values())
        bars = ax4.bar(names, values, color=[colors.get(n, 'gray') for n in best_loss.keys()])
        ax4.set_title('Best Validation Loss', fontsize=13, fontweight='bold')
        ax4.set_ylabel('Loss')
        for bar, val in zip(bars, values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.3f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            save_path = self.figures_dir / 'combined_training_history.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 Saved: {save_path}")
        
        plt.show()
    
    def generate_model_summary_table(self, histories: Dict, save: bool = True) -> pd.DataFrame:
        """Generate summary table untuk semua model"""
        summary = []
        
        for name, history in histories.items():
            row = {
                'Model': name.replace('_', ' ').title(),
                'Best Val Accuracy': max(history.get('val_accuracy', [0])),
                'Best Val Loss': min(history.get('val_loss', [0])),
                'Final Train Accuracy': history.get('accuracy', [0])[-1] if history.get('accuracy') else 0,
                'Final Train Loss': history.get('loss', [0])[-1] if history.get('loss') else 0,
                'Epochs': len(history.get('loss', [])),
                'Image Size': str(IMAGE_SIZES.get(name, 'N/A'))
            }
            summary.append(row)
        
        df_summary = pd.DataFrame(summary)
        df_summary = df_summary.round(4)
        
        if save:
            save_path = self.tables_dir / 'model_summary.csv'
            df_summary.to_csv(save_path, index=False)
            print(f"💾 Saved: {save_path}")
            
            # Juga save sebagai Excel dengan formatting
            try:
                save_path_excel = self.tables_dir / 'model_summary.xlsx'
                with pd.ExcelWriter(save_path_excel, engine='openpyxl') as writer:
                    df_summary.to_excel(writer, index=False, sheet_name='Model Summary')
                print(f"💾 Saved: {save_path_excel}")
            except:
                pass
        
        return df_summary
    
    def generate_class_distribution_chart(self, dataset_path: str = None, save: bool = True):
        """Generate chart distribusi kelas"""
        if dataset_path is None:
            dataset_path = RAW_DIR
        
        if not Path(dataset_path).exists():
            print(f"⚠️ Dataset path not found: {dataset_path}")
            return
        
        distribution = {}
        for class_name in self.class_names:
            class_dir = Path(dataset_path) / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob('*.[jJ][pP][gG]')) + 
                          list(class_dir.glob('*.[pP][nN][gG]')) +
                          list(class_dir.glob('*.[jJ][pP][eE][gG]')))
                distribution[class_name] = count
        
        if not distribution:
            print("⚠️ No images found")
            return
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        labels = [self.class_labels_id.get(c, c) for c in distribution.keys()]
        values = list(distribution.values())
        colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
        
        bars = ax.bar(labels, values, color=colors)
        ax.set_title('Distribusi Dataset per Kelas', fontsize=14, fontweight='bold')
        ax.set_xlabel('Kelas')
        ax.set_ylabel('Jumlah Gambar')
        plt.xticks(rotation=45, ha='right')
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                   str(val), ha='center', fontsize=9)
        
        plt.tight_layout()
        
        if save:
            save_path = self.figures_dir / 'class_distribution.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"💾 Saved: {save_path}")
        
        plt.show()
        
        return distribution
    
    def generate_html_report(self, df_summary: pd.DataFrame, histories: Dict, save: bool = True):
        """Generate HTML report"""
        html_content = f"""
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Animal Classification - Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 40px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #1f77b4;
            text-align: center;
            border-bottom: 3px solid #1f77b4;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #2c3e50;
            margin-top: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #1f77b4;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .figure-container {{
            text-align: center;
            margin: 30px 0;
        }}
        .figure-container img {{
            max-width: 100%;
            border-radius: 5px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .highlight {{
            background-color: #e8f4f8;
            padding: 15px;
            border-radius: 5px;
            margin: 20px 0;
        }}
        .footer {{
            text-align: center;
            margin-top: 50px;
            color: #888;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🐾 Animal Classification Project - Report</h1>
        <p style="text-align: center;">Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}</p>
        
        <h2>📋 Model Performance Summary</h2>
        {df_summary.to_html(index=False, classes='summary-table')}
        
        <div class="highlight">
            <h3>🏆 Best Model: {df_summary.loc[df_summary['Best Val Accuracy'].idxmax(), 'Model']}</h3>
            <p>Best Validation Accuracy: {df_summary['Best Val Accuracy'].max():.4f}</p>
        </div>
        
        <h2>📊 Training History Comparison</h2>
        <div class="figure-container">
            <img src="figures/combined_training_history.png" alt="Training History">
        </div>
        
        <h2>📈 Individual Model Training</h2>
        {self._generate_model_sections(histories)}
        
        <h2>📋 Class Labels</h2>
        <table>
            <tr><th>Original</th><th>Indonesian</th></tr>
            {''.join(f'<tr><td>{c}</td><td>{self.class_labels_id[c]}</td></tr>' for c in self.class_names)}
        </table>
        
        <div class="footer">
            <p>Animal Classification Project © {datetime.now().year}</p>
        </div>
    </div>
</body>
</html>
        """
        
        if save:
            save_path = self.reports_dir / 'report.html'
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"💾 Saved HTML report: {save_path}")
        
        return html_content
    
    def _generate_model_sections(self, histories: Dict) -> str:
        """Generate HTML sections untuk masing-masing model"""
        sections = ""
        for name in histories.keys():
            display_name = name.replace('_', ' ').title()
            sections += f"""
        <h3>{display_name}</h3>
        <div class="figure-container">
            <img src="figures/training_history_{name}.png" alt="{display_name} History">
        </div>
            """
        return sections
    
    def run_all(self):
        """Generate all reports"""
        print("=" * 60)
        print("📊 GENERATING REPORTS")
        print("=" * 60)
        
        # Load histories
        print("\n[1/5] Loading training histories...")
        histories = self.load_all_histories()
        
        # Individual training plots
        print("\n[2/5] Generating individual training plots...")
        for name, history in histories.items():
            self.plot_training_history(history, name, save=True)
        
        # Combined comparison
        print("\n[3/5] Generating combined comparison...")
        self.plot_combined_history(histories, save=True)
        
        # Model summary table
        print("\n[4/5] Generating model summary table...")
        df_summary = self.generate_model_summary_table(histories, save=True)
        print("\n📋 Model Summary:")
        print(df_summary.to_string(index=False))
        
        # HTML Report
        print("\n[5/5] Generating HTML report...")
        self.generate_html_report(df_summary, histories, save=True)
        
        # Class distribution (jika ada data)
        if RAW_DIR.exists():
            self.generate_class_distribution_chart(save=True)
        
        print("\n" + "=" * 60)
        print("✅ ALL REPORTS GENERATED!")
        print(f"   📁 Reports: {self.reports_dir}")
        print(f"   📊 Figures: {self.figures_dir}")
        print(f"   📋 Tables: {self.tables_dir}")
        print("=" * 60)


def main():
    generator = ReportGenerator()
    generator.run_all()

if __name__ == "__main__":
    main()