# Animal Image Classification - Deep Learning

## Project Overview
Proyek klasifikasi gambar hewan menggunakan Deep Learning dengan dataset Animal-10.

## Dataset
- Sumber: Kaggle Animals-10
- Jumlah Kelas: 10
- Kelas: cane, cavallo, elefante, farfalla, gallina, gatto, mucca, pecora, ragno, scoiattolo

## Project Structure
```
Animal_Classification_Project/
|-- dataset/
|-- notebooks/
|-- models/
|-- streamlit/
|-- src/
|-- reports/
|-- results/
|-- logs/
```

## Quick Start
```
pip install -r requirements.txt
python src/setup_dataset.py
python src/eda.py
python src/train.py
streamlit run streamlit/app.py
```