# Cek isi class_indices.pkl
import pickle
with open('models/class_indices.pkl', 'rb') as f:
    class_indices = pickle.load(f)
print("Class indices:", class_indices)
print("Jumlah kelas:", len(class_indices))