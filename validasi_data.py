# Import library yang diperlukan
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. Memuat Dataset Menggunakan Pandas ---
nama_file = "heart.csv"  
df = pd.read_csv(nama_file)

# Menampilkan 5 baris pertama (Bukti Akses Data)
print("--- 5 Baris Pertama Data ---")
print(df.head())

# --- 2. Menampilkan Informasi Data ---
print("\n--- Informasi Dataset ---")
print(df.info())

# --- 3. Visualisasi Distribusi Variabel Target (Seaborn countplot) ---
plt.figure(figsize=(8, 5))
sns.countplot(x='target', data=df, palette='coolwarm')
plt.title('Distribusi Kelas Target Penyakit Jantung (0: Tidak, 1: Ya)')
plt.xlabel('Status Penyakit Jantung')
plt.ylabel('Jumlah Pasien')
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()
