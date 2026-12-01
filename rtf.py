import pandas as pd
import re
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

# ============================================================
# 1. LOAD DATA (Gunakan data hasil LDA)
# ============================================================

INPUT_FILE = "hasil_lda_kpdes.xlsx" 
df = pd.read_excel(INPUT_FILE)
print("Jumlah baris awal:", len(df))

# ============================================================
# 2. PEMBAGIAN DATA (Hold-Out 70:30) SEBELUM RTF
# ============================================================
# Pembagian data harus dilakukan SEBELUM perhitungan RTF
X = df['teks_bersih'].astype(str)
y = df['Topik_Utama (Angka)'] 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)
print(f"Data Training: {len(X_train)} | Data Testing: {len(X_test)}")

# ============================================================
# 3. TOKENISASI & RTF PADA DATA TRAINING SAJA
# ============================================================
def tokenize(text):
    return re.findall(r'\b\w+\b', str(text).lower())

# Tokenisasi hanya pada Data Training
train_tokens = X_train.apply(tokenize)

# Hitung RTF (Term Frequency) untuk setiap dokumen di Data Training
rtf_per_dokumen = train_tokens.apply(lambda toks: dict(Counter(toks)))

# Hitung RTF Korpus (Total kata di seluruh Data Training)
all_train_tokens = [t for toks in train_tokens for t in toks]
rtf_korpus = Counter(all_train_tokens)

rtf_korpus_df = pd.DataFrame(
    rtf_korpus.most_common(),
    columns=['term', 'RTF_korpus']
)

# ============================================================
# 4. MATRIKS DOKUMEN x TERM (RTF) UNTUK DATA TRAINING
# ============================================================
# CountVectorizer akan menghitung Raw Term Frequency dari Data Training
cv = CountVectorizer()
X_train_raw = cv.fit_transform(X_train) # Fit HANYA pada data training!

# (Opsional) Transform data testing menggunakan vocabulary dari data training
X_test_raw = cv.transform(X_test)

print("Shape matriks RTF Data Training:", X_train_raw.shape)

# ============================================================
# 5. SIMPAN HASIL (BUKTI UNTUK LAMPIRAN SKRIPSI)
# ============================================================
# Simpan RTF Korpus
rtf_korpus_df.to_csv("rtf_korpus_training.csv", index=False)

# Simpan Matriks RTF (Bisa sangat besar, sebaiknya CSV)
rtf_matrix_train = pd.DataFrame(
    X_train_raw.toarray(),
    columns=cv.get_feature_names_out(),
    index=X_train.index
)
rtf_matrix_train.to_csv("rtf_matrix_training.csv")

# Simpan Data Training beserta RTF per dokumennya (untuk bukti fisik)
df_train_out = pd.DataFrame({'teks_bersih': X_train, 'RTF': rtf_per_dokumen})
df_train_out.to_excel("rtf_per_dokumen_training.xlsx", index=False)

print("\n Selesai. File RTF tersimpan:")
print("- rtf_per_dokumen_training.xlsx (Bukti RTF per tweet)")
print("- rtf_korpus_training.csv (Daftar kata & total frekuensinya)")
print("- rtf_matrix_training.csv (Matriks angka RTF untuk Naive Bayes)")