import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import os

FILE_DATA = 'hasil_akhir_per_topik.xlsx'
FILE_OUTPUT = 'hasil_pembobotan_tfidf.xlsx'

df = pd.read_excel(FILE_DATA).dropna(
    subset=['teks_bersih', 'Topik_Utama (Angka)']
)

topik_map = {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}

def hitung_tfidf(df_sub, top_n=50):
    """Kembalikan list {Kata, Bobot_TFIDF} rata-rata tertinggi."""
    teks = df_sub['teks_bersih'].astype(str)
    vec = TfidfVectorizer(max_features=5000, min_df=2)
    X = vec.fit_transform(teks)
    kata = vec.get_feature_names_out()

    # Rata-rata TF-IDF tiap kata di seluruh dokumen subset
    rata2 = X.mean(axis=0).A1
    urut = rata2.argsort()[::-1][:top_n]
    return [
        {'Kata': kata[i], 'Bobot_TFIDF': round(float(rata2[i]), 6)}
        for i in urut
    ]

baris = []

# ---------- GLOBAL ----------
print("Menghitung TF-IDF GLOBAL...")
for item in hitung_tfidf(df):
    baris.append({'Konteks': 'Global', 'Topik': 'GLOBAL',
                  'Kata': item['Kata'], 'Bobot_TFIDF': item['Bobot_TFIDF']})

# ---------- PER TOPIK ----------
print("Menghitung TF-IDF PER TOPIK...")
for topik_angka, nama_topik in topik_map.items():
    df_t = df[df['Topik_Utama (Angka)'] == topik_angka]
    if df_t.empty:
        continue
    for item in hitung_tfidf(df_t):
        baris.append({'Konteks': 'Per_Topik', 'Topik': nama_topik,
                      'Kata': item['Kata'], 'Bobot_TFIDF': item['Bobot_TFIDF']})

# ---------- PER TOPIK × SENTIMEN ----------
print("Menghitung TF-IDF PER TOPIK × SENTIMEN...")
for topik_angka, nama_topik in topik_map.items():
    for sent in ['Positif', 'Negatif']:
        df_t = df[(df['Topik_Utama (Angka)'] == topik_angka) &
                  (df['Sentimen'] == sent)]
        if df_t.empty:
            continue
        for item in hitung_tfidf(df_t):
            baris.append({'Konteks': f'Topik_Sentimen',
                          'Topik': f'{nama_topik} - {sent}',
                          'Kata': item['Kata'],
                          'Bobot_TFIDF': item['Bobot_TFIDF']})

# ---------- PER TOPIK × STANCE ----------
print("Menghitung TF-IDF PER TOPIK × STANCE...")
for topik_angka, nama_topik in topik_map.items():
    for st in ['Mendukung', 'Menentang']:
        df_t = df[(df['Topik_Utama (Angka)'] == topik_angka) &
                  (df['Stance'] == st)]
        if df_t.empty:
            continue
        for item in hitung_tfidf(df_t):
            baris.append({'Konteks': f'Topik_Stance',
                          'Topik': f'{nama_topik} - {st}',
                          'Kata': item['Kata'],
                          'Bobot_TFIDF': item['Bobot_TFIDF']})

# Simpan
df_tfidf = pd.DataFrame(baris)
df_tfidf.to_excel(FILE_OUTPUT, index=False)
print(f"\n✅ Disimpan: {FILE_OUTPUT} ({len(df_tfidf)} baris)")