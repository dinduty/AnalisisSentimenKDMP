import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# 1. Muat data hasil praproses
print("Membaca data hasil praproses...")
df = pd.read_excel('tweet_kopdes_preprocessed.xlsx')
df = df.dropna(subset=['teks_bersih'])

# 2. Ekstraksi Fitur (Bag of Words)
print("Mengekstraksi fitur teks (Bag of Words)...")
vectorizer = CountVectorizer(max_df=0.95, min_df=5)
X_counts = vectorizer.fit_transform(df['teks_bersih'].astype(str))
feature_names = vectorizer.get_feature_names_out()

# 3. Latih LDA (3 Topik)
JUMLAH_TOPIK = 3
print(f"Melatih LDA dengan {JUMLAH_TOPIK} Topik...")
lda = LatentDirichletAllocation(
    n_components=JUMLAH_TOPIK, 
    doc_topic_prior=0.1, 
    topic_word_prior=0.01, 
    random_state=42
)
lda.fit(X_counts)

# 4. Tampilkan Kata Kunci untuk Menentukan Nama Topik
print(f"\n=== KATA KUNCI SETIAP TOPIK (Tentukan namanya dari sini) ===")
for i, topic in enumerate(lda.components_):
    top_kata = [feature_names[j] for j in topic.argsort()[:-11:-1]]
    print(f"Topik {i+1}: {', '.join(top_kata)}")

# 5. Simpan Probabilitas Topik ke DataFrame
doc_topic = lda.transform(X_counts)
df['Topik_Utama (Angka)'] = doc_topic.argmax(axis=1) + 1

# Menyimpan probabilitas untuk KETIGA topik
df['Prob_Topik_1'] = doc_topic[:, 0]
df['Prob_Topik_2'] = doc_topic[:, 1]
df['Prob_Topik_3'] = doc_topic[:, 2]

# Simpan hasil
df.to_excel('hasil_lda_kpdes.xlsx', index=False)
print("\n Berhasil disimpan ke: hasil_lda_kpdes.xlsx")