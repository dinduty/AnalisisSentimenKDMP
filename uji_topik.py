import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# 1. FUNGSI MENGHITUNG COHERENCE SCORE
# ============================================================
def hitung_coherence(lda_model, count_vectorizer, tfidf_matrix, top_n=10):
    """
    Menghitung skor koherensi topik berdasarkan kemiripan semantik (Cosine Similarity)
    antar kata-kata teratas di setiap topik.
    """
    feature_names = count_vectorizer.get_feature_names_out()
    
    # 1. Ambil kata-kata teratas dari setiap topik LDA
    topik_kata = []
    for topic_idx, topic in enumerate(lda_model.components_):
        top_kata_idx = topic.argsort()[:-top_n - 1:-1]
        topik_kata.append([feature_names[i] for i in top_kata_idx])
        
    # 2. Hitung skor rata-rata kemiripan antar kata dalam satu topik
    skor_topik = []
    tfidf_vocab = tfidf_matrix[0].indices # dummy untuk ambil vocab map
    # Membuat dictionary kata -> index dari tfidf_matrix
    # karena tfidf_matrix dibuat dari vectorizer yang sama, bisa pakai .vocabulary_
    
    for kata_kata in topik_kata:
        # Cari indeks kata di kamus TF-IDF
        # (asumsikan tfidf_matrix memiliki vocabulary_)
        indices = [tfidf_matrix.vocabulary_.get(k) for k in kata_kata if k in tfidf_matrix.vocabulary_]
        
        if len(indices) < 2:
            skor_topik.append(0)
            continue
            
        # Ambil matriks TF-IDF untuk kata-kata tersebut
        # Karena tfidf_matrix adalah sparse matrix, kita ambil kolomnya
        vecs = tfidf_matrix[:, indices].toarray()
        
        # Hitung Cosine Similarity antar kata
        sim_matrix = cosine_similarity(vecs.T)
        
        # Ambil rata-rata dari segitiga atas matriks (tanpa diagonal)
        upper_tri = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
        skor_topik.append(np.mean(upper_tri))
        
    # Rata-rata skor dari semua topik
    return np.mean(skor_topik)

# ============================================================
# 2. MEMUAT DATA & EKSTRAKSI FITUR
# ============================================================
print("Membaca data hasil praproses...")
df = pd.read_excel('tweet_kopdes_preprocessed.xlsx').dropna(subset=['teks_bersih'])
teks_mentah = df['teks_bersih'].astype(str).tolist()

# Mengubah teks menjadi Bag of Words (untuk LDA)
print("Mengekstraksi fitur teks (Bag of Words)...")
count_vectorizer = CountVectorizer(max_df=0.95, min_df=5)
X_counts = count_vectorizer.fit_transform(teks_mentah)

# Membuat TF-IDF Matrix (untuk menghitung Coherence)
print("Mengekstraksi fitur teks (TF-IDF)...")
tfidf_vectorizer = TfidfVectorizer(max_df=0.95, min_df=5)
tfidf_matrix = tfidf_vectorizer.fit_transform(teks_mentah)
# Simpan vocabulary agar bisa diakses di fungsi
tfidf_matrix.vocabulary_ = tfidf_vectorizer.vocabulary_ 

# ============================================================
# 3. UJI COBA JUMLAH TOPIK (2 SAMPAI 6)
# ============================================================
print("\nMemulai pengujian jumlah topik...")
print("="*50)
print(f"{'Jumlah Topik':<15} | {'Coherence Score':<15}")
print("-" * 50)

hasil_uji = {}
daftar_topik = [2, 3, 4, 5, 6]

for n_topik in daftar_topik:
    # Latih LDA dengan n_topik tertentu
    lda = LatentDirichletAllocation(
        n_components=n_topik, 
        doc_topic_prior=0.1, 
        topic_word_prior=0.01, 
        random_state=42,
        max_iter=10 # Dibatasi agar proses uji tidak terlalu lama
    )
    lda.fit(X_counts)
    
    # Hitung skor
    skor = hitung_coherence(lda, count_vectorizer, tfidf_matrix)
    hasil_uji[n_topik] = skor
    
    print(f"Topik ke-{n_topik:<6} | {skor:.4f}")

print("="*50)

# ============================================================
# 4. MENENTUKAN JUMLAH TOPIK TERBAIK
# ============================================================
# Topik terbaik adalah yang memiliki skor paling TINGGI
topik_terbaik = max(hasil_uji, key=hasil_uji.get)
print(f"\n Kesimpulan: Jumlah topik paling optimal adalah {topik_terbaik} Topik.")
print(f"Dengan Coherence Score tertinggi sebesar {hasil_uji[topik_terbaik]:.4f}")