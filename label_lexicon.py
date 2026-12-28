import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import os

# ============================================================
# KONFIGURASI
# ============================================================
FILE_INPUT = 'tweet_kopdes_preprocessed.xlsx'
FILE_KAMUS = 'kamus_sentimen_indonesia.xlsx'
FILE_OUTPUT_SENTIMEN = 'hasil_sentimen_tunggal_kpdes.xlsx'
FILE_OUTPUT_AKHIR = 'hasil_akhir_per_topik.xlsx'

# ============================================================
# 1. LOAD DATA
# ============================================================
print("Membaca data hasil praproses...")
df = pd.read_excel(FILE_INPUT)
df = df.dropna(subset=['teks_bersih'])
print(f"Total data: {len(df)} tweet.\n")

# ============================================================
# 2. LDA -> 3 TOPIK
# ============================================================
print("Mengekstraksi fitur (Bag of Words) untuk LDA...")
vectorizer = CountVectorizer(max_df=0.95, min_df=5)
X_counts = vectorizer.fit_transform(df['teks_bersih'].astype(str))
feature_names = vectorizer.get_feature_names_out()

JUMLAH_TOPIK = 3
print(f"Melatih LDA {JUMLAH_TOPIK} topik...")
lda = LatentDirichletAllocation(
    n_components=JUMLAH_TOPIK,
    doc_topic_prior=0.1,
    topic_word_prior=0.01,
    random_state=42
)
lda.fit(X_counts)

print("\n=== KATA KUNCI SETIAP TOPIK ===")
for i, topic in enumerate(lda.components_):
    top_kata = [feature_names[j] for j in topic.argsort()[:-11:-1]]
    print(f"Topik {i+1}: {', '.join(top_kata)}")

doc_topic = lda.transform(X_counts)
df['Topik_Utama (Angka)'] = doc_topic.argmax(axis=1) + 1
df['Prob_Topik_1'] = doc_topic[:, 0]
df['Prob_Topik_2'] = doc_topic[:, 1]
df['Prob_Topik_3'] = doc_topic[:, 2]

topik_map = {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}
df['Topik'] = df['Topik_Utama (Angka)'].map(topik_map)

# ============================================================
# 3. PELABELAN SENTIMEN (LEXICON) -> binary Pos/Neg
# ============================================================
print("\nMemuat kamus sentimen...")
df_pos = pd.read_excel(FILE_KAMUS, sheet_name='Positif')
df_neg = pd.read_excel(FILE_KAMUS, sheet_name='Negatif')
df_kon = pd.read_excel(FILE_KAMUS, sheet_name='Konteks')

KAMUS_POS = {str(k).lower().strip(): float(b)
             for k, b in zip(df_pos['Kata/Frasa'], df_pos['Bobot'])}
KAMUS_NEG = {str(k).lower().strip(): float(b)
             for k, b in zip(df_neg['Kata/Frasa'], df_neg['Bobot'])}
KATA_NEGASI = set(
    df_kon[df_kon['Kategori'] == 'Negasi']['Kata/Frasa']
    .str.lower().str.strip()
)
KATA_PENGUAT = set(
    df_kon[df_kon['Kategori'].str.contains('Intensifier', na=False)]['Kata/Frasa']
    .str.lower().str.strip()
)

def analisis_sentimen(teks):
    if not isinstance(teks, str) or teks.strip() == "":
        return "Positif"
    kata_list = teks.split()
    skor_total = 0
    negasi_aktif = False
    for kata in kata_list:
        if kata in KATA_NEGASI:
            negasi_aktif = True
            continue
        pengali = 1.5 if kata in KATA_PENGUAT else 1.0
        if kata in KATA_PENGUAT:
            continue
        bobot = 0
        if kata in KAMUS_NEG:
            bobot = KAMUS_NEG[kata]
        elif kata in KAMUS_POS:
            bobot = KAMUS_POS[kata]
        if bobot != 0:
            if negasi_aktif:
                bobot *= -1
            skor_total += (bobot * pengali)
        negasi_aktif = False
    return "Positif" if skor_total >= 0 else "Negatif"

print("Melabeli sentimen (lexicon)...")
df['Sentimen'] = df['teks_bersih'].apply(analisis_sentimen)

# ============================================================
# 4. PELABELAN STANCE (ATURAN + NEGASI) -> binary
# ============================================================
kata_negasi = set(['tidak', 'bukan', 'belum', 'jangan', 'nggak', 'gak', 'tak', 'tanpa'])
kata_dukung = set([
    'bagus', 'baik', 'setuju', 'dukung', 'bantu', 'manfaat', 'maju',
    'sukses', 'apresiasi', 'semangat', 'lanjutkan', 'mendukung',
    'bermanfaat', 'sejahtera', 'makmur'
])
kata_tentang = set([
    'tolak', 'kritik', 'protes', 'kecewa', 'gagal', 'buruk', 'jelek',
    'parah', 'korup', 'bohong', 'rugi', 'mahal', 'hentikan', 'batal',
    'menolak', 'mengkritik', 'merugikan', 'mubazir', 'sia-sia'
])

def analisis_stance(teks):
    if not isinstance(teks, str) or teks.strip() == "":
        return "Menentang"
    kata_list = teks.split()
    skor_d, skor_t = 0, 0
    negasi = False
    for kata in kata_list:
        if kata in kata_negasi:
            negasi = True
            continue
        if kata in kata_dukung:
            skor_t += 1 if negasi else 0
            skor_d += 0 if negasi else 1
        elif kata in kata_tentang:
            skor_d += 1 if negasi else 0
            skor_t += 0 if negasi else 1
        negasi = False
    if skor_d > skor_t:
        return "Mendukung"
    elif skor_t > skor_d:
        return "Menentang"
    if any(k in kata_list for k in ['parah', 'jelek', 'buruk', 'korup', 'salah']):
        return "Menentang"
    if any(k in kata_list for k in ['bagus', 'baik', 'hebat', 'maju']):
        return "Mendukung"
    return "Menentang"

print("Melabeli stance (aturan)...")
df['Stance'] = df['teks_bersih'].apply(analisis_stance)

print("\nDistribusi Sentimen:")
print(df['Sentimen'].value_counts())
print("\nDistribusi Stance:")
print(df['Stance'].value_counts())

# ============================================================
# 5. SIMPAN
# ============================================================
df.to_excel(FILE_OUTPUT_SENTIMEN, index=False)
print(f"\n✅ Disimpan: {FILE_OUTPUT_SENTIMEN}")
df.to_excel(FILE_OUTPUT_AKHIR, index=False)
print(f"✅ Disimpan: {FILE_OUTPUT_AKHIR}")