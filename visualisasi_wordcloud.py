import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# ============================================================
# 1. PERSIAPAN DATA
# ============================================================
print("Memuat data...")
try:
    # Menggunakan file hasil penggabungan Topik, Sentimen Tunggal, dan Stance
    df = pd.read_excel('hasil_akhir_per_topik.xlsx')
    
    # Hapus data yang kosong
    df = df.dropna(subset=['teks_bersih', 'Topik_Utama (Angka)', 'Sentimen', 'Stance'])
    print(f"Total data siap divisualisasikan: {len(df)} tweet.\n")
    
except Exception as e:
    print(f"❌ ERROR memuat data: {e}")
    print("Pastikan kamu sudah menjalankan 'stance_per_topik.py'.")
    exit()

# ============================================================
# 2. DAFTAR KATA YANG DIBUANG (DOMAIN-SPECIFIC STOPWORDS)
# ============================================================
kata_dibuang = set([
    "kdmp", "kopdes", "koperasi", "merah", "putih", "desa", "kelurahan", 
    "program", "pemerintah", "indonesia", "prabowo", "mbg", "yg", "yang", 
    "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu", "adalah"
])

# ============================================================
# 3. FUNGSI BANTUAN WORDCLOUD
# ============================================================
def buat_wordcloud(teks_gabungan, judul, colormap):
    if not teks_gabungan.strip():
        print(f"⚠️ Data untuk '{judul}' kosong, dilewati.")
        return
        
    wordcloud = WordCloud(
        width=800, 
        height=400, 
        background_color='white', 
        colormap=colormap,
        max_words=150,
        random_state=42,
        collocations=False,     # Mencegah kata muncul 2 kali
        stopwords=kata_dibuang  # Membuang kata kdmp, kopdes, dll
    ).generate(teks_gabungan)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.title(judul, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# ============================================================
# 4. LOOPING PER TOPIK (1 SAMPAI 3)
# ============================================================
# DISESUAIKAN DENGAN HASIL LDA 3 TOPIK TERBARU
topik_map = {
    1: 'Pembangunan', 
    2: 'Ekonomi', 
    3: 'Politik'
}

print("Mulai membuat Wordcloud (Tutup jendela gambar untuk melihat gambar berikutnya)...\n")

for topik_angka, nama_topik in topik_map.items():
    print(f"{'='*50}")
    print(f"MEMPROSES TOPIK {topik_angka}: {nama_topik.upper()}")
    print(f"{'='*50}")
    
    # Filter data khusus untuk topik ini
    df_topik = df[df['Topik_Utama (Angka)'] == topik_angka]
    
    if len(df_topik) == 0:
        print(f"Tidak ada tweet untuk topik ini.")
        continue
        
    # 1. Wordcloud Gabungan (Semua Sentimen & Stance)
    teks_topik = ' '.join(df_topik['teks_bersih'])
    buat_wordcloud(teks_topik, f'Topik {topik_angka}: {nama_topik}', 'viridis')
    
    # 2. Wordcloud Positif
    teks_pos = ' '.join(df_topik[df_topik['Sentimen'] == 'Positif']['teks_bersih'])
    buat_wordcloud(teks_pos, f'{nama_topik} - POSITIF', 'Blues')
    
    # 3. Wordcloud Negatif
    teks_neg = ' '.join(df_topik[df_topik['Sentimen'] == 'Negatif']['teks_bersih'])
    buat_wordcloud(teks_neg, f'{nama_topik} - NEGATIF', 'Reds')
    
    # 4. Wordcloud Mendukung
    teks_dukung = ' '.join(df_topik[df_topik['Stance'] == 'Mendukung']['teks_bersih'])
    buat_wordcloud(teks_dukung, f'{nama_topik} - MENDUKUNG', 'Greens')
    
    # 5. Wordcloud Menentang
    teks_tentang = ' '.join(df_topik[df_topik['Stance'] == 'Menentang']['teks_bersih'])
    buat_wordcloud(teks_tentang, f'{nama_topik} - MENENTANG', 'Oranges')

print("\n✅ Selesai! Semua Wordcloud berhasil dibuat.")