import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from matplotlib.colors import rgb2hex
from sklearn.feature_extraction.text import CountVectorizer
import os

# ============================================================
# KONFIGURASI
# ============================================================
FILE_EXCEL = 'hasil_akhir_per_topik.xlsx'
FOLDER_OUTPUT = 'output_wordcloud_NB'
os.makedirs(FOLDER_OUTPUT, exist_ok=True)

# File Excel untuk menyimpan kata + bobot yang dipakai wordcloud
FILE_FREQ_OUT = 'wordcloud_NB_test_frekuensi.xlsx'

kata_dibuang = list(set([
    "kdmp", "kopdes", "koperasi", "merah", "putih", "desa", "kelurahan",
    "program", "pemerintah", "indonesia", "prabowo", "mbg", "yg", "yang",
    "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu", "adalah"
]))

# ============================================================
# FUNGSI FREKUENSI KATA
# ============================================================
def hitung_frekuensi(sub_df, top_n=50):
    """Kembalikan list of dict {Kata, Bobot} atau [] jika kosong."""
    if sub_df.empty:
        return []

    teks_list = sub_df['teks_bersih'].dropna().astype(str)
    teks_list = teks_list[teks_list.str.strip() != ""]
    if teks_list.empty:
        return []

    n_dok = len(teks_list)
    if n_dok < 20:
        vec = CountVectorizer(min_df=1, stop_words=kata_dibuang)
    else:
        vec = CountVectorizer(max_df=0.95, min_df=1, stop_words=kata_dibuang)

    try:
        X = vec.fit_transform(teks_list)
    except ValueError:
        return []

    frek = X.sum(axis=0).A1
    kata = vec.get_feature_names_out()
    if len(kata) == 0:
        return []

    urut = frek.argsort()[::-1][:top_n]
    return [{'Kata': kata[i], 'Bobot': int(frek[i])} for i in urut]

def buat_color_func(colormap='viridis', faktor_gelap=0.55):
    cmap = plt.get_cmap(colormap)
    def color_func(word, font_size, position, orientation,
                   random_state=None, **kwargs):
        idx = (hash(word) % 1000) / 1000.0
        r, g, b, _ = cmap(idx)
        r, g, b = r * faktor_gelap, g * faktor_gelap, b * faktor_gelap
        return rgb2hex((r, g, b))
    return color_func

def buat_wc(frekuensi_kata, judul, nama_file, colormap='viridis'):
    if not frekuensi_kata:
        return
    wc = WordCloud(
        width=1000, height=500, background_color='white',
        max_words=80, random_state=42, collocations=False,
        prefer_horizontal=0.9, min_font_size=14, max_font_size=180,
        relative_scaling=0.3, contour_width=0, margin=3,
        color_func=buat_color_func(colormap)
    ).generate_from_frequencies(frekuensi_kata)

    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation='bilinear')
    plt.title(judul, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(nama_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  -> {nama_file}")

# ============================================================
# KUMPULKAN SEMUA FREKUENSI UNTUK DISIMPAN KE EXCEL
# ============================================================
baris_frekuensi = []

def proses_satu_kelompok(teks_df, konteks, topik, target, kelas, cmap):
    """Hitung frekuensi, simpan ke baris_frekuensi, lalu buat wordcloud."""
    sub = teks_df[teks_df['Prediksi_NB'] == kelas]
    if sub.empty:
        print(f"  ℹ️ Kosong (tidak ada prediksi '{kelas}') untuk "
              f"{konteks} | {topik} | {target} | {kelas}. Dilewati.")
        return

    freq_list = hitung_frekuensi(sub, top_n=50)
    if not freq_list:
        print(f"  ℹ️ Frekuensi kosong untuk {konteks} | {topik} | {target} | {kelas}.")
        return

    # Simpan ke daftar baris Excel
    for item in freq_list:
        baris_frekuensi.append({
            'Konteks': konteks,
            'Topik': topik,
            'Target': target,
            'Kelas': kelas,
            'Kata': item['Kata'],
            'Bobot': item['Bobot'],
            'Jumlah_Data_Uji': len(sub),
        })

    # Buat wordcloud
    freq_dict = {item['Kata']: item['Bobot'] for item in freq_list}
    judul = f'Wordcloud NB (Data Uji 30%) - {konteks}'
    if topik != 'GLOBAL':
        judul += f' {topik}'
    judul += f' - {target} {kelas}'

    safe_topik = '' if topik == 'GLOBAL' else f'{topik}_'
    nama_file = os.path.join(
        FOLDER_OUTPUT,
        f'WC_NB_TEST_{konteks}_{safe_topik}{target}_{kelas}.png'
    )
    buat_wc(freq_dict, judul, nama_file, cmap)

# ============================================================
# A. GLOBAL
# ============================================================
print("="*55)
print("A. WORDCLOUD GLOBAL (Data Uji 30%, Prediksi NB)")
print("="*55)

for target, kelas_pos, kelas_neg, cmap_pos, cmap_neg in [
    ('Sentimen', 'Positif', 'Negatif', 'Blues', 'Reds'),
    ('Stance',   'Mendukung', 'Menentang', 'Greens', 'Oranges'),
]:
    sheet = f'TEST_GLOBAL_{target.upper()}'
    df = pd.read_excel(FILE_EXCEL, sheet_name=sheet)

    for kelas, cmap in [(kelas_pos, cmap_pos), (kelas_neg, cmap_neg)]:
        proses_satu_kelompok(df, 'Global', 'GLOBAL', target, kelas, cmap)

# ============================================================
# B. PER TOPIK
# ============================================================
print("\n" + "="*55)
print("B. WORDCLOUD PER TOPIK (Data Uji 30%, Prediksi NB)")
print("="*55)

for target, kelas_pos, kelas_neg, cmap_pos, cmap_neg in [
    ('Sentimen', 'Positif', 'Negatif', 'Blues', 'Reds'),
    ('Stance',   'Mendukung', 'Menentang', 'Greens', 'Oranges'),
]:
    sheet = f'TEST_PER_TOPIK_{target.upper()}'
    df = pd.read_excel(FILE_EXCEL, sheet_name=sheet)

    for topik in df['Topik'].unique():
        df_t = df[df['Topik'] == topik]
        for kelas, cmap in [(kelas_pos, cmap_pos), (kelas_neg, cmap_neg)]:
            proses_satu_kelompok(df_t, 'Per_Topik', topik, target, kelas, cmap)

# ============================================================
# SIMPAN FREKUENSI KE EXCEL
# ============================================================
if baris_frekuensi:
    df_freq = pd.DataFrame(baris_frekuensi)

    with pd.ExcelWriter(FILE_FREQ_OUT, engine='openpyxl') as writer:
        # Sheet 1: semua baris
        df_freq.to_excel(writer, sheet_name='ALL', index=False)

        # Sheet per konteks x target x kelas
        for (konteks, topik, target, kelas), grup in df_freq.groupby(
                ['Konteks', 'Topik', 'Target', 'Kelas']):
            nama_sheet = f"{konteks}_{topik}_{target}_{kelas}"[:31]
            grup.to_excel(writer, sheet_name=nama_sheet, index=False)

    print(f"\n✅ Frekuensi kata & bobot disimpan ke: {FILE_FREQ_OUT}")
    print(f"   Total baris: {len(df_freq)}")
else:
    print("\n⚠️ Tidak ada frekuensi kata yang bisa disimpan.")

print(f"\n✅ SELESAI! Wordcloud disimpan di: {FOLDER_OUTPUT}/")