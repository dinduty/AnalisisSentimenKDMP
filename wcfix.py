import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from matplotlib.colors import rgb2hex
import os

# ============================================================
# KONFIGURASI (DISAMAKAN DENGAN DASHBOARD)
# ============================================================
FILE_FREQ = 'wordcloud_NB_test_frekuensi.xlsx'
FOLDER_OUTPUT = 'output_wordcloud_NB'
os.makedirs(FOLDER_OUTPUT, exist_ok=True)

TOPIK_MAP = {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}

if not os.path.exists(FILE_FREQ):
    print(f"❌ File '{FILE_FREQ}' tidak ditemukan!")
    exit()

print(f"✅ Membaca: {FILE_FREQ}")
df = pd.read_excel(FILE_FREQ, sheet_name='ALL')

if df.empty:
    print("❌ Sheet ALL kosong.")
    exit()

print(f"Total baris frekuensi: {len(df)}\n")

# ============================================================
# FUNGSI WARNA GELAP
# ============================================================
def buat_color_func(colormap='viridis', faktor_gelap=0.55):
    cmap = matplotlib.colormaps[colormap]
    def color_func(word, font_size, position, orientation,
                   random_state=None, **kwargs):
        idx = (hash(word) % 1000) / 1000.0
        r, g, b, _ = cmap(idx)
        r, g, b = r * faktor_gelap, g * faktor_gelap, b * faktor_gelap
        return rgb2hex((r, g, b))
    return color_func

# ============================================================
# FUNGSI BUAT WORDCLOUD (IDENTIK DASHBOARD)
# ============================================================
def plot_wordcloud_freq(frekuensi_kata, judul, nama_file, colormap='viridis'):
    if not frekuensi_kata:
        print(f"  ⚠️ Kosong: {judul}")
        return False

    wc = WordCloud(
        width=1000, height=500, background_color='white',
        max_words=80, random_state=42, collocations=False,
        prefer_horizontal=0.9, min_font_size=14, max_font_size=150,
        relative_scaling=0.3, contour_width=0, margin=3,
        color_func=buat_color_func(colormap)
    ).generate_from_frequencies(frekuensi_kata)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(judul, fontsize=16, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(nama_file, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> {nama_file}")
    return True

# ============================================================
# LOOPING PER TOPIK × SENTIMEN / STANCE
# ============================================================
total = 0

# ---------- SENTIMEN ----------
print("=" * 55)
print("WORDCLOUD SENTIMEN (Positif/Negatif)")
print("=" * 55)

for topik_angka, topik_aktif in TOPIK_MAP.items():
    df_t = df[
        (df['Konteks'] == 'Per_Topik') &
        (df['Topik'] == topik_aktif) &
        (df['Target'] == 'Sentimen')
    ]

    for kelas, cmap in [('Positif', 'Blues'), ('Negatif', 'Reds')]:
        sub = df_t[df_t['Kelas'] == kelas]
        freq = sub.groupby('Kata')['Bobot'].sum().to_dict() if not sub.empty else {}
        n_uji = int(sub['Jumlah_Data_Uji'].iloc[0]) if not sub.empty else 0

        judul = f'Wordcloud NB (Data Uji 30%) - Per_Topik {topik_aktif} - Sentimen {kelas} (n={n_uji})'
        nama_file = os.path.join(
            FOLDER_OUTPUT,
            f'WC_NB_TEST_Per_Topik_{topik_aktif}_Sentimen_{kelas}.png'
        )

        if plot_wordcloud_freq(freq, judul, nama_file, cmap):
            total += 1

# ---------- STANCE ----------
print("\n" + "=" * 55)
print("WORDCLOUD STANCE (Mendukung/Menentang)")
print("=" * 55)

for topik_angka, topik_aktif in TOPIK_MAP.items():
    df_t = df[
        (df['Konteks'] == 'Per_Topik') &
        (df['Topik'] == topik_aktif) &
        (df['Target'] == 'Stance')
    ]

    for kelas, cmap in [('Mendukung', 'Greens'), ('Menentang', 'Oranges')]:
        sub = df_t[df_t['Kelas'] == kelas]
        freq = sub.groupby('Kata')['Bobot'].sum().to_dict() if not sub.empty else {}
        n_uji = int(sub['Jumlah_Data_Uji'].iloc[0]) if not sub.empty else 0

        judul = f'Wordcloud NB (Data Uji 30%) - Per_Topik {topik_aktif} - Stance {kelas} (n={n_uji})'
        nama_file = os.path.join(
            FOLDER_OUTPUT,
            f'WC_NB_TEST_Per_Topik_{topik_aktif}_Stance_{kelas}.png'
        )

        if plot_wordcloud_freq(freq, judul, nama_file, cmap):
            total += 1
        else:
            print(f"  ℹ️ Tidak ada data prediksi NB '{kelas}' untuk {topik_aktif}.")

# ============================================================
# RINGKASAN
# ============================================================
print(f"\n✅ SELESAI! {total} wordcloud disimpan di: {FOLDER_OUTPUT}/")