import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import rgb2hex
import io
import re
import os

# ============================================================
# 1. KONFIGURASI HALAMAN & CSS
# ============================================================
st.set_page_config(
    page_title="Dashboard Analisis KDMP",
    layout="wide",
    page_icon="🏢",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-title { font-size: 36px; font-weight: bold; color: #b91d22; text-align: center; margin-bottom: 10px; }
    .sub-title { font-size: 18px; text-align: center; color: #555; margin-bottom: 30px; }

    .metric-box {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        background-color: #fcfcfc;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
        text-align: center;
    }
    .metric-title { font-size: 14px; color: #666; margin-bottom: 5px; }
    .metric-value { font-size: 28px; font-weight: bold; color: #333; }

    .legal-quote {
        font-size: 11px;
        color: #555;
        text-align: justify;
        line-height: 1.4;
        padding: 10px;
        background-color: #f8f8f8;
        border-left: 3px solid #b91d22;
        border-radius: 5px;
        margin-top: 10px;
        font-style: italic;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# 2. KONSTANTA & FUNGSI BANTUAN
# ============================================================
TOPIK_MAP = {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}

KATA_DIBUANG = list(set([
    "kdmp", "kopdes", "koperasi", "merah", "putih", "desa", "kelurahan",
    "program", "pemerintah", "indonesia", "prabowo", "mbg", "yg", "yang",
    "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu", "adalah"
]))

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
kata_negasi = set(['tidak', 'bukan', 'belum', 'jangan', 'nggak', 'gak', 'tak', 'tanpa'])

# ============================================================
# 3. LOAD DATA DEFAULT & KAMUS
# ============================================================
@st.cache_data
def load_default_data():
    if not os.path.exists('hasil_akhir_per_topik.xlsx'):
        return None
    df = pd.read_excel('hasil_akhir_per_topik.xlsx')
    if 'Topik_Utama (Angka)' in df.columns:
        df['Topik'] = df['Topik_Utama (Angka)'].map(TOPIK_MAP)
    elif 'Topik' not in df.columns:
        df['Topik'] = 'Tidak Diketahui'

    kolom_wajib = ['teks_bersih', 'Sentimen', 'Stance']
    if not set(kolom_wajib).issubset(df.columns):
        return None
    return df.dropna(subset=['teks_bersih', 'Topik', 'Stance', 'Sentimen'])

def load_kamus_excel(filepath):
    df_pos = pd.read_excel(filepath, sheet_name='Positif')
    df_neg = pd.read_excel(filepath, sheet_name='Negatif')
    df_kon = pd.read_excel(filepath, sheet_name='Konteks')
    kamus_pos = {str(k).lower().strip(): float(b)
                 for k, b in zip(df_pos['Kata/Frasa'], df_pos['Bobot'])}
    kamus_neg = {str(k).lower().strip(): float(b)
                 for k, b in zip(df_neg['Kata/Frasa'], df_neg['Bobot'])}
    negasi = set(df_kon[df_kon['Kategori'] == 'Negasi']['Kata/Frasa']
                 .str.lower().str.strip())
    intensifier = set(df_kon[df_kon['Kategori'].str.contains('Intensifier', na=False)]['Kata/Frasa']
                      .str.lower().str.strip())
    return kamus_pos, kamus_neg, negasi, intensifier

@st.cache_data
def load_kamus():
    try:
        return load_kamus_excel('kamus_sentimen_indonesia.xlsx')
    except Exception:
        return {}, {}, set(), set()

KAMUS_POS, KAMUS_NEG, KATA_NEGASI, KATA_PENGUAT = load_kamus()

# ============================================================
# 4. FUNGSI PREDIKSI LEXICON (realtime)
# ============================================================
def prediksi_sentimen_lexicon(teks):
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

def prediksi_stance_lexicon(teks):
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

# ============================================================
# 5. TEMPLATE EXCEL & PROSES UPLOAD
# ============================================================
def get_template_excel():
    template_df = pd.DataFrame({
        'teks_bersih': ['contoh teks bersih'],
        'Topik_Utama (Angka)': [1],
        'Sentimen': ['Positif'],
        'Stance': ['Mendukung']
    })
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        template_df.to_excel(writer, index=False, sheet_name='Data')
    return output.getvalue()

def process_uploaded_file(uploaded_file):
    try:
        df = pd.read_excel(uploaded_file)
        if 'Topik_Utama (Angka)' in df.columns:
            df['Topik'] = df['Topik_Utama (Angka)'].map(TOPIK_MAP)
        elif 'Topik' not in df.columns:
            df['Topik'] = 'Tidak Diketahui'

        for kol in ['teks_bersih', 'Sentimen', 'Stance']:
            if kol not in df.columns:
                st.error(f"Kolom wajib '{kol}' tidak ditemukan di file.")
                return None
        return df.dropna(subset=['teks_bersih'])
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")
        return None

# ============================================================
# 6. LOAD FREKUENSI WORDCLOUD NB (IDENTIK DENGAN SCRIPT WC)
# ============================================================
@st.cache_data
def load_frekuensi_nb():
    path = 'wordcloud_NB_test_frekuensi.xlsx'
    if not os.path.exists(path):
        return None
    try:
        return pd.read_excel(path, sheet_name='ALL')
    except Exception:
        return None

def buat_color_func(colormap='viridis', faktor_gelap=0.55):
    cmap = matplotlib.colormaps[colormap]
    def color_func(word, font_size, position, orientation,
                   random_state=None, **kwargs):
        idx = (hash(word) % 1000) / 1000.0
        r, g, b, _ = cmap(idx)
        r, g, b = r * faktor_gelap, g * faktor_gelap, b * faktor_gelap
        return rgb2hex((r, g, b))
    return color_func

def plot_wordcloud_freq(frekuensi_kata, judul, colormap='viridis'):
    if not frekuensi_kata:
        st.info(f"Belum ada data untuk: {judul}")
        return

    wc = WordCloud(
        width=1000, height=500, background_color='white',
        max_words=80, random_state=42, collocations=False,
        prefer_horizontal=0.9, min_font_size=14, max_font_size=180,
        relative_scaling=0.3, contour_width=0, margin=3,
        color_func=buat_color_func(colormap)
    ).generate_from_frequencies(frekuensi_kata)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation='bilinear')
    ax.set_title(judul, fontsize=16, fontweight='bold')
    ax.axis('off')
    st.pyplot(fig)
    plt.close(fig)

# ============================================================
# 7. HEADER
# ============================================================
st.markdown('<div class="main-title">Dashboard Analisis Opini Program Kopdes Merah Putih</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Visualisasi Data Twitter/X (LDA Topik, Sentimen, dan Stance)</div>', unsafe_allow_html=True)

# ============================================================
# 8. SIDEBAR
# ============================================================
if os.path.exists("logo_kopdes.jpg"):
    st.sidebar.image("logo_kopdes.jpg", use_container_width=True)

st.sidebar.markdown("<h3 style='text-align: center; color: #b91d22;'>KOPDES MERAH PUTIH</h3>", unsafe_allow_html=True)

st.sidebar.markdown(
    """
    <div class="legal-quote">
        "Setiap orang yang secara melawan hukum melakukan perbuatan memperkaya diri sendiri atau orang lain atau suatu korporasi yang merugikan keuangan negara atau perekonomian negara, dipidana dengan pidana penjara seumur hidup atau pidana penjara paling singkat 2 tahun dan paling lama 20 tahun..."
        <br><br>
        <i>(Sumber: UU Tipikor)</i>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

# A. Analisis Teks Realtime
st.sidebar.subheader("🔮 Analisis Teks Baru (Lexicon)")
input_teks = st.sidebar.text_area("Ketik opini tentang KDMP:", height=80)

if st.sidebar.button("Analisis Teks", use_container_width=True):
    if input_teks.strip() == "":
        st.sidebar.warning("Teks tidak boleh kosong!")
    else:
        teks_bersih = re.sub(r'[^\w\s]', '', input_teks.lower())
        hasil_sentimen = prediksi_sentimen_lexicon(teks_bersih)
        hasil_stance = prediksi_stance_lexicon(teks_bersih)
        warna_sentimen = "#3498DB" if hasil_sentimen == "Positif" else "#E74C3C"
        warna_stance = "#2ECC71" if hasil_stance == "Mendukung" else "#F39C12"
        st.sidebar.success("Hasil Prediksi:")
        st.sidebar.markdown(
            f"**Sentimen:** <span style='color:{warna_sentimen}; font-size:18px; font-weight:bold;'>{hasil_sentimen}</span>",
            unsafe_allow_html=True
        )
        st.sidebar.markdown(
            f"**Stance:** <span style='color:{warna_stance}; font-size:18px; font-weight:bold;'>{hasil_stance}</span>",
            unsafe_allow_html=True
        )

st.sidebar.divider()

# B. Upload & Template
st.sidebar.subheader("📁 Data")
st.sidebar.download_button(
    label="⬇️ Download Template Excel",
    data=get_template_excel(),
    file_name="template_data_kdmp.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True
)
uploaded_file = st.sidebar.file_uploader("Upload file Excel di sini", type=['xlsx'])

if uploaded_file is not None:
    df = process_uploaded_file(uploaded_file)
else:
    df = load_default_data()

if df is None or df.empty:
    st.warning("Data tidak tersedia. Silakan upload file Excel atau pastikan hasil_akhir_per_topik.xlsx ada.")
    st.stop()

st.sidebar.divider()

# C. Filter Data
st.sidebar.subheader("🔍 Filter Data")
all_topik = sorted(df['Topik'].dropna().unique())
all_stance = sorted(df['Stance'].dropna().unique())
all_sentimen = sorted(df['Sentimen'].dropna().unique())

topik_pilihan = st.sidebar.multiselect("Pilih Topik:", all_topik, default=all_topik)
stance_pilihan = st.sidebar.multiselect("Pilih Stance:", all_stance, default=all_stance)
sentimen_pilihan = st.sidebar.multiselect("Pilih Sentimen:", all_sentimen, default=all_sentimen)

df_filtered = df[
    (df['Topik'].isin(topik_pilihan)) &
    (df['Stance'].isin(stance_pilihan)) &
    (df['Sentimen'].isin(sentimen_pilihan))
]

if df_filtered.empty:
    st.warning("Tidak ada data yang cocok dengan filter.")
    st.stop()

st.sidebar.divider()

# D. Sampel data
st.sidebar.subheader("📝 Sampel Data (50 Baris)")
with st.sidebar.expander("Lihat Tabel Data"):
    cols_to_show = [c for c in ['username', 'teks_bersih', 'Topik', 'Sentimen', 'Stance']
                    if c in df_filtered.columns]
    st.dataframe(df_filtered[cols_to_show].head(50),
                 use_container_width=True, height=400)

# ============================================================
# 9. METRIK RINGKASAN
# ============================================================
st.markdown("### 📌 Ringkasan Data")
col1, col2, col3, col4, col5 = st.columns(5)

total = f"{len(df_filtered):,}"
dukung = f"{len(df_filtered[df_filtered['Stance']=='Mendukung']):,}"
tentang = f"{len(df_filtered[df_filtered['Stance']=='Menentang']):,}"
pos = f"{len(df_filtered[df_filtered['Sentimen']=='Positif']):,}"
neg = f"{len(df_filtered[df_filtered['Sentimen']=='Negatif']):,}"

with col1:
    st.markdown(f'<div class="metric-box"><div class="metric-title">Total Tweet</div><div class="metric-value">{total}</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-box"><div class="metric-title">Mendukung</div><div class="metric-value" style="color:#2ECC71;">{dukung}</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-box"><div class="metric-title">Menentang</div><div class="metric-value" style="color:#E74C3C;">{tentang}</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="metric-box"><div class="metric-title">Sentimen Positif</div><div class="metric-value" style="color:#3498DB;">{pos}</div></div>', unsafe_allow_html=True)
with col5:
    st.markdown(f'<div class="metric-box"><div class="metric-title">Sentimen Negatif</div><div class="metric-value" style="color:#E74C3C;">{neg}</div></div>', unsafe_allow_html=True)

st.divider()

# ============================================================
# 10. GRAFIK DISTRIBUSI
# ============================================================
st.markdown("### 📈 Distribusi Sebaran Data")
col_chart1, col_chart2, col_chart3 = st.columns(3)

with col_chart1:
    fig_topik = px.pie(df_filtered, names='Topik',
                       title='Sebaran Topik (LDA)', hole=0.4,
                       color_discrete_sequence=px.colors.sequential.Teal)
    st.plotly_chart(fig_topik, use_container_width=True)

with col_chart2:
    fig_sentimen = px.pie(df_filtered, names='Sentimen',
                          title='Sebaran Sentimen', hole=0.5,
                          color='Sentimen',
                          color_discrete_map={'Positif': '#3498DB', 'Negatif': '#E74C3C'})
    st.plotly_chart(fig_sentimen, use_container_width=True)

with col_chart3:
    fig_stance = px.pie(df_filtered, names='Stance',
                        title='Sebaran Stance', hole=0.6,
                        color='Stance',
                        color_discrete_map={'Mendukung': '#2ECC71', 'Menentang': '#E74C3C'})
    st.plotly_chart(fig_stance, use_container_width=True)

st.divider()

# ============================================================
# 11. WORDCLOUD (IDENTIK DENGAN SCRIPT WC: wordcloud_NB_test_frekuensi.xlsx)
# ============================================================
st.markdown("### 🎨 Visualisasi Kata Dominan (Wordcloud NB — Data Uji 30%)")
df_freq = load_frekuensi_nb()

if df_freq is None:
    st.info("`wordcloud_NB_test_frekuensi.xlsx` belum ada. Jalankan `4_simpan_frekuensi_ke_excel.py` terlebih dahulu.")
else:
    tab_sentimen, tab_stance = st.tabs([
        "Wordcloud Sentimen (Positif/Negatif)",
        "Wordcloud Stance (Mendukung/Menentang)"
    ])

    # ---------- SENTIMEN ----------
    with tab_sentimen:
        topik_tabs = st.tabs(list(TOPIK_MAP.values()))
        for i, t_tab in enumerate(topik_tabs):
            topik_aktif = TOPIK_MAP[i + 1]
            with t_tab:
                df_t = df_freq[
                    (df_freq['Konteks'] == 'Per_Topik') &
                    (df_freq['Topik'] == topik_aktif) &
                    (df_freq['Target'] == 'Sentimen')
                ]
                col_w1, col_w2 = st.columns(2)
                for col, kelas, cmap in [(col_w1, 'Positif', 'Blues'),
                                         (col_w2, 'Negatif', 'Reds')]:
                    with col:
                        sub = df_t[df_t['Kelas'] == kelas]
                        freq = sub.groupby('Kata')['Bobot'].sum().to_dict() if not sub.empty else {}
                        n_uji = int(sub['Jumlah_Data_Uji'].iloc[0]) if not sub.empty else 0
                        plot_wordcloud_freq(
                            freq,
                            f'Wordcloud NB (Data Uji 30%) - Per_Topik {topik_aktif} - Sentimen {kelas} (n={n_uji})',
                            cmap
                        )

    # ---------- STANCE ----------
    with tab_stance:
        topik_tabs = st.tabs(list(TOPIK_MAP.values()))
        for i, t_tab in enumerate(topik_tabs):
            topik_aktif = TOPIK_MAP[i + 1]
            with t_tab:
                df_t = df_freq[
                    (df_freq['Konteks'] == 'Per_Topik') &
                    (df_freq['Topik'] == topik_aktif) &
                    (df_freq['Target'] == 'Stance')
                ]
                col_w3, col_w4 = st.columns(2)
                for col, kelas, cmap in [(col_w3, 'Mendukung', 'Greens'),
                                         (col_w4, 'Menentang', 'Oranges')]:
                    with col:
                        sub = df_t[df_t['Kelas'] == kelas]
                        freq = sub.groupby('Kata')['Bobot'].sum().to_dict() if not sub.empty else {}
                        n_uji = int(sub['Jumlah_Data_Uji'].iloc[0]) if not sub.empty else 0
                        if freq:
                            plot_wordcloud_freq(
                                freq,
                                f'Wordcloud NB (Data Uji 30%) - Per_Topik {topik_aktif} - Stance {kelas} (n={n_uji})',
                                cmap
                            )
                        else:
                            st.info(f"Tidak ada data prediksi NB '{kelas}' untuk {topik_aktif}.")

st.divider()

# ============================================================
# 12. HEATMAP DISTRIBUSI: TOPIK vs SENTIMEN / STANCE
# ============================================================
st.markdown("### 🔥 Heatmap Topik vs Sentimen & Topik vs Stance")

col_heat1, col_heat2 = st.columns(2)

with col_heat1:
    ct_sentimen = pd.crosstab(df_filtered['Topik'], df_filtered['Sentimen'])
    fig_heat_sentimen = go.Figure(data=go.Heatmap(
        z=ct_sentimen.values,
        x=ct_sentimen.columns,
        y=ct_sentimen.index,
        colorscale='RdBu_r',
        text=ct_sentimen.values,
        texttemplate="%{text}",
        textfont={"size": 16, "color": "black"}
    ))
    fig_heat_sentimen.update_layout(
        title='Topik vs Sentimen',
        xaxis_title='Sentimen', yaxis_title='Topik', height=450
    )
    st.plotly_chart(fig_heat_sentimen, use_container_width=True)

with col_heat2:
    ct_stance = pd.crosstab(df_filtered['Topik'], df_filtered['Stance'])
    fig_heat_stance = go.Figure(data=go.Heatmap(
        z=ct_stance.values,
        x=ct_stance.columns,
        y=ct_stance.index,
        colorscale='RdBu_r',
        text=ct_stance.values,
        texttemplate="%{text}",
        textfont={"size": 16, "color": "black"}
    ))
    fig_heat_stance.update_layout(
        title='Topik vs Stance',
        xaxis_title='Stance', yaxis_title='Topik', height=450
    )
    st.plotly_chart(fig_heat_stance, use_container_width=True)