import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io
import re

# ============================================================
# 1. KONFIGURASI HALAMAN & CSS
# ============================================================
st.set_page_config(page_title="Dashboard Analisis KDMP", layout="wide", page_icon="🏢", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    .main-title { font-size: 36px; font-weight: bold; color: #b91d22; text-align: center; margin-bottom: 20px; }
    .sub-title { font-size: 18px; text-align: center; color: #555; margin-bottom: 30px; }
    
    /* CSS untuk bikin kotak metrik ringkasan */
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
    </style>
""", unsafe_allow_html=True)

# ============================================================
# 2. FUNGSI BANTUAN & KAMUS
# ============================================================
TOPIK_MAP = {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}

KATA_DIBUANG = set([
    "kdmp", "kopdes", "koperasi", "merah", "putih", "desa", "kelurahan", 
    "program", "pemerintah", "indonesia", "prabowo", "mbg", "yg", "yang", 
    "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu", "adalah"
])

# Memuat Kamus Sentimen
def load_kamus_excel(filepath):
    df_pos = pd.read_excel(filepath, sheet_name='Positif')
    df_neg = pd.read_excel(filepath, sheet_name='Negatif')
    df_kon = pd.read_excel(filepath, sheet_name='Konteks')
    kamus_pos = {str(k).lower().strip(): float(b) for k, b in zip(df_pos['Kata/Frasa'], df_pos['Bobot'])}
    kamus_neg = {str(k).lower().strip(): float(b) for k, b in zip(df_neg['Kata/Frasa'], df_neg['Bobot'])}
    negasi = set(df_kon[df_kon['Kategori'] == 'Negasi']['Kata/Frasa'].str.lower().str.strip())
    intensifier = set(df_kon[df_kon['Kategori'].str.contains('Intensifier', na=False)]['Kata/Frasa'].str.lower().str.strip())
    return kamus_pos, kamus_neg, negasi, intensifier

try:
    KAMUS_POS, KAMUS_NEG, KATA_NEGASI, KATA_PENGUAT = load_kamus_excel('kamus_sentimen_indonesia.xlsx')
except:
    st.warning("File kamus_sentimen_indonesia.xlsx tidak ditemukan. Fitur analisis teks baru mungkin tidak akurat.")

# Kamus Stance
kata_dukung = set(['bagus', 'baik', 'setuju', 'dukung', 'bantu', 'manfaat', 'maju', 'sukses', 'apresiasi', 'semangat', 'lanjutkan', 'mendukung', 'bermanfaat', 'sejahtera', 'makmur'])
kata_tentang = set(['tolak', 'kritik', 'protes', 'kecewa', 'gagal', 'buruk', 'jelek', 'parah', 'korup', 'bohong', 'rugi', 'mahal', 'hentikan', 'batal', 'menolak', 'mengkritik', 'merugikan', 'mubazir', 'sia-sia'])

def prediksi_sentimen(teks):
    if not isinstance(teks, str) or teks.strip() == "": return "Positif"
    kata_list = teks.split()
    skor_total = 0
    negasi_aktif = False
    for kata in kata_list:
        if kata in KATA_NEGASI: negasi_aktif = True; continue
        pengali = 1.5 if kata in KATA_PENGUAT else 1.0
        if kata in KATA_PENGUAT: continue
        bobot = 0
        if kata in KAMUS_NEG: bobot = KAMUS_NEG[kata]
        elif kata in KAMUS_POS: bobot = KAMUS_POS[kata]
        if bobot != 0:
            if negasi_aktif: bobot *= -1
            skor_total += (bobot * pengali)
        negasi_aktif = False
    return "Positif" if skor_total >= 0 else "Negatif"

def prediksi_stance(teks):
    if not isinstance(teks, str) or teks.strip() == "": return "Menentang"
    kata_list = teks.split()
    skor_d, skor_t = 0, 0
    negasi = False
    for kata in kata_list:
        if kata in KATA_NEGASI: negasi = True; continue
        if kata in kata_dukung: 
            skor_t += 1 if negasi else 0
            skor_d += 0 if negasi else 1
        elif kata in kata_tentang: 
            skor_d += 1 if negasi else 0
            skor_t += 0 if negasi else 1
        negasi = False
    if skor_d > skor_t: return "Mendukung"
    elif skor_t > skor_d: return "Menentang"
    if any(k in kata_list for k in ['parah', 'jelek', 'buruk', 'korup', 'salah']): return "Menentang"
    if any(k in kata_list for k in ['bagus', 'baik', 'hebat', 'maju']): return "Mendukung"
    return "Menentang"

def get_template_excel():
    template_df = pd.DataFrame({'teks_bersih': ['contoh teks bersih'], 'Topik_Utama (Angka)': [1], 'Sentimen': ['Positif'], 'Stance': ['Mendukung']})
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        template_df.to_excel(writer, index=False, sheet_name='Data')
    return output.getvalue()

@st.cache_data
def load_default_data():
    try:
        df = pd.read_excel('hasil_akhir_per_topik.xlsx')
        if 'Topik_Utama (Angka)' in df.columns:
            df['Topik'] = df['Topik_Utama (Angka)'].map(TOPIK_MAP)
        else: df['Topik'] = 'Tidak Diketahui'
        return df.dropna(subset=['teks_bersih', 'Topik', 'Stance', 'Sentimen'])
    except: return None

def process_uploaded_file(uploaded_file):
    try:
        df = pd.read_excel(uploaded_file)
        if 'Topik_Utama (Angka)' in df.columns:
            df['Topik'] = df['Topik_Utama (Angka)'].map(TOPIK_MAP)
        elif 'Topik' not in df.columns: df['Topik'] = 'Tidak Diketahui'
        return df.dropna(subset=['teks_bersih'])
    except: return None

def plot_wordcloud(text, title, colormap):
    if not text.strip(): st.info(f"Belum ada data."); return
    wc = WordCloud(width=800, height=400, background_color='white', colormap=colormap, max_words=100, collocations=False, stopwords=KATA_DIBUANG).generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)

# ============================================================
# 3. HEADER
# ============================================================
st.markdown('<div class="main-title">Dashboard Analisis Opini Program Kopdes Merah Putih</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Visualisasi Data Twitter/X (LDA Topik, Sentimen Tunggal, dan Stance)</div>', unsafe_allow_html=True)

# ============================================================
# 4. SIDEBAR
# ============================================================
# LOGO KOPDES
try:
    st.sidebar.image("logo_kopdes.jpg", use_container_width=True)
except:
    st.sidebar.warning("Logo tidak ditemukan. Pastikan file 'logo_kopdes.jpg' ada di folder.")

st.sidebar.markdown("<h3 style='text-align: center; color: #b91d22;'>KOPDES MERAH PUTIH</h3>", unsafe_allow_html=True)
st.sidebar.divider()

# A. Analisis Teks Realtime
st.sidebar.subheader("🔮 Analisis Teks Baru")
input_teks = st.sidebar.text_area("Ketik opini tentang KDMP:", height=80)

if st.sidebar.button("Analisis Teks", use_container_width=True):
    if input_teks.strip() == "":
        st.sidebar.warning("Teks tidak boleh kosong!")
    else:
        teks_bersih = input_teks.lower()
        teks_bersih = re.sub(r'[^\w\s]', '', teks_bersih)
        
        hasil_sentimen = prediksi_sentimen(teks_bersih)
        hasil_stance = prediksi_stance(teks_bersih)
        
        warna_sentimen = "#3498DB" if hasil_sentimen == "Positif" else "#E74C3C"
        warna_stance = "#2ECC71" if hasil_stance == "Mendukung" else "#F39C12"
        
        st.sidebar.success("Hasil Prediksi:")
        st.sidebar.markdown(f"**Sentimen:** <span style='color:{warna_sentimen}; font-size:18px; font-weight:bold;'>{hasil_sentimen}</span>", unsafe_allow_html=True)
        st.sidebar.markdown(f"**Stance:** <span style='color:{warna_stance}; font-size:18px; font-weight:bold;'>{hasil_stance}</span>", unsafe_allow_html=True)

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

if df is None:
    st.warning("File data default tidak ditemukan. Silakan upload file.")
    st.stop()

st.sidebar.divider()

# C. Filter Data
st.sidebar.subheader("🔍 Filter Data")
topik_pilihan = st.sidebar.multiselect("Pilih Topik:", df['Topik'].unique(), default=df['Topik'].unique())
stance_pilihan = st.sidebar.multiselect("Pilih Stance:", df['Stance'].unique(), default=df['Stance'].unique())
sentimen_pilihan = st.sidebar.multiselect("Pilih Sentimen:", df['Sentimen'].unique(), default=df['Sentimen'].unique())

df_filtered = df[(df['Topik'].isin(topik_pilihan)) & (df['Stance'].isin(stance_pilihan)) & (df['Sentimen'].isin(sentimen_pilihan))]

st.sidebar.divider()

# D. Tabel Data di Sidebar (50 Baris)
st.sidebar.subheader("📝 Sampel Data (50 Baris)")
with st.sidebar.expander("Lihat Tabel Data"):
    cols_to_show = ['teks_bersih', 'Topik', 'Sentimen', 'Stance']
    if 'username' in df_filtered.columns: cols_to_show.insert(0, 'username')
    st.dataframe(df_filtered[cols_to_show].head(50), use_container_width=True, height=400)


# ============================================================
# 5. KONTEN UTAMA: METRIK RINGKASAN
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
# 6. GRAFIK DISTRIBUSI
# ============================================================
st.markdown("### 📈 Distribusi Sebaran Data")
col_chart1, col_chart2, col_chart3 = st.columns(3)

with col_chart1:
    fig_topik = px.pie(df_filtered, names='Topik', title='Sebaran Topik (LDA)', hole=0.4, color_discrete_sequence=px.colors.sequential.Teal)
    st.plotly_chart(fig_topik, use_container_width=True)
with col_chart2:
    fig_sentimen = px.pie(df_filtered, names='Sentimen', title='Sebaran Sentimen', hole=0.5, color='Sentimen', color_discrete_map={'Positif':'#3498DB', 'Negatif':'#E74C3C'})
    st.plotly_chart(fig_sentimen, use_container_width=True)
with col_chart3:
    fig_stance = px.pie(df_filtered, names='Stance', title='Sebaran Stance', hole=0.6, color='Stance', color_discrete_map={'Mendukung':'#2ECC71', 'Menentang':'#E74C3C'})
    st.plotly_chart(fig_stance, use_container_width=True)

st.divider()

# ============================================================
# 7. WORDCLOUD
# ============================================================
st.markdown("### 🎨 Visualisasi Kata Dominan (Wordcloud per Topik)")
tab_sentimen, tab_stance = st.tabs(["Wordcloud Sentimen (Positif/Negatif)", "Wordcloud Stance (Mendukung/Menentang)"])

with tab_sentimen:
    topik_tabs = st.tabs(list(TOPIK_MAP.values()))
    for i, t_tab in enumerate(topik_tabs):
        topik_aktif = TOPIK_MAP[i+1]
        with t_tab:
            col_w1, col_w2 = st.columns(2)
            df_t = df_filtered[df_filtered['Topik'] == topik_aktif]
            with col_w1: plot_wordcloud(' '.join(df_t[df_t['Sentimen'] == 'Positif']['teks_bersih']), f'Positif - {topik_aktif}', 'Blues')
            with col_w2: plot_wordcloud(' '.join(df_t[df_t['Sentimen'] == 'Negatif']['teks_bersih']), f'Negatif - {topik_aktif}', 'Reds')

with tab_stance:
    topik_tabs = st.tabs(list(TOPIK_MAP.values()))
    for i, t_tab in enumerate(topik_tabs):
        topik_aktif = TOPIK_MAP[i+1]
        with t_tab:
            col_w3, col_w4 = st.columns(2)
            df_t = df_filtered[df_filtered['Topik'] == topik_aktif]
            with col_w3: plot_wordcloud(' '.join(df_t[df_t['Stance'] == 'Mendukung']['teks_bersih']), f'Mendukung - {topik_aktif}', 'Greens')
            with col_w4: plot_wordcloud(' '.join(df_t[df_t['Stance'] == 'Menentang']['teks_bersih']), f'Menentang - {topik_aktif}', 'Oranges')

st.divider()

# ============================================================
# 8. HEATMAP GABUNGAN (PALING BAWAH)
# ============================================================
st.markdown("### 🔥 Heatmap Topik vs Sentimen & Stance")
df_filtered['Sentimen_Stance'] = df_filtered['Sentimen'] + " & " + df_filtered['Stance']
ct_gabungan = pd.crosstab(df_filtered['Topik'], df_filtered['Sentimen_Stance'])

fig_heat_gabungan = go.Figure(data=go.Heatmap(
    z=ct_gabungan.values, x=ct_gabungan.columns, y=ct_gabungan.index,
    colorscale='RdBu_r', text=ct_gabungan.values, texttemplate="%{text}", textfont={"size": 16, "color": "black"}
))
fig_heat_gabungan.update_layout(xaxis_title='Kombinasi Sentimen & Stance', yaxis_title='Topik', height=450)
st.plotly_chart(fig_heat_gabungan, use_container_width=True)