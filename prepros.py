import re
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ============================================================
# 1. MEMUAT KAMUS NORMALISASI (SLANG) & KAMUS INGGRIS
# ============================================================
def load_kamus_slang(path_csv):
    """Membaca kamus tidak baku -> baku dari CSV."""
    df = pd.read_csv(path_csv, encoding='utf-8-sig', sep=';')  
    df.columns = ['kata_tidak_baku', 'kata_baku']
    kamus = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in zip(df['kata_tidak_baku'], df['kata_baku'])
    }
    return kamus

def load_kamus_inggris(path_excel):
    """Membaca kamus English -> Indonesia dari Excel."""
    df = pd.read_excel(path_excel, sheet_name='Kamus Inggris-Indonesia')
    # Kita ambil kolom English dan Bahasa Indonesia, jadikan dictionary
    kamus = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in zip(df['English'], df['Bahasa Indonesia'])
    }
    return kamus

# Load kedua kamus
KAMUS_SLANG = load_kamus_slang('kamus_tidak_baku_ke_baku_unduh.csv')
KAMUS_INGGRIS = load_kamus_inggris('Kamus_Bahasa_Inggris_Indonesia.xlsx')


# ============================================================
# 2. TAHAP PRA-PROSES
# ============================================================
STOPWORDS = set("""
dan yang di ke dari untuk pada dengan dalam adalah ini itu atau juga sih dong deh kan
akan sudah telah bisa tidak bukan ada oleh karena sebagai agar supaya kok lah loh lho
kalau jika maka namun tetapi tapi sedangkan bahwa para kami kita mereka mah
dia ia saya aku kamu anda engkau nya pun lah kah tah jadi apa saja mengapa apa haru
masih cuma sangat memang bakal lagi mau harus ya begitu hanya tuju pak seperti bang mau
to not that this for and it are with all on is of off do the tp jd si ki an
""".split())

def case_folding(text):
    return text.lower()

def cleaning(text):
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#\w+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenizing(text):
    return text.split()

def terjemahkan_inggris(tokens, kamus=KAMUS_INGGRIS):
    """Menerjemahkan token bahasa Inggris ke Indonesia menggunakan kamus Excel."""
    hasil = []
    for tok in tokens:
        # Jika kata ada di kamus Inggris, ganti dengan bahasa Indonesia
        if tok in kamus:
            hasil.append(kamus[tok])
        else:
            hasil.append(tok)
    return hasil

def normalisasi_slang(tokens, kamus=KAMUS_SLANG):
    """Menormalisasi kata gaul/singkatan ke bahasa baku."""
    hasil = []
    for tok in tokens:
        if tok in kamus:
            hasil.append(kamus[tok])
        else:
            tok_clean = tok.replace('-', '')
            hasil.append(kamus.get(tok_clean, tok))
    return hasil

def stopword_removal(tokens, stopwords=STOPWORDS):
    return [tok for tok in tokens if tok not in stopwords and len(tok) > 1]

_factory = StemmerFactory()
STEMMER = _factory.create_stemmer()

STEM_CACHE = {}

def stem_cached(tok):
    hasil = STEM_CACHE.get(tok)
    if hasil is None:
        hasil = STEMMER.stem(tok)
        STEM_CACHE[tok] = hasil
    return hasil

def stemming(tokens):
    return [stem_cached(tok) for tok in tokens]

def preprocess_to_string(text):
    if not isinstance(text, str):
        return ""
    
    text = case_folding(text)
    text = cleaning(text)
    tokens = tokenizing(text)
    
    # TAHAP BARU: Terjemahkan bahasa Inggris ke Indonesia
    tokens = terjemahkan_inggris(tokens) 
    
    # Lanjut normalisasi kata gaul
    tokens = normalisasi_slang(tokens)
    
    tokens = stopword_removal(tokens)
    tokens = stemming(tokens)          
    tokens = [t for t in tokens if t.strip()]
    
    return ' '.join(tokens)


# ============================================================
# 3. EKSEKUSI DATA EXCEL
# ============================================================
if __name__ == '__main__':
    INPUT_FILE  = 'tweet kopdes.xlsx' 
    OUTPUT_FILE = 'tweet_kopdes_preprocessed.xlsx'

    print(f"Sedang membaca file {INPUT_FILE}...")

    try:
        df = pd.read_excel(INPUT_FILE, sheet_name='Sheet1')

        print(f"Berhasil memuat {len(df)} baris data.")
        print("Sedang memproses teks (folding, cleaning, translate, normalisasi, stemming)...")

        total = len(df)
        hasil_bersih = []
        for i, t in enumerate(df['teks'], start=1):
            hasil_bersih.append(preprocess_to_string(t))
            if i % 200 == 0 or i == total:
                print(f"  progress: {i}/{total} baris "
                      f"| cache stemming: {len(STEM_CACHE)} kata unik")
        df['teks_bersih'] = hasil_bersih

        df.to_excel(OUTPUT_FILE, index=False)
        print(f"\n SUKSES! File hasil disimpan dengan nama: {OUTPUT_FILE}")

        print("\n=== CONTOH HASIL ===")
        for i in range(min(3, len(df))):
            print('ASLI   :', str(df['teks'].iloc[i])[:100])
            print('BERSIH :', str(df['teks_bersih'].iloc[i])[:100])
            print('-' * 80)

    except FileNotFoundError:
        print(f"\n ERROR: File '{INPUT_FILE}' atau file kamus tidak ditemukan.")
    except Exception as e:
        print(f"\n ERROR: {e}")