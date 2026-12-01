import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ============================================================
# 1. PERSIAPAN DATA
# ============================================================
print("Memuat data...")
try:
    df = pd.read_excel('hasil_akhir_per_topik.xlsx')
    
    # Mapping angka topik LDA (1, 2, 3) menjadi nama topik
    if 'Topik_Utama (Angka)' in df.columns:
        topik_map = {
            1: 'Pembangunan', 
            2: 'Ekonomi', 
            3: 'Politik'
        }
        df['Topik'] = df['Topik_Utama (Angka)'].map(topik_map)
    else:
        df['Topik'] = 'Topik Tidak Diketahui'
        
    # Menghapus baris yang kosong
    df = df.dropna(subset=['Topik', 'Stance', 'Sentimen'])
    print(f"Total data siap divisualisasikan: {len(df)} tweet.")
    
except Exception as e:
    print(f"❌ ERROR memuat data: {e}")
    exit()

# Tema visualisasi seaborn
sns.set_theme(style="white")


# ============================================================
# 2. HEATMAP 1: TOPIK vs STANCE
# ============================================================
print("Membuat Heatmap 1: Topik vs Stance...")

ct_stance = pd.crosstab(df['Topik'], df['Stance'])

plt.figure(figsize=(8, 5))
# Menggunakan cmap='RdBu_r' untuk warna Merah-Biru
sns.heatmap(ct_stance, annot=True, fmt='d', cmap='RdBu_r', linewidths=1, linecolor='white')
plt.title('Heatmap Jumlah Tweet: Topik vs Stance', fontsize=14, fontweight='bold')
plt.ylabel('Topik Utama (LDA)', fontsize=12)
plt.xlabel('Stance', fontsize=12)
plt.tight_layout()
plt.show()


# ============================================================
# 3. HEATMAP 2: TOPIK vs SENTIMEN
# ============================================================
print("Membuat Heatmap 2: Topik vs Sentimen...")

ct_sentimen = pd.crosstab(df['Topik'], df['Sentimen'])

plt.figure(figsize=(8, 5))
sns.heatmap(ct_sentimen, annot=True, fmt='d', cmap='RdBu_r', linewidths=1, linecolor='white')
plt.title('Heatmap Jumlah Tweet: Topik vs Sentimen', fontsize=14, fontweight='bold')
plt.ylabel('Topik Utama (LDA)', fontsize=12)
plt.xlabel('Sentimen (Positif/Negatif)', fontsize=12)
plt.tight_layout()
plt.show()


# ============================================================
# 4. HEATMAP 3: SENTIMEN vs STANCE
# ============================================================
print("Membuat Heatmap 3: Sentimen vs Stance...")

ct_sentimen_stance = pd.crosstab(df['Sentimen'], df['Stance'])

plt.figure(figsize=(8, 5))
sns.heatmap(ct_sentimen_stance, annot=True, fmt='d', cmap='RdBu_r', linewidths=1, linecolor='white')
plt.title('Heatmap Jumlah Tweet: Sentimen vs Stance', fontsize=14, fontweight='bold')
plt.ylabel('Sentimen', fontsize=12)
plt.xlabel('Stance', fontsize=12)
plt.tight_layout()
plt.show()


# ============================================================
# 5. HEATMAP 4: GABUNGAN (TOPIK vs SENTIMEN & STANCE)
# ============================================================
print("Membuat Heatmap 4: Gabungan Topik, Sentimen, dan Stance...")

# Menggabungkan Sentimen dan Stance menjadi satu kolom baru
df['Sentimen_Stance'] = df['Sentimen'] + " & " + df['Stance']
ct_gabungan = pd.crosstab(df['Topik'], df['Sentimen_Stance'])

plt.figure(figsize=(10, 5))
sns.heatmap(ct_gabungan, annot=True, fmt='d', cmap='RdBu_r', linewidths=1, linecolor='white')
plt.title('Heatmap Gabungan: Topik vs (Sentimen & Stance)', fontsize=14, fontweight='bold')
plt.ylabel('Topik Utama (LDA)', fontsize=12)
plt.xlabel('Kombinasi Sentimen & Stance', fontsize=12)
plt.tight_layout()
plt.show()