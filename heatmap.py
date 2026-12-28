import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('output_heatmap', exist_ok=True)

# ============================================================
# HEATMAP DISTRIBUSI: TOPIK vs SENTIMEN & TOPIK vs STANCE
# ============================================================
df_all = pd.read_excel('hasil_akhir_per_topik.xlsx').dropna(
    subset=['Sentimen', 'Stance', 'Topik_Utama (Angka)']
)

df_all['Topik'] = df_all['Topik_Utama (Angka)'].map(
    {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}
)

for target in ['Sentimen', 'Stance']:
    ct = pd.crosstab(df_all['Topik'], df_all[target])

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        ct,
        annot=True,
        fmt='d',
        cmap='RdBu_r',
        linewidths=1,
        linecolor='white',
        cbar_kws={'label': 'Jumlah Tweet'}
    )
    plt.title(f'Heatmap Distribusi Topik vs {target}', fontweight='bold')
    plt.xlabel(target)
    plt.ylabel('Topik')
    plt.tight_layout()

    nama_file = f'output_heatmap/heatmap_distribusi_topik_{target.lower()}.png'
    plt.savefig(nama_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ {nama_file}")