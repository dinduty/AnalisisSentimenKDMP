import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

# ============================================================
# KONFIGURASI
# ============================================================
FILE_DATA = 'hasil_akhir_per_topik.xlsx'
FOLDER_OUT = 'output_evaluasi'
os.makedirs(FOLDER_OUT, exist_ok=True)

topik_map = {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}

print("Membaca data...")
df = pd.read_excel(FILE_DATA).dropna(
    subset=['teks_bersih', 'Sentimen', 'Stance', 'Topik_Utama (Angka)']
)
print(f"Total data: {len(df)} tweet\n")

# ============================================================
# FUNGSI: LATIH NB + GRIDSEARCH + METRIK
# ============================================================
def latih_dan_evaluasi(X, y, label_target):
    """Latih pipeline TF-IDF + NB, kembalikan metrik & model terbaik."""
    if y.nunique() < 2:
        print(f"⚠️ Hanya 1 kelas untuk {label_target}, dilewati.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, min_df=2)),
        ('nb', MultinomialNB())
    ])
    param_grid = {'nb__alpha': [0.1, 0.5, 1.0]}

    grid = GridSearchCV(pipeline, param_grid, cv=3,
                        scoring='accuracy', n_jobs=1)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    y_pred = best.predict(X_test)

    return {
        'alpha': grid.best_params_['nb__alpha'],
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'y_test': y_test,
        'y_pred': y_pred,
        'model': best,
        'X_test': X_test,
    }

# ============================================================
# FUNGSI: CONFUSION MATRIX 2x2 VISUAL
# ============================================================
def gambar_cm_2x2(y_aktual, y_prediksi, judul, nama_file):
    labels = sorted(list(set(y_aktual) | set(y_prediksi)))
    label_0, label_1 = labels[0], labels[1]  # Negatif/Menentang, Positif/Mendukung

    cm = confusion_matrix(y_aktual, y_prediksi, labels=[label_0, label_1])
    TN = cm[0, 0]
    FP = cm[0, 1]
    FN = cm[1, 0]
    TP = cm[1, 1]

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    warna_tepat = '#ffedce'
    warna_salah = '#c1d9ed'

    # Baris atas = Actual label_1 ; Baris bawah = Actual label_0
    ax.add_patch(patches.Rectangle((0, 0.5), 0.5, 0.5, facecolor=warna_salah, edgecolor='black', lw=2))
    ax.add_patch(patches.Rectangle((0.5, 0.5), 0.5, 0.5, facecolor=warna_tepat, edgecolor='black', lw=2))
    ax.add_patch(patches.Rectangle((0, 0), 0.5, 0.5, facecolor=warna_tepat, edgecolor='black', lw=2))
    ax.add_patch(patches.Rectangle((0.5, 0), 0.5, 0.5, facecolor=warna_salah, edgecolor='black', lw=2))

    ax.text(0.25, 0.75, f"FN\n{FN}", ha='center', va='center', fontsize=18, fontweight='bold')
    ax.text(0.75, 0.75, f"TP\n{TP}", ha='center', va='center', fontsize=18, fontweight='bold')
    ax.text(0.25, 0.25, f"TN\n{TN}", ha='center', va='center', fontsize=18, fontweight='bold')
    ax.text(0.75, 0.25, f"FP\n{FP}", ha='center', va='center', fontsize=18, fontweight='bold')

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])

    ax.text(0.25, 1.08, label_0, ha='center', fontsize=12)
    ax.text(0.75, 1.08, label_1, ha='center', fontsize=12)
    ax.text(0.5, 1.20, "Predicted", ha='center', fontsize=14, fontweight='bold')

    ax.text(-0.15, 0.75, label_1, ha='center', rotation=90, fontsize=12)
    ax.text(-0.15, 0.25, label_0, ha='center', rotation=90, fontsize=12)
    ax.text(-0.35, 0.5, "Actual", ha='center', rotation=90, fontsize=14, fontweight='bold')

    ax.set_title(judul, fontsize=14, fontweight='bold', pad=68)
    plt.tight_layout()
    plt.savefig(nama_file, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"  ✅ {nama_file}")

# ============================================================
# A. EVALUASI GLOBAL (Sentimen & Stance)
# ============================================================
print("="*70)
print("A. EVALUASI GLOBAL")
print("="*70)
hasil_global = []

for target in ['Sentimen', 'Stance']:
    print(f"\n--- {target} (GLOBAL) ---")
    r = latih_dan_evaluasi(df['teks_bersih'], df[target], target)
    if r is None:
        continue
    print(f"Alpha terbaik : {r['alpha']}")
    print(f"Accuracy      : {r['accuracy']:.4f}")
    print(f"Precision     : {r['precision']:.4f}")
    print(f"Recall        : {r['recall']:.4f}")
    print(f"F1-Score      : {r['f1']:.4f}")
    hasil_global.append({
        'Target': target,
        'Alpha': r['alpha'],
        'Accuracy': round(r['accuracy'], 4),
        'Precision': round(r['precision'], 4),
        'Recall': round(r['recall'], 4),
        'F1': round(r['f1'], 4),
    })

    # Confusion matrix global
    gambar_cm_2x2(
        r['y_test'], r['y_pred'],
        judul=f"Confusion Matrix - {target}",
        nama_file=os.path.join(FOLDER_OUT, f"cm_global_{target.lower()}.png")
    )

# ============================================================
# B. EVALUASI PER TOPIK (Sentimen & Stance)
# ============================================================
print("\n" + "="*70)
print("B. EVALUASI PER TOPIK")
print("="*70)

for target in ['Sentimen', 'Stance']:
    print(f"\n{'='*50}\nTARGET: {target}\n{'='*50}")
    hasil_per_topik = []

    for topik_angka, nama_topik in topik_map.items():
        print(f"\n--- {target} | Topik {topik_angka}: {nama_topik} ---")
        df_topik = df[df['Topik_Utama (Angka)'] == topik_angka]
        if len(df_topik) < 10:
            print("⚠️ Data terlalu sedikit, dilewati.")
            continue

        # Pastikan hanya 2 kelas
        if target == 'Sentimen':
            df_topik = df_topik[df_topik['Sentimen'].isin(['Positif', 'Negatif'])]
        else:
            df_topik = df_topik[df_topik['Stance'].isin(['Mendukung', 'Menentang'])]

        if df_topik[target].nunique() < 2:
            print("⚠️ Hanya 1 kelas, dilewati.")
            continue

        r = latih_dan_evaluasi(df_topik['teks_bersih'], df_topik[target],
                               f"{target}_{nama_topik}")
        if r is None:
            continue

        print(f"Total tweet   : {len(df_topik)}")
        print(f"Alpha terbaik : {r['alpha']}")
        print(f"Accuracy      : {r['accuracy']:.4f}")
        print(f"Precision     : {r['precision']:.4f}")
        print(f"Recall        : {r['recall']:.4f}")
        print(f"F1-Score      : {r['f1']:.4f}")

        hasil_per_topik.append({
            'Target': target,
            'Topik': nama_topik,
            'Total': len(df_topik),
            'Alpha': r['alpha'],
            'Accuracy': round(r['accuracy'], 4),
            'Precision': round(r['precision'], 4),
            'Recall': round(r['recall'], 4),
            'F1': round(r['f1'], 4),
        })

        # Confusion matrix per topik
        gambar_cm_2x2(
            r['y_test'], r['y_pred'],
            judul=f"Confusion Matrix - {target} | {nama_topik}",
            nama_file=os.path.join(
                FOLDER_OUT, f"cm_{target.lower()}_{nama_topik.lower()}.png"
            )
        )

    # Simpan hasil per topik ke Excel (1 sheet per target)
    if hasil_per_topik:
        pd.DataFrame(hasil_per_topik).to_excel(
            os.path.join(FOLDER_OUT, f'evaluasi_{target.lower()}_per_topik.xlsx'),
            index=False
        )

# ============================================================
# C. SIMPAN SEMUA HASIL GLOBAL
# ============================================================
if hasil_global:
    pd.DataFrame(hasil_global).to_excel(
        os.path.join(FOLDER_OUT, 'evaluasi_global.xlsx'),
        index=False
    )

# ============================================================
# D. PREDIKSI NAIVE BAYES UNTUK SEMUA DATA (untuk Wordcloud)
# ============================================================
print("\n" + "="*70)
print("D. PREDIKSI NAIVE BAYES UNTUK SEMUA DATA")
print("="*70)

df_all = df.copy()

# Latih model final (semua data) untuk Sentimen
pipe_sent = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, min_df=2)),
    ('nb', MultinomialNB())
])
pipe_sent.fit(df_all['teks_bersih'], df_all['Sentimen'])
df_all['Prediksi_Sentimen_NB'] = pipe_sent.predict(df_all['teks_bersih'])

# Latih model final (semua data) untuk Stance
pipe_stance = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, min_df=2)),
    ('nb', MultinomialNB())
])
pipe_stance.fit(df_all['teks_bersih'], df_all['Stance'])
df_all['Prediksi_Stance_NB'] = pipe_stance.predict(df_all['teks_bersih'])

print("\nDistribusi Prediksi Sentimen NB:")
print(df_all['Prediksi_Sentimen_NB'].value_counts())
print("\nDistribusi Prediksi Stance NB:")
print(df_all['Prediksi_Stance_NB'].value_counts())

# Simpan ke sheet baru di hasil_akhir_per_topik.xlsx
with pd.ExcelWriter(FILE_DATA, engine='openpyxl',
                    mode='a', if_sheet_exists='replace') as writer:
    df_all.to_excel(writer, sheet_name='PREDIKSI_NB', index=False)


# ============================================================
# D. SIMPAN HASIL PREDIKSI DATA UJI (70:30) — SHEET TERPISAH
# ============================================================
print("\n" + "="*70)
print("D. MENYIMPAN HASIL PREDIKSI DATA UJI (70:30) PER KONTEKS")
print("="*70)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import pandas as pd
import os

FILE_DATA = 'hasil_akhir_per_topik.xlsx'
df = pd.read_excel(FILE_DATA).dropna(
    subset=['teks_bersih', 'Sentimen', 'Stance', 'Topik_Utama (Angka)']
)
topik_map = {1: 'Pembangunan', 2: 'Ekonomi', 3: 'Politik'}

def latih_prediksi_test(df_sub, target):
    """Latih NB pada 70% data, kembalikan DataFrame data uji + prediksi."""
    X = df_sub['teks_bersih'].astype(str)
    y = df_sub[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, min_df=2)),
        ('nb', MultinomialNB())
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    return pd.DataFrame({
        'teks_bersih': X_test.values,
        'Aktual': y_test.values,
        'Prediksi_NB': y_pred,
    })

# ---------- Global ----------
for target in ['Sentimen', 'Stance']:
    df_test = latih_prediksi_test(df, target)
    sheet_name = f'TEST_GLOBAL_{target.upper()}'
    with pd.ExcelWriter(FILE_DATA, engine='openpyxl',
                        mode='a', if_sheet_exists='replace') as w:
        df_test.to_excel(w, sheet_name=sheet_name, index=False)
    print(f"✅ {sheet_name}: {len(df_test)} baris")

# ---------- Per topik ----------
for target in ['Sentimen', 'Stance']:
    semua = []
    for topik_angka, nama_topik in topik_map.items():
        df_topik = df[df['Topik_Utama (Angka)'] == topik_angka]
        if len(df_topik) < 10:
            continue
        if target == 'Sentimen':
            df_topik = df_topik[df_topik['Sentimen'].isin(['Positif', 'Negatif'])]
        else:
            df_topik = df_topik[df_topik['Stance'].isin(['Mendukung', 'Menentang'])]
        if df_topik[target].nunique() < 2:
            continue

        df_test = latih_prediksi_test(df_topik, target)
        df_test.insert(0, 'Topik', nama_topik)
        semua.append(df_test)

    if semua:
        df_all = pd.concat(semua, ignore_index=True)
        sheet_name = f'TEST_PER_TOPIK_{target.upper()}'
        with pd.ExcelWriter(FILE_DATA, engine='openpyxl',
                            mode='a', if_sheet_exists='replace') as w:
            df_all.to_excel(w, sheet_name=sheet_name, index=False)
        print(f"✅ {sheet_name}: {len(df_all)} baris")

print("\nSelesai. Cek sheet TEST_* di hasil_akhir_per_topik.xlsx")
print("\n✅ SELESAI! Semua evaluasi & confusion matrix tersimpan di folder:", FOLDER_OUT)