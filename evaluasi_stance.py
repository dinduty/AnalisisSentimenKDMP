import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("="*70)
print("EVALUASI STANCE PER TOPIK (MENDUKUNG / MENENTANG)")
print("="*70)

# ============================================================
# 1. Muat Data
# ============================================================
print("Membaca data hasil pelabelan...")

df = pd.read_excel('hasil_akhir_per_topik.xlsx').dropna(subset=['teks_bersih', 'Stance', 'Topik_Utama (Angka)'])

# MAPPING NAMA TOPIK (3 Topik)
topik_map = {
    1: 'Pembangunan', 
    2: 'Ekonomi', 
    3: 'Politik'
}

# ============================================================
# 2. Looping Evaluasi Untuk Setiap Topik
# ============================================================
for topik_angka, nama_topik in topik_map.items():
    print(f"\n" + "="*70)
    print(f"MENGEVALUASI TOPIK {topik_angka}: {nama_topik.upper()}")
    print("="*70)
    
    # Filter data khusus untuk topik ini
    df_topik = df[df['Topik_Utama (Angka)'] == topik_angka]
    
    if len(df_topik) < 10:
        print(f" Data untuk topik ini terlalu sedikit ({len(df_topik)} tweet). Dilewati.")
        continue
        
    X = df_topik['teks_bersih'].astype(str)
    y = df_topik['Stance']
    
    print(f"Total Tweet : {len(df_topik)}")
    print(f"Mendukung   : {len(df_topik[df_topik['Stance']=='Mendukung'])}")
    print(f"Menentang   : {len(df_topik[df_topik['Stance']=='Menentang'])}")
    
    # Bagi Data 70:30
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y 
        )
    except ValueError as e:
        print(f" Gagal membagi data (kemungkinan data satu kelas terlalu sedikit): {e}")
        continue
        
    # RTF & Naive Bayes (GridSearch)
    pipeline = Pipeline([
        ('rtf', CountVectorizer()), 
        ('nb', MultinomialNB())     
    ])
    param_grid = {'nb__alpha': [0.1, 0.5, 1.0]}
    
    # Latih model
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    # Prediksi
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    
    # Hitung Metrik (Weighted)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print("-" * 50)
    print(f"Alpha Terbaik  : {grid_search.best_params_['nb__alpha']}")
    print(f"Precision      : {prec:.4f}")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Recall         : {rec:.4f}")
    print(f"F1-Score       : {f1:.4f}")
    print("-" * 50)

print("\n Evaluasi Stance per Topik Selesai!")