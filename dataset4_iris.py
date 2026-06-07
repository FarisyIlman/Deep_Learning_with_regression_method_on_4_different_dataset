"""
=============================================================
  Dataset 4 : Iris Dataset
  Task       : Multi-class Classification (3 spesies bunga)
  Source     : https://www.kaggle.com/datasets/uciml/iris
  Features   : 4 fitur numerik (SepalLength, SepalWidth,
                               PetalLength, PetalWidth)
  Target     : Species (Iris-setosa / versicolor / virginica)
=============================================================
Catatan:
  Iris adalah dataset kecil (150 sampel), sehingga:
  - Gunakan d_token kecil & sedikit layer agar tidak overfit
  - Gunakan regularisasi lebih agresif (dropout tinggi)
  - K-Fold Cross Validation untuk estimasi kinerja yang robust
=============================================================
Jalankan:
    python dataset4_iris.py
=============================================================
"""

import os, sys, json, time
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection  import train_test_split, StratifiedKFold
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.metrics          import (accuracy_score, f1_score,
                                      classification_report, confusion_matrix)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from ft_transformer_core import (FTTransformer, EarlyStopping,
                                  full_training, evaluate)

# ────────────────────────────────────────────────────────────
# 0. KONFIGURASI
# ────────────────────────────────────────────────────────────
CFG = dict(
    csv_path      = "Iris.csv",

    # ── FT-Transformer (dikecilkan untuk dataset kecil) ────
    d_token       = 16,   # << kecil, dataset hanya 150 baris
    n_layers      = 2,
    n_heads       = 4,
    ffn_factor    = 4,
    dropout       = 0.30, # regularisasi lebih agresif
    attn_dropout  = 0.1,

    # ── Training ────────────────────────────────────────────
    batch_size    = 16,
    lr            = 5e-4,
    weight_decay  = 1e-3,
    n_epochs      = 300,
    patience      = 30,

    # ── K-Fold ──────────────────────────────────────────────
    n_folds       = 5,
    seed          = 42,
    test_size     = 0.20,   # 80 % train/val, 20 % test
    output_dir    = "results_iris",
)

os.makedirs(CFG['output_dir'], exist_ok=True)
torch.manual_seed(CFG['seed'])
np.random.seed(CFG['seed'])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}\n")


# ────────────────────────────────────────────────────────────
# 1. LOAD DATASET
# ────────────────────────────────────────────────────────────
print("=" * 55)
print("1. LOAD DATASET – Iris")
print("=" * 55)

if not os.path.exists(CFG['csv_path']):
    print(f"[WARN] '{CFG['csv_path']}' tidak ditemukan.")
    print("       Menggunakan sklearn.datasets.load_iris\n")
    from sklearn.datasets import load_iris
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['Species'] = [iris.target_names[i] for i in iris.target]
    TARGET_COL = 'Species'
else:
    df = pd.read_csv(CFG['csv_path'])
    # Hapus kolom ID jika ada
    drop_cols = [c for c in df.columns if 'id' in c.lower() or 'unnamed' in c.lower()]
    df.drop(columns=drop_cols, inplace=True, errors='ignore')
    # Deteksi target
    TARGET_CANDIDATES = ['Species', 'species', 'target', 'label', 'class']
    TARGET_COL = None
    for tc in TARGET_CANDIDATES:
        if tc in df.columns:
            TARGET_COL = tc; break
    if TARGET_COL is None:
        TARGET_COL = df.columns[-1]

print(f"Shape dataset : {df.shape}")
print(f"Kolom         : {list(df.columns)}")
print(f"Target        : '{TARGET_COL}'")
print(f"\nDistribusi target:\n{df[TARGET_COL].value_counts().to_string()}")

FEATURE_COLS = [c for c in df.columns if c != TARGET_COL]
print(f"\nFitur ({len(FEATURE_COLS)}): {FEATURE_COLS}")

# Bersihkan nilai kosong laten sebelum encoding
df.dropna(inplace=True)

le = LabelEncoder()
X  = df[FEATURE_COLS].values.astype(np.float32)
y  = le.fit_transform(df[TARGET_COL].astype(str)).astype(np.int64)
CLASS_NAMES = le.classes_
N_CLASSES   = len(CLASS_NAMES)
print(f"\nKelas ({N_CLASSES}): {list(CLASS_NAMES)}")


# ────────────────────────────────────────────────────────────
# 2. SPLIT TRAIN / TEST
# ────────────────────────────────────────────────────────────
X_train_all, X_test, y_train_all, y_test = train_test_split(
    X, y, test_size=CFG['test_size'], random_state=CFG['seed'], stratify=y)
print(f"\nTest set : {len(X_test)} sampel (tidak disentuh selama K-Fold)")


# ────────────────────────────────────────────────────────────
# 3. K-FOLD CROSS VALIDATION
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print(f"3. {CFG['n_folds']}-FOLD CROSS VALIDATION")
print("=" * 55)

kfold = StratifiedKFold(n_splits=CFG['n_folds'], shuffle=True, random_state=CFG['seed'])
fold_results = []

for fold, (tr_idx, val_idx) in enumerate(kfold.split(X_train_all, y_train_all), 1):
    print(f"\n─── Fold {fold}/{CFG['n_folds']} ───────────────────────")

    X_tr, X_val = X_train_all[tr_idx], X_train_all[val_idx]
    y_tr, y_val = y_train_all[tr_idx], y_train_all[val_idx]

    scaler = StandardScaler()
    X_tr  = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_val)

    # FIX TAMBAHAN: Proteksi mutlak anti-NaN di setiap iterasi fold
    X_tr  = np.nan_to_num(X_tr)
    X_val = np.nan_to_num(X_val)

    def make_loader(X, y, shuffle=True):
        ds = TensorDataset(torch.FloatTensor(X), torch.LongTensor(y))
        return DataLoader(ds, batch_size=CFG['batch_size'], shuffle=shuffle)

    tr_loader  = make_loader(X_tr,  y_tr)
    val_loader = make_loader(X_val, y_val, shuffle=False)

    # Bangun model baru tiap fold
    model = FTTransformer(
        n_features   = len(FEATURE_COLS),
        n_classes    = N_CLASSES,
        d_token      = CFG['d_token'],
        n_layers     = CFG['n_layers'],
        n_heads      = CFG['n_heads'],
        ffn_factor   = CFG['ffn_factor'],
        dropout      = CFG['dropout'],
        attn_dropout = CFG['attn_dropout'],
    ).to(DEVICE)

    criterion     = nn.CrossEntropyLoss()
    optimizer     = torch.optim.AdamW(model.parameters(),
                                       lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    
    # FIX: Menghapus argumen 'verbose' yang didepresiasi di versi baru
    scheduler     = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode='min', factor=0.5, patience=10)
    early_stopper = EarlyStopping(patience=CFG['patience'])

    history = full_training(
        model, tr_loader, val_loader, optimizer, criterion,
        scheduler, early_stopper, n_epochs=CFG['n_epochs'],
        device=DEVICE, verbose=False)

    _, _, y_pred, y_true = evaluate(model, val_loader, criterion, DEVICE)
    fold_acc = accuracy_score(y_true, y_pred)
    fold_f1  = f1_score(y_true, y_pred, average='macro')
    
    fold_results.append({
        'fold': fold, 'val_acc': fold_acc, 'val_f1': fold_f1,
        'model_state': model.state_dict(), 'scaler': scaler
    })
    print(f"  Fold {fold} Val Acc: {fold_acc:.4f} | F1: {fold_f1:.4f}")

mean_acc = np.mean([r['val_acc'] for r in fold_results])
std_acc  = np.std ([r['val_acc'] for r in fold_results])
mean_f1  = np.mean([r['val_f1']  for r in fold_results])
print(f"\n{'='*30}")
print(f"K-Fold Mean Accuracy : {mean_acc:.4f} ± {std_acc:.4f}")
print(f"K-Fold Mean F1-macro : {mean_f1:.4f}")


# ────────────────────────────────────────────────────────────
# 4. EVALUASI FINAL PADA TEST SET
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("4. EVALUASI TEST SET (Best Fold)")
print("=" * 55)

best_fold = max(fold_results, key=lambda r: r['val_acc'])
print(f"Best fold: {best_fold['fold']}  (Val Acc: {best_fold['val_acc']:.4f})")

# Rebuild model dengan state best fold
best_model = FTTransformer(
    n_features=len(FEATURE_COLS), n_classes=N_CLASSES,
    d_token=CFG['d_token'], n_layers=CFG['n_layers'],
    n_heads=CFG['n_heads'], ffn_factor=CFG['ffn_factor'],
    dropout=CFG['dropout'], attn_dropout=CFG['attn_dropout'],
).to(DEVICE)
best_model.load_state_dict(best_fold['model_state'])

best_scaler = best_fold['scaler']
X_test_sc   = best_scaler.transform(X_test)
X_test_sc   = np.nan_to_num(X_test_sc) # Proteksi akhir data uji

test_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_test_sc), torch.LongTensor(y_test)),
    batch_size=CFG['batch_size'], shuffle=False)

criterion = nn.CrossEntropyLoss()
_, _, y_pred, y_true = evaluate(best_model, test_loader, criterion, DEVICE)

test_acc = accuracy_score(y_true, y_pred)
test_f1  = f1_score(y_true, y_pred, average='macro')

print(f"Test Accuracy  : {test_acc:.4f}")
print(f"Test F1-macro  : {test_f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

results = dict(
    dataset       = "Iris",
    kfold_mean_acc= round(float(mean_acc), 4),
    kfold_std_acc = round(float(std_acc), 4),
    kfold_mean_f1 = round(float(mean_f1), 4),
    test_accuracy = round(test_acc, 4),
    test_f1_macro = round(test_f1, 4),
    n_classes     = N_CLASSES,
)
with open(f"{CFG['output_dir']}/results.json", "w") as f:
    json.dump(results, f, indent=2)


# ────────────────────────────────────────────────────────────
# 5. VISUALISASI
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
fig.suptitle("FT-Transformer – Iris K-Fold Cross Validation", fontsize=13, fontweight='bold')

# (a) K-Fold Val Accuracy per fold
folds = [r['fold']    for r in fold_results]
accs  = [r['val_acc'] for r in fold_results]
colors = ['steelblue' if a < max(accs) else 'gold' for a in accs]
bars = axes[0].bar(folds, accs, color=colors, edgecolor='black', width=0.4)
axes[0].axhline(mean_acc, color='red', linestyle='--', label=f'Mean={mean_acc:.4f}')
axes[0].set_title("Validation Accuracy per Fold", fontweight='bold')
axes[0].set_xlabel("Fold Index")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0, 1.1)
axes[0].legend(loc='lower left')
axes[0].grid(True, axis='y', alpha=0.3)

for bar, acc in zip(bars, accs):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{acc:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# (b) Confusion Matrix (test set)
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[1],
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap='Purples', cbar=False)
axes[1].set_title("Confusion Matrix (Holdout Test)", fontweight='bold')
axes[1].set_xlabel("Predicted Label")
axes[1].set_ylabel("True Label")

plt.tight_layout()
save_path = f"{CFG['output_dir']}/kfold_results.png"
plt.savefig(save_path, dpi=150)
plt.close()
print(f"\n[OK] Grafik K-Fold dan matriks konfusi disimpan ke: {save_path}")

print("\n" + "=" * 55)
print("[DONE] Keseluruhan pengujian Dataset 4 (Iris) selesai!")
print("=" * 55)
print(f"   K-Fold Mean Acc : {mean_acc:.4f} ± {std_acc:.4f}")
print(f"   Test Set Accuracy: {test_acc:.4f}\n")