"""
=============================================================
  Dataset 1 : Pima Indians Diabetes Database
  Task       : Binary Classification (Diabetes: 0 / 1)
  Source     : https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
  Features   : 8 fitur numerik (Pregnancies, Glucose, BloodPressure, …)
  Target     : Outcome (0 = tidak diabetes, 1 = diabetes)
=============================================================
Jalankan:
    pip install torch pandas scikit-learn matplotlib seaborn
    python dataset1_diabetes.py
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

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics          import (accuracy_score, f1_score,
                                      roc_auc_score, classification_report,
                                      confusion_matrix)

# ── pastikan ft_transformer_core ada di PATH ────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from ft_transformer_core import (FTTransformer, EarlyStopping,
                                  full_training, evaluate)

# ────────────────────────────────────────────────────────────
# 0. KONFIGURASI
# ────────────────────────────────────────────────────────────
CFG = dict(
    # ── path dataset ──────────────────────────────────────────
    csv_path      = "diabetes.csv",      # letakkan di folder yang sama

    # ── hyperparameter FT-Transformer ─────────────────────────
    d_token       = 32,   # dimensi embedding tiap token
    n_layers      = 3,    # jumlah Transformer block
    n_heads       = 4,    # jumlah attention head  (d_token % n_heads == 0)
    ffn_factor    = 4,    # hidden FFN = d_token × ffn_factor
    dropout       = 0.2,
    attn_dropout  = 0.0,

    # ── training ──────────────────────────────────────────────
    batch_size    = 64,
    lr            = 1e-3,
    weight_decay  = 1e-4,
    n_epochs      = 200,
    patience      = 20,   # early stopping patience

    # ── lain-lain ─────────────────────────────────────────────
    seed          = 42,
    test_size     = 0.15,
    val_size      = 0.15,
    output_dir    = "results_diabetes",
)

os.makedirs(CFG['output_dir'], exist_ok=True)
torch.manual_seed(CFG['seed'])
np.random.seed(CFG['seed'])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}\n")


# ────────────────────────────────────────────────────────────
# 1. LOAD & EKSPLORASI DATASET
# ────────────────────────────────────────────────────────────
print("=" * 55)
print("1. LOAD DATASET")
print("=" * 55)

df = None
if not os.path.exists(CFG['csv_path']):
    print(f"[WARN] PERINGATAN: '{CFG['csv_path']}' tidak ditemukan.")
    print("   Membuat dataset dummy 768 baris untuk demo...\n")
    rng = np.random.default_rng(42)
    n   = 768
    df  = pd.DataFrame({
        'Pregnancies'            : rng.integers(0, 17, n),
        'Glucose'               : rng.integers(50, 200, n),
        'BloodPressure'         : rng.integers(30, 120, n),
        'SkinThickness'         : rng.integers(0, 100, n),
        'Insulin'               : rng.integers(0, 850, n),
        'BMI'                   : rng.uniform(0, 67, n).round(1),
        'DiabetesPedigreeFunction': rng.uniform(0.07, 2.5, n).round(3),
        'Age'                   : rng.integers(21, 81, n),
        'Outcome'               : rng.integers(0, 2, n),
    })
else:
    try:
        df = pd.read_csv(CFG['csv_path'])
        print(f"[OK] Dataset berhasil dimuat dari {CFG['csv_path']}\n")
    except Exception as e:
        print(f"[ERROR] ERROR membaca CSV: {e}")
        print("   Menggunakan dummy data...\n")
        rng = np.random.default_rng(42)
        n   = 768
        df  = pd.DataFrame({
            'Pregnancies'            : rng.integers(0, 17, n),
            'Glucose'               : rng.integers(50, 200, n),
            'BloodPressure'         : rng.integers(30, 120, n),
            'SkinThickness'         : rng.integers(0, 100, n),
            'Insulin'               : rng.integers(0, 850, n),
            'BMI'                   : rng.uniform(0, 67, n).round(1),
            'DiabetesPedigreeFunction': rng.uniform(0.07, 2.5, n).round(3),
            'Age'                   : rng.integers(21, 81, n),
            'Outcome'               : rng.integers(0, 2, n),
        })

print(f"Shape dataset : {df.shape}")
print(f"Kolom         : {list(df.columns)}")
print(f"\nDistribusi target:\n{df['Outcome'].value_counts().to_string()}")
print(f"\nMissing values:\n{df.isnull().sum().to_string()}")

# FIX: Ganti nilai 0 dengan median tanpa memicu ChainedAssignmentError
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    if col in df.columns:
        null_count = (df[col] == 0).sum()
        if null_count > 0:
            print(f"  - Memperbaiki {null_count} nilai 0 di kolom '{col}'")
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())
    else:
        print(f"  [WARN] Kolom '{col}' tidak ditemukan dalam dataset")

print()
FEATURE_COLS = [c for c in df.columns if c != 'Outcome']
if 'Outcome' not in df.columns:
    raise ValueError("[ERROR] Kolom 'Outcome' (target) tidak ditemukan dalam dataset!")

TARGET_COL   = 'Outcome'
print(f"[OK] Fitur yang digunakan ({len(FEATURE_COLS)}): {FEATURE_COLS}")


# ────────────────────────────────────────────────────────────
# 2. PREPROCESSING & SPLIT
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("2. PREPROCESSING & SPLIT")
print("=" * 55)

X = df[FEATURE_COLS].values.astype(np.float32)
y = df[TARGET_COL].values.astype(np.int64)

if X.shape[0] < 100:
    print(f"[WARN] Dataset hanya memiliki {X.shape[0]} sampel")
    print("       Model mungkin tidak optimal untuk dataset kecil\n")

# Train / Val / Test  (70 / 15 / 15)
X_trval, X_test, y_trval, y_test = train_test_split(
    X, y, test_size=CFG['test_size'], random_state=CFG['seed'], stratify=y)
X_train, X_val, y_train, y_val   = train_test_split(
    X_trval, y_trval,
    test_size=CFG['val_size'] / (1 - CFG['test_size']),
    random_state=CFG['seed'], stratify=y_trval)

print(f"Split data: Train {X_train.shape[0]} | Val {X_val.shape[0]} | Test {X_test.shape[0]}")

# StandardScaler fit hanya pada train
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# FIX TAMBAHAN: Proteksi berlapis agar tidak ada sisa NaN yang lolos ke PyTorch
X_train = np.nan_to_num(X_train)
X_val   = np.nan_to_num(X_val)
X_test  = np.nan_to_num(X_test)

print(f"\n[OK] Preprocessing selesai:")
print(f"   Train : {X_train.shape[0]} sampel | Fitur: {X_train.shape[1]}")
print(f"   Val   : {X_val.shape[0]} sampel")
print(f"   Test  : {X_test.shape[0]} sampel")

# TensorDataset → DataLoader
def make_loader(X, y, shuffle=True):
    ds = TensorDataset(torch.FloatTensor(X), torch.LongTensor(y))
    return DataLoader(ds, batch_size=CFG['batch_size'], shuffle=shuffle)

train_loader = make_loader(X_train, y_train, shuffle=True)
val_loader   = make_loader(X_val,   y_val,   shuffle=False)
test_loader  = make_loader(X_test,  y_test,  shuffle=False)


# ────────────────────────────────────────────────────────────
# 3. BANGUN MODEL
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("3. ARSITEKTUR FT-TRANSFORMER")
print("=" * 55)

model = FTTransformer(
    n_features   = len(FEATURE_COLS),
    n_classes    = 2,
    d_token      = CFG['d_token'],
    n_layers     = CFG['n_layers'],
    n_heads      = CFG['n_heads'],
    ffn_factor   = CFG['ffn_factor'],
    dropout      = CFG['dropout'],
    attn_dropout = CFG['attn_dropout'],
).to(DEVICE)

print(model)
print(f"\n[OK] Model berhasil dibuat")
print(f"   Total parameter: {model.count_parameters():,}")

# Hitung bobot kelas (class_weight) karena imbalanced
cw      = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weights = torch.FloatTensor(cw).to(DEVICE)

criterion     = nn.CrossEntropyLoss(weight=weights)
optimizer     = torch.optim.AdamW(model.parameters(),
                                   lr=CFG['lr'], weight_decay=CFG['weight_decay'])

# FIX: Menghapus argument 'verbose' yang deprecated di PyTorch baru
scheduler     = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', factor=0.5, patience=8)
early_stopper = EarlyStopping(patience=CFG['patience'])


# ────────────────────────────────────────────────────────────
# 4. TRAINING
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("4. TRAINING")
print("=" * 55)
print(f"\n[START] Memulai training dengan {CFG['n_epochs']} epoch...\n")

t0      = time.time()
history = full_training(
    model, train_loader, val_loader,
    optimizer, criterion, scheduler, early_stopper,
    n_epochs=CFG['n_epochs'], device=DEVICE, verbose=True
)
elapsed = time.time() - t0
print(f"\n[OK] Training selesai dalam {elapsed:.1f} detik")


# ────────────────────────────────────────────────────────────
# 5. EVALUASI TEST SET
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("5. EVALUASI TEST SET")
print("=" * 55)

_, _, y_pred, y_true = evaluate(model, test_loader, criterion, DEVICE)

acc  = accuracy_score(y_true, y_pred)
f1   = f1_score(y_true, y_pred, average='macro')

# ROC-AUC (butuh probabilitas)
model.eval()
probs = []
with torch.no_grad():
    for xb, _ in test_loader:
        p = torch.softmax(model(xb.to(DEVICE)), dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
auc = roc_auc_score(y_true, probs)

print(f"Accuracy  : {acc:.4f}")
print(f"F1-score  : {f1:.4f}")
print(f"AUC-ROC   : {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['Non-Diabetes', 'Diabetes']))

# Simpan hasil
results = dict(
    dataset="Pima Diabetes",
    accuracy=round(acc, 4),
    f1_macro=round(f1, 4),
    auc_roc=round(auc, 4),
    training_time_sec=round(elapsed, 1),
    best_val_loss=round(min(history['val_loss']), 4),
    total_epochs=len(history['train_loss']),
    model_parameters=model.count_parameters(),
    dataset_shape=list(X.shape)
)
with open(f"{CFG['output_dir']}/results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"[OK] Hasil disimpan ke: {CFG['output_dir']}/results.json")


# ────────────────────────────────────────────────────────────
# 6. VISUALISASI
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("FT-Transformer – Pima Indians Diabetes Classification", 
             fontsize=14, fontweight='bold')

ep = range(1, len(history['train_loss']) + 1)

# (a) Loss curve
axes[0, 0].plot(ep, history['train_loss'], label='Train Loss', color='steelblue', linewidth=2)
axes[0, 0].plot(ep, history['val_loss'],   label='Val Loss',   color='tomato', linewidth=2)
axes[0, 0].set_title("Loss Curve", fontweight='bold')
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("Loss")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# (b) Accuracy curve
axes[0, 1].plot(ep, history['train_acc'], label='Train Acc', color='steelblue', linewidth=2)
axes[0, 1].plot(ep, history['val_acc'],   label='Val Acc',   color='tomato', linewidth=2)
axes[0, 1].set_title("Accuracy Curve", fontweight='bold')
axes[0, 1].set_xlabel("Epoch")
axes[0, 1].set_ylabel("Accuracy")
axes[0, 1].legend()
axes[0, 1].set_ylim(0, 1)
axes[0, 1].grid(True, alpha=0.3)

# (c) Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[1, 0],
            xticklabels=['Non-Diabetes', 'Diabetes'],
            yticklabels=['Non-Diabetes', 'Diabetes'],
            cmap='Blues', cbar_kws={'label': 'Count'})
axes[1, 0].set_title("Confusion Matrix", fontweight='bold')
axes[1, 0].set_xlabel("Predicted")
axes[1, 0].set_ylabel("Actual")

# (d) Metrics summary
axes[1, 1].axis('off')
metrics_text = f"""
MODEL PERFORMANCE SUMMARY
{'='*40}
Accuracy  : {acc:.4f} ({acc*100:.2f}%)
F1-Score  : {f1:.4f}
AUC-ROC   : {auc:.4f}

TRAINING INFO
{'='*40}
Total Epochs  : {len(history['train_loss'])}
Best Val Loss : {min(history['val_loss']):.4f}
Training Time : {elapsed:.1f} seconds

DATASET INFO
{'='*40}
Total Samples : {X.shape[0]}
Features      : {X.shape[1]}
Positive/Negative: {(y==1).sum()}/{(y==0).sum()}
"""
axes[1, 1].text(0.1, 0.5, metrics_text, fontsize=10, family='monospace',
                verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
save_path = f"{CFG['output_dir']}/training_curves.png"
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"[OK] Grafik disimpan ke: {save_path}")
plt.close()

print("\n" + "=" * 55)
print("[DONE] SELESAI! Dataset 1 (Diabetes) berhasil diproses")
print("=" * 55)
print(f"\n[RESULTS]:")
print(f"   Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
print(f"   F1-Score  : {f1:.4f}")
print(f"   AUC-ROC   : {auc:.4f}")
print(f"\n[FILES] Output file tersimpan di: {CFG['output_dir']}/")
print(f"   - results.json")
print(f"   - training_curves.png\n")