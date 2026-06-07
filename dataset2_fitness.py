"""
=============================================================
  Dataset 2 : Fitness Classification Dataset (Synthetic)
  Task       : Multi-class Classification (Fitness Level)
  Source     : https://www.kaggle.com/datasets/muhammedderric/
               fitness-classification-dataset-synthetic
  File       : fitness_dataset.csv
  Target     : fitness_level  (e.g. Beginner / Intermediate / Advanced)
=============================================================
Jalankan:
    python dataset2_fitness.py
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
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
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
    csv_path      = "fitness_dataset.csv",

    # ── FT-Transformer ─────────────────────────────────────
    d_token       = 64,
    n_layers      = 3,
    n_heads       = 8,
    ffn_factor    = 4,
    dropout       = 0.15,
    attn_dropout  = 0.0,

    # ── Training ────────────────────────────────────────────
    batch_size    = 64,
    lr            = 5e-4,
    weight_decay  = 1e-4,
    n_epochs      = 200,
    patience      = 20,

    seed          = 42,
    test_size     = 0.15,
    val_size      = 0.15,
    output_dir    = "results_fitness",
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
print("1. LOAD DATASET – Fitness Classification")
print("=" * 55)

if not os.path.exists(CFG['csv_path']):
    print(f"[WARN] '{CFG['csv_path']}' tidak ditemukan.")
    print("       Membuat dummy data 2000 baris untuk demo.\n")
    rng = np.random.default_rng(42)
    n   = 2000
    df  = pd.DataFrame({
        'age'               : rng.integers(18, 70, n),
        'weight_kg'         : rng.uniform(45, 120, n).round(1),
        'height_cm'         : rng.uniform(150, 200, n).round(1),
        'bmi'               : rng.uniform(16, 40, n).round(2),
        'resting_heart_rate': rng.integers(50, 100, n),
        'vo2_max'           : rng.uniform(20, 70, n).round(2),
        'weekly_workout_hrs': rng.uniform(0, 20, n).round(1),
        'sleep_hours'       : rng.uniform(4, 10, n).round(1),
        'daily_steps'       : rng.integers(1000, 25000, n),
        'calories_burned'   : rng.integers(1200, 4000, n),
        'fitness_level'     : rng.choice(['Beginner','Intermediate','Advanced'], n)
    })
else:
    df = pd.read_csv(CFG['csv_path'])

print(f"Shape dataset : {df.shape}")
print(f"Kolom         : {list(df.columns)}")

# ── Deteksi kolom target ─────────────────────────────────────
TARGET_CANDIDATES = ['fitness_level', 'fitness_class', 'level',
                     'label', 'target', 'class']
TARGET_COL = None
for tc in TARGET_CANDIDATES:
    if tc in df.columns:
        TARGET_COL = tc
        break
if TARGET_COL is None:
    TARGET_COL = df.columns[-1]
print(f"Target column : '{TARGET_COL}'")
print(f"\nDistribusi target:\n{df[TARGET_COL].value_counts().to_string()}")

# ── Pisahkan fitur numerik ────────────────────────────────────
FEATURE_COLS = []
for col in df.columns:
    if col == TARGET_COL:
        continue
    if df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
        FEATURE_COLS.append(col)
    else:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        FEATURE_COLS.append(col)

print(f"\nFitur ({len(FEATURE_COLS)}): {FEATURE_COLS}")
print(f"Missing values:\n{df[FEATURE_COLS + [TARGET_COL]].isnull().sum().to_string()}")
df.dropna(inplace=True)


# ────────────────────────────────────────────────────────────
# 2. PREPROCESSING & SPLIT
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("2. PREPROCESSING & SPLIT")
print("=" * 55)

le = LabelEncoder()
X  = df[FEATURE_COLS].values.astype(np.float32)
y  = le.fit_transform(df[TARGET_COL].astype(str)).astype(np.int64)
N_CLASSES = len(le.classes_)
print(f"Kelas ({N_CLASSES}): {list(le.classes_)}")

X_trval, X_test, y_trval, y_test = train_test_split(
    X, y, test_size=CFG['test_size'], random_state=CFG['seed'], stratify=y)
X_train, X_val, y_train, y_val   = train_test_split(
    X_trval, y_trval,
    test_size=CFG['val_size'] / (1 - CFG['test_size']),
    random_state=CFG['seed'], stratify=y_trval)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# FIX TAMBAHAN: Proteksi berlapis penanganan sisa NaN / nilai tak terdefinisi
X_train = np.nan_to_num(X_train)
X_val   = np.nan_to_num(X_val)
X_test  = np.nan_to_num(X_test)

print(f"Train : {X_train.shape[0]}  |  Val : {X_val.shape[0]}  |  Test : {X_test.shape[0]}")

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
    n_classes    = N_CLASSES,
    d_token      = CFG['d_token'],
    n_layers     = CFG['n_layers'],
    n_heads      = CFG['n_heads'],
    ffn_factor   = CFG['ffn_factor'],
    dropout      = CFG['dropout'],
    attn_dropout = CFG['attn_dropout'],
).to(DEVICE)

print(model)
print(f"\nTotal parameter: {model.count_parameters():,}")

# Modifikasi Fungsi Loss dengan penyeimbang kelas jika data bersifat imbalanced
cw      = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weights = torch.FloatTensor(cw).to(DEVICE)

criterion     = nn.CrossEntropyLoss(weight=weights)
optimizer     = torch.optim.AdamW(model.parameters(),
                                   lr=CFG['lr'], weight_decay=CFG['weight_decay'])
scheduler     = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=CFG['n_epochs'])
early_stopper = EarlyStopping(patience=CFG['patience'])


# ────────────────────────────────────────────────────────────
# 4. TRAINING
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("4. TRAINING")
print("=" * 55)

t0      = time.time()
history = full_training(
    model, train_loader, val_loader,
    optimizer, criterion, scheduler, early_stopper,
    n_epochs=CFG['n_epochs'], device=DEVICE, verbose=True
)
elapsed = time.time() - t0
print(f"\nWaktu training: {elapsed:.1f} detik")


# ────────────────────────────────────────────────────────────
# 5. EVALUASI TEST SET
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("5. EVALUASI TEST SET")
print("=" * 55)

_, _, y_pred, y_true = evaluate(model, test_loader, criterion, DEVICE)

acc    = accuracy_score(y_true, y_pred)
f1_mac = f1_score(y_true, y_pred, average='macro')
f1_wt  = f1_score(y_true, y_pred, average='weighted')

print(f"Accuracy          : {acc:.4f}")
print(f"F1-score (macro)  : {f1_mac:.4f}")
print(f"F1-score (weighted): {f1_wt:.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=le.classes_))

results = dict(dataset="Fitness Classification", accuracy=round(acc,4),
               f1_macro=round(f1_mac,4), f1_weighted=round(f1_wt,4),
               n_classes=N_CLASSES, training_time_sec=round(elapsed,1))
with open(f"{CFG['output_dir']}/results.json", "w") as f:
    json.dump(results, f, indent=2)


# ────────────────────────────────────────────────────────────
# 6. VISUALISASI
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
fig.suptitle("FT-Transformer – Fitness Classification", fontsize=13, fontweight='bold')
ep = range(1, len(history['train_loss']) + 1)

axes[0].plot(ep, history['train_loss'], label='Train', color='steelblue')
axes[0].plot(ep, history['val_loss'],   label='Val',   color='tomato')
axes[0].set_title("Loss Curve"); axes[0].set_xlabel("Epoch"); axes[0].legend()

axes[1].plot(ep, history['train_acc'], label='Train', color='steelblue')
axes[1].plot(ep, history['val_acc'],   label='Val',   color='tomato')
axes[1].set_title("Accuracy Curve"); axes[1].set_xlabel("Epoch")
axes[1].legend(); axes[1].set_ylim(0, 1)

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[2],
            xticklabels=le.classes_, yticklabels=le.classes_, cmap='Greens')
axes[2].set_title("Confusion Matrix")
axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("Actual")

plt.tight_layout()
save_path = f"{CFG['output_dir']}/training_curves.png"
plt.savefig(save_path, dpi=150); plt.close()
print(f"\nGrafik disimpan ke: {save_path}")

print("\n[DONE] Dataset 2 (Fitness) selesai!")
print(f"   Accuracy: {acc:.4f} | F1 (macro): {f1_mac:.4f}")