"""
=============================================================
  Dataset 3 : Breast Cancer Dataset
  Task       : Binary Classification (Malignant / Benign)
  Source     : https://www.kaggle.com/datasets/sharmajicoder/breast-cancer-dataset
  Target     : diagnosis  (M = Malignant → 1, B = Benign → 0)
  Features   : 30 fitur numerik (radius, texture, perimeter, …)
=============================================================
Jalankan:
    python dataset3_breast_cancer.py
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

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from ft_transformer_core import (FTTransformer, EarlyStopping,
                                  full_training, evaluate)

# ────────────────────────────────────────────────────────────
# 0. KONFIGURASI
# ────────────────────────────────────────────────────────────
CFG = dict(
    csv_path      = "breast_cancer.csv",

    # ── FT-Transformer ─────────────────────────────────────
    d_token       = 64,
    n_layers      = 4,
    n_heads       = 8,
    ffn_factor    = 4,
    dropout       = 0.25,
    attn_dropout  = 0.1,

    # ── Training ────────────────────────────────────────────
    batch_size    = 32,
    lr            = 3e-4,
    weight_decay  = 1e-3,
    n_epochs      = 200,
    patience      = 25,

    seed          = 42,
    test_size     = 0.15,
    val_size      = 0.15,
    output_dir    = "results_breast_cancer",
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
print("1. LOAD DATASET – Breast Cancer")
print("=" * 55)

if not os.path.exists(CFG['csv_path']):
    print(f"[WARN] '{CFG['csv_path']}' tidak ditemukan.")
    print("       Menggunakan sklearn.datasets.load_breast_cancer\n")
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer()
    df = pd.DataFrame(bc.data, columns=bc.feature_names)
    df['diagnosis'] = bc.target          # 0=Malignant, 1=Benign (sklearn flip!)
    df['diagnosis'] = 1 - df['diagnosis'] # Sesuaikan Kaggle: M=1, B=0
else:
    df = pd.read_csv(CFG['csv_path'])

print(f"Shape dataset : {df.shape}")
print(f"Kolom         : {list(df.columns[:6])} ... (total {len(df.columns)})")

# Hapus kolom ID atau Unnamed jika ada
drop_cols = [c for c in df.columns if 'id' in c.lower() or 'unnamed' in c.lower()]
if drop_cols:
    df.drop(columns=drop_cols, inplace=True)
    print(f"Kolom dihapus : {drop_cols}")

# ── Deteksi target ───────────────────────────────────────────
TARGET_CANDIDATES = ['diagnosis', 'target', 'label', 'class']
TARGET_COL = None
for tc in TARGET_CANDIDATES:
    if tc in df.columns:
        TARGET_COL = tc; break
if TARGET_COL is None:
    TARGET_COL = df.columns[-1]
print(f"Target column : '{TARGET_COL}'")

# Encode M/B → 1/0 jika masih berupa string/object
if df[TARGET_COL].dtype == object:
    df[TARGET_COL] = df[TARGET_COL].map({'M': 1, 'B': 0})
    print("Encode: M→1 (Malignant), B→0 (Benign)")

print(f"\nDistribusi target:\n{df[TARGET_COL].value_counts().to_string()}")

FEATURE_COLS = [c for c in df.columns if c != TARGET_COL]
print(f"\nFitur ({len(FEATURE_COLS)}): {FEATURE_COLS[:5]} …")

# Hapus baris dengan NaN sebelum splitting
df.dropna(inplace=True)
print(f"Shape setelah hapus NaN: {df.shape}")


# ────────────────────────────────────────────────────────────
# 2. PREPROCESSING & SPLIT
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("2. PREPROCESSING & SPLIT")
print("=" * 55)

X = df[FEATURE_COLS].values.astype(np.float32)
y = df[TARGET_COL].values.astype(np.int64)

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

# FIX TAMBAHAN: Proteksi mutlak anti-NaN/Inf pasca standardisasi
X_train = np.nan_to_num(X_train)
X_val   = np.nan_to_num(X_val)
X_test  = np.nan_to_num(X_test)

print(f"Train: {len(X_train)}  |  Val: {len(X_val)}  |  Test: {len(X_test)}")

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
print(f"\nTotal parameter: {model.count_parameters():,}")

# Hitung bobot kelas seimbang
cw      = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
weights = torch.FloatTensor(cw).to(DEVICE)

criterion     = nn.CrossEntropyLoss(weight=weights)
optimizer     = torch.optim.AdamW(model.parameters(),
                                   lr=CFG['lr'], weight_decay=CFG['weight_decay'])

# Penjadwalan OneCycleLR
scheduler     = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer, max_lr=CFG['lr'],
                    steps_per_epoch=len(train_loader),
                    epochs=CFG['n_epochs'], pct_start=0.1)
early_stopper = EarlyStopping(patience=CFG['patience'])


# ────────────────────────────────────────────────────────────
# 4. TRAINING (Loop Manual Terproteksi)
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("4. TRAINING")
print("=" * 55)
print(f"\n[START] Memulai training dengan loop manual OneCycleLR...\n")

from ft_transformer_core import evaluate as eval_fn

history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
t0 = time.time()

for epoch in range(1, CFG['n_epochs'] + 1):
    model.train()
    tot_loss, correct, total = 0., 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        
        optimizer.zero_grad()
        logits = model(xb)
        loss   = criterion(logits, yb)
        loss.backward()
        
        # Cegah ledakan gradien yang bisa memicu keluaran NaN
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        tot_loss += loss.item() * xb.size(0)
        correct  += (logits.argmax(1) == yb).sum().item()
        total    += xb.size(0)

    tr_loss, tr_acc = tot_loss / total, correct / total
    vl_loss, vl_acc, _, _ = eval_fn(model, val_loader, criterion, DEVICE)

    history['train_loss'].append(tr_loss)
    history['val_loss'].append(vl_loss)
    history['train_acc'].append(tr_acc)
    history['val_acc'].append(vl_acc)

    if epoch % 10 == 0 or epoch == 1:
        print(f"  Epoch {epoch:3d}/{CFG['n_epochs']} | "
              f"Train {tr_loss:.4f}/{tr_acc:.4f} | Val {vl_loss:.4f}/{vl_acc:.4f}")

    if early_stopper.step(vl_loss, model):
        print(f"  [STOP] Early stopping aktif di epoch {epoch}")
        break

elapsed = time.time() - t0
print(f"\n[OK] Training selesai dalam {elapsed:.1f} detik")


# ────────────────────────────────────────────────────────────
# 5. EVALUASI TEST SET
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("5. EVALUASI TEST SET")
print("=" * 55)

_, _, y_pred, y_true = eval_fn(model, test_loader, criterion, DEVICE)

acc = accuracy_score(y_true, y_pred)
f1  = f1_score(y_true, y_pred, average='macro')

model.eval()
probs = []
with torch.no_grad():
    for xb, _ in test_loader:
        p = torch.softmax(model(xb.to(DEVICE)), dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
auc = roc_auc_score(y_true, probs)

print(f"Accuracy  : {acc:.4f}")
print(f"F1-macro  : {f1:.4f}")
print(f"AUC-ROC   : {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['Benign (0)', 'Malignant (1)']))

results = dict(
    dataset="Breast Cancer", 
    accuracy=round(acc, 4),
    f1_macro=round(f1, 4), 
    auc_roc=round(auc, 4),
    training_time_sec=round(elapsed, 1)
)
with open(f"{CFG['output_dir']}/results.json", "w") as f:
    json.dump(results, f, indent=2)


# ────────────────────────────────────────────────────────────
# 6. VISUALISASI (Tata Letak Konsisten Subplots)
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 4))
fig.suptitle("FT-Transformer – Breast Cancer Classification", fontsize=13, fontweight='bold')
ep = range(1, len(history['train_loss']) + 1)

# Loss Curve
axes[0].plot(ep, history['train_loss'], label='Train', color='steelblue', linewidth=2)
axes[0].plot(ep, history['val_loss'],   label='Val',   color='tomato', linewidth=2)
axes[0].set_title("Loss Curve", fontweight='bold')
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Accuracy Curve
axes[1].plot(ep, history['train_acc'], label='Train', color='steelblue', linewidth=2)
axes[1].plot(ep, history['val_acc'],   label='Val',   color='tomato', linewidth=2)
axes[1].set_title("Accuracy Curve", fontweight='bold')
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].set_ylim(0, 1)
axes[1].grid(True, alpha=0.3)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[2],
            xticklabels=['Benign','Malignant'],
            yticklabels=['Benign','Malignant'], cmap='Oranges')
axes[2].set_title("Confusion Matrix", fontweight='bold')
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("Actual")

plt.tight_layout()
save_path = f"{CFG['output_dir']}/training_curves.png"
plt.savefig(save_path, dpi=150)
plt.close()
print(f"\n[OK] Grafik kurva pelatihan disimpan ke: {save_path}")

print("\n" + "=" * 55)
print("[DONE] Selesai! Dataset 3 (Breast Cancer) berhasil dieksekusi")
print("=" * 55)
print(f"   Final Accuracy: {acc:.4f} | F1-Score: {f1:.4f} | AUC-ROC: {auc:.4f}\n")