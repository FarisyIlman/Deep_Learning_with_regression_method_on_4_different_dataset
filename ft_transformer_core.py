"""
=============================================================
  FT-Transformer Core Architecture
  Paper: "Revisiting Deep Learning Models for Tabular Data"
         Gorishniy et al., NeurIPS 2021
=============================================================
Komponen:
  1. FeatureTokenizer  – tiap fitur numerik jadi embedding vektor
  2. MultiHeadSelfAttention – self-attention antar token
  3. TransformerBlock  – Attention + FFN + LayerNorm (Pre-LN)
  4. FTTransformer     – full model dengan CLS token & head klasifikasi
=============================================================
"""

import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# 1. Feature Tokenizer
# ─────────────────────────────────────────────
class FeatureTokenizer(nn.Module):
    """
    Mengubah setiap fitur skalar → embedding vektor d_token.

    Rumus  :  token_i = x_i * W_i + b_i
    Shape  :  (B, n_features) → (B, n_features, d_token)

    Setiap fitur punya bobot & bias tersendiri (column-wise projection),
    sehingga model bisa belajar representasi independen per fitur.
    """

    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, d_token))
        self.bias   = nn.Parameter(torch.zeros(n_features, d_token))
        # Kaiming uniform agar gradien stabil di awal
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x        : (B, n_features)
        # unsqueeze(-1) → (B, n_features, 1) agar bisa broadcast
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        # output   : (B, n_features, d_token)


# ─────────────────────────────────────────────
# 2. Multi-Head Self-Attention (MHSA)
# ─────────────────────────────────────────────
class MultiHeadSelfAttention(nn.Module):
    """
    Scaled Dot-Product Attention dengan banyak kepala (head).

    Setiap head belajar relasi antar fitur yang berbeda.
    Attention weight divisualisasi → interpretable per fitur.
    """

    def __init__(self, d_token: int, n_heads: int, attn_dropout: float = 0.0):
        super().__init__()
        assert d_token % n_heads == 0, "d_token harus habis dibagi n_heads"
        self.n_heads    = n_heads
        self.d_head     = d_token // n_heads
        self.scale      = self.d_head ** -0.5   # 1/√d_head

        self.W_q = nn.Linear(d_token, d_token, bias=False)
        self.W_k = nn.Linear(d_token, d_token, bias=False)
        self.W_v = nn.Linear(d_token, d_token, bias=False)
        self.W_o = nn.Linear(d_token, d_token)
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape   # Batch, Seq (n_features+1), d_token

        def split_heads(t):
            return t.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        Q = split_heads(self.W_q(x))  # (B, H, N, d_head)
        K = split_heads(self.W_k(x))
        V = split_heads(self.W_v(x))

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        attn   = F.softmax(scores, dim=-1)
        attn   = self.dropout(attn)

        # Gabung kepala
        out = torch.matmul(attn, V)                          # (B, H, N, d_head)
        out = out.transpose(1, 2).contiguous().view(B, N, D) # (B, N, D)
        return self.W_o(out)


# ─────────────────────────────────────────────
# 3. Transformer Block (Pre-LN)
# ─────────────────────────────────────────────
class TransformerBlock(nn.Module):
    """
    Satu blok Transformer dengan urutan Pre-LayerNorm:

        x → LayerNorm → MHSA → Residual
        x → LayerNorm → FFN  → Residual

    FFN: Linear → GELU → Dropout → Linear → Dropout
    Pre-LN lebih stabil untuk training dataset kecil dibanding Post-LN.
    """

    def __init__(self, d_token: int, n_heads: int,
                 ffn_factor: int = 4, dropout: float = 0.1,
                 attn_dropout: float = 0.0):
        super().__init__()
        d_ffn = d_token * ffn_factor

        self.norm1 = nn.LayerNorm(d_token)
        self.attn  = MultiHeadSelfAttention(d_token, n_heads, attn_dropout)

        self.norm2 = nn.LayerNorm(d_token)
        self.ffn   = nn.Sequential(
            nn.Linear(d_token, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_token),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))   # Self-attention + residual
        x = x + self.ffn(self.norm2(x))    # FFN + residual
        return x


# ─────────────────────────────────────────────
# 4. FT-Transformer (Full Model)
# ─────────────────────────────────────────────
class FTTransformer(nn.Module):
    """
    Feature Tokenizer + Transformer untuk klasifikasi tabular.

    Alur:
        (B, n_features)
            ↓  FeatureTokenizer
        (B, n_features, d_token)
            ↓  prepend [CLS] token
        (B, n_features+1, d_token)
            ↓  n_layers × TransformerBlock
        (B, n_features+1, d_token)
            ↓  ambil posisi [CLS] → (B, d_token)
            ↓  LayerNorm → Linear Head
        (B, n_classes)

    Args:
        n_features  : jumlah fitur numerik input
        n_classes   : jumlah kelas output (1 untuk binary + BCELoss juga bisa)
        d_token     : dimensi embedding tiap token
        n_layers    : jumlah blok Transformer
        n_heads     : jumlah attention head (d_token harus habis dibagi n_heads)
        ffn_factor  : perkalian d_token untuk hidden FFN
        dropout     : dropout pada FFN
        attn_dropout: dropout pada attention weight
    """

    def __init__(
        self,
        n_features   : int,
        n_classes    : int,
        d_token      : int   = 64,
        n_layers     : int   = 3,
        n_heads      : int   = 8,
        ffn_factor   : int   = 4,
        dropout      : float = 0.1,
        attn_dropout : float = 0.0,
    ):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_features, d_token)

        # [CLS] token yang bisa dilatih
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Stack Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, ffn_factor, dropout, attn_dropout)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Feature tokenization
        tokens = self.tokenizer(x)                          # (B, F, D)

        # 2. Prepend CLS token
        cls = self.cls_token.expand(x.size(0), -1, -1)     # (B, 1, D)
        tokens = torch.cat([cls, tokens], dim=1)            # (B, F+1, D)

        # 3. Transformer encoding
        for block in self.blocks:
            tokens = block(tokens)

        # 4. Ambil representasi CLS token
        cls_repr = self.norm(tokens[:, 0])                  # (B, D)

        # 5. Klasifikasi
        return self.head(cls_repr)                          # (B, n_classes)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# Utility: Early Stopping
# ─────────────────────────────────────────────
class EarlyStopping:
    """Hentikan training jika val_loss tidak membaik selama `patience` epoch."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-4,
                 restore_best: bool = True):
        self.patience     = patience
        self.min_delta    = min_delta
        self.restore_best = restore_best
        self.best_loss    = float('inf')
        self.best_weights = None
        self.counter      = 0
        self.triggered    = False

    def step(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss    = val_loss
            self.counter      = 0
            if self.restore_best:
                self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                self.triggered = True
                return True  # Stop!
        return False


# ─────────────────────────────────────────────
# Utility: Training Loop
# ─────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()

        if scaler:  # Mixed precision
            with torch.cuda.amp.autocast():
                logits = model(X_batch)
                loss   = criterion(logits, y_batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += X_batch.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)

        total_loss += loss.item() * X_batch.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y_batch).sum().item()
        total      += X_batch.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def full_training(
    model, train_loader, val_loader, optimizer, criterion,
    scheduler, early_stopping, n_epochs, device, verbose=True
):
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(1, n_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        vl_loss, vl_acc, _, _ = evaluate(model, val_loader, criterion, device)

        if scheduler:
            scheduler.step(vl_loss)

        history['train_loss'].append(tr_loss)
        history['val_loss']  .append(vl_loss)
        history['train_acc'] .append(tr_acc)
        history['val_acc']   .append(vl_acc)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  Epoch {epoch:3d}/{n_epochs} | "
                  f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.4f} | "
                  f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.4f}")

        if early_stopping.step(vl_loss, model):
            print(f"  [STOP] Early stopping dipicu di epoch {epoch}")
            break

    return history