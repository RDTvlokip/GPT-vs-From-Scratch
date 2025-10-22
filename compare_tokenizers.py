"""
Script de comparaison entre tokenizers AG-BPE et BPE standard.

Ce script entraîne deux modèles GPT identiques avec les deux tokenizers différents
pour comparer leurs performances.
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt
import pickle
import random
from datetime import datetime
import gc
import warnings
warnings.filterwarnings('ignore')

# Configuration identique à train.py
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Paramètres d'entraînement
DATASET_SIZES_MB = [1, 5, 10, 20]
MAX_LENGTH = 512
BATCH_SIZE = 16
MAX_EPOCHS = 20
MIN_EPOCHS = 1
EARLY_STOP_PATIENCE = 3
EARLY_STOP_DELTA = 0.001
BASE_EMBED_DIM = 768
NUM_LAYERS = 6
NUM_HEADS = 12
DROPOUT = 0.1
TEST_RATIO = 0.1
DATA_DIR = 'data'


class FairEarlyStopping:
    """Early stopping avec détection d'overfitting"""
    def __init__(self, patience=EARLY_STOP_PATIENCE, min_delta=EARLY_STOP_DELTA, check_overfitting=True):
        self.patience = patience
        self.min_delta = min_delta
        self.check_overfitting = check_overfitting
        self.counter = 0
        self.best_val_loss = None
        self.early_stop = False
        self.train_val_gap_threshold = 2.0

    def __call__(self, val_loss, train_loss=None):
        if self.check_overfitting and train_loss is not None:
            gap = val_loss - train_loss
            if gap > self.train_val_gap_threshold:
                print(f"  ⚠️ Overfitting detected! Gap: {gap:.3f}")
                self.early_stop = True
                return True

        if self.best_val_loss is None:
            self.best_val_loss = val_loss
        elif val_loss > self.best_val_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_val_loss = val_loss
            self.counter = 0

        return self.early_stop


class TextDataset(Dataset):
    """Dataset pour l'entraînement du modèle"""
    def __init__(self, texts, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()

        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


class AGBPETokenizer:
    """Adaptateur pour le tokenizer AG-BPE"""
    def __init__(self, tokenizer_path):
        with open(tokenizer_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.vocab = data['vocab']
        self.vocab_size = len(self.vocab)
        self.pad_token_id = data['special_tokens']['<pad>']
        self.eos_token_id = data['special_tokens']['<eos>']
        self.bos_token_id = data['special_tokens']['<bos>']
        self.unk_token_id = data['special_tokens']['<unk>']

        # Créer le mapping inverse
        self.id_to_token = {v: k for k, v in self.vocab.items()}

        print(f"✅ AG-BPE Tokenizer chargé: {self.vocab_size} tokens")

    def encode(self, text):
        """Encodage simple pour AG-BPE - tokenization par caractères et sous-mots"""
        tokens = []
        i = 0
        text = str(text)

        while i < len(text):
            # Essayer de trouver le plus long match
            matched = False
            for length in range(min(20, len(text) - i), 0, -1):
                substring = text[i:i+length]
                if substring in self.vocab:
                    tokens.append(self.vocab[substring])
                    i += length
                    matched = True
                    break

            if not matched:
                # Si aucun match, utiliser <unk>
                tokens.append(self.unk_token_id)
                i += 1

        return tokens

    def __call__(self, text, truncation=True, max_length=MAX_LENGTH, padding='max_length', return_tensors='pt'):
        if isinstance(text, list):
            encodings = [self.encode(t) for t in text]
        else:
            encodings = [self.encode(text)]

        padded_ids = []
        padded_masks = []

        for encoding in encodings:
            ids = encoding

            if truncation and len(ids) > max_length:
                ids = ids[:max_length]

            if padding == 'max_length':
                pad_len = max_length - len(ids)
                mask = [1] * len(ids) + [0] * pad_len
                ids = ids + [self.pad_token_id] * pad_len
            else:
                mask = [1] * len(ids)

            padded_ids.append(ids)
            padded_masks.append(mask)

        if return_tensors == 'pt':
            return {
                'input_ids': torch.tensor(padded_ids, dtype=torch.long),
                'attention_mask': torch.tensor(padded_masks, dtype=torch.long)
            }

        return {'input_ids': padded_ids, 'attention_mask': padded_masks}


class BPETokenizer:
    """Adaptateur pour le tokenizer BPE standard"""
    def __init__(self, tokenizer_path):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.pad_token_id = 0
        self.eos_token_id = 3
        self.bos_token_id = 2
        self.vocab_size = self.tokenizer.get_vocab_size()

        print(f"✅ BPE Tokenizer chargé: {self.vocab_size} tokens")

    def __call__(self, text, truncation=True, max_length=MAX_LENGTH, padding='max_length', return_tensors='pt'):
        if isinstance(text, list):
            encodings = [self.tokenizer.encode(t) for t in text]
        else:
            encodings = [self.tokenizer.encode(text)]

        padded_ids = []
        padded_masks = []

        for encoding in encodings:
            ids = encoding.ids

            if truncation and len(ids) > max_length:
                ids = ids[:max_length]

            if padding == 'max_length':
                pad_len = max_length - len(ids)
                mask = [1] * len(ids) + [0] * pad_len
                ids = ids + [self.pad_token_id] * pad_len
            else:
                mask = [1] * len(ids)

            padded_ids.append(ids)
            padded_masks.append(mask)

        if return_tensors == 'pt':
            return {
                'input_ids': torch.tensor(padded_ids, dtype=torch.long),
                'attention_mask': torch.tensor(padded_masks, dtype=torch.long)
            }

        return {'input_ids': padded_ids, 'attention_mask': padded_masks}


# Classes du modèle (identiques à train.py)
class RoPE(nn.Module):
    def __init__(self, head_dim, max_length=8192, base=10000):
        super().__init__()
        self.head_dim = head_dim
        self.max_length = max_length
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer('inv_freq', inv_freq)

        self.register_buffer('cos_cached', None)
        self.register_buffer('sin_cached', None)
        self.cached_seq_len = 0

    def _update_cache(self, seq_len, device):
        if seq_len > self.cached_seq_len:
            seq = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(seq, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)

            self.cos_cached = emb.cos()
            self.sin_cached = emb.sin()
            self.cached_seq_len = seq_len

    def forward(self, x, seq_len):
        self._update_cache(seq_len, x.device)

        cos = self.cos_cached[:seq_len, :]
        sin = self.sin_cached[:seq_len, :]

        return cos, sin


def apply_rope(x, cos, sin):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    rotated = torch.cat([
        x1 * cos[..., ::2] - x2 * sin[..., ::2],
        x1 * sin[..., 1::2] + x2 * cos[..., 1::2]
    ], dim=-1)

    return rotated


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, max_length=8192):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.rope = RoPE(self.head_dim, max_length)

    def forward(self, x, mask=None):
        batch_size, seq_len, embed_dim = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        cos, sin = self.rope(q, seq_len)

        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, embed_dim)
        out = self.out_proj(out)

        return out


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim=None, dropout=0.1, max_length=8192):
        super().__init__()
        ff_dim = ff_dim or embed_dim * 4

        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout, max_length)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class GPTFromScratch(nn.Module):
    def __init__(self, vocab_size, embed_dim=BASE_EMBED_DIM, num_layers=NUM_LAYERS,
                 num_heads=NUM_HEADS, max_length=MAX_LENGTH, dropout=DROPOUT):
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_length = max_length

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout=dropout, max_length=max_length)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, input_ids, attention_mask=None, labels=None):
        batch_size, seq_len = input_ids.shape

        x = self.token_embed(input_ids)
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x, attention_mask)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )

        return {'loss': loss, 'logits': logits}


# Fonctions utilitaires (identiques à train.py)
def get_adaptive_lr(size_mb):
    if size_mb <= 5:
        return 1e-4
    elif size_mb <= 25:
        return 2e-4
    elif size_mb <= 50:
        return 3e-4
    else:
        return 5e-4


def get_adaptive_dropout(size_mb):
    if size_mb <= 5:
        return 0.3
    elif size_mb <= 25:
        return 0.2
    elif size_mb <= 50:
        return 0.15
    else:
        return 0.1


def load_texts(data_dir, max_size_mb=None):
    texts = []
    total_bytes = 0
    target_bytes = max_size_mb * 1024 * 1024 if max_size_mb else float('inf')

    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.txt')])

    print(f"📂 Loading {max_size_mb}MB from {data_dir}...")

    for file in tqdm(files, desc="Loading files"):
        if total_bytes >= target_bytes:
            break

        filepath = os.path.join(data_dir, file)
        file_size = os.path.getsize(filepath)

        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            if total_bytes + file_size <= target_bytes:
                content = f.read()
                texts.append(content)
                total_bytes += file_size
            else:
                remaining = target_bytes - total_bytes
                content = f.read(remaining)
                texts.append(content)
                total_bytes = target_bytes
                break

    actual_mb = total_bytes / (1024 * 1024)
    print(f"✅ Loaded {len(texts)} files ({actual_mb:.2f}MB)")

    return texts


def create_test_set(texts, test_ratio=0.1):
    random.shuffle(texts)
    test_size = max(1, int(len(texts) * test_ratio))
    train_val_texts = texts[:-test_size]
    test_texts = texts[-test_size:]
    return train_val_texts, test_texts


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    num_batches = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs['loss']

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / num_batches


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs['loss']

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def calculate_generalization_score(train_loss, val_loss, test_loss):
    train_val_gap = abs(val_loss - train_loss)
    val_test_gap = abs(test_loss - val_loss)

    overfitting_penalty = min(train_val_gap / max(train_loss, 0.01), 5.0)

    generalization_score = 100 / (1 + overfitting_penalty + val_test_gap)

    return generalization_score, overfitting_penalty


def train_model(model, train_loader, val_loader, test_loader, optimizer, scheduler, device,
                max_epochs, min_epochs, size_mb, tokenizer_name):

    early_stopping = FairEarlyStopping(
        patience=EARLY_STOP_PATIENCE,
        min_delta=EARLY_STOP_DELTA,
        check_overfitting=(size_mb <= 10)
    )

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(max_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss = evaluate(model, val_loader, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, f'model_{tokenizer_name}_{size_mb}MB.pth')

        ppl = np.exp(val_loss)
        train_ppl = np.exp(train_loss)
        gap = val_loss - train_loss

        print(f"  Epoch {epoch+1}/{max_epochs}: Train={train_loss:.4f} (PPL={train_ppl:.1f}), "
              f"Val={val_loss:.4f} (PPL={ppl:.1f}), Gap={gap:.3f}")

        if epoch >= min_epochs - 1:
            if early_stopping(val_loss, train_loss):
                print(f"  ⏹ Early stopping at epoch {epoch+1}")
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    test_loss = evaluate(model, test_loader, device)

    return train_losses, val_losses, test_loss, best_val_loss


def create_dataloaders(texts, tokenizer, batch_size=BATCH_SIZE):
    if len(texts) < 3:
        raise ValueError("Not enough texts for train/val/test split")

    train_val_texts, test_texts = create_test_set(texts, test_ratio=0.1)

    train_size = int(0.9 * len(train_val_texts))
    val_size = len(train_val_texts) - train_size

    train_texts = train_val_texts[:train_size]
    val_texts = train_val_texts[train_size:]

    train_dataset = TextDataset(train_texts, tokenizer, MAX_LENGTH)
    val_dataset = TextDataset(val_texts, tokenizer, MAX_LENGTH)
    test_dataset = TextDataset(test_texts, tokenizer, MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, len(train_texts), len(val_texts), len(test_texts)


def benchmark(size_mb, texts, tokenizer, tokenizer_name, device):
    """Entraîne un modèle avec un tokenizer spécifique"""
    checkpoint_file = f'checkpoint_{tokenizer_name}_{size_mb}MB.pkl'

    if os.path.exists(checkpoint_file):
        print(f"✅ Loading checkpoint for {tokenizer_name} {size_mb}MB")
        with open(checkpoint_file, 'rb') as f:
            return pickle.load(f)

    print(f"\n{'='*60}")
    print(f"🎯 BENCHMARKING {tokenizer_name} - {size_mb}MB")
    print(f"{'='*60}")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)

    batch_size = min(BATCH_SIZE, max(1, 100 // size_mb))
    dropout = get_adaptive_dropout(size_mb)
    lr = get_adaptive_lr(size_mb)

    print(f"📊 Config for {size_mb}MB:")
    print(f"   LR: {lr:.1e}, Dropout: {dropout:.2f}, Batch size: {batch_size}")
    print(f"   Tokenizer: {tokenizer_name} ({tokenizer.vocab_size} tokens)")

    train_loader, val_loader, test_loader, train_size, val_size, test_size = create_dataloaders(
        texts, tokenizer, batch_size
    )

    print(f"   Train: {train_size}, Val: {val_size}, Test: {test_size}")

    model = GPTFromScratch(
        vocab_size=tokenizer.vocab_size,
        embed_dim=BASE_EMBED_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        max_length=MAX_LENGTH,
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    print(f"\n🔵 Training model with {tokenizer_name}...")
    train_losses, val_losses, test_loss, best_val = train_model(
        model, train_loader, val_loader, test_loader,
        optimizer, scheduler, device,
        MAX_EPOCHS, MIN_EPOCHS, size_mb, tokenizer_name
    )

    gen_score, overfitting = calculate_generalization_score(
        train_losses[-1], val_losses[-1], test_loss
    )

    print(f"\n📊 RESULTS ({tokenizer_name} {size_mb}MB):")
    print(f"   Gen Score = {gen_score:.1f}, Test PPL = {np.exp(test_loss):.1f}")

    results = {
        'size_mb': size_mb,
        'tokenizer': tokenizer_name,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'test_loss': test_loss,
        'best_val': best_val,
        'gen_score': gen_score,
        'overfitting': overfitting,
        'lr': lr,
        'dropout': dropout,
        'num_texts': len(texts),
        'vocab_size': tokenizer.vocab_size
    }

    with open(checkpoint_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"💾 Checkpoint saved: {checkpoint_file}")

    del model
    torch.cuda.empty_cache()
    gc.collect()

    return results


def plot_comparison(results_bpe, results_agbpe, size_mb):
    """Génère des graphiques de comparaison pour une taille de dataset"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Loss curves
    ax1 = axes[0, 0]
    epochs_bpe = range(1, len(results_bpe['train_losses']) + 1)
    epochs_agbpe = range(1, len(results_agbpe['train_losses']) + 1)

    ax1.plot(epochs_bpe, results_bpe['train_losses'], 'b--', alpha=0.5, label='BPE Train')
    ax1.plot(epochs_bpe, results_bpe['val_losses'], 'b-', linewidth=2, label='BPE Val')
    ax1.plot(epochs_agbpe, results_agbpe['train_losses'], 'r--', alpha=0.5, label='AG-BPE Train')
    ax1.plot(epochs_agbpe, results_agbpe['val_losses'], 'r-', linewidth=2, label='AG-BPE Val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'Training Curves - {size_mb}MB')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Perplexity
    ax2 = axes[0, 1]
    bpe_ppl = [np.exp(loss) for loss in results_bpe['val_losses']]
    agbpe_ppl = [np.exp(loss) for loss in results_agbpe['val_losses']]

    ax2.plot(epochs_bpe, bpe_ppl, 'b-', linewidth=2, label='BPE')
    ax2.plot(epochs_agbpe, agbpe_ppl, 'r-', linewidth=2, label='AG-BPE')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Perplexity')
    ax2.set_title('Perplexity Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')

    # Plot 3: Bar comparison
    ax3 = axes[1, 0]
    metrics = ['Test Loss', 'Gen Score', 'Overfitting']
    bpe_values = [results_bpe['test_loss'], results_bpe['gen_score'], results_bpe['overfitting']]
    agbpe_values = [results_agbpe['test_loss'], results_agbpe['gen_score'], results_agbpe['overfitting']]

    x = np.arange(len(metrics))
    width = 0.35

    ax3.bar(x - width/2, bpe_values, width, label='BPE', alpha=0.7, color='blue')
    ax3.bar(x + width/2, agbpe_values, width, label='AG-BPE', alpha=0.7, color='red')
    ax3.set_ylabel('Value')
    ax3.set_title('Metrics Comparison')
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # Plot 4: Summary text
    ax4 = axes[1, 1]

    winner_loss = "BPE" if results_bpe['test_loss'] < results_agbpe['test_loss'] else "AG-BPE"
    winner_gen = "BPE" if results_bpe['gen_score'] > results_agbpe['gen_score'] else "AG-BPE"

    summary_text = f"""
    📊 Comparison Summary - {size_mb}MB

    BPE Standard:
    • Test Loss: {results_bpe['test_loss']:.3f}
    • Test PPL: {np.exp(results_bpe['test_loss']):.1f}
    • Gen Score: {results_bpe['gen_score']:.1f}
    • Overfitting: {results_bpe['overfitting']:.2f}

    AG-BPE:
    • Test Loss: {results_agbpe['test_loss']:.3f}
    • Test PPL: {np.exp(results_agbpe['test_loss']):.1f}
    • Gen Score: {results_agbpe['gen_score']:.1f}
    • Overfitting: {results_agbpe['overfitting']:.2f}

    🏆 Winners:
    • Best Loss: {winner_loss}
    • Best Generalization: {winner_gen}
    """

    ax4.text(0.1, 0.5, summary_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='center', family='monospace')
    ax4.axis('off')

    plt.suptitle(f'🔬 Tokenizer Comparison - {size_mb}MB', fontsize=14, fontweight='bold')
    plt.tight_layout()

    filename = f'comparison_{size_mb}MB.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"📊 Comparison graph saved: {filename}")
    plt.close()


def plot_final_comparison(all_results_bpe, all_results_agbpe):
    """Génère un graphique de comparaison final pour toutes les tailles"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    sizes = [r['size_mb'] for r in all_results_bpe]

    # Test Loss
    ax1 = axes[0, 0]
    bpe_test_losses = [r['test_loss'] for r in all_results_bpe]
    agbpe_test_losses = [r['test_loss'] for r in all_results_agbpe]
    ax1.plot(sizes, bpe_test_losses, 'b-o', linewidth=2, markersize=8, label='BPE')
    ax1.plot(sizes, agbpe_test_losses, 'r-o', linewidth=2, markersize=8, label='AG-BPE')
    ax1.set_xlabel('Dataset Size (MB)')
    ax1.set_ylabel('Test Loss')
    ax1.set_title('Test Loss Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')

    # Perplexity
    ax2 = axes[0, 1]
    bpe_ppls = [np.exp(r['test_loss']) for r in all_results_bpe]
    agbpe_ppls = [np.exp(r['test_loss']) for r in all_results_agbpe]

    x = np.arange(len(sizes))
    width = 0.35
    ax2.bar(x - width/2, bpe_ppls, width, label='BPE', alpha=0.7, color='blue')
    ax2.bar(x + width/2, agbpe_ppls, width, label='AG-BPE', alpha=0.7, color='red')
    ax2.set_xlabel('Dataset Size (MB)')
    ax2.set_ylabel('Test Perplexity')
    ax2.set_title('Perplexity Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(s) for s in sizes])
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_yscale('log')

    # Generalization Score
    ax3 = axes[0, 2]
    bpe_gen_scores = [r['gen_score'] for r in all_results_bpe]
    agbpe_gen_scores = [r['gen_score'] for r in all_results_agbpe]
    ax3.plot(sizes, bpe_gen_scores, 'b-s', linewidth=2, markersize=8, label='BPE')
    ax3.plot(sizes, agbpe_gen_scores, 'r-s', linewidth=2, markersize=8, label='AG-BPE')
    ax3.set_xlabel('Dataset Size (MB)')
    ax3.set_ylabel('Generalization Score')
    ax3.set_title('Generalization Comparison (Higher=Better)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xscale('log')

    # Overfitting
    ax4 = axes[1, 0]
    bpe_overfitting = [r['overfitting'] for r in all_results_bpe]
    agbpe_overfitting = [r['overfitting'] for r in all_results_agbpe]
    ax4.plot(sizes, bpe_overfitting, 'b-^', linewidth=2, markersize=8, label='BPE')
    ax4.plot(sizes, agbpe_overfitting, 'r-^', linewidth=2, markersize=8, label='AG-BPE')
    ax4.set_xlabel('Dataset Size (MB)')
    ax4.set_ylabel('Overfitting Score')
    ax4.set_title('Overfitting Comparison (Lower=Better)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_xscale('log')

    # Win count
    ax5 = axes[1, 1]
    bpe_wins = sum(1 for i in range(len(sizes)) if bpe_test_losses[i] < agbpe_test_losses[i])
    agbpe_wins = len(sizes) - bpe_wins

    ax5.bar(['BPE', 'AG-BPE'], [bpe_wins, agbpe_wins], color=['blue', 'red'], alpha=0.7)
    ax5.set_ylabel('Number of Wins')
    ax5.set_title('Winner Count (Lower Test Loss)')
    ax5.grid(True, alpha=0.3, axis='y')

    # Summary
    ax6 = axes[1, 2]
    avg_bpe_loss = np.mean(bpe_test_losses)
    avg_agbpe_loss = np.mean(agbpe_test_losses)
    avg_bpe_gen = np.mean(bpe_gen_scores)
    avg_agbpe_gen = np.mean(agbpe_gen_scores)

    summary_text = f"""
    📊 Overall Summary

    Average Test Loss:
    • BPE: {avg_bpe_loss:.3f}
    • AG-BPE: {avg_agbpe_loss:.3f}

    Average Gen Score:
    • BPE: {avg_bpe_gen:.1f}
    • AG-BPE: {avg_agbpe_gen:.1f}

    Winner Count:
    • BPE: {bpe_wins}/{len(sizes)}
    • AG-BPE: {agbpe_wins}/{len(sizes)}

    🏆 Overall Champion:
    {'BPE' if avg_bpe_loss < avg_agbpe_loss else 'AG-BPE'}
    """

    ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes,
            fontsize=11, verticalalignment='center', family='monospace')
    ax6.axis('off')

    plt.suptitle('🔬 Complete Tokenizer Comparison Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('tokenizer_comparison_complete.png', dpi=150, bbox_inches='tight')
    print("\n📊 Complete comparison saved: tokenizer_comparison_complete.png")
    plt.show()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Device: {device}")
    print(f"🌱 Seed: {SEED}")

    if not os.path.exists('data'):
        print("❌ Error: 'data' folder not found!")
        print("   Create a 'data' folder with your .txt files")
        return

    # Vérifier les tokenizers
    bpe_path = 'bpe_tokenizer_18k.json'
    agbpe_path = 'ag_bpe_tokenizer_v4.json'

    if not os.path.exists(bpe_path):
        print(f"\n⚠️ BPE tokenizer not found: {bpe_path}")
        print("   Please run: python train_bpe_tokenizer.py")
        return

    if not os.path.exists(agbpe_path):
        print(f"\n❌ AG-BPE tokenizer not found: {agbpe_path}")
        return

    print("\n🔧 Loading tokenizers...")
    bpe_tokenizer = BPETokenizer(bpe_path)
    agbpe_tokenizer = AGBPETokenizer(agbpe_path)

    print("\n" + "="*60)
    print("🎯 STARTING TOKENIZER COMPARISON")
    print("="*60)
    print(f"Comparing: BPE ({bpe_tokenizer.vocab_size} tokens) vs AG-BPE ({agbpe_tokenizer.vocab_size} tokens)")

    all_results_bpe = []
    all_results_agbpe = []

    for size_mb in DATASET_SIZES_MB:
        texts = load_texts('data', size_mb)

        if len(texts) < 3:
            print(f"⚠️ Skipping {size_mb}MB (need at least 3 texts)")
            continue

        # Entraîner avec BPE
        result_bpe = benchmark(size_mb, texts, bpe_tokenizer, "BPE", device)
        all_results_bpe.append(result_bpe)

        # Entraîner avec AG-BPE
        result_agbpe = benchmark(size_mb, texts, agbpe_tokenizer, "AGBPE", device)
        all_results_agbpe.append(result_agbpe)

        # Générer la comparaison pour cette taille
        plot_comparison(result_bpe, result_agbpe, size_mb)

    print("\n" + "="*60)
    print("📊 FINAL COMPARISON")
    print("="*60)

    for i in range(len(all_results_bpe)):
        r_bpe = all_results_bpe[i]
        r_agbpe = all_results_agbpe[i]
        size_mb = r_bpe['size_mb']

        print(f"\n📦 {size_mb}MB:")
        print(f"   BPE:    Loss={r_bpe['test_loss']:.3f}, PPL={np.exp(r_bpe['test_loss']):.1f}, Gen={r_bpe['gen_score']:.1f}")
        print(f"   AG-BPE: Loss={r_agbpe['test_loss']:.3f}, PPL={np.exp(r_agbpe['test_loss']):.1f}, Gen={r_agbpe['gen_score']:.1f}")

        winner = "BPE" if r_bpe['test_loss'] < r_agbpe['test_loss'] else "AG-BPE"
        print(f"   🏆 Winner: {winner}")

    # Générer la comparaison finale
    plot_final_comparison(all_results_bpe, all_results_agbpe)

    # Sauvegarder les résultats
    with open('tokenizer_comparison_results.pkl', 'wb') as f:
        pickle.dump({
            'bpe_results': all_results_bpe,
            'agbpe_results': all_results_agbpe,
            'timestamp': datetime.now().isoformat(),
            'config': {
                'seed': SEED,
                'max_length': MAX_LENGTH,
                'batch_size': BATCH_SIZE,
                'dataset_sizes': DATASET_SIZES_MB
            }
        }, f)

    print("\n✅ Comparison complete!")
    print("📊 Individual comparisons: comparison_XMB.png")
    print("📊 Complete analysis: tokenizer_comparison_complete.png")
    print("💾 Results saved: tokenizer_comparison_results.pkl")


if __name__ == "__main__":
    main()
