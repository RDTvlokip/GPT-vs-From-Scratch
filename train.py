import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from tqdm import tqdm
import matplotlib.pyplot as plt
import pickle
import random
from datetime import datetime
import gc
import warnings
warnings.filterwarnings('ignore')

SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DATASET_SIZES_MB = [1, 5, 10, 20]
MAX_LENGTH = 512
VOCAB_SIZE = 10000
BATCH_SIZE = 16
MAX_EPOCHS = 20
MIN_EPOCHS = 1
EARLY_STOP_PATIENCE = 3
EARLY_STOP_DELTA = 0.001
BASE_EMBED_DIM = 768
NUM_LAYERS = 6
NUM_HEADS = 12
MAX_LENGTH = 512
DROPOUT = 0.1
TEST_RATIO = 0.1
DATA_DIR = 'data'

class FairEarlyStopping:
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

class CustomTokenizer:
    def __init__(self, tokenizer_path):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.pad_token_id = 0
        self.eos_token_id = 3
        self.vocab_size = self.tokenizer.get_vocab_size()
    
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
    def __init__(self, vocab_size, embed_dim=BASE_EMBED_DIM, num_layers=NUM_LAYERS, num_heads=NUM_HEADS, max_length=MAX_LENGTH, dropout=DROPOUT):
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

def train_tokenizer(data_dir, vocab_size=VOCAB_SIZE):
    tokenizer_path = "custom_tokenizer.json"
    
    if os.path.exists(tokenizer_path):
        print(f"✅ Found existing tokenizer: {tokenizer_path}")
        return tokenizer_path
    
    print(f"🔧 Training BPE tokenizer (vocab={vocab_size})...")
    
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        show_progress=True
    )
    
    files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.txt')]
    tokenizer.train(files, trainer)
    
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    
    tokenizer.save(tokenizer_path)
    print(f"✅ Tokenizer saved: {tokenizer_path}")
    
    return tokenizer_path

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
                max_epochs, min_epochs, size_mb):
    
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
            torch.save(best_model_state, f'model_{size_mb}MB.pth')
        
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

def plot_results(results, size_mb):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(results['train_losses']) + 1)
    
    ax1 = axes[0, 0]
    ax1.plot(epochs, results['train_losses'], 'b--', label='Train', alpha=0.7)
    ax1.plot(epochs, results['val_losses'], 'b-', label='Val', linewidth=2)
    ax1.axhline(y=results['test_loss'], color='b', linestyle=':', label=f'Test: {results["test_loss"]:.3f}')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'Training Progress - {size_mb}MB')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    train_ppl = [np.exp(loss) for loss in results['train_losses']]
    val_ppl = [np.exp(loss) for loss in results['val_losses']]
    test_ppl = np.exp(results['test_loss'])
    
    ax2.plot(epochs, train_ppl, 'b--', label='Train PPL', alpha=0.7)
    ax2.plot(epochs, val_ppl, 'b-', label='Val PPL', linewidth=2)
    ax2.axhline(y=test_ppl, color='b', linestyle=':', label=f'Test PPL: {test_ppl:.1f}')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Perplexity')
    ax2.set_title('Perplexity Evolution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    ax3 = axes[1, 0]
    losses = [results['train_losses'][-1], results['val_losses'][-1], results['test_loss']]
    loss_types = ['Train', 'Val', 'Test']
    colors = ['#2E86AB', '#A23B72', '#F18F01']
    bars = ax3.bar(loss_types, losses, color=colors, alpha=0.7)
    ax3.set_ylabel('Loss')
    ax3.set_title('Final Losses')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar, loss in zip(bars, losses):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{loss:.3f}', ha='center', va='bottom')
    
    ax4 = axes[1, 1]
    metrics_text = f"""
    📊 Metrics Summary - {size_mb}MB
    
    Training:
    • Final Train Loss: {results['train_losses'][-1]:.3f}
    • Final Val Loss: {results['val_losses'][-1]:.3f}
    • Test Loss: {results['test_loss']:.3f}
    
    Perplexity:
    • Train PPL: {np.exp(results['train_losses'][-1]):.1f}
    • Val PPL: {np.exp(results['val_losses'][-1]):.1f}
    • Test PPL: {np.exp(results['test_loss']):.1f}
    
    Generalization:
    • Score: {results['gen_score']:.1f}
    • Overfitting: {results['overfitting']:.2f}
    
    Configuration:
    • LR: {results['lr']:.1e}
    • Dropout: {results['dropout']:.2f}
    • Epochs: {len(results['train_losses'])}
    • RoPE: Enabled
    """
    ax4.text(0.1, 0.5, metrics_text, transform=ax4.transAxes, 
            fontsize=10, verticalalignment='center', family='monospace')
    ax4.axis('off')
    
    plt.suptitle(f'🔬 Training Analysis - {size_mb}MB Dataset', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    filename = f'training_results_{size_mb}MB_rope.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"📊 Graph saved: {filename}")
    plt.close()

def benchmark(size_mb, texts, tokenizer, device):
    checkpoint_file = f'checkpoint_{size_mb}MB_rope.pkl'
    
    if os.path.exists(checkpoint_file):
        print(f"✅ Loading checkpoint for {size_mb}MB")
        with open(checkpoint_file, 'rb') as f:
            return pickle.load(f)
    
    print(f"\n{'='*60}")
    print(f"🎯 BENCHMARKING {size_mb}MB")
    print(f"{'='*60}")
    
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    
    batch_size = min(BATCH_SIZE, max(1, 100 // size_mb))
    dropout = get_adaptive_dropout(size_mb)
    lr = get_adaptive_lr(size_mb)
    
    print(f"📊 Config for {size_mb}MB:")
    print(f"   LR: {lr:.1e}, Dropout: {dropout:.2f}, Batch size: {batch_size}")
    print(f"   🔄 RoPE: Enabled")
    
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
    
    print("\n🔵 Training model with RoPE...")
    train_losses, val_losses, test_loss, best_val = train_model(
        model, train_loader, val_loader, test_loader,
        optimizer, scheduler, device,
        MAX_EPOCHS, MIN_EPOCHS, size_mb
    )
    
    gen_score, overfitting = calculate_generalization_score(
        train_losses[-1], val_losses[-1], test_loss
    )
    
    print(f"\n📊 RESULTS ({size_mb}MB RoPE):")
    print(f"   Gen Score = {gen_score:.1f}, Test PPL = {np.exp(test_loss):.1f}")
    
    results = {
        'size_mb': size_mb,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'test_loss': test_loss,
        'best_val': best_val,
        'gen_score': gen_score,
        'overfitting': overfitting,
        'lr': lr,
        'dropout': dropout,
        'num_texts': len(texts),
        'rope': True
    }
    
    plot_results(results, size_mb)
    
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"💾 Checkpoint saved: {checkpoint_file}")
    
    del model
    torch.cuda.empty_cache()
    gc.collect()
    
    return results

def plot_final_comparison(all_results):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    sizes = [r['size_mb'] for r in all_results]
    test_losses = [r['test_loss'] for r in all_results]
    gen_scores = [r['gen_score'] for r in all_results]
    overfitting_scores = [r['overfitting'] for r in all_results]
    
    ax1 = axes[0, 0]
    ax1.plot(sizes, test_losses, 'b-o', linewidth=2, markersize=8)
    ax1.set_xlabel('Dataset Size (MB)')
    ax1.set_ylabel('Test Loss')
    ax1.set_title('Test Loss vs Dataset Size')
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    
    ax2 = axes[0, 1]
    test_ppls = [np.exp(loss) for loss in test_losses]
    ax2.bar(range(len(sizes)), test_ppls, color='blue', alpha=0.7)
    ax2.set_xlabel('Dataset Size (MB)')
    ax2.set_ylabel('Test Perplexity')
    ax2.set_title('Test Perplexity by Size')
    ax2.set_xticks(range(len(sizes)))
    ax2.set_xticklabels([str(s) for s in sizes])
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_yscale('log')
    
    ax3 = axes[0, 2]
    ax3.plot(sizes, gen_scores, 'g-s', linewidth=2, markersize=8)
    ax3.set_xlabel('Dataset Size (MB)')
    ax3.set_ylabel('Generalization Score')
    ax3.set_title('Generalization Score (Higher is Better)')
    ax3.grid(True, alpha=0.3)
    ax3.set_xscale('log')
    
    ax4 = axes[1, 0]
    ax4.plot(sizes, overfitting_scores, 'r-^', linewidth=2, markersize=8)
    ax4.set_xlabel('Dataset Size (MB)')
    ax4.set_ylabel('Overfitting Score')
    ax4.set_title('Overfitting (Lower is Better)')
    ax4.grid(True, alpha=0.3)
    ax4.set_xscale('log')
    
    ax5 = axes[1, 1]
    learning_rates = [r['lr'] for r in all_results]
    dropouts = [r['dropout'] for r in all_results]
    
    ax5_twin = ax5.twinx()
    ax5.plot(sizes, learning_rates, 'b-o', label='Learning Rate')
    ax5_twin.plot(sizes, dropouts, 'r-s', label='Dropout')
    ax5.set_xlabel('Dataset Size (MB)')
    ax5.set_ylabel('Learning Rate', color='b')
    ax5_twin.set_ylabel('Dropout', color='r')
    ax5.set_title('Adaptive Hyperparameters')
    ax5.tick_params(axis='y', labelcolor='b')
    ax5_twin.tick_params(axis='y', labelcolor='r')
    ax5.grid(True, alpha=0.3)
    ax5.set_xscale('log')
    
    ax6 = axes[1, 2]
    summary_text = f"""
    📊 Training Summary
    
    Best Generalization:
    • Size: {sizes[np.argmax(gen_scores)]}MB
    • Score: {max(gen_scores):.1f}
    
    Lowest Test Loss:
    • Size: {sizes[np.argmin(test_losses)]}MB
    • Loss: {min(test_losses):.3f}
    
    Total datasets: {len(all_results)}
    """
    ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes,
            fontsize=11, verticalalignment='center', family='monospace')
    ax6.axis('off')
    
    plt.suptitle('🔬 Complete Training Analysis - RoPE From Scratch', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('training_complete_analysis_rope.png', dpi=150, bbox_inches='tight')
    print("📊 Complete analysis saved: training_complete_analysis_rope.png")
    plt.show()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Device: {device}")
    print(f"🌱 Seed: {SEED}")
    
    if not os.path.exists('data'):
        print("❌ Error: 'data' folder not found!")
        print("   Create a 'data' folder with your .txt files")
        return
    
    print("\n🔧 Preparing tokenizer...")
    tokenizer_path = train_tokenizer('data', VOCAB_SIZE)
    tokenizer = CustomTokenizer(tokenizer_path)
    
    print(f"\n📊 Tokenizer ready:")
    print(f"   Custom BPE: {tokenizer.vocab_size} tokens")
    
    all_results = []
    
    for size_mb in DATASET_SIZES_MB:
        texts = load_texts('data', size_mb)
        
        if len(texts) < 3:
            print(f"⚠️ Skipping {size_mb}MB (need at least 3 texts)")
            continue
        
        result = benchmark(size_mb, texts, tokenizer, device)
        all_results.append(result)
    
    print("\n" + "="*60)
    print("📊 FINAL SUMMARY")
    print("="*60)
    
    for r in all_results:
        print(f"\n📦 {r['size_mb']}MB:")
        print(f"   📈 Generalization Score: {r['gen_score']:.1f}")
        print(f"   📊 Test Loss: {r['test_loss']:.3f} (PPL: {np.exp(r['test_loss']):.1f})")
        print(f"   ⚠️ Overfitting: {r['overfitting']:.2f}")
    
    plot_final_comparison(all_results)
    
    with open('training_complete_rope.pkl', 'wb') as f:
        pickle.dump({
            'results': all_results,
            'timestamp': datetime.now().isoformat(),
            'config': {
                'seed': SEED,
                'vocab_size': VOCAB_SIZE,
                'max_length': MAX_LENGTH,
                'batch_size': BATCH_SIZE,
                'early_stop_patience': EARLY_STOP_PATIENCE,
                'early_stop_delta': EARLY_STOP_DELTA,
                'rope': True
            }
        }, f)
    
    print("\n✅ Training complete with RoPE!")
    print("📊 Individual graphs: training_results_XMB_rope.png")
    print("📊 Complete analysis: training_complete_analysis_rope.png")
    print("💾 Complete results: training_complete_rope.pkl")
    print("🔧 Tokenizer: custom_tokenizer.json")
    print("📁 Checkpoints: checkpoint_XMB_rope.pkl")
    print("🧠 Models: model_XMB.pth")

if __name__ == "__main__":
    main()