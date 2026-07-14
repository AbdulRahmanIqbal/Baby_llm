
# ============================================================
#  Experiment 4: All Five Techniques Combined
#  FP16 AMP + Flash Attention + Curriculum + Fixed DynBatch + INT8 (post-train)
#
#  Training combines: 2A (FP16) + 2B (Flash) + 2C (Curriculum) + 2D-Fixed (DynBatch)
#  INT8 quantization applied post-training via quantize_4.py
#
#  Pre-hypothesis: WORSE than best pair — conflict interactions stack.
#  Confirmed conflicts: FP16+Curriculum (3B), Curriculum+DynBatch (3I)
#  Expected PPL: 7.80–8.5 (worse than best pair 3C=7.16, likely ≈ curriculum-dominated)
#
#  Run from project root: python experiments/4_all_five/train_4.py
# ============================================================

import os, sys, glob, time, math, random
from datasets import load_dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from config import config
from dataset import prepare_data

sys.stdout.reconfigure(line_buffering=True)

# <<SEED_VAL_PATCHED>>
# <<DETERMINISM_PATCHED>>
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception:
    pass
import os as _sv_os
_sv_seed = int(_sv_os.environ.get('TRAINING_SEED', 42))
torch.manual_seed(_sv_seed)
try:
    import numpy as _sv_np; _sv_np.random.seed(_sv_seed)
except Exception:
    pass
try:
    import random as _sv_random; _sv_random.seed(_sv_seed)
except Exception:
    pass
CKPT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')
if _sv_os.environ.get('SEED_VAL_MODE'):
    CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seed_val', f'seed_{_sv_seed}')
LOG_FILE  = os.path.join(CKPT_DIR, 'training_log.txt')
STEPS_LOG = os.path.join(CKPT_DIR, 'steps_log.txt')
device    = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}", flush=True)


# ── Dataset ───────────────────────────────────────────────
class StoryDataset(Dataset):
    def __init__(self, split="train"):
        path = os.path.join(config.data_dir, f"{split}.bin")
        data = np.fromfile(path, dtype=np.uint32)
        if split == "train":
            data = data[:int(config.max_tokens * 0.9)]
        else:
            data = data[:int(config.max_tokens * 0.1)]
        self.data   = torch.from_numpy(data.astype(np.int64))
        self.ctx    = config.context_len
        self.stride = config.context_len

    def __len__(self):
        return (len(self.data) - self.ctx - 1) // self.stride

    def __getitem__(self, idx):
        start = idx * self.stride
        chunk = self.data[start:start + self.ctx + 1]
        return chunk[:-1], chunk[1:]


# ── Fixed DynamicBatchSampler (2D-Fixed) ──────────────────
class DynamicBatchSampler:
    def __init__(self, dataset, batch_size, bucket_multiplier=100):
        n            = len(dataset)
        arr          = dataset.data[:n * dataset.stride].numpy().reshape(n, dataset.stride)
        variance     = arr.var(axis=1)
        sorted_idx   = np.argsort(variance).tolist()
        bucket_size  = batch_size * bucket_multiplier
        self.buckets    = [sorted_idx[i:i + bucket_size] for i in range(0, n, bucket_size)]
        self.batch_size = batch_size
        self._n_batches = sum(len(b) // batch_size for b in self.buckets)

    def __iter__(self):
        shuffled = [random.sample(b, len(b)) for b in self.buckets]
        random.shuffle(shuffled)
        for bucket in shuffled:
            for i in range(0, len(bucket) - self.batch_size + 1, self.batch_size):
                yield bucket[i:i + self.batch_size]

    def __len__(self):
        return self._n_batches


# ── Curriculum + DynBatch loader (2C + 2D-Fixed) ──────────
def get_dataloaders_for_epoch(epoch, train_ds):
    """
    Epochs 1-2: easy 50% of windows (by variance), with DynBatch within subset.
    Epochs 3-5: full dataset with DynBatch.
    """
    n          = len(train_ds)
    arr        = train_ds.data[:n * train_ds.stride].numpy().reshape(n, train_ds.stride)
    variance   = arr.var(axis=1)
    sorted_idx = np.argsort(variance).tolist()

    if epoch < 2:
        indices     = sorted_idx[:n // 2]
        subset      = torch.utils.data.Subset(train_ds, indices)
        sub_var     = variance[indices]
        sub_sorted  = np.argsort(sub_var).tolist()
        bucket_size = config.batch_size * 100
        buckets     = [sub_sorted[i:i + bucket_size]
                       for i in range(0, len(sub_sorted), bucket_size)]
        shuffled    = [random.sample(b, len(b)) for b in buckets]
        random.shuffle(shuffled)
        batch_idx   = []
        for bucket in shuffled:
            for i in range(0, len(bucket) - config.batch_size + 1, config.batch_size):
                batch_idx.append(bucket[i:i + config.batch_size])
        loader = DataLoader(subset, batch_sampler=batch_idx,
                            num_workers=0, pin_memory=True)
        print(f"  AllFive epoch {epoch+1}: easy 50% ({len(indices):,} windows, "
              f"{len(batch_idx):,} batches) [curriculum+dynbatch]", flush=True)
    else:
        sampler = DynamicBatchSampler(train_ds, config.batch_size, bucket_multiplier=100)
        loader  = DataLoader(train_ds, batch_sampler=sampler,
                             num_workers=0, pin_memory=True)
        print(f"  AllFive epoch {epoch+1}: full dataset ({n:,} windows, "
              f"{len(sampler):,} batches) [dynbatch]", flush=True)
    return loader


# ── Model: Flash Attention + FP16-compatible (2B) ─────────
class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads  = config.n_heads
        self.head_dim = config.embed_dim // config.n_heads
        self.qkv_proj = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=False)
        self.out_proj  = nn.Linear(config.embed_dim, config.embed_dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).split(config.embed_dim, dim=-1)
        def reshape(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=config.dropout if self.training else 0.0
        )
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, C))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.embed_dim, config.ffn_dim), nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, config.embed_dim), nn.Dropout(config.dropout))
    def forward(self, x): return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1  = nn.LayerNorm(config.embed_dim)
        self.attn = MultiHeadAttention()
        self.ln2  = nn.LayerNorm(config.embed_dim)
        self.ffn  = FeedForward()
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyStoriesLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_emb   = nn.Embedding(config.context_len, config.embed_dim)
        self.drop      = nn.Dropout(config.dropout)
        self.blocks    = nn.ModuleList([TransformerBlock() for _ in range(config.n_layers)])
        self.ln_final  = nn.LayerNorm(config.embed_dim)
        self.lm_head   = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight
        self.apply(self._init_weights)
        print(f"Model: {sum(p.numel() for p in self.parameters())/1e6:.1f}M params "
              f"| FP16 + Flash + Curriculum + DynBatch")

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, tokens, targets=None):
        B, T = tokens.shape
        x = self.drop(self.token_emb(tokens) +
                      self.pos_emb(torch.arange(T, device=tokens.device)))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_final(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, config.vocab_size),
                                   targets.view(-1), ignore_index=-1)
        return logits, loss


# ── Helpers ───────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_loader, steps=50):
    model.eval()
    losses = [model(x.to(device), y.to(device))[1].item()
              for i, (x, y) in enumerate(val_loader) if i < steps]
    model.train()
    avg = sum(losses) / len(losses)
    return avg, math.exp(avg)


def find_latest_checkpoint():
    files = glob.glob(os.path.join(CKPT_DIR, "checkpoint_*.pt"))
    best_path, best_step = None, 0
    for f in files:
        try:
            step = int(os.path.basename(f).replace("checkpoint_", "").replace(".pt", ""))
            if step > best_step:
                best_step, best_path = step, f
        except ValueError:
            pass
    if best_path:
        return best_path, best_step
    bm = os.path.join(CKPT_DIR, "best_model.pt")
    if os.path.exists(bm):
        ckpt = torch.load(bm, map_location="cpu", weights_only=True)
        return bm, ckpt.get("step", 0)
    return None, 0


def save_checkpoint(path, model, optimizer, scheduler, scaler, step, epoch, best_val):
    torch.save({'step': step, 'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'scaler_state': scaler.state_dict(),
                'best_val': best_val}, path)


def cleanup_old_checkpoints(ckpt_dir, keep=2):
    files = sorted(
        glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt")),
        key=lambda f: int(os.path.basename(f).replace("checkpoint_", "").replace(".pt", ""))
    )
    for f in files[:-keep]:
        os.remove(f)


# ── Training ──────────────────────────────────────────────
def train():
    prepare_data()
    os.makedirs(CKPT_DIR, exist_ok=True)

    train_ds   = StoryDataset("train")
    val_ds     = StoryDataset("val")
    val_loader = DataLoader(val_ds, batch_size=config.batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    n           = len(train_ds)
    half_steps  = (n // 2) // config.batch_size
    full_steps  = n // config.batch_size
    total_steps = 2 * half_steps + 8 * full_steps  # 10 epochs: 2 easy + 8 full

    model     = TinyStoriesLLM().to(device)
    scaler    = torch.amp.GradScaler('cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=0.1, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=3e-5)

    resume_path, start_step = find_latest_checkpoint()
    best_val, start_epoch = float('inf'), 0
    if resume_path:
        print(f"Resuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state'])
        if 'optimizer_state' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state'])
        if 'scheduler_state' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state'])
        if 'scaler_state' in ckpt:
            scaler.load_state_dict(ckpt['scaler_state'])
        best_val    = ckpt.get('best_val', float('inf'))
        start_epoch = ckpt.get('epoch', 0)
    else:
        print("Fresh training!")

    log = open(LOG_FILE, "a" if resume_path else "w")
    if not resume_path:
        log.write("step,train_loss,val_loss,ppl,lr,tok_s,elapsed_s\n")

    steps_log_mode = "a" if resume_path else "w"
    steps_log = open(STEPS_LOG, steps_log_mode)
    if not resume_path:
        steps_log.write("step,loss,lr,tok_s,elapsed_s\n")

    print(f"\n{'='*60}", flush=True)
    print(f"  Exp 4: ALL FIVE — FP16 + Flash + Curriculum + DynBatch + INT8", flush=True)
    print(f"  Pre-hypothesis: CONFLICT (curriculum dominates, worse than best pair)", flush=True)
    print(f"  Expected PPL: 7.80–8.5", flush=True)
    print(f"  Est. total steps: {total_steps:,} | ~1.5–2.5 hrs (FP16 speed)", flush=True)
    print(f"{'='*60}\n", flush=True)

    step     = start_step
    t0       = time.time()

    for epoch in range(start_epoch, 10):
        train_loader = get_dataloaders_for_epoch(epoch, train_ds)
        print(f"Epoch {epoch+1}/6", flush=True)

        for x, y in train_loader:
            step += 1
            if step <= start_step:
                continue
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast('cuda'):
                _, loss = model(x, y)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if step % 20 == 0:
                elapsed = time.time() - t0
                tok_s   = ((step - start_step) * config.batch_size * config.context_len) / max(elapsed, 1)
                print(f"  Step {step:5d} | Loss: {loss.item():.4f} | "
                      f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                      f"Tok/s: {tok_s:,.0f} | {elapsed:.0f}s", flush=True)

            # Write every step to detailed log
            elapsed = time.time() - t0
            tok_s = ((step - start_step) * config.batch_size * config.context_len) / max(elapsed, 1)
            steps_log.write(f"{step},{loss.item():.4f},{scheduler.get_last_lr()[0]:.2e},{tok_s:.0f},{elapsed:.0f}\n")
            steps_log.flush()

            if step % config.eval_interval == 0:
                val_loss, ppl = evaluate(model, val_loader)
                elapsed = time.time() - t0
                tok_s   = (step * config.batch_size * config.context_len) / max(elapsed, 1)
                print(f"\n  >>> Val Loss: {val_loss:.4f} | PPL: {ppl:.2f} (Step {step}) <<<\n",
                      flush=True)
                log.write(f"{step},{loss.item():.4f},{val_loss:.4f},{ppl:.2f},"
                          f"{scheduler.get_last_lr()[0]:.2e},{tok_s:.0f},{elapsed:.0f}\n")
                log.flush()
                if ppl < 2.0:
                    print(f"  WARNING: PPL {ppl:.2f} — possible memorization!", flush=True)
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(os.path.join(CKPT_DIR, "best_model.pt"),
                                    model, optimizer, scheduler, scaler, step, epoch, best_val)
                    print(f"  Best model saved! PPL: {ppl:.2f}", flush=True)

                if step >= total_steps:
                    break

            if step % config.save_interval == 0:
                save_checkpoint(os.path.join(CKPT_DIR, f"checkpoint_{step}.pt"),
                                model, optimizer, scheduler, scaler, step, epoch, best_val)
                cleanup_old_checkpoints(CKPT_DIR, keep=2)

        save_checkpoint(os.path.join(CKPT_DIR, f"checkpoint_{step}.pt"),
                        model, optimizer, scheduler, scaler, step, epoch + 1, best_val)
        cleanup_old_checkpoints(CKPT_DIR, keep=2)

    steps_log.close()
    log.close()
    elapsed  = (time.time() - t0) / 3600
    best_ppl = math.exp(best_val)
    print(f"\nDone! {elapsed:.2f} hrs | Best PPL: {best_ppl:.2f}", flush=True)
    print(f"Compare: Baseline=6.93 | FP16=7.23 | Curriculum=7.83 | "
          f"FP16+Curr=7.80 | Curr+DynBatch=7.88", flush=True)
    print(f"\nNext: python experiments/4_all_five/quantize_4.py", flush=True)


if __name__ == "__main__":
    train()
