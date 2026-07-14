
# ============================================================
#  Experiment 2B: Flash Attention Only (SDPA)
#  FP32 training, only change vs baseline: attention kernel
#  Uses F.scaled_dot_product_attention(is_causal=True)
#  instead of manual causal mask + softmax
#  Run from project root: python experiments/2b_flash/train_2b_flash.py
# ============================================================

import os, sys, glob, time, math

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from config import config
from dataset import prepare_data, get_dataloaders  # must be before torch (pyarrow/torch ordering bug on Windows)

import torch
import torch.nn as nn
import torch.nn.functional as F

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


# ── Flash Attention Model (SDPA, FP32) ────────────────────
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
            nn.Linear(config.ffn_dim, config.embed_dim), nn.Dropout(config.dropout),
        )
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
        print(f"Model: {sum(p.numel() for p in self.parameters())/1e6:.1f}M params | FP32 + Flash Attention")

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, tokens, targets=None):
        B, T = tokens.shape
        x = self.drop(self.token_emb(tokens) + self.pos_emb(torch.arange(T, device=tokens.device)))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_final(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, config.vocab_size), targets.view(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(self, tokens, max_new=200, temperature=0.8, top_k=50):
        self.eval()
        for _ in range(max_new):
            ctx = tokens[:, -config.context_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float('-inf')
            tokens = torch.cat([tokens, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
            if tokens[0, -1].item() == 50256: break
        return tokens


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
            s = int(os.path.basename(f).replace("checkpoint_", "").replace(".pt", ""))
            if s > best_step: best_step, best_path = s, f
        except ValueError: pass
    if best_path: return best_path, best_step
    bm = os.path.join(CKPT_DIR, "best_model.pt")
    if os.path.exists(bm):
        ckpt = torch.load(bm, map_location="cpu", weights_only=True)
        return bm, ckpt.get("step", 0)
    return None, 0


def save_checkpoint(path, model, optimizer, scheduler, step, epoch, best_val):
    torch.save({'step': step, 'epoch': epoch, 'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(),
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
    train_loader, val_loader = get_dataloaders()
    os.makedirs(CKPT_DIR, exist_ok=True)

    model     = TinyStoriesLLM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=0.1, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs * len(train_loader), eta_min=3e-5)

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
        best_val    = ckpt.get('best_val', float('inf'))
        start_epoch = ckpt.get('epoch', 0)
        print(f"  Resume: Step {start_step}, Epoch {start_epoch + 1}", flush=True)
    else:
        print("Fresh training!", flush=True)

    log = open(LOG_FILE, "a" if resume_path else "w")
    if not resume_path:
        log.write("step,train_loss,val_loss,ppl,lr,tok_s,elapsed_s\n")

    steps_log = open(STEPS_LOG, "a" if resume_path else "w")
    if not resume_path:
        steps_log.write("step,loss,lr,tok_s,elapsed_s\n")

    total_steps = config.max_epochs * len(train_loader)
    print(f"\n{'='*55}")
    print(f"  2B: Flash Attention Only (FP32)")
    print(f"  Steps/epoch: {len(train_loader):,} | Total: {total_steps:,}")
    print(f"{'='*55}\n", flush=True)

    step = start_step
    t0   = time.time()

    for epoch in range(start_epoch, config.max_epochs):
        print(f"Epoch {epoch+1}/{config.max_epochs}", flush=True)
        for x, y in train_loader:
            step += 1
            if step <= start_step:
                continue
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()

            if step % 20 == 0:
                elapsed = time.time() - t0
                tok_s   = ((step - start_step) * config.batch_size * config.context_len) / max(elapsed, 1)
                print(f"  Step {step:5d} | Loss: {loss.item():.4f} | "
                      f"LR: {scheduler.get_last_lr()[0]:.2e} | Tok/s: {tok_s:,.0f} | {elapsed:.0f}s", flush=True)

            elapsed = time.time() - t0
            tok_s = ((step - start_step) * config.batch_size * config.context_len) / max(elapsed, 1)
            steps_log.write(f"{step},{loss.item():.4f},{scheduler.get_last_lr()[0]:.2e},{tok_s:.0f},{elapsed:.0f}\n")
            steps_log.flush()

            if step % config.eval_interval == 0:
                val_loss, ppl = evaluate(model, val_loader)
                elapsed = time.time() - t0
                tok_s   = (step * config.batch_size * config.context_len) / max(elapsed, 1)
                print(f"\n  >>> Val Loss: {val_loss:.4f} | PPL: {ppl:.2f} (Step {step}) <<<\n", flush=True)
                log.write(f"{step},{loss.item():.4f},{val_loss:.4f},{ppl:.2f},"
                          f"{scheduler.get_last_lr()[0]:.2e},{tok_s:.0f},{elapsed:.0f}\n")
                log.flush()
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(os.path.join(CKPT_DIR, "best_model.pt"),
                                    model, optimizer, scheduler, step, epoch, best_val)
                    print(f"  Best model saved! PPL: {ppl:.2f}", flush=True)

                if step >= total_steps:
                    break

            if step % config.save_interval == 0:
                save_checkpoint(os.path.join(CKPT_DIR, f"checkpoint_{step}.pt"),
                                model, optimizer, scheduler, step, epoch, best_val)
                cleanup_old_checkpoints(CKPT_DIR, keep=2)

        save_checkpoint(os.path.join(CKPT_DIR, f"checkpoint_{step}.pt"),
                        model, optimizer, scheduler, step, epoch + 1, best_val)
        cleanup_old_checkpoints(CKPT_DIR, keep=2)

    steps_log.close()
    log.close()
    elapsed = (time.time() - t0) / 3600
    print(f"\nDone! {elapsed:.2f} hrs | Best PPL: {math.exp(best_val):.2f}", flush=True)


if __name__ == "__main__":
    train()
