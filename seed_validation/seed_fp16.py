
# ============================================================
#  Seed Validation — FP16 AMP (Experiment 2A)
#  Run 3 times with different seeds to validate +0.30 PPL increase.
#
#  Usage (from project root):
#    python seed_validation/seed_fp16.py --seed 42
#    python seed_validation/seed_fp16.py --seed 123
#    python seed_validation/seed_fp16.py --seed 456
#
#  Results written to: seed_validation/results_fp16.txt
# ============================================================

import os, sys, glob, time, math, argparse, random, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from config import config
from dataset import prepare_data, get_dataloaders

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, required=True)
args = parser.parse_args()

SEED     = args.seed
CKPT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'ckpt_fp16_seed{SEED}')
LOG_FILE  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_fp16.txt')
STEPS_LOG = os.path.join(CKPT_DIR, 'steps_log.txt')
device   = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"Seed Validation — FP16 AMP | Seed {SEED} | Device: {device}")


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
        def reshape(t): return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        out = F.softmax(scores, dim=-1) @ v
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, C))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.embed_dim, config.ffn_dim), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, config.embed_dim), nn.Dropout(config.dropout))
    def forward(self, x): return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embed_dim); self.attn = MultiHeadAttention()
        self.ln2 = nn.LayerNorm(config.embed_dim); self.ffn  = FeedForward()
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); x = x + self.ffn(self.ln2(x)); return x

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
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
    def forward(self, tokens, targets=None):
        B, T = tokens.shape
        x = self.drop(self.token_emb(tokens) + self.pos_emb(torch.arange(T, device=tokens.device)))
        for block in self.blocks: x = block(x)
        logits = self.lm_head(self.ln_final(x))
        loss = F.cross_entropy(logits.view(-1, config.vocab_size), targets.view(-1), ignore_index=-1) if targets is not None else None
        return logits, loss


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


def cleanup_old_checkpoints(ckpt_dir, keep=2):
    files = sorted(
        glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt")),
        key=lambda f: int(os.path.basename(f).replace("checkpoint_", "").replace(".pt", ""))
    )
    for f in files[:-keep]:
        os.remove(f)


def train():
    prepare_data()
    os.makedirs(CKPT_DIR, exist_ok=True)
    train_loader, val_loader = get_dataloaders()

    model     = TinyStoriesLLM().to(device)
    scaler    = torch.amp.GradScaler('cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=0.1, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.max_epochs * len(train_loader), eta_min=3e-5)

    resume_path, start_step = find_latest_checkpoint()
    best_val = float('inf')
    if resume_path:
        print(f"Resuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt['model_state'])
        best_val = ckpt.get('best_val', float('inf'))
    else:
        print("Fresh training!")

    steps_log_mode = "a" if resume_path else "w"
    steps_log = open(STEPS_LOG, steps_log_mode)
    if not resume_path:
        steps_log.write("step,loss,lr,tok_s,elapsed_s\n")

    step = start_step
    t0   = time.time()

    for epoch in range(config.max_epochs):
        for x, y in train_loader:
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
            step += 1

            if step % 50 == 0:
                elapsed = time.time() - t0
                print(f"  step {step:5d} | train_loss {loss.item():.4f} | {elapsed/3600:.2f}h", flush=True)

            # Write every step to detailed log
            elapsed = time.time() - t0
            tok_s = ((step - start_step) * config.batch_size * config.context_len) / max(elapsed, 1)
            steps_log.write(f"{step},{loss.item():.4f},{scheduler.get_last_lr()[0]:.2e},{tok_s:.0f},{elapsed:.0f}\n")
            steps_log.flush()

            if step % config.eval_interval == 0:
                val_loss, ppl = evaluate(model, val_loader)
                elapsed = time.time() - t0
                print(f"  Step {step:5d} | Val Loss: {val_loss:.4f} | PPL: {ppl:.2f} | {elapsed/3600:.2f}h", flush=True)
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save({'step': step, 'best_val': best_val,
                                'model_state': model.state_dict()},
                               os.path.join(CKPT_DIR, 'best_model.pt'))

            if step % config.save_interval == 0:
                torch.save({'step': step, 'best_val': best_val,
                            'model_state': model.state_dict()},
                           os.path.join(CKPT_DIR, f'checkpoint_{step}.pt'))
                cleanup_old_checkpoints(CKPT_DIR, keep=2)

    steps_log.close()
    best_ppl = math.exp(best_val)
    elapsed  = (time.time() - t0) / 3600
    print(f"\nSEED {SEED} DONE | Best PPL: {best_ppl:.4f} | {elapsed:.2f}h")

    with open(LOG_FILE, 'a') as f:
        f.write(f"fp16,seed{SEED},{best_val:.6f},{best_ppl:.4f}\n")
    print(f"Result saved to {LOG_FILE}")


if __name__ == "__main__":
    train()
