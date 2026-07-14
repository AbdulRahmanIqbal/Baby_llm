
# ============================================================
#  Flash Attention Context-Length Study
#  Validates the claim: Flash Attention only helps at sequence length >= 1024.
#
#  Methodology: Flash only, batch=32 throughout — same as all 16 experiments.
#  Manual baseline is ctx=256 (existing): 2,100 tok/s | PPL 6.93
#  Manual at ctx>=512 is infeasible on 6GB VRAM (O(seq²) attention matrix).
#
#  Usage (from project root):
#    python seed_validation/flash_context_study.py --context 512
#    python seed_validation/flash_context_study.py --context 1024
#    python seed_validation/flash_context_study.py --context 2048
#
#  Results written to: seed_validation/flash_context_results.txt
#  Each row: context_len, best_val_loss, best_ppl, avg_tok_s, elapsed_hrs
#
#  Est. times (RTX 4050):
#    context 512:  ~4 hrs
#    context 1024: ~6 hrs
#    context 2048: ~10 hrs
# ============================================================

import os, sys, time, math, argparse, torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from config import config
from dataset import prepare_data

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser()
parser.add_argument('--context', type=int, required=True, choices=[512, 1024, 2048],
                    help='Context length to test (512, 1024, or 2048)')
args = parser.parse_args()

CONTEXT_LEN = args.context
CKPT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            f'ckpt_flash_ctx{CONTEXT_LEN}')
LOG_FILE    = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'flash_context_results.txt')
device      = "cuda" if torch.cuda.is_available() else "cpu"

# Keep batch=32 — same as all 16 experiments (consistent methodology)
config.context_len = CONTEXT_LEN

print(f"Flash Context Study | context={CONTEXT_LEN} | mode=flash | batch=32 | device={device}")


# ── Dataset (same token file, different window size) ──────
class StoryDataset(Dataset):
    def __init__(self, split="train"):
        path = os.path.join(config.data_dir, f"{split}.bin")
        data = np.fromfile(path, dtype=np.uint32)
        limit = int(config.max_tokens * (0.9 if split == "train" else 0.1))
        data  = data[:min(len(data), limit)]
        self.data   = torch.from_numpy(data.astype(np.int64))
        self.ctx    = CONTEXT_LEN
        self.stride = CONTEXT_LEN
    def __len__(self): return (len(self.data) - self.ctx - 1) // self.stride
    def __getitem__(self, idx):
        start = idx * self.stride
        chunk = self.data[start:start + self.ctx + 1]
        return chunk[:-1], chunk[1:]


# ── Flash Attention (SDPA) ────────────────────────────────
class FlashAttention(nn.Module):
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
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                  dropout_p=config.dropout if self.training else 0.0)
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
        self.ln1  = nn.LayerNorm(config.embed_dim)
        self.attn = FlashAttention()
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
        self.pos_emb   = nn.Embedding(CONTEXT_LEN, config.embed_dim)
        self.drop      = nn.Dropout(config.dropout)
        self.blocks    = nn.ModuleList([TransformerBlock() for _ in range(config.n_layers)])
        self.ln_final  = nn.LayerNorm(config.embed_dim)
        self.lm_head   = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight
        self.apply(self._init_weights)
        total = sum(p.numel() for p in self.parameters())
        print(f"Model: {total/1e6:.1f}M params | ctx={CONTEXT_LEN} | Flash Attention")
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
        loss = F.cross_entropy(logits.view(-1, config.vocab_size), targets.view(-1),
                               ignore_index=-1) if targets is not None else None
        return logits, loss


@torch.no_grad()
def evaluate(model, val_loader, steps=50):
    model.eval()
    losses = [model(x.to(device), y.to(device))[1].item()
              for i, (x, y) in enumerate(val_loader) if i < steps]
    model.train()
    avg = sum(losses) / len(losses)
    return avg, math.exp(avg)


def train():
    prepare_data()
    os.makedirs(CKPT_DIR, exist_ok=True)

    train_ds     = StoryDataset("train")
    val_ds       = StoryDataset("val")
    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=config.batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    model     = TinyStoriesLLM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=0.1, betas=(0.9, 0.95))
    total_steps = config.max_epochs * len(train_loader)
    scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
                      optimizer, T_max=total_steps, eta_min=3e-5)

    print(f"\n{'='*60}")
    print(f"  Flash Context Study | ctx={CONTEXT_LEN} | Flash Attention | batch=32")
    print(f"  Windows: train={len(train_ds):,} | val={len(val_ds):,}")
    print(f"  Steps/epoch: {len(train_loader):,} | Total: {total_steps:,}")
    print(f"  --- Existing baselines (ctx=256, batch=32) ---")
    print(f"  Manual: 2,100 tok/s | PPL 6.93")
    print(f"  Flash:  1,815 tok/s | PPL 6.94 (-14% — L2 cache fits at ctx=256)")
    print(f"{'='*60}\n", flush=True)

    best_val  = float('inf')
    step      = 0
    t0        = time.time()
    tok_s_log = []

    for epoch in range(config.max_epochs):
        print(f"Epoch {epoch+1}/{config.max_epochs}", flush=True)
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % 50 == 0:
                elapsed = time.time() - t0
                tok_s   = (step * config.batch_size * CONTEXT_LEN) / max(elapsed, 1)
                tok_s_log.append(tok_s)
                print(f"  step {step:5d} | loss {loss.item():.4f} | "
                      f"tok/s {tok_s:,.0f} | {elapsed/3600:.2f}h", flush=True)

            if step % config.eval_interval == 0:
                val_loss, ppl = evaluate(model, val_loader)
                elapsed = time.time() - t0
                print(f"  Step {step:5d} | Val Loss: {val_loss:.4f} | PPL: {ppl:.2f} | "
                      f"{elapsed/3600:.2f}h", flush=True)
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save({'step': step, 'best_val': best_val,
                                'model_state': model.state_dict(),
                                'context_len': CONTEXT_LEN},
                               os.path.join(CKPT_DIR, 'best_model.pt'))

    best_ppl  = math.exp(best_val)
    elapsed   = (time.time() - t0) / 3600
    avg_tok_s = sum(tok_s_log) / len(tok_s_log) if tok_s_log else 0

    # vs ctx=256 flash baseline (1,815 tok/s)
    vs_flash256 = ((avg_tok_s - 1815) / 1815) * 100

    print(f"\n{'='*60}")
    print(f"  DONE | ctx={CONTEXT_LEN} | Flash Attention")
    print(f"  Best PPL:        {best_ppl:.4f}")
    print(f"  Avg tok/s:       {avg_tok_s:,.0f}")
    print(f"  vs Flash ctx=256: {vs_flash256:+.1f}%")
    print(f"  Time:            {elapsed:.2f}h")
    print(f"{'='*60}", flush=True)

    with open(LOG_FILE, 'a') as f:
        f.write(f"{CONTEXT_LEN},flash,{best_val:.6f},{best_ppl:.4f},{avg_tok_s:.0f},{elapsed:.2f}\n")
    print(f"Result saved to {LOG_FILE}")


if __name__ == "__main__":
    train()
