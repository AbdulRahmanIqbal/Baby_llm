
# ============================================================
#  Experiment 3J: Dynamic Batching + INT8 Quantization
#  Apply INT8 to the model trained with Fixed Dynamic Batching (2D-Fixed)
#
#  Research question: Does training with dynamic batching change weight
#  distributions → more/less INT8 quantization error vs FP32 baseline?
#  Pre-hypothesis: NEUTRAL — identical to 2E, 3C, 3F, 3H pattern.
#  Dynamic batching only changes data ordering, not weight magnitudes.
#  Expected INT8 delta: ~+0.012–0.016 (consistent with other quantization exps)
#
#  Source checkpoint: experiments/2d_fixed/checkpoints/best_model.pt
#  Run from project root: python experiments/3j_quant_dynbatch/quantize_3j.py
# ============================================================
from datasets import load_dataset
import torch, torch.nn as nn, torch.nn.functional as F
import tiktoken, numpy as np
import os, sys, time, math, io

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from config import config

EXP_DIR    = os.path.dirname(os.path.abspath(__file__))
CKPT_2DFIXED = os.path.join(ROOT, 'experiments', '2d_dynamic_batch', 'checkpoints', 'best_model.pt')
CKPT_INT8  = os.path.join(EXP_DIR, 'best_model_int8.pt')
VAL_BIN    = os.path.join(ROOT, 'data', 'val.bin')

# Reference deltas from all previous quantization experiments
REF_2E_DELTA = 0.0160   # FP32 baseline → INT8
REF_3C_DELTA = 0.0134   # FP16 trained  → INT8
REF_3F_DELTA = 0.0128   # Flash trained → INT8
REF_3H_DELTA = 0.0118   # Curriculum trained → INT8


# ── Baseline Model (manual causal mask — matches 2D-Fixed) ──
class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads  = config.n_heads
        self.head_dim = config.embed_dim // config.n_heads
        self.scale    = math.sqrt(self.head_dim)
        self.qkv_proj = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=False)
        self.out_proj  = nn.Linear(config.embed_dim, config.embed_dim, bias=False)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).split(config.embed_dim, dim=-1)
        def reshape(t): return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)
        scores = (q @ k.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        out = (F.softmax(scores, -1) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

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
    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask); x = x + self.ffn(self.ln2(x)); return x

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
        self.apply(lambda m: (nn.init.normal_(m.weight, 0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None))
        print(f"  Architecture: {sum(p.numel() for p in self.parameters())/1e6:.1f}M params")

    def forward(self, tokens, targets=None):
        B, T = tokens.shape
        x    = self.drop(self.token_emb(tokens) + self.pos_emb(torch.arange(T, device=tokens.device)))
        mask = torch.tril(torch.ones(T, T, device=tokens.device)).unsqueeze(0).unsqueeze(0)
        for block in self.blocks:
            x = block(x, mask)
        logits = self.lm_head(self.ln_final(x))
        loss = F.cross_entropy(logits.view(-1, config.vocab_size), targets.view(-1), ignore_index=-1) if targets is not None else None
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
def model_size_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); return buf.tell() / 1e6

def compute_ppl(model, val_path, max_batches=200):
    if not os.path.exists(val_path): return float('nan'), float('nan')
    data = np.memmap(val_path, dtype=np.uint32, mode='r')
    T    = config.context_len
    total_loss, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        i = 0
        while n < max_batches and i + T + 1 <= len(data):
            x = torch.tensor(data[i:i+T].astype(np.int64), dtype=torch.long).unsqueeze(0)
            y = torch.tensor(data[i+1:i+T+1].astype(np.int64), dtype=torch.long).unsqueeze(0)
            _, loss = model(x, y)
            if loss is not None and not torch.isnan(loss):
                total_loss += loss.item(); n += 1
            i += T
    if n == 0: return float('nan'), float('nan')
    avg = total_loss / n; return avg, math.exp(avg)

def measure_speed(model, n_runs=20):
    enc = tiktoken.get_encoding("gpt2")
    x   = torch.tensor([enc.encode_ordinary("Once upon a time")], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for _ in range(3): model.generate(x, max_new=50)
    total, t0 = 0, time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            out = model.generate(x, max_new=100)
            total += out.shape[1] - x.shape[1]
    return total / (time.perf_counter() - t0)


def main():
    print("=" * 60)
    print("  Experiment 3J: Dynamic Batching + INT8 Quantization")
    print("  Source: 2D-Fixed checkpoint (PPL 7.22 GPU)")
    print("=" * 60)

    if not os.path.exists(CKPT_2DFIXED):
        print(f"ERROR: {CKPT_2DFIXED} not found. Run 2D-Fixed training first!")
        return

    os.makedirs(EXP_DIR, exist_ok=True)

    print("\n[1/4] Loading 2D-Fixed model (CPU, FP32)...")
    model = TinyStoriesLLM()
    ckpt  = torch.load(CKPT_2DFIXED, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    fp32_size = model_size_mb(model)
    print(f"  Model size: {fp32_size:.1f} MB | Checkpoint step: {ckpt.get('step', '?')}")

    print("\n[2/4] Applying INT8 dynamic quantization...")
    int8_model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    int8_size  = model_size_mb(int8_model)
    print(f"  INT8 size: {int8_size:.1f} MB ({(1-int8_size/fp32_size)*100:.1f}% reduction)")

    print("\n[3/4] Computing PPL (200 batches, CPU)...")
    fp32_loss, fp32_ppl = compute_ppl(model,      VAL_BIN)
    int8_loss, int8_ppl = compute_ppl(int8_model, VAL_BIN)
    delta_3j = int8_ppl - fp32_ppl
    print(f"  DynBatch CPU PPL (FP32): {fp32_ppl:.4f}")
    print(f"  DynBatch CPU PPL (INT8): {int8_ppl:.4f}")
    print(f"  PPL delta (3J):          {delta_3j:+.4f}")

    print("\n[4/4] Measuring inference speed (CPU)...")
    fp32_toks = measure_speed(model)
    int8_toks = measure_speed(int8_model)
    print(f"  FP32 CPU Tok/s: {fp32_toks:.0f}")
    print(f"  INT8 CPU Tok/s: {int8_toks:.0f}  ({(int8_toks/fp32_toks-1)*100:+.1f}%)")

    torch.save(int8_model, CKPT_INT8)
    print(f"\nINT8 model saved: {CKPT_INT8}")

    print("\n" + "=" * 60)
    print("  RESULTS — Experiment 3J: DynBatch + INT8")
    print("=" * 60)
    print(f"  {'Metric':<30} {'FP32 CPU':>10} {'INT8 CPU':>10} {'Delta':>8}")
    print(f"  {'-'*60}")
    print(f"  {'Model Size (MB)':<30} {fp32_size:>10.1f} {int8_size:>10.1f} {int8_size-fp32_size:>+8.1f}")
    print(f"  {'Val PPL':<30} {fp32_ppl:>10.4f} {int8_ppl:>10.4f} {delta_3j:>+8.4f}")
    print(f"  {'Inference Tok/s':<30} {fp32_toks:>10.0f} {int8_toks:>10.0f} {(int8_toks/fp32_toks-1)*100:>+7.1f}%")
    print("=" * 60)

    print(f"\n  All 5 quantization experiments comparison:")
    print(f"  2E (FP32 baseline  → INT8): {REF_2E_DELTA:+.4f}")
    print(f"  3C (FP16 trained   → INT8): {REF_3C_DELTA:+.4f}")
    print(f"  3F (Flash trained  → INT8): {REF_3F_DELTA:+.4f}")
    print(f"  3H (Curriculum     → INT8): {REF_3H_DELTA:+.4f}")
    print(f"  3J (DynBatch fixed → INT8): {delta_3j:+.4f}")
    all_deltas = [REF_2E_DELTA, REF_3C_DELTA, REF_3F_DELTA, REF_3H_DELTA, delta_3j]
    spread = max(all_deltas) - min(all_deltas)
    print(f"  Max spread across all 5:    {spread:.4f}")
    if delta_3j > REF_2E_DELTA * 1.5:
        print(f"  => CONFLICT: DynBatch amplifies INT8 quantization error")
    elif delta_3j < REF_2E_DELTA * 0.5:
        print(f"  => SYNERGY: DynBatch reduces INT8 sensitivity")
    else:
        print(f"  => NEUTRAL: DynBatch does not affect INT8 quantization error")
    print("=" * 60)


if __name__ == "__main__":
    main()
