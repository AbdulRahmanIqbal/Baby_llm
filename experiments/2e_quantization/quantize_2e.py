
# ============================================================
#  Experiment 2E: INT8 Post-Training Dynamic Quantization
#  Apply to: Phase 1 FP32 baseline (best_model.pt, PPL 6.93)
#  Technique: torch.quantization.quantize_dynamic on nn.Linear
#  Device: CPU only (PyTorch INT8 is CPU-only in standard build)
#  Expected: Model size -50-75%, Tok/s +50%, small PPL increase
# ============================================================
from datasets import load_dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import numpy as np
import os, sys, time, math, io

# ── Project root ──────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from config import config

BASELINE_CKPT = os.path.join(ROOT, 'checkpoints', 'best_model.pt')
VAL_BIN       = os.path.join(ROOT, 'data', 'val.bin')
OUT_DIR       = os.path.dirname(os.path.abspath(__file__))
QUANT_CKPT    = os.path.join(OUT_DIR, 'best_model_int8.pt')

PROMPTS = [
    "Once upon a time",
    "The little dog",
    "One day, a girl named",
    "It was a dark and stormy night",
    "Tom and his friend",
]

# ── Phase 1 model (inline — correct causal mask) ──────────
class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads  = config.n_heads
        self.head_dim = config.embed_dim // config.n_heads
        self.scale    = math.sqrt(self.head_dim)
        self.qkv_proj = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=False)
        self.out_proj  = nn.Linear(config.embed_dim, config.embed_dim, bias=False)
        self.dropout   = nn.Dropout(config.dropout)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(config.embed_dim, dim=-1)
        def reshape(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)
        scores = (q @ k.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out  = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.embed_dim, config.ffn_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1  = nn.LayerNorm(config.embed_dim)
        self.attn = MultiHeadAttention()
        self.ln2  = nn.LayerNorm(config.embed_dim)
        self.ffn  = FeedForward()

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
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
        total = sum(p.numel() for p in self.parameters())
        print(f"  Architecture: {total/1e6:.1f}M parameters")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens, targets=None):
        B, T = tokens.shape
        device = tokens.device
        tok  = self.token_emb(tokens)
        pos  = self.pos_emb(torch.arange(T, device=device))
        x    = self.drop(tok + pos)
        mask = torch.tril(torch.ones(T, T, device=device)).unsqueeze(0).unsqueeze(0)
        for block in self.blocks:
            x = block(x, mask)
        x      = self.ln_final(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, config.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, tokens, max_new=200, temperature=0.8, top_k=50):
        self.eval()
        EOT = 50256
        for _ in range(max_new):
            ctx = tokens[:, -config.context_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float('-inf')
            probs    = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            tokens   = torch.cat([tokens, next_tok], dim=1)
            if next_tok.item() == EOT:
                break
        return tokens


# ── Measurement helpers ───────────────────────────────────

def model_size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def compute_ppl(model, val_path, max_batches=200):
    if not os.path.exists(val_path):
        print(f"  [WARN] val.bin not found at {val_path} — skipping PPL")
        return float('nan'), float('nan')
    data = np.memmap(val_path, dtype=np.uint32, mode='r')
    T = config.context_len
    total_loss, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        i = 0
        while n < max_batches and i + T + 1 <= len(data):
            x = torch.tensor(data[i:i+T].astype(np.int64), dtype=torch.long).unsqueeze(0)
            y = torch.tensor(data[i+1:i+T+1].astype(np.int64), dtype=torch.long).unsqueeze(0)
            _, loss = model(x, y)
            if loss is not None and not torch.isnan(loss):
                total_loss += loss.item()
                n += 1
            i += T
    if n == 0:
        return float('nan'), float('nan')
    avg_loss = total_loss / n
    return avg_loss, math.exp(avg_loss)


def measure_speed(model, n_runs=30):
    enc = tiktoken.get_encoding("gpt2")
    x   = torch.tensor([enc.encode_ordinary("Once upon a time")], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for _ in range(3):
            model.generate(x, max_new=50, temperature=0.8, top_k=50)
    total_toks = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            out = model.generate(x, max_new=100, temperature=0.8, top_k=50)
            total_toks += out.shape[1] - x.shape[1]
    elapsed = time.perf_counter() - t0
    return total_toks / elapsed


def generate_stories(model):
    enc     = tiktoken.get_encoding("gpt2")
    stories = {}
    model.eval()
    with torch.no_grad():
        for prompt in PROMPTS:
            x   = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long)
            out = model.generate(x, max_new=200, temperature=0.8, top_k=50)
            stories[prompt] = enc.decode(out[0].tolist())
    return stories


# ── Main ──────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Experiment 2E — INT8 Post-Training Dynamic Quantization")
    print("=" * 60)

    # 1. Load FP32 baseline (CPU)
    print("\n[1/5] Loading Phase 1 FP32 baseline (CPU)...")
    fp32_model = TinyStoriesLLM()
    ckpt = torch.load(BASELINE_CKPT, map_location='cpu', weights_only=True)
    fp32_model.load_state_dict(ckpt['model_state'])
    fp32_model.eval()
    fp32_size = model_size_mb(fp32_model)
    print(f"  Source:          {BASELINE_CKPT}")
    print(f"  FP32 size:       {fp32_size:.1f} MB")

    # 2. Apply INT8 quantization
    print("\n[2/5] Applying quantize_dynamic (nn.Linear -> INT8)...")
    int8_model = torch.quantization.quantize_dynamic(
        fp32_model, {nn.Linear}, dtype=torch.qint8
    )
    int8_size = model_size_mb(int8_model)
    size_reduction = (1 - int8_size / fp32_size) * 100
    print(f"  INT8 size:       {int8_size:.1f} MB")
    print(f"  Size reduction:  {size_reduction:.1f}%")

    # 3. PPL — FP32 vs INT8
    print(f"\n[3/5] Computing PPL on val.bin (200 batches × {config.context_len} tokens)...")
    fp32_loss, fp32_ppl = compute_ppl(fp32_model, VAL_BIN, max_batches=200)
    int8_loss, int8_ppl = compute_ppl(int8_model, VAL_BIN, max_batches=200)
    ppl_delta = int8_ppl - fp32_ppl
    print(f"  FP32 PPL:  {fp32_ppl:.4f}  (loss {fp32_loss:.4f})")
    print(f"  INT8 PPL:  {int8_ppl:.4f}  (loss {int8_loss:.4f})")
    print(f"  PPL delta: {ppl_delta:+.4f}")

    # 4. Inference speed — FP32 vs INT8 (both CPU)
    print("\n[4/5] Measuring inference speed (30 runs × 100 tokens, CPU)...")
    fp32_toks = measure_speed(fp32_model, n_runs=30)
    int8_toks = measure_speed(int8_model, n_runs=30)
    speed_gain = (int8_toks / fp32_toks - 1) * 100
    print(f"  FP32 Tok/s: {fp32_toks:.0f}")
    print(f"  INT8 Tok/s: {int8_toks:.0f}")
    print(f"  Speed gain: {speed_gain:+.1f}%")

    # 5. Generate stories with INT8 model
    print("\n[5/5] Generating stories with INT8 model...")
    stories = generate_stories(int8_model)
    for prompt, text in stories.items():
        print(f"\nPrompt: '{prompt}'")
        print("-" * 50)
        print(text)
        print("-" * 50)

    # Save quantized model
    torch.save(int8_model, QUANT_CKPT)
    print(f"\nINT8 model saved: {QUANT_CKPT}")

    # Results summary
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY — Experiment 2E: INT8 Quantization")
    print("=" * 60)
    print(f"  {'Metric':<26} {'FP32 (CPU)':>12} {'INT8 (CPU)':>12} {'Delta':>10}")
    print(f"  {'-'*62}")
    print(f"  {'Model Size (MB)':<26} {fp32_size:>12.1f} {int8_size:>12.1f} {int8_size-fp32_size:>+10.1f}")
    print(f"  {'Val PPL (200 batches)':<26} {fp32_ppl:>12.4f} {int8_ppl:>12.4f} {ppl_delta:>+10.4f}")
    print(f"  {'Inference Tok/s (CPU)':<26} {fp32_toks:>12.0f} {int8_toks:>12.0f} {speed_gain:>+9.1f}%")
    print("=" * 60)
    print("\nDone. Log these results in experiment_log.md (Phase 2, Exp 2E).")


if __name__ == "__main__":
    main()
