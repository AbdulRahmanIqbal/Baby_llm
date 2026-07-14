"""
convert_to_hf.py — Convert BabyLM Baseline (10-epoch, seed 789, best config) checkpoint
to HuggingFace GPT2 format.

Winner: Baseline (FP32, no optimizations) — mean PPL 136.786 (n=5 seeds, determinism-verified),
best individual seed = 789 (PPL 136.07). Statistically tied with 3A (FP16+Flash, 136.822) but
Baseline is the strict numeric best, so that's what's submitted.

Architecture:
  vocab_size=50257, n_positions=256, n_embd=384, n_layer=8, n_head=6, n_inner=1536

Weight layout difference:
  Our model uses nn.Linear (weight shape: out x in)
  HF GPT2 uses Conv1D   (weight shape: in x out)  ← must TRANSPOSE
"""

import os
import sys
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.abspath(__file__))
CKPT_PATH  = os.environ.get("HF_CKPT_OVERRIDE") or os.path.join(ROOT, "seed_val", "seed_789", "best_model.pt")
OUTPUT_DIR = os.environ.get("HF_OUT_OVERRIDE") or os.path.join(ROOT, "hf_model")

# ── Config (must match config.py exactly) ─────────────────────────────────────
VOCAB_SIZE  = 50257
CTX_LEN     = 256
N_LAYERS    = 8
N_HEADS     = 6
EMBED_DIM   = 384
FFN_DIM     = 1536
DROPOUT     = 0.1


def load_our_weights(ckpt_path: str) -> dict:
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt.get("model_state", ckpt)
    print(f"  Keys in checkpoint: step={ckpt.get('step','?')}, epoch={ckpt.get('epoch','?')}")
    return state


def build_hf_model() -> GPT2LMHeadModel:
    cfg = GPT2Config(
        vocab_size          = VOCAB_SIZE,
        n_positions         = CTX_LEN,
        n_embd              = EMBED_DIM,
        n_layer             = N_LAYERS,
        n_head              = N_HEADS,
        n_inner             = FFN_DIM,
        activation_function = "gelu",       # exact GELU, not gelu_new (tanh approx)
        resid_pdrop         = DROPOUT,
        embd_pdrop          = DROPOUT,
        attn_pdrop          = DROPOUT,
        use_cache           = True,
    )
    model = GPT2LMHeadModel(cfg)
    return model


def copy_weights(src: dict, dst: GPT2LMHeadModel):
    """
    Map our TinyStoriesLLM weights → HF GPT2LMHeadModel.

    HF Conv1D stores weight as (in_features, out_features) — opposite of nn.Linear.
    All projection weights must be transposed.
    Our attention has bias=False; HF has bias → initialise those to zero.
    """
    hf = dst.state_dict()

    def t(tensor):
        """Transpose for Conv1D compatibility."""
        return tensor.T

    # Embeddings (nn.Embedding — no transpose needed)
    hf["transformer.wte.weight"] = src["token_emb.weight"]
    hf["transformer.wpe.weight"] = src["pos_emb.weight"]

    for i in range(N_LAYERS):
        p = f"blocks.{i}"
        h = f"transformer.h.{i}"

        # Layer norms (weight + bias)
        hf[f"{h}.ln_1.weight"] = src[f"{p}.ln1.weight"]
        hf[f"{h}.ln_1.bias"]   = src[f"{p}.ln1.bias"]
        hf[f"{h}.ln_2.weight"] = src[f"{p}.ln2.weight"]
        hf[f"{h}.ln_2.bias"]   = src[f"{p}.ln2.bias"]

        # Attention — QKV projection (bias=False in ours → zero in HF)
        hf[f"{h}.attn.c_attn.weight"] = t(src[f"{p}.attn.qkv_proj.weight"])
        hf[f"{h}.attn.c_attn.bias"]   = torch.zeros(3 * EMBED_DIM)

        # Attention — output projection (bias=False in ours → zero in HF)
        hf[f"{h}.attn.c_proj.weight"] = t(src[f"{p}.attn.out_proj.weight"])
        hf[f"{h}.attn.c_proj.bias"]   = torch.zeros(EMBED_DIM)

        # FFN — fc (has bias)
        hf[f"{h}.mlp.c_fc.weight"]   = t(src[f"{p}.ffn.net.0.weight"])
        hf[f"{h}.mlp.c_fc.bias"]     = src[f"{p}.ffn.net.0.bias"]

        # FFN — proj (has bias)
        hf[f"{h}.mlp.c_proj.weight"] = t(src[f"{p}.ffn.net.3.weight"])
        hf[f"{h}.mlp.c_proj.bias"]   = src[f"{p}.ffn.net.3.bias"]

    # Final layer norm
    hf["transformer.ln_f.weight"] = src["ln_final.weight"]
    hf["transformer.ln_f.bias"]   = src["ln_final.bias"]

    # LM head (weight-tied with wte in both models — copy explicitly)
    hf["lm_head.weight"] = src["lm_head.weight"]

    dst.load_state_dict(hf)
    print("  All weights copied successfully.")


def verify_model(model: GPT2LMHeadModel):
    """Quick sanity check — forward pass with dummy input."""
    model.eval()
    tokens = torch.randint(0, VOCAB_SIZE, (1, 16))
    with torch.no_grad():
        out = model(tokens)
    logits = out.logits
    assert logits.shape == (1, 16, VOCAB_SIZE), f"Bad shape: {logits.shape}"
    assert not torch.isnan(logits).any(), "NaNs in logits!"
    print(f"  Sanity check passed — logits shape: {logits.shape}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    src_weights = load_our_weights(CKPT_PATH)
    hf_model    = build_hf_model()

    print("Copying weights...")
    copy_weights(src_weights, hf_model)

    print("Verifying model...")
    verify_model(hf_model)

    print(f"Saving HF model to: {OUTPUT_DIR}")
    hf_model.save_pretrained(OUTPUT_DIR)

    print("Saving GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    # GPT2 has no pad token by default — required for GLUE fine-tuning (batched padding).
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(OUTPUT_DIR)
    hf_model.config.pad_token_id = tokenizer.pad_token_id
    hf_model.save_pretrained(OUTPUT_DIR)

    print(f"\nDone! Model saved to: {OUTPUT_DIR}")
    print("Next: upload to HuggingFace Hub with:")
    print(f"  huggingface-cli upload <your-username>/babylm-baseline-10ep {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
