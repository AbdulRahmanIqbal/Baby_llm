
# ============================================================
#  BabyLM LLM — Baseline Configuration (Phase 1)
#  Target: ~33.6M params (matches TinyStories-33M for fair comparison)
#  Precision: FP32 (no optimizations — this is the reference point)
# ============================================================

class ModelConfig:
    # --- Architecture (GPT-2 style) ---
    vocab_size    = 50257   # Full GPT-2 vocab — proper generation
    context_len   = 256     # Max sequence length
    n_layers      = 8       # Transformer decoder blocks
    n_heads       = 6       # head_dim = 64 (384/6)
    embed_dim     = 384     # Reduced to keep total params ~33M
    ffn_dim       = 1536    # 4 × embed_dim (standard)
    dropout       = 0.1

    # --- Training (FP32 Baseline — no tricks) ---
    batch_size    = 32
    learning_rate = 3e-4
    max_epochs    = 10
    eval_interval = 500     # Steps
    save_interval = 1000
    grad_clip     = 1.0

    # --- Data ---
    max_tokens    = 10_000_000  # 10M tokens (enough to converge without overfitting)
    data_dir      = "data"
    checkpoint_dir= "checkpoints"
    log_file      = "checkpoints/training_log.txt"

    # --- Generation ---
    max_gen_tokens= 200
    temperature   = 0.8
    top_k         = 50


config = ModelConfig()
