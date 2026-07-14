"""
prepare_leaderboard_checkpoints.py — Convert all 19 official word-count-milestone
checkpoints (seed 789, winning Baseline config) to HF format, staged locally under
hf_checkpoints_leaderboard/chck_{N}M/, ready to be pushed as HF Hub branches.

Reuses convert_to_hf.py's exact weight-copy logic (same architecture, only the
checkpoint weights differ per milestone). Tokenizer/config are identical across
all checkpoints, so they're written once per folder but computed cheaply.
"""

import os
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT, "aoa_checkpoints", "seed_789")
STAGE_DIR = os.path.join(ROOT, "hf_checkpoints_leaderboard")

VOCAB_SIZE, CTX_LEN, N_LAYERS, N_HEADS, EMBED_DIM, FFN_DIM, DROPOUT = 50257, 256, 8, 6, 384, 1536, 0.1

MILESTONES = [f"{i}M" for i in range(1, 10)] + [f"{i*10}M" for i in range(1, 11)]


def build_hf_model() -> GPT2LMHeadModel:
    cfg = GPT2Config(
        vocab_size=VOCAB_SIZE, n_positions=CTX_LEN, n_embd=EMBED_DIM,
        n_layer=N_LAYERS, n_head=N_HEADS, n_inner=FFN_DIM,
        activation_function="gelu", resid_pdrop=DROPOUT, embd_pdrop=DROPOUT,
        attn_pdrop=DROPOUT, use_cache=True,
    )
    return GPT2LMHeadModel(cfg)


def copy_weights(src: dict, dst: GPT2LMHeadModel):
    hf = dst.state_dict()

    def t(x):
        return x.T

    hf["transformer.wte.weight"] = src["token_emb.weight"]
    hf["transformer.wpe.weight"] = src["pos_emb.weight"]
    for i in range(N_LAYERS):
        p, h = f"blocks.{i}", f"transformer.h.{i}"
        hf[f"{h}.ln_1.weight"] = src[f"{p}.ln1.weight"]
        hf[f"{h}.ln_1.bias"] = src[f"{p}.ln1.bias"]
        hf[f"{h}.ln_2.weight"] = src[f"{p}.ln2.weight"]
        hf[f"{h}.ln_2.bias"] = src[f"{p}.ln2.bias"]
        hf[f"{h}.attn.c_attn.weight"] = t(src[f"{p}.attn.qkv_proj.weight"])
        hf[f"{h}.attn.c_attn.bias"] = torch.zeros(3 * EMBED_DIM)
        hf[f"{h}.attn.c_proj.weight"] = t(src[f"{p}.attn.out_proj.weight"])
        hf[f"{h}.attn.c_proj.bias"] = torch.zeros(EMBED_DIM)
        hf[f"{h}.mlp.c_fc.weight"] = t(src[f"{p}.ffn.net.0.weight"])
        hf[f"{h}.mlp.c_fc.bias"] = src[f"{p}.ffn.net.0.bias"]
        hf[f"{h}.mlp.c_proj.weight"] = t(src[f"{p}.ffn.net.3.weight"])
        hf[f"{h}.mlp.c_proj.bias"] = src[f"{p}.ffn.net.3.bias"]
    hf["transformer.ln_f.weight"] = src["ln_final.weight"]
    hf["transformer.ln_f.bias"] = src["ln_final.bias"]
    hf["lm_head.weight"] = src["lm_head.weight"]
    dst.load_state_dict(hf)


def verify_model(model: GPT2LMHeadModel):
    model.eval()
    tokens = torch.randint(0, VOCAB_SIZE, (1, 16))
    with torch.no_grad():
        out = model(tokens)
    logits = out.logits
    assert logits.shape == (1, 16, VOCAB_SIZE), f"Bad shape: {logits.shape}"
    assert not torch.isnan(logits).any(), "NaNs in logits!"


def convert_one(milestone: str, tokenizer: GPT2Tokenizer):
    ckpt_path = os.path.join(CKPT_DIR, f"chck_{milestone}.pt")
    out_dir = os.path.join(STAGE_DIR, f"chck_{milestone}")
    os.makedirs(out_dir, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    src = ckpt.get("model_state", ckpt)

    model = build_hf_model()
    copy_weights(src, model)
    verify_model(model)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.save_pretrained(out_dir)
    print(f"  chck_{milestone}: converted -> {out_dir}")


def main():
    os.makedirs(STAGE_DIR, exist_ok=True)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    for milestone in MILESTONES:
        convert_one(milestone, tokenizer)

    print(f"\nAll {len(MILESTONES)} checkpoints converted under {STAGE_DIR}/")


if __name__ == "__main__":
    main()
