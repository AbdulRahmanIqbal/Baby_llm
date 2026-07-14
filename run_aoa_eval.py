
# ============================================================
#  AoA (Age of Acquisition) evaluation, run locally.
#
#  Reuses the official babylm-eval harness's own surprisal
#  computation (evaluation_pipeline.AoA_word.evaluation_functions
#  .StepSurprisalExtractor.compute_surprisal_causal) and scoring
#  (evaluation_pipeline.utils.AoAEvaluator, Chang & Bergen 2022
#  methodology) rather than reimplementing the math, for fidelity
#  to the official benchmark. The only thing we do NOT reuse is
#  run.py's HF-Hub-revision-based checkpoint loading, since our
#  19x5 checkpoints are local .pt files, not Hub revisions — we
#  build each HF GPT2LMHeadModel in-memory directly from the raw
#  checkpoint (convert_to_hf.py's weight-copy logic) instead.
# ============================================================

import os
import sys
import json
import time
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL_ROOT = os.path.join(ROOT, 'eval', 'strict')
sys.path.insert(0, EVAL_ROOT)

from evaluation_pipeline.AoA_word.eval_util import load_eval           # noqa: E402
from evaluation_pipeline.AoA_word.evaluation_functions import StepSurprisalExtractor  # noqa: E402
from evaluation_pipeline.utils import AoAEvaluator                     # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}", flush=True)

SEEDS = [42, 123, 456, 789, 2024]
MILESTONE_WORDS_M = list(range(1, 10)) + [i * 10 for i in range(1, 11)]  # chck_1M..chck_9M, chck_10M..chck_100M
AOA_CKPT_DIR = os.path.join(ROOT, 'aoa_checkpoints')
WORD_PATH = os.path.join(EVAL_ROOT, 'evaluation_data', 'full_eval', 'aoa', 'cdi_childes.json')
CDI_HUMAN_PATH = os.path.join(EVAL_ROOT, 'evaluation_data', 'full_eval', 'aoa', 'cdi_human.csv')
OUT_DIR = os.path.join(ROOT, 'aoa_results')

VOCAB_SIZE, CTX_LEN, N_LAYERS, N_HEADS, EMBED_DIM, FFN_DIM, DROPOUT = 50257, 256, 8, 6, 384, 1536, 0.1


def build_hf_model_from_ckpt(ckpt_path: str) -> GPT2LMHeadModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    src = ckpt.get("model_state", ckpt)

    cfg = GPT2Config(
        vocab_size=VOCAB_SIZE, n_positions=CTX_LEN, n_embd=EMBED_DIM,
        n_layer=N_LAYERS, n_head=N_HEADS, n_inner=FFN_DIM,
        activation_function="gelu", resid_pdrop=DROPOUT, embd_pdrop=DROPOUT,
        attn_pdrop=DROPOUT, use_cache=True,
    )
    model = GPT2LMHeadModel(cfg)
    hf = model.state_dict()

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

    model.load_state_dict(hf)
    model.eval()
    return model.to(device)


def run_seed(seed, extractor, tokenizer, processor, target_words, contexts):
    seed_dir = os.path.join(AOA_CKPT_DIR, f'seed_{seed}')
    out_path = os.path.join(OUT_DIR, f'seed_{seed}_surprisal.json')
    if os.path.exists(out_path):
        print(f"Seed {seed}: surprisal.json already exists, skipping extraction", flush=True)
        with open(out_path) as f:
            return json.load(f)

    results = []
    t0 = time.time()
    for w_m in MILESTONE_WORDS_M:
        step_name = f"chck_{w_m}M"
        word_count = w_m * 1_000_000
        ckpt_path = os.path.join(seed_dir, f"{step_name}.pt")
        model = build_hf_model_from_ckpt(ckpt_path)

        for word_contexts, target_word in zip(contexts, target_words):
            for context_idx, context in enumerate(word_contexts):
                surprisal = extractor.compute_surprisal(
                    model, processor, tokenizer, context, target_word, use_bos_only=False
                )
                results.append({
                    "step": step_name,
                    "word_count": word_count,
                    "target_word": target_word,
                    "context_id": context_idx,
                    "context": context,
                    "surprisal": surprisal,
                })
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"  seed {seed} {step_name} done ({time.time()-t0:.0f}s elapsed)", flush=True)

    data = {
        "metadata": {"model_name": f"seed_{seed}", "use_bos_only": False,
                      "total_steps": len(MILESTONE_WORDS_M), "completed_steps": len(MILESTONE_WORDS_M)},
        "results": results,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(data, f)
    print(f"Seed {seed}: surprisal extraction complete, {len(results)} entries, {(time.time()-t0)/60:.1f} min", flush=True)
    return data


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading CDI target words/contexts...", flush=True)
    target_words, contexts = load_eval(WORD_PATH, min_context=0, debug=False)
    print(f"Loaded {len(target_words)} words, {sum(len(c) for c in contexts)} (word,context) pairs", flush=True)

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    processor = tokenizer

    class DummyConfig:
        steps = []
        word_counts = []
    extractor = StepSurprisalExtractor(config=DummyConfig(), model_name="local", backend="causal", device=device)

    evaluator = AoAEvaluator(CDI_HUMAN_PATH)

    per_seed_scores = {}
    for seed in SEEDS:
        data = run_seed(seed, extractor, tokenizer, processor, target_words, contexts)
        fitness = evaluator.compute_curve_fitness(data, tokenizer)
        per_seed_scores[seed] = fitness
        print(f"Seed {seed} AoA correlation: {fitness}", flush=True)

    with open(os.path.join(OUT_DIR, 'aoa_summary.json'), 'w') as f:
        json.dump(per_seed_scores, f, indent=2)

    print("\n=== FINAL AoA SCORES (all seeds) ===")
    for seed, fitness in per_seed_scores.items():
        print(seed, fitness)


if __name__ == "__main__":
    main()
