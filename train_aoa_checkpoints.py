
# ============================================================
#  BabyLM LLM — AoA Checkpoint Training
#  Retrains the winning Baseline (FP32) config, saving 19
#  permanent checkpoints at the official BabyLM word-count
#  milestones (chck_1M..chck_9M, chck_10M..chck_100M) needed by
#  the babylm-eval AoA_word benchmark (Chang & Bergen, 2022).
#  Identical hyperparameters/seed handling to train.py — only
#  addition is the milestone checkpoint saving. Run once per
#  seed (all 5 seeds looped sequentially below).
#
#  NOTE: import order below intentionally mirrors train.py's
#  exact order (datasets -> torch -> config/model/dataset at
#  module level, before determinism flags / manual_seed). A
#  version that imported config/model/dataset lazily inside
#  the per-seed function (after torch.manual_seed) segfaulted
#  (exit 139) reproducibly on the first real training step —
#  isolated via a series of standalone repros; this exact
#  ordering is the confirmed-working one.
# ============================================================

import os
import sys
import time
import math
import json
from datasets import load_dataset  # noqa: F401 (import order matters, see note above)
import torch
from config import config
from model import TinyStoriesLLM
from dataset import prepare_data, get_dataloaders

sys.stdout.reconfigure(line_buffering=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}", flush=True)

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception:
    pass

SEEDS = [42, 123, 456, 789, 2024]
ROOT = os.path.dirname(os.path.abspath(__file__))
AOA_DIR = os.path.join(ROOT, 'aoa_checkpoints')

# Official BabyLM strict-small AoA checkpoint schema (evaluation_pipeline.AoA_word.eval_util.StepConfig)
MILESTONE_WORDS_M = list(range(1, 10)) + [i * 10 for i in range(1, 11)]  # 1..9, 10..100
TOTAL_WORDS = 100_000_000  # 10 epochs x 10M words/epoch, matches track max


def save_checkpoint(path, model, step, epoch):
    torch.save({
        'step':  step,
        'epoch': epoch,
        'model_state': model.state_dict(),
        'config': {
            'vocab_size': config.vocab_size,
            'embed_dim':  config.embed_dim,
            'n_layers':   config.n_layers,
            'n_heads':    config.n_heads,
        }
    }, path)


def run_seed(seed):
    seed_dir = os.path.join(AOA_DIR, f'seed_{seed}')
    manifest_path = os.path.join(seed_dir, 'manifest.json')
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        if manifest.get('complete'):
            print(f"\n=== Seed {seed}: already complete, skipping ===", flush=True)
            return

    os.makedirs(seed_dir, exist_ok=True)

    torch.manual_seed(seed)
    try:
        import numpy as np; np.random.seed(seed)
    except Exception:
        pass
    try:
        import random; random.seed(seed)
    except Exception:
        pass

    prepare_data()
    train_loader, val_loader = get_dataloaders()

    total_steps = config.max_epochs * len(train_loader)
    milestone_steps = {}
    for w in MILESTONE_WORDS_M:
        step = round((w * 1_000_000 / TOTAL_WORDS) * total_steps)
        step = max(1, min(step, total_steps))
        milestone_steps[step] = f"chck_{w}M"
    print(f"Seed {seed}: total_steps={total_steps}, milestones={sorted(milestone_steps.items())}", flush=True)

    model = TinyStoriesLLM().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate,
        weight_decay=0.1, betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=3e-5,
    )

    print(f"\n{'='*55}\n  AoA CHECKPOINT RUN — seed {seed}\n"
          f"  Total steps: {total_steps:,} | Milestones: {len(milestone_steps)}\n{'='*55}\n", flush=True)

    step = 0
    saved = []
    start_time = time.time()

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

            if step % 200 == 0:
                elapsed = time.time() - start_time
                print(f"  Step {step:5d}/{total_steps} | Loss: {loss.item():.4f} | {elapsed:.0f}s", flush=True)

            if step in milestone_steps:
                name = milestone_steps[step]
                ckpt_path = os.path.join(seed_dir, f"{name}.pt")
                save_checkpoint(ckpt_path, model, step, epoch)
                saved.append(name)
                print(f"  >>> Saved milestone {name} at step {step} <<<", flush=True)

    elapsed = (time.time() - start_time) / 3600
    print(f"\nSeed {seed} complete! {elapsed:.2f} hours. Saved: {saved}", flush=True)

    with open(manifest_path, 'w') as f:
        json.dump({
            'seed': seed, 'total_steps': total_steps,
            'milestones_expected': [milestone_steps[s] for s in sorted(milestone_steps)],
            'milestones_saved': saved,
            'complete': len(saved) == len(milestone_steps),
            'hours': round(elapsed, 3),
        }, f, indent=2)


if __name__ == "__main__":
    os.makedirs(AOA_DIR, exist_ok=True)
    for seed in SEEDS:
        run_seed(seed)
    print("\nAll seeds complete.", flush=True)
