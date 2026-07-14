
# ============================================================
#  BabyLM LLM — Training (Experiment 2A: FP16 AMP Only)
#  AMP added, everything else same as FP32 baseline
#  Changes vs baseline: GradScaler + autocast in training loop
# ============================================================

import os
import sys
import glob
import time
import math
from datasets import load_dataset
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from config import config
from model import TinyStoriesLLM
from dataset import prepare_data, get_dataloaders

sys.stdout.reconfigure(line_buffering=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}", flush=True)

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


# ------------------------------------------------------------
#  Validation — loss + perplexity
# ------------------------------------------------------------
@torch.no_grad()
def evaluate(model, val_loader, steps=50):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(val_loader):
        if i >= steps:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    avg = sum(losses) / len(losses)
    return avg, math.exp(avg)


# ------------------------------------------------------------
#  Checkpoint helpers
# ------------------------------------------------------------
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
    # Fallback to best_model.pt
    bm = os.path.join(CKPT_DIR, "best_model.pt")
    if os.path.exists(bm):
        ckpt = torch.load(bm, map_location="cpu", weights_only=True)
        step = ckpt.get("step", 0)
        return bm, step
    return None, 0


def save_checkpoint(path, model, optimizer, scheduler, step, epoch, best_val):
    torch.save({
        'step':             step,
        'epoch':            epoch,
        'model_state':      model.state_dict(),
        'optimizer_state':  optimizer.state_dict(),
        'scheduler_state':  scheduler.state_dict(),
        'best_val':         best_val,
        'config': {
            'vocab_size': config.vocab_size,
            'embed_dim':  config.embed_dim,
            'n_layers':   config.n_layers,
            'n_heads':    config.n_heads,
        }
    }, path)


def cleanup_old_checkpoints(ckpt_dir, keep=2):
    files = sorted(
        glob.glob(os.path.join(ckpt_dir, "checkpoint_*.pt")),
        key=lambda f: int(os.path.basename(f).replace("checkpoint_", "").replace(".pt", ""))
    )
    for f in files[:-keep]:
        os.remove(f)


# ------------------------------------------------------------
#  Training
# ------------------------------------------------------------
def train():
    prepare_data()
    train_loader, val_loader = get_dataloaders()

    model     = TinyStoriesLLM().to(device)
    scaler    = torch.amp.GradScaler('cuda')
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=0.1,
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.max_epochs * len(train_loader),
        eta_min=3e-5,
    )

    os.makedirs(CKPT_DIR, exist_ok=True)

    # Resume
    resume_path, start_step = find_latest_checkpoint()
    best_val    = float('inf')
    start_epoch = 0

    if resume_path:
        print(f"\n  Checkpoint mila: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        try:
            model.load_state_dict(ckpt['model_state'])
            if 'optimizer_state' in ckpt:
                optimizer.load_state_dict(ckpt['optimizer_state'])
            if 'scheduler_state' in ckpt:
                scheduler.load_state_dict(ckpt['scheduler_state'])
            best_val    = ckpt.get('best_val', float('inf'))
            start_epoch = ckpt.get('epoch', 0)
            print(f"  Resume: Step {start_step}, Epoch {start_epoch + 1}", flush=True)
        except Exception as e:
            print(f"  Checkpoint load failed ({e}) — fresh start.", flush=True)
            resume_path, start_step, start_epoch = None, 0, 0
    else:
        print("  Fresh training!", flush=True)

    log_mode = "a" if resume_path else "w"
    log = open(LOG_FILE, log_mode)
    if not resume_path:
        log.write("step,train_loss,val_loss,perplexity,lr,tok_s,elapsed_s\n")

    steps_log_mode = "a" if resume_path else "w"
    steps_log = open(STEPS_LOG, steps_log_mode)
    if not resume_path:
        steps_log.write("step,loss,lr,tok_s,elapsed_s\n")

    total_steps = config.max_epochs * len(train_loader)
    print(f"\n{'='*55}")
    print(f"  TRAINING START")
    print(f"  Model: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params | FP16 AMP")
    print(f"  Steps/epoch: {len(train_loader):,} | Total: {total_steps:,}")
    print(f"{'='*55}\n", flush=True)

    step       = start_step
    start_time = time.time()

    for epoch in range(start_epoch, config.max_epochs):
        print(f"Epoch {epoch+1}/{config.max_epochs}", flush=True)

        for batch_idx, (x, y) in enumerate(train_loader):
            step += 1
            if step <= start_step:
                continue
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

            if step % 20 == 0:
                elapsed = time.time() - start_time
                lr_now  = scheduler.get_last_lr()[0]
                tok_s   = ((step - start_step) * config.batch_size * config.context_len) / max(elapsed, 1)
                print(f"  Step {step:5d} | Loss: {loss.item():.4f} | "
                      f"LR: {lr_now:.2e} | Tok/s: {tok_s:,.0f} | {elapsed:.0f}s", flush=True)

            # Write every step to detailed log
            elapsed = time.time() - start_time
            tok_s = ((step - start_step) * config.batch_size * config.context_len) / max(elapsed, 1)
            steps_log.write(f"{step},{loss.item():.4f},{scheduler.get_last_lr()[0]:.2e},{tok_s:.0f},{elapsed:.0f}\n")
            steps_log.flush()

            if step % config.eval_interval == 0:
                val_loss, ppl = evaluate(model, val_loader)
                elapsed = time.time() - start_time
                lr_now  = scheduler.get_last_lr()[0]
                print(f"\n  >>> Val Loss: {val_loss:.4f} | PPL: {ppl:.2f} (Step {step}) <<<\n", flush=True)
                tok_s = (step * config.batch_size * config.context_len) / max(elapsed, 1)
                log.write(f"{step},{loss.item():.4f},{val_loss:.4f},{ppl:.2f},{lr_now:.2e},{tok_s:.0f},{elapsed:.0f}\n")
                log.flush()

                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(os.path.join(CKPT_DIR, "best_model.pt"),
                                    model, optimizer, scheduler, step, epoch, best_val)
                    print(f"  Best model saved! Val Loss: {val_loss:.4f} | PPL: {ppl:.2f}", flush=True)

                if step >= total_steps:
                    break

            if step % config.save_interval == 0:
                save_checkpoint(os.path.join(CKPT_DIR, f"checkpoint_{step}.pt"),
                                model, optimizer, scheduler, step, epoch, best_val)
                cleanup_old_checkpoints(CKPT_DIR, keep=2)

        # Epoch end checkpoint
        save_checkpoint(os.path.join(CKPT_DIR, f"checkpoint_{step}.pt"),
                        model, optimizer, scheduler, step, epoch + 1, best_val)
        cleanup_old_checkpoints(CKPT_DIR, keep=2)

    steps_log.close()
    log.close()
    elapsed = (time.time() - start_time) / 3600
    print(f"\nTraining complete! {elapsed:.2f} hours")
    print(f"Best val loss: {best_val:.4f} | PPL: {math.exp(best_val):.2f}", flush=True)


if __name__ == "__main__":
    train()
