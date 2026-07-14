"""
patch_seeds.py — One-time patcher for seed validation support.

Adds TRAINING_SEED + SEED_VAL_MODE env var support to all 15 training scripts.
Run once per dataset folder. Safe to re-run (skips already-patched scripts).

Usage:
    python patch_seeds.py --folder .                        # BabyLM (current folder)
    python patch_seeds.py --folder ../tinystories           # TinyStories
    python patch_seeds.py --folder ../wikitext              # WikiText
"""

import os
import sys
import argparse
import glob

PATCH_MARKER = "# <<SEED_VAL_PATCHED>>"

SEED_BLOCK = """\
# <<SEED_VAL_PATCHED>>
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
"""

CKPT_OVERRIDE = """\
if _sv_os.environ.get('SEED_VAL_MODE'):
    CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seed_val', f'seed_{_sv_seed}')
"""


def find_scripts(folder):
    scripts = []
    root_train = os.path.join(folder, "train.py")
    if os.path.exists(root_train):
        scripts.append(root_train)
    pattern = os.path.join(folder, "experiments", "**", "train*.py")
    scripts += glob.glob(pattern, recursive=True)
    return scripts


def patch_script(path):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    if PATCH_MARKER in content:
        print(f"  SKIP (already patched): {os.path.basename(path)}")
        return False

    # Find CKPT_DIR line
    lines = content.split("\n")
    ckpt_line_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("CKPT_DIR") and "'checkpoints'" in stripped:
            ckpt_line_idx = i
            break

    if ckpt_line_idx is None:
        print(f"  WARN (no CKPT_DIR found): {os.path.basename(path)}")
        return False

    # Insert seed block BEFORE CKPT_DIR line
    lines.insert(ckpt_line_idx, SEED_BLOCK.rstrip())

    # After inserting, CKPT_DIR is now at ckpt_line_idx + 1
    # Insert override AFTER the CKPT_DIR line
    ckpt_line_idx += 1
    lines.insert(ckpt_line_idx + 1, CKPT_OVERRIDE.rstrip())

    new_content = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_content)

    print(f"  PATCHED: {os.path.basename(path)}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=".", help="Dataset folder to patch")
    args = parser.parse_args()

    folder = os.path.abspath(args.folder)
    print(f"\nPatching scripts in: {folder}")
    print("=" * 50)

    scripts = find_scripts(folder)
    if not scripts:
        print("No training scripts found!")
        sys.exit(1)

    patched = 0
    skipped = 0
    for script in sorted(scripts):
        result = patch_script(script)
        if result:
            patched += 1
        else:
            skipped += 1

    print("=" * 50)
    print(f"Done. Patched: {patched} | Skipped (already done): {skipped}")
    print(f"Total scripts: {len(scripts)}")


if __name__ == "__main__":
    main()
