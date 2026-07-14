"""
patch_determinism.py — One-time patcher to make GPU training reproducible.

Adds cudnn.deterministic / use_deterministic_algorithms + CUBLAS_WORKSPACE_CONFIG
to all 15 training scripts (must run AFTER patch_seeds.py, since it anchors on
the <<SEED_VAL_PATCHED>> marker).

Usage:
    python patch_determinism.py --folder .
"""

import os
import sys
import argparse
import glob

MARKER = "# <<DETERMINISM_PATCHED>>"
ANCHOR = "# <<SEED_VAL_PATCHED>>"

BLOCK = """\
# <<DETERMINISM_PATCHED>>
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception:
    pass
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

    if MARKER in content:
        print(f"  SKIP (already patched): {os.path.basename(path)}")
        return False

    if ANCHOR not in content:
        print(f"  WARN (no seed patch found, run patch_seeds.py first): {os.path.basename(path)}")
        return False

    lines = content.split("\n")
    anchor_idx = None
    for i, line in enumerate(lines):
        if line.strip() == ANCHOR:
            anchor_idx = i
            break

    # Insert right after the anchor line (before _sv_seed = ...)
    insert_at = anchor_idx + 1
    for line in reversed(BLOCK.rstrip().split("\n")):
        lines.insert(insert_at, line)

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
    print(f"\nPatching determinism in: {folder}")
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
    print(f"Done. Patched: {patched} | Skipped: {skipped}")
    print(f"Total scripts: {len(scripts)}")


if __name__ == "__main__":
    main()
