"""
upload_leaderboard_repo.py — Create the public HF Hub repo and push:
  - hf_model/ (final checkpoint, seed 789) -> "main" branch
  - hf_checkpoints_leaderboard/chck_{N}M/ (19 milestones) -> branches chck_1M..chck_100M

Required for babylm-eval's eval_zero_shot_fast_all_revisions.sh / eval_aoa.sh,
which load each milestone via from_pretrained(repo_id, revision=chck_NM).
"""

import os
from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ID = "AbdulRahmanIqbal/babylm-baseline-10ep"

MILESTONES = [f"{i}M" for i in range(1, 10)] + [f"{i*10}M" for i in range(1, 11)]

api = HfApi()

print(f"Creating repo {REPO_ID} (public, exist_ok=True)...")
api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)

print("Uploading final model (hf_model/) to 'main' branch...")
api.upload_folder(
    repo_id=REPO_ID,
    folder_path=os.path.join(ROOT, "hf_model"),
    revision="main",
    commit_message="Upload final model (Baseline, seed 789, 10 epochs)",
)
print("  done: main")

for milestone in MILESTONES:
    branch = f"chck_{milestone}"
    folder = os.path.join(ROOT, "hf_checkpoints_leaderboard", f"chck_{milestone}")
    print(f"Creating branch {branch}...")
    api.create_branch(repo_id=REPO_ID, branch=branch, revision="main", exist_ok=True)
    print(f"Uploading {branch}...")
    api.upload_folder(
        repo_id=REPO_ID,
        folder_path=folder,
        revision=branch,
        commit_message=f"Add checkpoint {branch} (word-count milestone)",
    )
    print(f"  done: {branch}")

print("\nAll uploads complete.")
print(f"Repo: https://huggingface.co/{REPO_ID}")
