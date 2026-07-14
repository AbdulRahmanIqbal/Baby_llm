
# ============================================================
#  TinyStories LLM — Dataset
#  Full GPT-2 vocab (50,257) | Stride = context_len (non-overlapping)
# ============================================================

import os
import torch
import tiktoken
import numpy as np
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tqdm import tqdm
from config import config


def get_tokenizer():
    return tiktoken.get_encoding("gpt2")


def prepare_data():
    os.makedirs(config.data_dir, exist_ok=True)
    train_path = os.path.join(config.data_dir, "train.bin")
    val_path   = os.path.join(config.data_dir, "val.bin")

    # Check if existing data is sufficient
    if os.path.exists(train_path) and os.path.exists(val_path):
        existing = np.fromfile(train_path, dtype=np.uint32)
        needed   = int(config.max_tokens * 0.9)
        if len(existing) >= needed:
            print("Data already prepared!")
            return
        print(f"Existing data ({len(existing)/1e6:.1f}M tokens) is less than needed. Re-preparing...")

    print(f"Downloading & tokenizing TinyStories...")
    print(f"Target: {config.max_tokens/1e6:.0f}M tokens | Full GPT-2 vocab")

    enc        = get_tokenizer()
    ds         = load_dataset("roneneldan/TinyStories", split="train")
    all_tokens = []

    for story in tqdm(ds, desc="Tokenizing"):
        text   = story["text"] + "<|endoftext|>"
        tokens = enc.encode_ordinary(text)
        all_tokens.extend(tokens)
        if len(all_tokens) >= config.max_tokens:
            break

    all_tokens = np.array(all_tokens[:config.max_tokens], dtype=np.uint32)
    split      = int(len(all_tokens) * 0.9)

    all_tokens[:split].tofile(train_path)
    all_tokens[split:].tofile(val_path)

    print(f"Train: {split/1e6:.1f}M tokens | Val: {(len(all_tokens)-split)/1e6:.1f}M tokens")


class StoryDataset(Dataset):
    def __init__(self, split="train"):
        path = os.path.join(config.data_dir, f"{split}.bin")
        data = np.fromfile(path, dtype=np.uint32)

        # Use only max_tokens (file may have more from previous run)
        if split == "train":
            limit = int(config.max_tokens * 0.9)
        else:
            limit = int(config.max_tokens * 0.1)
        data = data[:min(len(data), limit)]

        self.data   = torch.from_numpy(data.astype(np.int64))
        self.ctx    = config.context_len
        self.stride = config.context_len   # Non-overlapping windows

    def __len__(self):
        return (len(self.data) - self.ctx - 1) // self.stride

    def __getitem__(self, idx):
        start = idx * self.stride
        chunk = self.data[start : start + self.ctx + 1]
        return chunk[:-1], chunk[1:]


def get_dataloaders():
    train_ds = StoryDataset("train")
    val_ds   = StoryDataset("val")

    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train batches: {len(train_loader):,} | Val batches: {len(val_loader):,}")
    return train_loader, val_loader
