
# ============================================================
#  TinyStories LLM — Dataset
#  Full GPT-2 vocab (50,257) | Stride = context_len (non-overlapping)
# ============================================================

import os
from datasets import load_dataset
import torch
import tiktoken
import numpy as np
from torch.utils.data import Dataset, DataLoader, Sampler

from tqdm import tqdm
from config import config


def get_tokenizer():
    return tiktoken.get_encoding("gpt2")


def prepare_data():
    os.makedirs(config.data_dir, exist_ok=True)
    train_path = os.path.join(config.data_dir, "train.bin")
    val_path   = os.path.join(config.data_dir, "val.bin")

    if os.path.exists(train_path) and os.path.exists(val_path):
        existing = np.fromfile(train_path, dtype=np.uint32)
        needed   = int(config.max_tokens * 0.9)
        if len(existing) >= needed:
            print("BabyLM 2026 data already prepared!")
            return
        print(f"Existing data ({len(existing)/1e6:.1f}M tokens) insufficient — re-preparing...")

    print(f"Downloading BabyLM 2026 Strict-Small...")
    print(f"Target: {config.max_tokens/1e6:.0f}M tokens | GPT-2 BPE vocab")

    enc        = get_tokenizer()
    eot        = enc._special_tokens.get("<|endoftext|>", 50256)
    ds         = load_dataset(
                     "BabyLM-community/BabyLM-2026-Strict-Small",
                     split="train",
                 )

    print(f"Total docs: {len(ds):,}")

    all_tokens = []
    for item in tqdm(ds, desc="Tokenizing"):
        text = item["text"].strip() if isinstance(item["text"], str) else ""
        if not text:
            continue
        tokens = enc.encode_ordinary(text)
        tokens.append(eot)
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


class DynamicBatchSampler(Sampler):
    """Bucket sampler: sorts windows by unique token count, batches within buckets.
    Similar-complexity windows land in the same batch → more coherent gradients.
    """
    def __init__(self, sorted_indices, batch_size, n_buckets=10):
        self.batch_size = batch_size
        n           = len(sorted_indices)
        bucket_size = n // n_buckets
        self.buckets = [sorted_indices[i * bucket_size:(i + 1) * bucket_size]
                        for i in range(n_buckets)]
        if n % n_buckets:
            self.buckets[-1].extend(sorted_indices[n_buckets * bucket_size:])

    def __iter__(self):
        all_indices = []
        for bucket in self.buckets:
            shuffled = bucket[:]
            np.random.shuffle(shuffled)
            all_indices.extend(shuffled)
        for i in range(0, len(all_indices) - self.batch_size + 1, self.batch_size):
            yield all_indices[i:i + self.batch_size]

    def __len__(self):
        return sum(len(b) for b in self.buckets) // self.batch_size


def get_dynamic_dataloaders():
    train_ds = StoryDataset("train")
    val_ds   = StoryDataset("val")
    n        = len(train_ds)

    # Unique token count per window — vectorised (faster than np.unique loop)
    arr        = train_ds.data[:n * train_ds.stride].numpy().reshape(n, train_ds.stride)
    sorted_arr = np.sort(arr, axis=1)
    uniq_cnts  = 1 + (np.diff(sorted_arr, axis=1) != 0).sum(axis=1)
    sorted_idx = np.argsort(uniq_cnts).tolist()

    sampler      = DynamicBatchSampler(sorted_idx, config.batch_size)
    train_loader = DataLoader(train_ds, batch_sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=config.batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    print(f"Dynamic batches: {len(train_loader):,} | Val batches: {len(val_loader):,}")
    return train_loader, val_loader


