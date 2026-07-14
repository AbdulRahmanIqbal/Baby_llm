
# ============================================================
#  BabyLM LLM — Text Generation (v2)
#  Supports: single, batch, streaming
# ============================================================

import torch
import tiktoken
import os
from config import config
from model import TinyStoriesLLM

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(checkpoint_path=None):
    model = TinyStoriesLLM().to(device)
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.checkpoint_dir, "best_model.pt")
    if not os.path.exists(checkpoint_path):
        print("No checkpoint found — train first: python train.py")
        return None
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    val_loss = ckpt.get('val_loss', ckpt.get('best_val', float('nan')))
    step     = ckpt.get('step', '?')
    print(f"Model loaded! Step: {step} | Val Loss: {val_loss:.4f}")
    return model


def encode_prompt(enc, prompt):
    tokens = enc.encode_ordinary(prompt)
    if not tokens:
        return None
    return torch.tensor([tokens], dtype=torch.long, device=device)


# ------------------------------------------------------------
#  Generate a single story
# ------------------------------------------------------------
@torch.no_grad()
def generate_story(prompt="Once upon a time", max_tokens=200, temperature=0.8, top_k=50):
    enc   = tiktoken.get_encoding("gpt2")
    model = load_model()
    if model is None:
        return

    x = encode_prompt(enc, prompt)
    if x is None:
        print("Prompt could not be encoded — try a different prompt.")
        return

    output = model.generate(x, max_new=max_tokens, temperature=temperature, top_k=top_k)
    text   = enc.decode(output[0].tolist())
    print(f"\nPrompt: '{prompt}'\n{'-'*50}\n{text}\n{'-'*50}")
    return text


# ------------------------------------------------------------
#  Batch generation — multiple prompts
# ------------------------------------------------------------
@torch.no_grad()
def generate_batch(prompts: list[str], max_tokens=200, temperature=0.8, top_k=50):
    """Generate stories for multiple prompts sequentially."""
    enc   = tiktoken.get_encoding("gpt2")
    model = load_model()
    if model is None:
        return []

    model.eval()
    results = []

    print(f"\nGenerating {len(prompts)} prompts in batch...\n")

    for i, prompt in enumerate(prompts):
        x = encode_prompt(enc, prompt)
        if x is None:
            print(f"[{i+1}] '{prompt}' — could not be encoded, skipping.")
            results.append(None)
            continue

        output = model.generate(x, max_new=max_tokens, temperature=temperature, top_k=top_k)
        text   = enc.decode(output[0].tolist())
        print(f"[{i+1}] Prompt: '{prompt}'")
        print("-" * 50)
        print(text)
        print("-" * 50 + "\n")
        results.append(text)

    return results


# ------------------------------------------------------------
#  Interactive REPL
# ------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 50)
    print("  BabyLM LLM v2 — Text Generator")
    print("=" * 50)

    enc   = tiktoken.get_encoding("gpt2")
    model = load_model()
    if model is None:
        exit()

    print("\nCommands:")
    print("  - Type any prompt to generate a story")
    print("  - 'temp 0.5'   — change temperature")
    print("  - 'batch'      — generate multiple prompts")
    print("  - 'quit'       — exit")
    print()

    temperature = config.temperature
    top_k       = config.top_k

    while True:
        prompt = input("Prompt > ").strip()

        if not prompt or prompt.lower() == 'quit':
            if not prompt:
                prompt = "Once upon a time"
            else:
                print("Goodbye!")
                break

        if prompt.startswith('temp '):
            try:
                temperature = float(prompt.split()[1])
                print(f"Temperature: {temperature}")
            except (IndexError, ValueError):
                print("Format: temp 0.8")
            continue

        if prompt.lower() == 'batch':
            print("Enter prompts (one per line, blank line when done):")
            batch_prompts = []
            while True:
                p = input("  > ").strip()
                if not p:
                    break
                batch_prompts.append(p)
            if batch_prompts:
                generate_batch(batch_prompts, temperature=temperature, top_k=top_k)
            continue

        x = encode_prompt(enc, prompt)
        if x is None:
            print(f"'{prompt}' could not be encoded — try common English words.")
            continue

        print("\n" + "-" * 50)
        with torch.no_grad():
            output = model.generate(x, max_new=config.max_gen_tokens,
                                    temperature=temperature, top_k=top_k)
        print(enc.decode(output[0].tolist()))
        print("-" * 50)
