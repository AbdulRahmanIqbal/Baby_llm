
# ============================================================
#  BabyLM — Model Comparison
#  Our model (33.6M) vs GPT-2 small (124M, standard baseline)
# ============================================================

import torch
import tiktoken
from transformers import AutoTokenizer, AutoModelForCausalLM
from config import config
from model import TinyStoriesLLM
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

REFERENCE_MODEL = "gpt2"

PROMPTS = [
    "The children were playing in the park when",
    "Once there was a small village where",
    "She opened the door and saw",
    "The scientist discovered that",
    "In the morning, the boy woke up and",
]


# ------------------------------------------------------------
#  Load our custom model
# ------------------------------------------------------------
def load_custom_model():
    model = TinyStoriesLLM().to(device)
    ckpt_path = os.path.join(config.checkpoint_dir, "best_model.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    val_loss = ckpt.get('best_val', ckpt.get('val_loss', float('nan')))
    step     = ckpt.get('step', '?')
    print(f"  Custom model loaded — Step: {step}, Val Loss: {val_loss:.4f}")
    return model


@torch.no_grad()
def generate_custom(model, prompt, max_tokens=150, temperature=0.8, top_k=50):
    enc    = tiktoken.get_encoding("gpt2")
    tokens = enc.encode_ordinary(prompt)
    if not tokens:
        return "[empty prompt]"
    x = torch.tensor([tokens], dtype=torch.long, device=device)
    out = model.generate(x, max_new=max_tokens, temperature=temperature, top_k=top_k)
    return enc.decode(out[0].tolist())


# ------------------------------------------------------------
#  Load reference model (HuggingFace)
# ------------------------------------------------------------
def load_reference_model():
    print(f"  Loading reference model: {REFERENCE_MODEL}")
    print("  (First run downloads ~130MB)")
    tokenizer = AutoTokenizer.from_pretrained(REFERENCE_MODEL)
    model     = AutoModelForCausalLM.from_pretrained(REFERENCE_MODEL, use_safetensors=True).to(device)
    model.eval()
    print(f"  Reference model loaded!")
    return model, tokenizer


@torch.no_grad()
def generate_reference(model, tokenizer, prompt, max_tokens=150, temperature=0.8, top_k=50):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)


# ------------------------------------------------------------
#  Main comparison
# ------------------------------------------------------------
def main():
    print("=" * 60)
    print(f"  BABYLM MODEL COMPARISON")
    print(f"  Our Model (33.6M, BabyLM data)  vs  GPT-2 small (124M)")
    print("=" * 60)

    print("\nLoading models...")
    custom_model = load_custom_model()
    ref_model, ref_tokenizer = load_reference_model()

    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n{'='*60}")
        print(f"PROMPT {i}: \"{prompt}\"")
        print("=" * 60)

        print("\n[Our Model - 33.6M params, vocab 50K, GPT-2 style, FP32 baseline]")
        print("-" * 40)
        custom_out = generate_custom(custom_model, prompt)
        print(custom_out)

        print(f"\n[{REFERENCE_MODEL}]")
        print("-" * 40)
        ref_out = generate_reference(ref_model, ref_tokenizer, prompt)
        print(ref_out)

    print("\n" + "=" * 60)
    print("Comparison complete!")
    print("\nComparison summary:")
    print("  - Our model:  33.6M params, 50K vocab, 10M tokens BabyLM, GPT-2 style")
    print("  - Reference:  124M params, 50K vocab, WebText trained, GPT-2 small")
    print("=" * 60)


if __name__ == "__main__":
    main()
