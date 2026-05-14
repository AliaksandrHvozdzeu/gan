"""
Load a trained GAN checkpoint and generate text from a prompt.

Usage:
    python generate.py --prompt "public class"
    python generate.py --prompt "@Service" --tokens 500 --temperature 0.7
"""

import argparse
import os
import torch
from model import GAN, GANConfig, BPETokenizer, CharTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint",  default="output/model.pt")
parser.add_argument("--prompt",      default="\n")
parser.add_argument("--tokens",      type=int,   default=500)
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--top-k",       type=int,   default=40)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

if not os.path.exists(args.checkpoint):
    raise FileNotFoundError(f"No checkpoint at {args.checkpoint}. Run train.py first.")

ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

# Reconstruct tokenizer from checkpoint metadata.
tok_info = ckpt.get("tokenizer")
if tok_info and tok_info.get("type") == "bpe":
    tokenizer = BPETokenizer(tok_info["encoding"])
else:
    # Legacy char-level checkpoint.
    vocab = ckpt["vocab"]
    tokenizer = CharTokenizer.__new__(CharTokenizer)
    tokenizer.vocab_size = len(vocab["stoi"])
    tokenizer._stoi      = vocab["stoi"]
    tokenizer._itos      = {int(k): v for k, v in vocab["itos"].items()}

cfg   = GANConfig(**ckpt["config"])
model = GAN(cfg).to(device)
model.load_state_dict(ckpt["model_state"], strict=False)
model.eval()

print(f"checkpoint : step {ckpt.get('step', '?')} | val_loss {ckpt.get('val_loss', 0):.4f}")
print(f"model      : {model.num_parameters():,} params on {device}")
print(f"prompt     : {repr(args.prompt)}\n")
print("=" * 60)

ctx = torch.tensor(tokenizer.encode(args.prompt), dtype=torch.long, device=device).unsqueeze(0)
with torch.no_grad():
    out = model.generate(ctx, args.tokens, args.temperature, args.top_k or None)

print(tokenizer.decode(out[0].tolist()))
print("=" * 60)
