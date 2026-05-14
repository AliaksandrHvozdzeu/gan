"""
Training script for GAN - Generative Autoregressive Network.

Trains a decoder-only Transformer on a text corpus using BPE tokenization.
Saves the best checkpoint (by validation loss) to output/model.pt.

Usage:
    python train.py
    python train.py --max-iters 3000 --batch-size 64
"""

import os
import math
import time
import argparse
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import GAN, GANConfig, BPETokenizer

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Train GAN")
parser.add_argument("--data",          default="data/input.txt")
parser.add_argument("--output-dir",    default="output")
parser.add_argument("--max-iters",     type=int,   default=5000)
parser.add_argument("--batch-size",    type=int,   default=32)
parser.add_argument("--block-size",    type=int,   default=512)
parser.add_argument("--n-embed",       type=int,   default=256)
parser.add_argument("--n-head",        type=int,   default=4)
parser.add_argument("--n-layer",       type=int,   default=4)
parser.add_argument("--dropout",       type=float, default=0.1)
parser.add_argument("--lr",            type=float, default=3e-4)
parser.add_argument("--eval-iters",    type=int,   default=50)
parser.add_argument("--eval-interval", type=int,   default=500)
parser.add_argument("--gen-tokens",    type=int,   default=150)
parser.add_argument("--encoding",      default="gpt2")
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[device] {device.upper()}", end="")
if device == "cuda":
    print(f" — {torch.cuda.get_device_name(0)}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
else:
    print()

# ---------------------------------------------------------------------------
# Tokenizer + data
# ---------------------------------------------------------------------------

tokenizer = BPETokenizer(args.encoding)
print(f"[tokenizer] {args.encoding} — {tokenizer.vocab_size:,} tokens")

with open(args.data, "r", encoding="utf-8") as f:
    text = f.read()

print(f"[data] {len(text):,} chars", end=" | encoding... ", flush=True)
t0     = time.time()
data   = torch.tensor(tokenizer.encode(text), dtype=torch.long)
print(f"done in {time.time()-t0:.1f}s — {len(data):,} tokens")

split      = int(0.9 * len(data))
# Pinning the entire dataset to GPU eliminates per-batch CPU→GPU transfers.
train_data = data[:split].to(device)
val_data   = data[split:].to(device)
print(f"       train {len(train_data):,} | val {len(val_data):,}")

if len(train_data) < args.block_size * 100:
    print(f"[warn] Small dataset — model may overfit. Add more sources with prepare.py.")


def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    src = train_data if split == "train" else val_data
    ix  = torch.randint(len(src) - args.block_size, (args.batch_size,), device=device)
    x   = torch.stack([src[i    : i + args.block_size    ] for i in ix])
    y   = torch.stack([src[i + 1: i + args.block_size + 1] for i in ix])
    return x, y


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

cfg = GANConfig(
    vocab_size = tokenizer.vocab_size,
    block_size = args.block_size,
    n_embed    = args.n_embed,
    n_head     = args.n_head,
    n_layer    = args.n_layer,
    dropout    = args.dropout,
)
model = GAN(cfg).to(device)
print(f"[model] {model.num_parameters():,} params | "
      f"{args.n_layer}L × {args.n_head}H × {args.n_embed}D | "
      f"Flash Attention {'(CUDA)' if device == 'cuda' else '(CPU fallback)'}")

# ---------------------------------------------------------------------------
# Optimizer + LR schedule
# ---------------------------------------------------------------------------

# Apply weight decay only to weight matrices, not biases or LayerNorm params.
decay     = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay  = [p for n, p in model.named_parameters() if p.dim() <  2]
optimizer = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
    lr=args.lr, betas=(0.9, 0.95),
)

warmup = 200

def get_lr(it: int) -> float:
    if it < warmup:
        return args.lr * it / warmup
    progress = (it - warmup) / max(1, args.max_iters - warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss() -> dict[str, float]:
    model.eval()
    result = {}
    for split in ("train", "val"):
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        result[split] = losses.mean().item()
    model.train()
    return result


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

best_val      = float("inf")
train_losses  = []
val_losses    = []
lr_history    = []
ckpt_path     = os.path.join(args.output_dir, "model.pt")
t_start       = time.time()

print(f"\n[train] starting — {args.max_iters} iterations\n")

for step in range(args.max_iters):

    lr = get_lr(step)
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    if step % args.eval_interval == 0 or step == args.max_iters - 1:
        losses  = estimate_loss()
        elapsed = time.time() - t_start
        print(f"step {step:>5} | train {losses['train']:.4f} | "
              f"val {losses['val']:.4f} | lr {lr:.1e} | {elapsed:.0f}s")

        train_losses.append(losses["train"])
        val_losses.append(losses["val"])
        lr_history.append(lr)

        if losses["val"] < best_val:
            best_val = losses["val"]
            torch.save({
                "step":            step,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss":        best_val,
                "config":          cfg.__dict__,
                "tokenizer":       {"type": "bpe", "encoding": tokenizer.encoding_name},
            }, ckpt_path)
            print(f"       saved checkpoint (val={best_val:.4f})")

        # Quick sample to see how generation looks at this point.
        model.eval()
        ctx     = torch.tensor(tokenizer.encode("public class "), dtype=torch.long, device=device).unsqueeze(0)
        sample  = tokenizer.decode(model.generate(ctx, args.gen_tokens, temperature=0.8, top_k=40)[0].tolist())
        print(f"\n{sample}\n")
        model.train()

    X, Y = get_batch("train")
    _, loss = model(X, Y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

# ---------------------------------------------------------------------------
# Done — plot loss curves
# ---------------------------------------------------------------------------

print(f"\n[done] {time.time()-t_start:.0f}s | best val loss {best_val:.4f}")
print(f"       checkpoint : {ckpt_path}")

steps = [i * args.eval_interval for i in range(len(train_losses))]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(steps, train_losses, label="train")
ax1.plot(steps, val_losses,   label="val")
ax1.set_xlabel("step"); ax1.set_ylabel("loss"); ax1.set_title("Training loss")
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(steps, lr_history, color="green")
ax2.set_xlabel("step"); ax2.set_ylabel("lr"); ax2.set_title("Learning rate")
ax2.grid(alpha=0.3)

fig.tight_layout()
plot_path = os.path.join(args.output_dir, "loss_curve.png")
fig.savefig(plot_path, dpi=150)
print(f"       loss plot  : {plot_path}")
