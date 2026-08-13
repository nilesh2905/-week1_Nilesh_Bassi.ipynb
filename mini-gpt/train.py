"""
Train the GPT from scratch on tiny-shakespeare (or your own data/input.txt).

Usage:
    python train.py                    # mini char-level config (video default)
    python train.py --config gpt2      # bonus: full GPT-2 124M config + BPE
    python train.py --max_iters 200    # override any TrainConfig field
    python train.py --data data/my_multilingual_corpus.txt

This follows the training loop built up in Karpathy's "Let's build GPT"
video: sample random blocks, forward + cross-entropy loss, backward,
AdamW step, and every `eval_interval` steps report averaged train/val
loss (averaging over `eval_iters` batches to reduce noise, exactly as
in the video's `estimate_loss()`).
"""

import argparse
import os
import time

import torch

from config import (
    mini_model_config, mini_train_config,
    gpt2_124m_model_config, gpt2_124m_train_config,
)
from data_utils import load_char_data, load_bpe_data, get_batch, INPUT_PATH
from model import GPT


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, eval_iters, device):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["mini", "gpt2"], default="mini")
    parser.add_argument("--data", default=INPUT_PATH)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or pick_device()
    torch.manual_seed(1337)
    print(f"using device: {device}")

    # ---- data ----
    if args.config == "mini":
        train_data, val_data, tok = load_char_data(args.data)
        vocab_size = tok.vocab_size
        model_cfg = mini_model_config(vocab_size)
        train_cfg = mini_train_config()
    else:
        train_data, val_data, tok = load_bpe_data(args.data)
        model_cfg = gpt2_124m_model_config()
        train_cfg = gpt2_124m_train_config()

    if args.max_iters is not None:
        train_cfg.max_iters = args.max_iters
    if args.eval_interval is not None:
        train_cfg.eval_interval = args.eval_interval
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    train_cfg.device = device

    os.makedirs(train_cfg.out_dir, exist_ok=True)

    # ---- model ----
    model = GPT(model_cfg).to(device)
    optimizer = model.configure_optimizers(train_cfg.weight_decay, train_cfg.learning_rate)

    # ---- train ----
    t0 = time.time()
    for it in range(train_cfg.max_iters + 1):
        if it % train_cfg.eval_interval == 0 or it == train_cfg.max_iters:
            losses = estimate_loss(
                model, train_data, val_data,
                model_cfg.block_size, train_cfg.batch_size, train_cfg.eval_iters, device,
            )
            dt = time.time() - t0
            print(
                f"step {it:6d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | {dt:.1f}s elapsed"
            )
            ckpt = {
                "model_state_dict": model.state_dict(),
                "model_config": model_cfg,
                "config_name": args.config,
            }
            if args.config == "mini":
                ckpt["stoi"] = tok.stoi
                ckpt["itos"] = tok.itos
            torch.save(ckpt, os.path.join(train_cfg.out_dir, "ckpt.pt"))

        if it == train_cfg.max_iters:
            break

        xb, yb = get_batch(train_data, model_cfg.block_size, train_cfg.batch_size, device)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if train_cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        optimizer.step()

    print(f"done. checkpoint saved to {train_cfg.out_dir}/ckpt.pt")

    # quick sample so you immediately see what the trained model produces
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    out_ids = model.generate(context, max_new_tokens=300)[0].tolist()
    if args.config == "mini":
        print("\n--- sample ---\n" + tok.decode(out_ids))
    else:
        print("\n--- sample ---\n" + tok.decode(out_ids))


if __name__ == "__main__":
    main()
