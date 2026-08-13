"""
Bonus / EX2: "train a GPT to do addition of two numbers, i.e. a+b=c."

Reuses the exact same GPT class from model.py -- only the data loader and
loss-masking are different, which is the point of the exercise: the
architecture doesn't change, only what you feed it.

Each example is a fixed-width string like:
    "14+108=221$"
where the answer's digits are written in REVERSE order ("221" encodes
122 = 14+108) because the standard addition algorithm proceeds right to
left, and predicting in that order lines the model's left-to-right
generation up with how carries actually propagate (this is the hint
given in the exercise). '$' is a padding/stop character.

The loss is masked (target = -1, see nn.CrossEntropyLoss ignore_index)
on every position that's still part of the question "a+b=" -- the model
is only ever scored on predicting the answer digits, not on memorizing
how the question was phrased.

Usage:
    python addition_train.py --digits 3 --max_iters 5000
"""

import argparse
import random

import torch

from config import GPTConfig, TrainConfig
from model import GPT

PAD = "$"
VOCAB = "0123456789+=" + PAD
stoi = {c: i for i, c in enumerate(VOCAB)}
itos = {i: c for i, c in enumerate(VOCAB)}


def make_example(n_digits: int):
    a = random.randint(0, 10 ** n_digits - 1)
    b = random.randint(0, 10 ** n_digits - 1)
    c = a + b
    # zero-pad a, b to n_digits; c can have n_digits+1 digits (carry-out)
    a_s = str(a).zfill(n_digits)
    b_s = str(b).zfill(n_digits)
    c_s = str(c).zfill(n_digits + 1)[::-1]  # answer digits reversed
    question = f"{a_s}+{b_s}="
    full = question + c_s
    return question, full


def get_batch(batch_size, n_digits, device):
    block_size = 2 * n_digits + 1 + (n_digits + 1)  # "a+b=" + answer digits
    xb = torch.zeros(batch_size, block_size, dtype=torch.long)
    yb = torch.full((batch_size, block_size), -1, dtype=torch.long)

    for i in range(batch_size):
        question, full = make_example(n_digits)
        ids = [stoi[c] for c in full]
        xb[i, :len(ids) - 1] = torch.tensor(ids[:-1])
        # only score the answer portion: everything from len(question)-1 onward
        q_len = len(question)
        target_ids = torch.tensor(ids[1:])
        yb[i, :len(target_ids)] = target_ids
        yb[i, :q_len - 1] = -1  # mask out the question part of the loss

    return xb.to(device), yb.to(device), block_size


@torch.no_grad()
def eval_accuracy(model, n_digits, device, n_examples=200):
    model.eval()
    correct = 0
    for _ in range(n_examples):
        question, full = make_example(n_digits)
        answer = full[len(question):]
        ids = [stoi[c] for c in question]
        x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
        y = model.generate(x, len(answer), temperature=1.0, top_k=1)  # greedy
        pred = "".join(itos[i] for i in y[0, len(ids):].tolist())
        if pred == answer:
            correct += 1
    model.train()
    return correct / n_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval_interval", type=int, default=500)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    block_size = 2 * args.digits + 1 + (args.digits + 1)
    model_cfg = GPTConfig(
        vocab_size=len(VOCAB), block_size=block_size,
        n_layer=4, n_head=4, n_embd=128, dropout=0.1,
    )
    model = GPT(model_cfg).to(device)
    optimizer = model.configure_optimizers(0.1, 3e-4)

    for it in range(args.max_iters + 1):
        if it % args.eval_interval == 0:
            acc = eval_accuracy(model, args.digits, device)
            print(f"step {it:6d} | exact-match accuracy on held-out sums: {acc:.1%}")

        xb, yb, _ = get_batch(args.batch_size, args.digits, device)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print("done. Try increasing --digits to see where it starts to break down,")
    print("or extend get_batch to also cover -*/ for the 'calculator clone' stretch goal.")


if __name__ == "__main__":
    main()
