"""
Data prep, following nanoGPT/ng-video-lecture conventions.

- 'char' mode: build a vocabulary from the unique characters in the text
  file (exactly what the video does).
- 'bpe' mode: use the real GPT-2 byte-pair tokenizer via tiktoken (needed
  for the gpt2_124m bonus config, since a 50257-token vocab and a
  1024-token context need subword tokens, not raw characters).
"""

import os
import pickle
import urllib.request

import numpy as np
import torch

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INPUT_PATH = os.path.join(DATA_DIR, "input.txt")
TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)


def ensure_dataset(path: str = INPUT_PATH, url: str = TINYSHAKESPEARE_URL):
    """Download the full ~1.1MB tiny-shakespeare file if we don't already
    have a (bigger) copy. A small offline sample ships in data/input.txt
    so the repo works without internet access; if you have a connection
    (e.g. in Colab, per the assignment's own suggestion), this will fetch
    the full file automatically the first time you train."""
    os.makedirs(DATA_DIR, exist_ok=True)
    current_size = os.path.getsize(path) if os.path.exists(path) else 0
    if current_size > 500_000:
        return path  # already have the full file
    try:
        print(f"attempting to download full dataset from {url} ...")
        urllib.request.urlretrieve(url, path)
        print(f"downloaded {os.path.getsize(path)} bytes -> {path}")
    except Exception as e:
        if current_size == 0:
            raise RuntimeError(
                "no dataset available and download failed; place a text "
                f"file at {path} manually. Original error: {e}"
            )
        print(f"download failed ({e}); using bundled offline sample instead")
    return path


class CharTokenizer:
    """The exact char-level tokenizer built in the video: sorted unique
    characters -> integer ids, and back."""

    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"stoi": self.stoi, "itos": self.itos}, f)


def load_char_data(path: str = INPUT_PATH, val_fraction: float = 0.1):
    ensure_dataset(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)

    n = int((1 - val_fraction) * len(data))
    train_data, val_data = data[:n], data[n:]
    print(
        f"char-level dataset: {len(text):,} chars, vocab_size={tok.vocab_size}, "
        f"train={len(train_data):,} tokens, val={len(val_data):,} tokens"
    )
    return train_data, val_data, tok


def load_bpe_data(path: str = INPUT_PATH, val_fraction: float = 0.1):
    """GPT-2 BPE tokenization via tiktoken, for the gpt2_124m bonus config."""
    import tiktoken

    ensure_dataset(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    enc = tiktoken.get_encoding("gpt2")
    ids = enc.encode_ordinary(text)
    data = torch.tensor(ids, dtype=torch.long)

    n = int((1 - val_fraction) * len(data))
    train_data, val_data = data[:n], data[n:]
    print(
        f"bpe dataset: {len(text):,} chars -> {len(data):,} tokens "
        f"(vocab_size=50257), train={len(train_data):,}, val={len(val_data):,}"
    )
    return train_data, val_data, enc


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y
