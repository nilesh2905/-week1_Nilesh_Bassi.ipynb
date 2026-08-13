# mini-GPT: a GPT-2-style language model from scratch

A from-scratch, decoder-only Transformer, built to follow Andrej Karpathy's
[*Let's build GPT: from scratch, in code, spelled out*](https://youtu.be/kCc8FmEb1nY)
video and its companion repo ([ng-video-lecture](https://github.com/karpathy/ng-video-lecture) /
[nanoGPT](https://github.com/karpathy/nanoGPT)) step by step: tokenization →
self-attention → multi-head attention → transformer blocks → training loop →
sampling. The default config is the same "mini" size trained in the video
(~10M params, character-level, tiny-shakespeare). A second config scales the
*exact same architecture* up to real GPT-2-small (124M/127M params, BPE
tokens, 1024 context) as the assignment's stretch goal.

> **Heads up:** this was written and reviewed in an environment without GPU
> access or internet, so it has been carefully checked for correctness
> (shapes, masking, indexing) and syntax-compiled, but **not actually run
> end-to-end**. Run it yourself first with a short `--max_iters` (see
> "sanity check" below) before a full training run. If anything trips up,
> it's most likely a one-line fix — the architecture and training loop
> follow the video closely.

## Structure

```
mini-gpt/
  data/input.txt      # small offline sample of tiny-shakespeare (auto-replaced
                       # by the full 1.1MB file on first run if you have internet)
  config.py            # GPTConfig / TrainConfig dataclasses + 'mini' and 'gpt2' presets
  model.py              # the model itself: CausalSelfAttention, MLP, Block, GPT
  data_utils.py          # char tokenizer, GPT-2 BPE tokenizer, batching
  train.py                # training loop (AdamW, periodic eval, checkpointing)
  generate.py               # sample text from a trained checkpoint
  addition_train.py           # bonus EX2: train the same GPT to add numbers
  requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt

# sanity check first: does it run at all, on CPU, in under a minute?
python train.py --max_iters 200 --eval_interval 100 --batch_size 16

# a real training run (video's config; ~5000 steps, GPU recommended)
python train.py

# sample from the checkpoint
python generate.py --ckpt out-mini/ckpt.pt --prompt "ROMEO:" --tokens 500
```

On a GPU, the mini config trains in a few minutes and gets to a val loss
around ~1.5 (Shakespeare-ish, mostly-grammatical nonsense) after ~5000 steps,
matching what's shown in the video. On CPU it'll be much slower — use
`--max_iters` to keep a first run short.

## How this follows the video

- **Tokenization**: `data_utils.CharTokenizer` is the exact scheme from the
  video — sort the unique characters in the corpus, map each to an integer.
- **Self-attention**: `CausalSelfAttention` in `model.py` derives from the
  same q/k/v, scale-by-`sqrt(head_size)`, causal-mask, softmax, weighted-sum
  steps built up live in the video, with the causal mask as an explicit
  buffer for the manual fallback path (used automatically if your PyTorch
  build lacks fused attention).
- **Multi-head attention**: heads are computed in parallel (see EX1 below)
  rather than as a Python loop over separate `Head` modules — same math,
  faster.
- **Blocks**: pre-norm residual connections around attention and a 4x-wide
  GELU MLP, stacked `n_layer` times, exactly the video's `Block` class.
- **Training loop**: random batch of `block_size`-length chunks, next-token
  cross-entropy loss, AdamW, periodic `estimate_loss()` averaged over
  `eval_iters` batches so the printed loss isn't noisy — all matching the
  video.

## Suggested exercises — how each is addressed

- **EX1** (fuse `Head` + `MultiHeadAttention`, treating heads as a batch
  dimension): done in `CausalSelfAttention` — one `qkv_proj` linear layer,
  reshaped to `(B, n_head, T, head_size)`, matching nanoGPT's approach.
- **EX2** (train a GPT to do addition, digits reversed, loss masked on the
  question): `addition_train.py` is a self-contained script that reuses the
  same `GPT` class on a tiny 4-layer config, with `ignore_index=-1` masking
  everything except the answer digits. Run `python addition_train.py
  --digits 3` and watch exact-match accuracy on held-out sums climb.
- **EX3** (pretrain on a large corpus, then finetune on tiny-shakespeare):
  not included as a ready script, but the pieces are all here —
  `ensure_dataset` + `load_char_data`/`load_bpe_data` will work on any text
  file, so you can point `--data` at a larger corpus first, then rerun
  `train.py --data data/input.txt` initializing from that checkpoint
  (load the state dict in `train.py` before the training loop starts) with
  a smaller `--max_iters` and lower learning rate.
- **EX4** (implement one more paper feature): a couple are already in here
  as opinionated defaults beyond the video's original bigram/toy version —
  weight tying between the embedding and output head, and PyTorch's fused
  `scaled_dot_product_attention` when available (falling back to the
  manual/video version otherwise). A natural next one to try: RoPE or
  ALiBi positional encodings instead of learned absolute position
  embeddings.

## Going beyond the basics

- **Non-English / multilingual data**: the char tokenizer works on any UTF-8
  text with no changes — just point `--data` at a different `.txt` file.
  With a non-Latin script you'll get a larger character vocabulary "for
  free", which is a nice thing to point out in a writeup.
- **Scaling to full GPT-2 (124M/127M params)**: `python train.py --config
  gpt2` switches to `n_layer=12, n_head=12, n_embd=768, block_size=1024`
  and a real GPT-2 BPE vocabulary (50257 tokens, via `tiktoken`) — the
  literal GPT-2-small architecture. tiny-shakespeare is far too small a
  corpus to train this usefully (it'll overfit almost immediately); for a
  real run, swap in a bigger corpus (e.g. follow nanoGPT's
  `data/openwebtext/prepare.py` approach) and train on a GPU for a long
  time. The Colab/Lambda links from the assignment's resources are the
  right place to actually run this.
