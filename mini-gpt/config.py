"""
Model / training configs.

'mini'  - the size actually trained in Karpathy's "Let's build GPT" video
          (~10M params, character-level, trains in minutes on a single GPU,
          a few tens of minutes on CPU for a short run).
'gpt2'  - the bonus "scale it up" config: the real GPT-2-small (124M/127M
          param) architecture (n_layer=12, n_head=12, n_embd=768,
          block_size=1024), using a GPT-2 BPE tokenizer instead of chars.
          This needs a GPU and a much bigger dataset to be worth running;
          see README for pointers (openwebtext via nanoGPT's data prep).
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256        # context length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    bias: bool = False           # GPT-2 uses bias in Linear/LayerNorm; off is
                                  # slightly faster & regularizes a bit more


@dataclass
class TrainConfig:
    out_dir: str = "out"
    batch_size: int = 64
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 200
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    device: str = "cuda"         # overridden automatically if no GPU
    compile: bool = False        # torch.compile (PyTorch 2.x, GPU only)
    seed: int = 1337


# ---- named presets --------------------------------------------------------

def mini_model_config(vocab_size: int) -> GPTConfig:
    """Matches the video: 6 layers, 6 heads, 384 dims, 256 context."""
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.2,
    )


def mini_train_config() -> TrainConfig:
    return TrainConfig(
        out_dir="out-mini",
        batch_size=64,
        max_iters=5000,
        eval_interval=500,
        eval_iters=200,
        learning_rate=3e-4,
    )


def gpt2_124m_model_config(vocab_size: int = 50257) -> GPTConfig:
    """The real GPT-2-small config (bonus: 'scale up to full 127M')."""
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=1024,
        n_layer=12,
        n_head=12,
        n_embd=768,
        dropout=0.0,
    )


def gpt2_124m_train_config() -> TrainConfig:
    return TrainConfig(
        out_dir="out-gpt2",
        batch_size=12,          # small, use grad accumulation for a real run
        max_iters=600000,
        eval_interval=1000,
        eval_iters=200,
        learning_rate=6e-4,
        weight_decay=0.1,
        grad_clip=1.0,
    )
