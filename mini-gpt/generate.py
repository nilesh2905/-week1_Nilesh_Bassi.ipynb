"""
Sample from a trained checkpoint.

Usage:
    python generate.py --ckpt out-mini/ckpt.pt --prompt "ROMEO:" --tokens 500
"""

import argparse

import torch

from model import GPT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="out-mini/ckpt.pt")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model_cfg = ckpt["model_config"]
    model = GPT(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if ckpt["config_name"] == "mini":
        stoi, itos = ckpt["stoi"], ckpt["itos"]
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda ids: "".join(itos[i] for i in ids)
    else:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        encode, decode = enc.encode_ordinary, enc.decode

    if args.prompt:
        start_ids = encode(args.prompt)
    else:
        start_ids = [0]
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

    with torch.no_grad():
        y = model.generate(x, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(decode(y[0].tolist()))


if __name__ == "__main__":
    main()
