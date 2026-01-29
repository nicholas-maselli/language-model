from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import TokenBlockDataset, encode_text, load_text
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer, TokenizerConfig


def pick_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def save_checkpoint(path: Path, model: GPT, optimizer: torch.optim.Optimizer, step: int, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "meta": meta,
            "cfg": model.cfg.__dict__,
        },
        path,
    )


def load_checkpoint(path: Path, model: GPT, optimizer: torch.optim.Optimizer | None = None) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt.get("step", 0))


@torch.no_grad()
def sample_text(model: GPT, tokenizer: BPETokenizer, device: torch.device, prompt: str, tokens: int) -> str:
    model.eval()
    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=tokens, temperature=0.9, top_k=50)[0].tolist()
    return tokenizer.decode(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Train a tiny Transformer LM on a local text file.")

    # Data / tokenizer
    p.add_argument("--data", default="data/tiny_corpus.txt", help="Path to local .txt training data")
    p.add_argument("--tokenizer", default="tokenizers/bpe.json", help="Path to tokenizer.json")
    p.add_argument("--train-tokenizer", action="store_true", help="Train a new tokenizer from --data")
    p.add_argument("--vocab-size", type=int, default=32_000, help="Tokenizer vocab size (when training)")
    p.add_argument("--max-tokens", type=int, default=None, help="Cap total tokens for quick experiments")

    # Model
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)

    # Train
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--sample-every", type=int, default=500)
    p.add_argument("--sample-tokens", type=int, default=200)
    p.add_argument("--prompt", default="Hello")

    # Checkpoints
    p.add_argument("--ckpt", default="checkpoints/last.pt", help="Checkpoint path (save/load)")
    p.add_argument("--resume", action="store_true", help="Resume from --ckpt if it exists")

    args = p.parse_args()

    device = pick_device(args.device)
    data_path = Path(args.data)
    tok_path = Path(args.tokenizer)
    ckpt_path = Path(args.ckpt)

    # Tokenizer
    if args.train_tokenizer or not tok_path.exists():
        tok = BPETokenizer.train_from_files(
            [data_path],
            cfg=TokenizerConfig(vocab_size=args.vocab_size),
        )
        tok.save(tok_path)
    else:
        tok = BPETokenizer.load(tok_path)

    # Data -> token stream -> dataset
    text = load_text(data_path)
    tokens = encode_text(text, tok, max_tokens=args.max_tokens)
    ds = TokenBlockDataset(tokens, block_size=args.block_size)

    # NOTE: simple random sampling via shuffle. This requires ds to be sized in memory.
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # Model
    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    step0 = 0
    if args.resume and ckpt_path.exists():
        step0 = load_checkpoint(ckpt_path, model, optimizer)

    if args.max_steps <= 0:
        print(sample_text(model, tok, device, args.prompt, args.sample_tokens))
        return

    model.train()
    loss_ema: float | None = None
    t0 = time.time()

    # Infinite iterator over loader (simple)
    it = iter(dl)
    for step in tqdm(range(step0, args.max_steps), desc="Training"):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        _, loss = model(x, y)
        assert loss is not None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        l = float(loss.item())
        loss_ema = l if loss_ema is None else (0.98 * loss_ema + 0.02 * l)

        if (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            tok_per_step = args.batch_size * args.block_size
            tok_per_s = tok_per_step * args.log_every / max(dt, 1e-9)
            t0 = time.time()
            print(
                f"step {step+1}/{args.max_steps} | loss {l:.4f} | ema {loss_ema:.4f} | toks/s {tok_per_s:.0f}"
            )

        if (step + 1) % args.sample_every == 0:
            print("\n--- sample ---")
            print(sample_text(model, tok, device, args.prompt, args.sample_tokens))
            print("--------------\n")

        # Save frequently, but cheaply
        if (step + 1) % args.sample_every == 0 or (step + 1) == args.max_steps:
            save_checkpoint(ckpt_path, model, optimizer, step + 1, vocab_size=tok.vocab_size)


if __name__ == "__main__":
    main()

