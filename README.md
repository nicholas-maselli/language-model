# Vulcan Language Model (tiny)

This is a **minimal, working Transformer language model** (token-level) in **PyTorch**.
It will use **CUDA** automatically if `torch.cuda.is_available()` is true.

## Setup

Create/activate a venv however you like, then install:

```bash
pip install -e .
```

If you need a specific CUDA build of PyTorch (e.g. your “CUDA 13.0” setup), install `torch`
according to the official PyTorch instructions for your platform, then run `pip install -e .`
afterwards.

## Train

```bash
# 1) Download a small FineWeb subset to a local text file
vulcan-lm-download --out data/fineweb_subset.txt --max-docs 50000

# 2) Train (will train a byte-level BPE tokenizer if missing)
vulcan-lm-train --data data/fineweb_subset.txt --max-steps 2000 --device auto --train-tokenizer
```

You should see loss decrease and periodic samples printed.

## Generate from a checkpoint

Training saves checkpoints to `checkpoints/`. You can resume or just generate:

```bash
vulcan-lm-train --data data/fineweb_subset.txt --max-steps 0 --ckpt checkpoints/last.pt --prompt "Hello"
```
