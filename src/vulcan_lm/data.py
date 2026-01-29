from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .tokenizer import BPETokenizer


@dataclass(frozen=True)
class TextDataConfig:
    block_size: int = 128
    # If your downloaded text is large, you can cap tokens for quick experiments.
    max_tokens: int | None = None


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def encode_text(
    text: str, tokenizer: BPETokenizer, *, max_tokens: int | None = None
) -> torch.Tensor:
    ids = tokenizer.encode(text)
    if max_tokens is not None:
        ids = ids[:max_tokens]
    if len(ids) < 2:
        raise ValueError("Not enough tokens after encoding (need at least 2).")
    return torch.tensor(ids, dtype=torch.long)


class TokenBlockDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """
    Random-access dataset over a single 1D token stream.

    Each item is:
      x = tokens[i : i+T]
      y = tokens[i+1 : i+T+1]
    """

    def __init__(self, tokens: torch.Tensor, block_size: int) -> None:
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1D tensor of token IDs")
        if len(tokens) <= block_size + 1:
            raise ValueError("token stream too small for block_size")
        self.tokens = tokens
        self.block_size = block_size

    def __len__(self) -> int:
        # Number of possible start positions
        return len(self.tokens) - (self.block_size + 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.tokens[idx : idx + self.block_size + 1]
        x = t[:-1]
        y = t[1:]
        return x, y

