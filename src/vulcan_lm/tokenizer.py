from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_size: int = 32_000
    min_frequency: int = 2
    special_tokens: tuple[str, ...] = ("[PAD]", "[UNK]", "[BOS]", "[EOS]")


class BPETokenizer:
    """
    Tiny wrapper around `tokenizers` for a byte-level BPE tokenizer.

    - Trains from one or more text files
    - Saves/loads to a single `tokenizer.json`
    - Encodes/decodes to token IDs for the GPT model
    """

    def __init__(self, tokenizer) -> None:
        self._tok = tokenizer

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @property
    def pad_id(self) -> int | None:
        return self._tok.token_to_id("[PAD]")

    @property
    def unk_id(self) -> int | None:
        return self._tok.token_to_id("[UNK]")

    @property
    def bos_id(self) -> int | None:
        return self._tok.token_to_id("[BOS]")

    @property
    def eos_id(self) -> int | None:
        return self._tok.token_to_id("[EOS]")

    def encode(self, text: str) -> list[int]:
        enc = self._tok.encode(text)
        return enc.ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))

    @staticmethod
    def load(path: str | Path) -> "BPETokenizer":
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_file(str(path))
        return BPETokenizer(tok)

    @staticmethod
    def train_from_files(
        files: Iterable[str | Path],
        *,
        cfg: TokenizerConfig = TokenizerConfig(),
    ) -> "BPETokenizer":
        from tokenizers import Tokenizer  # type: ignore
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # type: ignore
        from tokenizers.models import BPE  # type: ignore
        from tokenizers.normalizers import NFKC  # type: ignore
        from tokenizers.pre_tokenizers import ByteLevel  # type: ignore
        from tokenizers.processors import TemplateProcessing  # type: ignore
        from tokenizers.trainers import BpeTrainer  # type: ignore

        tok = Tokenizer(BPE(unk_token="[UNK]"))
        tok.normalizer = NFKC()
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()

        trainer = BpeTrainer(
            vocab_size=cfg.vocab_size,
            min_frequency=cfg.min_frequency,
            special_tokens=list(cfg.special_tokens),
        )
        tok.train([str(Path(p)) for p in files], trainer=trainer)

        # Add BOS/EOS automatically when encoding pairs/single sequences.
        bos_id = tok.token_to_id("[BOS]")
        eos_id = tok.token_to_id("[EOS]")
        if bos_id is not None and eos_id is not None:
            tok.post_processor = TemplateProcessing(
                single="[BOS] $A [EOS]",
                pair="[BOS] $A [EOS] $B:1 [EOS]:1",
                special_tokens=[("[BOS]", bos_id), ("[EOS]", eos_id)],
            )

        return BPETokenizer(tok)

