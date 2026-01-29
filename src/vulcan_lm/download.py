from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a small HF dataset subset to a .txt file.")
    parser.add_argument(
        "--dataset",
        default="HuggingFaceFW/fineweb",
        help='HF dataset ID (default: "HuggingFaceFW/fineweb")',
    )
    parser.add_argument("--config", default=None, help="Optional dataset config name.")
    parser.add_argument("--split", default="train", help='Split name (default: "train")')
    parser.add_argument(
        "--text-field",
        default="text",
        help='Field containing text (default: "text")',
    )
    parser.add_argument(
        "--out",
        default="data/fineweb_subset.txt",
        help="Output text file path",
    )
    parser.add_argument("--max-docs", type=int, default=50_000, help="Max documents to write")
    parser.add_argument("--min-chars", type=int, default=200, help="Skip docs shorter than this")
    parser.add_argument("--max-chars", type=int, default=20_000, help="Truncate docs longer than this")
    args = parser.parse_args()

    # Imported here so importing vulcan_lm doesn't require HF deps at import time in some workflows.
    from datasets import load_dataset  # type: ignore
    from tqdm import tqdm  # type: ignore

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds_kwargs = {"split": args.split, "streaming": True}
    if args.config:
        ds = load_dataset(args.dataset, args.config, **ds_kwargs)
    else:
        ds = load_dataset(args.dataset, **ds_kwargs)

    written = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for ex in tqdm(ds, desc="Writing docs"):
            text = ex.get(args.text_field, "")
            if not isinstance(text, str):
                continue
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if len(text) < args.min_chars:
                continue
            if len(text) > args.max_chars:
                text = text[: args.max_chars]

            f.write(text)
            f.write("\n\n")  # doc separator
            written += 1
            if written >= args.max_docs:
                break

    print(f"Wrote {written} documents to {out_path}")


if __name__ == "__main__":
    main()

