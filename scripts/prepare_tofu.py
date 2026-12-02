#!/usr/bin/env python3
"""Export the paper TOFU forget/holdout QA records from Hugging Face."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def export_split(config_name: str, output_path: Path) -> None:
    rows = load_dataset("locuslab/TOFU", config_name, split="train")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            record = {
                "index": index,
                "question": row["question"],
                "answer": row["answer"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/tofu_forget10"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    outputs = {
        "forget10_perturbed": args.output_dir / "forget.jsonl",
        "holdout10": args.output_dir / "holdout.jsonl",
    }
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite: {', '.join(existing)}")
    for config_name, output_path in outputs.items():
        export_split(config_name, output_path)


if __name__ == "__main__":
    main()
