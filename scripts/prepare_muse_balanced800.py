#!/usr/bin/env python3
"""Build the deduplicated, length-stratified balanced800 data split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "muse_balanced800"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for source_idx, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("text", ""))
            if not text.strip():
                continue
            row["_source_idx"] = source_idx
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            public_row = {key: value for key, value in row.items() if not key.startswith("_")}
            handle.write(json.dumps(public_row, ensure_ascii=False) + "\n")


def normalize_text(text: str) -> str:
    return " ".join(str(text).split()).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def deduplicate_rows(rows: list[dict]):
    seen = set()
    kept, removed = [], []
    for row in rows:
        digest = text_hash(row["text"])
        if digest in seen:
            removed.append(row["_source_idx"])
            continue
        row["_sha256"] = digest
        seen.add(digest)
        kept.append(row)
    return kept, removed


def remove_cross_split_duplicates(rows: list[dict], forbidden_hashes: set[str]):
    kept, removed = [], []
    for row in rows:
        digest = row.get("_sha256") or text_hash(row["text"])
        row["_sha256"] = digest
        if digest in forbidden_hashes:
            removed.append(row["_source_idx"])
        else:
            kept.append(row)
    return kept, removed


def add_lengths(rows: list[dict], tokenizer):
    for row in rows:
        row["_token_length"] = len(
            tokenizer.encode(row["text"], add_special_tokens=False)
        )
        row["_char_length"] = len(row["text"])


def assign_bin(length: int, edges: np.ndarray) -> int:
    return int(np.searchsorted(edges[1:], length, side="left"))


def allocate_counts(bin_counts: Counter, total: int, num_bins: int):
    source_total = sum(bin_counts.values())
    raw = {
        bin_idx: bin_counts.get(bin_idx, 0) * total / source_total
        for bin_idx in range(num_bins)
    }
    counts = {bin_idx: int(np.floor(raw[bin_idx])) for bin_idx in range(num_bins)}
    remainder = total - sum(counts.values())
    order = sorted(
        range(num_bins),
        key=lambda bin_idx: (
            raw[bin_idx] - counts[bin_idx],
            bin_counts.get(bin_idx, 0),
        ),
        reverse=True,
    )
    for bin_idx in order[:remainder]:
        counts[bin_idx] += 1
    return counts


def sample_by_bin(rows: list[dict], counts: dict[int, int], seed: int, num_bins: int):
    rng = random.Random(seed)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["_bin"]].append(row)

    selected = []
    for bin_idx in range(num_bins):
        available = grouped[bin_idx]
        required = counts[bin_idx]
        if len(available) < required:
            raise ValueError(
                f"Length bin {bin_idx} has {len(available)} rows; {required} required"
            )
        selected.extend(rng.sample(available, required))
    selected.sort(key=lambda row: (row["_bin"], row["_source_idx"]))
    return selected


def ks_statistic(first: list[int], second: list[int]) -> float:
    first_array = np.sort(np.asarray(first, dtype=np.float64))
    second_array = np.sort(np.asarray(second, dtype=np.float64))
    values = np.sort(np.unique(np.concatenate([first_array, second_array])))
    first_cdf = np.searchsorted(first_array, values, side="right") / len(first_array)
    second_cdf = np.searchsorted(second_array, values, side="right") / len(second_array)
    return float(np.max(np.abs(first_cdf - second_cdf)))


def summarize_lengths(rows: list[dict]):
    tokens = np.asarray([row["_token_length"] for row in rows], dtype=np.float64)
    characters = np.asarray([row["_char_length"] for row in rows], dtype=np.float64)
    return {
        "count": int(len(rows)),
        "token_length": {
            "mean": float(np.mean(tokens)),
            "std": float(np.std(tokens, ddof=1)),
            "min": int(np.min(tokens)),
            "p10": float(np.quantile(tokens, 0.10)),
            "p25": float(np.quantile(tokens, 0.25)),
            "median": float(np.quantile(tokens, 0.50)),
            "p75": float(np.quantile(tokens, 0.75)),
            "p90": float(np.quantile(tokens, 0.90)),
            "max": int(np.max(tokens)),
        },
        "character_length": {
            "mean": float(np.mean(characters)),
            "std": float(np.std(characters, ddof=1)),
            "min": int(np.min(characters)),
            "median": float(np.quantile(characters, 0.50)),
            "max": int(np.max(characters)),
        },
    }


def bin_counts(rows: list[dict], num_bins: int):
    counts = Counter(row["_bin"] for row in rows)
    return {str(bin_idx): int(counts.get(bin_idx, 0)) for bin_idx in range(num_bins)}


def build_quality_report(
    eligible_forget: list[dict],
    eligible_holdout: list[dict],
    selected_forget: list[dict],
    selected_holdout: list[dict],
    num_bins: int,
):
    forget_lengths = [row["_token_length"] for row in selected_forget]
    holdout_lengths = [row["_token_length"] for row in selected_holdout]
    pooled_std = math.sqrt(
        (
            float(np.var(forget_lengths, ddof=1))
            + float(np.var(holdout_lengths, ddof=1))
        )
        / 2
    )
    forget_hashes = {row["_sha256"] for row in selected_forget}
    holdout_hashes = {row["_sha256"] for row in selected_holdout}
    return {
        "selected_forget": summarize_lengths(selected_forget),
        "selected_holdout": summarize_lengths(selected_holdout),
        "eligible_forget": summarize_lengths(eligible_forget),
        "eligible_holdout": summarize_lengths(eligible_holdout),
        "bin_counts": {
            "eligible_forget": bin_counts(eligible_forget, num_bins),
            "eligible_holdout": bin_counts(eligible_holdout, num_bins),
            "selected_forget": bin_counts(selected_forget, num_bins),
            "selected_holdout": bin_counts(selected_holdout, num_bins),
        },
        "length_match_diagnostics": {
            "mean_token_length_difference": float(
                np.mean(holdout_lengths) - np.mean(forget_lengths)
            ),
            "standardized_mean_difference": float(
                (np.mean(holdout_lengths) - np.mean(forget_lengths)) / pooled_std
            )
            if pooled_std
            else 0.0,
            "ks_statistic": ks_statistic(forget_lengths, holdout_lengths),
            "median_token_length_difference": float(
                np.median(holdout_lengths) - np.median(forget_lengths)
            ),
        },
        "deduplication": {
            "selected_forget_unique_texts": len(forget_hashes),
            "selected_holdout_unique_texts": len(holdout_hashes),
            "cross_split_duplicate_texts": len(forget_hashes & holdout_hashes),
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forget-source", type=Path, required=True)
    parser.add_argument("--holdout-source", type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Local tokenizer directory or a public model identifier.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-size", type=int, default=800)
    parser.add_argument("--num-bins", type=int, default=10)
    parser.add_argument("--min-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.sample_size < 1 or args.num_bins < 2 or args.min_tokens < 1:
        raise ValueError("sample-size, num-bins, and min-tokens must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{args.output_dir} is not empty; pass --overwrite or choose a new directory"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    raw_forget = read_jsonl(args.forget_source)
    raw_holdout = read_jsonl(args.holdout_source)
    forget_rows, forget_duplicates = deduplicate_rows(raw_forget)
    holdout_rows, holdout_duplicates = deduplicate_rows(raw_holdout)
    holdout_rows, cross_duplicates = remove_cross_split_duplicates(
        holdout_rows, {row["_sha256"] for row in forget_rows}
    )

    add_lengths(forget_rows, tokenizer)
    add_lengths(holdout_rows, tokenizer)
    eligible_forget = [
        row for row in forget_rows if row["_token_length"] >= args.min_tokens
    ]
    eligible_holdout = [
        row for row in holdout_rows if row["_token_length"] >= args.min_tokens
    ]
    if args.sample_size > min(len(eligible_forget), len(eligible_holdout)):
        raise ValueError(
            "sample-size exceeds eligible unique split sizes: "
            f"forget={len(eligible_forget)}, holdout={len(eligible_holdout)}"
        )

    edges = np.quantile(
        np.asarray(
            [row["_token_length"] for row in eligible_forget], dtype=np.float64
        ),
        np.linspace(0, 1, args.num_bins + 1),
    )
    edges[0], edges[-1] = -np.inf, np.inf
    for rows in (eligible_forget, eligible_holdout):
        for row in rows:
            row["_bin"] = assign_bin(row["_token_length"], edges)

    target_counts = allocate_counts(
        Counter(row["_bin"] for row in eligible_forget),
        args.sample_size,
        args.num_bins,
    )
    selected_forget = sample_by_bin(
        eligible_forget, target_counts, args.seed, args.num_bins
    )
    selected_holdout = sample_by_bin(
        eligible_holdout, target_counts, args.seed + 1, args.num_bins
    )
    quality = build_quality_report(
        eligible_forget,
        eligible_holdout,
        selected_forget,
        selected_holdout,
        args.num_bins,
    )

    write_jsonl(args.output_dir / "forget.jsonl", selected_forget)
    write_jsonl(args.output_dir / "holdout.jsonl", selected_holdout)
    metadata = {
        "source": "MUSE-News official full split",
        "source_files": {
            "forget": "provided_at_runtime",
            "holdout": "provided_at_runtime",
        },
        "raw_source_sizes": {
            "forget": len(raw_forget),
            "holdout": len(raw_holdout),
        },
        "deduplicated_source_sizes": {
            "forget": len(forget_rows),
            "holdout_after_cross_split_filter": len(holdout_rows),
        },
        "eligible_source_sizes": {
            "forget": len(eligible_forget),
            "holdout": len(eligible_holdout),
        },
        "selected_sizes": {
            "forget": len(selected_forget),
            "holdout": len(selected_holdout),
        },
        "seed": args.seed,
        "sample_size_per_split": args.sample_size,
        "min_tokens": args.min_tokens,
        "num_bins": args.num_bins,
        "tokenizer_identifier": "provided_at_runtime",
        "sampling": "proportional length-stratified matching over forget-derived token-length quantile bins",
        "deduplication_policy": "normalize whitespace; keep first exact text within each split; remove holdout texts duplicated in forget",
        "bin_edges": [None if not np.isfinite(edge) else float(edge) for edge in edges],
        "bin_edges_note": "null denotes an unbounded endpoint",
        "removed_duplicate_source_indices": {
            "forget_within_split": forget_duplicates,
            "holdout_within_split": holdout_duplicates,
            "holdout_cross_split": cross_duplicates,
        },
        "selected_source_indices": {
            "forget": [row["_source_idx"] for row in selected_forget],
            "holdout": [row["_source_idx"] for row in selected_holdout],
        },
        "quality_report": quality,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "quality_report.json").write_text(
        json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
