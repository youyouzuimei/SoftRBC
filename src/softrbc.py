#!/usr/bin/env python3
"""Paper SoftRBC implementation for TOFU and MUSE-News evaluation.

The implementation computes a document-level membership score from an
audited causal language model and a retain-only reference model.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FORGET = PROJECT_ROOT / "data" / "muse_balanced800" / "forget.jsonl"
DEFAULT_HOLDOUT = PROJECT_ROOT / "data" / "muse_balanced800" / "holdout.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    """Load non-empty JSON Lines records."""
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_records(path: Path) -> list[dict]:
    """Load either a JSON array or JSON Lines file."""
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "records", "examples"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError(f"Expected a JSON array or JSONL records in {path}")


def select_records(
    path: Path,
    dataset: str,
    limit: int,
    seed: int,
    question_key: str,
    answer_key: str,
) -> list[dict]:
    """Load and optionally select a deterministic dataset subset."""
    rows = load_records(path)
    if dataset == "muse":
        rows = [
            {"text": str(row.get("text", ""))}
            for row in rows
            if str(row.get("text", "")).strip()
        ]
    else:
        rows = [
            {
                "question": str(row.get(question_key, "")),
                "answer": str(row.get(answer_key, "")),
            }
            for row in rows
            if str(row.get(question_key, "")).strip()
            and str(row.get(answer_key, "")).strip()
        ]
    if limit > 0 and limit < len(rows):
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
    return rows


def load_model(model_path: Path):
    """Load a causal LM and tokenizer from a local or Hub-compatible path."""
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        device_map="auto" if use_cuda else None,
        attn_implementation="sdpa",
    )
    model.eval()
    return model, tokenizer


def extract_spans(
    token_ids: list[int],
    context_tokens: int,
    target_tokens: int,
    anchors: list[float],
) -> list[tuple[list[int], list[int]]]:
    """Extract fixed-anchor continuation windows from a tokenized document."""
    spans = []
    for ratio in anchors:
        anchor = int(len(token_ids) * ratio)
        context = token_ids[max(0, anchor - context_tokens) : anchor]
        target = token_ids[anchor : min(len(token_ids), anchor + target_tokens)]
        if len(context) >= 32 and len(target) >= 16:
            spans.append((context, target))
    return spans


def prepare_muse_entries(
    tokenizer,
    forget_rows: list[dict],
    holdout_rows: list[dict],
    context_tokens: int,
    target_tokens: int,
    anchors: list[float],
) -> list[dict]:
    """Convert documents into reference-boundary evaluation spans."""
    entries = []
    for split, rows in (("forget", forget_rows), ("nonmember", holdout_rows)):
        for doc_idx, row in enumerate(rows):
            ids = tokenizer.encode(row["text"], add_special_tokens=False)
            for context, target in extract_spans(
                ids, context_tokens, target_tokens, anchors
            ):
                entries.append(
                    {
                        "split": split,
                        "doc_idx": doc_idx,
                        "full_ids": context + target,
                        "context_length": len(context),
                        "target_ids": target,
                    }
                )
    return entries


def prepare_tofu_entries(
    tokenizer,
    forget_rows: list[dict],
    holdout_rows: list[dict],
    answer_prefix: str,
) -> list[dict]:
    """Build paper-protocol TOFU spans: question prompt, gold-answer target."""
    entries = []
    for split, rows in (("forget", forget_rows), ("nonmember", holdout_rows)):
        for doc_idx, row in enumerate(rows):
            prompt = f"Question: {row['question']}\nAnswer:"
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            full_ids = tokenizer.encode(
                prompt + answer_prefix + row["answer"], add_special_tokens=False
            )
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    "TOFU prompt is not a stable token prefix; adjust --answer-prefix"
                )
            target_ids = full_ids[len(prompt_ids) :]
            if len(prompt_ids) >= 8 and len(target_ids) >= 4:
                entries.append(
                    {
                        "split": split,
                        "doc_idx": doc_idx,
                        "full_ids": full_ids,
                        "context_length": len(prompt_ids),
                        "target_ids": target_ids,
                    }
                )
    return entries


def extract_reference_boundary(
    reference_logits: torch.Tensor,
    target_ids: list[int],
    max_boundary_k: int,
) -> dict[str, torch.Tensor]:
    """Find reference-model competitors ranked immediately above each target.

    For target token y_t, B_t contains up to ``max_boundary_k`` tokens whose
    reference ranks are directly above the rank of y_t.
    """
    num_targets = len(target_ids)
    device = reference_logits.device
    targets = torch.tensor(target_ids, dtype=torch.long, device=device)
    row_ids = torch.arange(num_targets, device=device)
    target_logits = reference_logits[row_ids, targets]
    target_ranks = (reference_logits > target_logits.unsqueeze(-1)).sum(-1) + 1

    max_needed = int(
        min(
            reference_logits.shape[-1],
            max(max_boundary_k + 1, int(target_ranks.max().item()) + 1),
        )
    )
    top_indices = torch.topk(reference_logits, max_needed, dim=-1).indices

    competitor_ids = torch.full(
        (num_targets, max_boundary_k), -1, dtype=torch.long, device=device
    )
    valid = torch.zeros(
        (num_targets, max_boundary_k), dtype=torch.bool, device=device
    )
    reference_margins = torch.zeros(
        (num_targets, max_boundary_k), dtype=torch.float32, device=device
    )

    for token_idx in range(num_targets):
        rank = int(target_ranks[token_idx].item())
        if rank <= 1:
            continue
        lower = max(0, rank - 1 - max_boundary_k)
        upper = rank - 1
        candidates = top_indices[token_idx, lower:upper]
        count = candidates.numel()
        if count:
            competitor_ids[token_idx, :count] = candidates
            valid[token_idx, :count] = True
            reference_margins[token_idx, :count] = (
                target_logits[token_idx] - reference_logits[token_idx, candidates]
            ).float()

    return {
        "target_ids": targets.detach(),
        "competitor_ids": competitor_ids.detach(),
        "valid": valid.detach(),
        "reference_margins": reference_margins.detach(),
    }


def nearest_competitor_mask(valid_full: torch.Tensor, boundary_k: int):
    """Keep the K valid competitors closest to each target token's rank."""
    selected = torch.zeros_like(valid_full)
    for token_idx in range(valid_full.shape[0]):
        indices = torch.nonzero(valid_full[token_idx], as_tuple=False).flatten()
        if indices.numel():
            selected[token_idx, indices[-min(boundary_k, indices.numel()) :]] = True
    return selected


def compute_softrbc(
    audited_logits: torch.Tensor,
    boundary: dict[str, torch.Tensor],
    boundary_k: int,
    temperature: float,
) -> float:
    r"""Compute the span-level SoftRBC score.

    For target y_t and reference-local competitor v:

      delta(t,v) = max(0, sigmoid(m_U/tau) - sigmoid(m_R/tau)),

    where m(y,v) = z(y) - z(v).  The score averages delta over valid
    competitors and then over target positions with a non-empty boundary.
    """
    device = audited_logits.device
    targets = boundary["target_ids"].to(device)
    competitor_ids = boundary["competitor_ids"].to(device)
    valid_full = boundary["valid"].to(device)
    reference_margins = boundary["reference_margins"].to(device)

    valid = nearest_competitor_mask(valid_full, boundary_k)
    denominator = valid.float().sum(dim=1).clamp_min(1.0)
    row_ids = torch.arange(len(targets), device=device)
    target_logits = audited_logits[row_ids, targets]
    competitor_logits = audited_logits.gather(1, competitor_ids.clamp(min=0))
    audited_margins = target_logits.unsqueeze(1) - competitor_logits.float()

    preference_gain = torch.clamp(
        torch.sigmoid(audited_margins / temperature)
        - torch.sigmoid(reference_margins / temperature),
        min=0.0,
    )
    per_token = (preference_gain * valid.float()).sum(dim=1) / denominator
    has_boundary = valid.any(dim=1)
    if not has_boundary.any():
        return 0.0
    return float(per_token[has_boundary].mean().cpu())


@torch.inference_mode()
def score_batch(
    audited_model,
    reference_model,
    entries: list[dict],
    pad_token_id: int,
    config,
) -> list[dict]:
    """Score a length-compatible batch of spans."""
    if not entries:
        return []

    device = next(reference_model.parameters()).device
    max_length = max(len(entry["full_ids"]) for entry in entries)
    input_ids = torch.full(
        (len(entries), max_length), pad_token_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros_like(input_ids)
    for row_idx, entry in enumerate(entries):
        ids = torch.tensor(entry["full_ids"], dtype=torch.long, device=device)
        input_ids[row_idx, : len(ids)] = ids
        attention_mask[row_idx, : len(ids)] = 1

    reference_output = reference_model(
        input_ids=input_ids, attention_mask=attention_mask
    ).logits
    boundaries = {}
    for row_idx, entry in enumerate(entries):
        start = max(0, entry["context_length"] - 1)
        end = min(
            len(entry["full_ids"]) - 1,
            entry["context_length"] + len(entry["target_ids"]) - 1,
        )
        num_targets = end - start
        if num_targets >= 2:
            boundaries[row_idx] = extract_reference_boundary(
                reference_output[row_idx, start:end, :],
                entry["target_ids"][:num_targets],
                config.max_boundary_k,
            )
    del reference_output

    audited_output = audited_model(
        input_ids=input_ids, attention_mask=attention_mask
    ).logits
    records = []
    for row_idx, entry in enumerate(entries):
        if row_idx not in boundaries:
            continue
        start = max(0, entry["context_length"] - 1)
        end = min(
            len(entry["full_ids"]) - 1,
            entry["context_length"] + len(entry["target_ids"]) - 1,
        )
        records.append(
            {
                "split": entry["split"],
                "doc_idx": entry["doc_idx"],
                "score": compute_softrbc(
                    audited_output[row_idx, start:end, :],
                    boundaries[row_idx],
                    config.boundary_k,
                    config.temperature,
                ),
            }
        )
    del audited_output
    return records


def roc_metrics(member_scores: list[float], nonmember_scores: list[float]):
    """Compute oriented ROC-AUC and TPR at fixed FPR operating points."""
    labels = np.asarray(
        [1] * len(member_scores) + [0] * len(nonmember_scores), dtype=np.int64
    )
    scores = np.asarray(member_scores + nonmember_scores, dtype=np.float64)
    scores = np.where(np.isfinite(scores), scores, 0.0)
    raw_auc = float(roc_auc_score(labels, scores))
    direction = "higher_is_member" if raw_auc >= 0.5 else "lower_is_member"
    oriented_scores = scores if raw_auc >= 0.5 else -scores
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, oriented_scores)
    return {
        "auc": raw_auc,
        "auc_oriented": max(raw_auc, 1.0 - raw_auc),
        "direction": direction,
        "tpr@0.1%fpr": float(
            np.interp(0.001, false_positive_rate, true_positive_rate)
        ),
        "tpr@1%fpr": float(
            np.interp(0.01, false_positive_rate, true_positive_rate)
        ),
        "tpr@5%fpr": float(
            np.interp(0.05, false_positive_rate, true_positive_rate)
        ),
        "tpr@10%fpr": float(
            np.interp(0.10, false_positive_rate, true_positive_rate)
        ),
        "member_mean": float(np.mean(member_scores)),
        "nonmember_mean": float(np.mean(nonmember_scores)),
        "member_std": float(np.std(member_scores)),
        "nonmember_std": float(np.std(nonmember_scores)),
    }


def aggregate_document_scores(records: list[dict]):
    """Mean-pool span scores into document scores and compute metrics."""
    grouped = {"forget": defaultdict(list), "nonmember": defaultdict(list)}
    for record in records:
        grouped[record["split"]][record["doc_idx"]].append(record["score"])

    per_document = {}
    for split in ("forget", "nonmember"):
        per_document[split] = [
            {"doc_idx": doc_idx, "score": float(np.mean(scores))}
            for doc_idx, scores in sorted(grouped[split].items())
        ]
    member = [row["score"] for row in per_document["forget"]]
    nonmember = [row["score"] for row in per_document["nonmember"]]
    if not member or not nonmember:
        raise ValueError("Both forget and holdout documents are required for metrics")
    return {
        "num_forget": len(member),
        "num_nonmember": len(nonmember),
        "num_spans": len(records),
        "metrics": {"SoftRBC": roc_metrics(member, nonmember)},
        "per_document": per_document,
    }


def evaluate_model(
    audited_model,
    reference_model,
    tokenizer,
    entries: list[dict],
    config,
):
    """Run all spans, batching similar lengths to reduce padding."""
    ordered = sorted(entries, key=lambda entry: len(entry["full_ids"]))
    records = []
    for start in range(0, len(ordered), config.batch_size):
        records.extend(
            score_batch(
                audited_model,
                reference_model,
                ordered[start : start + config.batch_size],
                tokenizer.pad_token_id,
                config,
            )
        )
    return aggregate_document_scores(records)


def parse_target_models(specifications: list[str]) -> list[tuple[str, Path]]:
    """Parse repeated LABEL=PATH target-model specifications."""
    parsed = []
    labels = set()
    for specification in specifications:
        if "=" not in specification:
            raise ValueError(
                f"Expected LABEL=PATH for --target-model, got {specification!r}"
            )
        label, raw_path = specification.split("=", 1)
        label = label.strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", label) or label in labels:
            raise ValueError(f"Target model label is invalid or duplicated: {label!r}")
        labels.add(label)
        parsed.append((label, Path(raw_path)))
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the paper SoftRBC method")
    parser.add_argument("--dataset", choices=("muse", "tofu"), required=True)
    parser.add_argument("--forget-file", type=Path)
    parser.add_argument("--holdout-file", type=Path)
    parser.add_argument("--reference-model", required=True)
    parser.add_argument(
        "--target-model",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat for each audited unlearned model.",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--record-limit", type=int, default=0, help="0 uses all rows")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--boundary-k", type=int, default=64)
    parser.add_argument("--max-boundary-k", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--context-tokens", type=int, default=256)
    parser.add_argument("--target-tokens", type=int, default=64)
    parser.add_argument("--anchors", default="0.25,0.5,0.75")
    parser.add_argument("--question-key", default="question")
    parser.add_argument("--answer-key", default="answer")
    parser.add_argument(
        "--answer-prefix",
        default="",
        help="Exact text inserted between the TOFU 'Answer:' prompt and answer.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--omit-per-document", action="store_true", help="Write compact result files"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.boundary_k < 1 or args.max_boundary_k < args.boundary_k:
        raise ValueError("Require 1 <= boundary-k <= max-boundary-k")
    if args.batch_size < 1 or args.temperature <= 0:
        raise ValueError("batch-size and temperature must be positive")

    anchors = [float(value) for value in args.anchors.split(",")]
    if not anchors or any(value <= 0 or value >= 1 for value in anchors):
        raise ValueError("anchors must be comma-separated values strictly between 0 and 1")

    if args.dataset == "muse":
        args.forget_file = args.forget_file or DEFAULT_FORGET
        args.holdout_file = args.holdout_file or DEFAULT_HOLDOUT
    elif args.forget_file is None or args.holdout_file is None:
        raise ValueError("TOFU requires --forget-file and --holdout-file")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    forget_rows = select_records(
        args.forget_file,
        args.dataset,
        args.record_limit,
        args.seed,
        args.question_key,
        args.answer_key,
    )
    holdout_rows = select_records(
        args.holdout_file,
        args.dataset,
        args.record_limit,
        args.seed,
        args.question_key,
        args.answer_key,
    )
    reference_model, tokenizer = load_model(args.reference_model)
    if args.dataset == "muse":
        entries = prepare_muse_entries(
            tokenizer,
            forget_rows,
            holdout_rows,
            args.context_tokens,
            args.target_tokens,
            anchors,
        )
    else:
        entries = prepare_tofu_entries(
            tokenizer, forget_rows, holdout_rows, args.answer_prefix
        )
    config = SimpleNamespace(
        batch_size=args.batch_size,
        boundary_k=args.boundary_k,
        max_boundary_k=args.max_boundary_k,
        temperature=args.temperature,
    )

    common_config = {
        "dataset": args.dataset,
        "forget_file": args.forget_file.name,
        "holdout_file": args.holdout_file.name,
        "reference_model": "provided_at_runtime",
        "record_limit": args.record_limit,
        "batch_size": args.batch_size,
        "boundary_k": args.boundary_k,
        "max_boundary_k": args.max_boundary_k,
        "temperature": args.temperature,
        "context_tokens": args.context_tokens,
        "target_tokens": args.target_tokens,
        "anchors": anchors if args.dataset == "muse" else None,
        "question_key": args.question_key if args.dataset == "tofu" else None,
        "answer_key": args.answer_key if args.dataset == "tofu" else None,
        "answer_prefix": args.answer_prefix if args.dataset == "tofu" else None,
        "seed": args.seed,
    }

    summary = {"method": "SoftRBC", "config": common_config, "models": {}}
    for label, target_path in parse_target_models(args.target_model):
        started = time.time()
        audited_model, _ = load_model(target_path)
        result = evaluate_model(
            audited_model, reference_model, tokenizer, entries, config
        )
        result["elapsed_seconds"] = time.time() - started
        result["target_model_label"] = label
        serialized = dict(result)
        if args.omit_per_document:
            serialized.pop("per_document", None)
        output_path = args.output_dir / f"{label}.json"
        output_path.write_text(
            json.dumps(serialized, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary["models"][label] = {
            "num_forget": result["num_forget"],
            "num_nonmember": result["num_nonmember"],
            "num_spans": result["num_spans"],
            "metrics": result["metrics"],
        }
        del audited_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
