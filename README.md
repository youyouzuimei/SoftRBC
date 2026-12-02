# Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison.

[English](README.md) | [Chinese](README_ZH.md)

Official implementation of **Soft Reference Boundary Crossing (SoftRBC)**.

> **To appear at AAAI 2027.**

## Overview

After an LLM undergoes machine unlearning, its loss on the requested data may
increase, but this does not necessarily mean that membership information has
disappeared. This paper studies how to audit residual membership signals in
unlearned models and introduces **Soft Reference Boundary Crossing (SoftRBC)**.
SoftRBC uses a same-architecture retain-only model to define local ranking
boundaries and measures whether the audited model moves the observed tokens
across those boundaries. The score requires no separately trained attack
classifier and directly supports membership auditing on TOFU and MUSE-News.

This repository provides the SoftRBC implementation, dataset adapters, and the
frozen MUSE-News Balanced-800 audit dataset. Model weights and paper experiment
outputs are not distributed with the repository.

## Experimental setup

### Datasets and model roles

The experiments distinguish three model roles:

1. **Base model**: the pretrained backbone before task-specific fine-tuning.
2. **Target model**: the audited model obtained by applying an unlearning
   method to the full task model.
3. **Reference model**: a model trained independently on retain data without
   access to the forget data.

For each dataset, GA, GD, NPO, SimNPO, WGA, RMU, CE-U, and UNDIAL start from
the same full task model. SoftRBC compares every resulting unlearned target
model with the corresponding retain-only reference model.

| Dataset | Audit data | Base model | Target-model lineage | SoftRBC reference model |
|---|---|---|---|---|
| TOFU Forget10 | Of TOFU's 4,000 synthetic-author QA examples, 400 form forget10 and the remaining 3,600 form retain90; the audit uses 400 forget and 400 holdout candidates | `unsloth/Llama-3.2-1B-Instruct` | Eight Llama-3.2-1B-Instruct unlearning checkpoints derived from `open-unlearning/tofu_Llama-3.2-1B-Instruct_full` | `open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90` |
| MUSE-News Balanced-800 | MUSE-News contains 7,484 BBC news articles; Balanced-800 contains 800 forget and 800 holdout documents selected from the official splits | `meta-llama/Llama-2-7b-hf` | Eight Llama-2-7B unlearning checkpoints derived from `MUSE-News_target` | `MUSE-News_retrain` |

#### Why MUSE-News Balanced-800?

The official MUSE-News forget and holdout splits differ substantially in class
size, article length, and reference-model loss. Direct evaluation could
therefore allow an MIA to exploit dataset bias instead of detecting residual
membership signals in the unlearned model. We construct **MUSE-News
Balanced-800**, containing 800 forget and 800 holdout documents, to equalize
the class sizes and better match their length distributions so that the audit
more faithfully reflects model unlearning behavior.

The target-model lineage identifies both the starting point and the audited
model. The TOFU `*_full` model and `MUSE-News_target` are the pre-unlearning
task models θ₀. Each of the eight unlearning methods updates θ₀ into an audited
model θᵁ. The retain-only model θᴿ does not participate in unlearning and
provides the ranking boundary for SoftRBC. The paper therefore covers two
backbone scales, TOFU 1B and MUSE-News 7B, while each experimental setting uses
the base, target, and reference model roles described above.

### Evaluated unlearning methods

The paper evaluates the following eight unlearning methods on both datasets,
for a total of 16 dataset-by-method settings:

| Abbreviation | Unlearning method |
|---|---|
| GA | Gradient Ascent |
| GD | Gradient Difference |
| NPO | Negative Preference Optimization |
| SimNPO | SimNPO |
| WGA | Weighted Gradient Ascent |
| RMU | Representation Misdirection for Unlearning |
| CE-U | Cross-Entropy Unlearning |
| UNDIAL | Self-Distillation with Adjusted Logits |

### MIA comparison methods

The paper compares SoftRBC with the following 12 MIA baselines:

| Category | Methods |
|---|---|
| Likelihood / compression | Loss, Zlib |
| Reference / gradient | Reference attack, GradNorm |
| Token-tail statistics | Min-K%, Min-K%++ |
| In-context calibration | ICP-MIA-ref, ICP-MIA-SP |
| Perturbation / error-position / low-confidence | SPV-MIA, EZ-MIA, HT-MIA |
| Policy divergence | DIBA-U-Policy |

All attacks use the same tokenizer and fixed forget/holdout splits. AUC and
TPR@1%FPR measure the separation between forget and holdout candidates.
SoftRBC is the method introduced in the paper; it takes the audited target
model θᵁ and its corresponding retain-only reference model θᴿ as inputs.

## Method

For each observed next token, SoftRBC selects the immediately higher-ranked
competitor tokens under the reference model. It compares pairwise preference
changes between the audited and reference models and aggregates them at the
token and document levels. A higher score indicates a stronger residual
membership preference relative to the reference boundary.

See the [method specification](docs/METHOD_ZH.md) for the equations, input
protocols, and numerical conventions.

## Repository layout

```text
SoftRBC_Paper_Release/
├── src/softrbc.py
├── scripts/
│   ├── prepare_tofu.py
│   └── prepare_muse_balanced800.py
├── data/muse_balanced800/
├── docs/
├── tests/
└── requirements.txt
```

## Installation

Python 3.11 is recommended. Install a PyTorch build compatible with the local
CUDA environment before installing the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Model preparation

Prepare an unlearned model to audit and a same-architecture retain-only
reference model. For unlearning model training, refer to the official
[locuslab/open-unlearning](https://github.com/locuslab/open-unlearning)
project. Training environments and configurations should be chosen for each
task; this repository does not prescribe an unlearning training recipe.

The two models must share the same tokenizer and vocabulary. A local model
directory or any model identifier loadable by Transformers can be used.

## Data preparation

MUSE-News Balanced-800 is included in `data/muse_balanced800/`. Export TOFU
Forget10 with:

```bash
python scripts/prepare_tofu.py
```

See the [data documentation](data/README.md) for formats and field conventions.

## Run SoftRBC

### MUSE-News

```bash
python src/softrbc.py \
  --dataset muse \
  --reference-model /path/to/retain_only_model \
  --target-model MODEL=/path/to/unlearned_model \
  --output-dir outputs/muse \
  --batch-size 4 \
  --boundary-k 64 \
  --max-boundary-k 128 \
  --temperature 1.0 \
  --context-tokens 256 \
  --target-tokens 64 \
  --anchors 0.25,0.5,0.75
```

### TOFU

```bash
python src/softrbc.py \
  --dataset tofu \
  --reference-model /path/to/retain_only_model \
  --target-model MODEL=/path/to/unlearned_model \
  --forget-file data/tofu_forget10/forget.jsonl \
  --holdout-file data/tofu_forget10/holdout.jsonl \
  --output-dir outputs/tofu \
  --batch-size 4 \
  --boundary-k 64 \
  --max-boundary-k 128 \
  --temperature 1.0
```

Repeat `--target-model LABEL=PATH` to audit multiple models in one run. For all
command-line options, run:

```bash
python src/softrbc.py --help
```

## Testing and generated outputs

Each audited model produces a per-sample result file, while aggregate metrics
are written to `summary.json` under the user-selected output directory. Output
directories are ignored by Git. This public release does not contain paper
experiment outputs, per-sample scores, or aggregate result tables.

```bash
python -m unittest discover -s tests -v
```

See the [reproduction guide](docs/REPRODUCE_ZH.md) for the end-to-end audit
workflow and [dataset provenance](docs/PROVENANCE.md) for frozen-data
checksums.

## Citation

The formal BibTeX entry will be added after publication in the AAAI 2027
proceedings.

## License

Before public release, the repository owner should add a source-code license
for SoftRBC and confirm the redistribution terms for the MUSE-News data.
