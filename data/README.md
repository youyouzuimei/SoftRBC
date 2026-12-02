# Data

- `muse_balanced800/` is the paper's frozen 800 forget / 800 holdout split.
- TOFU data is intentionally not duplicated here. Run
  `python scripts/prepare_tofu.py` to create `data/tofu_forget10/` from the
  public `locuslab/TOFU` dataset. The paper uses `forget10_perturbed` and
  `holdout10`, scoring each row's original `answer` field.

Model checkpoints are not included. Supply the audited checkpoint and the
same-architecture retain-only reference model at runtime.
