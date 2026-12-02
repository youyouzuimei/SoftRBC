# balanced800 data

`forget.jsonl` and `holdout.jsonl` each contain 800 records with a single
`text` field. They are a deterministic, deduplicated, length-stratified subset
of the official MUSE-News full splits.

The official split contains 889 forget and 3,043 holdout documents. Besides
the class-count imbalance, the two groups have different token-length and
reference-loss distributions. An MIA evaluated directly on that split could
therefore exploit dataset difficulty or document length instead of measuring
how the unlearned model treats forget examples.

Balanced-800 was constructed as follows:

1. Normalize whitespace and remove 31 within-forget duplicates and one
   forget/holdout overlap.
2. Tokenize with the `MUSE-News_retrain` tokenizer and remove documents shorter
   than 128 tokens.
3. Define ten token-length bins from forget-set deciles and apply the same bin
   boundaries to holdout.
4. Sample 800 documents from each class with matching per-bin counts and seed
   42.
5. Freeze the selected source indices for every attack and unlearned model.

Selection uses only token length; it does not access model outputs or MIA
scores. The final mean token lengths are 977.1 for forget and 994.2 for
holdout, with KS 0.0225 and SMD 0.0314. Both files contain 800 unique texts and
have no cross-split overlap. Full indices and selection parameters are recorded
in `metadata.json`; aggregate checks are in `quality_report.json`.

## Privacy and redistribution boundary

The files contain public benchmark news articles. As a property of the source
corpus, article text can mention public and private individuals, reporter
bylines, organizations, locations, and newsroom contact addresses. Those
entities are benchmark content and are not contributor, submitter, machine, or
account metadata. Removing them would change the benchmark and invalidate
reproduction.

This release adds no identity fields to these records. Before a
public release outside confidential review, confirm that redistribution of the
underlying benchmark text is permitted by its current data terms. If direct
redistribution is not permitted, omit the two JSONL files and retain the
selection indices in `metadata.json` so authorized users can rebuild them.
