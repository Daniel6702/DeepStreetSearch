# Text-to-location evaluation

Use the final checkpoint and a preprocessed gallery. Run from the repository root. Index and retrieval must use identical dataset, seed, grid, checkpoint and requested gallery count.

```bash
python -m evaluation.text_location_eval index --checkpoint checkpoints/deepstreetsearch.pt \
    --dataset datasets/test --num-images 20000 --output outputs/reference.pt
python -m evaluation.text_location_eval retrieve --checkpoint checkpoints/deepstreetsearch.pt \
    --dataset datasets/test --num-images 20000 --index outputs/reference.pt \
    --output outputs/retrieval.json
python -m evaluation.text_location_eval judge --retrieval outputs/retrieval.json --output outputs/judge
python -m evaluation.text_location_eval metrics --retrieval outputs/retrieval.json \
    --analysis outputs/judge/query_analysis.jsonl --judgments outputs/judge/judgments.jsonl \
    --output outputs/judge
```

The default is Weighted Max. To reproduce the final comparison in Table 2, run retrieval separately with `--aggregation mean`, `max`, and `weighted_max`; use the original semantic-token mix if known (`--semantic-token-mix`, default 0.3). Save each run to a separate output directory. The supplied 100-query JSONL is the default evaluation set. Qwen relevance judging requires vLLM; the metrics stage does not.

For paired recall on an independent held-out dataset:

```bash
python -m evaluation.text_location_eval.paired_eval --checkpoint checkpoints/deepstreetsearch.pt \
    --index outputs/reference.pt --dataset datasets/test --train-dataset datasets/train \
    --output outputs/paired
```

For mixed 200k galleries, pass the prepared mixed dataset to indexing and retrieval, then the held-out metadata and descriptions to paired evaluation. `--positive-ids` selects the same held-out positives across galleries. The paired evaluator verifies external training/test separation.
