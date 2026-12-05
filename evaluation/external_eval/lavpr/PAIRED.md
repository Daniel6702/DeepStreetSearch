# LaVPR paired recall (same gallery and captions as DeepStreetSearch)

Start from a completed **DeepStreetSearch paired evaluation** produced by
`python -m evaluation.text_location_eval.paired_eval`. Its output directory must contain
`summary.json` and `queries.csv`. The latter already records each source panorama
ID and its original description(s), so we do not re-sample prompts or ground truth.

From the DeepStreetSearch repository root:

```bash
sbatch evaluation/external_eval/lavpr/run_paired.bash PATH/TO/EXISTING/PAIRED_RESULTS_DIR max
```

The last argument is optional: if omitted, the script uses the original paired
run's `mean` or `max` aggregation. The Slurm script activates
`external/LaVPR/.venv` and *only* uses LaVPR's pretrained encoders. The source
paired run's index must still be accessible at the path stored in its summary.

The script reuses a valid LaVPR index or builds one containing **every** panorama
from the source paired run's gallery. If the DeepStreetSearch paired run searched
200k panoramas, indexing the 20k relevance gallery is **not** a valid comparison:
LaVPR must index all 200k as well. A new full-gallery index will be built if needed.

Output: `outputs/eval/lavpr/paired/.../{mean|max}/`:

- `queries.csv`: each identical input caption/positive panorama, LaVPR's rank
- `summary.json`: Recall@1/5/10, MRR and per-prompt-group metrics
- `comparison.json`: side-by-side DeepStreetSearch and LaVPR overall metrics

No Qwen judging is involved. The source run's held-out/external label applies
to **DeepStreetSearch training**, not automatically to LaVPR's pretraining.
It is not evidence of train/test independence for LaVPR.

This adapter uses LaVPR's standard BLIP text encoder and six perspective views
of every panorama, aggregated by `mean` or `max`. This is a panorama adaptation
of the original LaVPR single-image retrieval model, not its published benchmark.

Text tokenizer truncation isn't checked by the shared LaVPR text-encoding helper;
`truncated` is kept as `false` for compatibility with the existing CSV format.
