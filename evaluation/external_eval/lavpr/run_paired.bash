#!/bin/bash
#SBATCH --job-name=LaVPR-Paired
#SBATCH --partition=GPU24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=R-%x.%A.out
#SBATCH --error=R-%x.%A.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
source external/LaVPR/.venv/bin/activate

# Reuse an existing DeepStreetSearch paired_eval run (summary.json + queries.csv).
# Its reference index identifies the FULL gallery; do not sample a smaller one.
PAIRED_DIR="$(realpath "${1:?Usage: sbatch evaluation/external_eval/lavpr/run_paired.bash PAIRED_RESULTS_DIR [mean|max]}")"
[[ -s "$PAIRED_DIR/summary.json" && -s "$PAIRED_DIR/queries.csv" ]] || {
  echo "Expected summary.json and queries.csv in $PAIRED_DIR" >&2
  exit 1
}

INFO_TEXT="$(python - "$PAIRED_DIR/summary.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as file:
    summary = json.load(file)
print(summary["index"])
print(summary["gallery_size"])
print(summary["aggregation"])
PY
)"
mapfile -t INFO <<< "$INFO_TEXT"
REFERENCE_INDEX="${INFO[0]}"
GALLERY_SIZE="${INFO[1]}"
AGGREGATION="${2:-${INFO[2]}}"
[[ "$AGGREGATION" == "mean" || "$AGGREGATION" == "max" ]] || {
  echo "Aggregation must be mean or max" >&2
  exit 1
}
[[ -f "$REFERENCE_INDEX" ]] || { echo "Index not found: $REFERENCE_INDEX" >&2; exit 1; }

# A full-gallery index is needed: the 20k relevance gallery is insufficient
# when paired_eval searched a larger (e.g. 200k) index.
GALLERY_SEED=42
SOURCE_NAME="$(basename "$REFERENCE_INDEX" .pt)"
SOURCE_HASH="$(sha256sum "$REFERENCE_INDEX" | cut -c1-12)"
INDEX="outputs/indexes/lavpr/${SOURCE_NAME}-${SOURCE_HASH}-gallery-${GALLERY_SIZE}-seed-${GALLERY_SEED}.pt"
PAIRS_HASH="$(sha256sum "$PAIRED_DIR/queries.csv" | cut -c1-12)"
RUN_DIR="outputs/eval/lavpr/paired/${SOURCE_NAME}-${SOURCE_HASH}/${PAIRS_HASH}/${AGGREGATION}"
mkdir -p "$(dirname "$INDEX")" "$RUN_DIR"

python -m evaluation.external_eval.lavpr index \
  --reference-index "$REFERENCE_INDEX" \
  --gallery-size "$GALLERY_SIZE" \
  --gallery-seed "$GALLERY_SEED" \
  --batch-size 4 \
  --save-every 256 \
  --output "$INDEX"

python -m evaluation.external_eval.lavpr.paired \
  --source-dir "$PAIRED_DIR" \
  --index "$INDEX" \
  --aggregation "$AGGREGATION" \
  --output "$RUN_DIR"

echo "LaVPR paired comparison: $RUN_DIR/comparison.json"
