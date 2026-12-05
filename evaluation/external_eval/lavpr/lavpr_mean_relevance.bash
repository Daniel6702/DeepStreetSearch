#!/bin/bash
#SBATCH --job-name=LaVPR-Mean
#SBATCH --partition=GPU24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=R-%x.%A.out
#SBATCH --error=R-%x.%A.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"

# Use the EXACT same reference index, gallery size and seed as the previous Max run.
REFERENCE_INDEX="${1:?Usage: sbatch lavpr_mean_relevance.sbatch REFERENCE_INDEX [GALLERY_SIZE] [GALLERY_SEED]}"
GALLERY_SIZE="${2:-20000}"
GALLERY_SEED="${3:-42}"
QUERIES="evaluation/text_location_eval/deepstreetsearch_text_queries_v1.jsonl"

[[ -f "$REFERENCE_INDEX" ]] || { echo "Missing source index: $REFERENCE_INDEX" >&2; exit 1; }
[[ -f "$QUERIES" ]] || { echo "Missing queries: $QUERIES" >&2; exit 1; }

SOURCE_NAME="$(basename "$REFERENCE_INDEX" .pt)"
SOURCE_HASH="$(sha256sum "$REFERENCE_INDEX" | cut -c1-12)"
INDEX="outputs/indexes/lavpr/${SOURCE_NAME}-${SOURCE_HASH}-gallery-${GALLERY_SIZE}-seed-${GALLERY_SEED}.pt"
RUN_DIR="outputs/eval/lavpr/${SOURCE_NAME}-${SOURCE_HASH}/gallery-${GALLERY_SIZE}-seed-${GALLERY_SEED}/mean"
RETRIEVAL="$RUN_DIR/retrieval.json"

# Never rebuild an index: fail if the old LaVPR index cannot be found.
[[ -s "$INDEX" ]] || {
    echo "Existing LaVPR index not found: $INDEX" >&2
    echo "Pass the same reference index, gallery size, and seed as the earlier Max evaluation." >&2
    exit 1
}

mkdir -p "$RUN_DIR"

if [[ ! -s "$RETRIEVAL" ]]; then
    source external/LaVPR/.venv/bin/activate
    python -m evaluation.external_eval.lavpr retrieve \
      --index "$INDEX" \
      --queries "$QUERIES" \
      --aggregation mean \
      --top-k 10 \
      --controls 5 \
      --output "$RETRIEVAL"
else
    echo "Reusing existing Mean retrieval: $RETRIEVAL"
fi

source .venv/bin/activate

RETRIEVAL_HASH="$(sha256sum "$RETRIEVAL" | cut -c1-12)"
JUDGE_DIR="$RUN_DIR/judge-$RETRIEVAL_HASH"
mkdir -p "$JUDGE_DIR"

# Existing Qwen evaluator; if results are partial, it can retry unresolved judgments.
python -m evaluation.text_location_eval judge \
  --retrieval "$RETRIEVAL" \
  --output "$JUDGE_DIR"

python -m evaluation.text_location_eval metrics \
  --retrieval "$RETRIEVAL" \
  --analysis "$JUDGE_DIR/query_analysis.jsonl" \
  --judgments "$JUDGE_DIR/judgments.jsonl" \
  --output "$JUDGE_DIR"

echo "LaVPR Mean evaluation: $JUDGE_DIR"
