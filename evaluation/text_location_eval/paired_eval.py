"""Objective text-to-image retrieval: a caption's source panorama is the positive.

Usage: python -m evaluation.text_location_eval.paired_eval --checkpoint ... --index ...
This does not use Qwen, subjective judgments, or the geographic head.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from config import DATASET_PATH, NUM_VIEWS, SIGLIP_MODEL
from .common import write_json


def select_records(records, metadata, count: int, seed: int, train_ids):
    """Select only held-out positives, including from a mixed gallery."""
    overlap = set(metadata).intersection(train_ids)
    if overlap:
        raise ValueError(f"Test and training datasets overlap by {len(overlap)} panorama IDs")
    available = sorted((row for row in records if row["image_id"] in metadata),
                       key=lambda row: row["image_id"])
    if not available:
        raise ValueError("No held-out panorama IDs are present in the gallery")
    if count and count < len(available):
        available = random.Random(seed).sample(available, count)
    return available


def summarize_rows(rows, max_k: int):
    def values(items):
        if not items:
            return None
        result = {"queries": len(items), "truncated_fraction": sum(r["truncated"] for r in items) / len(items)}
        for k in (1, 5, 10):
            result[f"recall@{k}"] = sum(0 < r["rank"] <= min(k, max_k) for r in items) / len(items)
        result[f"mrr@{max_k}"] = sum(1 / r["rank"] for r in items if r["rank"]) / len(items)
        return result

    return {
        "overall": values(rows),
        "by_prompt": {str(i): values([row for row in rows if row["prompt"] == i]) for i in range(1, 5)},
    }


def load_captions(selected, metadata, descriptions: Path, prompt_indices, seed: int):
    from modules.descriptions import DescriptionStore

    rng = random.Random(seed)
    stores = {}
    rows = []
    missing = 0
    try:
        for record in selected:
            panoid = metadata[record["image_id"]].get("panoid") or record["image_id"]
            crop = rng.randrange(NUM_VIEWS)
            if descriptions.is_file():
                database = descriptions
            else:
                shard = Path(record["shard"])
                database = descriptions / (shard.name + ".sqlite")
                if not database.is_file():
                    # Mixed galleries rename shard symlinks (shard_test_*.zip or
                    # shard_train_*.zip), but description databases retain the
                    # original archive name (shard_*.zip.sqlite).
                    database = descriptions / (shard.resolve().name + ".sqlite")
            if not database.is_file():
                missing += 1
                continue
            if database not in stores:
                stores[database] = DescriptionStore(database)
            captions = stores[database].get_all(panoid, crop)
            for prompt in prompt_indices:
                caption = captions.get(prompt - 1)
                if caption and caption.strip():
                    rows.append({"image_id": record["image_id"], "crop": crop,
                                 "prompt": prompt, "caption": caption})
                else:
                    missing += 1
    finally:
        for store in stores.values():
            store.close()

    if missing:
        print(f"WARNING: Skipped {missing} missing caption(s) / database(s)")
    if not rows:
        raise ValueError(f"No captions found in {descriptions}. Check dataset and description database paths")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--grid", default="outputs/grids/world.aggrid")
    parser.add_argument("--dataset", default=f"{DATASET_PATH}/world")
    parser.add_argument("--train-dataset", required=True,
                        help="Verify the training and test datasets share no panorama IDs")
    parser.add_argument("--descriptions", default=None)
    parser.set_defaults(model=SIGLIP_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-panoramas", type=int, default=250,
                        help="Number of source panoramas sampled from the index (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--positive-ids", default=None,
                        help="Optional newline-delimited panorama IDs for identical paired queries across galleries")
    parser.add_argument("--aggregation", choices=("mean", "max", "weighted_max"), default="weighted_max")
    parser.add_argument("--semantic-token-mix", type=float, default=0.3,
                        help="Blend separate crop and semantic-token retrieval scores (Weighted Max semantic-token contribution)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (args.num_panoramas < 0 or args.seed < 0 or args.top_k < 1
            or not 0 < args.semantic_token_mix < 1):
        parser.error("Counts and seed must be nonnegative, and --top-k must be positive")

    from modules.dataset import PanoramaDataset
    from modules.inference import GeoSearchInference, load_reference_index

    index = load_reference_index(args.index)
    metadata = PanoramaDataset.load_metadata(args.dataset)
    if Path(args.dataset).resolve() == Path(args.train_dataset).resolve():
        parser.error("Training and test datasets must differ")
    train_ids = set(PanoramaDataset.load_metadata(args.train_dataset))
    records = index["records"]
    count = args.num_panoramas
    if args.positive_ids:
        positive_ids = [line.strip() for line in Path(args.positive_ids).read_text().splitlines()
                        if line.strip()]
        if not positive_ids or len(positive_ids) != len(set(positive_ids)):
            raise ValueError("--positive-ids must contain distinct, nonempty IDs")
        requested = set(positive_ids)
        records = [record for record in records if record["image_id"] in requested]
        if len(records) != len(requested):
            raise ValueError("Some requested paired positives are missing from the gallery index")
        count = 0  # Select exactly these positives, without resampling.
    selected = select_records(records, metadata, count, args.seed, train_ids)
    split = "external"
    descriptions = Path(args.descriptions) if args.descriptions else Path(args.dataset) / "descriptions"
    caption_rows = load_captions(selected, metadata, descriptions, (1, 2, 3, 4), args.seed)
    del index, metadata

    searcher = GeoSearchInference(
        checkpoint=args.checkpoint, index=args.index, grid=args.grid,
        model_name=args.model, device=args.device, aggregation=args.aggregation,
        semantic_token_mix=args.semantic_token_mix,
    )
    k = min(args.top_k, searcher.gallery_count)
    retrieved = searcher.retrieve_many([r["caption"] for r in caption_rows], top_k=k)

    results = []
    for row, result in zip(caption_rows, retrieved):
        rank = next((match["rank"] for match in result["matches"]
                     if match["image_id"] == row["image_id"]), 0)
        results.append({**row, "rank": rank, "truncated": result["truncated"],
                        "token_length": result["token_length"],
                        "top1_image_id": result["matches"][0]["image_id"]})

    summary = {
        "checkpoint": args.checkpoint, "index": args.index, "split": split,
        "num_panoramas": len(selected), "gallery_size": searcher.gallery_count,
        "aggregation": args.aggregation, "seed": args.seed, "top_k": k,
        "semantic_token_mix": args.semantic_token_mix,
        **summarize_rows(results, k),
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    with (output / "queries.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Paired retrieval ({split}, {args.aggregation}): {len(results)} captions, "
          f"Recall@1={summary['overall']['recall@1']:.1%}, "
          f"Recall@10={summary['overall']['recall@10']:.1%}; saved to {output}")


if __name__ == "__main__":
    main()
