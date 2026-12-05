"""Recover an index from completed parts containing duplicate mixed-gallery aliases.

No images are decoded and the vision model is not loaded. The originals are
left untouched. For the mixed world_train/world_test gallery, both alias paths
point at the same source archive; the old indexer encoded each panorama twice.

Example:
  python -m tools.repair_duplicate_index_parts --checkpoint CKPT --grid GRID \
      --dataset MIXED --num-images 200000 --output INDEX
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace


def repair_index(checkpoint: str, grid: str, dataset: str, model: str,
                 count: int, seed: int, output: str) -> None:
    import torch

    from modules.dataset import PanoramaDataset
    from modules.inference import load_reference_index
    from evaluation.text_location_eval.indexing import expected_signature, _selected_keys

    output_path = Path(output)
    signature = expected_signature(SimpleNamespace(
        checkpoint=checkpoint, grid=grid, dataset=dataset,
        model=model, seed=seed, num_images=count,
    ))

    if output_path.exists():
        index = load_reference_index(output_path)
        if index["signature"] != signature or len(index["records"]) != count:
            raise ValueError(f"Existing index does not match the requested settings: {output_path}")
        if len({r["image_id"] for r in index["records"]}) != count:
            raise ValueError(f"Existing index contains duplicate IDs: {output_path}")
        print(f"Recovery: existing valid index, {count:,} panoramas: {output_path}")
        return

    parts_dir = output_path.with_name(f"{output_path.stem}.parts")
    parts = sorted(parts_dir.glob("part-*.pt"))
    if not parts:
        raise FileNotFoundError(f"No saved indexing parts; refusing to re-encode panoramas: {parts_dir}")

    metadata = PanoramaDataset.load_metadata(dataset)
    if count > len(metadata):
        raise ValueError(f"Requested {count} panoramas but the gallery has {len(metadata)}")
    expected = _selected_keys(metadata, count, seed)
    data_root = Path(dataset)
    resolved_aliases = {}

    def archive_path(path: Path) -> Path:
        path = Path(path)
        if path not in resolved_aliases:
            resolved_aliases[path] = path.resolve(strict=True)
        return resolved_aliases[path]

    # Keep the FIRST encoding of each panorama. Accept duplicates ONLY if
    # their archive aliases resolve to the same physical source file and
    # neither alias has already occurred for this panorama.
    seen_aliases = {}
    kept_records = []
    kept_vectors = []
    kept_raw = []
    raw_present = None
    total_rows = 0
    duplicate_rows = 0
    for number, path in enumerate(parts):
        if path.name != f"part-{number:06d}.pt":
            raise ValueError(f"Missing/unexpected index part: {path}")
        part = torch.load(path, map_location="cpu", weights_only=True)
        if part.get("signature") != signature:
            raise ValueError(f"Part signature mismatches checkpoint or dataset: {path}")
        rows = part.get("records")
        vectors = part.get("embeddings")
        raw = part.get("raw_embeddings")
        if not isinstance(rows, list) or not isinstance(vectors, torch.Tensor) or vectors.ndim != 3:
            raise ValueError(f"Malformed saved part: {path}")
        if len(rows) != vectors.shape[0] or not torch.isfinite(vectors).all():
            raise ValueError(f"Invalid/non-finite saved embeddings: {path}")
        if raw_present is None:
            raw_present = raw is not None
        if raw_present != (raw is not None):
            raise ValueError(f"Some parts contain raw_embeddings while others do not: {path}")
        if raw_present and (not isinstance(raw, torch.Tensor) or raw.ndim != 3
                            or raw.shape[0] != len(rows) or raw.shape[1] != 6
                            or raw.shape[2] != vectors.shape[2] or not torch.isfinite(raw).all()):
            raise ValueError(f"Invalid/non-finite raw embeddings: {path}")

        keep = []
        for i, row in enumerate(rows):
            key = row.get("image_id")
            if key not in expected:
                raise ValueError(f"Part includes an unexpected panorama: {key!r} in {path}")
            source = metadata[key].get("image_path", "").split("::", 1)[0]
            if not source:
                raise ValueError(f"No authoritative metadata shard for {key}")
            canonical_alias = data_root / "images" / Path(source).name
            actual_alias = Path(row["shard"])
            if archive_path(actual_alias) != archive_path(canonical_alias):
                raise ValueError(f"Duplicate recovery refused: {key} comes from a DIFFERENT image archive")

            aliases = seen_aliases.get(key)
            if aliases is not None:
                if str(actual_alias) in aliases:
                    raise ValueError(f"Duplicate panorama from the SAME archive alias: {key}")
                aliases.add(str(actual_alias))
                duplicate_rows += 1
            else:
                seen_aliases[key] = {str(actual_alias)}
                canonical_record = dict(row)
                # Use the metadata-selected train/test alias, never the alias
                # through which the duplicate happened to be decoded first.
                canonical_record["shard"] = str(canonical_alias)
                kept_records.append(canonical_record)
                keep.append(i)

        if keep:
            kept_vectors.append(vectors[keep].contiguous())
            if raw_present:
                kept_raw.append(raw[keep].contiguous())
        total_rows += len(rows)
        print(f"Recovery: checked part {number + 1}/{len(parts)}; "
              f"unique {len(kept_records):,}/{count:,}, duplicates {duplicate_rows:,}", flush=True)
        del part

    missing = expected.difference(seen_aliases)
    if missing or len(kept_records) != count:
        raise RuntimeError(f"Recovery incomplete: {len(kept_records):,}/{count:,} unique panoramas; "
                           f"{len(missing):,} missing. Original parts remain untouched.")

    index = {
        "signature": signature,
        "records": kept_records,
        "embeddings": torch.cat(kept_vectors, dim=0),
    }
    if raw_present:
        index["raw_embeddings"] = torch.cat(kept_raw, dim=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    torch.save(index, temporary)
    os.replace(temporary, output_path)
    print(f"Recovery complete: {len(kept_records):,} distinct panoramas from "
          f"{total_rows:,} saved rows; discarded {duplicate_rows:,} duplicate alias rows. "
          f"Index: {output_path}. Original parts preserved.")


def main() -> None:
    from config import SIGLIP_MODEL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default=SIGLIP_MODEL)
    parser.add_argument("--num-images", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.num_images < 1 or args.seed < 0:
        parser.error("--num-images must be positive and seed nonnegative")
    repair_index(args.checkpoint, args.grid, args.dataset, args.model,
                 args.num_images, args.seed, args.output)


if __name__ == "__main__":
    main()
