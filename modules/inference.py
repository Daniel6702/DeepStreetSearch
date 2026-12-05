"""Reusable text/image-to-location inference against a saved panorama index.

The index is built separately (currently by text_location_eval.indexing). Nothing
in this module depends on evaluation queries, judges, or ground-truth metrics.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path


def load_reference_index(path: str | Path) -> dict:
    """Load and validate the persisted [panoramas, views, features] gallery."""
    import torch

    index = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(index, dict) or not {"signature", "records", "embeddings"} <= index.keys():
        raise ValueError(f"Invalid reference index: {path}")
    embeddings = index["embeddings"]
    if embeddings.ndim != 3 or embeddings.shape[1] != 9:
        raise ValueError("Index embeddings must have shape [panoramas, 9, dimensions]")
    if len(index["records"]) != embeddings.shape[0]:
        raise ValueError("Reference index records and embeddings differ in length")
    for start in range(0, len(embeddings), 2048):
        if not torch.isfinite(embeddings[start:start + 2048]).all():
            raise ValueError(f"{path}: embeddings contain NaN/Inf")
    return index


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_gallery_indices(total: int, size: int | None, seed: int = 42,
                           image_ids: list[str] | None = None) -> range | list[int]:
    """Nested random gallery subsets: sizes A < B share the same first A draws.

    Sort selected positions for efficient sequential reads of the saved index.
    A new size never changes which panoramas belong to a smaller subset.
    If image_ids are given, selection is also independent of index row order,
    allowing different checkpoints to use exactly the same geographic gallery.
    """
    if total < 1 or seed < 0:
        raise ValueError("Gallery must be nonempty and seed nonnegative")
    if size is None:
        size = total
    if not 1 <= size <= total:
        raise ValueError(f"Gallery size must be between 1 and {total:,}; got {size}")
    if image_ids is not None and (len(image_ids) != total or len(set(image_ids)) != total):
        raise ValueError("Gallery image IDs must be unique and match the index length")
    if size == total:
        return range(total)
    shuffled = (sorted(range(total), key=lambda i: image_ids[i])
                if image_ids is not None else list(range(total)))
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:size])


class GeoSearchInference:
    """Load a trained DeepStreetSearch model and retrieve ranked coordinates.

    `gallery_size=None` searches the full index. Smaller sizes use repeatable,
    nested random subsets of the *same* index without recomputing embeddings.
    """

    def __init__(self, checkpoint: str | Path, index: str | Path,
                 grid: str | Path, model_name: str,
                 device: str = "cuda", gallery_size: int | None = None,
                 gallery_seed: int = 42, aggregation: str = "weighted_max",
                 semantic_token_mix: float = 0.3,
                 reference_chunk_size: int = 2048, text_batch_size: int = 16,
                 expected_signature: dict | None = None) -> None:
        import torch
        from transformers import AutoProcessor

        from adaptive_geogrid import load_grid
        from modules.model import GeoSearchModel

        if aggregation not in {"mean", "max", "weighted_max"}:
            raise ValueError("Unknown retrieval aggregation")
        if not 0 < semantic_token_mix < 1:
            raise ValueError("Weighted Max requires 0 < semantic_token_mix < 1")
        if reference_chunk_size < 1 or text_batch_size < 1:
            raise ValueError("Batch and chunk sizes must be positive")

        self.index = load_reference_index(index)
        signature = self.index["signature"]
        if expected_signature is not None and signature != expected_signature:
            raise ValueError("Checkpoint, grid, model, or data differs from the index. Rebuild the index first.")

        # Standalone applications needn't know the dataset/seed used for indexing,
        # but must never silently combine embeddings from incompatible weights.
        if (signature.get("checkpoint_sha256") != _file_sha256(checkpoint)
                or signature.get("grid_sha256") != _file_sha256(grid)
                or signature.get("model") != model_name):
            raise ValueError("Checkpoint, grid, or model differs from the index")

        self.records = self.index["records"]
        self.gallery_indices = select_gallery_indices(
            len(self.records), gallery_size, gallery_seed,
            image_ids=([record["image_id"] for record in self.records]
                       if gallery_size is not None else None))
        self.gallery_count = len(self.gallery_indices)
        self.aggregation = aggregation
        self.semantic_token_mix = semantic_token_mix
        self.reference_chunk_size = reference_chunk_size
        self.text_batch_size = text_batch_size
        self.device = device
        self.torch = torch
        self._grid_path = Path(grid)
        self._geo_centers = None

        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = GeoSearchModel(
            load_grid(grid), model_name=model_name,
        ).to(device).eval()
        self.model.load_state_dict(checkpoint_data["model"])
        del checkpoint_data
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.text_limit = self.model.backbone.config.text_config.max_position_embeddings

    def _text_similarity(self, queries, views):
        import torch
        import torch.nn.functional as F

        views = F.normalize(views.float(), dim=-1)
        if self.aggregation == "mean":
            return queries @ F.normalize(views.mean(dim=1), dim=-1).T
        return torch.einsum("qd,nvd->qnv", queries, views).amax(dim=-1)

    def _text_retrieval_scores(self, queries, vectors):
        if self.aggregation != "weighted_max":
            return self._text_similarity(queries, vectors)
        alpha = self.semantic_token_mix
        return ((1 - alpha) * self._text_similarity(queries, vectors[:, :6])
                + alpha * self._text_similarity(queries, vectors[:, 6:]))

    def retrieve(self, query: str, top_k: int = 10) -> list[dict]:
        """Return the top-K georeferenced matches for one free-form query."""
        return self.retrieve_many([query], top_k=top_k)[0]["matches"]

    def score_locations(self, query: str, top_k: int = 10) -> dict:
        """Score every selected panorama and return scores, coordinates, and top-K.

        `scores` is a float32 NumPy array and `coordinates` is a [N, 2]
        array of (longitude, latitude). Both follow selected-gallery order,
        not rank order. This uses the identical scoring pass as `retrieve`.
        `gallery_size=None` at construction scores every panorama in the index.
        """
        return self.retrieve_many([query], top_k=top_k, include_all_scores=True)[0]

    def retrieve_many(self, queries: list[str], top_k: int = 10,
                      include_all_scores: bool = False) -> list[dict]:
        """Retrieve batches of queries; optionally include all gallery scores.

        When enabled, `scores` is a query-aligned NumPy array, with columns
        corresponding to (longitude, latitude) rows in `coordinates`. Avoid
        this option for large batches when only top-K results are needed.
        """
        import torch.nn.functional as F

        if top_k < 1 or top_k > self.gallery_count:
            raise ValueError(f"top_k must be between 1 and gallery size {self.gallery_count:,}")
        if not queries:
            return []
        if any(not isinstance(query, str) or not query.strip() for query in queries):
            raise ValueError("Queries must be nonempty strings")

        torch = self.torch
        lengths = [len(tokens) for tokens in self.processor.tokenizer(
            queries, truncation=False, add_special_tokens=True)["input_ids"]]
        if any(length > self.text_limit for length in lengths):
            print(f"Warning: {sum(length > self.text_limit for length in lengths)} queries exceed "
                  f"the model's {self.text_limit}-token limit and will be truncated.")

        with torch.inference_mode():
            parts = []
            for start in range(0, len(queries), self.text_batch_size):
                inputs = self.processor(text=queries[start:start + self.text_batch_size],
                                        padding="max_length", truncation=True,
                                        return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()
                          if key in {"input_ids", "attention_mask"}}
                parts.append(self.model.encode_text(inputs).float())
            text_features = F.normalize(torch.cat(parts, dim=0), dim=-1)

            all_score_chunks = [] if include_all_scores else None
            best_scores = torch.full((len(queries), top_k), -float("inf"), device=self.device)
            best_ids = torch.full((len(queries), top_k), -1, dtype=torch.long,
                                  device=self.device)
            full_gallery = isinstance(self.gallery_indices, range)
            for start in range(0, self.gallery_count, self.reference_chunk_size):
                if full_gallery:
                    ids_cpu = range(start, min(start + self.reference_chunk_size, self.gallery_count))
                    crops = self.index["embeddings"][ids_cpu.start:ids_cpu.stop]
                    ids = torch.arange(ids_cpu.start, ids_cpu.stop, device=self.device)
                else:
                    ids_cpu = self.gallery_indices[start:start + self.reference_chunk_size]
                    crops = self.index["embeddings"].index_select(
                        0, torch.tensor(ids_cpu, dtype=torch.long))
                    ids = torch.tensor(ids_cpu, device=self.device, dtype=torch.long)

                scores = self._text_retrieval_scores(text_features, crops.to(self.device))
                if include_all_scores:
                    if not torch.isfinite(scores).all():
                        raise ValueError("Non-finite text similarity scores; check model and index")
                    all_score_chunks.append(scores.detach().float().cpu())

                ids = ids.unsqueeze(0).expand(len(queries), -1)
                merged_scores = torch.cat((best_scores, scores), dim=1)
                merged_ids = torch.cat((best_ids, ids), dim=1)
                best_scores, positions = merged_scores.topk(top_k, dim=1)
                best_ids = merged_ids.gather(1, positions)

        if include_all_scores:
            import numpy as np

            score_matrix = torch.cat(all_score_chunks, dim=1).numpy()
            coordinates = np.asarray([
                (self.records[row]["longitude"], self.records[row]["latitude"])
                for row in self.gallery_indices
            ], dtype=np.float64)

        results = []
        for qidx, query in enumerate(queries):
            matches = [
                {"rank": rank, "similarity": float(score), **self.records[item]}
                for rank, (score, item) in enumerate(
                    zip(best_scores[qidx].tolist(), best_ids[qidx].tolist()), 1)
            ]
            result = {"query": query, "matches": matches,
                      "truncated": lengths[qidx] > self.text_limit,
                      "token_length": lengths[qidx]}
            if include_all_scores:
                result["scores"] = score_matrix[qidx]
                result["coordinates"] = coordinates
            results.append(result)
        return results

    def _encode_query_image(self, image, panorama: bool = False):
        """Encode a PIL image or file path as either one crop or six panorama views.

        The geographic head supports one or multiple views; a normal photo is
        never treated as an equirectangular panorama unless explicitly requested.
        """
        from PIL import Image

        from modules.panorama import split_panorama

        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                prepared = source.convert("RGB")
        elif isinstance(image, Image.Image):
            prepared = image.convert("RGB")
        else:
            raise TypeError("image must be a PIL.Image.Image or image file path")

        crops = []
        try:
            if panorama:
                crops = [crop.image for crop in split_panorama(prepared)]
            else:
                crops = [prepared]

            with self.torch.inference_mode():
                inputs = self.processor(images=crops, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()
                          if self.torch.is_tensor(value)}
                logits, embeddings = self.model.encode_search_images(inputs, 1, len(crops))
            return logits.float(), embeddings.squeeze(0).float()
        finally:
            for crop in crops:
                if crop is not prepared:
                    crop.close()
            prepared.close()

    def predict_image_location(self, image, top_k: int = 5,
                               panorama: bool = False) -> list[dict]:
        """Return the geographic head's most probable grid cells for an image.

        This does not use the reference index for ranking. Coordinates are representative points of the predicted cells.
        """
        from adaptive_geogrid import load_grid

        if top_k < 1:
            raise ValueError("top_k must be positive")
        if self._geo_centers is None:
            grid = load_grid(self._grid_path)
            tiles = grid.level(0).sort_values("tile_id")
            ids = tiles["tile_id"].to_numpy()
            import numpy as np
            if not np.array_equal(ids, np.arange(grid.n_classes[0])):
                raise ValueError("Fine grid tile IDs must be contiguous starting from zero")
            points = tiles.geometry.representative_point()
            self._geo_centers = list(zip(points.y.to_numpy(), points.x.to_numpy()))

        logits, _ = self._encode_query_image(image, panorama=panorama)
        probs = logits.softmax(dim=-1).squeeze(0)
        values, indices = probs.topk(min(top_k, len(self._geo_centers)))
        return [
            {"rank": rank, "cell_id": int(cell_id),
             "probability": float(probability),
             "latitude": float(self._geo_centers[cell_id][0]),
             "longitude": float(self._geo_centers[cell_id][1])}
            for rank, (probability, cell_id) in enumerate(zip(values.tolist(), indices.tolist()), 1)
        ]
