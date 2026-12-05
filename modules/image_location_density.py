"""Standalone image-to-location geographic-head inference (no retrieval index).

The checkpoint's geographic branch predicts a logit for each fine-grid cell.
Use the *same* .aggrid file that was used to train the checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class ImageLocationDensityInference:
    def __init__(self, checkpoint: str | Path, grid: str | Path,
                 model_name: str, device: str = "cuda"):
        import torch
        from adaptive_geogrid import load_grid
        from transformers import AutoProcessor

        from modules.model import GeoSearchModel, model_architecture_kwargs

        self.device = device
        self.torch = torch
        self.grid = load_grid(grid)
        self.cells = self.grid.level(0).sort_values("tile_id").reset_index(drop=True)
        ids = self.cells["tile_id"].to_numpy(dtype=np.int64)
        if not np.array_equal(ids, np.arange(self.grid.n_classes[0])):
            raise ValueError("Fine-grid tile IDs must be contiguous and zero-based")
        if self.cells.crs is None:
            raise ValueError("Geographic grid cells have no CRS; cannot map predictions")

        # Preserve cell areas BEFORE converting the grid to longitude/latitude.
        # Ellipsoidal ring-area calculations can return zero at the dateline or
        # for complex grid boundaries, even for cells with real surface area.
        # Equal Earth (EPSG:8857) is a global equal-area projection and is also
        # the default native projection used by tools/build_grid.py.
        projected = self.cells.to_crs("EPSG:8857")
        areas = projected.geometry.area.to_numpy(dtype=np.float64) / 1e6
        self.cells = self.cells.to_crs("EPSG:4326")
        self.cells["area_km2"] = areas

        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = checkpoint_data.get("run_config") or {}
        self.model = GeoSearchModel(
            self.grid, model_name=model_name, **model_architecture_kwargs(config)
        ).to(device).eval()
        self.model.load_state_dict(checkpoint_data["model"])
        del checkpoint_data
        self.processor = AutoProcessor.from_pretrained(model_name)

    def predict(self, image, panorama: bool = False) -> np.ndarray:
        """Return softmax probabilities aligned with `self.cells` (all fine cells).

        A normal image is one view. `panorama=True` splits an equirectangular
        panorama into six crops, matching the training data's view ordering.
        """
        from PIL import Image
        from modules.panorama import split_panorama

        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                prepared = source.convert("RGB")
        elif isinstance(image, Image.Image):
            prepared = image.convert("RGB")
        else:
            raise TypeError("image must be a PIL image or an image file path")

        crops = []
        try:
            crops = ([crop.image for crop in split_panorama(prepared)]
                     if panorama else [prepared])
            with self.torch.inference_mode():
                inputs = self.processor(images=crops, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()
                          if self.torch.is_tensor(value)}
                logits, _ = self.model.encode_images(inputs, batch_size=1,
                                                     num_views=len(crops))
                if logits.shape != (1, len(self.cells)):
                    raise ValueError("Model geographic logits do not match grid cell count")
                if not self.torch.isfinite(logits).all():
                    raise ValueError("Geographic head produced non-finite logits")
                # Float32 softmax can round many low-scoring cells to exact
                # zero, making their geographic differences impossible to
                # visualize. Compute probabilities in float64 instead.
                probabilities = logits.double().softmax(dim=-1).squeeze(0).cpu().numpy()
            return probabilities
        finally:
            for crop in crops:
                if crop is not prepared:
                    crop.close()
            prepared.close()
