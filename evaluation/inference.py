"""Load the trained model and encode images or text."""

import torch
from transformers import AutoProcessor

from adaptive_geogrid import load_grid
from modules.model import GeoSearchModel


def load_model(checkpoint, grid_path, model_name, device):
    grid = load_grid(grid_path)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = GeoSearchModel(grid, model_name=model_name)
    model.load_state_dict(data["model"])
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(model_name)

    return model, processor


@torch.inference_mode()
def encode_text(model, processor, descriptions, device):
    """Encode one or more descriptions using the trained SigLIP text encoder."""
    if isinstance(descriptions, str):
        descriptions = [descriptions]

    inputs = processor(
        text=descriptions,
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
        if key in {"input_ids", "attention_mask"}
    }

    return model.encode_text(inputs).float()