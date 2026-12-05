from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from adaptive_geogrid import AdaptiveGeoGrid
from config import NUM_VIEWS, SIGLIP_MODEL


def _pooled_features(output) -> torch.Tensor:
    """Support Transformers versions returning either a tensor or model output."""
    if torch.is_tensor(output):
        return output
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    raise TypeError(f"Unsupported SigLIP feature output type: {type(output)!r}")


class SemanticPanoramaTokens(nn.Module):
    """Learn several independently queryable summaries of all six views."""

    def __init__(self, dim: int):
        super().__init__()
        self.queries = nn.Parameter(torch.empty(3, dim))
        nn.init.normal_(self.queries, std=0.02)
        self.attention = nn.MultiheadAttention(dim, 8, dropout=0.0, batch_first=True)
        self.input_norm = nn.LayerNorm(dim)
        self.output_norm = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim),
        )

    def forward(self, crop_vectors: torch.Tensor) -> torch.Tensor:
        if crop_vectors.ndim != 3 or crop_vectors.shape[1] != NUM_VIEWS:
            raise ValueError(f"Semantic tokens expect [batch, {NUM_VIEWS}, dim]")
        batch_size = crop_vectors.shape[0]
        # Initialize tokens near the panorama mean in the pretrained SigLIP
        # space, while distinct learned queries allow them to specialize.
        queries = (crop_vectors.mean(dim=1, keepdim=True)
                   + self.queries.unsqueeze(0).expand(batch_size, -1, -1))
        values = self.input_norm(crop_vectors)
        attended, _ = self.attention(queries, values, values, need_weights=False)
        tokens = queries + attended
        return F.normalize(tokens + self.feed_forward(self.output_norm(tokens)), dim=-1)


class GeoSearchModel(nn.Module):
    """SigLIP retrieval encoder with an independently trained geographic branch."""

    def __init__(self, grid: AdaptiveGeoGrid, model_name: str = SIGLIP_MODEL):
        super().__init__()
        if model_name != SIGLIP_MODEL:
            raise ValueError(f"The final architecture requires {SIGLIP_MODEL}")
        self.backbone = AutoModel.from_pretrained(model_name, attn_implementation="sdpa")
        self.backbone.text_model.requires_grad_(False)
        self.backbone.text_model.eval()
        vision_dim = self.backbone.config.vision_config.hidden_size
        self.semantic_fusion = SemanticPanoramaTokens(vision_dim)
        self.geo_head = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, grid.n_classes[0]),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.text_model.eval()
        return self

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.backbone.logit_scale

    @property
    def logit_bias(self) -> torch.Tensor:
        return self.backbone.logit_bias

    def encode_images(self, image_inputs, batch_size: int, num_views: int):
        """Return geographic logits and normalized crop embeddings."""
        features = _pooled_features(self.backbone.get_image_features(**image_inputs))
        if features.shape[0] != batch_size * num_views:
            raise ValueError("Image features do not match batch size and view count")
        views = features.reshape(batch_size, num_views, -1)
        detached = views.detach()
        geographic = detached + 0.1 * (views - detached)
        logits = self.geo_head(geographic.mean(dim=1))
        return logits, F.normalize(features, dim=-1)

    def encode_search_images(self, image_inputs, batch_size: int, num_views: int):
        logits, crops = self.encode_images(image_inputs, batch_size, num_views)
        views = crops.reshape(batch_size, num_views, -1)
        if num_views == NUM_VIEWS:
            views = torch.cat((views, self.semantic_fusion(views)), dim=1)
        return logits, views

    def encode_text(self, text_inputs):
        with torch.no_grad():
            features = _pooled_features(self.backbone.get_text_features(**text_inputs))
        return F.normalize(features, dim=-1)

    def forward(self, image_inputs, text_inputs, batch_size: int, num_views: int):
        if num_views != NUM_VIEWS:
            raise ValueError("Training requires six crops per panorama")
        logits, crops = self.encode_images(image_inputs, batch_size, num_views)
        tokens = self.semantic_fusion(crops.reshape(batch_size, num_views, -1))
        return logits, crops, self.encode_text(text_inputs), tokens
