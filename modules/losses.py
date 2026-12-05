from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_geogrid import AdaptiveGeoGrid
from config import NUM_VIEWS


class HierarchicalGeographicLoss(nn.Module):
    """DeepGeoGuesser-style fine-to-coarse geographic classification loss."""

    def __init__(self, grid: AdaptiveGeoGrid):
        super().__init__()

        hierarchy = grid.hierarchy_table().to_numpy(dtype="int64")
        self.register_buffer("hierarchy", torch.tensor(hierarchy, dtype=torch.long))
        self.n_classes = grid.n_classes
        self.n_levels = grid.n_levels

    def forward(self, fine_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.to(fine_logits.device, non_blocking=True)

        valid = labels[:, 0] >= 0
        if not valid.any():
            raise ValueError("Batch contains no coordinates inside the geographic grid")

        fine_logits = fine_logits[valid]
        labels = labels[valid]

        total_loss = F.cross_entropy(fine_logits, labels[:, 0])
        fine_probs = F.softmax(fine_logits, dim=1)

        for level in range(1, self.n_levels):
            parent = self.hierarchy[:, level]
            num_classes = self.n_classes[level]

            coarse_probs = fine_probs.new_zeros(fine_probs.shape[0], num_classes)
            coarse_probs.scatter_add_(1, parent.unsqueeze(0).expand(fine_probs.shape[0], -1), fine_probs)

            total_loss = total_loss + F.nll_loss(
                torch.log(coarse_probs.clamp_min(1e-12)),
                labels[:, level],
            )

        return total_loss / self.n_levels


class SiglipContrastiveLoss(nn.Module):
    """Crop-caption sigmoid loss, ignoring sibling crop negatives."""
    def forward(
        self,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        positive_image_indices: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
    ) -> torch.Tensor:
        if image_embeddings.ndim != 2 or text_embeddings.ndim != 2:
            raise ValueError("Image and text embeddings must both have shape [items, dim]")
        if image_embeddings.shape[1] != text_embeddings.shape[1]:
            raise ValueError(
                "Image and text embedding dimensions must match, "
                f"got {image_embeddings.shape[1]} and {text_embeddings.shape[1]}"
            )
        if positive_image_indices.shape != (text_embeddings.shape[0],):
            raise ValueError(
                "positive_image_indices must contain one image index per text embedding, "
                f"got {tuple(positive_image_indices.shape)} for {text_embeddings.shape[0]} texts"
            )

        positive_image_indices = positive_image_indices.to(image_embeddings.device, non_blocking=True)
        if positive_image_indices.numel() and (
            positive_image_indices.min() < 0 or positive_image_indices.max() >= image_embeddings.shape[0]
        ):
            raise ValueError("positive_image_indices contains an out-of-range image index")

        logits = text_embeddings @ image_embeddings.T
        logits = logits * logit_scale.exp() + logit_bias

        signs = -torch.ones_like(logits) 
        text_indices = torch.arange(text_embeddings.shape[0], device=logits.device)
        signs[text_indices, positive_image_indices] = 1.0

        pair_losses = -F.logsigmoid(signs * logits)
        if image_embeddings.shape[0] % NUM_VIEWS:
            raise ValueError("Image embeddings must contain complete panoramas")
        # View indices are panorama-major, with num_views consecutive crops
        # for each panorama. Only the description's own crop is positive;
        # sibling crops are ignored. Crops from other panoramas are negative.
        image_indices = torch.arange(image_embeddings.shape[0], device=logits.device)
        same_panorama = (
            positive_image_indices[:, None] // NUM_VIEWS
            == image_indices[None, :] // NUM_VIEWS
        )
        same_panorama[text_indices, positive_image_indices] = False
        pair_losses = pair_losses.masked_fill(same_panorama, 0.0)

        return pair_losses.sum(dim=-1).mean()


class DeepStreetSearchLoss(nn.Module):
    def __init__(self, grid: AdaptiveGeoGrid, geographic_weight=1.0,
                 contrastive_weight=2.0, semantic_token_loss_weight=1.0):
        super().__init__()
        if min(geographic_weight, contrastive_weight, semantic_token_loss_weight) <= 0:
            raise ValueError("All three final loss weights must be positive")
        self.geographic = HierarchicalGeographicLoss(grid)
        self.contrastive = SiglipContrastiveLoss()
        self.geographic_weight = geographic_weight
        self.contrastive_weight = contrastive_weight
        self.semantic_token_loss_weight = semantic_token_loss_weight

    @staticmethod
    def _multi_vector_panorama_loss(
        vectors: torch.Tensor,
        text_embeddings: torch.Tensor,
        positive_image_indices: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
    ) -> torch.Tensor:
        """One positive panorama per crop caption; MaxSim across its vectors."""
        if vectors.ndim != 3 or vectors.shape[1] < 1:
            raise ValueError("Panorama vectors must have shape [panoramas, vectors, dim]")
        if text_embeddings.ndim != 2 or text_embeddings.shape[1] != vectors.shape[2]:
            raise ValueError("Panorama and text vector dimensions differ")
        if positive_image_indices.shape != (text_embeddings.shape[0],):
            raise ValueError("Expected one positive crop index per text embedding")
        panorama_positives = torch.div(positive_image_indices, NUM_VIEWS, rounding_mode="floor")
        if panorama_positives.numel() and (
            panorama_positives.min() < 0 or panorama_positives.max() >= vectors.shape[0]
        ):
            raise ValueError("Positive panorama index outside batch")
        # Normalize explicitly to avoid shortcuts through token vector norms.
        scores = torch.einsum("td,bkd->tbk", text_embeddings, F.normalize(vectors, dim=-1)).amax(-1)
        logits = scores * logit_scale.exp() + logit_bias
        signs = -torch.ones_like(logits)
        signs[torch.arange(len(text_embeddings), device=logits.device),
              panorama_positives.to(logits.device)] = 1.0
        return -F.logsigmoid(signs * logits).sum(dim=-1).mean()

    def forward(
        self,
        geo_logits: torch.Tensor,
        labels: torch.Tensor,
        image_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        positive_image_indices: torch.Tensor,
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
        semantic_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        geographic = self.geographic(geo_logits, labels)
        contrastive = self.contrastive(
            image_embeddings, text_embeddings, positive_image_indices, logit_scale, logit_bias)
        semantic = self._multi_vector_panorama_loss(
            semantic_tokens, text_embeddings, positive_image_indices, logit_scale, logit_bias)
        total = (self.geographic_weight * geographic
                 + self.contrastive_weight * contrastive
                 + self.semantic_token_loss_weight * semantic)
        return total, {"geographic": geographic.detach(), "contrastive": contrastive.detach(),
                       "semantic_contrastive": semantic.detach()}
