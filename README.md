# DeepStreetSearch

Final model for joint text-to-location retrieval and image geolocation. Six SigLIP2 crop embeddings are retained alongside three learned semantic tokens. A mean-pooled geographic MLP predicts hierarchical grid cells. The text encoder is frozen; geographic gradients entering the vision encoder are scaled by 0.1. Training uses crop contrastive, semantic-token contrastive and hierarchical geographic losses. Sibling crops are ignored as contrastive negatives and one of four descriptions is sampled per crop.

## Setup

```bash
git submodule update --init modules/adaptive-geogrid
pip install -r requirements.txt
```

The VLM relevance evaluation additionally requires `pip install -r requirements-eval.txt` in a compatible CUDA environment. All commands are run from the repository root.

The preprocessed data and grid are external prerequisites (not distributed in this source archive):

```text
datasets/world/
  metadata.csv
  images/shard_*.tar (or .zip)
  descriptions/shard_*.tar.sqlite (or matching .zip.sqlite)
outputs/grids/world.aggrid
```

Use the prepared training split as `--dataset` and a separate held-out split for evaluation. Dataset downloading, caption generation, grid construction and split generation are no longer part of this repository.

## Training

```bash
python train.py --dataset datasets/train --grid outputs/grids/world.aggrid \
    --checkpoint checkpoints/deepstreetsearch.pt
```

Defaults: batch size 4, 10 epochs, seed 42, backbone LR 3e-6 and head/fusion LR 1e-4, cosine decay with 2% warmup and gradient clipping at 1.0. All three losses must be enabled. Loss weights default to geographic 1, crop 2 and semantic 1; the report does not specify their exact full-run values, so set the three weight arguments to the original values if reproducing that run. Resume accepts checkpoints produced by this cleaned training script with identical settings. Existing final-model weights can be loaded for inference if the state dictionary matches the fixed architecture.

## Text-to-location

Build a nine-vector index (resumable chunks):

```bash
python -m evaluation.text_location_eval index --dataset datasets/test \
    --checkpoint checkpoints/deepstreetsearch.pt --num-images 20000 \
    --output outputs/reference.pt
```

```python
from modules.inference import GeoSearchInference
from config import SIGLIP_MODEL

search = GeoSearchInference(
    checkpoint="checkpoints/deepstreetsearch.pt",
    index="outputs/reference.pt",
    grid="outputs/grids/world.aggrid",
    model_name=SIGLIP_MODEL,
)
print(search.retrieve("coastal village with colorful houses", top_k=10))
print(search.predict_image_location("photo.jpg", top_k=5))
```

Weighted Max is the default ranking strategy. Mean and Max remain available only as final-report comparison strategies; the default semantic-token contribution is 0.3 (the report does not specify the original alpha). For image geolocation set `panorama=True` only for full dataset-format panoramas.

## Evaluation

- [Text-to-location relevance and paired recall](evaluation/text_location_eval/README.md)
- [Geographic accuracy](evaluation/image_location_eval/README.md)
- Image-to-text recall: `python -m evaluation.image_text_eval --checkpoint checkpoints/deepstreetsearch.pt --descriptions results/descriptions.jsonl`. Each JSONL row must contain `id`, `image_path` and `description` for a pre-described external photograph.

External baselines, development ablations and visualization scripts are intentionally excluded.
