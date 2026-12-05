# Geographic accuracy

Evaluate the final geographic head on a separate held-out dataset. The evaluator reports Haversine distance statistics and saves predictions and a summary.

```bash
python -m evaluation.image_location_eval --checkpoint checkpoints/deepstreetsearch.pt \
    --grid outputs/grids/world.aggrid --dataset datasets/test --train-dataset datasets/train \
    --num-images 0 --output outputs/eval/geographic
```

Use the same grid that was used for training. No retrieval index is required.
