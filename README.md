# DeepStreetSearch — Experimental

Development and experimental code for DeepStreetSearch, a SigLIP2-based model for text-to-location retrieval and image-to-location prediction. The `main` branch contains the final implementation; this branch preserves the alternative architectures, training configurations, evaluation methods and research tools.

The dataset occupies approximately 1.5 TB and is stored on a private computing cluster, making direct distribution impractical.

## Setup

From the repository root, initialize the submodules and install the dependencies in a virtual environment:

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
```

LaVPR also requires its own environment and trained adapter weights (see its [evaluation README](evaluation/external_eval/lavpr/README.md)). Adjust the dataset location in `config.py` or pass `--dataset` to the relevant commands.

## Training and evaluation

```bash
python train.py --help
python -m evaluation.text_location_eval --help
python -m evaluation.text_location_eval.paired_eval --help
python -m evaluation.image_location_eval --help
python -m tools.eval_alignment --help
```

Training supports crop-only, cross-view attention and semantic-token architectures, alternative geographic heads and pooling, contrastive objectives, description sampling, encoder freezing, and separate learning rates. Check `train.py --help` for the actual defaults and configuration options. The defaults are not necessarily the final model configuration.

See the [text-to-location](evaluation/text_location_eval/README.md) and [image-to-location](evaluation/image_location_eval/README.md) evaluation instructions for their data and checkpoint requirements. `tools/` contains dataset preparation, description generation, visualization, index recovery, and experimental analysis utilities. Run Python tools as modules from the repository root (e.g. `python -m tools.build_grid --help`).

## Tests

```bash
python -m pytest tools/test_*.py
python -m tools.smoke_panorama_fusion
```
