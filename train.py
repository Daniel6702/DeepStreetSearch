"""Train the final three-token DeepStreetSearch architecture."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch.optim import AdamW

from adaptive_geogrid import load_grid
from config import SIGLIP_MODEL, DATASET_PATH
from modules.dataset import PanoramaDataset
from modules.losses import DeepStreetSearchLoss
from modules.model import GeoSearchModel
from modules.optimizers import separate_learning_rate_groups
from modules.trainer import Trainer, make_scheduler


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=f"{DATASET_PATH}/world")
    p.add_argument("--grid", default="outputs/grids/world.aggrid")
    p.add_argument("--geo-label-cache", default=None)
    p.add_argument("--descriptions", default=None)
    p.add_argument("--checkpoint", default="checkpoints/deepstreetsearch.pt")
    p.add_argument("--resume", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backbone-lr", type=float, default=3e-6)
    p.add_argument("--geo-lr", type=float, default=1e-4)
    p.add_argument("--geo-loss-weight", type=float, default=1.0)
    p.add_argument("--contrastive-loss-weight", type=float, default=2.0)
    p.add_argument("--semantic-token-loss-weight", type=float, default=1.0)
    args = p.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or args.seed < 0:
        p.error("Invalid epoch, batch, worker or seed count")
    if min(args.backbone_lr, args.geo_lr, args.geo_loss_weight,
           args.contrastive_loss_weight, args.semantic_token_loss_weight) <= 0:
        p.error("Learning rates and all three loss weights must be positive")
    return args


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    grid = load_grid(args.grid)
    descriptions = Path(args.descriptions or Path(args.dataset) / "descriptions")
    dataset = PanoramaDataset(args.dataset, shuffle=True, grid=grid,
                              hierarchy_cache=args.geo_label_cache, seed=args.seed)
    loader = dataset.loader(model_name=SIGLIP_MODEL, descriptions=descriptions,
                            batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=args.device.startswith("cuda"))
    model = GeoSearchModel(grid)
    loss = DeepStreetSearchLoss(grid, args.geo_loss_weight,
                                args.contrastive_loss_weight, args.semantic_token_loss_weight)
    trainer = Trainer(model, loader, loss, device=args.device)
    optimizer = AdamW(separate_learning_rate_groups(model, args.backbone_lr, args.geo_lr),
                      weight_decay=0.05)
    steps = [dataset.steps_per_epoch(args.batch_size, args.workers, epoch)
             for epoch in range(args.epochs)]
    scheduler, _ = make_scheduler(optimizer, sum(steps), 0.02)
    # Record only the final training configuration. No legacy resume modes.
    run_config = {
        "architecture": "semantic_tokens_3", "dataset_fraction": 1.0,
        "dataset": str(Path(args.dataset).resolve()), "grid": str(Path(args.grid).resolve()),
        "descriptions": str(descriptions.resolve()), "num_samples": dataset.num_samples,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "workers": min(args.workers, len(dataset.shards)), "backbone_lr": args.backbone_lr,
        "geo_lr": args.geo_lr, "geo_loss_weight": args.geo_loss_weight,
        "contrastive_loss_weight": args.contrastive_loss_weight,
        "semantic_token_loss_weight": args.semantic_token_loss_weight,
    }
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("run_config") != run_config:
            raise ValueError("Resume requires a checkpoint from this training implementation with identical settings")
        trainer.model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        trainer.global_step = checkpoint["global_step"]
        if (not 0 <= start_epoch <= args.epochs or trainer.global_step != sum(steps[:start_epoch])
                or scheduler.last_epoch != trainer.global_step):
            raise ValueError("Checkpoint epoch, optimizer and scheduler counters disagree")
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint["cuda_rng_states"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        random.setstate(checkpoint["python_rng_state"])

    for epoch in range(start_epoch, args.epochs):
        dataset.set_epoch(epoch)
        metrics = trainer.train_epoch(optimizer, scheduler=scheduler, max_grad_norm=1.0,
                                      expected_steps=steps[epoch], expected_samples=dataset.num_samples)
        print(f"Epoch {epoch + 1}/{args.epochs}: " + ", ".join(
            f"{name}={value:.4f}" for name, value in metrics.items()))
        trainer.save_checkpoint(optimizer, epoch, args.checkpoint,
                                scheduler=scheduler, run_config=run_config)


if __name__ == "__main__":
    main()
