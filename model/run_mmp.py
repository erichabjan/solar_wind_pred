#!/usr/bin/env python3
"""Train SolarWindMMP on the cache built by dataset/build_dataset.py.

  run_mmp.py                 full run (settings below)
  run_mmp.py --smoke         a few steps of a tiny model on the real cache, to check
                             the pipeline end to end (CPU is fine)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mmp_model import SolarWindConfig, SolarWindMMP
from train_mmp import CACHE_ROOT, LoaderConfig, SolarWindArchive, TrainConfig, train


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--run-name", default="mmp_v1")
    p.add_argument("--wandb-project", default=TrainConfig.wandb_project)
    p.add_argument("--no-wandb", action="store_true", help="disable wandb logging")
    a = p.parse_args()

    if a.smoke:
        model_cfg = SolarWindConfig(dim=16, heads=2, sphere_nodes=24, ace_latents=4, global_slots=2,
                                    ace_layers=1, sphere_layers=1, local_neighbors=4)
        loader_cfg = LoaderConfig(batch_size=2, workers=4, prefetch=2,
                                  image_frames={"aia": (4, 2, 2, 2), "aia4500": (2, 1, 1, 1), "hmi": (4, 2, 2, 2)})
        train_cfg = TrainConfig(num_steps=6, warmup_steps=2, eval_every=6, eval_max_batches=2, log_every=2,
                                checkpoint_dir="/scratch/habjan.e/solar_data/checkpoints/smoke",
                                run_name="smoke", wandb_project=None)
        archive = SolarWindArchive(CACHE_ROOT, in_memory_images=False)
    else:
        model_cfg = SolarWindConfig()
        loader_cfg = LoaderConfig(batch_size=8, workers=14, prefetch=8)
        train_cfg = TrainConfig(run_name=a.run_name, wandb_project=None if a.no_wandb else a.wandb_project)
        # ~65 GB of 64x64 frames in RAM: random frame reads from scratch would starve the GPU
        # (read with 16 threads, one per CPU the SLURM job requests)
        archive = SolarWindArchive(CACHE_ROOT, in_memory_images=True, load_workers=16)

    train(archive, SolarWindMMP(model_cfg), loader_cfg, train_cfg)


if __name__ == "__main__":
    main()
