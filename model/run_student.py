#!/usr/bin/env python3
"""Configure and launch student training; --smoke uses a small model on real cached data."""
import argparse
import hashlib
import pickle
from pathlib import Path
from flax import serialization
from mmp_model import SolarWindConfig, SolarWindMMP
from training_utils import TrainConfig, train
from dataset.data_loader import CACHE_ROOT, NORM, LoaderConfig, SolarWindArchive
from train_student import make_train_step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--run-name', default='student_v1')
    p.add_argument('--cache-root', default=CACHE_ROOT)
    p.add_argument('--checkpoint-dir', default=TrainConfig.checkpoint_dir)
    p.add_argument('--no-wandb', action='store_true')
    p.add_argument('--train-start', default='2010-05-01')
    p.add_argument('--train-end', default='2021-01-01')
    p.add_argument('--val-start', default='2021-01-01')
    p.add_argument('--val-end', default='2023-11-28')
    p.add_argument('--steps', type=int, default=TrainConfig.num_steps)
    p.add_argument('--teacher-checkpoint', required=True, help='Teacher checkpoint prefix without extension')
    a = p.parse_args()
    if not (a.train_start < a.train_end <= a.val_start < a.val_end):
        p.error('Require chronological, nonoverlapping training and validation ranges (YYYY-MM-DD)')
    model_cfg = SolarWindConfig()
    loader_cfg = LoaderConfig(train_start=a.train_start, train_end=a.train_end,
        val_start=a.val_start, val_end=a.val_end, eval_with_solar=False)
    cfg = TrainConfig(num_steps=a.steps, run_name=a.run_name, checkpoint_dir=a.checkpoint_dir,
                      wandb_project=None if a.no_wandb else 'solar_wind_student')
    if a.smoke:
        model_cfg = SolarWindConfig(dim=16, heads=2, sphere_nodes=24, ace_latents=4,
            global_slots=2, ace_layers=1, sphere_layers=1, local_neighbors=4)
        loader_cfg.batch_size = 2
        loader_cfg.image_frames = {'aia': (4, 2, 2, 2), 'aia4500': (2, 1, 1, 1), 'hmi': (4, 2, 2, 2)}
        cfg.num_steps, cfg.warmup_steps = 6, 2
        cfg.eval_every, cfg.eval_max_batches, cfg.log_every = 6, 2, 2
        cfg.wandb_project = None
    teacher, params = None, None
    provenance = {'stage': 'student'}
    prefix = Path(a.teacher_checkpoint)
    meta = pickle.loads(Path(str(prefix) + '.pkl').read_bytes())
    if meta.get('stage') != 'teacher':
        p.error('Checkpoint must be from the teacher training stage')
    if meta['norm'] != NORM:
        p.error('Teacher normalization differs from active loader normalization')
    if meta['loader_cfg']['train_end'] > a.train_end:
        p.error('Teacher training extends beyond student training cutoff')
    model_cfg = SolarWindConfig(**meta['model_cfg'])
    payload = Path(str(prefix) + '.msgpack').read_bytes()
    params = serialization.msgpack_restore(payload)['params']
    teacher = SolarWindMMP(model_cfg)
    provenance.update(teacher_checkpoint=str(prefix.resolve()),
                      teacher_sha256=hashlib.sha256(payload).hexdigest())
    archive = SolarWindArchive(a.cache_root, in_memory_images=not a.smoke)
    train(archive, SolarWindMMP(model_cfg), loader_cfg, cfg, make_train_step,
          teacher=teacher, teacher_params=params, provenance=provenance)


if __name__ == '__main__':
    main()
