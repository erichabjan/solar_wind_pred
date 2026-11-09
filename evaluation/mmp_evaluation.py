#!/usr/bin/env python3
"""
Score the best SolarWindMMP checkpoint on a held-out split.

  mmp_evaluation.py --run student_v1                 test split (the default)
  mmp_evaluation.py --run student_v1 --split val     validation split, for reference

Only <checkpoint_dir>/<run>_best is ever evaluated: it was chosen on validation,
so the test score stays an unbiased estimate as long as test is scored once per
committed model, not used to pick between models.

The model runs ACE-only (there are no SDO data after 2020), exactly as it will
in the competition. Scores follow the competition specification
(TIMSE_implementation.pdf) via training_utils.score_summary: per lead time RMSE,
TRMSE = sqrt(TIMSE) over 101 empirical percentiles of the verifying observations,
S = sqrt(RMSE * TRMSE), and S_final = the mean of the 72 S values; missing
predictions would be replaced by persistence. The three competition baselines
(persistence, 27-day recurrence, climatology) are scored on the same forecasts.

Regimes: the same scores restricted to verifying observations in a solar-wind
speed band (slow < 400 km/s, intermediate 400-600, fast >= 600), with the
percentile grid recomputed inside each band. This is a diagnostic for the
wildcard prizes (judged by regime); it is not the official ranking metric.

Writes to <out>/<run>_best_<split>/:
  predictions.npz  t0 (POSIX s), model / observed / persistence / recurrence_27d /
                   climatology (N, 72) km/s, valid (N, 72)
  scores.json      overall and per-regime scores for the model and baselines,
                   with the per-lead S / RMSE / TRMSE curves, plus run metadata
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from flax import serialization

from mmp_model import SolarWindConfig, SolarWindMMP
import training_utils as T

CHECKPOINT_DIR = "/scratch/habjan.e/solar_data/checkpoints"
OUT_DIR = "/scratch/habjan.e/solar_data/evaluation"
REGIMES_KMS = {"slow": (0.0, 400.0), "intermediate": (400.0, 600.0), "fast": (600.0, np.inf)}


def load_best(run, checkpoint_dir):
    """Model config, parameters and training metadata of <run>_best.

    The parameters come straight from the msgpack (no template is needed), and
    the normalisation the model was trained with must match training_utils.NORM.
    """
    prefix = os.path.join(checkpoint_dir, f"{run}_best")
    with open(prefix + ".pkl", "rb") as f:
        meta = pickle.load(f)
    with open(prefix + ".msgpack", "rb") as f:
        params = serialization.msgpack_restore(f.read())["params"]
    changed = sorted(k for k in set(meta["norm"]) | set(T.NORM) if meta["norm"].get(k) != T.NORM.get(k))
    if changed:
        raise ValueError(f"training_utils.NORM differs from the normalisation {run}_best was trained with "
                         f"for {len(changed)} inputs, e.g. {changed[:5]}")
    cfg = dict(meta["model_cfg"])
    cfg["speed_hypotheses_kms"] = tuple(cfg["speed_hypotheses_kms"])
    return SolarWindConfig(**cfg), params, meta


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, list, tuple)):
        return [jsonable(v) for v in np.asarray(x).tolist()] if np.ndim(x) else jsonable(np.asarray(x).item())
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="student_v1")
    p.add_argument("--split", default="test", choices=("test", "val"))
    p.add_argument("--checkpoint-dir", default=CHECKPOINT_DIR)
    p.add_argument("--out", default=OUT_DIR)
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()

    start = time.time()
    model_cfg, params, meta = load_best(a.run, a.checkpoint_dir)
    val_at_best = next((h["model"]["S_final"] for h in meta["history"] if h["step"] == meta["step"]), None)
    print(f"{a.run}_best: step {meta['step']}, validation S_final at that step {val_at_best}", flush=True)

    archive = T.SolarWindArchive(T.CACHE_ROOT, load_solar=False)     # ACE-only: no SDO after 2020
    if meta.get("stage") != "student":
        raise ValueError("This evaluator requires a student checkpoint")
    saved = meta["loader_cfg"]
    loader_cfg = T.LoaderConfig(batch_size=a.batch_size, seed=saved["seed"],
                                min_valid_targets=saved["min_valid_targets"], workers=8, prefetch=8,
                                val_start=saved["val_start"], val_end=saved["val_end"])
    predict = T.make_predict(SolarWindMMP(model_cfg))
    preds = T.collect_predictions(params, predict, archive, a.split, loader_cfg)
    t0 = preds["t0"]
    print(f"{len(t0)} forecasts, {np.datetime64(int(t0[0]), 's')} .. {np.datetime64(int(t0[-1]), 's')}, "
          f"{preds['valid'].mean():.3f} of target hours valid ({time.time() - start:.0f} s)", flush=True)

    scores = {"overall": T.score_predictions(preds)}
    for name, (lo, hi) in REGIMES_KMS.items():
        band = (preds["observed"] >= lo) & (preds["observed"] < hi)
        scores[name] = T.score_predictions(preds, band)

    out_dir = os.path.join(a.out, f"{a.run}_best_{a.split}")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "predictions.npz"), **preds)
    summary = {"run": a.run, "checkpoint": "best", "step": meta["step"], "split": a.split,
               "val_S_final_at_checkpoint": val_at_best, "n_forecasts": len(t0),
               "first_t0": str(np.datetime64(int(t0[0]), "s")), "last_t0": str(np.datetime64(int(t0[-1]), "s")),
               "regimes_kms": {k: [lo, None if not np.isfinite(hi) else hi] for k, (lo, hi) in REGIMES_KMS.items()},
               "climatology_kms": T.NORM[T.NORM_TARGET_KEY][0], "scores": scores}
    with open(os.path.join(out_dir, "scores.json"), "w") as f:
        json.dump(jsonable(summary), f, indent=1)

    print(f"\n{a.split} scores (km/s; lower is better)")
    print(f"{'subset':<14}{'forecaster':<16}{'S_final':>9}{'S_49-72':>9}{'RMSE':>8}{'TRMSE':>8}{'bias':>8}{'pairs':>9}")
    for subset, by_name in scores.items():
        for name, s in by_name.items():
            print(f"{subset:<14}{name:<16}{s['S_final']:>9.2f}{s['S_49_72']:>9.2f}{s['rmse_mean']:>8.2f}"
                  f"{s['trmse_mean']:>8.2f}{s['bias_mean']:>+8.2f}{s['n_pairs']:>9}")
    print(f"\nwrote {out_dir}/predictions.npz and scores.json ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
