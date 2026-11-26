#!/usr/bin/env python3
"""Evaluate the validation-selected native ACE checkpoint on prepared HDF5 data.

The defaults evaluate ace_rnn_native_timse_best on the held-out test split.
Outputs follow the evaluation notebook's predictions.npz and scores.json layout.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ace_model import train_ace_rnn as trainer
from ace_model.ace_rnn import ACERNN, ACERNNConfig


CHECKPOINT_DIR = trainer.DATASET_ROOT.parents[1] / "checkpoints"
OUTPUT_DIR = CHECKPOINT_DIR.with_name("evaluation")
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "ace_rnn_timse_v4_submission.msgpack"


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def evaluate(checkpoint, files, archive, split, batch_size):
    payload = trainer.read_checkpoint(checkpoint)
    meta = payload["metadata"]
    if meta.get("stage") != "ace_rnn":
        raise ValueError("Expected a native ACE training checkpoint")
    if meta["architecture_sha256"] != trainer.architecture_sha256():
        raise ValueError("Checkpoint was built with a different ACE model architecture")
    data = trainer.load_hdf5_files(files, split="validation" if split == "val" else "test")
    for field in ("feature_names", "normalization"):
        if data[field] != meta[field]:
            raise ValueError(f"Checkpoint and evaluation inputs disagree on {field}")
    baselines, scoring_source = trainer.validation_baselines(archive, data)
    order = np.argsort(data["t0"])
    predict = trainer.make_predict(ACERNN(ACERNNConfig(**meta["model_cfg"])))
    params = payload["state"]["params"]
    cfg = SimpleNamespace(batch_size=batch_size)
    forecasts = []
    for batch in trainer.evaluation_batches(data, cfg, order):
        forecasts.append(np.asarray(predict(params, batch["inputs"]))[:batch["n_examples"]])
    raw = np.concatenate(forecasts)
    observed, valid = data["target_kms"][order], data["valid"][order]
    persistence = baselines["persistence"][order]
    preds = {"model": raw, "persistence": persistence,
             "recurrence_27d": baselines["recurrence"][order],
             "climatology": baselines["climatology"][order]}
    scores = {name: trainer.score_summary(values, observed, valid, persistence)
              for name, values in preds.items()}
    lower, upper = trainer.FORECAST_SPEED_RANGE
    usable = np.isfinite(raw) & (raw >= lower) & (raw <= upper)
    preds["model"] = np.where(usable, raw, persistence)
    t0 = data["t0"][order]
    preds.update(t0=t0, observed=observed, valid=valid, model_raw=raw)
    summary = {
        "run": meta["train_cfg"]["run_name"], "checkpoint": str(checkpoint.resolve()),
        "step": meta["step"], "split": split, "n_forecasts": len(t0),
        "first_t0": str(np.datetime64(int(t0[0]), "s")),
        "last_t0": str(np.datetime64(int(t0[-1]), "s")),
        "val_S_final_at_checkpoint": meta["best_score"] if checkpoint.stem.endswith("_best") else next(
            (row["scores"]["model"]["S_final"] for row in meta["history"] if row["step"] == meta["step"]), None),
        "model_cfg": asdict(ACERNNConfig(**meta["model_cfg"])),
        "evaluation_files": data["source"], "scoring_archive": scoring_source,
        "climatology_kms": trainer.CLIMATOLOGY_KMS, "scores": {"overall": scores},
    }
    return preds, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--data-files", type=Path, nargs="+")
    parser.add_argument("--ace-cache", type=Path, default=trainer.VALIDATION_ACE_CACHE)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    filename = "test.hdf5" if args.split == "test" else "validation.hdf5"
    files = args.data_files or [trainer.DATASET_ROOT / filename]
    try:
        preds, summary = evaluate(args.checkpoint, files, args.ace_cache, args.split, args.batch_size)
    except ValueError as exc:
        parser.error(str(exc))
    output = args.out / f"{args.checkpoint.stem}_{args.split}"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "predictions.npz", **preds)
    with (output / "scores.json").open("w") as handle:
        json.dump(json_value(summary), handle, indent=2, allow_nan=False)
        handle.write("\n")

    print(f"{summary['split']}: checkpoint step {summary['step']}, "
          f"{summary['n_forecasts']:,} cycles", flush=True)
    print(f"{'Forecast':<18}{'S_final':>10}{'RMSE':>10}{'TRMSE':>10}{'Replaced':>10}")
    for name, score in summary["scores"]["overall"].items():
        print(f"{name:<18}{score['S_final']:>10.2f}{score['rmse_mean']:>10.2f}"
              f"{score['trmse_mean']:>10.2f}{score['n_replaced']:>10,}")
    print(f"Reports: {output}", flush=True)


if __name__ == "__main__":
    main()
