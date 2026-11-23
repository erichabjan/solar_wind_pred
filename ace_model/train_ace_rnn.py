#!/usr/bin/env python3
"""ACE HDF5 loading, TIMSE training, evaluation and checkpoints.

Run directly (no teacher or image cache required)::
    python ace_model/train_ace_rnn.py --no-wandb --run-name ace_rnn_timse
    python ace_model/train_ace_rnn.py --smoke --no-wandb
    python ace_model/train_ace_rnn.py --self-test

The compositional objective uses training-only, lead-specific quantiles and
population tail probabilities. MSE/TIMSE running estimates supply detached
outer-gradient coefficients; batches estimate the inner moments with fixed
population valid-target normalization. Validation combines all evaluated cycles
before computing lead-wise scores. Benchlab baselines use the scoring archive.
Observer geometry is read directly from the prepared HDF5 files.

Checkpoints are single atomic msgpack files containing optimizer/model state,
RNG, running moments, normalization, fixed tail reference, configs and scores.
--resume restores all of these and checks source identity and configuration.
This is an SCGD-inspired practical estimator, not a convergence guarantee for
LSTM + AdamW. Per-target tail weights are computed before training.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import count, islice
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time

import h5py
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training import train_state

if __package__:
    from .ace_rnn import ACERNN, ACERNNConfig, DAY, HOUR, WINDOWS
else:
    from ace_rnn import ACERNN, ACERNNConfig, DAY, HOUR, WINDOWS

HORIZON = 72
CHECKPOINT_VERSION = 3
DATASET_ROOT = Path("/scratch/habjan.e/solar_data/preprocess_data/ace_only")
VALIDATION_ACE_CACHE = DATASET_ROOT.parents[1] / "cache/ace.npz"
PERSISTENCE_LOOKBACK_HOURS = 72
CLIMATOLOGY_KMS = 469.5
FORECAST_SPEED_RANGE = (0., 10000.)
HISTORY_LAYOUT = {"5m": (300, (0,)), "1h": (HOUR, tuple(range(len(WINDOWS))))}
HISTORY_FIELDS = ("values", "observed", "age_mean_minutes", "age_count",
                  "time_offset_seconds", "observer", "token_valid")


@dataclass
class TrainConfig:
    train_files: tuple[str, ...] = (str(DATASET_ROOT / "training.hdf5"),)
    validation_files: tuple[str, ...] = (str(DATASET_ROOT / "validation.hdf5"),)
    validation_ace_cache: str = str(VALIDATION_ACE_CACHE)
    load_limit: int | None = None
    batch_size: int = 16
    num_steps: int = 6000
    peak_lr: float = 3e-4
    warmup_steps: int = 500
    end_lr_fraction: float = .05
    weight_decay: float = 1e-4
    grad_clip: float = 1.
    loss_scale_kms: float = 100.
    moment_decay: float = .95
    moment_floor: float = 1e-4  # normalized MSE; (1 km/s / 100 km/s)^2
    calibration_batches: int = 8
    seed: int = 0
    workers: int = 4
    prefetch: int = 2
    eval_every: int = 500
    eval_max_batches: int | None = None  # only cap for explicitly labelled smoke runs
    log_every: int = 50
    max_runtime_hours: float = 7.5
    checkpoint_dir: str = "/scratch/habjan.e/solar_data/checkpoints"
    run_name: str = "ace_rnn_native_timse"
    wandb_project: str | None = "solar_wind_ace_rnn"
    resume: str | None = None

    def validate(self):
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if not self.train_files or not self.validation_files:
            raise ValueError("Give at least one HDF5 path for each split")
        if self.load_limit is not None and self.load_limit < 1:
            raise ValueError("load_limit must be positive")
        for value in (self.batch_size, self.num_steps, self.calibration_batches,
                      self.workers, self.prefetch, self.eval_every, self.log_every):
            if not isinstance(value, int) or value < 1:
                raise ValueError("Batch, step, worker and logging counts must be positive integers")
        if not 0 <= self.warmup_steps < self.num_steps:
            raise ValueError("Require 0 <= warmup_steps < num_steps")
        if not 0 <= self.moment_decay < 1 or not 0 < self.end_lr_fraction <= 1:
            raise ValueError("Invalid moment decay or learning-rate fraction")
        if any(not math.isfinite(x) or x <= 0 for x in
               (self.peak_lr, self.grad_clip, self.loss_scale_kms, self.moment_floor, self.max_runtime_hours)):
            raise ValueError("Learning rate, gradient clip, scales and runtime must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.eval_max_batches is not None and self.eval_max_batches < 1:
            raise ValueError("eval_max_batches must be positive or None")
        if not self.run_name or Path(self.run_name).name != self.run_name:
            raise ValueError("run_name must be a filename component")


def source_identity(path):
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_hdf5_files(file_paths, *, split=None, limit=None, require_targets=True):
    """Read a list of schema-2 files into RAM in path and row order.

    For inference, pass require_targets=False to load model inputs without truth.
    """
    paths = [Path(path).resolve() for path in file_paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected a nonempty list of distinct HDF5 paths")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    metadata, specs, sizes, sources = None, None, [], []
    for path in paths:
        sources.append(source_identity(path))
        with h5py.File(path, "r") as f:
            if f.attrs.get("schema_version") != 2 or f.attrs.get("accepted_status") != 0:
                raise ValueError(f"{path}: expected status-0 ACE HDF5 schema 2")
            if split is not None and f.attrs.get("split") != split:
                raise ValueError(f"{path}: expected split {split}")
            if (f.attrs.get("input_cutoff_seconds") != 3 * HOUR
                    or not np.array_equal(f.attrs.get("history_windows_days"), WINDOWS)
                    or not np.array_equal(f["forecast/lead_seconds"][:], HOUR * np.arange(1, HORIZON + 1))):
                raise ValueError(f"{path}: unexpected cutoff, history windows or forecast leads")
            names = {c: f[f"features/{c}"].asstr()[:].tolist() for c in HISTORY_LAYOUT}
            norm = json.loads(f.attrs["normalization_json"])
            current_metadata = {"feature_names": names, "normalization": norm}
            if metadata is not None and current_metadata != metadata:
                raise ValueError(f"{path}: channel names or normalization differ across files")
            metadata = current_metadata

            fields = {"t0": ((), np.int64), "issue/last_speed_kms": ((), np.float32),
                      "issue/last_speed_valid": ((), bool),
                      "forecast/observer": ((HORIZON, 3), np.float32)}
            if require_targets:
                fields.update({"target/speed_kms": ((HORIZON,), np.float32),
                               "target/valid": ((HORIZON,), bool)})
            for cadence, (step, windows) in HISTORY_LAYOUT.items():
                if not names[cadence] or len(set(names[cadence])) != len(names[cadence]):
                    raise ValueError(f"{path}: invalid channel names for {cadence}")
                for window in windows:
                    lo, hi = WINDOWS[window]
                    n = (hi - lo) * DAY // step
                    channels = (n, len(names[cadence]))
                    shapes = (channels, channels, channels, channels, (n,), (n, 3), (n,))
                    types = (np.float32, bool, np.float32, np.uint16, np.float32, np.float32, bool)
                    prefix = f"history/{cadence}/window_{window}/"
                    fields.update({prefix + key: (shape, dtype)
                                   for key, shape, dtype in zip(HISTORY_FIELDS, shapes, types)})
            count_rows = len(f["t0"])
            if not count_rows:
                raise ValueError(f"{path}: empty split")
            for key, (shape, dtype) in fields.items():
                if key not in f or f[key].shape != (count_rows, *shape) or f[key].dtype != np.dtype(dtype):
                    raise ValueError(f"{path}: invalid or missing dataset {key}")
            specs = fields
            sizes.append(count_rows)

    total = sum(sizes) if limit is None else min(sum(sizes), limit)
    arrays = {key: np.empty((total, *shape), dtype) for key, (shape, dtype) in specs.items()}
    print(f"Loading {total:,} {split or 'ACE'} examples from {len(paths)} HDF5 file(s) "
          f"({sum(a.nbytes for a in arrays.values()) / 2**30:.1f} GiB in RAM)", flush=True)
    offset = 0
    for path, size, identity in zip(paths, sizes, sources):
        if source_identity(path) != identity:
            raise ValueError(f"{path}: file changed during loading")
        rows = min(size, total - offset)
        if not rows:
            break
        with h5py.File(path, "r") as f:
            for key, array in arrays.items():
                f[key].read_direct(array, np.s_[:rows], np.s_[offset:offset + rows])
        if source_identity(path) != identity:
            raise ValueError(f"{path}: file changed during loading")
        offset += rows

    if len(np.unique(arrays["t0"])) != total:
        raise ValueError("Duplicate ACE issue times across HDF5 rows")
    inputs = {
        "history": {cadence: {
            f"window_{w}": {key: arrays[f"history/{cadence}/window_{w}/{key}"]
                            for key in HISTORY_FIELDS}
            for w in windows} for cadence, (_, windows) in HISTORY_LAYOUT.items()},
        "issue": {key: arrays[f"issue/{key}"] for key in ("last_speed_kms", "last_speed_valid")},
        "forecast": {"observer": arrays["forecast/observer"]},
    }
    data = dict(metadata, source=sources, t0=arrays["t0"], inputs=inputs)
    if require_targets:
        data.update(target_kms=arrays["target/speed_kms"], valid=arrays["target/valid"])
    return data


def make_batch(data, indices, batch_size=None):
    n = len(indices)
    if batch_size is not None and n < batch_size:
        indices = np.pad(indices, (0, batch_size - n), mode="edge")
    batch = {"inputs": jax.tree_util.tree_map(lambda x: x[indices], data["inputs"]),
             "n_examples": n, "t0": data["t0"][indices]}
    if "target_kms" in data:
        batch.update(target_kms=data["target_kms"][indices], valid=data["valid"][indices])
        batch["valid"][n:] = False
    if "tail_weights" in data:
        batch["tail_weights"] = data["tail_weights"][indices]
    return batch


def infinite_data_loader(data, batch_size, seed, *, start_batch=0, stream_id=0, workers=1, prefetch=2):
    """Sample uniformly with replacement. Each batch is reproducible on resume."""
    size = len(data["t0"])
    if size < 1 or min(batch_size, workers, prefetch) < 1 or min(seed, start_batch, stream_id) < 0:
        raise ValueError("Invalid infinite loader size, seed or start batch")

    def build(step):
        rng = np.random.default_rng([seed, step, stream_id])
        return make_batch(data, rng.integers(size, size=batch_size))

    steps = count(start_batch)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque(pool.submit(build, next(steps)) for _ in range(prefetch))
        try:
            while True:
                batch = queue.popleft().result()
                queue.append(pool.submit(build, next(steps)))
                yield batch
        finally:
            for future in queue:
                future.cancel()


def evaluation_batches(data, cfg, order):
    for i in range(0, len(order), cfg.batch_size):
        yield make_batch(data, order[i:i + cfg.batch_size], cfg.batch_size)


def validation_baselines(path, data):
    """Build scoring-only baselines from the hourly status-0 archive."""
    path = Path(path).resolve()
    identity = source_identity(path)
    with np.load(path, allow_pickle=False) as archive:
        start = int(archive["ace_1h_start"])
        if archive["ace_1h_cadence"].item() != HOUR:
            raise ValueError(f"{path}: scoring archive must have an hourly grid")
        channel = archive["names_1h"].tolist().index("swepam_speed")
        speed = archive["ace_1h"][:, channel]
        status = archive["swepam_status_1h"]
    if speed.shape != status.shape or source_identity(path) != identity:
        raise ValueError(f"{path}: scoring archive changed or the status grid is misaligned")
    truth = np.where((status == 0) & np.isfinite(speed) & (speed > 0), speed, np.nan)
    offsets = data["t0"] - start
    issue = offsets // HOUR
    leads = np.arange(1, HORIZON + 1)
    if np.any(offsets % HOUR) or issue.min() < 0 or issue.max() + HORIZON >= len(truth):
        raise ValueError(f"{path}: scoring archive does not cover validation issue times and leads")
    observed = truth[issue[:, None] + leads]
    valid = np.isfinite(observed)
    if (not np.array_equal(valid, data["valid"])
            or not np.array_equal(observed[valid], data["target_kms"][valid])):
        raise ValueError(f"{path}: scoring archive differs from the HDF5 validation targets")
    hourly = np.arange(len(truth))
    latest = np.maximum.accumulate(np.where(np.isfinite(truth), hourly, -1))[issue]
    has_persistence = (latest >= 0) & (issue - latest <= PERSISTENCE_LOOKBACK_HOURS)
    persistence = np.where(has_persistence, truth[np.maximum(latest, 0)], np.nan)[:, None]
    recurrence_indices = issue[:, None] + leads - 27 * DAY // HOUR
    recurrence = np.where(recurrence_indices >= 0, truth[np.maximum(recurrence_indices, 0)], np.nan)
    return {
        "persistence": np.broadcast_to(persistence, observed.shape),
        "recurrence": np.where(np.isfinite(recurrence), recurrence, persistence),
        "climatology": np.full(observed.shape, CLIMATOLOGY_KMS),
    }, identity


def fit_tail_reference(observed, valid):
    """100 intervals per lead; E_train[w(Y)*error^2] is exactly train TIMSE."""
    observed = np.asarray(observed, np.float64)
    valid = np.asarray(valid, bool) & np.isfinite(observed)
    if observed.ndim != 2 or observed.shape != valid.shape or not len(observed):
        raise ValueError("Reference needs nonempty (N,H) targets and validity")
    thresholds, increments, probabilities = [], [], []
    for lead in range(observed.shape[1]):
        x = np.sort(observed[valid[:, lead], lead])
        if not len(x):
            raise ValueError(f"No training targets for lead {lead + 1}")
        q = np.quantile(x, np.linspace(0., 1., 101), method="linear")
        probability = (len(x) - np.searchsorted(x, q[:-1], side="left")) / len(x)
        if q[-1] == q[0]:
            inc = np.zeros(100)
            inc[0] = 1.  # Preserve a training gradient when targets are constant.
        else:
            inc = np.diff(q) / (q[-1] - q[0]) / probability
        thresholds.append(q[:-1])
        increments.append(inc)
        probabilities.append(probability)
    return {"thresholds": np.asarray(thresholds, np.float32),
            "increments": np.asarray(increments, np.float32),
            "tail_probability": np.asarray(probabilities, np.float32),
            "valid_probability": valid.mean(0).astype(np.float32)}


def precompute_tail_weights(observed, valid, reference):
    """Sum the contributions of all thresholds at or below each valid target."""
    weights = np.zeros(observed.shape, np.float32)
    for lead in range(observed.shape[1]):
        use = valid[:, lead] & np.isfinite(observed[:, lead])
        thresholds = reference["thresholds"][lead]
        cumulative = np.r_[0., np.cumsum(reference["increments"][lead], dtype=np.float64)]
        targets = observed[use, lead].astype(thresholds.dtype, copy=False)
        indices = np.searchsorted(thresholds, targets, side="right")
        weights[use, lead] = cumulative[indices]
    return weights


def batch_components(prediction, observed, valid, tail_weights, valid_probability, scale_kms):
    """Estimate lead-wise MSE and TIMSE with fixed population denominators."""
    valid = jnp.asarray(valid, bool) & jnp.isfinite(observed)
    obs = jnp.where(valid, observed, 0.)
    error = jnp.where(valid, prediction - obs, 0.) / scale_kms
    squared_error = error ** 2
    denom = prediction.shape[0] * jnp.asarray(valid_probability)
    return squared_error.sum(0) / denom, (tail_weights * squared_error).sum(0) / denom


def compositional_loss(mse, timse, running_mse, running_timse, floor):
    """Use PREVIOUS running moments for the outer gradient, detached from AD."""
    a = jax.lax.stop_gradient(jnp.maximum(running_mse, floor))
    b = jax.lax.stop_gradient(jnp.maximum(running_timse, floor))
    score = (a * b) ** .25
    return jnp.mean(score / (4. * a) * mse + score / (4. * b) * timse)


def score_summary(prediction, observed, valid, persistence):
    """Exact full-population official metric, float64 NumPy and linear quantiles."""
    observed = np.asarray(observed, np.float64)
    pred = np.asarray(prediction, np.float64)
    valid = np.asarray(valid, bool) & np.isfinite(observed)
    lower, upper = FORECAST_SPEED_RANGE
    missing = ~np.isfinite(pred) | (pred < lower) | (pred > upper)
    pred = np.where(missing, persistence, pred)
    if not np.isfinite(pred[valid]).all():
        raise ValueError("Persistence cannot replace a missing prediction")
    horizon = observed.shape[1]
    mse, timse, bias = (np.full(horizon, np.nan) for _ in range(3))
    counts = valid.sum(0)
    for lead in range(horizon):
        use = valid[:, lead]
        y, p = observed[use, lead], pred[use, lead]
        if not len(y):
            continue
        order = np.argsort(y, kind="stable")
        y, p = y[order], p[order]
        errors = (p - y) ** 2
        mse[lead], bias[lead] = errors.mean(), (p - y).mean()
        q = np.quantile(y, np.arange(101) / 100, method="linear")
        if q[-1] == q[0]:
            timse[lead] = 0.
        else:
            idx = np.searchsorted(y, q[:-1], side="left")
            tail_sum = np.r_[np.cumsum(errors[::-1])[::-1], 0.]
            timse[lead] = np.dot(np.diff(q), tail_sum[idx] / (len(y) - idx)) / (q[-1] - q[0])
    rmse, trmse = np.sqrt(mse), np.sqrt(timse)
    score = (mse * timse) ** .25
    return {"S_final": float(np.nanmean(score)), "S_49_72": float(np.nanmean(score[48:])) if horizon >= 72 else float("nan"),
            "rmse_mean": float(np.nanmean(rmse)), "trmse_mean": float(np.nanmean(trmse)),
            "bias_mean": float(np.nanmean(bias)),
            "n_pairs": int(valid.sum()), "n_replaced": int((missing & valid).sum()),
            "S_curve": score, "rmse_curve": rmse, "trmse_curve": trmse,
            "bias_curve": bias, "n_curve": counts}


class ACETrainState(train_state.TrainState):
    running_mse: jax.Array
    running_timse: jax.Array
    rng: jax.Array


def create_train_state(model, example_batch, cfg):
    key, init_key = jax.random.split(jax.random.PRNGKey(cfg.seed))
    params = model.init(init_key, **example_batch["inputs"])["params"]
    schedule = optax.warmup_cosine_decay_schedule(0., cfg.peak_lr, cfg.warmup_steps,
                                                cfg.num_steps, cfg.peak_lr * cfg.end_lr_fraction)
    tx = optax.chain(optax.clip_by_global_norm(cfg.grad_clip),
                     optax.adamw(schedule, weight_decay=cfg.weight_decay))
    state = ACETrainState.create(apply_fn=model.apply, params=params, tx=tx,
        running_mse=jnp.ones(HORIZON), running_timse=jnp.ones(HORIZON), rng=key)
    return state, schedule


def make_predict(model):
    @jax.jit
    def predict(params, inputs):
        return model.apply({"params": params}, **inputs)["speed_kms"]
    return predict


def make_train_step(cfg, valid_probability):
    valid_probability = jnp.asarray(valid_probability)
    @jax.jit
    def step(state, inputs, observed, valid, tail_weights):
        key, dropout_key = jax.random.split(state.rng)
        def loss_fn(params):
            out = state.apply_fn({"params": params}, **inputs, deterministic=False,
                                 rngs={"dropout": dropout_key})
            prediction = out["speed_kms"]
            mse, timse = batch_components(prediction, observed, valid, tail_weights,
                                          valid_probability, cfg.loss_scale_kms)
            loss = compositional_loss(mse, timse, state.running_mse, state.running_timse, cfg.moment_floor)
            return loss, (mse, timse)
        (loss, (mse, timse)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        finite = jnp.isfinite(loss) & jnp.all(jnp.isfinite(mse)) & jnp.all(jnp.isfinite(timse))
        finite &= jnp.all(jnp.stack([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)]))
        decay = cfg.moment_decay
        updated = state.apply_gradients(grads=grads).replace(
            running_mse=decay * state.running_mse + (1. - decay) * mse,
            running_timse=decay * state.running_timse + (1. - decay) * timse, rng=key)
        # Do not contaminate a usable state/checkpoint with a nonfinite update.
        finite &= jnp.all(jnp.stack([jnp.all(jnp.isfinite(p)) for p in jax.tree_util.tree_leaves(updated.params)]))
        result = jax.lax.cond(finite, lambda: updated, lambda: state)
        estimated = (jnp.maximum(result.running_mse, cfg.moment_floor) *
                     jnp.maximum(result.running_timse, cfg.moment_floor)) ** .25
        return result, {"loss": loss, "running_S_kms": estimated.mean() * cfg.loss_scale_kms,
                        "batch_MSE": mse.mean(), "batch_TIMSE": timse.mean(),
                        "grad_norm": optax.global_norm(grads), "finite": finite}
    return step


def calibrate_moments(state, predict, data, cfg, valid_probability):
    stream = infinite_data_loader(data, cfg.batch_size, cfg.seed, stream_id=1,
                                  workers=cfg.workers, prefetch=cfg.prefetch)
    moments = []
    try:
        for _ in range(cfg.calibration_batches):
            batch = next(stream)
            pred = predict(state.params, batch["inputs"])
            components = batch_components(pred, batch["target_kms"], batch["valid"],
                                          batch["tail_weights"], valid_probability, cfg.loss_scale_kms)
            moments.append(jax.device_get(components))
    finally:
        stream.close()
    mse, timse = np.asarray(moments).mean(0)
    if not np.isfinite(mse).all() or not np.isfinite(timse).all():
        raise ValueError("Nonfinite initial calibration moments")
    return state.replace(running_mse=jnp.asarray(np.maximum(mse, cfg.moment_floor)),
                         running_timse=jnp.asarray(np.maximum(timse, cfg.moment_floor)))


def evaluate(params, predict, data, baselines, cfg):
    order = np.argsort(data["t0"])
    batches = evaluation_batches(data, cfg, order)
    try:
        predictions = [np.asarray(predict(params, batch["inputs"]))[:batch["n_examples"]]
                       for batch in islice(batches, cfg.eval_max_batches)]
    finally:
        batches.close()
    prediction = np.concatenate(predictions)
    indices = order[:len(prediction)]
    observed, valid = data["target_kms"][indices], data["valid"][indices]
    persistence = baselines["persistence"][indices]
    scores = {"model": score_summary(prediction, observed, valid, persistence)}
    scores.update({name: score_summary(values[indices], observed, valid, persistence)
                   for name, values in baselines.items()})
    return {"scores": scores, "n_forecasts": len(indices), "full_split": len(indices) == len(order)}


def json_safe(value):
    return json.loads(json.dumps(value))


def architecture_sha256():
    return hashlib.sha256(Path(sys.modules[ACERNN.__module__].__file__).read_bytes()).hexdigest()


def save_checkpoint(path, state, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialization.msgpack_serialize({"state": serialization.to_state_dict(state), "metadata": metadata})
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temp_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)


def read_checkpoint(path):
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    if payload["metadata"]["version"] != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint version")
    return payload


def check_resume(payload, data, cfg, model_cfg):
    meta = payload["metadata"]
    if meta["source"] != data["source"]:
        raise ValueError("ACE HDF5 inputs changed since checkpoint; start a new experiment")
    if meta["architecture_sha256"] != architecture_sha256() or meta["model_cfg"] != json_safe(asdict(model_cfg)):
        raise ValueError("Checkpoint architecture differs")
    ignored = {"checkpoint_dir", "run_name", "resume", "wandb_project", "max_runtime_hours", "eval_every", "log_every", "workers", "prefetch"}
    if meta["train_cfg"].get("objective", "stable_timse") != "stable_timse":
        raise ValueError("Checkpoint used the removed minibatch objective")
    ignored.add("objective")
    now = json_safe(asdict(cfg))
    for key, value in meta["train_cfg"].items():
        if key not in ignored and value != now[key]:
            raise ValueError(f"Resume config differs for {key}; keep the original optimization/data setup")
    if meta["normalization"] != data["normalization"]:
        raise ValueError("Checkpoint normalization differs")


def train_model(cfg, model_cfg=None):
    cfg.validate()
    model_cfg = model_cfg or ACERNNConfig()
    if model_cfg.horizon_hours != HORIZON:
        raise ValueError("Competition training requires a 72-hour model")
    prefix = Path(cfg.checkpoint_dir) / cfg.run_name
    latest_path, best_path = str(prefix) + "_latest.msgpack", str(prefix) + "_best.msgpack"
    if not cfg.resume and (Path(latest_path).exists() or Path(best_path).exists()):
        raise FileExistsError("Run checkpoints already exist; use a new --run-name or --resume")
    start = time.monotonic()
    resume = read_checkpoint(cfg.resume) if cfg.resume else None
    train = load_hdf5_files(cfg.train_files, split="training", limit=cfg.load_limit)
    val = load_hdf5_files(cfg.validation_files, split="validation", limit=cfg.load_limit)
    if any(train[k] != val[k] for k in ("feature_names", "normalization")):
        raise ValueError("Training and validation files use different features or normalization")
    if train["t0"].max() + (HORIZON + 1) * HOUR > val["t0"].min():
        raise ValueError("Training forecast hours overlap validation issue times")
    baselines, scoring_source = validation_baselines(cfg.validation_ace_cache, val)
    data = {"source": {"training": train["source"], "validation": val["source"],
                       "scoring_archive": scoring_source},
            "normalization": train["normalization"], "feature_names": train["feature_names"]}
    if resume is not None:
        check_resume(resume, data, cfg, model_cfg)
        reference = resume["metadata"]["tail_reference"]
    else:
        reference = fit_tail_reference(train["target_kms"], train["valid"])
    train["tail_weights"] = precompute_tail_weights(train["target_kms"], train["valid"], reference)
    valid_probability = reference["valid_probability"]
    model = ACERNN(model_cfg)
    example = make_batch(train, np.array([0]))
    state, schedule = create_train_state(model, example, cfg)
    predict = make_predict(model)
    best, history = float("inf"), []
    if resume is not None:
        state = serialization.from_state_dict(state, resume["state"])
        best, history = resume["metadata"]["best_score"], resume["metadata"]["history"]
    else:
        state = calibrate_moments(state, predict, train, cfg, valid_probability)
    if int(state.step) >= cfg.num_steps:
        raise ValueError("Checkpoint already reached the configured training horizon")
    step_fn = make_train_step(cfg, valid_probability)
    n_params = sum(p.size for p in jax.tree_util.tree_leaves(state.params))
    print(f"ACE RNN: {n_params:,} parameters; {len(train['t0']):,} training / {len(val['t0']):,} validation issue times", flush=True)
    print(f"Objective stable_timse; fixed training reference; running decay {cfg.moment_decay}; validation every 6 h", flush=True)
    if cfg.eval_max_batches is not None:
        print("SMOKE/PARTIAL evaluation: scores are not full-validation competition scores", flush=True)
    run = None
    if cfg.wandb_project:
        import wandb
        run = wandb.init(project=cfg.wandb_project, name=cfg.run_name,
                         config={"train": json_safe(asdict(cfg)), "model": json_safe(asdict(model_cfg)), "n_params": n_params})
    stream = infinite_data_loader(train, cfg.batch_size, cfg.seed, start_batch=int(state.step),
                                  workers=cfg.workers, prefetch=cfg.prefetch)

    def evaluate_and_save(reason):
        nonlocal best
        step = int(state.step)
        result = evaluate(state.params, predict, val, baselines, cfg)
        m = result["scores"]["model"]
        if not np.isfinite(m["S_final"]):
            raise ValueError("Validation score is not finite; verify target coverage")
        improved = m["S_final"] < best
        best = min(best, m["S_final"])
        history.append({"step": step, **result})
        baseline = result["scores"]["persistence"]["S_final"]
        print(f"[eval {step}] S_final {m['S_final']:.2f} | RMSE {m['rmse_mean']:.2f} | "
              f"TRMSE {m['trmse_mean']:.2f} | bias {m['bias_mean']:+.2f} | S49-72 {m['S_49_72']:.2f} | "
              f"persistence {baseline:.2f} | {result['n_forecasts']} forecasts | "
              f"{m['n_replaced']} scored values replaced", flush=True)
        metadata = {"version": CHECKPOINT_VERSION, "stage": "ace_rnn", "step": step,
                    "train_cfg": json_safe(asdict(cfg)), "model_cfg": json_safe(asdict(model_cfg)),
                    "normalization": data["normalization"], "source": data["source"],
                    "feature_names": data["feature_names"],
                    "architecture_sha256": architecture_sha256(), "tail_reference": reference,
                    "best_score": best, "history": history, "reason": reason,
                    "wandb_run_id": None if run is None else run.id}
        save_checkpoint(latest_path, state, metadata)
        if improved:
            save_checkpoint(best_path, state, metadata)
            print(f"  new best -> {best_path}", flush=True)
        if run is not None:
            run.log({f"val_{name}/{k}": v for name, scores in result["scores"].items()
                     for k, v in scores.items() if np.ndim(v) == 0}, step=step)

    try:
        while int(state.step) < cfg.num_steps:
            batch = next(stream)
            state, metrics = step_fn(state, batch["inputs"], batch["target_kms"], batch["valid"],
                                         batch["tail_weights"])
            metrics = jax.device_get(metrics)
            if not bool(metrics["finite"]):
                raise FloatingPointError("Nonfinite training update rejected; state was not advanced")
            step = int(state.step)
            if step % cfg.log_every == 0:
                print(f"step {step} | surrogate {metrics['loss']:.5f} | running S estimate {metrics['running_S_kms']:.2f} km/s | "
                      f"|g| {metrics['grad_norm']:.2f} | lr {float(schedule(step-1)):.2e}", flush=True)
                if run is not None:
                    run.log({**{f"train/{'surrogate_loss' if k == 'loss' else k}": float(v) for k, v in metrics.items()},
                             "train/lr": float(schedule(step-1))}, step=step)
            out_of_time = time.monotonic() - start >= cfg.max_runtime_hours * 3600.
            if step % cfg.eval_every == 0 or step == cfg.num_steps or out_of_time:
                evaluate_and_save("runtime" if out_of_time else "scheduled")
            if out_of_time:
                print("Stopped at runtime budget after validation/checkpoint", flush=True)
                break
    finally:
        stream.close()
        if run is not None:
            run.finish()
    return state, history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainConfig()
    parser.add_argument("--train-files", nargs="+", default=defaults.train_files)
    parser.add_argument("--validation-files", nargs="+", default=defaults.validation_files)
    parser.add_argument("--validation-ace-cache", default=defaults.validation_ace_cache,
                        help="Hourly ACE NPZ used for validation scoring only")
    for flag in ("checkpoint-dir", "run-name", "wandb-project", "resume"):
        parser.add_argument("--" + flag, default=getattr(defaults, flag.replace("-", "_")))
    for flag in ("batch-size", "num-steps", "warmup-steps", "calibration-batches", "seed", "workers", "prefetch", "eval-every", "log-every", "load-limit"):
        parser.add_argument("--" + flag, type=int, default=getattr(defaults, flag.replace("-", "_")))
    parser.add_argument("--steps", type=int, dest="num_steps", default=argparse.SUPPRESS)
    for flag in ("peak-lr", "end-lr-fraction", "weight-decay", "grad-clip", "loss-scale-kms", "moment-decay", "moment-floor", "max-runtime-hours"):
        parser.add_argument("--" + flag, type=float, default=getattr(defaults, flag.replace("-", "_")))
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    model_defaults = ACERNNConfig()
    for flag in ("dim", "heads"):
        parser.add_argument("--" + flag, type=int, default=getattr(model_defaults, flag.replace("-", "_")))
    parser.add_argument("--dropout-rate", type=float, default=model_defaults.dropout_rate)
    args = vars(parser.parse_args(argv))
    self_test, smoke, no_wandb = (args.pop(k) for k in ("self_test", "smoke", "no_wandb"))
    if self_test:
        run_self_tests()
        return
    model_kwargs = {k: args.pop(k) for k in list(args) if k in asdict(model_defaults)}
    cfg = TrainConfig(**args)
    if no_wandb:
        cfg.wandb_project = None
    if smoke:
        cfg.num_steps, cfg.warmup_steps, cfg.batch_size = 2, 0, 2
        cfg.eval_every, cfg.log_every, cfg.calibration_batches, cfg.eval_max_batches = 2, 1, 1, 2
        cfg.load_limit = cfg.load_limit or 32
        if cfg.run_name == defaults.run_name:
            cfg.run_name += "_smoke"
        model_kwargs.update(dim=8, heads=2)
    try:
        train_model(cfg, ACERNNConfig(**model_kwargs))
    except ValueError as exc:
        parser.error(str(exc))


def run_self_tests():
    """Numerical invariants, requiring no data cache or checkpoint writes."""
    rng = np.random.default_rng(12)
    observed = rng.uniform(250., 850., (257, HORIZON))
    observed[:12, :4] = 400.  # tied quantiles
    valid = rng.random(observed.shape) > .2
    prediction = observed + rng.normal(0., 60., observed.shape)
    reference = fit_tail_reference(observed, valid)
    weights = precompute_tail_weights(observed, valid, reference)
    direct_weights = ((observed.astype(np.float32)[..., None] >= reference["thresholds"])
                      * reference["increments"]).sum(-1)
    np.testing.assert_allclose(weights, np.where(valid, direct_weights, 0.), rtol=2e-6)

    def components(pred, obs, mask, w=weights):
        return batch_components(pred, obs, mask, w, reference["valid_probability"], 100.)

    mse, timse = components(jnp.asarray(prediction), observed, valid)
    official = score_summary(prediction, observed, valid, np.full_like(observed, 400.))
    np.testing.assert_allclose(np.sqrt(mse) * 100., official["rmse_curve"], rtol=2e-6)
    np.testing.assert_allclose(np.sqrt(timse) * 100., official["trmse_curve"], rtol=2e-6)
    # Independent direct conditional-tail formula, including velocity widths.
    for lead in (0, 30, 71):
        y, p = observed[valid[:, lead], lead], prediction[valid[:, lead], lead]
        q = np.quantile(y, np.linspace(0., 1., 101), method="linear")
        direct = sum((q[k+1]-q[k]) * np.mean((y[y >= q[k]]-p[y >= q[k]])**2) for k in range(100)) / (q[-1]-q[0])
        np.testing.assert_allclose(official["trmse_curve"][lead] ** 2, direct, rtol=1e-12)
    # At exact population moments the compositional gradient equals the exact
    # training-reference geometric score gradient, not a fixed 50/50 surrogate.
    x = jnp.asarray(prediction)
    a, b = components(x, observed, valid)
    def exact(p):
        aa, bb = components(p, observed, valid)
        return jnp.mean((aa * bb) ** .25)
    def surrogate(p):
        aa, bb = components(p, observed, valid)
        return compositional_loss(aa, bb, a, b, 1e-6)
    np.testing.assert_allclose(jax.grad(exact)(x), jax.grad(surrogate)(x), rtol=3e-5, atol=1e-9)
    # Partitioned batches recover full moments with fixed population denominators.
    aa, bb = [], []
    for indices in np.array_split(np.arange(len(observed)), 9):
        av, bv = components(x[indices], observed[indices], valid[indices], weights[indices])
        aa.append(np.asarray(av) * len(indices)); bb.append(np.asarray(bv) * len(indices))
    np.testing.assert_allclose(np.sum(aa, 0)/len(x), a, rtol=2e-6)
    np.testing.assert_allclose(np.sum(bb, 0)/len(x), b, rtol=2e-6)
    # Masked NaN labels neither affect the objective nor its gradients.
    masked = np.where(valid, observed, np.nan)
    ma, mb = components(x, masked, valid)
    np.testing.assert_array_equal(ma, a); np.testing.assert_array_equal(mb, b)
    grad = jax.grad(lambda p: sum(jnp.sum(v) for v in components(p, masked, valid)))(x)
    assert np.isfinite(grad).all() and np.all(np.asarray(grad)[~valid] == 0.)
    constant = np.full((8, 3), 400.)
    ref = fit_tail_reference(constant, np.ones_like(constant, bool))
    constant_valid = np.ones_like(constant, bool)
    ca, cb = batch_components(jnp.asarray(constant + 10.), constant, constant_valid,
                              precompute_tail_weights(constant, constant_valid, ref),
                              ref["valid_probability"], 100.)
    np.testing.assert_allclose(ca, cb)
    constant_score = score_summary(constant + 10., constant, constant_valid, constant)
    np.testing.assert_array_equal(constant_score["trmse_curve"], 0.)
    np.testing.assert_array_equal(constant_score["rmse_curve"], 10.)
    missing = prediction.copy()
    rows, cols = np.where(valid)
    missing[rows[:3], cols[:3]] = [np.nan, -1., 10001.]
    fallback = score_summary(missing, observed, valid, prediction)
    assert fallback["n_replaced"] == 3
    np.testing.assert_allclose(fallback["S_final"], official["S_final"])
    # Empty-label batches have zero contribution and finite zero gradients.
    empty = np.zeros_like(valid)
    assert float(compositional_loss(*components(x, masked, empty), a, b, 1e-6)) == 0.
    print("Self-tests passed: exact TIMSE, velocity integration, gradient equivalence, population normalization, missing labels/predictions and constant targets", flush=True)


if __name__ == "__main__":
    main()
