#!/usr/bin/env python3
"""Self-contained ACE RNN data loading, TIMSE training, evaluation and checkpoints.

Run directly (no teacher or image cache required)::
    python ace_model/train_ace_rnn.py --no-wandb --run-name ace_rnn_timse
    python ace_model/train_ace_rnn.py --smoke --no-wandb
    python ace_model/train_ace_rnn.py --self-test

The compositional objective uses training-only, lead-specific quantiles and
population tail probabilities. MSE/TIMSE running estimates supply detached
outer-gradient coefficients; batches estimate the inner moments with fixed
population valid-target normalization. Validation always recomputes the exact
100-interval competition score on its complete population, never by batch.

Checkpoints are single atomic msgpack files containing optimizer/model state,
RNG, running moments, normalization, fixed tail reference, configs and scores.
--resume restores all of these and checks source identity and configuration.
This is an SCGD-inspired practical estimator, not a convergence guarantee for
LSTM + AdamW. The original batch competition objective is available for ablation.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training import train_state

if __package__:
    from .ace_rnn import ACERNN, ACERNNConfig
else:
    from ace_rnn import ACERNN, ACERNNConfig

HOUR, DAY, HORIZON = 3600., 86400., 72
HISTORY_WINDOWS = ((-8., 0.), (-35., -19.), (-62., -46.), (-89., -73.))
CADENCES = ("1m", "5m", "1h")
CHECKPOINT_VERSION = 1


@dataclass
class TrainConfig:
    cache_root: str = "/scratch/habjan.e/solar_data/cache"
    train_start: str = "2010-05-01"
    train_end: str = "2019-01-01"
    val_start: str = "2019-01-01"
    val_end: str = "2021-01-01"
    history_windows: tuple = HISTORY_WINDOWS
    train_issue_hours: int = 1
    min_valid_targets: int = 1
    batch_size: int = 16
    num_steps: int = 6000
    peak_lr: float = 3e-4
    warmup_steps: int = 500
    end_lr_fraction: float = .05
    weight_decay: float = 1e-4
    grad_clip: float = 1.
    objective: str = "stable_timse"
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
    run_name: str = "ace_rnn_timse"
    wandb_project: str | None = "solar_wind_ace_rnn"
    resume: str | None = None

    def validate(self):
        if not unix(self.train_start) < unix(self.train_end) <= unix(self.val_start) < unix(self.val_end):
            raise ValueError("Require chronological, nonoverlapping train/validation intervals")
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
        if self.objective not in ("stable_timse", "competition"):
            raise ValueError("Unknown objective")
        if not isinstance(self.train_issue_hours, int) or self.train_issue_hours < 1 or 24 % self.train_issue_hours:
            raise ValueError("train_issue_hours must be a positive divisor of 24")
        if not 1 <= self.min_valid_targets <= HORIZON:
            raise ValueError("min_valid_targets must be in [1, 72]")
        if self.eval_max_batches is not None and self.eval_max_batches < 1:
            raise ValueError("eval_max_batches must be positive or None")
        if len(self.history_windows) != 4 or any(not lo < hi <= 0 for lo, hi in self.history_windows):
            raise ValueError("Require four causal history windows")
        for lo, hi in self.history_windows:
            if not float(lo * 24).is_integer() or not float(hi * 24).is_integer():
                raise ValueError("History boundaries must lie on whole hours")
        if self.history_windows[0][1] != 0 or any(
                self.history_windows[i+1][1] > self.history_windows[i][0] for i in range(3)):
            raise ValueError("History windows must be disjoint and ordered recent to oldest, ending at t0")
        if not self.run_name or Path(self.run_name).name != self.run_name:
            raise ValueError("run_name must be a filename component")


def unix(date):
    return float(np.datetime64(date, "s").astype(np.int64))


def cycle_phase(t):
    starts = np.array([unix(d) for d in ("1996-08-01", "2008-12-01", "2019-12-01")])
    ends = np.append(starts[1:], starts[-1] + 11.03 * 365.25 * DAY)
    k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, 2)
    return ((np.asarray(t) - starts[k]) / (ends[k] - starts[k])).astype(np.float32)


def transform_feature(name, x):
    """Match the physical ACE transforms; normalization itself is training-only."""
    x = np.asarray(x, np.float32)
    if any(word in name for word in ("density", "temperature", "mag_bt", "epam_e", "epam_p", "sis_")):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, np.log10(x), np.nan)
    return x


def source_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_datasets(cfg, normalization=None):
    """Load all cached ACE channels, without importing another dataset utility.

    Normalization uses transformed rows in [train_start, train_end) only.
    A resumed run supplies the saved constants instead. Missing measurements
    remain NaN until sample assembly; targets are never reconstructed.
    """
    cfg.validate()
    path = Path(cfg.cache_root) / "ace.npz"
    identity = source_identity(path)
    data = {"ace": {}, "normalization": {}, "source": identity}
    with np.load(path, allow_pickle=False) as archive:
        if "swepam_status_1h" not in archive:
            raise ValueError("ACE cache lacks hourly SWEPAM status. Rebuild it with build_dataset.py ace.")
        for cad in CADENCES:
            raw = archive[f"ace_{cad}"]
            names = [str(n) for n in archive[f"names_{cad}"]]
            start, cadence = float(archive[f"ace_{cad}_start"]), float(archive[f"ace_{cad}_cadence"])
            expected_cadence = {"1m": 60., "5m": 300., "1h": HOUR}[cad]
            if raw.ndim != 2 or raw.shape[1] != len(names) or len(set(names)) != len(names) or cadence != expected_cadence:
                raise ValueError(f"Invalid ACE {cad} grid or channel names")
            if cad == "1h":
                data["speed"] = raw[:, names.index("swepam_speed")].copy().astype(np.float64)
                status = archive["swepam_status_1h"]
                if status.shape != data["speed"].shape:
                    raise ValueError("Hourly SWEPAM status and speed grids differ")
                data["truth_speed"] = np.where((status == 0) & np.isfinite(data["speed"]), data["speed"], np.nan)
                data["hour_start"] = start
            lo = max(0, int(np.ceil((unix(cfg.train_start) - start) / cadence)))
            hi = min(len(raw), int(np.floor((unix(cfg.train_end) - start) / cadence)))
            if hi <= lo:
                raise ValueError(f"No training-period ACE {cad} rows")
            for j, name in enumerate(names):
                key = f"{cad}/{name}"
                x = transform_feature(name, raw[:, j])
                if normalization is None:
                    ref = x[lo:hi]
                    ref = ref[np.isfinite(ref)].astype(np.float64)
                    if len(ref):
                        mean, std = float(ref.mean()), float(ref.std())
                        std = std if std > 1e-6 else 1.
                    else:
                        warnings.warn(f"{key} has no valid training rows; using neutral normalization")
                        mean, std = 0., 1.
                else:
                    mean, std = normalization[key]
                if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
                    raise ValueError(f"Invalid normalization for {key}")
                data["normalization"][key] = [float(mean), float(std)]
                raw[:, j] = (x - mean) / std
            data["ace"][cad] = {"values": raw, "names": names, "start": start, "cadence": cadence}
        data["position"] = np.stack([archive[k] for k in
            ("pos_crln_unwrapped", "pos_crlt", "pos_r_km")], -1).astype(np.float64)
    if source_identity(path) != identity:
        raise ValueError("ACE cache changed while loading; retry after cache publication finishes")
    if len(data["position"]) != len(data["speed"]):
        raise ValueError("Position and hourly speed grids differ")
    # Position interpolation is geometric metadata, never a reconstruction of
    # verifying speeds. Fill missing position rows so the model cannot see NaNs.
    grid = np.arange(len(data["position"]))
    for j in range(3):
        good = np.isfinite(data["position"][:, j])
        if not good.any():
            raise ValueError("No valid ACE position metadata")
        data["position"][:, j] = np.interp(grid, grid[good], data["position"][good, j])
    data["latest_valid"] = np.maximum.accumulate(np.where(np.isfinite(data["speed"]), grid, -1))
    data["latest_truth"] = np.maximum.accumulate(np.where(np.isfinite(data["truth_speed"]), grid, -1))
    data["speed_mean"], data["speed_std"] = data["normalization"]["1h/swepam_speed"]
    print("Loaded ACE channels: " + ", ".join(f"{c}: {len(data['ace'][c]['names'])}" for c in CADENCES), flush=True)
    return data


def hourly_speed(data, times):
    k = np.rint((np.asarray(times) - data["hour_start"]) / HOUR).astype(np.int64)
    truth = data["truth_speed"]
    valid = (k >= 0) & (k < len(truth))
    return np.where(valid, truth[np.clip(k, 0, len(truth) - 1)], np.nan)


def observer_at(data, times):
    x = (np.asarray(times) - data["hour_start"]) / HOUR
    grid = np.arange(len(data["position"]))
    pos = np.stack([np.interp(x, grid, data["position"][:, j]) for j in range(3)], -1)
    pos[..., 0] %= 360.
    return pos.astype(np.float32)


def issue_times(data, cfg, split):
    if split not in ("train", "val"):
        raise ValueError("split must be train or val")
    lo, hi = (unix(getattr(cfg, f"{split}_start")), unix(getattr(cfg, f"{split}_end")))
    k = np.arange(len(data["speed"]))
    t = data["hour_start"] + k * HOUR
    cumulative = np.r_[0, np.cumsum(np.isfinite(data["truth_speed"]))]
    future = cumulative[np.minimum(k + HORIZON + 1, len(k))] - cumulative[np.minimum(k + 1, len(k))]
    recent_hours = int(round(-cfg.history_windows[0][0] * 24))
    past = np.r_[0, np.cumsum(np.isfinite(data["speed"]))]
    has_recent_input = past[k] > past[np.maximum(k - recent_hours, 0)]
    # ACE hourly timestamps mark averaging STARTS. The final target's whole
    # averaging interval must end within its split, and all inputs end by t0.
    good = (t >= lo) & (t + (HORIZON + 1) * HOUR <= hi) & (k + HORIZON < len(k))
    good &= (future >= cfg.min_valid_targets) & has_recent_input
    stride = cfg.train_issue_hours if split == "train" else 6
    good &= np.rint(t / HOUR).astype(np.int64) % stride == 0
    return t[good]


def series_window(data, cad, t0, lo, hi):
    series = data["ace"][cad]
    cadence = series["cadence"]
    n = int(round((hi - lo) * DAY / cadence))
    first = int(np.ceil((t0 + lo * DAY - series["start"]) / cadence - 1e-9))
    idx = first + np.arange(n)
    inside = (idx >= 0) & (idx < len(series["values"]))
    x = np.full((n, len(series["names"])), np.nan, np.float32)
    x[inside] = series["values"][idx[inside]]
    valid = np.isfinite(x)
    last = np.maximum.accumulate(np.where(valid, np.arange(n)[:, None], -1), axis=0)
    age = np.where(last >= 0, (np.arange(n)[:, None] - last) * cadence / 60., -1.).astype(np.float32)
    times = series["start"] + idx * cadence
    return {"values": np.where(valid, x, 0.), "valid": valid, "age_minutes": age,
            "time_days": ((times - t0) / DAY).astype(np.float32), "cycle_phase": cycle_phase(times),
            "observer": observer_at(data, times)}


def make_sample(data, t0, cfg):
    k = int(round((t0 - data["hour_start"]) / HOUR))
    # Model sees at most row k-1; the official persistence baseline may use k.
    previous = int(data["latest_valid"][max(k - 1, 0)]) if k > 0 else -1
    recent = int(round(-cfg.history_windows[0][0] * 24))
    observed = previous >= max(k - recent, 0) and previous >= 0
    last = data["speed"][previous] if observed else data["speed_mean"]
    pidx = int(data["latest_truth"][min(k, len(data["truth_speed"]) - 1)]) if k >= 0 else -1
    persistence = data["truth_speed"][pidx] if pidx >= 0 else np.nan
    target_times = t0 + HOUR * np.arange(1, HORIZON + 1)
    target = hourly_speed(data, target_times)
    valid = np.isfinite(target)
    recurrence = hourly_speed(data, target_times - 27 * DAY)
    return {"inputs": {"ace": {c: [series_window(data, c, t0, lo, hi) for lo, hi in cfg.history_windows] for c in CADENCES},
                       "issue": {"t0_cycle_phase": cycle_phase(t0),
                                 "last_speed_z": np.float32((last - data["speed_mean"]) / data["speed_std"]),
                                 "last_speed_valid": np.bool_(observed)},
                       "target_geometry": {"time_days": (np.arange(1, HORIZON + 1) / 24.).astype(np.float32),
                                           "cycle_phase": cycle_phase(target_times), "observer": observer_at(data, target_times)}},
            "target_kms": np.where(valid, target, 0.).astype(np.float32), "valid": valid,
            "persistence": np.full(HORIZON, persistence, np.float32),
            "recurrence": np.where(np.isfinite(recurrence), recurrence, persistence).astype(np.float32),
            "t0": np.float64(t0)}


def collate(samples):
    return jax.tree_util.tree_map(lambda *xs: np.stack(xs), *samples)


def make_batch(data, times, cfg, pad=False):
    samples = [make_sample(data, t, cfg) for t in times]
    n = len(samples)
    if not n:
        raise ValueError("Empty batch")
    if pad:
        samples += [samples[-1]] * (cfg.batch_size - n)
    batch = collate(samples)
    if pad:
        batch["valid"][n:] = False
    batch["n_examples"] = np.int32(n)
    return batch


def data_loader(data, times, cfg, *, training=False, start_batch=0, calibration=False):
    """Deterministic prefetch; batch identity depends on seed/index, not threads."""
    if not len(times):
        raise ValueError("No eligible issue times")
    if training:
        indices = count(start_batch)
        def build(i):
            rng = np.random.default_rng([cfg.seed, i, 1 if calibration else 0])
            return make_batch(data, rng.choice(times, cfg.batch_size), cfg)
    else:
        indices = range(0, len(times), cfg.batch_size)
        def build(i):
            return make_batch(data, times[i:i + cfg.batch_size], cfg, pad=True)
    pool = ThreadPoolExecutor(max_workers=cfg.workers)
    queue = deque()
    try:
        iterator = iter(indices)
        for _ in range(cfg.prefetch):
            i = next(iterator, None)
            if i is None:
                break
            queue.append(pool.submit(build, i))
        while queue:
            batch = queue.popleft().result()
            yield batch
            i = next(iterator, None)
            if i is not None:
                queue.append(pool.submit(build, i))
    finally:
        for future in queue:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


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
            inc[0] = 1.  # ordinary-MSE fallback, same as validation scorer
        else:
            inc = np.diff(q) / (q[-1] - q[0]) / probability
        thresholds.append(q[:-1])
        increments.append(inc)
        probabilities.append(probability)
    return {"thresholds": np.asarray(thresholds, np.float32),
            "increments": np.asarray(increments, np.float32),
            "tail_probability": np.asarray(probabilities, np.float32),
            "valid_probability": valid.mean(0).astype(np.float32)}


def batch_components(prediction, observed, valid, reference, scale_kms):
    """Unbiased population moments under uniform sampling of training issue times.

    Use fixed P_train(valid at lead), not each batch's random valid count. Do
    not divide by a batch sum of tail weights: that would redefine TIMSE.
    """
    valid = jnp.asarray(valid, bool) & jnp.isfinite(observed)
    obs = jnp.where(valid, observed, 0.)
    thresholds = jnp.asarray(reference["thresholds"])
    increments = jnp.asarray(reference["increments"])
    weights = jnp.sum((obs[..., None] >= thresholds[None]) * increments[None], -1)
    error = jnp.where(valid, prediction - obs, 0.) / scale_kms
    e2 = error ** 2
    denom = prediction.shape[0] * jnp.asarray(reference["valid_probability"])
    return e2.sum(0) / denom, (weights * e2).sum(0) / denom


def compositional_loss(mse, timse, running_mse, running_timse, floor):
    """Use PREVIOUS running moments for the outer gradient, detached from AD."""
    a = jax.lax.stop_gradient(jnp.maximum(running_mse, floor))
    b = jax.lax.stop_gradient(jnp.maximum(running_timse, floor))
    score = (a * b) ** .25
    return jnp.mean(score / (4. * a) * mse + score / (4. * b) * timse)


def competition_loss(prediction, observed, valid):
    """Original per-batch geometric score, for an explicitly selected ablation."""
    valid = jnp.asarray(valid, bool) & jnp.isfinite(observed)
    n = valid.sum(0)
    y = jnp.sort(jnp.where(valid, observed, jnp.inf), axis=0).T
    positions = jnp.linspace(0., 1., 101)[None] * jnp.maximum(n[:, None] - 1, 0)
    lo = jnp.floor(positions).astype(jnp.int32)
    hi = jnp.minimum(lo + 1, jnp.maximum(n[:, None] - 1, 0))
    low, high = jnp.take_along_axis(y, lo, 1), jnp.take_along_axis(y, hi, 1)
    q = jnp.where(n[:, None] > 0, low + (positions - lo) * (high - low), 0.)
    q = jax.lax.stop_gradient(q)
    obs = jnp.where(valid, observed, 0.)
    e2 = jnp.where(valid, (prediction - obs) ** 2, 0.)
    mse = e2.sum(0) / jnp.maximum(n, 1)
    above = valid.T[:, None, :] & (obs.T[:, None, :] >= q[..., None])
    tails = (above * e2.T[:, None, :]).sum(-1) / jnp.maximum(above.sum(-1), 1)
    span = q[:, -1] - q[:, 0]
    timse = jnp.sum(jnp.diff(q, axis=-1) * tails[:, :-1], -1) / jnp.where(span > 0, span, 1.)
    timse = jnp.where(span > 0, timse, mse)
    scores = ((mse + 1e-6) * (timse + 1e-6)) ** .25
    return jnp.where(n > 0, scores, 0.).sum() / jnp.maximum((n > 0).sum(), 1)


def score_summary(prediction, observed, valid, persistence):
    """Exact full-population official metric, float64 NumPy and linear quantiles."""
    observed = np.asarray(observed, np.float64)
    pred = np.asarray(prediction, np.float64)
    valid = np.asarray(valid, bool) & np.isfinite(observed)
    missing = ~np.isfinite(pred)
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
        q = np.quantile(y, np.linspace(0., 1., 101), method="linear")
        if q[-1] == q[0]:
            timse[lead] = mse[lead]
        else:
            idx = np.searchsorted(y, q[:-1], side="left")
            tail_sum = np.r_[np.cumsum(errors[::-1])[::-1], 0.]
            timse[lead] = np.dot(np.diff(q), tail_sum[idx] / (len(y) - idx)) / (q[-1] - q[0])
    rmse, trmse = np.sqrt(mse), np.sqrt(timse)
    score = (mse * timse) ** .25
    errors = (pred - observed)[valid]
    return {"S_final": float(score.mean()), "S_49_72": float(score[48:].mean()) if horizon >= 72 else float("nan"),
            "rmse_mean": float(rmse.mean()), "trmse_mean": float(trmse.mean()),
            "bias_mean": float(errors.mean()) if len(errors) else float("nan"),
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


def make_predict(model, mean, std):
    @jax.jit
    def predict(params, inputs):
        return mean + std * model.apply({"params": params}, **inputs)["speed_z"]
    return predict


def make_train_step(cfg, reference, mean, std):
    reference = jax.tree_util.tree_map(jnp.asarray, reference)
    @jax.jit
    def step(state, inputs, observed, valid):
        key, dropout_key = jax.random.split(state.rng)
        def loss_fn(params):
            out = state.apply_fn({"params": params}, **inputs, deterministic=False,
                                 rngs={"dropout": dropout_key})
            prediction = mean + std * out["speed_z"]
            mse, timse = batch_components(prediction, observed, valid, reference, cfg.loss_scale_kms)
            if cfg.objective == "stable_timse":
                loss = compositional_loss(mse, timse, state.running_mse, state.running_timse, cfg.moment_floor)
            else:
                loss = competition_loss(prediction, observed, valid) / cfg.loss_scale_kms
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


def calibrate_moments(state, predict, data, times, cfg, reference):
    stream = data_loader(data, times, cfg, training=True, calibration=True)
    moments = []
    try:
        for _ in range(cfg.calibration_batches):
            batch = next(stream)
            pred = predict(state.params, batch["inputs"])
            moments.append(jax.device_get(batch_components(pred, batch["target_kms"], batch["valid"], reference, cfg.loss_scale_kms)))
    finally:
        stream.close()
    mse, timse = np.asarray(moments).mean(0)
    if not np.isfinite(mse).all() or not np.isfinite(timse).all():
        raise ValueError("Nonfinite initial calibration moments")
    return state.replace(running_mse=jnp.asarray(np.maximum(mse, cfg.moment_floor)),
                         running_timse=jnp.asarray(np.maximum(timse, cfg.moment_floor)))


def evaluate(params, predict, data, times, cfg):
    collected = {k: [] for k in ("model", "observed", "valid", "persistence", "recurrence")}
    stream = data_loader(data, times, cfg)
    n_forecasts = 0
    try:
        for i, batch in enumerate(stream):
            if cfg.eval_max_batches is not None and i >= cfg.eval_max_batches:
                break
            n = int(batch["n_examples"])
            collected["model"].append(np.asarray(predict(params, batch["inputs"]))[:n])
            for dest, src in (("observed", "target_kms"), ("valid", "valid"),
                              ("persistence", "persistence"), ("recurrence", "recurrence")):
                collected[dest].append(batch[src][:n])
            n_forecasts += n
    finally:
        stream.close()
    arrays = {k: np.concatenate(v) for k, v in collected.items()}
    arrays["climatology"] = np.full_like(arrays["observed"], data["speed_mean"])
    scores = {name: score_summary(arrays[name], arrays["observed"], arrays["valid"], arrays["persistence"])
              for name in ("model", "persistence", "recurrence", "climatology")}
    return {"scores": scores, "n_forecasts": n_forecasts, "full_split": n_forecasts == len(times)}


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
        raise ValueError("ACE cache changed since checkpoint; start a new experiment")
    if meta["architecture_sha256"] != architecture_sha256() or meta["model_cfg"] != json_safe(asdict(model_cfg)):
        raise ValueError("Checkpoint architecture differs")
    ignored = {"checkpoint_dir", "run_name", "resume", "wandb_project", "max_runtime_hours", "eval_every", "log_every", "workers", "prefetch"}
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
    start = time.monotonic()
    resume = read_checkpoint(cfg.resume) if cfg.resume else None
    data = load_datasets(cfg, None if resume is None else resume["metadata"]["normalization"])
    train_times, val_times = (issue_times(data, cfg, split) for split in ("train", "val"))
    if not len(train_times) or not len(val_times):
        raise ValueError("No eligible training or validation issue times")
    if resume is not None:
        check_resume(resume, data, cfg, model_cfg)
        reference = resume["metadata"]["tail_reference"]
    else:
        targets = hourly_speed(data, train_times[:, None] + HOUR * np.arange(1, HORIZON + 1))
        reference = fit_tail_reference(targets, np.isfinite(targets))
        del targets
    model = ACERNN(model_cfg)
    example = make_batch(data, train_times[:1], cfg)
    state, schedule = create_train_state(model, example, cfg)
    predict = make_predict(model, data["speed_mean"], data["speed_std"])
    best, history = float("inf"), []
    if resume is not None:
        state = serialization.from_state_dict(state, resume["state"])
        best, history = resume["metadata"]["best_score"], resume["metadata"]["history"]
    else:
        state = calibrate_moments(state, predict, data, train_times, cfg, reference)
    prefix = Path(cfg.checkpoint_dir) / cfg.run_name
    latest_path, best_path = str(prefix) + "_latest.msgpack", str(prefix) + "_best.msgpack"
    if not cfg.resume and (Path(latest_path).exists() or Path(best_path).exists()):
        raise FileExistsError("Run checkpoints already exist; use a new --run-name or --resume")
    if int(state.step) >= cfg.num_steps:
        raise ValueError("Checkpoint already reached the configured training horizon")
    step_fn = make_train_step(cfg, reference, data["speed_mean"], data["speed_std"])
    n_params = sum(p.size for p in jax.tree_util.tree_leaves(state.params))
    print(f"ACE RNN: {n_params:,} parameters; {len(train_times):,} training / {len(val_times):,} validation issue times", flush=True)
    print(f"Objective {cfg.objective}; fixed training reference; running decay {cfg.moment_decay}; validation every 6 h", flush=True)
    if cfg.eval_max_batches is not None:
        print("SMOKE/PARTIAL evaluation: scores are not full-validation competition scores", flush=True)
    run = None
    if cfg.wandb_project:
        import wandb
        run = wandb.init(project=cfg.wandb_project, name=cfg.run_name,
                         config={"train": json_safe(asdict(cfg)), "model": json_safe(asdict(model_cfg)), "n_params": n_params})
    stream = data_loader(data, train_times, cfg, training=True, start_batch=int(state.step))

    def evaluate_and_save(reason):
        nonlocal best
        step = int(state.step)
        result = evaluate(state.params, predict, data, val_times, cfg)
        m = result["scores"]["model"]
        if not np.isfinite(m["S_final"]):
            raise ValueError("Validation score is not finite; verify target coverage")
        improved = m["S_final"] < best
        best = min(best, m["S_final"])
        history.append({"step": step, **result})
        baseline = result["scores"]["persistence"]["S_final"]
        print(f"[eval {step}] S_final {m['S_final']:.2f} | RMSE {m['rmse_mean']:.2f} | "
              f"TRMSE {m['trmse_mean']:.2f} | bias {m['bias_mean']:+.2f} | S49-72 {m['S_49_72']:.2f} | "
              f"persistence {baseline:.2f} | {result['n_forecasts']} forecasts", flush=True)
        metadata = {"version": CHECKPOINT_VERSION, "stage": "ace_rnn", "step": step,
                    "train_cfg": json_safe(asdict(cfg)), "model_cfg": json_safe(asdict(model_cfg)),
                    "normalization": data["normalization"], "source": data["source"],
                    "feature_names": {c: data["ace"][c]["names"] for c in CADENCES},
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
            state, metrics = step_fn(state, batch["inputs"], batch["target_kms"], batch["valid"])
            metrics = jax.device_get(metrics)
            if not bool(metrics["finite"]):
                raise FloatingPointError("Nonfinite training update rejected; state was not advanced")
            step = int(state.step)
            if step % cfg.log_every == 0:
                print(f"step {step} | surrogate {metrics['loss']:.5f} | running S estimate {metrics['running_S_kms']:.2f} km/s | "
                      f"|g| {metrics['grad_norm']:.2f} | lr {float(schedule(step-1)):.2e}", flush=True)
                if run is not None:
                    loss_name = "surrogate_loss" if cfg.objective == "stable_timse" else "batch_competition_loss"
                    run.log({**{f"train/{loss_name if k == 'loss' else k}": float(v) for k, v in metrics.items()},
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = TrainConfig()
    for flag in ("cache-root", "train-start", "train-end", "val-start", "val-end", "checkpoint-dir", "run-name", "wandb-project", "resume"):
        parser.add_argument("--" + flag, default=getattr(defaults, flag.replace("-", "_")))
    for flag in ("batch-size", "num-steps", "warmup-steps", "calibration-batches", "seed", "workers", "prefetch", "eval-every", "log-every", "train-issue-hours", "min-valid-targets"):
        parser.add_argument("--" + flag, type=int, default=getattr(defaults, flag.replace("-", "_")))
    parser.add_argument("--steps", type=int, dest="num_steps", default=argparse.SUPPRESS)
    for flag in ("peak-lr", "end-lr-fraction", "weight-decay", "grad-clip", "loss-scale-kms", "moment-decay", "moment-floor", "max-runtime-hours"):
        parser.add_argument("--" + flag, type=float, default=getattr(defaults, flag.replace("-", "_")))
    parser.add_argument("--objective", choices=("stable_timse", "competition"), default=defaults.objective)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    model_defaults = ACERNNConfig()
    for flag in ("dim", "heads", "encoder-layers", "sphere-nodes", "sphere-layers", "local-neighbors", "recent-token-minutes", "older-token-minutes"):
        parser.add_argument("--" + flag, type=int, default=getattr(model_defaults, flag.replace("-", "_")))
    parser.add_argument("--dropout-rate", type=float, default=model_defaults.dropout_rate)
    args = vars(parser.parse_args())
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
        cfg.history_windows = tuple((hi - .125, hi) for hi in (0., -27., -54., -81.))
        if cfg.run_name == defaults.run_name:
            cfg.run_name += "_smoke"
        model_kwargs.update(dim=8, heads=2, encoder_layers=1, sphere_nodes=8, sphere_layers=1, local_neighbors=3)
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
    mse, timse = batch_components(jnp.asarray(prediction), jnp.asarray(observed), valid, reference, 100.)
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
    a, b = batch_components(x, observed, valid, reference, 100.)
    def exact(p):
        aa, bb = batch_components(p, observed, valid, reference, 100.)
        return jnp.mean((aa * bb) ** .25)
    def surrogate(p):
        aa, bb = batch_components(p, observed, valid, reference, 100.)
        return compositional_loss(aa, bb, a, b, 1e-6)
    np.testing.assert_allclose(jax.grad(exact)(x), jax.grad(surrogate)(x), rtol=3e-5, atol=1e-9)
    # Partitioned batches recover full moments with fixed population denominators.
    aa, bb = [], []
    for indices in np.array_split(np.arange(len(observed)), 9):
        av, bv = batch_components(x[indices], observed[indices], valid[indices], reference, 100.)
        aa.append(np.asarray(av) * len(indices)); bb.append(np.asarray(bv) * len(indices))
    np.testing.assert_allclose(np.sum(aa, 0)/len(x), a, rtol=2e-6)
    np.testing.assert_allclose(np.sum(bb, 0)/len(x), b, rtol=2e-6)
    # Masked NaN labels neither affect the objective nor its gradients.
    masked = np.where(valid, observed, np.nan)
    ma, mb = batch_components(x, masked, valid, reference, 100.)
    np.testing.assert_array_equal(ma, a); np.testing.assert_array_equal(mb, b)
    grad = jax.grad(lambda p: sum(jnp.sum(v) for v in batch_components(p, masked, valid, reference, 100.)))(x)
    assert np.isfinite(grad).all() and np.all(np.asarray(grad)[~valid] == 0.)
    constant = np.full((8, 3), 400.)
    ref = fit_tail_reference(constant, np.ones_like(constant, bool))
    ca, cb = batch_components(jnp.asarray(constant + 10.), constant, np.ones_like(constant, bool), ref, 100.)
    np.testing.assert_allclose(ca, cb)
    missing = prediction.copy(); missing[0, 0] = np.nan
    fallback = score_summary(missing, observed, valid, prediction)
    np.testing.assert_allclose(fallback["S_final"], official["S_final"])
    np.testing.assert_allclose(float(competition_loss(x, observed, valid)), official["S_final"], rtol=2e-6)
    # Empty-label batches have zero contribution and finite zero gradients.
    empty = np.zeros_like(valid)
    assert float(compositional_loss(*batch_components(x, masked, empty, reference, 100.), a, b, 1e-6)) == 0.
    print("Self-tests passed: exact TIMSE, velocity integration, gradient equivalence, population normalization, missing labels/predictions and constant targets", flush=True)


if __name__ == "__main__":
    main()
