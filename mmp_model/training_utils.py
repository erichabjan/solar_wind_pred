"""Shared optimization, validation, checkpoint and run-loop infrastructure."""
from dataclasses import dataclass, asdict
from typing import Optional
import os
import sys
import time
import pickle
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training import train_state
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.data_loader import (NORM, NORM_TARGET_KEY, LoaderConfig, SolarWindArchive,
    speed_to_kms, train_batches, eval_batches, issue_times)
from evaluation.metrics import competition_loss, score_summary

@dataclass
class TrainConfig:
    num_steps: int = 100_000
    peak_lr: float = 3e-4
    warmup_steps: int = 2_000
    end_lr_fraction: float = 0.05
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    loss_scale_kms: float = 100.0          # the score (km/s) is divided by this so the loss is O(1)
    output_weight: float = 0.5
    alignment_weight: float = 0.1          # MMP: projection-to-encoder slot MSE
    eval_every: int = 2_000
    eval_max_batches: Optional[int] = None  # None = the whole validation split
    log_every: int = 50
    seed: int = 0
    checkpoint_dir: str = "/scratch/habjan.e/solar_data/checkpoints"
    run_name: str = "teacher"
    max_runtime_hours: float = 7.7          # stop, evaluate and checkpoint before the SLURM limit
    wandb_project: Optional[str] = "solar_wind_teacher"   # None disables wandb
    wandb_entity: str = "erichabjan-northeastern-university"


def model_inputs(batch, with_solar=True):
    """The arrays SolarWindMMP takes, from a loader batch (targets and baselines stay behind)."""
    inputs = {"ace": batch["ace"], "issue": batch["issue"],
              "target_geometry": {k: batch["target"][k] for k in ("time_days", "cycle_phase", "observer")}}
    if with_solar and "solar" in batch:
        inputs["solar"] = batch["solar"]
    return inputs


def create_train_state(model, key, example_batch, tcfg: TrainConfig, student_only=False):
    """Initialize only the modules used by the selected training stage."""
    example = jax.tree_util.tree_map(lambda x: x[:1], model_inputs(example_batch, with_solar=not student_only))
    keep = jnp.ones((1, example_batch["solar_available"].shape[1]), bool)
    params = model.init(key, **example, solar_keep=keep)["params"]
    if tcfg.num_steps <= tcfg.warmup_steps:
        raise ValueError("num_steps must exceed warmup_steps; use --smoke for a short check")
    schedule = optax.warmup_cosine_decay_schedule(
        0.0, tcfg.peak_lr, tcfg.warmup_steps, tcfg.num_steps, tcfg.peak_lr * tcfg.end_lr_fraction)
    tx = optax.chain(optax.clip_by_global_norm(tcfg.grad_clip),
                     optax.adamw(schedule, weight_decay=tcfg.weight_decay))
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx), schedule


def make_predict(model):
    @jax.jit
    def predict(params, inputs):
        return speed_to_kms(model.apply({"params": params}, **inputs, solar_keep=(jnp.ones((inputs["issue"]["last_speed_z"].shape[0], 4), bool) if "solar" in inputs else None))["speed_z"])
    return predict


def collect_predictions(params, predict, archive, split, loader_cfg: LoaderConfig, max_batches=None):
    """Model (ACE-only) and baseline forecasts for every issue time of a split, in km/s.
    Returns t0 (N,), and (N,72) model, observed, valid, persistence, recurrence_27d, climatology."""
    out = {k: [] for k in ("t0", "model", "observed", "valid", "persistence", "recurrence_27d")}
    for batch in eval_batches(archive, split, loader_cfg, max_batches):
        out["t0"].append(batch["t0"])
        out["model"].append(np.asarray(predict(params, model_inputs(batch))))
        out["observed"].append(batch["target"]["speed_kms"])
        out["valid"].append(batch["target"]["valid"])
        out["persistence"].append(batch["baseline"]["persistence_kms"])
        out["recurrence_27d"].append(batch["baseline"]["recurrence_kms"])
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["climatology"] = np.full_like(out["observed"], NORM[NORM_TARGET_KEY][0])
    return out


BASELINES = ("persistence", "recurrence_27d", "climatology")


def score_predictions(preds, mask=None):
    """score_summary for the model and each baseline; mask (N,72) restricts the scored pairs."""
    valid = preds["valid"] if mask is None else preds["valid"] & mask
    return {name: score_summary(preds[name], preds["observed"], valid, preds["persistence"])
            for name in ("model",) + BASELINES}


def evaluate(params, predict, archive, split, loader_cfg: LoaderConfig, max_batches=None):
    """Score the model (ACE-only) and the three baselines over a split's issue times."""
    preds = collect_predictions(params, predict, archive, split, loader_cfg, max_batches)
    return {**score_predictions(preds), "n_forecasts": len(preds["t0"])}


def save_checkpoint(path, state, step, loader_cfg, tcfg, model_cfg, extra):
    """TrainState as flax bytes plus a pickle of everything needed to rebuild and interpret it."""
    tmp = path + ".tmp"
    with open(tmp + ".msgpack", "wb") as f:
        f.write(serialization.to_bytes(state))
    with open(tmp + ".pkl", "wb") as f:
        pickle.dump({"step": int(step), "norm": dict(NORM), "loader_cfg": asdict(loader_cfg),
                     "train_cfg": asdict(tcfg), "model_cfg": asdict(model_cfg), **extra}, f)
    os.replace(tmp + ".msgpack", path + ".msgpack")
    os.replace(tmp + ".pkl", path + ".pkl")


def _scalars(prefix, d):
    return {f"{prefix}/{k}": float(v) for k, v in d.items() if np.ndim(v) == 0}


def train(archive, model, loader_cfg: LoaderConfig, tcfg: TrainConfig, step_factory, teacher=None, teacher_params=None, provenance=None):
    """Train on the training split, scoring the validation split every eval_every steps.

    Keeps <checkpoint_dir>/<run_name>_latest and _best (lowest validation S_final).
    Returns the final TrainState and the history of evaluations.
    """
    if not len(issue_times(archive, "val", loader_cfg)):
        raise ValueError("No validation issue times in configured date range")
    os.makedirs(tcfg.checkpoint_dir, exist_ok=True)
    prefix = os.path.join(tcfg.checkpoint_dir, tcfg.run_name)
    stream = train_batches(archive, loader_cfg)
    batch = next(stream)
    key, init_key = jax.random.split(jax.random.PRNGKey(tcfg.seed))
    state, schedule = create_train_state(model, init_key, batch, tcfg, student_only=teacher is not None)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"model parameters: {n_params:,}; train issue times {len(issue_times(archive, 'train', loader_cfg)):,}, "
          f"val {len(issue_times(archive, 'val', loader_cfg)):,}", flush=True)
    run = None
    if tcfg.wandb_project:
        import wandb
        run = wandb.init(entity=tcfg.wandb_entity, project=tcfg.wandb_project, name=tcfg.run_name,
                         config={"train": asdict(tcfg), "loader": asdict(loader_cfg),
                                 "model": asdict(model.cfg), "n_params": n_params})
    train_step, predict = step_factory(tcfg, teacher, teacher_params), make_predict(model)
    if teacher_params is not None:
        # Exclude solar encoders entirely from the student optimizer and checkpoints.
        state = state.replace(params={k: teacher_params[k] for k in state.params})
    best, history = np.inf, []
    start = time.time()
    wait = 0.0

    def run_eval(step, reason):
        nonlocal best
        t = time.time()
        ev = evaluate(state.params, predict, archive, "val", loader_cfg, tcfg.eval_max_batches)
        history.append({"step": step, **ev})
        m = ev["model"]
        print(f"[eval step {step}] val S_final {m['S_final']:.2f} km/s (S49-72 {m['S_49_72']:.2f}, "
              f"RMSE {m['rmse_mean']:.2f}, TRMSE {m['trmse_mean']:.2f}, bias {m['bias_mean']:+.2f}) | "
              f"persistence {ev['persistence']['S_final']:.2f}, 27-d {ev['recurrence_27d']['S_final']:.2f}, "
              f"climatology {ev['climatology']['S_final']:.2f} | {ev['n_forecasts']} forecasts, "
              f"{time.time() - t:.0f}s", flush=True)
        if run is not None:
            run.log({**{k2: v2 for name in ("model", "persistence", "recurrence_27d", "climatology")
                        for k2, v2 in _scalars(f"val_{name}", ev[name]).items()}}, step=step)
        extra = {"history": history, "reason": reason, "wandb_run_id": None if run is None else run.id, **(provenance or {})}
        save_checkpoint(prefix + "_latest", state, step, loader_cfg, tcfg, model.cfg, extra)
        if m["S_final"] < best:
            best = m["S_final"]
            save_checkpoint(prefix + "_best", state, step, loader_cfg, tcfg, model.cfg, extra)
            print(f"  new best -> {prefix}_best.msgpack", flush=True)

    for step in range(1, tcfg.num_steps + 1):
        if step > 1:
            t = time.time()
            batch = next(stream)
            wait += time.time() - t
        key, step_key = jax.random.split(key)
        state, metrics = train_step(state, model_inputs(batch), batch["target"]["speed_kms"],
                                    batch["target"]["valid"], batch["solar_available"], step_key)
        if step % tcfg.log_every == 0:
            metrics = jax.device_get(metrics)
            elapsed = time.time() - start
            print(f"step {step} | loss {metrics['loss']:.4f} | score {metrics['score_kms']:.1f} km/s | "
                  f"align {metrics['alignment']:.4f} | |g| {metrics['grad_norm']:.2f} | "
                  f"lr {float(schedule(step)):.2e} | {elapsed / step:.2f} s/step "
                  f"({wait / step:.2f} waiting for data) | {elapsed / 3600:.2f} h", flush=True)
            if run is not None:
                run.log({**_scalars("train", metrics), "train/lr": float(schedule(step))}, step=step)
        out_of_time = time.time() - start > tcfg.max_runtime_hours * 3600
        if step % tcfg.eval_every == 0 or step == tcfg.num_steps or out_of_time:
            run_eval(step, "out_of_time" if out_of_time else "scheduled")
        if out_of_time:
            print(f"stopping at step {step}: {tcfg.max_runtime_hours} h runtime limit", flush=True)
            break
    if run is not None:
        run.finish()
    return state, history
