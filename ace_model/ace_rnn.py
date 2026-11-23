"""ACE forecasting from the native-cadence HDF5 history.

Batched inputs correspond to the HDF5 history, issue and forecast groups.
Each observed row is embedded before attention into local temporal bins.
The decoder reads the resulting memory at each of its 72 forecast steps.
"""
from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp


WINDOWS = ((-8, 0), (-35, -19), (-62, -46), (-89, -73))
HOUR = 3600
DAY = 24 * HOUR
SPEED_CENTER = 400.
SPEED_SCALE = 100.


@dataclass(frozen=True)
class ACERNNConfig:
    dim: int = 64
    heads: int = 4
    horizon_hours: int = 72
    dropout_rate: float = .1

    def __post_init__(self):
        if any(not isinstance(x, int) or x < 1 for x in
               (self.dim, self.heads, self.horizon_hours)):
            raise ValueError("Dimensions, head count and horizon must be positive integers")
        if self.dim % self.heads:
            raise ValueError("dim must be divisible by heads")
        if not 0 <= self.dropout_rate < 1:
            raise ValueError("dropout_rate must be in [0, 1)")


def temporal_features(seconds):
    hours = jnp.asarray(seconds, jnp.float32) / HOUR
    phase = 2 * jnp.pi * hours / 24
    return jnp.stack((hours / (89 * 24), jnp.sin(phase), jnp.cos(phase)), axis=-1)


def observer_features(observer, valid):
    position = jnp.where(valid[..., None], observer, 0.)
    longitude, latitude = jnp.deg2rad(position[..., 0]), jnp.deg2rad(position[..., 1])
    features = jnp.stack((jnp.sin(longitude), jnp.cos(longitude), latitude,
                          (position[..., 2] - 1.5e8) / 1.5e7), axis=-1)
    return jnp.where(valid[..., None], features, 0.)


def masked_attention(logits, mask):
    weights = jax.nn.softmax(jnp.where(mask, logits, -1e30), axis=-1)
    weights = jnp.where(mask, weights, 0.)
    return weights / jnp.maximum(weights.sum(axis=-1, keepdims=True), 1e-9)


class TemporalWindowEncoder(nn.Module):
    """Embed native rows and gather only the neighbors of each bin center."""

    cfg: ACERNNConfig
    window: int
    cadence_seconds: int
    bin_seconds: int

    @nn.compact
    def __call__(self, data):
        cfg = self.cfg
        lo, hi = (days * DAY for days in WINDOWS[self.window])
        rows_per_bin = self.bin_seconds // self.cadence_seconds
        bins = (hi - lo) // self.bin_seconds
        values = jnp.asarray(data["values"], jnp.float32)
        if values.ndim != 3 or values.shape[1] != bins * rows_per_bin:
            raise ValueError(f"Window {self.window} expects {bins * rows_per_bin} native rows")
        stamps = jnp.asarray(data["time_offset_seconds"], jnp.float32)
        if stamps.shape != values.shape[:2]:
            raise ValueError("History timestamps must match the batch and native rows")
        observed = jnp.asarray(data["observed"], bool) & jnp.isfinite(values)
        valid = observed.any(axis=-1) & jnp.asarray(data["token_valid"], bool)
        age = jnp.asarray(data["age_mean_minutes"], jnp.float32)
        age_known = (jnp.asarray(data["age_count"]) > 0) & jnp.isfinite(age)
        age = jnp.log1p(jnp.maximum(jnp.where(age_known, age, 0.), 0.)) / 12.
        inputs = jnp.concatenate((
            jnp.where(observed, values, 0.), observed, age, age_known,
            temporal_features(stamps), observer_features(data["observer"], valid),
        ), axis=-1)
        embedded = nn.Dense(cfg.dim, name="embed_out")(
            nn.gelu(nn.Dense(cfg.dim, name="embed_in")(inputs)))

        # A row contributes to a bin when it lies at most one full bin width
        # from its center. Gather a fixed neighborhood on the regular grid.
        centers = lo + (jnp.arange(bins) + .5) * self.bin_seconds
        first = jnp.arange(bins) * rows_per_bin - rows_per_bin // 2
        indices = first[:, None] + jnp.arange(2 * rows_per_bin + 1)
        inside = (indices >= 0) & (indices < values.shape[1])
        indices = jnp.clip(indices, 0, values.shape[1] - 1)
        distance = (stamps[:, indices] - centers[None, :, None]) / self.bin_seconds
        eligible = inside[None] & (jnp.abs(distance) <= 1.)
        local_mask = eligible & valid[:, indices]
        coverage = local_mask.sum(axis=-1, keepdims=True) / jnp.maximum(
            eligible.sum(axis=-1, keepdims=True), 1)

        width = cfg.dim // cfg.heads
        queries = nn.Dense(cfg.dim, name="query")(temporal_features(centers)).reshape(bins, cfg.heads, width)
        keys = nn.Dense(cfg.dim, use_bias=False, name="key")(embedded)
        vals = nn.Dense(cfg.dim, use_bias=False, name="value")(embedded)
        keys, vals = (x[:, indices].reshape(values.shape[0], bins, -1, cfg.heads, width)
                      for x in (keys, vals))
        logits = jnp.einsum("nhd,bnkhd->bnhk", queries, keys) / jnp.sqrt(float(width))
        # Learn a per-head preference for relative time within the neighborhood.
        time_bias = nn.Dense(cfg.heads, use_bias=False, name="relative_time")(
            jnp.stack((distance, jnp.abs(distance)), axis=-1))
        weights = masked_attention(logits + jnp.swapaxes(time_bias, -1, -2),
                                   local_mask[:, :, None, :])
        read = jnp.einsum("bnhk,bnkhd->bnhd", weights, vals).reshape(values.shape[0], bins, cfg.dim)
        return nn.Dense(cfg.dim, use_bias=False, name="readout")(read), coverage, centers


class RecentFusion(nn.Module):
    dim: int

    @nn.compact
    def __call__(self, five_minute, hourly, coverage_five_minute, coverage_hourly, centers):
        time = jnp.broadcast_to(temporal_features(centers),
                                (*hourly.shape[:2], 3))
        inputs = jnp.concatenate((five_minute, hourly, coverage_five_minute,
                                  coverage_hourly, time), axis=-1)
        fused = nn.Dense(self.dim, name="slot_fusion")(inputs)
        correction = nn.Conv(self.dim, kernel_size=(3,), padding="SAME", name="neighbors")(
            nn.LayerNorm()(fused))
        return fused + nn.Dense(self.dim, name="correction")(nn.gelu(correction))


class ForecastStep(nn.Module):
    cfg: ACERNNConfig
    deterministic: bool

    @nn.compact
    def __call__(self, carry, features):
        cell, hidden, previous, keys, values = carry
        cfg = self.cfg
        width = cfg.dim // cfg.heads
        context = jnp.concatenate((hidden, previous[:, None], features), axis=-1)
        query = nn.Dense(cfg.dim, name="query")(context).reshape(-1, cfg.heads, width)
        logits = jnp.einsum("bhd,bnhd->bhn", query, keys) / jnp.sqrt(float(width))
        read = jnp.einsum("bhn,bnhd->bhd", jax.nn.softmax(logits, axis=-1), values)
        read = read.reshape(-1, cfg.dim)
        inputs = jnp.concatenate((read, previous[:, None], features), axis=-1)
        inputs = nn.Dropout(cfg.dropout_rate)(inputs, deterministic=self.deterministic)
        (cell, hidden), _ = nn.LSTMCell(cfg.dim, name="lstm")((cell, hidden), inputs)
        delta = nn.Dense(1, kernel_init=nn.initializers.normal(.001), name="speed_increment")(hidden)
        speed = previous + delta[:, 0]
        return (cell, hidden, speed, keys, values), SPEED_CENTER + SPEED_SCALE * speed


class ACERNN(nn.Module):
    """Read batched HDF5 groups and return speed_kms with shape (batch, leads).

    history has cadence/window_N mappings, issue contains last_speed_kms and
    last_speed_valid, and forecast contains observer with shape (batch, leads, 3).
    """

    cfg: ACERNNConfig

    @nn.compact
    def __call__(self, history, issue, forecast, *, deterministic=True, return_aux=False):
        cfg = self.cfg
        recent_5m, coverage_5m, centers = TemporalWindowEncoder(
            cfg, 0, 300, HOUR, name="recent_5m")(history["5m"]["window_0"])
        recent_1h, coverage_1h, _ = TemporalWindowEncoder(
            cfg, 0, HOUR, HOUR, name="recent_1h")(history["1h"]["window_0"])
        recent = RecentFusion(cfg.dim, name="recent_fusion")(
            recent_5m, recent_1h, coverage_5m, coverage_1h, centers)
        rotations, rotation_coverage = [], []
        for window in range(1, len(WINDOWS)):
            encoded, coverage, times = TemporalWindowEncoder(
                cfg, window, HOUR, 6 * HOUR, name=f"rotation_{window}")(
                history["1h"][f"window_{window}"])
            annotations = jnp.broadcast_to(temporal_features(times), (*encoded.shape[:2], 3))
            rotations.append(nn.Dense(cfg.dim, name=f"rotation_context_{window}")(
                jnp.concatenate((encoded, coverage, annotations), axis=-1)))
            rotation_coverage.append(coverage)

        memory = nn.LayerNorm(name="memory_norm")(jnp.concatenate((recent, *rotations), axis=1))
        batch = memory.shape[0]
        keys, values = (nn.Dense(cfg.dim, name=name)(memory).reshape(
            batch, -1, cfg.heads, cfg.dim // cfg.heads) for name in ("memory_key", "memory_value"))
        speed = jnp.asarray(issue["last_speed_kms"], jnp.float32).reshape(batch)
        speed_valid = jnp.asarray(issue["last_speed_valid"], bool).reshape(batch) & jnp.isfinite(speed)
        previous = (jnp.where(speed_valid, speed, SPEED_CENTER) - SPEED_CENTER) / SPEED_SCALE
        summary = jnp.concatenate((memory.mean(axis=1), previous[:, None],
                                   speed_valid[:, None]), axis=-1)
        cell = jnp.tanh(nn.Dense(cfg.dim, name="initial_cell")(summary))
        hidden = jnp.tanh(nn.Dense(cfg.dim, name="initial_hidden")(summary))

        observer = jnp.asarray(forecast["observer"], jnp.float32)
        if observer.shape != (batch, cfg.horizon_hours, 3):
            raise ValueError("Forecast observer must have shape (batch, horizon_hours, 3)")
        lead = HOUR * jnp.arange(1, cfg.horizon_hours + 1)
        time = jnp.broadcast_to(temporal_features(lead), (batch, cfg.horizon_hours, 3))
        features = jnp.concatenate((time, observer_features(observer, jnp.isfinite(observer).all(axis=-1))),
                                   axis=-1)
        decoder = nn.scan(ForecastStep, variable_broadcast="params",
                          split_rngs={"params": False, "dropout": True}, in_axes=1, out_axes=1)
        _, speed_kms = decoder(cfg, deterministic, name="decoder")(
            (cell, hidden, previous, keys, values), features)
        result = {"speed_kms": speed_kms}
        if return_aux:
            result.update(recent=recent, rotations=jnp.stack(rotations, axis=1),
                          recent_coverage=jnp.concatenate((coverage_5m, coverage_1h), axis=-1),
                          rotation_coverage=jnp.stack(rotation_coverage, axis=1))
        return result
