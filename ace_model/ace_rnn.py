"""ACE-only sequence-to-sequence LSTM with a fixed Carrington sphere memory.

Input contract matches dataset.data_loader: ace[cadence] holds four history
windows, each with values/valid (B,T,F), age_minutes (optional), time_days,
cycle_phase and observer (Carrington longitude deg, latitude deg, radius km).
All supplied feature columns are used; no solar images, EVE, teacher or future
speed observations are accepted. Output speed_z is (B, horizon_hours).

Each cadence is pooled with feature-wise masks, ordered oldest to newest, then
encoded by a masked LSTM. Geometry-biased attention maps the encoded sequences
onto a fixed sphere. An autoregressive LSTM reads that sphere at every forecast
hour using ballistic source locations and emission times. The sphere does not
advance during decoding. Temporal gaps are explicit, never treated as contiguous.

Reference: https://arxiv.org/abs/2002.10953v1 (LSTM/attention for CME
classification, not a solar-wind-speed seq2seq model). The spherical memory and
regression decoder here are an adaptation, not a reproduction of that paper.
The architecture contains no training loss; TIMSE belongs in the training loop.
"""
from dataclasses import dataclass
from typing import Mapping
import math

import jax
import jax.numpy as jnp
import flax.linen as nn

ACE_CADENCES = (("1m", 1), ("5m", 5), ("1h", 60))
RSUN_KM = 696000.


@dataclass(frozen=True)
class ACERNNConfig:
    dim: int = 64
    heads: int = 4
    encoder_layers: int = 2
    sphere_nodes: int = 192
    sphere_layers: int = 1
    local_neighbors: int = 12
    horizon_hours: int = 72
    dropout_rate: float = .1
    recent_token_minutes: int = 30
    older_token_minutes: int = 240
    rotation_period_days: float = 27.2753
    sidereal_period_days: float = 25.38
    source_surface_rsun: float = 2.5
    speed_hypotheses_kms: tuple = (300., 400., 500., 600., 700., 800.)
    spatial_width_deg: float = 25.
    temporal_width_days: float = 8.

    def __post_init__(self):
        counts = (self.dim, self.heads, self.encoder_layers, self.sphere_nodes,
                  self.local_neighbors, self.horizon_hours,
                  self.recent_token_minutes, self.older_token_minutes)
        if any(not isinstance(v, int) or v < 1 for v in counts) or self.sphere_layers < 0:
            raise ValueError("Dimensions, layer counts and pooling widths must be positive")
        if self.dim % self.heads:
            raise ValueError("dim must be divisible by heads")
        if not 0 <= self.dropout_rate < 1:
            raise ValueError("dropout_rate must be in [0, 1)")
        positive = (self.rotation_period_days, self.sidereal_period_days,
                    self.source_surface_rsun, self.spatial_width_deg,
                    self.temporal_width_days, *self.speed_hypotheses_kms)
        if not self.speed_hypotheses_kms or any(not math.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("Geometry scales and speed hypotheses must be finite and positive")


def sphere_grid(n):
    i = jnp.arange(n, dtype=jnp.float32)
    z = 1. - 2. * (i + .5) / n
    phi = i * (jnp.pi * (3. - jnp.sqrt(5.)))
    r = jnp.sqrt(jnp.maximum(1. - z * z, 0.))
    return jnp.stack((r * jnp.cos(phi), r * jnp.sin(phi), z), -1)


def lonlat_xyz(lon, lat):
    lon, lat = jnp.deg2rad(lon), jnp.deg2rad(lat)
    return jnp.stack((jnp.cos(lat) * jnp.cos(lon),
                      jnp.cos(lat) * jnp.sin(lon), jnp.sin(lat)), -1)


def time_features(days, phase, period):
    angles = 2. * jnp.pi * days[..., None] / jnp.array([1., period, 365.25])
    return jnp.concatenate((days[..., None] / 89., jnp.sin(angles), jnp.cos(angles),
                            phase[..., None], jnp.sin(2. * jnp.pi * phase[..., None]),
                            jnp.cos(2. * jnp.pi * phase[..., None])), -1)


def ballistic_sources(cfg, observer, days):
    travel = jnp.maximum(observer[..., 2:3] - cfg.source_surface_rsun * RSUN_KM, 1.)
    travel = travel / jnp.asarray(cfg.speed_hypotheses_kms) / 86400.
    lon = observer[..., 0:1] + 360. * travel / cfg.sidereal_period_days
    lat = jnp.broadcast_to(observer[..., 1:2], lon.shape)
    return lonlat_xyz(lon, lat), days[..., None] - travel


class Attention(nn.Module):
    cfg: ACERNNConfig

    @nn.compact
    def __call__(self, query, memory, valid, bias=None):
        cfg = self.cfg
        b, nq, _ = query.shape
        nk, dh = memory.shape[1], cfg.dim // cfg.heads
        q = nn.Dense(cfg.dim, use_bias=False, name="q")(nn.LayerNorm()(query))
        k = nn.Dense(cfg.dim, use_bias=False, name="k")(nn.LayerNorm()(memory))
        v = nn.Dense(cfg.dim, use_bias=False, name="v")(memory)
        q, k, v = (a.reshape(b, n, cfg.heads, dh) for a, n in ((q, nq), (k, nk), (v, nk)))
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(float(dh))
        if bias is not None:
            logits += bias[:, None]
        mask = jnp.broadcast_to(valid[:, None], logits.shape)
        weights = jax.nn.softmax(jnp.where(mask, logits, -1e30), -1)
        weights = jnp.where(mask, weights, 0.)
        weights /= jnp.maximum(weights.sum(-1, keepdims=True), 1e-9)
        out = jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(b, nq, cfg.dim)
        return nn.Dense(cfg.dim, use_bias=False, name="out")(out), weights.mean(1)


class MaskedLSTMStep(nn.Module):
    dim: int

    @nn.compact
    def __call__(self, carry, inputs):
        c, h, last_time = carry
        x, valid, time = inputs
        gap = jnp.log1p(jnp.maximum(time - last_time, 0.) * 24.)[:, None]
        (new_c, new_h), _ = nn.LSTMCell(self.dim)(
            (c, h), jnp.concatenate((x, gap), -1))
        c = jnp.where(valid[:, None], new_c, c)
        h = jnp.where(valid[:, None], new_h, h)
        last_time = jnp.where(valid, time, last_time)
        return (c, h, last_time), jnp.where(valid[:, None], h, 0.)


class ACESequenceEncoder(nn.Module):
    cfg: ACERNNConfig
    cadence_minutes: int

    @nn.compact
    def __call__(self, windows, *, deterministic=True):
        cfg = self.cfg
        if len(windows) != 4:
            raise ValueError("Expected the loader's four ACE history windows")
        values, masks, times, sources, emissions = [], [], [], [], []
        embed = nn.Dense(cfg.dim, name="input_embedding")
        window_embedding = self.param("window_embedding", nn.initializers.normal(.02), (4, cfg.dim))
        for w in (3, 2, 1, 0):
            data = windows[w]
            raw = data["values"]
            valid = data["valid"].astype(bool) & jnp.isfinite(raw)
            age = data.get("age_minutes", jnp.zeros_like(raw))
            age = jnp.where(jnp.isfinite(age), age, -1.)
            # Pool every feature separately: a sparse channel must not be diluted
            # by missing rows or by another instrument's coverage.
            width = cfg.recent_token_minutes if w == 0 else cfg.older_token_minutes
            p = max(1, width // self.cadence_minutes)
            b, length, f = raw.shape
            pad = (-length) % p

            def blocks(a):
                a = jnp.pad(a, ((0, 0), (0, pad)) + ((0, 0),) * (a.ndim - 2))
                return a.reshape(b, -1, p, *a.shape[2:])

            vm = blocks(valid)
            count = vm.sum(2)
            pooled = blocks(jnp.where(valid, raw, 0.)).sum(2) / jnp.maximum(count, 1)
            age_known = age >= 0.
            age_count = blocks(age_known).sum(2)
            age_mean = blocks(jnp.where(age_known, age, 0.)).sum(2) / jnp.maximum(age_count, 1)
            parts = (pooled, (count > 0).astype(raw.dtype), count / float(p),
                     jnp.log1p(age_mean) / 12., age_count / float(p))
            row = valid.any(-1)
            rm = blocks(row)
            denom = jnp.maximum(rm.sum(2), 1)
            time = (blocks(data["time_days"]) * rm).sum(2) / denom
            phase = (blocks(data["cycle_phase"]) * rm).sum(2) / denom
            # Pool unit vectors, avoiding longitude wrap at 0/360 degrees.
            source, emission = ballistic_sources(cfg, data["observer"], data["time_days"])
            source = (blocks(source) * rm[..., None, None]).sum(2) / denom[..., None, None]
            emission = (blocks(emission) * rm[..., None]).sum(2) / denom[..., None]
            geo = jnp.concatenate((time_features(time, phase, cfg.rotation_period_days),
                                   source.mean(2), emission.mean(-1, keepdims=True) / 89.), -1)
            x = nn.gelu(embed(jnp.concatenate((*parts, geo), -1))) + window_embedding[w]
            values.append(x)
            masks.append(rm.any(2))
            times.append(time)
            sources.append(source)
            emissions.append(emission.mean(-1))
        x, mask, time, source, emission = (jnp.concatenate(a, 1) for a in
                                          (values, masks, times, sources, emissions))
        final = None
        for layer in range(cfg.encoder_layers):
            zeros = jnp.zeros((x.shape[0], cfg.dim), x.dtype)
            # Start the elapsed-time clock at the oldest window boundary.
            initial_time = windows[3]["time_days"][:, 0]
            scan = nn.scan(MaskedLSTMStep, variable_broadcast="params",
                           split_rngs={"params": False}, in_axes=1, out_axes=1)
            final, x = scan(cfg.dim, name=f"lstm_{layer}")(
                (zeros, zeros, initial_time), (x, mask, time))
            x = nn.Dropout(cfg.dropout_rate, name=f"dropout_{layer}")(x, deterministic=deterministic)
        return x, mask, source, emission, final[1]


class SphereMemory(nn.Module):
    cfg: ACERNNConfig

    @nn.compact
    def __call__(self, memory, valid, source, emission, context, nodes, *, deterministic=True):
        cfg = self.cfg
        query = nn.Dense(cfg.dim, name="position")(nodes)[None]
        query = query + nn.Dense(cfg.dim, name="context")(context)[:, None]
        dot = jnp.einsum("nd,btkd->bntk", nodes, source)
        width = jnp.deg2rad(cfg.spatial_width_deg)
        bias = jax.scipy.special.logsumexp((dot - 1.) / width ** 2, -1)
        bias -= jnp.log(source.shape[2])
        update, weights = Attention(cfg, name="history_read")(query, memory, valid[:, None, :], bias)
        sphere = nn.LayerNorm()(query + update)
        node_time = jnp.einsum("bnt,bt->bn", weights, emission)
        dot = nodes @ nodes.T
        k = min(cfg.local_neighbors, cfg.sphere_nodes)
        neighbor = dot >= jnp.sort(dot, -1)[:, -k, None]
        neighbor = jnp.broadcast_to(neighbor[None], (memory.shape[0], *neighbor.shape))
        for layer in range(cfg.sphere_layers):
            update, _ = Attention(cfg, name=f"local_{layer}")(sphere, sphere, neighbor)
            update = nn.Dropout(cfg.dropout_rate)(update, deterministic=deterministic)
            sphere = nn.LayerNorm()(sphere + update)
            sphere = nn.LayerNorm()(sphere + nn.Dense(cfg.dim)(nn.gelu(nn.Dense(2 * cfg.dim)(sphere))))
        return sphere, node_time


class DecoderStep(nn.Module):
    cfg: ACERNNConfig
    deterministic: bool = True

    @nn.compact
    def __call__(self, carry, inputs):
        c, h, previous, sphere, node_time, nodes, context = carry
        features, source, emission = inputs
        cfg = self.cfg
        query = nn.Dense(cfg.dim, name="query")(jnp.concatenate((h, previous[:, None], features), -1))
        dot = jnp.einsum("bkd,nd->bkn", source, nodes)
        spatial = (dot - 1.) / jnp.deg2rad(cfg.spatial_width_deg) ** 2
        temporal = -.5 * ((emission[..., None] - node_time[:, None]) / cfg.temporal_width_days) ** 2
        bias = jax.scipy.special.logsumexp(spatial + temporal, axis=1) - jnp.log(source.shape[1])
        valid = jnp.ones((h.shape[0], 1, cfg.sphere_nodes), bool)
        read, _ = Attention(cfg, name="sphere_read")(query[:, None], sphere, valid, bias[:, None])
        x = jnp.concatenate((features, read[:, 0], previous[:, None], context), -1)
        x = nn.Dropout(cfg.dropout_rate)(x, deterministic=self.deterministic)
        (c, h), _ = nn.LSTMCell(cfg.dim, name="lstm")((c, h), x)
        # Predict an increment, starting close to persistence. Predictions remain
        # differentiable when fed back, identically in training and inference.
        delta = nn.Dense(1, kernel_init=nn.initializers.normal(.001), name="speed_increment")(h)[:, 0]
        speed = previous + delta
        return (c, h, speed, sphere, node_time, nodes, context), speed


class ACERNN(nn.Module):
    cfg: ACERNNConfig

    @nn.compact
    def __call__(self, ace: Mapping, issue: Mapping, target_geometry: Mapping,
                 *, deterministic=True, return_aux=False):
        cfg = self.cfg
        if target_geometry["time_days"].shape[1] != cfg.horizon_hours:
            raise ValueError("target_geometry length must match horizon_hours")
        phase = issue["t0_cycle_phase"]
        context = jnp.stack((phase, jnp.sin(2. * jnp.pi * phase), jnp.cos(2. * jnp.pi * phase),
                             issue["last_speed_z"], issue["last_speed_valid"].astype(jnp.float32)), -1)
        memory, masks, sources, emissions, summaries = [], [], [], [], []
        for name, minutes in ACE_CADENCES:
            x, valid, source, emission, summary = ACESequenceEncoder(cfg, minutes, name=f"encoder_{name}")(
                ace[name], deterministic=deterministic)
            memory.append(x)
            masks.append(valid)
            sources.append(source)
            emissions.append(emission)
            summaries.append(summary)
        memory, valid, source, emission = (jnp.concatenate(a, 1) for a in (memory, masks, sources, emissions))
        nodes = sphere_grid(cfg.sphere_nodes)
        sphere, node_time = SphereMemory(cfg)(memory, valid, source, emission, context, nodes,
                                             deterministic=deterministic)
        summary = jnp.concatenate((*summaries, sphere.mean(1), context), -1)
        c = jnp.tanh(nn.Dense(cfg.dim, name="initial_cell")(summary))
        h = jnp.tanh(nn.Dense(cfg.dim, name="initial_hidden")(summary))
        source, emission = ballistic_sources(cfg, target_geometry["observer"], target_geometry["time_days"])
        features = time_features(target_geometry["time_days"], target_geometry["cycle_phase"], cfg.rotation_period_days)
        scan = nn.scan(DecoderStep, variable_broadcast="params",
                       split_rngs={"params": False, "dropout": True}, in_axes=1, out_axes=1)
        _, speed = scan(cfg, deterministic, name="decoder")(
            (c, h, issue["last_speed_z"], sphere, node_time, nodes, context), (features, source, emission))
        out = {"speed_z": speed}
        if return_aux:
            out.update(sphere=sphere, sphere_nodes=nodes, sphere_time_days=node_time,
                       history_valid=valid)
        return out
