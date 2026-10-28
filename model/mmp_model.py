"""Geometry-aware ACE-only solar-wind forecasting with MMP-style training.

Dependencies: numpy, jax, flax. Run: python solar_wind_mmp.py --smoke-test
CPU fallback: XLA_FLAGS='--xla_cpu_experimental_ynn_fusion_type=' python solar_wind_mmp.py --smoke-test
Layout follows mmp_model.py: configuration, encoders, attention, fusion, head.
This is a model architecture and loss, not a downloader or a training pipeline.
MMP reference: https://arxiv.org/abs/2410.03010
SDOML reference: https://arxiv.org/abs/1903.04538

Input contract (all timestamps use observation time relative to issuance t0):
  ace_1m / ace_5m: four dictionaries, one per HISTORY_WINDOWS_DAYS, containing
    values, valid, age_minutes: (B,T,F); time_days: (B,T), always <= 0.
    Values are transformed/standardized using TRAINING-ONLY statistics.
    valid is per feature, after product/group status and fill-value checks.
    age_minutes is time since that feature was last measured, not window index.
    Pad with valid=False; supply at least one row even for empty windows.
  context: (B,C), issuance-time/calendar/activity features available at inference.
  last_speed_kms: (B,), last valid speed, or training-median fallback if absent.
  connectivity: source_xyz (B,H,K,3), weight (B,H,K), emission_days (B,H,K).
    Source coordinates are Carrington unit vectors; weights sum to one over K.
    Compute only from information available at t0; NEVER future measured speed.
  solar (training only): dictionaries 'hmi', 'aia', 'eve', or None at inference.
    Images: patches (B,P,p,p,C), pixel_valid (same shape), xyz (B,P,3),
      xy (B,P,2), time_days (B,P), on_surface (B,P), valid (B,P).
      Each patch is one position at one historical time; P combines both axes.
      xyz is the patch center in Carrington coordinates at observation time.
      xy is projected position in solar-radius units; off-limb xyz is ignored.
    EVE: values, valid (B,T,F), time_days (B,T).
  solar_keep: (B,3), ordered HMI/AIA/EVE; False hides that modality from forecast.
    Alignment targets still use valid solar observations, never masked features.

All three solar encoders must be initialized using representative training
inputs before applying the same parameters with solar=None. The demo does so.
Image geometry, calibration, vector-basis rotation and ephemerides are upstream.
Horizon H defaults to 4320; returned speed/quantiles have units km/s.
"""
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence
import argparse

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn

Array = jax.Array
HISTORY_WINDOWS_DAYS = ((-8., 0.), (-35., -19.), (-62., -46.), (-89., -73.))
MODALITIES = ('hmi', 'aia', 'eve')


@dataclass(frozen=True)
class SolarWindConfig:
    dim: int = 128
    heads: int = 4
    sphere_nodes: int = 192
    ace_latents: int = 64
    global_slots: int = 8
    horizon_minutes: int = 4320
    recent_patch_minutes: int = 30
    older_patch_minutes: int = 240
    ace_layers: int = 2
    sphere_layers: int = 2
    local_neighbors: int = 12
    surface_radius_deg: float = 18.
    readout_width_deg: float = 25.
    rotation_period_days: float = 27.2753
    alignment_weight: float = 0.1
    all_solar_drop_probability: float = 0.6
    individual_drop_probability: float = 0.25
    speed_residual_scale: float = 100.
    loss_speed_scale: float = 100.
    # Tune mesh resolution, attention widths and temporal compression on validation.

    def __post_init__(self):
        if self.dim % self.heads or self.dim < 8:
            raise ValueError('dim must be >= 8 and divisible by heads')
        if min(self.sphere_nodes, self.ace_latents, self.global_slots,
               self.horizon_minutes, self.recent_patch_minutes,
               self.older_patch_minutes, self.local_neighbors) < 1:
            raise ValueError('Node counts, lengths and pooling widths must be positive')


class MLP(nn.Module):
    features: Sequence[int]
    activate_last: bool = False

    @nn.compact
    def __call__(self, x):
        for i, width in enumerate(self.features):
            x = nn.Dense(width)(x)
            if i + 1 < len(self.features) or self.activate_last:
                x = nn.gelu(x)
        return x


def sphere_grid(n: int) -> Array:
    """Approximately equal-area Fibonacci nodes, shape (N,3)."""
    i = jnp.arange(n, dtype=jnp.float32)
    z = 1. - 2. * (i + .5) / n
    phi = i * (jnp.pi * (3. - jnp.sqrt(5.)))
    r = jnp.sqrt(jnp.maximum(1. - z * z, 0.))
    return jnp.stack((r * jnp.cos(phi), r * jnp.sin(phi), z), -1)


def time_features(days: Array, rotation_days: float = 27.2753) -> Array:
    periods = jnp.array([1. / 24., 1., rotation_days, 365.25, 11. * 365.25])
    phase = 2. * jnp.pi * days[..., None] / periods
    # The 11-year term is a weak feature, not a fixed physical cycle or ephemeris.
    return jnp.concatenate((days[..., None] / 89., jnp.sin(phase), jnp.cos(phase)), -1)


def normalize_xyz(x):
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def masked_mean(x, mask, axis):
    mask = mask.astype(x.dtype)
    return jnp.sum(jnp.where(mask, x, 0.), axis=axis) / jnp.maximum(
        jnp.sum(mask, axis=axis), 1.)


class CrossAttention(nn.Module):
    """Attention with finite zero updates when a query has no valid keys."""
    dim: int
    heads: int

    @nn.compact
    def __call__(self, queries, memory, mask=None, bias=None):
        b, qn, _ = queries.shape
        kn = memory.shape[1]
        hd = self.dim // self.heads
        q = nn.Dense(self.dim, use_bias=False, name='q')(nn.LayerNorm()(queries))
        k = nn.Dense(self.dim, use_bias=False, name='k')(nn.LayerNorm()(memory))
        v = nn.Dense(self.dim, use_bias=False, name='v')(memory)
        q = q.reshape(b, qn, self.heads, hd)
        k = k.reshape(b, kn, self.heads, hd)
        v = v.reshape(b, kn, self.heads, hd)
        logits = jnp.einsum('bqhd,bkhd->bhqk', q, k) / jnp.sqrt(float(hd))
        if bias is not None:
            logits = logits + bias[:, None]
        if mask is None:
            mask = jnp.ones((b, qn, kn), dtype=bool)
        mask = jnp.broadcast_to(mask[:, None], logits.shape)
        weights = jax.nn.softmax(jnp.where(mask, logits, -1e30), axis=-1)
        weights = jnp.where(mask, weights, 0.)
        weights /= jnp.maximum(weights.sum(-1, keepdims=True), 1e-9)
        out = jnp.einsum('bhqk,bkhd->bqhd', weights, v).reshape(b, qn, self.dim)
        return nn.Dense(self.dim, use_bias=False, name='out')(out)


class AttentionBlock(nn.Module):
    dim: int
    heads: int

    @nn.compact
    def __call__(self, queries, memory, mask=None, bias=None):
        h = queries + CrossAttention(self.dim, self.heads)(queries, memory, mask, bias)
        h = h + MLP((2 * self.dim, self.dim))(nn.LayerNorm()(h))
        return nn.LayerNorm()(h)


class ACECadenceEncoder(nn.Module):
    cfg: SolarWindConfig
    cadence_minutes: int

    @nn.compact
    def __call__(self, windows):
        if len(windows) != 4:
            raise ValueError('Supply exactly four separately padded history windows')
        embed = MLP((self.cfg.dim, self.cfg.dim), name='joint_feature_mlp')
        local = nn.Conv(self.cfg.dim, (5,), padding='SAME', name='local_temporal_conv')
        positions = MLP((self.cfg.dim,), name='time_embedding')
        window_embed = self.param('window_embedding', nn.initializers.normal(.02),
                                  (4, self.cfg.dim))
        tokens, validity, times = [], [], []
        for w, data in enumerate(windows):
            x = data['values']
            valid = data['valid'].astype(bool) & jnp.isfinite(x)
            row_valid = valid.any(-1) & jnp.isfinite(data['time_days'])
            row_valid &= data['time_days'] <= 0
            lo, hi = HISTORY_WINDOWS_DAYS[w]
            row_valid &= (data['time_days'] >= lo) & (data['time_days'] <= hi)
            ages = jnp.nan_to_num(data['age_minutes'], nan=1e6, posinf=1e6)
            features = jnp.concatenate((jnp.where(valid, x, 0.), valid.astype(x.dtype),
                                       jnp.log1p(jnp.maximum(ages, 0.)) / 12.), -1)
            h = embed(features)
            h = jnp.where(row_valid[..., None], h, 0.)
            h = h + nn.gelu(local(h))
            t = jnp.nan_to_num(data['time_days'])
            h += positions(time_features(t, self.cfg.rotation_period_days))
            h += window_embed[w]
            width = (self.cfg.recent_patch_minutes if w == 0
                     else self.cfg.older_patch_minutes)
            p = max(1, width // self.cadence_minutes)
            b, length, d = h.shape
            pad = (-length) % p
            h = jnp.pad(h, ((0, 0), (0, pad), (0, 0))).reshape(b, -1, p, d)
            m = jnp.pad(row_valid, ((0, 0), (0, pad))).reshape(b, -1, p)
            tt = jnp.pad(t, ((0, 0), (0, pad))).reshape(b, -1, p)
            tokens.append(masked_mean(h, m[..., None], axis=2))
            validity.append(m.any(-1))
            times.append(masked_mean(tt, m, axis=2))
        return jnp.concatenate(tokens, 1), jnp.concatenate(validity, 1), jnp.concatenate(times, 1)


class ACEHistoryEncoder(nn.Module):
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, ace_1m, ace_5m, context):
        a, am, at = ACECadenceEncoder(self.cfg, 1, name='one_minute')(ace_1m)
        b, bm, bt = ACECadenceEncoder(self.cfg, 5, name='five_minute')(ace_5m)
        cadence = self.param('cadence_embedding', nn.initializers.normal(.02),
                             (2, self.cfg.dim))
        memory = jnp.concatenate((a + cadence[0], b + cadence[1]), 1)
        valid = jnp.concatenate((am, bm), 1)
        time = jnp.concatenate((at, bt), 1)
        seed = self.param('latent_queries', nn.initializers.normal(.02),
                          (self.cfg.ace_latents, self.cfg.dim))
        ctx = MLP((self.cfg.dim, self.cfg.dim))(context)
        queries = jnp.broadcast_to(seed[None], (context.shape[0], *seed.shape)) + ctx[:, None]
        h = AttentionBlock(self.cfg.dim, self.cfg.heads)(queries, memory, valid[:, None, :])
        for i in range(self.cfg.ace_layers):
            h = AttentionBlock(self.cfg.dim, self.cfg.heads, name=f'fusion_{i}')(h, h)
        return h, memory, valid, time


class PatchCNN(nn.Module):
    """Small shared CNN over packed valid patches; no full-image zero background."""
    dim: int

    @nn.compact
    def __call__(self, data):
        x = data['patches']
        m = data['pixel_valid'].astype(bool) & jnp.isfinite(x)
        b, n, p, q, c = x.shape
        x = jnp.concatenate((jnp.where(m, x, 0.), m.astype(x.dtype)), -1)
        h = x.reshape(b * n, p, q, 2 * c)
        pixel = m.any(-1).reshape(b * n, p, q, 1)
        for i, width in enumerate((self.dim // 2, self.dim)):
            h = nn.gelu(nn.Conv(width, (3, 3), padding='SAME', name=f'conv_{i}')(h))
            h = jnp.where(pixel, h, 0.)
        pooled = masked_mean(h, pixel, axis=(1, 2)).reshape(b, n, self.dim)
        fraction = m.mean(axis=(2, 3, 4))[..., None]
        geom = jnp.concatenate((jnp.nan_to_num(data['xyz']), jnp.nan_to_num(data['xy']),
                               data['on_surface'][..., None].astype(x.dtype), fraction,
                               time_features(jnp.nan_to_num(data['time_days']))), -1)
        h = pooled + MLP((self.dim, self.dim))(geom)
        valid = data['valid'].astype(bool) & m.any(axis=(2, 3, 4))
        valid &= jnp.isfinite(data['time_days']) & (data['time_days'] <= 0.)
        return h, valid


class SolarTeacher(nn.Module):
    """Encode observed solar data into common sphere slots and global slots."""
    cfg: SolarWindConfig
    kind: str

    @nn.compact
    def __call__(self, data, nodes):
        # Subsample solar frames or chunk teacher encoding if patch history exceeds device memory.
        d, g = self.cfg.dim, self.cfg.global_slots
        b = data['time_days'].shape[0]
        if self.kind == 'eve':
            valid = data['valid'].astype(bool) & jnp.isfinite(data['values'])
            x = jnp.concatenate((jnp.where(valid, data['values'], 0.), valid.astype(jnp.float32),
                                 time_features(jnp.nan_to_num(data['time_days']))), -1)
            tok = MLP((d, d))(x)
            tm = valid.any(-1) & jnp.isfinite(data['time_days']) & (data['time_days'] <= 0.)
            query = self.param('global_queries', nn.initializers.normal(.02), (g, d))
            query = jnp.broadcast_to(query[None], (b, g, d))
            mask = jnp.broadcast_to(tm[:, None], (b, g, tm.shape[1]))
        else:
            tok, tm = PatchCNN(d)(data)
            query = MLP((d, d), name='position_query')(nodes)
            query = jnp.broadcast_to(query[None], (b, nodes.shape[0], d))
            dot = jnp.einsum('nd,bpd->bnp', nodes, normalize_xyz(jnp.nan_to_num(data['xyz'])))
            near = dot >= jnp.cos(jnp.deg2rad(self.cfg.surface_radius_deg))
            mask = near & tm[:, None] & data['on_surface'][:, None].astype(bool)
            if self.kind == 'aia':
                glob = self.param('off_limb_queries', nn.initializers.normal(.02), (g, d))
                query = jnp.concatenate((query, jnp.broadcast_to(glob[None], (b, g, d))), 1)
                off = tm & ~data['on_surface'].astype(bool)
                mask = jnp.concatenate((mask, jnp.broadcast_to(off[:, None], (b, g, off.shape[1]))), 1)
                # Replace the binary surface/off-limb split with ray geometry if available.
        out = AttentionBlock(d, self.cfg.heads)(query, tok, mask)
        support = mask.any(-1)
        mean_time = masked_mean(jnp.nan_to_num(data['time_days'])[:, None, :], mask, axis=-1)
        return out, support, mean_time


class MissingModalityProjection(nn.Module):
    cfg: SolarWindConfig
    kind: str

    @nn.compact
    def __call__(self, ace, context, nodes):
        d, g = self.cfg.dim, self.cfg.global_slots
        b = ace.shape[0]
        if self.kind == 'eve':
            query = self.param('global_queries', nn.initializers.normal(.02), (g, d))
        else:
            query = MLP((d, d))(nodes)
            if self.kind == 'aia':
                global_query = self.param('off_limb_queries', nn.initializers.normal(.02), (g, d))
                query = jnp.concatenate((query, global_query), 0)
        query = jnp.broadcast_to(query[None], (b, *query.shape))
        query += MLP((d, d), name='context')(context)[:, None]
        return AttentionBlock(d, self.cfg.heads)(query, ace)


def sample_solar_keep(key, batch_size: int, cfg: SolarWindConfig):
    """Always pass all-False at validation/test, regardless of solar availability."""
    key_all, key_individual = jax.random.split(key)
    all_drop = jax.random.bernoulli(key_all, cfg.all_solar_drop_probability, (batch_size, 1))
    keep = ~jax.random.bernoulli(key_individual, cfg.individual_drop_probability, (batch_size, 3))
    return keep & ~all_drop


class SphericalFusion(nn.Module):
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, hmi, aia, global_tokens, flags, ace, context, nodes):
        n, d = self.cfg.sphere_nodes, self.cfg.dim
        h = MLP((2 * d, d))(jnp.concatenate((hmi, aia[:, :n], flags), -1))
        h += MLP((d,), name='position')(nodes)[None]
        h += MLP((d,), name='context')(context)[:, None]
        external = jnp.concatenate((global_tokens, ace), 1)
        h = AttentionBlock(d, self.cfg.heads)(h, external)
        dot = jnp.clip(nodes @ nodes.T, -1., 1.)
        k = min(self.cfg.local_neighbors, n)
        threshold = jnp.sort(dot, axis=-1)[:, -k]
        neighbors = dot >= threshold[:, None]
        bias = jnp.broadcast_to((dot - 1.)[None] * 8., (h.shape[0], n, n))
        mask = jnp.broadcast_to(neighbors[None], (h.shape[0], n, n))
        for i in range(self.cfg.sphere_layers):
            h = AttentionBlock(d, self.cfg.heads, name=f'sphere_graph_{i}')(h, h, mask, bias)
        return h


class ForecastDecoder(nn.Module):
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, sphere, globals_, ace, history, history_valid, history_time,
                 context, last_speed_kms, connectivity, nodes):
        b, d, h = ace.shape[0], self.cfg.dim, self.cfg.horizon_minutes
        lead = jnp.arange(1, h + 1, dtype=jnp.float32) / 1440.
        source = normalize_xyz(connectivity['source_xyz'])
        weights = jnp.maximum(connectivity['weight'], 0.)
        weights = weights / jnp.maximum(weights.sum(-1, keepdims=True), 1e-9)
        emission = connectivity['emission_days']
        if source.shape[:2] != (b, h) or source.shape[-1] != 3:
            raise ValueError('Connectivity must match batch size and forecast horizon')
        geometry = jnp.concatenate(((source * weights[..., None]).sum(2),
                                    (weights * emission).sum(-1, keepdims=True)), -1)
        query = MLP((d, d), name='lead')(time_features(lead))[None]
        query = query + MLP((d, d), name='geometry')(geometry)
        query += MLP((d,), name='context')(context)[:, None]
        dot = jnp.einsum('bhkd,nd->bhkn', source, nodes)
        width = jnp.deg2rad(self.cfg.readout_width_deg)
        log_w = jnp.where(weights > 0, jnp.log(jnp.maximum(weights, 1e-30)), -1e30)
        spatial_bias = jax.scipy.special.logsumexp(log_w[..., None] + (dot - 1.) / width**2, axis=2)
        spatial = AttentionBlock(d, self.cfg.heads, name='solar_readout')(query, sphere, bias=spatial_bias)
        global_read = AttentionBlock(d, self.cfg.heads, name='global_readout')(
            query, jnp.concatenate((globals_, ace), 1))
        # Recurrence bias selects past ACE arrivals; source-time uncertainty stays soft.
        delays = jnp.array([0., 1., 2., 3.]) * self.cfg.rotation_period_days
        expected = lead[:, None] - delays[None]
        delta = history_time[:, None, None, :] - expected[None, :, :, None]
        recurrence_bias = jax.scipy.special.logsumexp(-.5 * (delta / 4.)**2, axis=2)
        recent_bias = history_time[:, None, :] / 4.
        temporal_bias = jnp.logaddexp(recurrence_bias, recent_bias)
        hist = AttentionBlock(d, self.cfg.heads, name='direct_ace_readout')(
            query, history, history_valid[:, None, :], temporal_bias)
        z = MLP((2 * d, d))(jnp.concatenate((spatial, global_read, hist), -1))
        z = z + nn.gelu(nn.Conv(d, (5,), padding='SAME', name='forecast_temporal_conv')(z))
        raw = MLP((d, 3), name='speed_mlp')(z)
        base = jnp.maximum(last_speed_kms[:, None], 1.)
        median = nn.softplus(base + self.cfg.speed_residual_scale * raw[..., 0])
        lower = median * jax.nn.sigmoid(raw[..., 1])
        upper = median + self.cfg.speed_residual_scale * nn.softplus(raw[..., 2])
        return {'speed_kms': median, 'quantiles_kms': jnp.stack((lower, median, upper), -1)}


class SolarWindMMP(nn.Module):
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, ace_1m, ace_5m, context, last_speed_kms, connectivity,
                 solar: Optional[Mapping] = None, solar_keep: Optional[Array] = None):
        """Pure forward pass; missing solar encoders are skipped at inference."""
        cfg = self.cfg
        b, n = context.shape[0], cfg.sphere_nodes
        nodes = sphere_grid(n)
        ace, history, history_mask, history_time = ACEHistoryEncoder(cfg)(ace_1m, ace_5m, context)
        if solar_keep is None:
            solar_keep = jnp.zeros((b, 3), dtype=bool)
        chosen, observed_flags, alignment = {}, {}, []
        for i, kind in enumerate(MODALITIES):
            predicted = MissingModalityProjection(cfg, kind, name=f'projection_{kind}')(ace, context, nodes)
            selected = predicted
            observed = jnp.zeros(predicted.shape[:2], dtype=bool)
            mean_time = jnp.zeros(predicted.shape[:2])
            if solar is not None and kind in solar:
                teacher, supported, mean_time = SolarTeacher(cfg, kind, name=f'encoder_{kind}')(solar[kind], nodes)
                observed = supported & solar_keep[:, i, None]
                selected = jnp.where(observed[..., None], teacher, predicted)
                target = jax.lax.stop_gradient(teacher)
                squared = jnp.mean((predicted - target)**2, -1)
                align_mask = supported & ~solar_keep[:, i, None]
                alignment.append(jnp.sum(jnp.where(align_mask, squared, 0.)) /
                                 jnp.maximum(align_mask.sum(), 1))
            chosen[kind] = selected
            # Missing slots carry no teacher timestamps, preventing hidden-modality leakage.
            age = jnp.where(observed, -mean_time / 89., 0.)
            observed_flags[kind] = jnp.stack((observed.astype(jnp.float32), age), -1)
        globals_ = jnp.concatenate((chosen['aia'][:, n:], chosen['eve']), 1)
        global_flags = jnp.concatenate((observed_flags['aia'][:, n:], observed_flags['eve']), 1)
        globals_ += MLP((cfg.dim,), name='global_provenance')(global_flags)
        flags = jnp.concatenate((observed_flags['hmi'], observed_flags['aia'][:, :n]), -1)
        sphere = SphericalFusion(cfg)(chosen['hmi'], chosen['aia'], globals_, flags, ace, context, nodes)
        out = ForecastDecoder(cfg)(sphere, globals_, ace, history, history_mask, history_time,
                                  context, last_speed_kms, connectivity, nodes)
        out['alignment_loss'] = sum(alignment) / max(len(alignment), 1)
        return out


def forecast_loss(outputs, target_kms, target_valid, cfg: SolarWindConfig):
    """Masked 0.1/0.5/0.9 pinball loss plus MMP alignment; never impute targets."""
    valid = target_valid.astype(bool) & jnp.isfinite(target_kms)
    target = jnp.where(valid, target_kms, 0.)
    error = (target[..., None] - outputs['quantiles_kms']) / cfg.loss_speed_scale
    levels = jnp.array([.1, .5, .9])
    pinball = jnp.maximum(levels * error, (levels - 1.) * error)
    forecast = jnp.sum(jnp.where(valid[..., None], pinball, 0.)) / jnp.maximum(3 * valid.sum(), 1)
    alignment = outputs['alignment_loss']
    return forecast + cfg.alignment_weight * alignment, {'forecast': forecast, 'alignment': alignment}


def ballistic_connectivity(observer_carrington_xyz: Array, speed_candidates_kms: Array,
                           distance_km: Array, horizon_minutes: int,
                           weights: Optional[Array] = None):
    """Approximate backmapping: observer (B,H,3), speeds (B,K), distance (B,H).

    distance_km is radial distance from a chosen source surface to ACE.
    Carrington longitude increases westward; use a consistent ephemeris convention.
    This helper accepts an ACE-only preliminary forecast or fixed speed hypotheses.
    """
    # Replace constant-speed ballistic mapping with calibrated coronal connectivity if available.
    omega = 2. * jnp.pi / 25.38  # Carrington sidereal rate, radians/day.
    speed = jnp.maximum(speed_candidates_kms, 1.)
    travel_days = distance_km[..., None] / speed[:, None, :] / 86400.
    xyz = normalize_xyz(observer_carrington_xyz)
    lon = jnp.arctan2(xyz[..., 1], xyz[..., 0])[..., None] + omega * travel_days
    lat = jnp.arcsin(jnp.clip(xyz[..., 2], -1., 1.))[..., None]
    lat = jnp.broadcast_to(lat, lon.shape)
    source = jnp.stack((jnp.cos(lat) * jnp.cos(lon), jnp.cos(lat) * jnp.sin(lon), jnp.sin(lat)), -1)
    if weights is None:
        weights = jnp.ones_like(speed)
    weights = jnp.maximum(weights, 0.)
    weights /= jnp.maximum(weights.sum(-1, keepdims=True), 1e-9)
    weights = jnp.broadcast_to(weights[:, None], travel_days.shape)
    lead = jnp.arange(1, horizon_minutes + 1) / 1440.
    return {'source_xyz': source, 'weight': weights, 'emission_days': lead[None, :, None] - travel_days}


def pack_image_patches(images, pixel_valid, xyz, xy, on_surface, time_days,
                       patch_size=16, disk_only=False):
    """CPU preprocessing for ONE sample; excludes empty patches before CNN work.

    images/mask: (T,H,W,C); xyz: (T,H,W,3); xy: (T,H,W,2);
    on_surface: (T,H,W); time_days: (T,). Pad returned P across batch on host.
    Set disk_only=True for HMI, False for AIA. Normalize before this function.
    Supply calibrated coordinates for the resized image, not original FITS pixels.
    """
    images = np.asarray(images)
    valid = np.asarray(pixel_valid, bool) & np.isfinite(images)
    surface = np.asarray(on_surface, bool)
    if disk_only:
        valid = valid & surface[..., None]
    nt, height, width, channels = images.shape
    p = patch_size
    if height % p or width % p:
        raise ValueError('Pad image/geometry to a multiple of patch_size with invalid pixels')
    result = {k: [] for k in ('patches', 'pixel_valid', 'xyz', 'xy', 'time_days', 'on_surface', 'valid')}
    for t in range(nt):
        if not np.isfinite(time_days[t]) or time_days[t] > 0:
            continue
        for iy in range(0, height, p):
            for ix in range(0, width, p):
                region = (t, slice(iy, iy+p), slice(ix, ix+p))
                m = valid[region]
                if not m.any():
                    continue
                pm = m.any(-1)
                sm = pm & surface[region]
                on = bool(sm.any())
                loc = np.nan_to_num(np.asarray(xyz)[region][sm].mean(0)) if on else np.zeros(3)
                loc = loc / max(np.linalg.norm(loc), 1e-6)
                result['patches'].append(np.where(m, images[region], 0.))
                result['pixel_valid'].append(m)
                result['xyz'].append(loc)
                result['xy'].append(np.nan_to_num(np.asarray(xy)[region][pm].mean(0)))
                result['time_days'].append(time_days[t])
                result['on_surface'].append(on)
                result['valid'].append(True)
                # Limb-straddling AIA patches use surface coordinates; reduce patch size if needed.
    if not result['valid']:
        return {'patches': np.zeros((1,p,p,channels), np.float32),
                'pixel_valid': np.zeros((1,p,p,channels), bool), 'xyz': np.zeros((1,3), np.float32),
                'xy': np.zeros((1,2), np.float32), 'time_days': np.zeros(1, np.float32),
                'on_surface': np.zeros(1, bool), 'valid': np.zeros(1, bool)}
    return {k: np.asarray(v, dtype=bool if k in ('pixel_valid','on_surface','valid') else np.float32)
            for k, v in result.items()}


def split_forecast(t0, solar_end, validation_end, archive_end):
    """UTC datetime inputs; entire (t0,t0+72h] target must lie within one split."""
    from datetime import timedelta
    end = t0 + timedelta(hours=72)
    if end <= solar_end:
        return 'train'
    if t0 >= solar_end and end <= validation_end:
        return 'validation'
    if t0 >= validation_end and end <= archive_end:
        return 'test'
    return None


def smoke_test():
    """Small synthetic initialization, missingness, leakage and gradient checks."""
    cfg = SolarWindConfig(dim=16, heads=2, sphere_nodes=12, ace_latents=4,
                          global_slots=2, horizon_minutes=8, ace_layers=1,
                          sphere_layers=1, local_neighbors=4)
    b = 1
    def windows(features):
        out = []
        for lo, hi in HISTORY_WINDOWS_DAYS:
            out.append({'values': jnp.ones((b, 6, features)),
                        'valid': jnp.ones((b, 6, features), bool),
                        'age_minutes': jnp.zeros((b, 6, features)),
                        'time_days': jnp.linspace(lo, hi, 6)[None]})
        return tuple(out)
    one, five = windows(9), windows(10)
    context = jnp.zeros((b, 5))
    observer = jnp.broadcast_to(jnp.array([1.,0.,0.]), (b,cfg.horizon_minutes,3))
    conn = ballistic_connectivity(observer, jnp.array([[350.,450.,600.]]),
                                  jnp.full((b,cfg.horizon_minutes), 1.48e8), cfg.horizon_minutes)
    def image(channels):
        xyz = sphere_grid(cfg.sphere_nodes)[:3][None]
        return {'patches': jnp.ones((b,3,4,4,channels)),
                'pixel_valid': jnp.ones((b,3,4,4,channels),bool), 'xyz': xyz,
                'xy': jnp.zeros((b,3,2)), 'time_days': jnp.array([[-1.,-27.,-54.]]),
                'on_surface': jnp.array([[True,True,False]]), 'valid': jnp.ones((b,3),bool)}
    solar = {'hmi': image(3), 'aia': image(4),
             'eve': {'values': jnp.ones((b,3,6)), 'valid': jnp.ones((b,3,6),bool),
                     'time_days': jnp.array([[-1.,-27.,-54.]])}}
    model = SolarWindMMP(cfg)
    args = (one, five, context, jnp.array([430.]), conn)
    variables = model.init(jax.random.PRNGKey(0), *args, solar, jnp.ones((b,3),bool))
    ace_only = model.apply(variables, *args)
    masked = model.apply(variables, *args, solar, jnp.zeros((b,3),bool))
    np.testing.assert_allclose(ace_only['speed_kms'], masked['speed_kms'], rtol=1e-6)
    altered = jax.tree_util.tree_map(lambda x: x, solar)
    altered['aia'] = dict(solar['aia'], patches=solar['aia']['patches'] * 100)
    hidden = model.apply(variables, *args, altered, jnp.zeros((b,3),bool))
    np.testing.assert_allclose(masked['speed_kms'], hidden['speed_kms'], rtol=1e-6)
    empty = tuple(dict(w, values=jnp.full_like(w['values'], jnp.nan), valid=jnp.zeros_like(w['valid'])) for w in one)
    missing = model.apply(variables, empty, five, context, jnp.array([430.]), conn)
    assert np.isfinite(np.asarray(missing['quantiles_kms'])).all()
    empty_five = tuple(dict(w, valid=jnp.zeros_like(w['valid'])) for w in five)
    all_missing = model.apply(variables, empty, empty_five, context, jnp.array([430.]), conn)
    assert np.isfinite(np.asarray(all_missing['quantiles_kms'])).all()
    no_targets, _ = forecast_loss(ace_only, jnp.full((b,cfg.horizon_minutes),jnp.nan),
                                  jnp.zeros((b,cfg.horizon_minutes),bool), cfg)
    assert float(no_targets) == 0.
    quantiles = np.asarray(ace_only['quantiles_kms'])
    assert quantiles.shape == (b,cfg.horizon_minutes,3)
    assert (np.diff(quantiles, axis=-1) >= 0).all()
    def objective(params):
        out = model.apply({'params': params}, *args, solar, jnp.ones((b,3),bool))
        return forecast_loss(out, jnp.full((b,cfg.horizon_minutes),450.),
                             jnp.ones((b,cfg.horizon_minutes),bool), cfg)[0]
    loss, grad = jax.value_and_grad(objective)(variables['params'])
    assert np.isfinite(float(loss))
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(grad))
    from dataclasses import replace
    full_cfg = replace(cfg, horizon_minutes=4320)
    full_observer = jnp.broadcast_to(jnp.array([1.,0.,0.]), (b,4320,3))
    full_conn = ballistic_connectivity(full_observer, jnp.array([[350.,450.,600.]]),
                                       jnp.full((b,4320),1.48e8), 4320)
    full = SolarWindMMP(full_cfg).apply(variables, one, five, context, jnp.array([430.]), full_conn)
    assert full['speed_kms'].shape == (b,4320)
    assert np.isfinite(np.asarray(full['speed_kms'])).all()
    print('Passed: 4320-minute output, ACE-only inference, hidden-input isolation, all-missing inputs/targets, quantiles, gradients.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.smoke_test:
        smoke_test()
    else:
        parser.print_help()
