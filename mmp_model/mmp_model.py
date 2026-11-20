"""SolarWindMMP: geometry-aware solar-wind speed forecaster with Masked Modality Projection.

Architecture only. The input arrays are built by dataset/data_loader.py (which
documents them). Stage losses live in train_teacher.py and train_student.py;
training infrastructure lives in training_utils.py.
MMP reference: https://arxiv.org/abs/2410.03010
SDOML reference: https://arxiv.org/abs/1903.04538

Data flow:
  ACE 1m / 5m / 1h history -> per-cadence series encoders -> ACE memory tokens
      -> latent queries (ACEHistoryEncoder).
  Solar inputs (training only), one encoder each (SolarTeacher):
      AIA 171/193/211, AIA 4500 and HMI frames -> patch tokens on an 8x8 grid per
      frame, each carrying the Carrington position of the pixels it covers ->
      attention onto the sphere nodes within surface_radius_deg of them, so a
      frame only informs the part of the Sun its instrument saw. Off-limb AIA
      tokens and EVE's disk-integrated lines go to global slots.
  For every modality a projection from the ACE latents predicts the same slots
      (MissingModalityProjection). Where a modality is observed and kept, the
      decoder sees the encoder's slots; otherwise it sees the projection.
      alignment_loss pulls projections toward the (stop-gradient) encoder slots,
      which is what lets the ACE-only model use what images taught it.
  Sphere nodes are fused with local attention on the sphere (SphericalFusion).
  Each of the 72 lead hours reads the sphere at the source longitudes that
      plasma arriving at ACE would come from (ballistic mapping from ACE's
      position at that hour for a set of speed hypotheses), the global slots,
      and the ACE history with a 27-day recurrence bias (ForecastDecoder).
  Output: hourly speed z-scores, as a residual on the last observed speed.

Time inputs are days relative to the issue time t0 plus the solar-cycle phase;
observer positions are (Carrington longitude deg, latitude deg, distance km).
"""
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import flax.linen as nn

Array = jax.Array
HISTORY_WINDOWS_DAYS = ((-8., 0.), (-35., -19.), (-62., -46.), (-89., -73.))
IMAGE_MODALITIES = ('aia', 'aia4500', 'hmi')
SOLAR_MODALITIES = IMAGE_MODALITIES + ('eve',)   # order of solar_keep's columns
ACE_CADENCES = (('1m', 1), ('5m', 5), ('1h', 60))
RSUN_KM = 696000.


@dataclass(frozen=True)
class SolarWindConfig:
    dim: int = 64
    heads: int = 4
    dropout_rate: float = 0.1
    sphere_nodes: int = 192
    ace_latents: int = 64
    global_slots: int = 8
    horizon_hours: int = 72
    recent_token_minutes: int = 30       # ACE/EVE pooling in the most recent window
    older_token_minutes: int = 240       # ... and in the three older windows
    ace_layers: int = 2
    sphere_layers: int = 2
    local_neighbors: int = 12
    image_token_pixels: int = 8          # each image token covers 8x8 of the 64x64 frame
    surface_radius_deg: float = 18.
    readout_width_deg: float = 25.
    rotation_period_days: float = 27.2753   # synodic Carrington rotation
    sidereal_period_days: float = 25.38
    source_surface_rsun: float = 2.5
    speed_hypotheses_kms: Sequence[float] = (300., 400., 500., 600., 700., 800.)

    def __post_init__(self):
        if not 0. <= self.dropout_rate < 1.:
            raise ValueError('dropout_rate must be in [0, 1)')
        if self.dim % self.heads or self.dim < 8:
            raise ValueError('dim must be >= 8 and divisible by heads')
        if 64 % self.image_token_pixels or self.image_token_pixels < 1:
            raise ValueError('image_token_pixels must divide the 64-pixel frame')


# --- small pieces ------------------------------------------------------------------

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


def lonlat_xyz(lon_deg, lat_deg):
    lon, lat = jnp.deg2rad(lon_deg), jnp.deg2rad(lat_deg)
    return jnp.stack((jnp.cos(lat) * jnp.cos(lon), jnp.cos(lat) * jnp.sin(lon), jnp.sin(lat)), -1)


def observer_xyz(observer):
    """(..., 3) (Carrington lon deg, lat deg, distance km) -> Carrington unit vector."""
    return lonlat_xyz(observer[..., 0], observer[..., 1])


def time_features(days: Array, cycle_phase: Array, rotation_days: float = 27.2753) -> Array:
    """Relative time (days from t0) at hourly/daily/rotation/yearly periods, plus solar-cycle phase."""
    periods = jnp.array([1. / 24., 1., rotation_days, 365.25])
    phase = 2. * jnp.pi * days[..., None] / periods
    cyc = 2. * jnp.pi * cycle_phase[..., None]
    return jnp.concatenate((days[..., None] / 89., jnp.sin(phase), jnp.cos(phase),
                            cycle_phase[..., None], jnp.sin(cyc), jnp.cos(cyc)), -1)


def normalize_xyz(x):
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def masked_mean(x, mask, axis):
    mask = mask.astype(x.dtype)
    return jnp.sum(jnp.where(mask, x, 0.), axis=axis) / jnp.maximum(jnp.sum(mask, axis=axis), 1.)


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
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(self, queries, memory, mask=None, bias=None, *, deterministic=True):
        update = CrossAttention(self.dim, self.heads)(queries, memory, mask, bias)
        h = queries + nn.Dropout(self.dropout_rate, name='attention_dropout')(
            update, deterministic=deterministic)
        update = MLP((2 * self.dim, self.dim))(nn.LayerNorm()(h))
        h = h + nn.Dropout(self.dropout_rate, name='mlp_dropout')(
            update, deterministic=deterministic)
        return nn.LayerNorm()(h)


# --- encoders ----------------------------------------------------------------------

class SeriesEncoder(nn.Module):
    """Four regular-cadence history windows -> pooled tokens (ACE cadences and EVE).

    windows: four dicts with values/valid (B,T,F), time_days/cycle_phase (B,T),
    observer (B,T,3) and optionally age_minutes (B,T,F; -1 = not yet seen).
    """
    cfg: SolarWindConfig
    cadence_minutes: int

    @nn.compact
    def __call__(self, windows):
        cfg = self.cfg
        embed = MLP((cfg.dim, cfg.dim), name='feature_mlp')
        local = nn.Conv(cfg.dim, (5,), padding='SAME', name='local_temporal_conv')
        positions = MLP((cfg.dim,), name='time_geometry_embedding')
        window_embed = self.param('window_embedding', nn.initializers.normal(.02), (4, cfg.dim))
        tokens, validity, times = [], [], []
        for w, data in enumerate(windows):
            valid = data['valid'].astype(bool)
            x = jnp.where(valid, data['values'], 0.)
            parts = [x, valid.astype(x.dtype)]
            if 'age_minutes' in data:
                age = data['age_minutes']
                parts += [jnp.log1p(jnp.maximum(age, 0.)) / 12., (age < 0).astype(x.dtype)]
            row_valid = valid.any(-1)
            h = embed(jnp.concatenate(parts, -1))
            h = jnp.where(row_valid[..., None], h, 0.)
            h = h + nn.gelu(local(h))
            t = data['time_days']
            geo = jnp.concatenate((time_features(t, data['cycle_phase'], cfg.rotation_period_days),
                                   observer_xyz(data['observer'])), -1)
            h = h + positions(geo) + window_embed[w]
            width = cfg.recent_token_minutes if w == 0 else cfg.older_token_minutes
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
    def __call__(self, ace, context, *, deterministic=True):
        cfg = self.cfg
        cadence = self.param('cadence_embedding', nn.initializers.normal(.02), (len(ACE_CADENCES), cfg.dim))
        memory, valid, time = [], [], []
        for c, (name, minutes) in enumerate(ACE_CADENCES):
            tok, m, t = SeriesEncoder(cfg, minutes, name=f'ace_{name}')(ace[name])
            memory.append(tok + cadence[c])
            valid.append(m)
            time.append(t)
        memory, valid, time = (jnp.concatenate(x, 1) for x in (memory, valid, time))
        seed = self.param('latent_queries', nn.initializers.normal(.02), (cfg.ace_latents, cfg.dim))
        ctx = MLP((cfg.dim, cfg.dim))(context)
        queries = jnp.broadcast_to(seed[None], (context.shape[0], *seed.shape)) + ctx[:, None]
        h = AttentionBlock(cfg.dim, cfg.heads, cfg.dropout_rate)(queries, memory, valid[:, None, :], deterministic=deterministic)
        for i in range(cfg.ace_layers):
            h = AttentionBlock(cfg.dim, cfg.heads, cfg.dropout_rate, name=f'fusion_{i}')(h, h, deterministic=deterministic)
        return h, memory, valid, time


class FrameEncoder(nn.Module):
    """Image frames -> tokens on a (64/p)^2 grid per frame, with each token's geometry.

    data: images/pixel_valid (B,F,64,64,C), xyz (B,F,64,64,3), xy (B,F,64,64,2),
    on_surface (B,F,64,64), time_days/cycle_phase (B,F), observer (B,F,3), frame_valid (B,F).
    Prepared inputs replace xyz/xy/on_surface with token_geometry (B,F,(64/p)^2,6).
    """
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, data):
        cfg, p = self.cfg, self.cfg.image_token_pixels
        valid = data['pixel_valid'].astype(bool)
        b, f, hgt, wid, c = valid.shape
        g = hgt // p
        x = jnp.concatenate((jnp.where(valid, data['images'], 0.), valid.astype(jnp.float32)), -1)
        h = x.reshape(b * f, hgt, wid, 2 * c)
        # Non-overlapping p x p patches, so each token sees exactly the pixels of its geometry block.
        h = nn.gelu(nn.Conv(cfg.dim, (p, p), strides=(p, p), padding='VALID', name='patch_embed')(h))
        h = nn.Dense(cfg.dim, name='token_proj')(h).reshape(b, f * g * g, cfg.dim)

        def blocks(a):    # (B,F,64,64,...) -> (B,F*g*g,p*p,...)
            a = a.reshape(b, f, g, p, g, p, *a.shape[4:])
            a = jnp.moveaxis(a, 4, 3).reshape(b, f * g * g, p * p, *a.shape[6:])
            return a

        if 'token_geometry' in data:
            # Offline reductions of the same per-pixel geometry; no learned features.
            geo = data['token_geometry']
            if geo.shape != (b, f, g * g, 6):
                raise ValueError('Prepared token geometry does not match image_token_pixels')
            geo = geo.reshape(b, f * g * g, 6)
            xyz, xy, on_frac = geo[..., :3], geo[..., 3:5], geo[..., 5]
        else:
            on = blocks(data['on_surface'].astype(jnp.float32))
            on_frac = on.mean(2)
            xyz = normalize_xyz((blocks(data['xyz']) * on[..., None]).sum(2))
            xy = blocks(data['xy']).mean(2)
        pixel_frac = blocks(valid.any(-1).astype(jnp.float32)).mean(2)
        rep = lambda a: jnp.repeat(a, g * g, axis=1)
        t, cyc = rep(data['time_days']), rep(data['cycle_phase'])
        geo = jnp.concatenate((xyz, xy, on_frac[..., None], pixel_frac[..., None],
                               time_features(t, cyc, cfg.rotation_period_days),
                               observer_xyz(rep(data['observer']))), -1)
        h = h + MLP((cfg.dim, cfg.dim), name='geometry')(geo)
        token_valid = rep(data['frame_valid'].astype(bool)) & (pixel_frac > 0)
        return h, token_valid, xyz, on_frac >= .5, t


class SolarTeacher(nn.Module):
    """Encode one observed solar modality into its sphere-node and/or global slots."""
    cfg: SolarWindConfig
    kind: str

    @nn.compact
    def __call__(self, data, nodes, *, deterministic=True):
        cfg = self.cfg
        d, g = cfg.dim, cfg.global_slots
        if self.kind == 'eve':
            tok, tm, t = SeriesEncoder(cfg, 1, name='eve_series')(data)
            b = tok.shape[0]
            query = self.param('global_queries', nn.initializers.normal(.02), (g, d))
            query = jnp.broadcast_to(query[None], (b, g, d))
            mask = jnp.broadcast_to(tm[:, None], (b, g, tm.shape[1]))
        else:
            tok, tm, xyz, on, t = FrameEncoder(cfg, name='frames')(data)
            b = tok.shape[0]
            query = MLP((d, d), name='position_query')(nodes)
            query = jnp.broadcast_to(query[None], (b, nodes.shape[0], d))
            near = jnp.einsum('nd,bpd->bnp', nodes, xyz) >= jnp.cos(jnp.deg2rad(cfg.surface_radius_deg))
            mask = near & (tm & on)[:, None]
            if self.kind == 'aia':
                glob = self.param('off_limb_queries', nn.initializers.normal(.02), (g, d))
                query = jnp.concatenate((query, jnp.broadcast_to(glob[None], (b, g, d))), 1)
                off = tm & ~on
                mask = jnp.concatenate((mask, jnp.broadcast_to(off[:, None], (b, g, off.shape[1]))), 1)
        out = AttentionBlock(d, cfg.heads, cfg.dropout_rate)(query, tok, mask, deterministic=deterministic)
        return out, mask.any(-1), masked_mean(t[:, None, :], mask, axis=-1)


class MissingModalityProjection(nn.Module):
    """Predict a modality's slots from the ACE latents alone (the MMP projection)."""
    cfg: SolarWindConfig
    kind: str

    @nn.compact
    def __call__(self, ace, context, nodes, *, deterministic=True):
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
        return AttentionBlock(d, self.cfg.heads, self.cfg.dropout_rate)(query, ace, deterministic=deterministic)


class SphericalFusion(nn.Module):
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, sphere_slots, flags, global_tokens, ace, context, nodes, *, deterministic=True):
        """sphere_slots: list of (B,N,d) per image modality; flags: (B,N,2*len(sphere_slots))."""
        n, d = self.cfg.sphere_nodes, self.cfg.dim
        h = MLP((2 * d, d))(jnp.concatenate((*sphere_slots, flags), -1))
        h += MLP((d,), name='position')(nodes)[None]
        h += MLP((d,), name='context')(context)[:, None]
        h = AttentionBlock(d, self.cfg.heads, self.cfg.dropout_rate)(h, jnp.concatenate((global_tokens, ace), 1), deterministic=deterministic)
        dot = jnp.clip(nodes @ nodes.T, -1., 1.)
        k = min(self.cfg.local_neighbors, n)
        neighbors = dot >= jnp.sort(dot, axis=-1)[:, -k][:, None]
        bias = jnp.broadcast_to((dot - 1.)[None] * 8., (h.shape[0], n, n))
        mask = jnp.broadcast_to(neighbors[None], (h.shape[0], n, n))
        for i in range(self.cfg.sphere_layers):
            h = AttentionBlock(d, self.cfg.heads, self.cfg.dropout_rate, name=f'sphere_graph_{i}')(h, h, mask, bias, deterministic=deterministic)
        return h


def ballistic_sources(cfg: SolarWindConfig, observer, lead_days):
    """Source-surface footpoints of plasma reaching ACE at each lead hour.

    observer: (B,H,3) ACE (Carrington lon deg, lat deg, distance km) at each
    target hour; lead_days: (B,H). For each speed hypothesis, plasma travelling
    radially from source_surface_rsun left the Sun travel_days earlier, from a
    Carrington longitude ahead of ACE's by the sidereal rotation in that time.
    Returns source_xyz (B,H,K,3) and emission_days (B,H,K) relative to t0.
    """
    speed = jnp.asarray(cfg.speed_hypotheses_kms, jnp.float32)
    distance = jnp.maximum(observer[..., 2] - cfg.source_surface_rsun * RSUN_KM, 1.)
    travel_days = distance[..., None] / speed / 86400.
    lon = observer[..., 0:1] + 360. * travel_days / cfg.sidereal_period_days
    lat = jnp.broadcast_to(observer[..., 1:2], lon.shape)
    return lonlat_xyz(lon, lat), lead_days[..., None] - travel_days


class ForecastDecoder(nn.Module):
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, sphere, globals_, ace, history, history_valid, history_time,
                 context, target_geometry, last_speed_z, nodes, *, deterministic=True):
        cfg, d = self.cfg, self.cfg.dim
        lead = target_geometry['time_days']                       # (B,H) days after t0
        source, emission = ballistic_sources(cfg, target_geometry['observer'], lead)
        k = source.shape[2]
        geometry = jnp.concatenate((source.mean(2), emission.mean(-1, keepdims=True),
                                    observer_xyz(target_geometry['observer'])), -1)
        query = MLP((d, d), name='lead')(time_features(lead, target_geometry['cycle_phase'],
                                                       cfg.rotation_period_days))
        query = query + MLP((d, d), name='geometry')(geometry)
        query += MLP((d,), name='context')(context)[:, None]
        dot = jnp.einsum('bhkd,nd->bhkn', source, nodes)
        width = jnp.deg2rad(cfg.readout_width_deg)
        spatial_bias = jax.scipy.special.logsumexp((dot - 1.) / width ** 2, axis=2) - jnp.log(k)
        spatial = AttentionBlock(d, cfg.heads, cfg.dropout_rate, name='solar_readout')(query, sphere, bias=spatial_bias, deterministic=deterministic)
        global_read = AttentionBlock(d, cfg.heads, cfg.dropout_rate, name='global_readout')(
            query, jnp.concatenate((globals_, ace), 1), deterministic=deterministic)
        # Recurrence bias: ACE history ~0, 1, 2, 3 rotations before each lead hour.
        delays = jnp.array([0., 1., 2., 3.]) * cfg.rotation_period_days
        expected = lead[..., None] - delays                        # (B,H,4)
        delta = history_time[:, None, None, :] - expected[..., None]
        recurrence_bias = jax.scipy.special.logsumexp(-.5 * (delta / 4.) ** 2, axis=2)
        temporal_bias = jnp.logaddexp(recurrence_bias, history_time[:, None, :] / 4.)
        hist = AttentionBlock(d, cfg.heads, cfg.dropout_rate, name='direct_ace_readout')(
            query, history, history_valid[:, None, :], temporal_bias, deterministic=deterministic)
        z = MLP((2 * d, d))(jnp.concatenate((spatial, global_read, hist), -1))
        z = z + nn.gelu(nn.Conv(d, (5,), padding='SAME', name='forecast_temporal_conv')(z))
        residual = MLP((d, 1), name='speed_mlp')(z)[..., 0]
        return last_speed_z[:, None] + residual


class SolarWindMMP(nn.Module):
    cfg: SolarWindConfig

    @nn.compact
    def __call__(self, ace: Mapping, issue: Mapping, target_geometry: Mapping,
                 solar: Optional[Mapping] = None, solar_keep: Optional[Array] = None,
                 return_aux: bool = False, deterministic: bool = True):
        """Forward pass.

        ace: {'1m','5m','1h'} -> four history-window dicts each.
        issue: t0_cycle_phase, last_speed_z, last_speed_valid, all (B,).
        target_geometry: time_days, cycle_phase (B,H), observer (B,H,3) of the lead hours.
        solar: optional {'aia','aia4500','hmi','eve'} (training only); solar_keep (B,4)
            in SOLAR_MODALITIES order says which observed modalities the decoder may see.
        Returns speed_z (B,H) and alignment_loss (scalar MSE between each projection and
        its encoder's slots, over slots the encoder supports).
        """
        cfg = self.cfg
        n = cfg.sphere_nodes
        nodes = sphere_grid(n)
        phase = issue['t0_cycle_phase']
        context = jnp.stack((phase, jnp.sin(2 * jnp.pi * phase), jnp.cos(2 * jnp.pi * phase),
                             issue['last_speed_z'], issue['last_speed_valid'].astype(jnp.float32)), -1)
        ace_latent, history, history_valid, history_time = ACEHistoryEncoder(cfg)(ace, context, deterministic=deterministic)
        b = context.shape[0]
        if solar_keep is None:
            solar_keep = jnp.zeros((b, len(SOLAR_MODALITIES)), bool)
        chosen, flags, alignment = {}, {}, {}
        projected_slots, teacher_slots, support_masks = {}, {}, {}
        for i, kind in enumerate(SOLAR_MODALITIES):
            predicted = MissingModalityProjection(cfg, kind, name=f'projection_{kind}')(ace_latent, context, nodes, deterministic=deterministic)
            projected_slots[kind] = predicted
            observed = jnp.zeros(predicted.shape[:2], bool)
            mean_time = jnp.zeros(predicted.shape[:2])
            selected = predicted
            if solar is not None and kind in solar:
                teacher, supported, mean_time = SolarTeacher(cfg, kind, name=f'encoder_{kind}')(solar[kind], nodes, deterministic=deterministic)
                teacher_slots[kind] = teacher
                support_masks[kind] = supported
                observed = supported & solar_keep[:, i, None].astype(bool)
                selected = jnp.where(observed[..., None], teacher, predicted)
                squared = jnp.mean((predicted - jax.lax.stop_gradient(teacher)) ** 2, -1)
                alignment[kind] = jnp.sum(jnp.where(supported, squared, 0.)) / jnp.maximum(supported.sum(), 1)
            chosen[kind] = selected
            # hidden or missing slots carry no teacher timestamp, so nothing leaks through
            age = jnp.where(observed, -mean_time / 89., 0.)
            flags[kind] = jnp.stack((observed.astype(jnp.float32), age), -1)
        globals_ = jnp.concatenate((chosen['aia'][:, n:], chosen['eve']), 1)
        global_flags = jnp.concatenate((flags['aia'][:, n:], flags['eve']), 1)
        globals_ += MLP((cfg.dim,), name='global_provenance')(global_flags)
        sphere_flags = jnp.concatenate([flags[k][:, :n] for k in IMAGE_MODALITIES], -1)
        sphere = SphericalFusion(cfg)([chosen[k][:, :n] for k in IMAGE_MODALITIES], sphere_flags,
                                      globals_, ace_latent, context, nodes, deterministic=deterministic)
        speed_z = ForecastDecoder(cfg)(sphere, globals_, ace_latent, history, history_valid, history_time,
                                       context, target_geometry, issue['last_speed_z'], nodes, deterministic=deterministic)
        auxiliary = ({'projected_slots': projected_slots, 'teacher_slots': teacher_slots,
                      'support_masks': support_masks} if return_aux else {})
        return {**auxiliary, 'speed_z': speed_z,
                'alignment_loss': sum(alignment.values()) / max(len(alignment), 1),
                'alignment_per_modality': alignment}
