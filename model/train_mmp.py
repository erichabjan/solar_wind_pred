"""
Data loading and loss for the SolarWindMMP model (model/mmp_model.py).

Reads the cache written by dataset/build_dataset.py and turns a forecast issue
time t0 into every model input plus the 72-hour target:

  ACE (inputs, every split): 1-min SWEPAM+MAG, 5-min EPAM+SIS and 1-h all four,
      each cut into the four HISTORY_WINDOWS_DAYS on its own regular grid.
  Solar (training only, 2010-2020): AIA 171/193/211 stacked per 6-min slot,
      AIA 4500, HMI Bx/By/Bz stacked per 12-min slot, and EVE MEGS-A lines on a
      1-min grid. Validation/test (2021+) have none, so they are ACE-only.
  Target: hourly ACE SWEPAM bulk speed at t0+1h .. t0+72h (the scored product).

Causality: an averaged ACE row stamped s covers [s, s + cadence), so it is used
only if s + cadence <= t0. An image is used only if its time < t0. The target row
stamped t0 + tau h is the competition's v(t0 + tau).

Every observation carries
  time_days    (t - t0) / 1 day, <= 0 for inputs
  cycle_phase  position in its solar cycle, 0 at the cycle's start (SILSO
               minimum) and 1 at its end; cycle 25's length is 11.03 yr
               (Hathaway-type mean, 11.03 +/- 1.18 yr, doi:10.1029/2018SW002080)
  observer     (Carrington longitude deg, Carrington latitude deg, Sun distance km)
               of the spacecraft that took it: ACE for ACE rows and targets,
               SDO (from the image header) for AIA/HMI, Earth for AIA 4500/EVE
and image pixels also carry their Carrington unit vector (xyz, on-disk only),
projected position in solar radii (xy) and an on-disk flag.

Values are transformed (log10 for positive heavy-tailed quantities) and z-scored
with the fixed constants in NORM. Invalid values are 0 with valid=False.

Loss: competition_loss() is the competition's score (TIMSE_implementation.pdf)
computed over a batch: per lead time, S = sqrt(RMSE * sqrt(TIMSE)), then the mean
over the 72 leads. lead_time_scores() is the same metric for full validation runs.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
import glob
import os
from typing import Dict, Iterator, Optional, Sequence, Tuple
import warnings

import numpy as np

import jax
import jax.numpy as jnp

CACHE_ROOT = "/scratch/habjan.e/solar_data/cache"
HISTORY_WINDOWS_DAYS = ((-8., 0.), (-35., -19.), (-62., -46.), (-89., -73.))
HORIZON_HOURS = 72
DAY = 86400.0
HOUR = 3600.0


def _unix(s):
    return float(np.datetime64(s, "s").astype(np.int64))


# --- splits -------------------------------------------------------------------
# Train: every t0 whose whole 72-h target ends before SDOML does (2020-12-31),
# which covers ACE back to 2000-08 with images only from 2010-05.
# Validation / test: the post-SDOML ACE archive cut in two equal halves. A t0 is
# in a split only if its 72-h target lies entirely inside that split; inputs may
# reach back into the previous split (they are observations, not targets).
SPLIT_TRAIN_END = _unix("2021-01-01")
ARCHIVE_END = _unix("2026-10-26")        # end of the downloaded ACE archive
SPLIT_VAL_END = SPLIT_TRAIN_END + np.round((ARCHIVE_END - SPLIT_TRAIN_END) / 2 / DAY) * DAY  # 2023-11-28
SPLITS = {"train": (-np.inf, SPLIT_TRAIN_END), "val": (SPLIT_TRAIN_END, SPLIT_VAL_END),
          "test": (SPLIT_VAL_END, ARCHIVE_END)}
EVAL_ISSUE_HOURS = 6                     # the competition issues a forecast every 6 h


# --- solar cycle time -----------------------------------------------------------
# Cycle start = SILSO smoothed-sunspot minimum month (sidc.be/SILSO/cyclesmm), taken
# as the 1st of that month. Cycles 23/24 use their measured length; cycle 25 has
# not ended, so it uses the 11.03-yr mean cycle length.
CYCLE_STARTS = (("23", _unix("1996-08-01")), ("24", _unix("2008-12-01")), ("25", _unix("2019-12-01")))
CYCLE_25_LENGTH_DAYS = 11.03 * 365.25


def cycle_phase(t):
    """POSIX seconds -> phase in the solar cycle containing t (0 = start, 1 = end)."""
    t = np.asarray(t, float)
    starts = np.array([s for _, s in CYCLE_STARTS])
    ends = np.append(starts[1:], starts[-1] + CYCLE_25_LENGTH_DAYS * DAY)
    k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(starts) - 1)
    return ((t - starts[k]) / (ends[k] - starts[k])).astype(np.float32)


# --- transforms and fixed normalisation -------------------------------------------
_LOG10 = ("density", "temperature", "mag_bt", "epam_e", "epam_p", "sis_")


def transform(name, x):
    """Physical value -> the quantity that is z-scored. Non-physical values -> NaN.

    log10 for positive, heavy-tailed quantities (densities, temperatures, |B|,
    particle fluxes, EVE irradiance) and log10(x + 1) for AIA intensities (DN/s,
    which can be 0); linear for speed, signed B components, EPAM anisotropy and HMI.
    """
    x = np.asarray(x, np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        if name.startswith("AIA_"):
            return np.log10(np.maximum(x, 0) + 1)
        if name.startswith("eve") or any(k in name for k in _LOG10):
            return np.where(x > 0, np.log10(x), np.nan).astype(np.float32)
    return x


# (mean, std) of transform(value) over the training period, 2 significant figures.
# Generated by `python dataset/build_dataset.py stats`; do not edit by hand.
NORM = {
    'ace_1m/swepam_density': (0.37, 0.42),
    'ace_1m/swepam_speed': (430.0, 100.0),
    'ace_1m/swepam_temperature': (4.9, 0.36),
    'ace_1m/mag_bx_gsm': (-0.51, 3.6),
    'ace_1m/mag_by_gsm': (-0.062, 3.8),
    'ace_1m/mag_bz_gsm': (0.018, 3.4),
    'ace_1m/mag_bt': (0.69, 0.21),
    'ace_5m/epam_e38_53': (2.8, 2.5),
    'ace_5m/epam_e175_315': (1.3, 2.9),
    'ace_5m/epam_p47_68': (3.2, 1.5),
    'ace_5m/epam_p115_195': (1.6, 2.2),
    'ace_5m/epam_p310_580': (0.66, 2.6),
    'ace_5m/epam_p795_1193': (0.07, 2.7),
    'ace_5m/epam_p1060_1900': (-0.48, 2.8),
    'ace_5m/epam_anisotropy': (0.39, 0.32),
    'ace_5m/sis_p_gt10mev': (0.26, 0.37),
    'ace_5m/sis_p_gt30mev': (0.065, 0.28),
    'ace_1h/swepam_density': (0.39, 0.4),
    'ace_1h/swepam_speed': (430.0, 100.0),
    'ace_1h/swepam_temperature': (4.9, 0.35),
    'ace_1h/mag_bx_gsm': (-0.58, 3.4),
    'ace_1h/mag_by_gsm': (-0.042, 3.5),
    'ace_1h/mag_bz_gsm': (-0.0079, 3.0),
    'ace_1h/mag_bt': (0.64, 0.23),
    'ace_1h/epam_e38_53': (2.9, 1.9),
    'ace_1h/epam_e175_315': (1.3, 2.6),
    'ace_1h/epam_p47_68': (3.2, 1.6),
    'ace_1h/epam_p115_195': (1.6, 2.5),
    'ace_1h/epam_p310_580': (0.66, 2.8),
    'ace_1h/epam_p795_1193': (0.068, 3.0),
    'ace_1h/epam_p1060_1900': (-0.48, 3.0),
    'ace_1h/epam_anisotropy': (0.21, 0.23),
    'ace_1h/sis_p_gt10mev': (0.26, 0.39),
    'ace_1h/sis_p_gt30mev': (0.056, 0.3),
    'eve/C III': (-3.8, 0.032),
    'eve/Fe IX': (-4.2, 0.041),
    'eve/Fe VIII': (-5.5, 0.065),
    'eve/Fe X': (-4.4, 0.056),
    'eve/Fe XI': (-4.2, 0.069),
    'eve/Fe XII': (-4.3, 0.096),
    'eve/Fe XIII': (-4.4, 0.12),
    'eve/Fe XIV': (-4.5, 0.17),
    'eve/Fe XIX': (-6.0, 0.078),
    'eve/Fe XV': (-4.2, 0.21),
    'eve/Fe XVI': (-4.5, 0.24),
    'eve/Fe XVIII': (-5.2, 0.11),
    'eve/Fe XVI_2': (-4.6, 0.0091),
    'eve/Fe XX': (-6.0, 0.11),
    'eve/Fe XX_2': (-5.9, 0.1),
    'eve/Fe XX_3': (-6.0, 0.095),
    'eve/H I': (-4.9, 0.045),
    'eve/H I_2': (-4.7, 0.046),
    'eve/H I_3': (-4.0, 0.054),
    'eve/He I': (-5.2, 0.054),
    'eve/He II': (-4.4, 0.071),
    'eve/He II_2': (-3.3, 0.04),
    'eve/He I_2': (-4.2, 0.073),
    'eve/Mg IX': (-4.4, 0.046),
    'eve/Mg X': (-4.9, 0.14),
    'eve/Mg X_2': (-4.9, 0.1),
    'eve/Ne VII': (-4.8, 0.041),
    'eve/Ne VIII': (-4.8, 0.053),
    'eve/O II': (-5.6, 0.038),
    'eve/O III': (-5.6, 0.022),
    'eve/O III_2': (-5.3, 0.018),
    'eve/O II_2': (-4.5, 0.03),
    'eve/O IV': (-4.6, 0.023),
    'eve/O IV_2': (-4.8, 0.03),
    'eve/O V': (-4.3, 0.033),
    'eve/O VI': (-4.2, 0.046),
    'eve/S XIV': (-5.9, 0.22),
    'eve/Si XII': (-4.8, 0.14),
    'eve/Si XII_2': (-5.2, 0.17),
    # AIA_171 / AIA_193 / AIA_211 / AIA_4500 / HMI_Bx / HMI_By / HMI_Bz: pending the image cache build
}
NORM_TARGET_KEY = "ace_1h/swepam_speed"
HMI_MIN_DISK_FRACTION = 0.5       # an HMI 64-px pixel counts as on-disk if >= half its sub-pixels are


def zscore(key, x):
    """key: 'ace_<cadence>/<column>', 'eve/<line>', or an image product such as 'AIA_193'."""
    mean, std = NORM[key]
    return (transform(key, x) - mean) / std


def _ensure_norm(keys):
    missing = [k for k in keys if k not in NORM]
    if missing:
        warnings.warn(f"NORM has no entry for {len(missing)} inputs (e.g. {missing[:3]}); they are "
                      "z-scored with (0, 1). Run `python dataset/build_dataset.py stats` and paste its output.")
        for k in missing:
            NORM[k] = (0.0, 1.0)


def speed_to_kms(z):
    mean, std = NORM[NORM_TARGET_KEY]
    return z * std + mean


# --- image geometry -------------------------------------------------------------
OUT_PIX, FACTOR = 64, 8
RSUN_KM = 696000.0
ARCSEC = np.pi / 180 / 3600


@lru_cache(maxsize=256)
def _disk_fraction(crpix1, crpix2, r_sun_px):
    """Fraction of each 64-px pixel's 8x8 sub-pixel centres inside the disk (matches the HMI build)."""
    j = np.arange(512, dtype=np.float32)
    inside = ((j[None, :] - (crpix1 - 1)) ** 2 + (j[:, None] - (crpix2 - 1)) ** 2) <= r_sun_px ** 2
    return inside.reshape(OUT_PIX, FACTOR, OUT_PIX, FACTOR).mean(axis=(1, 3)).astype(np.float32)


def pixel_geometry(crln, crlt, dsun_km, crpix1, crpix2, cdelt, r_sun_px):
    """Per-frame header geometry -> per-pixel coordinates of the 64x64 image.

    Inputs are (n,) arrays at 512-px resolution (crpix 1-based, cdelt arcsec/px,
    CROTA2 = 0, array row index increasing northward as in the FITS files).
    Each line of sight is intersected with the photosphere (Thompson 2006, A&A
    449, 791, eqs. 15-16) and rotated into Carrington coordinates using the
    observer's Carrington longitude and latitude.

    Returns xyz (n,64,64,3) Carrington unit vectors (0 off-disk), xy (n,64,64,2)
    helioprojective position in units of the solar angular radius, on_surface
    (n,64,64), disk_fraction (n,64,64).
    """
    crln, crlt, dsun_km, crpix1, crpix2, cdelt, r_sun_px = (
        np.asarray(a, np.float64)[:, None, None] for a in (crln, crlt, dsun_km, crpix1, crpix2, cdelt, r_sun_px))
    c = FACTOR * np.arange(OUT_PIX) + (FACTOR - 1) / 2 + 1       # 64-px centres, 512-px 1-based coords
    tx = (c[None, None, :] - crpix1) * cdelt * ARCSEC           # (n,1,64) radians, +west
    ty = (c[None, :, None] - crpix2) * cdelt * ARCSEC           # (n,64,1) radians, +north
    tx, ty = np.broadcast_arrays(tx, ty)
    cx, cy, sx, sy = np.cos(tx), np.cos(ty), np.sin(tx), np.sin(ty)
    disc = (dsun_km * cy * cx) ** 2 - dsun_km ** 2 + RSUN_KM ** 2
    on = disc >= 0
    d = dsun_km * cy * cx - np.sqrt(np.maximum(disc, 0))
    x, y, z = d * cy * sx, d * sy, dsun_km - d * cy * cx
    b0, l0 = np.deg2rad(crlt), np.deg2rad(crln)
    lat = np.arcsin(np.clip((y * np.cos(b0) + z * np.sin(b0)) / RSUN_KM, -1, 1))
    lon = l0 + np.arctan2(x, z * np.cos(b0) - y * np.sin(b0))
    xyz = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1)
    xyz = np.where(on[..., None], xyz, 0.0).astype(np.float32)
    rho_sun = np.arcsin(RSUN_KM / dsun_km)
    xy = np.stack((tx / rho_sun, ty / rho_sun), -1).astype(np.float32)
    frac = np.stack([_disk_fraction(round(float(a), 3), round(float(b), 3), round(float(r), 2))
                     for a, b, r in zip(crpix1.ravel(), crpix2.ravel(), r_sun_px.ravel())])
    return {"xyz": xyz, "xy": xy, "on_surface": on, "disk_fraction": frac}


# --- archive ----------------------------------------------------------------------

@dataclass(frozen=True)
class ImageModality:
    channels: Tuple[str, ...]        # cache products stacked as channels
    slot_minutes: float              # channels within one slot form one frame
    disk_only: bool                  # pixels off the photosphere are invalid (HMI)


IMAGE_MODALITIES = {
    "aia": ImageModality(("AIA_171", "AIA_193", "AIA_211"), 6.0, False),
    "aia4500": ImageModality(("AIA_4500",), 60.0, False),
    "hmi": ImageModality(("HMI_Bx", "HMI_By", "HMI_Bz"), 12.0, True),
}
SOLAR_MODALITIES = tuple(IMAGE_MODALITIES) + ("eve",)
_GEOMETRY_KEYS = ("crln", "crlt", "dsun_km", "crpix1", "crpix2", "cdelt", "r_sun_px")


class ImageStore:
    """Every cached frame of one product, in time order, as a list of per-year/month shards."""

    def __init__(self, root, product, in_memory):
        files = sorted(glob.glob(os.path.join(root, "images", product, "*_meta.npz")))
        if not files:
            raise FileNotFoundError(f"no cache for {product} under {root}/images; run dataset/build_dataset.py")
        metas = [dict(np.load(f)) for f in files]
        self.shards = [np.load(f.replace("_meta.npz", ".npy"), mmap_mode=None if in_memory else "r")
                       for f in files]
        shard = np.concatenate([np.full(len(m["t_unix"]), i) for i, m in enumerate(metas)])
        local = np.concatenate([np.arange(len(m["t_unix"])) for m in metas])
        meta = {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}
        keep = meta["ok"]
        order = np.argsort(meta["t_unix"][keep], kind="stable")
        sel = np.flatnonzero(keep)[order]
        t = meta["t_unix"][sel]
        first = np.concatenate(([True], np.diff(t) > 0))     # year shards can overlap at Dec 31
        sel = sel[first]
        self.t = meta["t_unix"][sel]
        self.geometry = {k: meta[k][sel] for k in _GEOMETRY_KEYS}
        self.shard, self.local = shard[sel], local[sel]

    def read(self, idx):
        """Frames at sorted-order indices idx -> (len(idx), 64, 64) float32."""
        out = np.empty((len(idx), OUT_PIX, OUT_PIX), np.float32)
        for s in np.unique(self.shard[idx]):
            m = self.shard[idx] == s
            out[m] = self.shards[s][self.local[idx][m]]
        return out


class SlotIndex:
    """Frames of a multi-channel modality: channels grouped by nearest cadence slot."""

    def __init__(self, stores: Sequence[ImageStore], slot_minutes):
        slot = slot_minutes * 60
        keys = [np.round(s.t / slot).astype(np.int64) for s in stores]
        self.keys = np.unique(np.concatenate(keys))
        self.channel_index = np.full((len(self.keys), len(stores)), -1, np.int64)
        for c, k in enumerate(keys):
            k, first = np.unique(k, return_index=True)
            self.channel_index[np.searchsorted(self.keys, k), c] = first
        # time and geometry of each slot come from its first available channel
        ref = np.argmax(self.channel_index >= 0, axis=1)
        self.t = np.empty(len(self.keys))
        self.geometry = {k: np.empty(len(self.keys)) for k in _GEOMETRY_KEYS}
        for c, s in enumerate(stores):
            m = ref == c
            i = self.channel_index[m, c]
            self.t[m] = s.t[i]
            for k in _GEOMETRY_KEYS:
                self.geometry[k][m] = s.geometry[k][i]


class SolarWindArchive:
    """All cached inputs and targets, held in CPU memory (or memory-mapped)."""

    def __init__(self, root=CACHE_ROOT, in_memory_images=False, load_solar=True):
        ace = np.load(os.path.join(root, "ace.npz"))
        _ensure_norm([f"ace_{c}/{n}" for c in ("1m", "5m", "1h") for n in ace[f"names_{c}"]])
        self.ace = {}
        for cad in ("1m", "5m", "1h"):
            names = [str(n) for n in ace[f"names_{cad}"]]
            raw = ace[f"ace_{cad}"]
            z = np.stack([zscore(f"ace_{cad}/{n}", raw[:, j]) for j, n in enumerate(names)], 1)
            self.ace[cad] = {"start": float(ace[f"ace_{cad}_start"]), "cadence": float(ace[f"ace_{cad}_cadence"]),
                             "z": z.astype(np.float32), "names": names}
        self.speed_kms = ace["ace_1h"][:, self.ace["1h"]["names"].index("swepam_speed")].astype(np.float64)
        self.h_start = self.ace["1h"]["start"]
        self.pos_lon = ace["pos_crln_unwrapped"]
        self.pos_lat = ace["pos_crlt"]
        self.pos_r = ace["pos_r_km"]
        self.solar = load_solar
        if load_solar:
            eve = np.load(os.path.join(root, "eve.npz"))
            self.eve_names = [str(n) for n in eve["names"]]
            _ensure_norm([f"eve/{n}" for n in self.eve_names]
                         + [p for m in IMAGE_MODALITIES.values() for p in m.channels])
            self.eve = {"start": float(eve["start_unix"]), "cadence": float(eve["cadence_s"]),
                        "z": np.stack([zscore(f"eve/{n}", eve["values"][:, j])
                                       for j, n in enumerate(self.eve_names)], 1).astype(np.float32),
                        "observer": np.stack((eve["crln"], eve["crlt"], eve["dsun_km"]), 1).astype(np.float32)}
            self.stores, self.slots = {}, {}
            for name, mod in IMAGE_MODALITIES.items():
                stores = [ImageStore(root, p, in_memory_images) for p in mod.channels]
                self.stores[name] = stores
                self.slots[name] = SlotIndex(stores, mod.slot_minutes)

    # ACE position (hourly, Carrington) at arbitrary times
    def ace_observer(self, t):
        x = (np.asarray(t, float) - self.h_start) / HOUR
        grid = np.arange(len(self.pos_lon))
        lon = np.interp(x, grid, self.pos_lon, left=np.nan, right=np.nan) % 360.0
        lat = np.interp(x, grid, self.pos_lat, left=np.nan, right=np.nan)
        r = np.interp(x, grid, self.pos_r, left=np.nan, right=np.nan)
        return np.stack((lon, lat, r), -1).astype(np.float32)

    def hourly_speed(self, t):
        k = np.round((np.asarray(t, float) - self.h_start) / HOUR).astype(np.int64)
        ok = (k >= 0) & (k < len(self.speed_kms))
        out = np.full(k.shape, np.nan)
        out[ok] = self.speed_kms[k[ok]]
        return out


# --- per-sample assembly ------------------------------------------------------------

@dataclass
class LoaderConfig:
    batch_size: int = 8
    seed: int = 0
    # frames per history window (most recent first) for each image modality;
    # sampled at random without replacement in training, evenly spaced in evaluation
    image_frames: Dict[str, Tuple[int, int, int, int]] = field(default_factory=lambda: {
        "aia": (96, 48, 48, 48), "aia4500": (48, 24, 24, 24), "hmi": (96, 48, 48, 48)})
    min_valid_targets: int = 1     # t0 needs at least this many valid target hours
    workers: int = 8               # CPU threads assembling batches
    prefetch: int = 4              # batches assembled ahead of the consumer


def _grid_window(series, t0, lo, hi):
    """Rows of a regular grid whose whole averaging interval lies in [t0+lo d, t0+hi d)."""
    start, cad = series["start"], series["cadence"]
    n = int(round((hi - lo) * DAY / cad))
    first = int(np.ceil((t0 + lo * DAY - start) / cad - 1e-9))
    idx = first + np.arange(n)
    ok = (idx >= 0) & (idx < len(series["z"]))
    z = np.zeros((n, series["z"].shape[1]), np.float32)
    z[ok] = series["z"][idx[ok]]
    valid = np.isfinite(z)
    z[~valid] = 0.0
    t = start + cad * idx
    return z, valid, t


def _age_minutes(valid, cadence):
    """Minutes since each feature was last valid within the window; -1 if not yet seen in it."""
    i = np.arange(len(valid))[:, None]
    last = np.maximum.accumulate(np.where(valid, i, -1), axis=0)
    return np.where(last >= 0, (i - last) * cadence / 60.0, -1.0).astype(np.float32)


def ace_windows(archive, cad, t0):
    series = archive.ace[cad]
    out = []
    for lo, hi in HISTORY_WINDOWS_DAYS:
        z, valid, t = _grid_window(series, t0, lo, hi)
        out.append({"values": z, "valid": valid, "age_minutes": _age_minutes(valid, series["cadence"]),
                    "time_days": ((t - t0) / DAY).astype(np.float32), "cycle_phase": cycle_phase(t),
                    "observer": archive.ace_observer(t)})
    return out


def eve_input(archive, t0):
    """EVE lines over all four windows, concatenated along time (1-min rows)."""
    parts = []
    for w, (lo, hi) in enumerate(HISTORY_WINDOWS_DAYS):
        z, valid, t = _grid_window(archive.eve, t0, lo, hi)
        k = np.round((t - archive.eve["start"]) / archive.eve["cadence"]).astype(np.int64)
        inside = (k >= 0) & (k < len(archive.eve["observer"]))
        obs = np.zeros((len(t), 3), np.float32)
        obs[inside] = archive.eve["observer"][k[inside]]
        parts.append({"values": z, "valid": valid, "time_days": ((t - t0) / DAY).astype(np.float32),
                      "cycle_phase": cycle_phase(t), "observer": obs,
                      "window": np.full(len(t), w, np.int8)})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _choose_frames(t, t0, budgets, rng):
    """Slot indices inside each history window, at most budgets[w] each, padded with -1."""
    picks = []
    for (lo, hi), n in zip(HISTORY_WINDOWS_DAYS, budgets):
        a, b = np.searchsorted(t, [t0 + lo * DAY, min(t0 + hi * DAY, t0)], side="left")
        cand = np.arange(a, b)
        if len(cand) > n:
            cand = (np.sort(rng.choice(cand, n, replace=False)) if rng is not None
                    else cand[np.round(np.linspace(0, len(cand) - 1, n)).astype(int)])
        picks.append(np.concatenate((cand, np.full(n - len(cand), -1))))
    return np.concatenate(picks).astype(np.int64)


def image_input(archive, name, t0, budgets, rng):
    mod = IMAGE_MODALITIES[name]
    slots, stores = archive.slots[name], archive.stores[name]
    pick = _choose_frames(slots.t, t0, budgets, rng)
    f, c = len(pick), len(mod.channels)
    have = pick >= 0
    p = pick[have]
    images = np.zeros((f, OUT_PIX, OUT_PIX, c), np.float32)
    pixel_valid = np.zeros((f, OUT_PIX, OUT_PIX, c), bool)
    xyz = np.zeros((f, OUT_PIX, OUT_PIX, 3), np.float32)
    xy = np.zeros((f, OUT_PIX, OUT_PIX, 2), np.float32)
    on = np.zeros((f, OUT_PIX, OUT_PIX), bool)
    observer = np.zeros((f, 3), np.float32)
    t = np.full(f, t0)
    if len(p):
        geo = pixel_geometry(*(slots.geometry[k][p] for k in _GEOMETRY_KEYS))
        xyz[have], xy[have], on[have] = geo["xyz"], geo["xy"], geo["on_surface"]
        disk = geo["disk_fraction"] >= HMI_MIN_DISK_FRACTION
        for ch, (product, store) in enumerate(zip(mod.channels, stores)):
            src = slots.channel_index[p, ch]
            got = src >= 0
            rows = np.flatnonzero(have)[got]
            if not len(rows):
                continue
            z = zscore(product, store.read(src[got]))
            ok = np.isfinite(z)
            if mod.disk_only:
                ok &= disk[got]
            images[rows, ..., ch] = np.where(ok, z, 0.0)
            pixel_valid[rows, ..., ch] = ok
        t[have] = slots.t[p]
        observer[have] = np.stack((slots.geometry["crln"][p], slots.geometry["crlt"][p],
                                   slots.geometry["dsun_km"][p]), 1)
    window = np.repeat(np.arange(len(budgets), dtype=np.int8), budgets)
    return {"images": images, "pixel_valid": pixel_valid, "xyz": xyz, "xy": xy, "on_surface": on,
            "time_days": ((t - t0) / DAY).astype(np.float32), "cycle_phase": cycle_phase(t),
            "observer": observer, "window": window, "frame_valid": have & pixel_valid.any(axis=(1, 2, 3))}


def target(archive, t0):
    t = t0 + HOUR * np.arange(1, HORIZON_HOURS + 1)
    v = archive.hourly_speed(t)
    valid = np.isfinite(v)
    z = np.where(valid, zscore(NORM_TARGET_KEY, v), 0.0).astype(np.float32)
    return {"speed_kms": np.where(valid, v, 0.0).astype(np.float32), "speed_z": z, "valid": valid,
            "time_days": ((t - t0) / DAY).astype(np.float32), "cycle_phase": cycle_phase(t),
            "observer": archive.ace_observer(t)}


def last_speed(archive, t0):
    """Most recent valid hourly speed whose averaging hour ended by t0 (no look-ahead)."""
    k_end = int(np.floor((t0 - archive.h_start) / HOUR)) - 1
    k = np.arange(max(k_end - 8 * 24, 0), k_end + 1)[::-1]
    v = archive.speed_kms[k] if len(k) else np.array([])
    v = v[np.isfinite(v)]
    if len(v):
        return np.float32(v[0]), True
    return np.float32(speed_to_kms(0.0)), False     # climatological mean as a fallback


def make_sample(archive, t0, cfg: LoaderConfig, rng: Optional[np.random.Generator], with_solar: bool):
    """Every input and the target for one issue time. with_solar adds the image/EVE
    inputs (empty, with valid=False, where t0's windows hold no SDO data)."""
    sample = {"t0": np.float64(t0), "t0_cycle_phase": cycle_phase(t0),
              "ace_1m": ace_windows(archive, "1m", t0), "ace_5m": ace_windows(archive, "5m", t0),
              "ace_1h": ace_windows(archive, "1h", t0), "target": target(archive, t0)}
    sample["last_speed_kms"], sample["last_speed_valid"] = last_speed(archive, t0)
    if with_solar:
        solar = {name: image_input(archive, name, t0, cfg.image_frames[name], rng) for name in IMAGE_MODALITIES}
        solar["eve"] = eve_input(archive, t0)
        sample["solar"] = solar
        sample["solar_available"] = np.array([solar[n]["frame_valid"].any() for n in IMAGE_MODALITIES]
                                             + [solar["eve"]["valid"].any()])
    return sample


def collate(samples):
    """Stack a list of identically-shaped sample pytrees along a new batch axis."""
    return jax.tree_util.tree_map(lambda *x: np.stack(x), *samples)


# --- t0 selection and batching ------------------------------------------------------

def issue_times(archive, split, cfg: LoaderConfig):
    """Candidate t0 (POSIX s, on the hour) for a split: hourly for training, every 6 h for
    val/test. The whole 72-h target lies in the split and has >= min_valid_targets valid
    hours, and the most recent 8 days hold at least one valid hourly speed."""
    lo, hi = SPLITS[split]
    n = len(archive.speed_kms)
    k0 = np.arange(n)
    t = archive.h_start + HOUR * k0
    valid = np.isfinite(archive.speed_kms).astype(np.int64)
    c = np.concatenate(([0], np.cumsum(valid)))
    fut = c[np.minimum(k0 + HORIZON_HOURS + 1, n)] - c[np.minimum(k0 + 1, n)]
    past = c[k0] - c[np.maximum(k0 - 8 * 24, 0)]
    ok = (t >= lo) & (t + HORIZON_HOURS * HOUR <= hi) & (k0 + HORIZON_HOURS < n)
    ok &= (fut >= cfg.min_valid_targets) & (past > 0)
    if split != "train":
        ok &= (np.round(t / HOUR).astype(np.int64) % EVAL_ISSUE_HOURS) == 0
    return t[ok]


class Prefetcher:
    """Assemble batches on CPU threads ahead of the consumer, yielded in order.

    make(i) must be deterministic in i (all randomness seeded from i), so the
    stream does not depend on thread timing.
    """

    def __init__(self, make, indices, workers, depth):
        self.make, self.indices = make, iter(indices)
        self.pool = ThreadPoolExecutor(workers)
        self.depth = max(depth, 1)

    def __iter__(self):
        queue = deque()
        for i in self.indices:
            queue.append(self.pool.submit(self.make, i))
            if len(queue) >= self.depth:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def train_batches(archive, cfg: LoaderConfig, start_batch=0) -> Iterator[dict]:
    """Endless training batches; batch i draws its t0s and frame subsets from rng(seed, i)."""
    times = issue_times(archive, "train", cfg)

    def make(i):
        rng = np.random.default_rng([cfg.seed, i])
        return collate([make_sample(archive, t0, cfg, rng, archive.solar)
                        for t0 in rng.choice(times, cfg.batch_size)])

    from itertools import count
    return iter(Prefetcher(make, count(start_batch), cfg.workers, cfg.prefetch))


def eval_batches(archive, split, cfg: LoaderConfig, max_batches=None) -> Iterator[dict]:
    """Every val/test issue time once, in time order, ACE-only (no solar inputs exist)."""
    times = issue_times(archive, split, cfg)
    starts = list(range(0, len(times), cfg.batch_size))[:max_batches]

    def make(s):
        chunk = times[s:s + cfg.batch_size]
        return collate([make_sample(archive, t0, cfg, None, False) for t0 in chunk])

    return iter(Prefetcher(make, starts, cfg.workers, cfg.prefetch))


# --- competition metric / loss -------------------------------------------------------

def lead_time_scores(pred_kms, obs_kms, valid, eps=1e-6):
    """Competition score per lead time (TIMSE_implementation.pdf, sections 5-8).

    pred_kms, obs_kms, valid: (N, 72). For each lead, over the N forecasts with a
    valid observation: RMSE; 101 empirical quantiles of the observations (linear
    interpolation, numpy's default); TIMSE = sum_k (q_{k+1} - q_k) M_k / (v_max - v_min)
    with M_k the MSE over observations >= q_k; S = sqrt(RMSE * sqrt(TIMSE)).
    Quantiles depend only on observations (no gradient flows through them).
    Returns per-lead arrays (72,) and the number of valid pairs per lead.
    """
    obs = jax.lax.stop_gradient(jnp.asarray(obs_kms, jnp.float32)).T     # (72, N)
    pred = jnp.asarray(pred_kms, jnp.float32).T
    valid = jnp.asarray(valid, bool).T
    n = valid.sum(-1)
    e2 = jnp.where(valid, (obs - pred) ** 2, 0.0)
    rmse = jnp.sqrt(e2.sum(-1) / jnp.maximum(n, 1) + eps)
    s = jnp.sort(jnp.where(valid, obs, jnp.inf), axis=-1)
    pos = jnp.arange(101) / 100.0 * jnp.maximum(n - 1, 0)[:, None]        # (72, 101)
    lo = jnp.floor(pos).astype(jnp.int32)
    hi = jnp.minimum(lo + 1, jnp.maximum(n - 1, 0)[:, None])
    s_lo = jnp.take_along_axis(s, lo, -1)
    s_hi = jnp.take_along_axis(s, hi, -1)
    q = jax.lax.stop_gradient(jnp.where(n[:, None] > 0, s_lo + (pos - lo) * (s_hi - s_lo), 0.0))
    above = valid[:, None, :] & (obs[:, None, :] >= q[..., None])          # (72, 101, N)
    m = (above * e2[:, None, :]).sum(-1) / jnp.maximum(above.sum(-1), 1)
    width = q[:, 1:] - q[:, :-1]
    span = q[:, -1] - q[:, 0]
    timse = jnp.where(span > 0, (width * m[:, :-1]).sum(-1) / jnp.where(span > 0, span, 1.0), rmse ** 2)
    trmse = jnp.sqrt(timse + eps)
    score = jnp.sqrt(rmse * trmse)
    return {"score": score, "rmse": rmse, "trmse": trmse, "n": n,
            "bias": jnp.where(valid, pred - obs, 0.0).sum(-1) / jnp.maximum(n, 1)}


def competition_loss(pred_kms, obs_kms, valid):
    """Mean over lead times with >= 1 valid pair of the per-lead score (km/s). Leads
    are weighted equally, as in the competition, whatever their valid counts."""
    per = lead_time_scores(pred_kms, obs_kms, valid)
    has = per["n"] > 0
    loss = jnp.sum(jnp.where(has, per["score"], 0.0)) / jnp.maximum(has.sum(), 1)
    return loss, per
