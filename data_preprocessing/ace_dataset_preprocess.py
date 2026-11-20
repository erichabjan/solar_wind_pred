#!/usr/bin/env python3
"""Build model-independent ACE examples from the status-0 archive.

HDF5 stores pooled channel values, observation counts and ages, time and
observer geometry, and 72 hourly verification speeds. Coordinates use a
deterministic Earth ephemeris with an ACE offset when its provenance permits.
All timestamps are Unix seconds UTC. Missing values have explicit masks.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

HOUR = 3600
DAY = 24 * HOUR
HORIZON = 72
CUTOFF = 3 * HOUR
WINDOWS = ((-8, 0), (-35, -19), (-62, -46), (-89, -73))
CADENCES = {"1m": 60, "5m": 300, "1h": HOUR}
POOL_SECONDS = (1800, 14400, 14400, 14400)
START = int(np.datetime64("2001-08-07", "s").astype(int))
END = int(np.datetime64("2026-10-26", "s").astype(int))
ROOT = Path("/scratch/habjan.e/solar_data")
LEADS = HOUR * np.arange(1, HORIZON + 1)
_STATE = None


def split_bounds():
    days = (END - START) // DAY
    edges = (START, START + round(days * .90) * DAY,
             START + round(days * .95) * DAY, END)
    return dict(zip(("training", "validation", "test"), zip(edges, edges[1:])))


def issue_times(split, seed, truth, hour_start):
    lo, hi = split_bounds()[split]
    stride = HOUR if split == "training" else 6 * HOUR
    times = np.arange(lo, hi - HORIZON * HOUR, stride, dtype=np.int64)
    if split == "training":
        k = (times - hour_start) // HOUR
        count = np.r_[0, np.cumsum(np.isfinite(truth))]
        times = times[count[k + HORIZON + 1] > count[k + 1]]
        np.random.default_rng(seed).shuffle(times)
    return times


def load_archive(path):
    data = {"cadences": {}, "normalization": {}}
    train_start, train_end = split_bounds()["training"]
    with np.load(path, allow_pickle=False) as archive:
        if "ace_accepted_status" not in archive or archive["ace_accepted_status"].item() != 0:
            raise ValueError("Rebuild ace.npz with the status-0 ACE cache builder first")
        for cadence, step in CADENCES.items():
            raw = archive[f"ace_{cadence}"]
            names = archive[f"names_{cadence}"].tolist()
            start = int(archive[f"ace_{cadence}_start"])
            actual_step = int(archive[f"ace_{cadence}_cadence"])
            if (actual_step != step or start > START or (START - start) % step
                    or start + len(raw) * step < END):
                raise ValueError(f"Unexpected coverage or alignment for {cadence}")
            if raw.shape[1] != len(names) or len(set(names)) != len(names):
                raise ValueError(f"Invalid feature names for {cadence}")
            if cadence == "1h":
                speed = raw[:, names.index("swepam_speed")].copy()
                status = archive["swepam_status_1h"]
                if status.shape != speed.shape:
                    raise ValueError("Hourly status and speed are misaligned")
                data["truth"] = np.where((status == 0) & (speed > 0) & np.isfinite(speed), speed, np.nan)
                data["hour_start"] = start
            lo, hi = (START - start) // step, (END - start) // step
            raw = raw[lo:hi].copy()
            ref = slice((train_start - START) // step, (train_end - START) // step)
            constants = []
            for j, name in enumerate(names):
                column = raw[:, j]
                if any(key in name for key in ("density", "temperature", "mag_bt", "epam_e", "epam_p", "sis_")):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        column[:] = np.where(column > 0, np.log10(column), np.nan)
                train = column[ref]
                train = train[np.isfinite(train)]
                if len(train):
                    mean = float(train.mean(dtype=np.float64))
                    std = float(train.std(dtype=np.float64))
                else:
                    mean, std = 0., 1.
                std = std if std > 1e-6 else 1.
                column[:] = (column - mean) / std
                constants.append((mean, std))
            data["cadences"][cadence] = raw
            data["normalization"][cadence] = dict(zip(names, constants))
        # Only source points with recorded file issue times can be used.
        times, xyz, issued = (archive[f"pos_noaa_{key}"] for key in ("time", "gse_km", "issued"))
        usable = np.isfinite(issued) & np.isfinite(times) & np.isfinite(xyz).all(axis=1)
        order = np.argsort(times[usable], kind="stable")
        data["position"] = times[usable][order], xyz[usable][order], issued[usable][order]
    return data


def earth_geometry():
    """Compute hourly Earth geometry and the local GSE basis from a fixed ephemeris."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord, solar_system_ephemeris
    from astropy.time import Time
    from astropy.utils import iers
    from scipy.interpolate import CubicSpline
    from sunpy.coordinates import frames

    stamps = np.arange(START, END + 6 * HOUR, 6 * HOUR)
    origin_and_basis = np.vstack((np.zeros(3), np.eye(3) * 1e5))
    geometry = np.empty((len(stamps), 4, 3))
    with iers.conf.set_temp("auto_download", False), solar_system_ephemeris.set("builtin"):
        for begin in range(0, len(stamps), 4096):
            end = min(begin + 4096, len(stamps))
            obstime = Time(np.repeat(stamps[begin:end], 4), format="unix")
            points = np.tile(origin_and_basis, (end - begin, 1))
            coords = SkyCoord(*(points.T * u.km),
                              frame=frames.GeocentricSolarEcliptic(obstime=obstime),
                              representation_type="cartesian")
            carr = coords.transform_to(frames.HeliographicCarrington(obstime=obstime, observer="earth"))
            geometry[begin:end] = carr.cartesian.xyz.to_value(u.km).T.reshape(-1, 4, 3)
    geometry[:, 1:] = (geometry[:, 1:] - geometry[:, :1]) / 1e5
    hours = np.arange(START, END + HOUR, HOUR)
    return CubicSpline(stamps - START, geometry, axis=0)(hours - START)


def available_position(cutoff):
    times, xyz, issued = _STATE["position"]
    # Look back far enough to cover the four windows, with room for endpoint fits.
    lo = np.searchsorted(times, cutoff + (WINDOWS[-1][0] - 2) * DAY)
    hi = np.searchsorted(times, cutoff, side="right")
    allowed = issued[lo:hi] <= cutoff
    return times[lo:hi][allowed], xyz[lo:hi][allowed]


def geometry_at(stamps, position, cutoff):
    """Use known historical positions and bounded local extrapolation for future epochs."""
    stamps = np.asarray(stamps).clip(START, END)
    t, xyz = position
    offset = np.zeros((*stamps.shape, 3))
    known = np.zeros(stamps.shape, bool)
    if len(t) >= 2:
        right = np.searchsorted(t, stamps).clip(1, len(t) - 1)
        left = right - 1
        span = t[right] - t[left]
        inside = (stamps >= t[left]) & (stamps <= t[right]) & (span <= 6 * HOUR) & (span > 0)
        fraction = (stamps[inside] - t[left[inside]]) / span[inside]
        offset[inside] = xyz[left[inside]] + fraction[:, None] * (xyz[right[inside]] - xyz[left[inside]])
        known[inside] = True
        recent = t >= cutoff - 12 * HOUR
        if recent.sum() >= 3 and t[-1] >= cutoff - 3 * HOUR:
            x = (t[recent] - t[-1]) / HOUR
            centered = x - x.mean()
            slope = centered @ xyz[recent] / (centered @ centered)
            beyond = (stamps > t[-1]) & (stamps <= cutoff + (HORIZON + 3) * HOUR)
            estimate = xyz[-1] + ((stamps[beyond] - t[-1]) / HOUR)[..., None] * slope
            # Reject extrapolations beyond the NOAA product's accepted GSE domain.
            valid = ((estimate[:, 0] >= 0) & (estimate[:, 0] <= 300 * 6371)
                     & (np.abs(estimate[:, 1:]) <= 200 * 6371).all(axis=1))
            offset[beyond] = np.where(valid[:, None], estimate, 0.)
            known[beyond] = valid
    index = (stamps - START) / HOUR
    floor = index.astype(np.int64)
    upper = np.minimum(floor + 1, len(_STATE["earth"]) - 1)
    fraction = (index - floor)[..., None, None]
    basis = _STATE["earth"][floor] * (1 - fraction) + _STATE["earth"][upper] * fraction
    x, y, z = np.moveaxis(basis[..., 0, :] + np.einsum("...i,...ij->...j", offset, basis[..., 1:, :]), -1, 0)
    radius = np.sqrt(x*x + y*y + z*z)
    observer = np.stack((np.rad2deg(np.arctan2(y, x)) % 360,
                         np.rad2deg(np.arctan2(z, np.hypot(x, y))), radius), axis=-1)
    return observer.astype(np.float32), known


def pool_window(t0, cutoff, cadence, window, position):
    step = CADENCES[cadence]
    lo, hi = WINDOWS[window]
    n = (hi - lo) * DAY // step
    width = max(1, POOL_SECONDS[window] // step)
    stamps = t0 + lo * DAY + step * np.arange(n)
    data = _STATE["cadences"][cadence]
    rows = np.full((n, data.shape[1]), np.nan, np.float32)
    eligible = (stamps >= START) & (stamps <= cutoff)
    rows[eligible] = data[(stamps[eligible] - START) // step]
    observed = np.isfinite(rows)
    row_index = np.arange(n)[:, None]
    latest = np.maximum.accumulate(np.where(observed, row_index, -1), axis=0)
    age_known = (latest >= 0) & eligible[:, None]
    age = np.where(age_known, (row_index - latest) * (step / 60), 0).astype(np.float32)

    def blocks(values):
        if n % width:
            values = np.pad(values, ((0, -n % width),) + ((0, 0),) * (values.ndim - 1))
        return values.reshape(-1, width, *values.shape[1:])

    counts = blocks(observed).sum(axis=1).astype(np.uint16)
    age_count = blocks(age_known).sum(axis=1).astype(np.uint16)
    pooled = blocks(np.where(observed, rows, 0.)).sum(axis=1) / np.maximum(counts, 1)
    age_mean = blocks(age).sum(axis=1) / np.maximum(age_count, 1)
    row_valid = observed.any(axis=1)
    row_count = blocks(row_valid).sum(axis=1)
    center = blocks(np.where(row_valid, stamps - t0, 0)).sum(axis=1) / np.maximum(row_count, 1)
    observer, ace_geometry = geometry_at(t0 + center, position, cutoff)
    return {
        "values": pooled.astype(np.float32), "observed": counts > 0, "count": counts,
        "age_mean_minutes": age_mean.astype(np.float32), "age_count": age_count,
        "token_valid": row_count > 0, "time_offset_seconds": center.astype(np.float32),
        "observer": observer, "ace_geometry": ace_geometry & (row_count > 0),
    }


def example(t0):
    cutoff = t0 - CUTOFF
    position = available_position(cutoff)
    result = {"t0": np.int64(t0), "input_cutoff": np.int64(cutoff)}
    for cadence in CADENCES:
        for window in range(len(WINDOWS)):
            fields = pool_window(t0, cutoff, cadence, window, position)
            result.update({f"history/{cadence}/window_{window}/{key}": value
                           for key, value in fields.items()})
    target_times = t0 + LEADS
    target = _STATE["truth"][(target_times - _STATE["hour_start"]) // HOUR]
    observed = np.isfinite(target)
    forecast_position, from_ace = geometry_at(target_times, position, cutoff)
    result.update({"target/speed_kms": np.where(observed, target, 0.),
                   "target/valid": observed,
                   "forecast/observer": forecast_position,
                   "forecast/ace_geometry": from_ace})
    recent_times = np.arange(max(START, t0 + WINDOWS[0][0] * DAY), cutoff + HOUR, HOUR)
    recent = _STATE["truth"][(recent_times - _STATE["hour_start"]) // HOUR]
    valid_speed = np.flatnonzero(np.isfinite(recent))
    result["issue/last_speed_valid"] = np.bool_(len(valid_speed))
    result["issue/last_speed_kms"] = np.float32(recent[valid_speed[-1]] if len(valid_speed) else 0.)
    return result


def make_chunk(times):
    rows = [example(int(t)) for t in times]
    return {name: np.stack([row[name] for row in rows]) for name in rows[0]}


def write_split(path, split, times, args, pool):
    bounds = split_bounds()[split]
    with h5py.File(path, "w") as out:
        out.attrs.update({
            "schema_version": 1, "split": split, "bounds_utc_seconds": bounds,
            "input_cutoff_seconds": CUTOFF, "history_windows_days": WINDOWS,
            "geometry_columns": "Carrington longitude deg, latitude deg, radius km",
            "geometry_method": "builtin Earth ephemeris (6-hour knots); issued NOAA points; bounded linear GSE extrapolation",
            "pool_seconds": POOL_SECONDS, "seed": args.seed, "accepted_status": 0,
            "normalization_json": json.dumps(_STATE["normalization"]),
            "source_json": json.dumps(_STATE["source"]),
        })
        out.create_dataset("forecast/lead_seconds", data=LEADS)
        for cadence, channel_names in _STATE["normalization"].items():
            out.create_dataset(f"features/{cadence}", data=list(channel_names), dtype=h5py.string_dtype())
        sizes = range(0, len(times), args.chunk_size)
        datasets = {}
        # Bound in-flight chunks so a slow writer cannot fill host memory.
        group_size = max(1, 2 * args.workers)
        for first in range(0, len(sizes), group_size):
            starts = sizes[first:first + group_size]
            inputs = [times[i:i + args.chunk_size] for i in starts]
            chunks = pool.map(make_chunk, inputs) if pool else map(make_chunk, inputs)
            for begin, chunk in zip(starts, chunks):
                for name, values in chunk.items():
                    if name not in datasets:
                        datasets[name] = out.create_dataset(
                            name, shape=(len(times), *values.shape[1:]), dtype=values.dtype,
                            chunks=(min(16, len(times)), *values.shape[1:]),
                            compression="lzf", shuffle=True)
                    datasets[name][begin:begin + len(values)] = values
            if first == 0 or first + group_size >= len(sizes) or first % (20 * group_size) == 0:
                print(f"{split}: {min(len(times), starts[-1] + args.chunk_size):,}/{len(times):,}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache/ace.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "preprocess_data/ace_only")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit-per-split", type=int, help="Write a small diagnostic dataset")
    args = parser.parse_args()
    if min(args.workers, args.chunk_size) < 1 or (args.limit_per_split is not None and args.limit_per_split < 1):
        parser.error("Workers, chunk size, and sample limit must be positive")
    if args.limit_per_split and args.output_dir.resolve() == ROOT / "preprocess_data/ace_only":
        parser.error("Use a separate --output-dir for a diagnostic dataset")
    global _STATE
    source = args.cache.resolve().stat()
    _STATE = load_archive(args.cache)
    current = args.cache.resolve().stat()
    if (source.st_ino, source.st_mtime_ns, source.st_size) != (current.st_ino, current.st_mtime_ns, current.st_size):
        raise RuntimeError("ACE cache changed during preprocessing startup")
    _STATE["source"] = {"path": str(args.cache.resolve()), "size": source.st_size,
                        "mtime_ns": source.st_mtime_ns}
    _STATE["earth"] = earth_geometry()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir, prefix=".ace-") as temp:
        # Fork shares the read-only archive and ephemeris arrays across Linux workers.
        pool = (ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork"))
                if args.workers > 1 else nullcontext())
        with pool as executor:
            for split in split_bounds():
                times = issue_times(split, args.seed, _STATE["truth"], _STATE["hour_start"])
                times = times[:args.limit_per_split]
                if not len(times):
                    raise ValueError(f"No issue times for {split}")
                write_split(Path(temp) / f"{split}.hdf5", split, times, args, executor)
        for split in split_bounds():
            name = f"{split}.hdf5"
            (Path(temp) / name).replace(args.output_dir / name)


if __name__ == "__main__":
    main()
