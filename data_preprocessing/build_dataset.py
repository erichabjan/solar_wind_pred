#!/usr/bin/env python3
"""
Build the training cache that dataset/data_loader.py reads.

Reads the raw downloads under <root> (see sdoml_download.py / ace_download.py)
and writes compact, time-sorted arrays under <root>/cache/:

  images  --product AIA_171|AIA_193|AIA_211|HMI_Bx|HMI_By|HMI_Bz --year Y   (v2 zarr)
  images  --product AIA_4500 --index N                                 (Nth v1 tar)
      -> cache/images/<product>/<shard>.npy        (n, 64, 64) float32, physical units
         cache/images/<product>/<shard>_meta.npz   per-frame time + geometry
  eve     -> cache/eve.npz   every MEGS-A line on a regular 1-min grid
  ace     -> cache/ace.npz   1-min SWEPAM+MAG, 5-min EPAM+SIS, 1-h all four, and
                             ACE's hourly position (GSE and Carrington)
  stats   -> prints the training-period mean/std of every transformed input,
             rounded to 2 significant figures, for hard-coding in data_loader.py

Images keep their native cadence (AIA 6 min, HMI 12 min, AIA 4500 ~1 h) and are
block-averaged 8x8 from 512x512 to 64x64. HMI averages only over on-disk
sub-pixels (r <= R_SUN), so a limb pixel holds the mean of its on-disk part
rather than a mix with the off-disk zeros. Frames are stored in physical units;
the log10 / z-score transforms live in data_loader.py with the hard-coded stats.

Conventions:
  time      float64 POSIX seconds, UTC. AIA T_OBS is UTC; HMI T_OBS is TAI and
            is converted (its ":60" seconds fields are parsed as 60 s); v1 times
            come from the file name (minute precision); ACE/EVE are UTC.
  geometry  ACE's units: distances in km, angles in degrees, Carrington
            heliographic frame. Per image frame: observer Carrington longitude
            (crln) and latitude (crlt), observer-Sun distance (dsun_km) and the
            512-pixel WCS (crpix1/2 1-based, cdelt arcsec/px, r_sun_px). v2 takes
            these from each image's FITS header (SDO's own position). v1 4500 and
            EVE have no headers, so the observer is Earth from SunPy (SDO sits in
            geosynchronous orbit, <0.02 deg from Earth as seen from the Sun).
  ACE mask  a value is kept when its instrument status S == 0 and it is not a
            fill value (and, for quantities that are log-transformed, > 0).
            S = 1 hourly rows are partial-hour averages that agree with the 1-min
            data; S >= 2 is bad or missing per the file headers.
"""

import argparse
import glob
import io
import json
import os
import re
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DEFAULT_ROOT = "/scratch/habjan.e/solar_data"
OUT_PIX = 64
FACTOR = 512 // OUT_PIX
RSUN_KM = 696000.0          # RSUN_REF in the SDOML headers
RE_KM = 6371.2              # NOAA loc_1h positions are in Earth radii

V2_PRODUCTS = {             # product -> (zarr store, array name)
    "AIA_171": ("sdomlv2.zarr", "171A"),
    "AIA_193": ("sdomlv2.zarr", "193A"),
    "AIA_211": ("sdomlv2.zarr", "211A"),
    "HMI_Bx": ("sdomlv2_hmi.zarr", "Bx"),
    "HMI_By": ("sdomlv2_hmi.zarr", "By"),
    "HMI_Bz": ("sdomlv2_hmi.zarr", "Bz"),
}
V2_YEARS = list(range(2010, 2021))
V1_R_SUN_PX = 976.0 / 4.8   # v1 rescales every image to a 976" disk at 4.8"/px

# ACE column layouts after the 6 time columns (YR MO DA HHMM MJD SOD).
ACE_1M = ("swepam_density", "swepam_speed", "swepam_temperature",
          "mag_bx_gsm", "mag_by_gsm", "mag_bz_gsm", "mag_bt")
ACE_5M = ("epam_e38_53", "epam_e175_315", "epam_p47_68", "epam_p115_195",
          "epam_p310_580", "epam_p795_1193", "epam_p1060_1900", "epam_anisotropy",
          "sis_p_gt10mev", "sis_p_gt30mev")
ACE_1H = ACE_1M + ACE_5M
ACE_1M_START = "2001-08-07"  # first daily file
ACE_1H_START = "2000-08-01"  # first monthly file


def log(*a):
    print(*a, flush=True)


# --- time ---------------------------------------------------------------------

def unix(dt64):
    return np.asarray(dt64, "datetime64[ns]").astype(np.int64) / 1e9


def parse_aia_tobs(strings):
    """'2015-09-09T00:00:06.84Z' (UTC) -> POSIX seconds."""
    return unix(np.array([s.rstrip("Z") for s in strings], "datetime64[ns]"))


def parse_hmi_tobs(strings):
    """'2015.01.01_00:11:52_TAI' (or '..._23:59:60_TAI') -> POSIX seconds (UTC)."""
    from astropy.time import Time
    pat = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})_(\d{2}):(\d{2}):(\d{2}(?:\.\d*)?)_TAI")
    base, sec = [], []
    for s in strings:
        y, mo, d, h, mi, se = pat.fullmatch(s).groups()
        base.append(f"{y}-{mo}-{d}T{h}:{mi}")
        sec.append(float(se))
    mjd = Time(np.array(base, "datetime64[m]").astype("datetime64[s]").astype(str),
               format="isot", scale="tai").mjd + np.array(sec) / 86400.0
    return Time(mjd, format="mjd", scale="tai").utc.unix


def earth_observer(t_unix):
    """Earth's Carrington lon/lat (deg) and Sun distance (km) via SunPy, at POSIX times.

    Evaluated hourly and interpolated (unwrapped longitude): Earth's view changes
    by ~0.55 deg/h, so linear interpolation is good to ~1e-4 deg.
    """
    from astropy.time import Time
    from sunpy.coordinates import sun
    t_unix = np.asarray(t_unix, float)
    grid = np.arange(np.floor(t_unix.min() / 3600) - 1, np.ceil(t_unix.max() / 3600) + 2) * 3600
    tt = Time(grid, format="unix")
    lon = np.rad2deg(np.unwrap(np.deg2rad(sun.L0(tt).deg)))
    lat = sun.B0(tt).deg
    dist = sun.earth_distance(tt).to_value("km")
    return (np.interp(t_unix, grid, lon) % 360.0, np.interp(t_unix, grid, lat),
            np.interp(t_unix, grid, dist))


# --- images -------------------------------------------------------------------

def block_mean(x, weight=None):
    """(n, 512, 512) -> (n, 64, 64) 8x8 means; with weight, a weighted mean (0 where no weight)."""
    n = x.shape[0]
    shape = (n, OUT_PIX, FACTOR, OUT_PIX, FACTOR)
    if weight is None:
        return x.reshape(shape).mean(axis=(2, 4), dtype=np.float64).astype(np.float32)
    s = (x * weight).reshape(shape).sum(axis=(2, 4), dtype=np.float64)
    w = weight.reshape(shape).sum(axis=(2, 4), dtype=np.float64)
    return np.where(w > 0, s / np.maximum(w, 1), 0.0).astype(np.float32)


def disk_weight(crpix1, crpix2, r_sun_px):
    """(n, 512, 512) float mask of pixel centres inside the photospheric disk."""
    j = np.arange(512, dtype=np.float32)
    dx = (j[None, None, :] - (np.asarray(crpix1, np.float32)[:, None, None] - 1))
    dy = (j[None, :, None] - (np.asarray(crpix2, np.float32)[:, None, None] - 1))
    return (dx * dx + dy * dy <= np.asarray(r_sun_px, np.float32)[:, None, None] ** 2).astype(np.float32)


def write_shard(out_dir, shard, frames, meta):
    os.makedirs(out_dir, exist_ok=True)
    order = np.argsort(meta["t_unix"], kind="stable")
    tmp = os.path.join(out_dir, f".{shard}.tmp.npy")
    np.save(tmp, frames[order])
    np.savez(os.path.join(out_dir, f".{shard}_meta.tmp.npz"), **{k: v[order] for k, v in meta.items()})
    os.replace(os.path.join(out_dir, f".{shard}_meta.tmp.npz"), os.path.join(out_dir, f"{shard}_meta.npz"))
    os.replace(tmp, os.path.join(out_dir, f"{shard}.npy"))
    ok = meta["ok"]
    log(f"wrote {out_dir}/{shard}.npy: {len(ok)} frames ({(~ok).sum()} flagged not ok), "
        f"{np.datetime64(int(meta['t_unix'].min()), 's')} .. {np.datetime64(int(meta['t_unix'].max()), 's')}")


def build_v2(root, product, year, threads):
    import zarr
    store, arr = V2_PRODUCTS[product]
    path = os.path.join(root, "sdoml", "v2", store, str(year), arr)
    z = zarr.open_array(path, mode="r", zarr_format=2)
    with open(os.path.join(path, ".zattrs")) as f:
        h = json.load(f)
    n = z.shape[0]
    hmi = product.startswith("HMI")
    meta = {
        "t_unix": parse_hmi_tobs(h["T_OBS"]) if hmi else parse_aia_tobs(h["T_OBS"]),
        "dsun_km": np.asarray(h["DSUN_OBS"], float) / 1e3,
        "crln": np.asarray(h["CRLN_OBS"], float),
        "crlt": np.asarray(h["CRLT_OBS"], float),
        "crpix1": np.asarray(h["CRPIX1"], float),
        "crpix2": np.asarray(h["CRPIX2"], float),
        "cdelt": np.asarray(h["CDELT1"], float),
        # disk radius from RSUN_OBS rather than the R_SUN keyword (which is 0.1-0.25 px
        # smaller), so it matches the photosphere data_loader.pixel_geometry ray-traces
        "r_sun_px": np.asarray(h["RSUN_OBS"], float) / np.asarray(h["CDELT1"], float),
        "quality": np.asarray(h["QUALITY"], np.int64),
        "exptime": np.asarray(h["EXPTIME"], float) if "EXPTIME" in h else np.full(n, np.nan),
    }
    if not np.allclose(h["CDELT1"], h["CDELT2"]) or np.any(np.asarray(h["CROTA2"], float) != 0):
        raise ValueError(f"{product} {year}: non-square pixels or rotated frames; geometry code assumes neither")
    frames = np.zeros((n, OUT_PIX, OUT_PIX), np.float32)
    ok = np.zeros(n, bool)
    c = z.chunks[0]

    def work(s):
        x = np.asarray(z[s:s + c], np.float32)
        finite = np.isfinite(x).all(axis=(1, 2))
        if hmi:
            w = disk_weight(meta["crpix1"][s:s + c], meta["crpix2"][s:s + c], meta["r_sun_px"][s:s + c])
            frames[s:s + c] = block_mean(np.nan_to_num(x), w)
        else:
            frames[s:s + c] = block_mean(np.nan_to_num(x))
        ok[s:s + c] = finite & (x != 0).any(axis=(1, 2))

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, range(0, n, c)))
    meta["ok"] = ok
    write_shard(os.path.join(root, "cache", "images", product), str(year), frames, meta)


def build_v1(root, index):
    d = os.path.join(root, "sdoml", "v1", "AIA_4500")
    tars = sorted(f for f in os.listdir(d) if f.endswith(".tar"))
    if index >= len(tars):
        log(f"no v1 tar at index {index}; nothing to do")
        return
    path = os.path.join(d, tars[index])
    shard = tars[index][len("AIA_4500_"):-4]
    if os.path.getsize(path) < 1024:
        log(f"{tars[index]} is empty upstream; skipping")
        return
    pat = re.compile(r"AIA(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})_4500\.npz$")
    times, frames = [], []
    with tarfile.open(path, mode="r|gz") as tf:
        for m in tf:
            g = pat.search(m.name)
            if not (m.isfile() and g):
                continue
            with np.load(io.BytesIO(tf.extractfile(m).read())) as npz:
                x = np.asarray(npz["x"], np.float32)
            y, mo, da, hh, mi = g.groups()
            times.append(np.datetime64(f"{y}-{mo}-{da}T{hh}:{mi}"))
            frames.append(x)
    x = np.stack(frames)
    t = unix(np.array(times))
    lon, lat, dist = earth_observer(t)
    n = len(t)
    rsun_arcsec = np.rad2deg(np.arcsin(RSUN_KM / dist)) * 3600
    meta = {
        "t_unix": t, "dsun_km": dist, "crln": lon, "crlt": lat,
        "crpix1": np.full(n, 256.5), "crpix2": np.full(n, 256.5),
        "cdelt": rsun_arcsec / V1_R_SUN_PX, "r_sun_px": np.full(n, V1_R_SUN_PX),
        "quality": np.zeros(n, np.int64), "exptime": np.full(n, np.nan),
        "ok": np.isfinite(x).all(axis=(1, 2)) & (x != 0).any(axis=(1, 2)),
    }
    write_shard(os.path.join(root, "cache", "images", "AIA_4500"), shard, block_mean(np.nan_to_num(x)), meta)


# --- EVE ----------------------------------------------------------------------

def build_eve(root):
    import zarr
    g = zarr.open_group(os.path.join(root, "sdoml", "v2", "sdomlv2_eve.zarr"), mode="r", zarr_format=2)["MEGS-A"]
    t = unix(np.array(g["Time"][:], "datetime64[ns]"))
    names = sorted(k for k in g.array_keys() if k != "Time")
    start = np.floor(t.min() / 60) * 60
    idx = ((t - start) // 60).astype(np.int64)
    n = int(idx.max()) + 1
    values = np.full((n, len(names)), np.nan, np.float32)
    first = np.unique(idx, return_index=True)[1]      # keep the first sample per minute
    for j, name in enumerate(names):
        v = np.asarray(g[name][:], np.float32)
        v = np.where(v == -1, np.nan, v)               # EVE's bad-data marker
        values[idx[first], j] = v[first]
    grid = start + 60.0 * np.arange(n)
    lon, lat, dist = earth_observer(grid)
    out = os.path.join(root, "cache", "eve.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out + ".tmp.npz", start_unix=start, cadence_s=60.0, values=values, names=np.array(names),
             crln=lon.astype(np.float32), crlt=lat.astype(np.float32), dsun_km=dist.astype(np.float32),
             attrs=json.dumps({k: dict(g[k].attrs) for k in names}))
    os.replace(out + ".tmp.npz", out)
    log(f"wrote {out}: {n} minutes x {len(names)} lines, {np.isfinite(values).mean():.3f} valid, "
        f"{len(t) - len(first)} duplicate-minute samples dropped")


# --- ACE ----------------------------------------------------------------------

def read_ace(path, ncol):
    """Data rows of one NOAA real-time ACE text file as an (n, ncol) float array.

    Only rows dated inside the file's own day (daily files) or month (monthly
    files) are kept: some files append the next period's 00:00 row, sometimes
    with a column missing, and the next file has that row anyway.
    """
    stamp = os.path.basename(path).split("_")[0]
    prefix = " ".join((stamp[:4], stamp[4:6], stamp[6:8])).strip()
    rows = []
    with open(path) as f:
        for line in f:
            if line[:2] in ("19", "20") and " ".join(line.split()[:3]).startswith(prefix):
                parts = line.split()
                if len(parts) == ncol:
                    rows.append(parts)
    return np.array(rows, float).reshape(-1, ncol)


def ace_time(a):
    """Timestamp of the start of each averaging interval (checked: 1-h rows equal the
    mean of the 1-min rows stamped HH:00..HH:59)."""
    return a[:, 4] * 86400.0 + a[:, 5] - 40587 * 86400.0   # MJD + seconds of day -> POSIX


def mask_swepam(a):
    s, dens, speed, temp = a[:, 6], a[:, 7], a[:, 8], a[:, 9]
    good = s == 0
    return np.stack([np.where(good & (dens > 0), dens, np.nan),
                     np.where(good & (speed > 0), speed, np.nan),
                     np.where(good & (temp > 0), temp, np.nan)], 1)


def mask_mag(a):
    good = (a[:, 6] == 0)[:, None] & (a[:, 7:11] > -999)
    bt = a[:, 10:11]
    out = np.where(good, a[:, 7:11], np.nan)
    out[:, 3:4] = np.where(good[:, 3:4] & (bt > 0), bt, np.nan)
    return out


def mask_epam(a):
    e_ok = (a[:, 6] == 0)[:, None] & (a[:, 7:9] > 0)
    p_ok = (a[:, 9] == 0)[:, None] & (a[:, 10:15] > 0)
    anis = np.where((a[:, 9] == 0) & (a[:, 15] >= 0), a[:, 15], np.nan)
    return np.concatenate([np.where(e_ok, a[:, 7:9], np.nan), np.where(p_ok, a[:, 10:15], np.nan),
                           anis[:, None]], 1)


def mask_sis(a):
    return np.stack([np.where((a[:, 6] == 0) & (a[:, 7] > 0), a[:, 7], np.nan),
                     np.where((a[:, 8] == 0) & (a[:, 9] > 0), a[:, 9], np.nan)], 1)


ACE_PRODUCTS = {  # name -> (columns in file, masking function)
    "swepam": (10, mask_swepam), "mag": (13, mask_mag), "epam": (16, mask_epam), "sis": (10, mask_sis),
}


def ace_grid(files, product, start, cadence, n, threads, *, swepam_status=None):
    """Place every file's masked rows onto a regular grid; duplicates keep the first file's row."""
    ncol, fn = ACE_PRODUCTS[product]
    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(lambda f: read_ace(f, ncol), files))
    a = np.concatenate([p for p in parts if len(p)])
    k = np.round((ace_time(a) - start) / cadence).astype(np.int64)
    inside = (k >= 0) & (k < n)
    a, k = a[inside], k[inside]
    k, first = np.unique(k, return_index=True)
    v = fn(a[first])
    out = np.full((n, v.shape[1]), np.nan, np.float32)
    out[k] = v
    if swepam_status is not None:
        swepam_status[k] = a[first, 6]
    return out


def position_source_points(root):
    """Return un-interpolated GSE points and known file issue times in UTC seconds."""
    from datetime import datetime, timezone

    cal = np.loadtxt(os.path.join(root, "ace", "position", "ACE_GSE_position.txt"), skiprows=1, ndmin=2)
    t_cal = unix(np.array([np.datetime64(f"{int(y)}-01-01") for y in cal[:, 0]])) \
        + (cal[:, 1] - 1) * 86400 + cal[:, 2]
    good = np.isfinite(cal[:, 3:6]).all(axis=1)
    # The Caltech table provides observation epochs but no publication timestamps.
    t_cal, order = np.unique(t_cal[good], return_index=True)
    result = {
        "pos_caltech_time": t_cal,
        "pos_caltech_gse_km": cal[good, 3:6][order],
        "pos_caltech_issued": np.full(len(t_cal), np.nan),
    }

    files = sorted(glob.glob(os.path.join(root, "ace", "monthly", "*_ace_loc_1h.txt")))
    times, positions, issues = [], [], []
    for path in files:
        rows = read_ace(path, 9)
        xyz = rows[:, 6:9]
        good = ((xyz[:, 0] >= 0) & (xyz[:, 0] <= 300)
                & (np.abs(xyz[:, 1:]) <= 200).all(axis=1))
        issued = np.nan
        with open(path) as handle:
            for line in handle:
                if line.startswith(":Issued:"):
                    try:
                        date = datetime.strptime(line.split(":", 2)[2].strip(), "%Y %b %d %H%M UT")
                    except ValueError:
                        break
                    issued = date.replace(tzinfo=timezone.utc).timestamp()
                    break
                if line[:2] in ("19", "20"):
                    break
        times.append(ace_time(rows[good]))
        positions.append(xyz[good] * RE_KM)
        issues.append(np.full(good.sum(), issued))
    result["pos_noaa_time"] = np.concatenate(times) if times else np.empty(0)
    result["pos_noaa_gse_km"] = np.concatenate(positions) if positions else np.empty((0, 3))
    result["pos_noaa_issued"] = np.concatenate(issues) if issues else np.empty(0)
    return result


def ace_position(points, grid):
    """ACE hourly position: GSE km (Caltech daily file, cubic-interpolated; NOAA's
    predicted loc_1h beyond it) and the same point in heliographic Carrington."""
    from scipy.interpolate import CubicSpline
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    from sunpy.coordinates import frames
    t_cal = points["pos_caltech_time"]
    xyz_cal = points["pos_caltech_gse_km"]
    gse = np.full((len(grid), 3), np.nan)
    inside = (grid >= t_cal[0]) & (grid <= t_cal[-1])
    gse[inside] = CubicSpline(t_cal, xyz_cal)(grid[inside])
    k = np.round((points["pos_noaa_time"] - grid[0]) / 3600).astype(np.int64)
    ok = (k >= 0) & (k < len(grid))
    fill = np.full((len(grid), 3), np.nan)
    fill[k[ok]] = points["pos_noaa_gse_km"][ok]
    from_noaa = ~inside & np.isfinite(fill).all(1)
    gse[from_noaa] = fill[from_noaa]
    good = np.isfinite(gse).all(1)
    c = SkyCoord(gse[good, 0] * u.km, gse[good, 1] * u.km, gse[good, 2] * u.km,
                 frame=frames.GeocentricSolarEcliptic(obstime=Time(grid[good], format="unix")),
                 representation_type="cartesian")
    hgc = c.transform_to(frames.HeliographicCarrington(observer="self", obstime=Time(grid[good], format="unix")))
    lon = np.full(len(grid), np.nan)
    lat, r = lon.copy(), lon.copy()
    lon[good], lat[good], r[good] = hgc.lon.deg, hgc.lat.deg, hgc.radius.to_value("km")
    log(f"ACE position: {inside.sum()} h from Caltech, {from_noaa.sum()} h from NOAA loc_1h, {(~good).sum()} h missing")
    return gse.astype(np.float32), lon, lat, r


def build_ace(root, threads):
    daily = os.path.join(root, "ace", "daily")
    monthly = os.path.join(root, "ace", "monthly")
    last = max(os.path.basename(f)[:8] for f in glob.glob(os.path.join(daily, "*", "*_ace_swepam_1m.txt")))
    end = unix(np.datetime64(f"{last[:4]}-{last[4:6]}-{last[6:]}") + np.timedelta64(1, "D"))
    out = {}
    for name, cadence, start, prods, src in (
            ("1m", 60.0, ACE_1M_START, ("swepam", "mag"), "daily"),
            ("5m", 300.0, ACE_1M_START, ("epam", "sis"), "daily"),
            ("1h", 3600.0, ACE_1H_START, ("swepam", "mag", "epam", "sis"), "monthly")):
        t0 = unix(np.datetime64(start))
        n = int((end - t0) // cadence)
        cols = []
        if name == "1h":
            out["swepam_status_1h"] = np.full(n, np.nan, np.float32)
        for p in prods:
            suffix = {"1m": "1m", "5m": "5m", "1h": "1h"}[name]
            pattern = (os.path.join(daily, "*", f"*_ace_{p}_{suffix}.txt") if src == "daily"
                       else os.path.join(monthly, f"*_ace_{p}_{suffix}.txt"))
            status = out["swepam_status_1h"] if name == "1h" and p == "swepam" else None
            cols.append(ace_grid(sorted(glob.glob(pattern)), p, t0, cadence, n, threads,
                                 swepam_status=status))
        out[f"ace_{name}"] = np.concatenate(cols, 1)
        out[f"ace_{name}_start"] = t0
        out[f"ace_{name}_cadence"] = cadence
        log(f"ACE {name}: {n} rows from {start}, valid fraction per column "
            f"{np.round(np.isfinite(out[f'ace_{name}']).mean(0), 3).tolist()}")
    grid = out["ace_1h_start"] + 3600.0 * np.arange(len(out["ace_1h"]))
    out.update(position_source_points(root))
    out["ace_accepted_status"] = np.int8(0)
    # Retrospective geometry for existing consumers. Forecast preprocessing
    # must use the source points and apply the issue-time availability cutoff.
    out["pos_gse_km"], lon, lat, r = ace_position(out, grid)
    out["pos_crln_unwrapped"] = np.rad2deg(np.unwrap(np.deg2rad(np.where(np.isfinite(lon), lon, 0))))
    out["pos_crln_unwrapped"][~np.isfinite(lon)] = np.nan
    out["pos_crlt"], out["pos_r_km"] = lat, r
    out["names_1m"], out["names_5m"], out["names_1h"] = np.array(ACE_1M), np.array(ACE_5M), np.array(ACE_1H)
    path = os.path.join(root, "cache", "ace.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", **out)
    os.replace(path + ".tmp.npz", path)
    log(f"wrote {path}")


# --- stats --------------------------------------------------------------------

def sig2(x):
    return float(f"{x:.2g}")


def build_stats(root, frames_per_shard):
    """Mean/std of each transformed input over the training period, for hard-coding."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    import data_loader as T
    rng = np.random.default_rng(0)
    stats = {}
    ace = np.load(os.path.join(root, "cache", "ace.npz"))
    for cad in ("1m", "5m", "1h"):
        a = ace[f"ace_{cad}"]
        t = ace[f"ace_{cad}_start"] + ace[f"ace_{cad}_cadence"] * np.arange(len(a))
        a = a[t < T.SPLIT_TRAIN_END]
        for j, name in enumerate(ace[f"names_{cad}"]):
            v = T.transform(str(name), a[:, j])
            v = v[np.isfinite(v)]
            stats[f"ace_{cad}/{name}"] = (v.mean(), v.std())
    eve = np.load(os.path.join(root, "cache", "eve.npz"))
    for j, name in enumerate(eve["names"]):
        v = T.transform("eve", eve["values"][:, j])
        v = v[np.isfinite(v)]
        stats[f"eve/{name}"] = (v.mean(), v.std()) if len(v) else (np.nan, np.nan)
    for product in list(V2_PRODUCTS) + ["AIA_4500"]:
        vals = []
        files = sorted(glob.glob(os.path.join(root, "cache", "images", product, "*_meta.npz")))
        if not files:
            log(f"# {product}: no cache shards yet, skipped")
            continue
        for f in files:
            m = np.load(f)
            x = np.load(f.replace("_meta.npz", ".npy"), mmap_mode="r")
            pick = np.flatnonzero(m["ok"])
            pick = np.sort(rng.choice(pick, min(frames_per_shard, len(pick)), replace=False))
            geo = T.pixel_geometry(m["crln"][pick], m["crlt"][pick], m["dsun_km"][pick], m["crpix1"][pick],
                                   m["crpix2"][pick], m["cdelt"][pick], m["r_sun_px"][pick])
            v = T.transform(product, np.asarray(x[pick]))
            if product.startswith("HMI"):
                v = v[geo["disk_fraction"] >= T.HMI_MIN_DISK_FRACTION]
            vals.append(v.ravel())
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        stats[product] = (v.mean(), v.std())
    log("\n# paste into data_loader.py NORM (mean, std of the transformed value; training period only)")
    for k, (m, s) in stats.items():
        log(f"    {k!r}: ({sig2(m)}, {sig2(s)}),")
    # target: raw hourly speed, which data_loader z-scores on its own
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("images")
    s.add_argument("--product", required=True, choices=list(V2_PRODUCTS) + ["AIA_4500"])
    s.add_argument("--year", type=int, help="v2 products")
    s.add_argument("--index", type=int, help="AIA_4500: index of the v1 monthly tar")
    s.add_argument("--threads", type=int, default=4)
    sub.add_parser("eve")
    s = sub.add_parser("ace")
    s.add_argument("--threads", type=int, default=8)
    s = sub.add_parser("stats")
    s.add_argument("--frames-per-shard", type=int, default=300)
    s = sub.add_parser("task", help="SLURM array dispatcher: ids 0-65 v2, 66-169 v1, 170 EVE, 171 ACE")
    s.add_argument("--id", type=int, required=True)
    s.add_argument("--threads", type=int, default=4)
    a = p.parse_args()

    if a.cmd == "task":
        products = list(V2_PRODUCTS)
        n_v2 = len(products) * len(V2_YEARS)
        if a.id < n_v2:
            build_v2(a.root, products[a.id // len(V2_YEARS)], V2_YEARS[a.id % len(V2_YEARS)], a.threads)
        elif a.id < n_v2 + 104:
            build_v1(a.root, a.id - n_v2)
        elif a.id == n_v2 + 104:
            build_eve(a.root)
        elif a.id == n_v2 + 105:
            build_ace(a.root, a.threads)
        else:
            log(f"task id {a.id} unused")
    elif a.cmd == "images":
        if a.product == "AIA_4500":
            build_v1(a.root, a.index)
        else:
            build_v2(a.root, a.product, a.year, a.threads)
    elif a.cmd == "eve":
        build_eve(a.root)
    elif a.cmd == "ace":
        build_ace(a.root, a.threads)
    elif a.cmd == "stats":
        build_stats(a.root, a.frames_per_shard)


if __name__ == "__main__":
    sys.exit(main())
