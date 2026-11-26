"""Fetch eligible ACE observations and assemble one model input."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
import re
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

HOUR = 3600
DAY = 24 * HOUR
WINDOWS = ((-8, 0), (-35, -19), (-62, -46), (-89, -73))
ARCHIVE = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace"
SWEPAM_FEED = "https://services.swpc.noaa.gov/json/ace/swepam/ace_swepam_1h.json"
PRODUCTS = {
    "swepam": (10, ("swepam_density", "swepam_speed", "swepam_temperature"), ((6, 7, 10),)),
    "mag": (13, ("mag_bx_gsm", "mag_by_gsm", "mag_bz_gsm", "mag_bt"), ((6, 7, 11),)),
    "epam": (16, ("epam_e38_53", "epam_e175_315", "epam_p47_68", "epam_p115_195",
                   "epam_p310_580", "epam_p795_1193", "epam_p1060_1900", "epam_anisotropy"),
             ((6, 7, 9), (9, 10, 16))),
    "sis": (10, ("sis_p_gt10mev", "sis_p_gt30mev"), ((6, 7, 8), (8, 9, 10))),
    "loc": (9, (), ()),
}
ISSUE_HEADER = re.compile(r"^:(?:Issued|Created):\s*(.+)$", re.MULTILINE)


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc)


def fetch(url):
    for attempt in range(2):
        try:
            request = Request(url, headers={"User-Agent": "BenchLab-ACE-RNN/1.0"})
            with urlopen(request, timeout=10) as response:
                body = response.read(4 * 1024 * 1024 + 1)
                if len(body) > 4 * 1024 * 1024:
                    raise ValueError("ACE response exceeds 4 MiB")
            print(f"[ace] {url} retrieved={datetime.now(timezone.utc).isoformat()} "
                  f"sha256={sha256(body).hexdigest()}", file=sys.stderr)
            return body.decode("ascii", errors="replace")
        except (URLError, OSError, ValueError, HTTPException) as exc:
            print(f"[ace] {url} attempt={attempt + 1}: {exc}", file=sys.stderr)
    return ""


def archive_names(t0):
    days = [utc(t0 + day * DAY).strftime("%Y%m%d") for day in range(-8, 1)]
    months = sorted({utc(t0 + day * DAY).strftime("%Y%m")
                     for lo, hi in WINDOWS for day in range(lo - 2, hi + 1)})
    return [f"monthly/{month}_ace_{product}_1h.txt" for month in months for product in PRODUCTS] + [
        f"daily/{day}_ace_{product}_5m.txt" for day in days for product in ("epam", "sis")
    ]


def archive_rows(path, content, cutoff):
    name = Path(path).name
    period, _, product, _ = name.split("_")
    header = ISSUE_HEADER.search(content)
    if header is None:
        return []
    try:
        issued = datetime.strptime(header[1].strip(), "%Y %b %d %H%M UT").replace(tzinfo=timezone.utc)
    except ValueError:
        return []
    if issued.timestamp() > cutoff:
        return []

    width, _, groups = PRODUCTS[product]
    records = {}
    for line in content.splitlines():
        fields = line.split()
        if len(fields) != width or not fields[0].isdigit():
            continue
        if not "".join(fields[:3]).startswith(period):
            continue
        try:
            row = np.asarray(fields, dtype=np.float64)
            seconds = int((row[4] - 40587) * DAY + row[5])
        except (ValueError, OverflowError):
            continue
        if seconds > cutoff or seconds in records:
            continue
        if product == "loc":
            x, y, z = row[6:9]
            if 0 <= x <= 300 and abs(y) <= 200 and abs(z) <= 200:
                records[seconds] = np.array([x, y, z]) * 6371.2
            continue

        values = np.concatenate([row[start:stop] if row[flag] == 0
                                 else np.full(stop - start, np.nan)
                                 for flag, start, stop in groups])
        minimum = np.zeros(len(values))
        if product == "mag":
            minimum[:3] = -999
        good = values > minimum
        if product == "epam":
            good[-1] = values[-1] >= 0
        records[seconds] = np.where(good & np.isfinite(values), values, np.nan).astype(np.float32)
    return records.items()


def hourly_feed(content, cutoff):
    if not content:
        return
    try:
        rows = json.loads(content)
    except ValueError:
        print("[ace] invalid SWEPAM JSON", file=sys.stderr)
        return
    if not isinstance(rows, list):
        return
    for row in rows:
        try:
            stamp = datetime.fromisoformat(row["time_tag"])
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            seconds = int(stamp.timestamp())
            if seconds <= cutoff and row["dsflag"] == 0:
                values = np.array([row[key] for key in ("dens", "speed", "temperature")], dtype=np.float32)
                yield seconds, np.where(np.isfinite(values) & (values > 0), values, np.nan)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue


def collect(t0, cutoff, fetch_text=fetch):
    paths = archive_names(t0)
    archive_urls = [f"{ARCHIVE}/{path}" for path in paths]
    with ThreadPoolExecutor(max_workers=12) as pool:
        contents = list(pool.map(fetch_text, archive_urls + [SWEPAM_FEED]))
    data = {"1h": {}, "5m": {}}
    position = {}
    for path, content in zip(paths, contents[:-1]):
        _, _, product, resolution = Path(path).stem.split("_")
        records = dict(archive_rows(path, content, cutoff))
        if product == "loc":
            position.update(records)
        else:
            data[resolution].setdefault(product, {}).update(records)
    swepam = data["1h"]["swepam"]
    for stamp, values in hourly_feed(contents[-1], cutoff):
        original = swepam.get(stamp)
        swepam[stamp] = values if original is None else np.where(np.isfinite(original), original, values)
    return data, position


def observer_geometry(t0, cutoff, position):
    from astropy import units as u
    from astropy.coordinates import SkyCoord, solar_system_ephemeris
    from astropy.time import Time
    from astropy.utils import iers
    from scipy.interpolate import CubicSpline
    from sunpy.coordinates import frames

    # The training spline uses six-hour knots, then linear interpolation between hours.
    start, stop = t0 - 89 * DAY, t0 + 72 * HOUR
    knots = np.arange(start // (6 * HOUR) * 6 * HOUR - 4 * DAY, stop + 5 * DAY, 6 * HOUR)
    samples = np.vstack((np.zeros(3), np.eye(3) * 1e5))
    obstime = Time(np.repeat(knots, len(samples)), format="unix")
    points = np.tile(samples, (len(knots), 1))
    with iers.conf.set_temp("auto_download", False), solar_system_ephemeris.set("builtin"):
        gse = SkyCoord(*(points.T * u.km), frame=frames.GeocentricSolarEcliptic(obstime=obstime),
                       representation_type="cartesian")
        carr = gse.transform_to(frames.HeliographicCarrington(obstime=obstime, observer="earth"))
    basis = carr.cartesian.xyz.to_value(u.km).T.reshape(-1, 4, 3)
    basis[:, 1:] = (basis[:, 1:] - basis[:, :1]) / 1e5
    hours = CubicSpline(knots - start, basis, axis=0)(np.arange(0, stop - start + HOUR, HOUR))

    epochs = np.array(sorted(position), dtype=np.int64)
    xyz = np.array([position[stamp] for stamp in epochs]).reshape(-1, 3)

    def at(stamps):
        offset = np.zeros((len(stamps), 3))
        if len(epochs) >= 2:
            hi = np.searchsorted(epochs, stamps).clip(1, len(epochs) - 1)
            lo = hi - 1
            span = epochs[hi] - epochs[lo]
            inside = (stamps >= epochs[lo]) & (stamps <= epochs[hi]) & (span <= 6 * HOUR)
            fraction = (stamps[inside] - epochs[lo[inside]]) / span[inside]
            offset[inside] = xyz[lo[inside]] + fraction[:, None] * (xyz[hi[inside]] - xyz[lo[inside]])
            recent = epochs >= cutoff - 12 * HOUR
            if recent.sum() >= 3 and epochs[-1] >= cutoff - 3 * HOUR:
                x = (epochs[recent] - epochs[-1]) / HOUR
                centered = x - x.mean()
                slope = centered @ xyz[recent] / (centered @ centered)
                beyond = stamps > epochs[-1]
                estimates = xyz[-1] + ((stamps[beyond] - epochs[-1]) / HOUR)[:, None] * slope
                good = ((estimates[:, 0] >= 0) & (estimates[:, 0] <= 300 * 6371)
                        & (np.abs(estimates[:, 1:]) <= 200 * 6371).all(axis=1))
                offset[beyond] = np.where(good[:, None], estimates, 0)
        index, remainder = np.divmod(stamps - start, HOUR)
        fraction = remainder[:, None, None] / HOUR
        frame = hours[index] * (1 - fraction) + hours[np.minimum(index + 1, len(hours) - 1)] * fraction
        x, y, z = (frame[:, 0] + np.einsum("ni,nij->nj", offset, frame[:, 1:])).T
        return np.column_stack((np.degrees(np.arctan2(y, x)) % 360,
                                np.degrees(np.arctan2(z, np.hypot(x, y))),
                                np.sqrt(x*x + y*y + z*z))).astype(np.float32)

    return at


def model_inputs(t0, metadata, fetch_text=fetch):
    cutoff = t0 - 3 * HOUR
    data, position = collect(t0, cutoff, fetch_text)
    geometry = observer_geometry(t0, cutoff, position)

    def window(resolution, bounds, stride):
        stamps = t0 + np.arange(bounds[0] * DAY, bounds[1] * DAY, stride)
        names = metadata["feature_names"][resolution]
        rows = np.full((len(stamps), len(names)), np.nan, dtype=np.float32)
        for product, records in data[resolution].items():
            columns = PRODUCTS[product][1]
            indices = [names.index(name) for name in columns]
            for row, stamp in enumerate(stamps):
                if stamp in records:
                    rows[row, indices] = records[stamp]
        for index, name in enumerate(names):
            values = rows[:, index]
            if any(key in name for key in ("density", "temperature", "mag_bt", "epam_e", "epam_p", "sis_")):
                np.log10(values, out=values, where=values > 0)
            mean, scale = metadata["normalization"][resolution][name]
            values[:] = (values - mean) / scale
        seen = np.isfinite(rows)
        index = np.arange(len(stamps))[:, None]
        last = np.maximum.accumulate(np.where(seen, index, -1), axis=0)
        age_known = (last >= 0) & (stamps[:, None] <= cutoff)
        ages = np.where(age_known, (index - last) * (stride / 60), 0).astype(np.float32)
        print(f"[ace] {resolution} {bounds} observed_rows={seen.any(axis=-1).sum()}/{len(rows)}",
              file=sys.stderr)
        return np.where(seen, rows, 0), seen, ages, age_known, (stamps - t0).astype(np.float32), geometry(stamps)

    recent = [row[1] for stamp, row in sorted(data["1h"]["swepam"].items())
              if t0 - 8 * DAY <= stamp <= cutoff and np.isfinite(row[1])]
    return (
        window("5m", WINDOWS[0], 300),
        [window("1h", bounds, HOUR) for bounds in WINDOWS],
        recent[-1] if recent else None,
        geometry(t0 + np.arange(1, 73) * HOUR),
    )
