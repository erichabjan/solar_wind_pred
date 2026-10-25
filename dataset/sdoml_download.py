#!/usr/bin/env python3
"""
Download SDOML data (Galvez et al. 2019) onto scratch.

Two sources, one command each:

  v2  SDOMLv2 Zarr stores on the public NASA HDRL S3 bucket (2010-2020).
      Every image carries its FITS header in the array's .zattrs (T_OBS,
      DSUN_OBS, CRLN_OBS, CRLT_OBS, OBS_V*, QUALITY, EXPTIME, ...), which is
      why v2 is the source for everything it has.

        sdoml_download.py v2 --product AIA_193 --year 2015
        sdoml_download.py v2 --product EVE

      One call mirrors one (product, year) array: its .zarray/.zattrs plus
      ~5.5k chunk objects (15 images of 512x512 float32 each). The local copy
      keeps the bucket's key layout under <out>/sdoml/v2/, so it opens with
      zarr directly. Parent-group metadata (.zgroup/.zattrs) is fetched too.

  v1  The original Stanford Digital Repository release (2010-2018), monthly
      gzipped tars of .npz images with no headers. Only used for what v2
      lacks, i.e. AIA 4500.

        sdoml_download.py v1 --product AIA_4500 --index 17

      --index picks the Nth file of the product (sorted by name, hence by
      month) from a manifest built from the nine yearly PURL records. Indices
      past the end exit 0, so a SLURM array may be sized generously.

Every download goes to <name>.part, resumes with an HTTP Range request if a
.part is already there, is checked (size always; MD5 too for v1, whose
records publish one; v2's ETags are multipart, not MD5s), and only then is
renamed into place. A file that already exists at the right size is skipped,
so rerunning a command, or a whole SLURM array, only fills in what failed.

Standard library only.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DEFAULT_OUT = "/scratch/habjan.e/solar_data"

# --- v2 (S3) -----------------------------------------------------------------
S3_BUCKET_URL = "https://gov-nasa-hdrl-data1.s3.amazonaws.com"
S3_ROOT = "contrib/fdl-sdoml/fdl-sdoml-v2"

# product -> (zarr store, array name inside each year group); None = whole store
V2_PRODUCTS = {
    "AIA_94": ("sdomlv2.zarr", "94A"),
    "AIA_131": ("sdomlv2.zarr", "131A"),
    "AIA_171": ("sdomlv2.zarr", "171A"),
    "AIA_193": ("sdomlv2.zarr", "193A"),
    "AIA_211": ("sdomlv2.zarr", "211A"),
    "AIA_304": ("sdomlv2.zarr", "304A"),
    "AIA_335": ("sdomlv2.zarr", "335A"),
    "AIA_1600": ("sdomlv2.zarr", "1600A"),
    "AIA_1700": ("sdomlv2.zarr", "1700A"),
    "HMI_Bx": ("sdomlv2_hmi.zarr", "Bx"),
    "HMI_By": ("sdomlv2_hmi.zarr", "By"),
    "HMI_Bz": ("sdomlv2_hmi.zarr", "Bz"),
    "EVE": ("sdomlv2_eve.zarr", None),  # not split by year; small
}
V2_YEARS = range(2010, 2021)

# --- v1 (Stanford) -----------------------------------------------------------
STACKS_URL = "https://stacks.stanford.edu/file/druid:{druid}/{name}"
PURL_JSON_URL = "https://purl.stanford.edu/{druid}.json"
V1_DRUIDS = {  # Galvez et al. 2019, Appendix Table 3
    2010: "vk217bh4910",
    2011: "jc488jb7715",
    2012: "dc156hp0190",
    2013: "km388vz4371",
    2014: "sr325xz9271",
    2015: "qw012qy2533",
    2016: "vf806tr8954",
    2017: "kp222tm1554",
    2018: "nk828sc2920",
}

CHUNK_BYTES = 8 * 1024 * 1024
MAX_TRIES = 6
TIMEOUT_S = 120


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def http_get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    return urllib.request.urlopen(req, timeout=TIMEOUT_S)


def with_retries(fn, what):
    """Call fn() up to MAX_TRIES times with exponential backoff."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return fn()
        except (urllib.error.URLError, OSError, ValueError) as e:
            # 4xx other than throttling will not get better by retrying
            if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code not in (408, 429):
                raise
            if attempt == MAX_TRIES:
                raise
            wait = min(2 ** attempt, 120)
            log(f"retry {attempt}/{MAX_TRIES - 1} for {what} in {wait}s: {e}")
            time.sleep(wait)


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size, md5=None):
    """
    Fetch url to dest, resuming a partial .part file. Returns "skipped" or
    "downloaded"; raises if the result does not match size (and md5).
    """
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return "skipped"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"

    def attempt():
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            return True  # another array task finished it meanwhile
        if not os.path.exists(part):
            open(part, "wb").close()  # so zero-byte objects need no request
        have = os.path.getsize(part)
        if have > size:  # stale partial from a changed upstream file
            os.remove(part)
            have = 0
        if have < size:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with http_get(url, headers) as r:
                # A server that ignores Range sends the whole file (200)
                mode = "ab" if (have and r.status == 206) else "wb"
                with open(part, mode) as f:
                    for block in iter(lambda: r.read(CHUNK_BYTES), b""):
                        f.write(block)
        got = os.path.getsize(part)
        if got != size:
            raise ValueError(f"size {got} != expected {size}")

    if with_retries(attempt, os.path.basename(dest)):
        return "skipped"
    if md5 is not None:
        got = md5_of(part)
        if got != md5:
            os.remove(part)  # corrupt end to end; a resume would keep it corrupt
            raise ValueError(f"md5 {got} != expected {md5} for {dest}")
    try:
        os.replace(part, dest)
    except FileNotFoundError:
        # Concurrent array tasks share the parent groups' .zgroup files; if
        # another task renamed the same .part first, its copy is ours too.
        if not (os.path.exists(dest) and os.path.getsize(dest) == size):
            raise
        return "skipped"
    return "downloaded"


def run_pool(jobs, threads):
    """jobs: list of (url, dest, size, md5). Returns number of failures."""
    counts = {"skipped": 0, "downloaded": 0}
    failed = []
    nbytes = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futs = {pool.submit(download, *job): job for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            job = futs[fut]
            try:
                status = fut.result()
                counts[status] += 1
                if status == "downloaded":
                    nbytes += job[2]
            except Exception as e:  # keep going; report at the end
                failed.append(job[1])
                log(f"FAILED {job[1]}: {e}")
            if i % 500 == 0 or i == len(jobs):
                dt = max(time.time() - t0, 1e-9)
                log(f"{i}/{len(jobs)} done, {counts['downloaded']} new "
                    f"({nbytes / 1e9:.2f} GB, {nbytes / 1e6 / dt:.1f} MB/s), "
                    f"{counts['skipped']} skipped, {len(failed)} failed")
    for path in failed:
        log(f"failed: {path}")
    return len(failed)


# --- v2 ----------------------------------------------------------------------

def s3_list(prefix, delimiter=None):
    """All (key, size) under prefix; with a delimiter, only that level's keys."""
    out = []
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if delimiter:
            q["delimiter"] = delimiter
        if token:
            q["continuation-token"] = token
        url = f"{S3_BUCKET_URL}/?{urllib.parse.urlencode(q)}"
        body = with_retries(lambda: http_get(url).read().decode(), f"list {prefix}")
        for key, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", body):
            out.append((key, int(size)))
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", body)
        if not m:
            return out
        token = m.group(1)


def v2_jobs(product, year, out_root):
    store, array = V2_PRODUCTS[product]
    if array is None:
        prefixes = [f"{S3_ROOT}/{store}/"]
        meta_levels = []
    else:
        if year is None:
            raise SystemExit(f"--year is required for {product}")
        prefixes = [f"{S3_ROOT}/{store}/{year}/{array}/"]
        # group metadata above the array, so the local store opens as zarr
        meta_levels = [f"{S3_ROOT}/{store}/", f"{S3_ROOT}/{store}/{year}/"]

    objects = []
    for level in meta_levels:
        objects += s3_list(level, delimiter="/")
    for prefix in prefixes:
        objects += s3_list(prefix)
    if not any(k.endswith(".zarray") for k, _ in objects):
        raise SystemExit(f"no array found under {prefixes} (product/year not on S3?)")

    local_root = os.path.join(out_root, "sdoml", "v2")
    jobs = []
    for key, size in objects:
        rel = key[len(S3_ROOT) + 1:]
        url = f"{S3_BUCKET_URL}/{urllib.parse.quote(key)}"
        jobs.append((url, os.path.join(local_root, rel), size, None))
    return jobs


# --- v1 ----------------------------------------------------------------------

def v1_manifest(out_root):
    """
    {filename: {year, druid, size, md5}} over all nine PURLs, cached as
    <out>/sdoml/v1/manifest.json. Array tasks that start together may each
    build it; the write is atomic, so the last one wins harmlessly.
    """
    path = os.path.join(out_root, "sdoml", "v1", "manifest.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    manifest = {}
    for year, druid in V1_DRUIDS.items():
        url = PURL_JSON_URL.format(druid=druid)
        record = with_retries(lambda: json.loads(http_get(url).read()), f"PURL {druid}")
        for fileset in record["structural"]["contains"]:
            for f in fileset["structural"]["contains"]:
                md5 = next(d["digest"] for d in f["hasMessageDigests"] if d["type"] == "md5")
                manifest[f["filename"]] = {"year": year, "druid": druid,
                                           "size": f["size"], "md5": md5}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return manifest


def v1_job(product, index, out_root):
    manifest = v1_manifest(out_root)
    names = sorted(n for n in manifest if n.startswith(product + "_") or n.startswith(product + "."))
    if not names:
        raise SystemExit(f"no v1 files match {product!r}")
    log(f"{product}: {len(names)} files in v1")
    if index >= len(names):
        log(f"index {index} >= {len(names)}; nothing to do")
        return []
    name = names[index]
    meta = manifest[name]
    url = STACKS_URL.format(druid=meta["druid"], name=name)
    dest = os.path.join(out_root, "sdoml", "v1", product, name)
    return [(url, dest, meta["size"], meta["md5"])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", choices=["v1", "v2"])
    p.add_argument("--product", required=True,
                   help=f"v2: one of {', '.join(V2_PRODUCTS)}; v1: a Stanford filename prefix, e.g. AIA_4500")
    p.add_argument("--year", type=int, help="v2 only")
    p.add_argument("--index", type=int, help="v1 only: Nth file of the product")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    if args.source == "v2":
        if args.product not in V2_PRODUCTS:
            raise SystemExit(f"unknown v2 product {args.product!r}")
        if args.year is not None and args.year not in V2_YEARS:
            log(f"year {args.year} outside {V2_YEARS.start}-{V2_YEARS.stop - 1}; nothing to do")
            return 0
        jobs = v2_jobs(args.product, args.year, args.out)
        total = sum(j[2] for j in jobs)
        log(f"v2 {args.product} {args.year or ''}: {len(jobs)} objects, {total / 1e9:.2f} GB")
    else:
        if args.index is None:
            raise SystemExit("--index is required for v1")
        jobs = v1_job(args.product, args.index, args.out)
        for url, dest, size, _ in jobs:
            log(f"v1 {os.path.basename(dest)}: {size / 1e9:.2f} GB from {url}")

    n_failed = run_pool(jobs, args.threads) if jobs else 0
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
