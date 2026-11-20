#!/usr/bin/env python3
"""
Download every ACE file NOAA SWPC publishes on sohoftp for one year, plus
(optionally) Caltech's ACE position history, onto scratch. Parsing is a
separate step.

    ace_download.py --year 2015
    ace_download.py --year 2026 --position

Sources:
  monthly/  YYYYMM_ace_{swepam,mag,epam,sis,loc}_1h.txt, 2000-08 onward.
            swepam_1h "Bulk Speed" is the competition's official target
            (TIMSE_implementation.pdf, section 2).
  daily/    YYYYMMDD_ace_{swepam,mag}_1m.txt and _{epam,sis}_5m.txt,
            2001-08-07 onward.
  position  izw1.caltech.edu ACE_GSE_position.txt: daily GSE position in km
            since 1997, the spacecraft-location source the TIMSE spec names.
            (monthly loc_1h is NOAA's *predicted* position, to 0.1 Re.)

Layout under <out>/ace/:
  monthly/YYYYMM_ace_<inst>_1h.txt
  daily/YYYY/YYYYMMDD_ace_<inst>_<cad>.txt
  position/ACE_GSE_position.txt

The current month's and day's files keep growing, and NOAA occasionally
reissues recent ones, so a file is only skipped once its period ended more
than SETTLE_DAYS ago; anything newer is fetched again. --refresh re-fetches
everything. Each file is written to .part, checked against the response's
Content-Length, and renamed into place.
"""

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

from sdoml_download import CHUNK_BYTES, DEFAULT_OUT, http_get, log, with_retries

SOHOFTP = "https://sohoftp.nascom.nasa.gov/sdb/goes/ace"
POSITION_URL = "https://izw1.caltech.edu/ACE/ASC/DATA/pos_att/ACE_GSE_position.txt"
SETTLE_DAYS = 2


def list_dir(kind, year):
    """Filenames in sohoftp's monthly/ or daily/ index that belong to year."""
    url = f"{SOHOFTP}/{kind}/"
    html = with_retries(lambda: http_get(url).read().decode(errors="replace"), f"index {kind}")
    names = set(re.findall(r'href="(\d{6,8}_ace_[a-z]+_\d+[mh]\.txt)"', html))
    return sorted(n for n in names if n.startswith(str(year)))


def period_end(name):
    """End of the month (YYYYMM_) or day (YYYYMMDD_) a file covers, UTC."""
    stamp = name.split("_")[0]
    if len(stamp) == 6:
        start = datetime.strptime(stamp, "%Y%m").replace(tzinfo=timezone.utc)
        return (start + timedelta(days=32)).replace(day=1)
    return datetime.strptime(stamp, "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(days=1)


def fetch(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"

    def attempt():
        with http_get(url) as r:
            expected = r.headers.get("Content-Length")
            with open(part, "wb") as f:
                for block in iter(lambda: r.read(CHUNK_BYTES), b""):
                    f.write(block)
        got = os.path.getsize(part)
        if expected is not None and got != int(expected):
            raise ValueError(f"size {got} != Content-Length {expected}")

    with_retries(attempt, os.path.basename(dest))
    os.replace(part, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--position", action="store_true", help="also fetch Caltech's ACE_GSE_position.txt")
    p.add_argument("--refresh", action="store_true", help="re-fetch files that are already present")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    root = os.path.join(args.out, "ace")
    now = datetime.now(timezone.utc)
    if args.year > now.year:
        log(f"year {args.year} is in the future; nothing to do")
        return 0

    jobs = []  # (url, dest)
    for kind in ("monthly", "daily"):
        names = list_dir(kind, args.year)
        log(f"{kind}: {len(names)} files for {args.year}")
        subdir = os.path.join(root, kind) if kind == "monthly" else os.path.join(root, kind, str(args.year))
        for name in names:
            dest = os.path.join(subdir, name)
            settled = period_end(name) + timedelta(days=SETTLE_DAYS) < now
            if os.path.exists(dest) and settled and not args.refresh:
                continue
            jobs.append((f"{SOHOFTP}/{kind}/{name}", dest))
    if args.position:
        jobs.append((POSITION_URL, os.path.join(root, "position", "ACE_GSE_position.txt")))
    log(f"{len(jobs)} files to fetch")

    failed = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futs = {pool.submit(fetch, url, dest): dest for url, dest in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
            except Exception as e:
                failed.append(futs[fut])
                log(f"FAILED {futs[fut]}: {e}")
            if i % 250 == 0 or i == len(jobs):
                log(f"{i}/{len(jobs)} done in {time.time() - t0:.0f}s, {len(failed)} failed")
    for path in failed:
        log(f"failed: {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
