"""Send the forecast in the platform-provided presigned multipart POST."""
import json
import os
from pathlib import Path
import sys
import time

import requests


def upload(path):
    destination = json.loads(os.environ["OUTPUT_POST"])
    with requests.Session() as session:
        for attempt in range(4):
            try:
                with path.open("rb") as forecast:
                    response = session.post(
                        destination["url"],
                        data=list(destination["fields"].items()),
                        files={"file": (path.name, forecast, "application/json")},
                        timeout=(10, 45),
                        allow_redirects=False,
                    )
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 3:
                    raise
            else:
                if 200 <= response.status_code < 300:
                    print("[upload] ok")
                    return
                if response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                    raise RuntimeError(f"Forecast upload rejected (HTTP {response.status_code})")
            time.sleep(2)


if __name__ == "__main__":
    upload(Path(sys.argv[1]))
