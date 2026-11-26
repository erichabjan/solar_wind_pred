"""Run one BenchLab ACE forecast and write the forecast JSON to stdout."""
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sys

import numpy as np

from ace_inputs import model_inputs
from ace_network import forecast, load_checkpoint


def main(timestamp):
    cycle = datetime.strptime(timestamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    if cycle.minute or cycle.second:
        raise ValueError("BenchLab inference must start on a UTC hour")
    path = Path(__file__).with_name("ace_rnn_timse_v4_submission.msgpack")
    metadata, params = load_checkpoint(path)
    inputs = model_inputs(int(cycle.timestamp()), metadata)
    speeds = forecast(params, metadata["model_cfg"], *inputs)
    if speeds.shape != (72,) or not np.isfinite(speeds).all():
        raise ValueError("ACE model did not produce 72 finite speeds")
    print(json.dumps({
        "t0": cycle.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "valid_from": (cycle + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_speed_kms": speeds.clip(0, 10000).tolist(),
    }, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
