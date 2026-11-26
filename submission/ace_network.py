"""CPU inference for the trained native-cadence ACE RNN."""
from pathlib import Path

import msgpack
import numpy as np
from scipy.special import expit, softmax


def load_checkpoint(path: Path):
    def decode(code, payload):
        if code != 1:
            return msgpack.ExtType(code, payload)
        shape, dtype, data = msgpack.unpackb(payload, raw=False)
        return np.frombuffer(data, dtype=dtype).reshape(shape)

    checkpoint = msgpack.unpackb(path.read_bytes(), raw=False, ext_hook=decode)
    return checkpoint["metadata"], checkpoint["state"]["params"]


def dense(x, layer):
    return x @ layer["kernel"] + layer.get("bias", np.float32(0))


def layer_norm(x, layer):
    mean = x.mean(axis=-1, keepdims=True)
    variance = np.maximum((x * x).mean(axis=-1, keepdims=True) - mean * mean, 0)
    return (x - mean) / np.sqrt(variance + np.float32(1e-6)) * layer["scale"] + layer["bias"]


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.float32(np.sqrt(2 / np.pi)) * (x + 0.044715 * x**3)))


def clock_features(seconds):
    hours = np.asarray(seconds, dtype=np.float32) / 3600
    phase = np.float32(2 * np.pi) * hours / 24
    return np.stack((hours / (89 * 24), np.sin(phase), np.cos(phase)), axis=-1)


def coordinates(observer):
    lon, lat = np.deg2rad(observer[:, :2]).T
    return np.stack((np.sin(lon), np.cos(lon), lat, (observer[:, 2] - 1.5e8) / 1.5e7), axis=-1)


def encode_window(window, weights, heads, stride, bin_width):
    values, seen, ages, age_known, times, observer = window
    usable = seen.any(axis=-1)
    inputs = np.column_stack((
        values, seen, np.log1p(ages) / 12, age_known, clock_features(times),
        np.where(usable[:, None], coordinates(observer), 0),
    ))
    embedded = dense(gelu(dense(inputs, weights["embed_in"])), weights["embed_out"])
    rows_per_bin = bin_width // stride
    bins = len(times) // rows_per_bin
    centers = times[0] + (np.arange(bins, dtype=np.float32) + 0.5) * bin_width
    neighbors = (np.arange(bins)[:, None] * rows_per_bin - rows_per_bin // 2
                 + np.arange(2 * rows_per_bin + 1))
    in_bounds = (neighbors >= 0) & (neighbors < len(times))
    rows = neighbors.clip(0, len(times) - 1)
    distance = (times[rows] - centers[:, None]) / bin_width
    eligible = in_bounds & (np.abs(distance) <= 1)
    usable = eligible & usable[rows]
    coverage = (usable.sum(axis=-1, keepdims=True) /
                eligible.sum(axis=-1, keepdims=True)).astype(np.float32)
    query = dense(clock_features(centers), weights["query"]).reshape(bins, heads, -1)
    key = dense(embedded, weights["key"])[rows].reshape(*rows.shape, heads, -1)
    val = dense(embedded, weights["value"])[rows].reshape(key.shape)
    logits = np.einsum("bhd,bkhd->bhk", query, key) / np.float32(np.sqrt(query.shape[-1]))
    bias = dense(np.stack((distance, np.abs(distance)), axis=-1), weights["relative_time"])
    attention = np.where(usable[:, None], softmax(
        np.where(usable[:, None], logits + bias.swapaxes(1, 2), -1e30), axis=-1), 0)
    context = np.einsum("bhk,bkhd->bhd", attention, val).reshape(bins, -1)
    return dense(context, weights["readout"]), coverage, clock_features(centers)


def forecast(params, config, recent_five_minute, hourly, last_speed, observer):
    heads = config["heads"]
    five, cov_five, time = encode_window(recent_five_minute, params["recent_5m"], heads, 300, 3600)
    one, cov_one, _ = encode_window(hourly[0], params["recent_1h"], heads, 3600, 3600)
    fusion = params["recent_fusion"]
    recent = dense(np.column_stack((five, one, cov_five, cov_one, time)), fusion["slot_fusion"])
    padded = np.pad(layer_norm(recent, fusion["LayerNorm_0"]), ((1, 1), (0, 0)))
    neighbors = np.stack((padded[:-2], padded[1:-1], padded[2:]), axis=1)
    conv = np.einsum("btc,tcd->bd", neighbors, fusion["neighbors"]["kernel"])
    recent += dense(gelu(conv + fusion["neighbors"]["bias"]), fusion["correction"])

    memory = [recent]
    for index, window in enumerate(hourly[1:], start=1):
        tokens = encode_window(window, params[f"rotation_{index}"], heads, 3600, 21600)
        memory.append(dense(np.column_stack(tokens), params[f"rotation_context_{index}"]))
    memory = layer_norm(np.concatenate(memory), params["memory_norm"])
    keys = dense(memory, params["memory_key"]).reshape(len(memory), heads, -1)
    vals = dense(memory, params["memory_value"]).reshape(keys.shape)

    previous = np.float32((last_speed - 400) / 100 if last_speed is not None else 0)
    summary = np.concatenate((memory.mean(axis=0), [previous, last_speed is not None])).astype(np.float32)
    cell = np.tanh(dense(summary, params["initial_cell"]))
    hidden = np.tanh(dense(summary, params["initial_hidden"]))
    decoder = params["decoder"]
    lstm = decoder["lstm"]
    output = []
    times = 3600 * np.arange(1, config["horizon_hours"] + 1)
    for features in np.column_stack((clock_features(times), coordinates(observer))):
        query = dense(np.concatenate((hidden, [previous], features)), decoder["query"]).reshape(heads, -1)
        attention = softmax(np.einsum("hd,mhd->hm", query, keys) / np.float32(np.sqrt(query.shape[-1])), axis=-1)
        context = np.einsum("hm,mhd->hd", attention, vals).ravel()
        recurrent_input = np.concatenate((context, [previous], features))
        gates = {gate: dense(recurrent_input, lstm[f"i{gate}"]) + dense(hidden, lstm[f"h{gate}"])
                 for gate in "ifgo"}
        cell = expit(gates["f"]) * cell + expit(gates["i"]) * np.tanh(gates["g"])
        hidden = expit(gates["o"]) * np.tanh(cell)
        previous += dense(hidden, decoder["speed_increment"])[0]
        output.append(float(np.float32(400) + np.float32(100) * previous))
    return np.array(output)
