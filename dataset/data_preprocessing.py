#!/usr/bin/env python3
"""Prepare normalized image slots and compact geometry for teacher training.

Reads <cache-root>/images without modifying it; writes <cache-root>/preprocessed.
Build on a CPU node, then run training normally: SolarWindArchive discovers the
completed cache automatically. An interrupted build can be rerun. A completed
incompatible cache is rejected; use a new --output-dir when rebuilding it.

The cache stores float32 normalized pixels, boolean validity, and the exact
8x8-patch reductions used by FrameEncoder (xyz, xy, on-surface fraction).
No learned features or issue-relative timestamps are cached.
"""
import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import data_loader as dl

FORMAT_VERSION = 1
ARRAY_NAMES = ('images', 'pixel_valid', 'token_geometry')


def compact_geometry(xyz, xy, on_surface, patch_size):
    """Match FrameEncoder's patch ordering and reductions, in float32."""
    n, height, width = on_surface.shape
    if height % patch_size or width % patch_size:
        raise ValueError('patch_size must divide the image dimensions')
    g, h = height // patch_size, width // patch_size

    def blocks(a):
        a = a.reshape(n, g, patch_size, h, patch_size, *a.shape[3:])
        return np.moveaxis(a, 3, 2).reshape(n, g * h, patch_size ** 2, *a.shape[5:])

    on = blocks(on_surface.astype(np.float32))
    surface = (blocks(xyz) * on[..., None]).sum(2)
    surface /= np.maximum(np.linalg.norm(surface, axis=-1, keepdims=True), 1e-6)
    return np.concatenate((surface, blocks(xy).mean(2), on.mean(2)[..., None]), -1).astype(np.float32)


def prepare_frames(stores, slots, modality, indices, patch_size):
    """Normalize channels using the slot's reference geometry, including HMI masks."""
    indices = np.asarray(indices)
    n, channels = len(indices), len(modality.channels)
    geo = dl.pixel_geometry(*(slots.geometry[k][indices] for k in dl._GEOMETRY_KEYS))
    images = np.zeros((n, dl.OUT_PIX, dl.OUT_PIX, channels), np.float32)
    valid = np.zeros(images.shape, bool)
    disk = geo['disk_fraction'] >= dl.HMI_MIN_DISK_FRACTION
    for ch, (product, store) in enumerate(zip(modality.channels, stores)):
        src = slots.channel_index[indices, ch]
        rows = np.flatnonzero(src >= 0)
        if not len(rows):
            continue
        z = dl.zscore(product, store.read(src[rows]))
        ok = np.isfinite(z)
        if modality.disk_only:
            ok &= disk[rows]
        images[rows, ..., ch] = np.where(ok, z, 0.)
        valid[rows, ..., ch] = ok
    geometry = compact_geometry(geo['xyz'], geo['xy'], geo['on_surface'], patch_size)
    return {'images': images, 'pixel_valid': valid, 'token_geometry': geometry}


def cache_signature(cache_root, patch_size):
    """Fingerprint source identities, normalization, slot rules and geometry code."""
    cache_root = Path(cache_root)
    sources = []
    products = sorted(p for mod in dl.IMAGE_MODALITIES.values() for p in mod.channels)
    for product in products:
        for meta in dl.shard_metas(str(cache_root), product):
            for path in (Path(meta), Path(meta.replace('_meta.npz', '.npy'))):
                stat = path.stat()
                sources.append([str(path.relative_to(cache_root)), stat.st_size, stat.st_mtime_ns])
    functions = (dl.transform, dl.zscore, dl.pixel_geometry, dl._disk_fraction.__wrapped__,
                 dl.ImageStore, dl.SlotIndex, compact_geometry, prepare_frames)
    return {'format_version': FORMAT_VERSION, 'patch_size': patch_size,
            'normalization': {p: list(dl.NORM[p]) for p in products},
            'modalities': {k: asdict(v) for k, v in dl.IMAGE_MODALITIES.items()},
            'geometry_constants': {'out_pix': dl.OUT_PIX, 'factor': dl.FACTOR,
                'rsun_km': dl.RSUN_KM, 'arcsec': dl.ARCSEC,
                'hmi_min_disk_fraction': dl.HMI_MIN_DISK_FRACTION},
            'implementation_sha256': hashlib.sha256(''.join(inspect.getsource(f) for f in functions).encode()).hexdigest(),
            'sources': sources}


def canonical(value):
    # Convert tuples to lists as JSON does before comparing persisted signatures.
    return json.loads(json.dumps(value, sort_keys=True))


def raw_indices(cache_root):
    """Only map raw images; do not initialize ACE/EVE or copy the image archive."""
    products = [p for mod in dl.IMAGE_MODALITIES.values() for p in mod.channels]
    paths = [f.replace('_meta.npz', '.npy') for p in products for f in dl.shard_metas(str(cache_root), p)]
    loaded = dl.load_image_shards(paths, False, 1)
    stores, slots = {}, {}
    for name, mod in dl.IMAGE_MODALITIES.items():
        stores[name] = [dl.ImageStore(str(cache_root), p, loaded) for p in mod.channels]
        slots[name] = dl.SlotIndex(stores[name], mod.slot_minutes)
    return SimpleNamespace(stores=stores, slots=slots, prepared_images=None)


class PreparedImages:
    """Read prepared slots from RAM or memory maps, retaining random frame sampling."""

    def __init__(self, cache_root, directory=None, *, in_memory=False, workers=16,
                 patch_size=8, manifest=None):
        self.directory = Path(directory) if directory is not None else Path(cache_root) / 'preprocessed'
        if manifest is None:
            path = self.directory / 'manifest.json'
            if not path.is_file():
                raise ValueError(f'Incomplete prepared image cache: {self.directory}; rerun data_preprocessing.py')
            manifest = json.loads(path.read_text())
        if manifest['signature'] != canonical(cache_signature(cache_root, patch_size)):
            raise ValueError('Prepared image cache is incompatible with source images, normalization, or geometry; build a new cache')
        self.patch_size = patch_size
        paths = [str(self.directory / shard['files'][key])
                 for mod in manifest['modalities'].values() for shard in mod['shards'] for key in ARRAY_NAMES]
        loaded = dl.load_image_shards(paths, in_memory, workers)
        self.modalities = {}
        for name, mod in manifest['modalities'].items():
            with np.load(self.directory / mod['metadata']) as meta:
                t, observer = meta['t'].copy(), meta['observer'].copy()
            if len(t) != mod['count'] or observer.shape != (len(t), 3) or np.any(np.diff(t) < 0):
                raise ValueError(f'Invalid prepared metadata for {name}')
            shards, ends, total = [], [], 0
            channels = len(dl.IMAGE_MODALITIES[name].channels)
            for shard in mod['shards']:
                arrays = {key: loaded[str(self.directory / shard['files'][key])] for key in ARRAY_NAMES}
                n = shard['count']
                expected = {'images': ((n, 64, 64, channels), np.dtype('float32')),
                            'pixel_valid': ((n, 64, 64, channels), np.dtype('bool')),
                            'token_geometry': ((n, (64 // patch_size) ** 2, 6), np.dtype('float32'))}
                for key, (shape, dtype) in expected.items():
                    if arrays[key].shape != shape or arrays[key].dtype != dtype:
                        raise ValueError(f'Invalid prepared array {name}/{key}')
                total += n
                ends.append(total)
                shards.append(arrays)
            if total != len(t):
                raise ValueError(f'Incomplete prepared shards for {name}')
            self.modalities[name] = {'t': t, 'observer': observer, 'shards': shards, 'ends': np.asarray(ends)}
        if set(self.modalities) != set(dl.IMAGE_MODALITIES):
            raise ValueError('Prepared cache is missing an image modality')
        print(f'using prepared images and patch geometry from {self.directory}', flush=True)

    def sample(self, name, t0, budgets, rng):
        mod = self.modalities[name]
        pick = dl._choose_frames(mod['t'], t0, budgets, rng)
        have = pick >= 0
        rows, src = np.flatnonzero(have), pick[have]
        channels = len(dl.IMAGE_MODALITIES[name].channels)
        n = len(pick)
        out = {'images': np.zeros((n, 64, 64, channels), np.float32),
               'pixel_valid': np.zeros((n, 64, 64, channels), bool),
               'token_geometry': np.zeros((n, (64 // self.patch_size) ** 2, 6), np.float32)}
        shard_ids = np.searchsorted(mod['ends'], src, side='right')
        for shard_id in np.unique(shard_ids):
            mask = shard_ids == shard_id
            start = 0 if shard_id == 0 else mod['ends'][shard_id - 1]
            local = src[mask] - start
            for key in ARRAY_NAMES:
                out[key][rows[mask]] = mod['shards'][shard_id][key][local]
        times = np.full(n, t0)
        times[have] = mod['t'][src]
        observer = np.zeros((n, 3), np.float32)
        observer[have] = mod['observer'][src]
        out.update(time_days=((times - t0) / dl.DAY).astype(np.float32),
                   cycle_phase=dl.cycle_phase(times), observer=observer,
                   window=np.repeat(np.arange(len(budgets), dtype=np.int8), budgets),
                   frame_valid=have & out['pixel_valid'].any(axis=(1, 2, 3)))
        return out


def verify_cache(raw, prepared, samples):
    """Compare both frame selection modes and missing/padded slots to the raw loader."""
    for name, slots in raw.slots.items():
        if not len(slots.t):
            raise ValueError(f'No source slots for {name}')
        indices = np.linspace(0, len(slots.t) - 1, samples, dtype=int)
        for i in indices:
            t0 = slots.t[i] + 60.
            for seed in (None, 123):
                ref = dl.image_input(raw, name, t0, (2, 1, 1, 1), None if seed is None else np.random.default_rng(seed))
                got = prepared.sample(name, t0, (2, 1, 1, 1), None if seed is None else np.random.default_rng(seed))
                for key in ('images', 'pixel_valid', 'time_days', 'cycle_phase', 'observer', 'window', 'frame_valid'):
                    np.testing.assert_array_equal(got[key], ref[key], err_msg=f'{name}/{key}')
                geometry = compact_geometry(ref['xyz'], ref['xy'], ref['on_surface'], prepared.patch_size)
                np.testing.assert_allclose(got['token_geometry'], geometry, rtol=1e-6, atol=1e-6)
        print(f'verified {name}: {samples} issue times, random and deterministic selection', flush=True)


def build_cache(cache_root, output_dir=None, *, patch_size=8, chunk_size=128,
                shard_size=8192, verify_samples=8):
    if patch_size < 1 or 64 % patch_size or min(chunk_size, shard_size, verify_samples) < 1:
        raise ValueError('Require patch size dividing 64 and positive chunk/shard/verification sizes')
    cache_root = Path(cache_root)
    output = Path(output_dir) if output_dir else cache_root / 'preprocessed'
    # Never overwrite the source tree or an unrelated directory.
    if output.resolve() == cache_root.resolve() or output.resolve() == (cache_root / 'images').resolve():
        raise ValueError('Output must be a separate prepared-cache directory')
    signature = canonical(cache_signature(cache_root, patch_size))
    if (output / 'manifest.json').exists():
        prepared = PreparedImages(cache_root, output, patch_size=patch_size)
        verify_cache(raw_indices(cache_root), prepared, verify_samples)
        print('Existing compatible cache verified; nothing to rebuild', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    raw = raw_indices(cache_root)
    manifest = {'signature': signature, 'modalities': {}}
    start = time.monotonic()
    for name, modality in dl.IMAGE_MODALITIES.items():
        slots, stores = raw.slots[name], raw.stores[name]
        n, channels = len(slots.t), len(modality.channels)
        if not n:
            raise ValueError(f'No usable source slots for {name}')
        directory = output / name
        directory.mkdir(exist_ok=True)
        records = []
        for first in range(0, n, shard_size):
            end = min(first + shard_size, n)
            count = end - first
            shapes = {'images': ((count, 64, 64, channels), np.float32),
                      'pixel_valid': ((count, 64, 64, channels), bool),
                      'token_geometry': ((count, (64 // patch_size) ** 2, 6), np.float32)}
            filenames = {k: f'{name}/{first:08d}_{k}.npy' for k in ARRAY_NAMES}
            temporary = {k: output / (filenames[k] + '.tmp.npy') for k in ARRAY_NAMES}
            arrays = {k: np.lib.format.open_memmap(temporary[k], mode='w+', dtype=dtype, shape=shape)
                      for k, (shape, dtype) in shapes.items()}
            for lo in range(first, end, chunk_size):
                hi = min(lo + chunk_size, end)
                values = prepare_frames(stores, slots, modality, np.arange(lo, hi), patch_size)
                for key in ARRAY_NAMES:
                    arrays[key][lo - first:hi - first] = values[key]
            for key in ARRAY_NAMES:
                arrays[key].flush()
            arrays.clear()
            for key in ARRAY_NAMES:
                os.replace(temporary[key], output / filenames[key])
            records.append({'count': count, 'files': filenames})
            print(f'{name}: {end:,}/{n:,} slots, {time.monotonic() - start:.0f}s elapsed', flush=True)
        metadata = f'{name}/metadata.npz'
        observer = np.stack([slots.geometry[k] for k in ('crln', 'crlt', 'dsun_km')], -1).astype(np.float32)
        np.savez(output / (metadata + '.tmp.npz'), t=slots.t, observer=observer)
        os.replace(output / (metadata + '.tmp.npz'), output / metadata)
        manifest['modalities'][name] = {'count': n, 'metadata': metadata, 'shards': records}
    # Do not publish a cache if the source files changed during the build.
    if canonical(cache_signature(cache_root, patch_size)) != signature:
        raise ValueError('Source cache changed during preprocessing; rerun after source generation finishes')
    prepared = PreparedImages(cache_root, output, patch_size=patch_size, manifest=manifest)
    verify_cache(raw, prepared, verify_samples)
    temporary = output / 'manifest.json.tmp'
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    os.replace(temporary, output / 'manifest.json')
    size = sum(p.stat().st_size for p in output.rglob('*.npy'))
    print(f'Published {output}: {size / 1e9:.2f} GB, {time.monotonic() - start:.0f}s elapsed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root', default=dl.CACHE_ROOT)
    parser.add_argument('--output-dir', help='Default: <cache-root>/preprocessed')
    parser.add_argument('--patch-size', type=int, default=8)
    parser.add_argument('--chunk-size', type=int, default=128)
    parser.add_argument('--shard-size', type=int, default=8192)
    parser.add_argument('--verify-samples', type=int, default=8)
    args = parser.parse_args()
    build_cache(args.cache_root, args.output_dir, patch_size=args.patch_size,
                chunk_size=args.chunk_size, shard_size=args.shard_size,
                verify_samples=args.verify_samples)


if __name__ == '__main__':
    main()
