"""Run with: JAX_PLATFORMS=cpu python -m unittest dataset.test_data_preprocessing."""
import json
from pathlib import Path
import tempfile
import unittest

import jax
import numpy as np

from dataset import data_loader as dl
from dataset.data_preprocessing import (PreparedImages, build_cache, compact_geometry,
                                        raw_indices, verify_cache)
from model.mmp_model import FrameEncoder, SolarWindConfig, SolarWindMMP


class PreparedImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='solar-preprocessing-test-')
        cls.root = Path(cls.tmp.name)
        cls.base = dl._unix('2015-01-01')
        rng = np.random.default_rng(9)
        for modality in dl.IMAGE_MODALITIES.values():
            for channel, product in enumerate(modality.channels):
                directory = cls.root / 'images' / product
                directory.mkdir(parents=True)
                for shard, first in enumerate((0, 5)):
                    n = 7
                    t = cls.base + np.arange(first, first + n) * dl.HOUR + channel * 20.
                    data = rng.normal(2., 10., (n, 64, 64)).astype(np.float32)
                    data[0, :2, :2] = np.nan
                    data[1] = np.nan
                    data[2, 0, 0] = np.inf
                    np.save(directory / f'{shard}.npy', data)
                    ok = np.ones(n, bool)
                    if channel:
                        ok[::3] = False
                    np.savez(directory / f'{shard}_meta.npz', t_unix=t, ok=ok,
                             crln=np.arange(n) + 10., crlt=np.linspace(-7., 7., n),
                             dsun_km=np.full(n, 1.496e8), crpix1=np.full(n, 256.5),
                             crpix2=np.full(n, 255.5), cdelt=np.full(n, 4.8),
                             r_sun_px=np.full(n, 203.))
        build_cache(cls.root, chunk_size=2, shard_size=3, verify_samples=3)
        cls.raw = raw_indices(cls.root)
        cls.prepared = PreparedImages(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_selection_padding_and_validity(self):
        verify_cache(self.raw, self.prepared, 4)
        # Include fully empty history and histories spanning prepared shard boundaries.
        for name in dl.IMAGE_MODALITIES:
            for t0 in (self.base - dl.DAY, self.base + 4 * dl.HOUR, self.base + dl.DAY):
                for seed in (None, 22):
                    a = dl.image_input(self.raw, name, t0, (9, 2, 2, 2),
                                      None if seed is None else np.random.default_rng(seed))
                    b = self.prepared.sample(name, t0, (9, 2, 2, 2),
                                             None if seed is None else np.random.default_rng(seed))
                    for key in ('images', 'pixel_valid', 'frame_valid', 'observer', 'time_days', 'cycle_phase'):
                        np.testing.assert_array_equal(a[key], b[key])
                    np.testing.assert_allclose(compact_geometry(a['xyz'], a['xy'], a['on_surface'], 8),
                                               b['token_geometry'], rtol=1e-6, atol=1e-6)

    def test_archive_auto_discovery(self):
        n = 32
        fields = {'pos_crln_unwrapped': np.arange(n, dtype=float),
                  'pos_crlt': np.zeros(n), 'pos_r_km': np.full(n, 1.496e8)}
        for cad, cadence in (('1m', 60), ('5m', 300), ('1h', 3600)):
            names = [k.split('/', 1)[1] for k in dl.NORM if k.startswith(f'ace_{cad}/')]
            fields.update({f'names_{cad}': np.array(names),
                           f'ace_{cad}': np.full((n, len(names)), 430., np.float32),
                           f'ace_{cad}_start': self.base, f'ace_{cad}_cadence': cadence})
        np.savez(self.root / 'ace.npz', **fields)
        eve_names = [k.split('/', 1)[1] for k in dl.NORM if k.startswith('eve/')][:2]
        np.savez(self.root / 'eve.npz', names=np.array(eve_names), start_unix=self.base,
                 cadence_s=60., values=np.ones((n, len(eve_names)), np.float32),
                 crln=np.zeros(n), crlt=np.zeros(n), dsun_km=np.full(n, 1.496e8))
        cached = dl.SolarWindArchive(str(self.root), in_memory_images=False)
        reference = dl.SolarWindArchive(str(self.root), prepared_images=None)
        self.assertIsInstance(cached.prepared_images, PreparedImages)
        self.assertFalse(hasattr(cached, 'stores'))  # Raw images are not loaded twice.
        self.assertIsNone(reference.prepared_images)
        cfg = dl.LoaderConfig(image_frames={k: (2, 1, 1, 1) for k in dl.IMAGE_MODALITIES})
        a = dl.make_sample(cached, self.base + 10 * dl.HOUR, cfg, None, True)
        b = dl.make_sample(reference, self.base + 10 * dl.HOUR, cfg, None, True)
        for name in dl.IMAGE_MODALITIES:
            np.testing.assert_array_equal(a['solar'][name]['images'], b['solar'][name]['images'])
        np.testing.assert_array_equal(a['solar_available'], b['solar_available'])

    def test_encoder_equivalence(self):
        encoder = FrameEncoder(SolarWindConfig(dim=16, heads=2))
        initialize = jax.jit(encoder.init)
        apply = jax.jit(encoder.apply)
        for name in dl.IMAGE_MODALITIES:
            t0 = self.base + 10 * dl.HOUR
            old = dl.collate([dl.image_input(self.raw, name, t0, (3, 1, 1, 1), None)])
            new = dl.collate([self.prepared.sample(name, t0, (3, 1, 1, 1), None)])
            params = initialize(jax.random.PRNGKey(0), old)
            a, b = apply(params, old), apply(params, new)
            for x, y in zip(a, b):
                np.testing.assert_allclose(x, y, rtol=2e-5, atol=2e-5)
            wrong = FrameEncoder(SolarWindConfig(dim=16, heads=2, image_token_pixels=16))
            with self.assertRaisesRegex(ValueError, 'image_token_pixels'):
                jax.eval_shape(lambda: wrong.init(jax.random.PRNGKey(0), new))

    def test_forecast_equivalence(self):
        t0 = self.base + 10 * dl.HOUR
        old_solar = {name: dl.collate([dl.image_input(self.raw, name, t0, (2, 1, 1, 1), None)])
                     for name in dl.IMAGE_MODALITIES}
        new_solar = {name: dl.collate([self.prepared.sample(name, t0, (2, 1, 1, 1), None)])
                     for name in dl.IMAGE_MODALITIES}

        def windows(features):
            return tuple({'values': np.full((1, 2, features), .2, np.float32),
                          'valid': np.ones((1, 2, features), bool),
                          'time_days': np.full((1, 2), -1. - 27. * i, np.float32),
                          'cycle_phase': np.full((1, 2), .5, np.float32),
                          'observer': np.broadcast_to(np.array([10., 0., 1.496e8], np.float32), (1, 2, 3))}
                         for i in range(4))

        old_solar['eve'] = new_solar['eve'] = windows(3)
        inputs = {'ace': {cad: windows(f) for cad, f in (('1m', 7), ('5m', 10), ('1h', 17))},
                  'issue': {'t0_cycle_phase': np.array([.5], np.float32),
                            'last_speed_z': np.array([0.], np.float32),
                            'last_speed_valid': np.array([True])},
                  'target_geometry': {'time_days': np.arange(1, 73, dtype=np.float32)[None] / 24.,
                                      'cycle_phase': np.full((1, 72), .5, np.float32),
                                      'observer': np.broadcast_to(np.array([10., 0., 1.496e8], np.float32), (1, 72, 3))}}
        model = SolarWindMMP(SolarWindConfig(dim=16, heads=2, sphere_nodes=24,
                             ace_latents=4, global_slots=2, ace_layers=1, sphere_layers=1, local_neighbors=4))
        keep = np.ones((1, 4), bool)
        variables = jax.jit(model.init)(jax.random.PRNGKey(0), **inputs, solar=old_solar, solar_keep=keep)
        predict = jax.jit(model.apply)
        old = predict(variables, **inputs, solar=old_solar, solar_keep=keep)
        new = predict(variables, **inputs, solar=new_solar, solar_keep=keep)
        np.testing.assert_allclose(old['speed_z'], new['speed_z'], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(old['alignment_loss'], new['alignment_loss'], rtol=2e-5, atol=2e-5)
        # Verify the cached path remains differentiable with training-time dropout.
        def loss(params):
            return model.apply({'params': params}, **inputs, solar=new_solar, solar_keep=keep,
                               deterministic=False, rngs={'dropout': jax.random.PRNGKey(1)})['speed_z'].mean()
        grads = jax.eval_shape(jax.grad(loss), variables['params'])
        self.assertEqual(jax.tree_util.tree_structure(grads), jax.tree_util.tree_structure(variables['params']))

    def test_manifest_validation(self):
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            PreparedImages(self.root, patch_size=16)
        mean, std = dl.NORM['AIA_171']
        try:
            dl.NORM['AIA_171'] = (mean + .1, std)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                PreparedImages(self.root)
        finally:
            dl.NORM['AIA_171'] = (mean, std)
        manifest_path = self.root / 'preprocessed' / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['modalities']['aia']['count'] += 1
        with self.assertRaisesRegex(ValueError, 'metadata'):
            PreparedImages(self.root, manifest=manifest)
        incomplete = self.root / 'incomplete'
        incomplete.mkdir()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            PreparedImages(self.root, incomplete)
        source = self.root / 'images' / 'AIA_171' / '0.npy'
        stat = source.stat()
        import os
        try:
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                PreparedImages(self.root)
        finally:
            os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    def test_ram_and_existing_cache(self):
        ram = PreparedImages(self.root, in_memory=True, workers=2)
        for name in dl.IMAGE_MODALITIES:
            a = ram.sample(name, self.base + dl.DAY, (4, 1, 1, 1), None)
            b = self.prepared.sample(name, self.base + dl.DAY, (4, 1, 1, 1), None)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        build_cache(self.root, verify_samples=1)


if __name__ == '__main__':
    unittest.main()
