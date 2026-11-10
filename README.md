This repository trains a multimodal teacher using ACE and available AIA/HMI/EVE observations, then distills an ACE only student. This model is trained to compete in the [benchlab solar wind speed forecasting competition](https://benchlab.live/home). 

Here are some of the AIA observations that the teacher model is trained on and the student learns how to create projections of during distillation:

<p align="center">
  <img src="figures/aia_channels_20130529_1200.png" alt="cond_diff_data" width="95%" />
</p>

Prepare normalized image inputs and patch geometry once on a CPU node:

```bash
sbatch solar_wind_pred/dataset/data_preprocessing.slurm
```

The script reads `/scratch/habjan.e/solar_data/cache/images` and writes a separate
`cache/preprocessed` directory in bounded chunks. It verifies random and
deterministic frame selections against the original loader before publishing
`manifest.json`. Existing raw caches stay intact; interrupted builds can be
rerun. A completed compatible cache is verified and reused.

Teacher training automatically uses the prepared cache once it is complete.
Normalization, source-file identities, geometry code, and patch size are checked
at load time; stale or incomplete caches raise an error. To rebuild an
incompatible cache, choose a new `--output-dir`, then pass that directory as
`prepared_images` to `SolarWindArchive`. Passing `prepared_images=None` selects
the original reference path. The model still supports both input formats.

To run the synthetic cache and model equivalence checks, from `solar_wind_pred`:

```bash
JAX_PLATFORMS=cpu python -m unittest dataset.test_data_preprocessing -v
```
