# Paper figures notebook

`paper_figures.ipynb` redraws the data figures of the paper (Figs. 1–5, A1–A3, A5) from the
outputs of the runs, and shows the derived tables next to them. Every number a figure shows is
computed from a run output; the two modules hold only loaders, plotting code and display
settings.

| File | Content |
|---|---|
| `paper_figures.ipynb` | one section per figure: load, show the derived table, plot, save to `figures/` (PDF + PNG) |
| `paper_data.py` | loaders and derived quantities (scaling summary, convergence speed-up, P-P coverage, detection AUCs, real-event medians, ...); the registries at the top map each figure role to a run folder |
| `paper_plots.py` | one function per figure; colours, labels, line styles, sizes and titles are keyword arguments, global style via `set_theme()` |

Run it from this folder with the project environment plus Jupyter (`pip install jupyterlab`,
then `jupyter lab paper_figures.ipynb`). The figures need `numpy`, `pandas`, `scipy` and
`matplotlib` only.

## Input data

The notebook reads `./data/`, which is not part of the repository; the run outputs will be
released separately. To use your own runs, copy their outputs into the
same layout:

| Folder | Content | Produced by |
|---|---|---|
| `scaling/<arm>_<size>/` | `training_log.csv`, `output*.log`, `training_config.json`, `test_results.json`, `calibration_diagnostic.json` | `main.py` (scaling configs and the two full-pool runs) |
| `calibration/<model>_quantile_cache.npz` | posterior ranks and quantiles per test event | `python -m evaluation.conformal --run_dir <run>` (`test_results/conformal/quantile_cache.npz`) |
| `detection/`, `glitch_classification/` | `detection_<label>_<task>_<mode>.json` | `python -m probes.detection_probe` |
| `denoising/` | `den_<label>_examples.npz` | `python -m probes.denoise_probe` |
| `transfer/<run>/` | `test_results.json`, `training_config.json` | `main.py` with the `config_ligo_*` configs and their seed replicas |
| `nessai/` | `flow_posterior_<idx>.npy`, `nessai_posterior_<idx>.npy`, `summary_metrics.json` | `python -m evaluation.nessai_comparison` |
| `real_events/` | per-window posterior samples, `events.json`, GWTC-2.1 reference samples | `real_events.run_events`, `real_events.raw_noalign`, `real_events.gwtc` |
| `split_sizes.json` | number of entries of each training index file | the split index files |

The exact run folder behind each figure role is listed in the registries at the top of
`paper_data.py` (`SCALING_RUNS`, `CALIBRATION_MODELS`, ...).

---

*Written by Claude Code.*
