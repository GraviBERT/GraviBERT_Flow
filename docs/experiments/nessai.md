# nessai reference posteriors

This experiment compares GraviBERTFlow posteriors with nested-sampling posteriors from nessai on the same test injections. `evaluation/nessai_comparison.py` runs both methods on a list of test indices and writes overlaid corner plots and Jensen-Shannon divergences (JSD). `evaluation/benchmark.py` runs the flow on N random test injections, computes calibration, accuracy and sharpness metrics, and optionally runs nessai on the same injections.

All commands run from `parameter_inference/`.

## What it does

- Data: test events from a JSON split index or an HDF5 file. The flow receives `noisy_signal_hp * 1e21` and nessai the raw `noisy_signal_hp`, so both see the same strain. `nessai_comparison.py` takes explicit `--sample_indices`. `benchmark.py` draws `--num_injections` indices without replacement with `numpy.random.default_rng(--seed)` and sorts them.
- Flow: `best.pth` is built from the run's training config (`--config`). Posterior samples (5000 by default) are mapped back to physical units with the run's target scaler.
- Likelihood: `log L = |<d|h>| - <h|h>/2` with the PSD-weighted inner product, where `|<d|h>|` is the peak of PyCBC `matched_filter` times the template norm. It is therefore maximised over coalescence time and phase. Templates are frequency-domain `hp` from `--approximant IMRPhenomD` at 4096 Hz from `--f_lower 10` Hz, without detector antenna pattern (as in the training data). The PSD is the square of the two-column ASD file given as `--et_psd_file`, interpolated log-log onto Δf = 1/duration (0.25 Hz for 4 s windows).
- Sampled parameters and priors: `mass_1` U[5, 100] M☉ (`--mass1_min`, `--mass1_max`), `mass_2` U[5, m1], `spin_1z` and `spin_2z` U[-0.4, 0.4], `luminosity_distance` uniform in [50, 1e5] Mpc (`--distance_min`, `--distance_max`). With inclination sampling on, ι is sampled with p(ι) = sin(ι)/2 on [0, π] (6D); otherwise ι is fixed to the injected value (5D). Polarization and sky position do not enter.
- nessai settings: `--nlive`, `--stopping 0.1` (dlogZ), `--n_pool` worker processes, `--cooldown 50`, proposal flow `--flow_n_neurons 32` x `--flow_n_layers 4`, `--seed 42`.
- Comparison: nessai samples are projected to (m1, m2, chi_eff, dL) with chi_eff = (m1 s1z + m2 s2z) / (m1 + m2), dropping ι. JSD is computed per parameter and for the six 2D pairs from 50-bin histograms on a shared range, as the squared SciPy `jensenshannon` distance in nats (range [0, ln 2]).
- `benchmark.py` adds per injection: posterior-mean absolute error, CRPS, z-score, coverage at 50/68/90 %, posterior std, 90 % interval width, PP rank, and the joint credible level of the truth from flow log-probabilities. With nessai it adds JSD, posterior-mean offset, Wasserstein-1 distance, log evidence and speedup.

The two modules have different defaults. The settings used for the reported runs, as flags:

| setting | `nessai_comparison` default | `benchmark` default | reported runs |
|---|---|---|---|
| test events | `--sample_indices 9775 11430 5045` | `--num_injections 100 --seed 42` | ET: `--sample_indices 9775 11430 5045 500 15000 22000 24940`, aLIGO: `--sample_indices 0 1 2 3 4 5 6`, benchmark: default |
| live points | `--nlive 500` | `--nlive 1000` | `--nlive 1000` |
| worker processes | `--n_pool 1` | `--n_pool 8` | `--n_pool 8` |
| inclination | fixed (`--sample_inclination` samples it) | sampled (`--no_sample_inclination` fixes it) | sampled |
| flow samples | `--num_flow_samples 5000` | `--num_posterior_samples 5000` | default |
| device | `--device cuda` (CPU if no GPU) | `--device cuda` (CPU if no GPU) | `--device cpu` |
| output | `--output_dir nessai_comparison_results_v3` | `--output_dir benchmark_results` | one directory per run |

## Files

- `evaluation/nessai_comparison.py`: self-contained (inlines the model and scaler classes); needs `nessai`, `pycbc`, `nflows` and `corner`, plus `seaborn` for the second plot style (skipped if missing).
- `evaluation/benchmark.py`: imports `evaluation.pp_plot` and `evaluation.nessai_comparison`, so the nessai stack is needed even with `--skip_nessai`. `evaluation/aggregate_results.py` combines runs.
- `ETB_PSD.txt` (ET) and `aLIGO_PSD.txt` (aLIGO): ASD files for `--et_psd_file`.
- Configs: `configurations/config_log_pretrained_*.json` and `config_log_nopretrain_N300k.json` (ET runs), `configurations/config_ligo_{transfer,scratch}_N24k.json` (aLIGO runs). `python main.py --config <config>` writes the run to `experiments/<slug>/`, where `<slug>` is the config's `experiment_name` with `", "` and `" "` replaced by `_`.

## How to run

On a cluster, the commands below can be wrapped in the job templates `examples/pbs/{generate_data,pretrain,finetune,evaluate}.sh`.

1. Smoke test (CPU). Needs a trained run directory with `best.pth` and a test index whose shards are reachable:
   ```bash
   pip install nessai pycbc corner seaborn nflows
   R=experiments/<run>; T=data/splits_et_dataset_v3_300k/test.json; C=configurations/<config>.json
   python -m evaluation.nessai_comparison --model_path $R/best.pth --data_path $T --config $C \
       --et_psd_file ETB_PSD.txt --sample_indices 0 --nlive 50 --device cpu --output_dir /tmp/nessai_smoke
   python -m evaluation.benchmark --model_path $R/best.pth --data_path $T --config $C \
       --et_psd_file ETB_PSD.txt --num_injections 5 --num_posterior_samples 100 --skip_nessai \
       --device cpu --output_dir /tmp/benchmark_smoke
   ```
2. Comparison on chosen test indices. Always pass a run's `best.pth` together with the config that trained it; `slug` derives the run directory from the config:
   ```bash
   slug() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['experiment_name'].replace(', ','_').replace(' ','_'))" "$1"; }
   C=configurations/config_log_pretrained_ema.json; R="experiments/$(slug $C)"   # experiments/IPhenom_300k_dataset_pretrained_EMA_log
   N=(--sample_inclination --nlive 1000 --n_pool 8 --device cpu)
   python -m evaluation.nessai_comparison --model_path "$R/best.pth" --config $C "${N[@]}" \
       --data_path data/splits_et_dataset_v3_300k/test.json --et_psd_file ETB_PSD.txt \
       --sample_indices 9775 11430 5045 500 15000 22000 24940 --output_dir nessai_ema_log
   python -m evaluation.nessai_comparison --model_path experiments/LIGO_transfer_EMA_N24k/best.pth \
       --config configurations/config_ligo_transfer_N24k.json "${N[@]}" \
       --data_path data/splits_ligo_dataset_v3_30k/test.json --et_psd_file aLIGO_PSD.txt \
       --sample_indices 0 1 2 3 4 5 6 --output_dir nessai_ligo_transfer
   ```
   The aLIGO scratch baseline uses `experiments/LIGO_scratch_N24k/best.pth` with `configurations/config_ligo_scratch_N24k.json`. For the 5D variant (ι fixed to the injected value) drop `--sample_inclination`; 5D runs used `--nlive 500`, the module default.
3. Benchmark on 100 random injections, with or without nessai. The `benchmark` defaults are the reported settings:
   ```bash
   B=(--model_path "$R/best.pth" --config $C --data_path data/splits_et_dataset_v3_300k/test.json --et_psd_file ETB_PSD.txt --device cpu)
   python -m evaluation.benchmark "${B[@]}" --output_dir benchmark_results_ema_log            # flow + nessai
   python -m evaluation.benchmark "${B[@]}" --skip_nessai --output_dir benchmark_pp_ema_log   # flow only
   ```
   Repeat with `C` set to each of `configurations/config_log_pretrained_{ema_difflr,mae,mae_difflr,contrastive,contrastive_difflr,contrastive_freeze,snr10}.json` and `config_log_nopretrain_N300k.json`, recomputing `R` with `slug`. The no-pretraining slug contains `(N=300000)`, so keep `"$R/best.pth"` quoted. Toggles: `--no_sample_inclination` (5D), `--plot_corners` (per-injection corner plots), `--no_keep_npy` (no per-injection `.npy` files).
4. Combine runs into one table. The manifest lists runs as `{"name", "test_results", "pp_summary", "nessai_summary"}` plus a top-level `target_params`; missing files leave blank cells:
   ```bash
   python -m evaluation.aggregate_results --manifest <manifest.json> --output_dir <report_dir>
   ```

## Outputs

Each tool writes to its `--output_dir`.

- `nessai_comparison.py`: `flow_posterior_<idx>.npy` (flow samples, physical units, columns m1, m2, chi_eff, dL), `nessai_posterior_<idx>.npy` (m1, m2, s1z, s2z, dL and ι in 6D), `nessai_sample_<idx>/` (nessai run directory), `comparison_corner_<idx>.{png,pdf}` (corner.py) and `comparison_seaborn_<idx>.{png,pdf}`, and `summary_metrics.json` with, per injection, SNR, true values, flow and nessai wall times, speedup, log evidence and its error, sample counts, and JSD per parameter, mean and 2D pairs.
- `benchmark.py`: `benchmark_summary.json`, `benchmark_report.md`, `per_injection.csv`, `pp_summary.json` and `summary_metrics.json` (same schemas as `pp_plot.py` and `nessai_comparison.py`, read by `aggregate_results.py`), `pp_plot_data.npz`, `pp_{per_parameter,combined,joint_hpd}.{pdf,png}`, `residual_histograms.{pdf,png}`, `jsd_distribution.{pdf,png}` (with nessai), per-injection `flow_posterior_<idx>.npy` and `nessai_posterior_<idx>.npy` (unless `--no_keep_npy`), `nessai_sample_<idx>/`, `comparison_corner_<idx>.{png,pdf}` with `--plot_corners`, and `benchmark_config.json` (arguments and git SHA).
- `aggregate_results.py`: `aggregate.csv` and `aggregate.md`.

## Notes

- The comparison is a consistency check, not a demonstration that the flow reproduces the sampler, because the two posteriors rest on different models of the data. The training set has no distance prior: each waveform is rescaled to a target SNR drawn from U[5, 35], while nessai uses a flat distance prior. The generator also skips waveforms longer than 64 s (`max_natural_duration_s`), which removes the lowest masses from the training set but not from the nessai prior. In 5D mode nessai additionally knows the true inclination.

---

*Written by Claude Code.*
