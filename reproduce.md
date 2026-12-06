# Reproducing the paper

Map from the tables and figures of the paper to the configurations and commands that produce the
underlying numbers. Commands run from `parameter_inference/`; the runbooks in `docs/experiments/`
give them in full. Every training run writes `experiments/<experiment_name>/` with `best.pth`,
`training_log.csv`, `scaler_targets.joblib`, `training_config.json` and
`test_results/{test_results.json, test_outputs_raw.npz, posterior_samples.npy, calibration_diagnostic/}`
(see `docs/pipeline.md`); the tables are computed from these files.
`parameter_inference/notebooks/paper_figures.ipynb` redraws Figs. 1–5, A1–A3 and A5 from these
outputs (input layout in `parameter_inference/notebooks/README.md`); Fig. 6, Fig. A4 and the
LaTeX tables were typeset with scripts that are not part of this repository.

## Models

All models share the architecture and optimiser settings of their config; the fine-tuning configs
read the encoder from `pretrained_weights/best_pretrained_weights.pth` (copy the pretraining output
there or edit `dataset.pretrained_model_path`).

| Name in the paper | Encoder | Config (`configurations/`) |
|---|---|---|
| Teacher | EMA-teacher pretraining (`pretrain_ema.json`) | `config_log_pretrained_ema.json` |
| Teacher, differential LR | same | `config_log_pretrained_ema_difflr.json` |
| Scratch (matched) | none | `config_log_nopretrain_N300k.json` |
| Standard (same-data) | masked prediction without EMA (`pretrain_mae.json`) | `config_log_pretrained_mae.json`, `_mae_difflr.json` |
| Contrastive (full / differential LR / frozen) | stage 2 (`pretrain_contrastive_config.json`) on top of the EMA encoder | `config_log_pretrained_contrastive.json`, `_contrastive_difflr.json`, `_contrastive_freeze.json` |
| Standard (SNR10 / SNR30) | fixed-SNR pretraining from an earlier version of the pipeline (not included) | `config_log_pretrained_snr10.json`, `_snr30.json` |

The full v3 training split has ≈200k events after the generator's duration cut; the `_N300k`
config names refer to the 300k generated draws. The reported frozen-encoder runs used code in which
`cls_token` stayed trainable; the current `freeze_encoder` also freezes it
(`config_log_pretrained_contrastive_truefreeze.json` is that variant; its test NLL differs by
0.007 nat).

## Main text

| Item | Content | Source |
|---|---|---|
| Table I | ten fine-tuned models on the full v3 test set: NLL, MAE, Δχeff, Δcal | `test_results.json` of the models above (Δcal = mean absolute deviation of the 50/68/90 % coverages from nominal; Δχeff from `calibration_diagnostic/`) |
| Table II | Teacher vs Scratch per parameter, with split-conformal widths | `test_results.json`; conformal widths from `python -m evaluation.conformal --run_dir experiments/<run>` (defaults: 10 % calibration, 20 random splits) |
| Fig. 1 | scaling-law diagnostics | `config_log_{pretrained_ema,nopretrain}_N{10k,30k,100k}.json` plus the two ≈200k runs above; subsets from `python -m data_tools.subsample_train_json` (`docs/pipeline.md`) |
| Table III | paired 100-injection benchmark: PP KS, 90 % coverage, JSD to nessai | `python -m evaluation.benchmark` per model (`docs/experiments/nessai.md`) |
| Fig. 2 | detection-probe AUC vs label budget | `python -m probes.detection_probe` (`docs/experiments/detection-probe.md`) |
| Fig. 3 | glitch classification, frozen probe vs fine-tuned | detection probe with `--task glitch_vs_chirp / glitch_present` on the glitched shards (`docs/experiments/glitch-robustness.md`) |
| Fig. 4 | waveform denoising on three test events | `python -m probes.denoise_probe` (`docs/experiments/denoising.md`) |
| Fig. 5 | cross-detector transfer NLL vs label budget, with seed replicas | `config_ligo_{transfer,scratch}_N{1k,5k,24k}.json` (`docs/experiments/transfer-learning.md`) |
| Fig. 6 | capability matrix of the pretraining strategies | outputs of all experiment families |
| Sec. VI | application to public GWOSC strain | `real_events/` (see below) |

## Appendix

| Item | Content | Source |
|---|---|---|
| Fig. A1 | per-model PP plots | `test_results/calibration_pp_plot.pdf` written by the trainer |
| Fig. A2 | validation NLL trajectories of the scaling runs | `training_log.csv` of the scaling runs |
| Fig. A3 | Teacher vs nessai corner plot | `python -m evaluation.nessai_comparison` (`comparison_seaborn_<idx>.pdf`) |
| Fig. A4 | fine-tuning curves by backbone and strategy | `training_log.csv` of the Table I runs |
| Fig. A5 | real-event marginal posteriors (GW150914, GW170814) | `real_events.run_events` (matched-filter alignment) and `real_events.raw_noalign` (GWOSC event-time alignment), drawn by `real_events.plot_contrastive_raw_nodist` |
| Table A1 | m1 KS statistic vs number of injections | m1 PP ranks of the benchmark (n = 100) and of the full test set (`posterior_samples.npy`) |
| Table A2, A3 | scaling runs: NLL, generalisation gap, convergence speed-up | `test_results.json` and `training_log.csv` of the Fig. 1 runs |
| Table A4, A5 | cross-detector transfer and its seed ablation | transfer runs and seed replicas (`docs/experiments/transfer-learning.md`, `cross-approximant.md`) |
| Table A6, A7 | cross-approximant reuse and evaluation matrix | `config_{seobnr,imrd,mixed}_*.json`, `config_seobnr_supinit_N24k.json` (via `data_tools.convert_supervised_to_pretrained`), `evaluation.zero_shot_eval` (`docs/experiments/cross-approximant.md`) |
| Table A8 | contrastive-backbone cross-transfer | seed replicas with the contrastive encoder |
| Table A9–A11 | glitch robustness (overall, per parameter, by placement and SNR) | `evaluation.zero_shot_eval` on the glitched test shards; augmented training with `config_glitchaug_*.json` (`docs/experiments/glitch-robustness.md`) |
| Table A12 | glitch detection with pretrained representations | detection probe on the glitched shards |
| Table A13 | split-conformal 90 % widths | `python -m evaluation.conformal --run_dir experiments/<run>` for each model |
| Table A14, A15 | relative posterior-mean errors (overall and binned) | `test_outputs_raw.npz` of the Table I runs |

## Data

`parameter_inference/data_configs/README.md` lists the exact commands and seeds of the three
datasets (ET-B v3 300k, aLIGO 30k, SEOBNRv4 36k); the glitched shards are built with
`python -m data_tools.inject_glitches` (`docs/experiments/glitch-robustness.md`). For Sec. VI,
the GWOSC strain and the GWTC-2.1 posterior samples are downloaded on first use by
`real_events/fetch.py` into `$REAL_EVENTS_DIR/cache/`; the models are read from `$REAL_EVENTS_DIR/checkpoints/<run>/`
(`best.pth`, `training_config.json`, `scaler_targets.joblib`). The model of Fig. A5 is the
aLIGO transfer run with the contrastive encoder at the 24k budget, seed 271.

## Trained weights

The encoders and fine-tuned models are on Google Drive (`README.md`, section "Trained weights"):
the Table I models in `et_main/`, the Fig. 1 subsets in `et_scaling/`, the transfer, cross-approximant
and glitch-augmentation runs and the Fig. 4 denoisers in folders of the same names, and the four Sec. VI models in
`aligo_transfer/` (`LIGO_*_N24k_seed271`) and `et_main/` (`IPhenom_300k_dataset_pretrained_EMA_log`).
The released Teacher is the epoch-68 checkpoint; the Teacher values of Tables I and II come from an
earlier checkpoint of the same run whose weights were not kept (see the note in `README.md`).

## Environment

`parameter_inference/requirements-lock.txt` is the frozen environment of the reported runs
(Python 3.11.11, PyTorch 2.10.0+cu128, nflows 0.14, nessai 0.15.2, PyCBC 2.10.0); see `README.md`.

---

*Written by Claude Code.*
