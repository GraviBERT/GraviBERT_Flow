# Glitch robustness

This experiment measures how much GraviBERTFlow posteriors degrade when a sine-Gaussian glitch is added to the input window, and whether training on glitch-augmented data removes the degradation. `data_tools/inject_glitches.py` adds the glitch post hoc to existing v3 windows and copies signal and noise verbatim, so every glitched event has a clean twin with the same signal and noise realisation. Clean-trained models are evaluated zero-shot on glitched test sets, eight models are trained with augmentation, and the detection probe gets two glitch classification tasks.

## What it does

- Glitch: `g(t) = A exp(-(t-t0)^2 / (2 sigma_t^2)) cos(2 pi f0 (t-t0) + phi)` with `sigma_t = Q / (sqrt(2) pi f0)`. Priors: f0 ~ U(80, 300) Hz, Q ~ U(5, 40), phi ~ U(0, 2pi), SNR ~ U(5, 35), or a fixed SNR with `--fixed_snr`. A is set so that the matched-filter SNR against the ET-B PSD (f >= 10 Hz, on the 4 s window) equals the target.
- Placement (merger peak at sample 14746, t = 3.6 s): `inside` draws t0 ~ U(peak ± 0.15 s), `outside` draws t0 uniformly from [3 sigma_t, peak - 0.5 s], `auto` picks one of the two per event with probability 0.5.
- RNG is seeded per event (`SeedSequence([seed, waveform_id])`), and the has-glitch coin (probability `--p_glitch`) is drawn last. Products with p = 0.5 and p = 1.0 therefore carry identical glitch parameters per event.
- Products under `data/glitch_v3/`, built from `data/splits_et_dataset_v3_300k/`:

| product dir | index | content |
|---|---|---|
| `test_clean/` | `test_clean.json` | full test set, p = 0 (clean reference in the same format) |
| `test_p100/` | `test_p100.json` | full test set, every window glitched, prior SNR, `auto` placement |
| `test_grid_snr{10,20,30}_{inside,outside}/` | same name `.json` | first 1000 test events, fixed SNR and placement |
| `train24k_p{50,100}/` | `train_24000_p{50,100}.json`, `train_5000_p{50,100}.json` | augmentation training sets (5k nested in 24k) |
| `val_p{50,100}/` | `val_p{50,100}.json` | matching validation sets |
| `meta/` | `glitch_metadata_<subdir>.csv` | per-event glitch parameters |

- Augmented training: {scratch, EMA transfer} x {5k, 24k} x p_glitch {0.5, 1.0} = 8 runs. Each validates on the matching `val_p*` set and tests on `test_clean.json`. The configs equal the clean-trained IMRD in-domain configs (`config_imrd_{scratch,transfer}_N{5k,24k}.json`) except for data paths and names, so those runs are the clean baselines.
- Zero-shot models: the EMA-pretrained model `experiments/IPhenom_300k_dataset_pretrained_EMA_log` (`config_log_pretrained_ema.json`), a model trained from scratch on the full training set (`config_log_nopretrain_N300k.json`), the EMA model fine-tuned with a differential learning rate (`config_log_pretrained_ema_difflr.json`), then the 8 augmented runs and the 4 IMRD baselines.

## Files

- `data_tools/inject_glitches.py` (injector) and `configurations/config_glitchaug_{scratch,transfer}_N{5k,24k}_p{50,100}.json` (the transfer configs read the encoder from `pretrained_weights/best_pretrained_weights.pth`)
- `evaluation/zero_shot_eval.py`, `evaluation/aggregate_results.py`, `probes/detection_probe.py` (see `docs/experiments/detection-probe.md`), and for figures `visualizations/make_glitch_wave_plots.py` and `visualizations/make_glitch_widths_plot.py` (need pycbc)

## How to run

All commands run from `parameter_inference/`. On a cluster, wrap them in the templates `examples/pbs/{generate_data,pretrain,finetune,evaluate}.sh`.

0. Prerequisites: the v3 ET-B dataset `data/et_dataset_v3_300k/` with splits in `data/splits_et_dataset_v3_300k/` (`docs/pipeline.md`), nested subsets, the EMA encoder and the clean-trained models. Instead of copying the weights you can set `dataset.pretrained_model_path`. The training configs set `use_wandb: true`, so export `WANDB_API_KEY` or set it to `false` in a copy of the config.
   ```bash
   python -m data_tools.subsample_train_json --input data/splits_et_dataset_v3_300k/train.json \
       --output_dir data/splits_et_dataset_v3_300k --sizes 1000 5000 24000 --seed 42
   python pretrain.py --config configurations/pretrain_ema.json --exp_dir experiments/pretrain_ema
   mkdir -p pretrained_weights && cp experiments/pretrain_ema/best_pretrained_weights.pth pretrained_weights/
   for c in log_pretrained_ema log_nopretrain_N300k log_pretrained_ema_difflr imrd_{scratch,transfer}_N{5k,24k}; do python main.py --config configurations/config_$c.json; done
   ```
1. Build and verify all products (CPU, seed 42). Each index stores the absolute path of `--dataset_root` as `source_dir`, so generate in the final location. `--verify_only` checks that `source_dir` resolves, that the CSV matches the index order and that the achieved SNR is within 1e-3 of the target on 100 sampled events.
   ```bash
   inj() { python -m data_tools.inject_glitches --dataset_root data/glitch_v3 --seed 42 "$@"; }
   S=data/splits_et_dataset_v3_300k
   inj --index $S/test.json --subdir test_clean --p_glitch 0.0
   inj --index $S/test.json --subdir test_p100 --p_glitch 1.0 --placement auto
   for snr in 10 20 30; do for pl in inside outside; do
     inj --index $S/test.json --subdir test_grid_snr${snr}_$pl --max_entries 1000 --fixed_snr $snr --placement $pl --p_glitch 1.0; done; done
   inj --index $S/train_24000.json --subdir train24k_p50 --p_glitch 0.5 --index_name train_24000_p50.json --subset_index $S/train_5000.json
   inj --index $S/train_24000.json --subdir train24k_p100 --p_glitch 1.0 --index_name train_24000_p100.json --subset_index $S/train_5000.json
   inj --index $S/val.json --subdir val_p50 --p_glitch 0.5
   inj --index $S/val.json --subdir val_p100 --p_glitch 1.0
   for d in test_clean test_p100 val_p50 val_p100 test_grid_snr{10,20,30}_{inside,outside}; do inj --subdir $d --verify_only; done
   for p in 50 100; do inj --subdir train24k_p$p --index_name train_24000_p$p.json --verify_only; done
   ```
2. Zero-shot evaluation of the clean-trained models. `--max_injections` takes the first N entries in index order (0 = all), so glitched and clean runs see the same events.
   ```bash
   zs() {  # zs <run dir> <training config> <index> <max injections> <output dir>
     python -m evaluation.zero_shot_eval --model_path "$1/best.pth" --scaler_path "$1/scaler_targets.joblib" \
         --config "$2" --data_path "$3" --max_injections "$4" --device cpu --output_dir "$5"; }
   T=experiments/IPhenom_300k_dataset_pretrained_EMA_log; C=configurations/config_log_pretrained_ema.json; G=data/glitch_v3
   for t in p100 clean; do zs "$T" $C $G/test_$t.json 3000 zs_glitch/ema_log_$t; done
   for snr in 10 20 30; do for pl in inside outside; do
     zs "$T" $C $G/test_grid_snr${snr}_$pl.json 0 zs_glitch/grid_ema_log_snr${snr}_$pl; done; done
   ```
   Repeat with `T="experiments/IPhenom_300k_dataset_no-pretrain_log_scaling_N300k_(N=300000)"` and `config_log_nopretrain_N300k.json`, and with `T=experiments/IPhenom_300k_dataset_pretrained_EMA_log_difflr_0.1` and `config_log_pretrained_ema_difflr.json`, each time with output directories named after that model (e.g. `zs_glitch/scratch_p100`) so the first model's results are not overwritten.
3. Augmented training (GPU), then zero-shot on `test_p100.json` for the 8 augmented runs and the 4 IMRD baselines. Their clean-test numbers are already in each run's `test_results/`. Add `--resume` to `main.py` to continue an interrupted run from `last_checkpoint.pth`.
   ```bash
   for s in scratch transfer; do for n in 5k 24k; do for p in 50 100; do
     python main.py --config configurations/config_glitchaug_${s}_N${n}_p$p.json
     zs experiments/Glitchaug_${s}_N${n}_p$p configurations/config_glitchaug_${s}_N${n}_p$p.json $G/test_p100.json 3000 zs_glitch/Glitchaug_${s}_N${n}_p${p}_p100
   done; done; done
   for r in scratch:IMRD_scratch transfer:IMRD_transfer_EMA; do for n in 5k 24k; do
     zs experiments/${r#*:}_N$n configurations/config_imrd_${r%:*}_N$n.json $G/test_p100.json 3000 zs_glitch/${r#*:}_N${n}_p100; done; done
   ```
4. Glitch classification on the p100 products. `detection_probe` has no default `--config`.
   ```bash
   W=experiments/pretrain_ema/best_pretrained_weights.pth
   A=(--config configurations/config_log_pretrained_ema.json --val_path $G/val_p100.json --test_path $G/test_p100.json)
   for task in glitch_vs_chirp glitch_present; do
     python -m probes.detection_probe --task $task --mode probe --label ema_$task --weights $W "${A[@]}" --train_path $G/train_24000_p100.json
     python -m probes.detection_probe --task $task --mode finetune --label ema_${task}_ft5k --weights $W "${A[@]}" --train_path $G/train_5000_p100.json
   done
   ```
   Repeat with contrastive weights (`experiments/pretrain_contrastive/best_pretrained_weights.pth`, labels `contrastive_*`), without `--weights` (random init, labels `random_*`) and with fine-tuning on `train_24000_p100.json` (`*_ft24k`). Contrastive pretraining is stage 2: copy `configurations/pretrain_contrastive_config.json`, replace the placeholder in `pretrain.pretrained_weights_path` with `experiments/pretrain_ema/best_pretrained_weights.pth` and run `python pretrain.py --config <copy> --exp_dir experiments/pretrain_contrastive`. Keep each label unique per task, because fine-tune checkpoints are named `det_<label>_{last,best}.pth` without the task. `--resume` continues a fine-tune from `det_<label>_last.pth`.
5. Aggregate and plot. Manifest entries (schema in `python -m evaluation.aggregate_results --help`) point at `experiments/<run>/test_results/test_results.json` and `zs_glitch/<name>/test_results.json`.
   ```bash
   python -m evaluation.aggregate_results --manifest <manifest.json> --output_dir <report_dir>
   python -m probes.detection_probe --mode aggregate
   mkdir -p <fig_dir> && python -m visualizations.make_glitch_wave_plots <fig_dir> && python -m visualizations.make_glitch_widths_plot <fig_dir>
   ```

## Outputs

- `data/glitch_v3/<product>/h5/waveforms_glitch_NNNNNN.h5` (1000 events per shard). Each event has `noisy_signal_hp` (with the glitch when `has_glitch=1`), `noisy_signal_clean` (the source window), `noise_signal`, `noise_glitch_signal` (noise plus glitch, always built), all source attributes and `has_glitch`, `glitch_{placement,f0,Q,sigma_t,t0,snr,snr_achieved,phase,amplitude,seed}`. The compact shards drop `clean_signal_hp` and `times`, so contrastive pretraining and the denoising probe cannot run on them.
- `experiments/Glitchaug_{scratch,transfer}_N{5k,24k}_p{50,100}/`: `best.pth`, `scaler_targets.joblib`, `training_log.csv`, `test_results/test_results.json` (clean test).
- `zs_glitch/<name>/`: `test_results.json` (same schema as the trainer's flow test) and `posterior_samples.npy`.
- `detection_probe_results/`: `detection_<label>_<task>_<mode>.json` + plots, `det_<label>_*.pth`, `detection_summary.md`.
- Figures: `<fig_dir>/wave_{1,2,3}.png` and `<fig_dir>/glitch_widths.png`.

## Notes

- `main.py` ignores `dataset.lazy_loading` and `dataset.lazy_data_root` (only pretraining reads them) and resolves shards through each index's `source_dir`. To build products in one place and move them later, pass the final absolute path as `--index_source_dir`. An index whose `source_dir` does not resolve fails `--verify_only`.
- Give `zero_shot_eval` the evaluated model's own `--scaler_path` and `--config`. It reuses that scaler unchanged, whereas `main.py --test_only` refits the scaler on the config's training set and overwrites `scaler_targets.joblib`.

---

*Written by Claude Code.*
