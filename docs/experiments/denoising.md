# Denoising probe

This experiment asks whether the GraviBERT encoder can map noisy strain (`noisy_signal_hp`) back to the clean waveform (`clean_signal_hp`), and how much of that ability comes from pretraining. `probes/denoise_probe.py` attaches a ConvTranspose1d decoder to the encoder tokens and trains either the decoder alone on a frozen backbone (probe) or the whole network (finetune). Classical baselines, an untrained random-head readout and an export of denoised events into GraviBERTFlow complete the comparison. A second arm trains GraviBERTFlow directly on denoised inputs.

## What it does

- Data: ET v3 splits in `data/splits_et_dataset_v3_300k/` (`train_{1000,10000,100000}.json`, `train.json`, `val.json`, `test.json`). Input and target are scaled by 1e21. The loss is MSE, and the checkpoint with the lowest validation MSE is kept.
- Decoder: `ConvTranspose1d(d_model, 1, kernel 24, stride 8)` on the 2048 non-CLS tokens (6,145 parameters at d_model = 256). It is zero-initialised by default (`--decoder_init random` keeps the PyTorch init). `--decode_from cnn` reads the InceptionTime output instead of the tokens, and `--decoder conv` adds a small convolutional refiner.
- Modes of `denoise_probe.py`:

| mode | what happens | defaults |
|---|---|---|
| `probe` | decoder trains, backbone frozen with BN in eval; a random-init backbone first gets its BN statistics recalibrated (`--bn_calibration_batches`) | 15 epochs, lr 1e-3, patience 5 |
| `finetune` | all parameters train; omit `--weights` for scratch | 30 epochs, lr 1e-4, cosine warmup, patience 8 |
| `eval_baselines` | zero, identity, 10 to 300 Hz bandpass, population Wiener, oracle Wiener, wavelet and whitened wavelet; the wavelet settings are chosen on `--wavelet_select_n` val events | 2000 events |
| `pe_export` | denoises the first `--pe_export_n` events of `--test_path` and writes them as a v3-style shard + index | 3000 events |
| `aggregate` / `selftest` | summary table and figures / metric unit tests | |

- Metrics per test event: PSD-weighted overlap `O = <yhat|y> / sqrt(<yhat|yhat><y|y>)` against ET-B on f >= 10 Hz (headline), residual-to-signal SNR ratio rho_res/rho_h, time-domain SNR gain in dB, MSE, amplitude ratio and peak offset. Summaries are binned by injected SNR (5 to 35 in steps of 5) and by chirp-mass quintile.
- Run matrix (seed 42, 14 GPU runs): frozen probe x {EMA, contrastive, MAE, random} on `train_100000`; finetune x {EMA, contrastive} x {1k, 10k, 100k}; scratch at {1k, 10k, 100k, 300k}.
- Random-head readout (`probes/denoise_random_head.py`): frozen EMA, contrastive, random and fine-tuned flow backbones (the EMA-pretrained flow model `experiments/IPhenom_300k_dataset_pretrained_EMA_log`) with an untrained, randomly initialised decoder (seeds 42, 123, 271), on the events among the first 400 test entries whose SNR is closest to 30 and 15. No training at all, CPU only.
- Denoised-input flow arm: the `contrastive_ft100000` denoiser exports the 1k, 5k and 24k training subsets, val and test. GraviBERTFlow is then trained on the denoised windows for {EMA transfer, scratch} x {1k, 5k, 24k} x seeds {42, 123, 271}. The configs match the IMRD in-domain configs except for data paths and names.

## Files

- `probes/denoise_probe.py`, `probes/denoise_random_head.py` (the wavelet baselines need PyWavelets, listed in `requirements.txt`)
- `configurations/config_log_pretrained_ema.json` (backbone architecture, the default `--config`), `configurations/config_denoised_transfer_N{1k,5k,24k}.json` (flow arm) and `evaluation/zero_shot_eval.py`

## How to run

All commands run from `parameter_inference/`. On a cluster, wrap them in the templates `examples/pbs/{generate_data,pretrain,finetune,evaluate}.sh`.

0. Prerequisites: the v3 ET-B dataset `data/et_dataset_v3_300k/` with splits in `data/splits_et_dataset_v3_300k/` (`docs/pipeline.md`), nested subsets, the EMA, MAE and contrastive encoders and the EMA-pretrained flow model. Contrastive pretraining is stage 2: copy `configurations/pretrain_contrastive_config.json`, replace the placeholder in `pretrain.pretrained_weights_path` with `experiments/pretrain_ema/best_pretrained_weights.pth` and run it with `--exp_dir experiments/pretrain_contrastive`. Instead of copying the EMA weights you can set `dataset.pretrained_model_path`.
   ```bash
   python -m data_tools.subsample_train_json --input data/splits_et_dataset_v3_300k/train.json \
       --output_dir data/splits_et_dataset_v3_300k --sizes 1000 5000 10000 24000 100000 --seed 42
   for m in ema mae; do python pretrain.py --config configurations/pretrain_$m.json --exp_dir experiments/pretrain_$m; done
   mkdir -p pretrained_weights && cp experiments/pretrain_ema/best_pretrained_weights.pth pretrained_weights/
   python main.py --config configurations/config_log_pretrained_ema.json   # -> experiments/IPhenom_300k_dataset_pretrained_EMA_log
   ```
1. Local checks on CPU. `python -m probes.denoise_probe --mode selftest` runs the metric unit tests without data. The smoke run below caps every split at 16 events.
   ```bash
   den() { python -m probes.denoise_probe "$@"; }   # used in all later steps
   C=(--train_path data/splits_et_dataset_v3_300k/train_1000.json --num_samples 16 --batch_size 8 --num_workers 0
      --device cpu --n_examples 5 --output_dir /tmp/denoise_smoke)
   den --mode probe --label random_probe "${C[@]}" --epochs 1 --bn_calibration_batches 2
   den --mode finetune --label random_ft "${C[@]}" --epochs 1
   den --mode eval_baselines "${C[@]}" --wavelet_select_n 4
   den --mode pe_export --label random_ft "${C[@]}" --checkpoint /tmp/denoise_smoke/den_random_ft_best.pth \
       --pe_export_n 5 --pe_export_dir /tmp/denoise_smoke/pe
   den --mode aggregate --output_dir /tmp/denoise_smoke
   ```
2. Probe and finetune matrix (GPU). `--train_path` defaults to `train_100000.json`, `--output_dir` to `denoise_results`. Each epoch logs `ratio` = val MSE / zero-output val MSE, which starts at 1 because of the zero-initialised decoder. A run that never gets below 1 is not learning.
   ```bash
   D=data/splits_et_dataset_v3_300k; E=experiments
   EMA=$E/pretrain_ema/best_pretrained_weights.pth; CON=$E/pretrain_contrastive/best_pretrained_weights.pth
   for b in ema:$EMA contrastive:$CON mae:$E/pretrain_mae/best_pretrained_weights.pth; do
     den --mode probe --label ${b%%:*}_probe --weights ${b#*:}; done
   den --mode probe --label random_probe
   for N in 1000 10000 100000; do
     den --mode finetune --label ema_ft$N --weights $EMA --train_path $D/train_$N.json
     den --mode finetune --label contrastive_ft$N --weights $CON --train_path $D/train_$N.json
     den --mode finetune --label random_ft$N --train_path $D/train_$N.json
   done
   den --mode finetune --label random_ft300000 --train_path $D/train.json
   ```
   `--resume` continues a run from `denoise_results/den_<label>_last.pth` (it warns and starts fresh if that file is missing). Extra seeds: add `--seed 123` and a matching label suffix (`ema_ft100000_s123`). `--use_wandb` logs to W&B.
3. Baselines and the random-head readout (CPU). `--teacher` takes the `best.pth` of a fine-tuned flow model:
   ```bash
   den --mode eval_baselines --device cpu
   python -m probes.denoise_random_head --ema $EMA --contrastive $CON --teacher $E/IPhenom_300k_dataset_pretrained_EMA_log/best.pth
   ```
4. Denoised test events through the EMA-pretrained flow model trained on noisy data. The export and the noisy reference both cover the first 3000 test events.
   ```bash
   den --mode pe_export --label ema_ft100000 --checkpoint denoise_results/den_ema_ft100000_best.pth --device cpu
   T=$E/IPhenom_300k_dataset_pretrained_EMA_log; Z=(--model_path $T/best.pth --scaler_path $T/scaler_targets.joblib
      --config configurations/config_log_pretrained_ema.json --max_injections 3000 --device cpu)
   python -m evaluation.zero_shot_eval "${Z[@]}" --data_path data/denoised_pe_export/denoised_ema_ft100000.json \
       --output_dir denoise_results/zs_denoised_ema_ft100000
   python -m evaluation.zero_shot_eval "${Z[@]}" --data_path $D/test.json --output_dir denoise_results/zs_noisy_reference
   ```
5. Denoised-input flow arm: export each split with the `contrastive_ft100000` denoiser (`--pe_export_n` at least the split size), then train. Each run uses a copy of `configurations/config_denoised_transfer_N<b>.json` with `dataset.seed`, `wandb.hyperparameters.seed` and `experiment_name` changed (append ` seed<s>`, e.g. `DENOISED transfer EMA N5k seed123`). For scratch, also set `dataset.pretrained` to `false` and `dataset.pretrained_model_path` to `""`, and replace `transfer EMA` with `scratch` in the name.
   ```bash
   for p in train_1000:dctr_train1k train_5000:dctr_train5k train_24000:dctr_train24k val:dctr_val test:dctr_test; do
     den --mode pe_export --label ${p#*:} --test_path $D/${p%:*}.json --pe_export_n 100000 \
         --checkpoint denoise_results/den_contrastive_ft100000_best.pth; done
   python main.py --config <copied config>   # once per {transfer, scratch} x {1k, 5k, 24k} x {42, 123, 271}
   ```
   To evaluate a denoised-input flow on noisy data, run `evaluation.zero_shot_eval` with that run's `best.pth`, `scaler_targets.joblib` and config copy and `--data_path $D/test.json`.
6. Aggregate: `den --mode aggregate` (reads `denoise_results/`).

## Outputs

- `denoise_results/`: `denoise_<label>_<mode>.json` (mode `probe`, `finetune` or `baseline`; overall, per-SNR and per-chirp-mass metrics), `den_<label>_per_event.csv`, `den_<label>_examples.npz` (x, y, yhat, attrs of the first `--n_examples` test events, default 200), `den_<label>_{last,best}.pth`. With `--use_wandb`: W&B project `GraviBERT-Denoise`, run id `den_<label>`.
- `aggregate` adds `denoise_summary.md` and `overlap_vs_snr`, `rho_ratio_vs_snr`, `overlap_vs_labelbudget`, `waveform_gallery` as `.png` and `.pdf`. The gallery shows the best finetune run unless `--gallery_label` is set.
- `denoise_results/random_head/random_head_{metrics.json,summary.md,examples.npz,gallery.png,gallery.pdf,full.png}`.
- `data/denoised_pe_export/<label>/waveforms_denoised_000.h5` and `data/denoised_pe_export/denoised_<label>.json`.
- `experiments/DENOISED_{transfer_EMA,scratch}_N{1k,5k,24k}_seed{42,123,271}/`; zero-shot results in `<output_dir>/test_results.json` and `posterior_samples.npy`.

## Notes

- Judge runs by the overlap and read the SNR-binned table. Raw MSE is misleading: a zero output beats the identity (noisy input) by orders of magnitude at low SNR.
- Labels must start with the backbone init (`ema_`, `contrastive_`, `mae_`, `random_`). `aggregate` groups runs by the text before the first underscore and takes the label budget from the training-set size.
- `pe_export` stores the denoised waveform under `noisy_signal_hp` in strain units, with the source attributes, so the training and zero-shot loaders read it unchanged. It writes to `--pe_export_dir` (default `data/denoised_pe_export/`), records that directory's absolute path as the index `source_dir` (so export in the final location) and refuses to overwrite an existing shard.
- `main.py` ignores `dataset.lazy_loading` and `dataset.lazy_data_root` and resolves shards through each index's `source_dir`. The probes do the same unless `--data_root` is given. The flow-arm configs set `use_wandb: true`, so export `WANDB_API_KEY` or set it to `false` in the copies.

---

*Written by Claude Code.*
