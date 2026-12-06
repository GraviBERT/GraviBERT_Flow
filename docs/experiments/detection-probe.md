# Signal-detection probe

This experiment tests whether a pretrained encoder carries signal-relevant features for a task other than parameter regression. `probes/detection_probe.py` classifies signal plus noise (`noisy_signal_hp`, label 1) against noise only (`noise_signal`, label 0), either with a logistic-regression probe on frozen features or by fine-tuning the whole backbone with a linear head. Each invocation evaluates one backbone, and a separate `aggregate` pass combines the per-run results.

All commands run from `parameter_inference/`.

## What it does

- Data: the v3 ET splits (`data/splits_et_dataset_v3_300k/{train,val,test}.json`, the default `--train_path`, `--val_path` and `--test_path`). Every event gives one positive and, as the negative, its own stored noise realisation (`noisy_signal_hp = clean_signal_hp + noise_signal`). Both classes therefore contain identical noise, the classes are balanced 50/50, and the two halves of an event never fall into different splits. No data is regenerated, and no target scaler is needed (binary labels).
- Backbone: built from a GraviBERTFlow config, with the flow head discarded. `--weights` loads `feature_extractor`, `projection`, `transformer_encoder`, the positional table (learnable encodings only) and `cls_token` when the file contains one. Without `--weights` the backbone is randomly initialised.
- `--mode probe`: one forward pass caches two readouts per split, the CLS token and the mean over the remaining tokens. A standardised logistic regression is fitted per readout, with C in {0.01, 0.1, 1, 10} chosen on val AUC. For the random-init backbone only, BatchNorm running statistics are first recomputed on `--bn_calibration_batches` shuffled train batches (default 50, 0 disables). Pretrained backbones keep their own statistics.
- `--mode finetune`: backbone plus `Linear(d_model, 1)` trained end to end with BCE (AdamW, weight decay 0.01, `--lr 1e-4`, `--epochs 30`, `--batch_size 64`, early stop after `--patience 8` epochs without a val-AUC gain). The readout is set by `--pooling` (default `meanpool`). The label budget is set by the train index.
- Test metrics: ROC AUC, and detection efficiency per injected-SNR bin at a fixed false-alarm probability (`--fap 0.01`, threshold set on the negatives, bins from `--snr_min 4` to `--snr_max 36` in steps of `--snr_step 2`). An analytic matched-filter curve Φ(SNR − z_FAP) (known template, Gaussian noise) is stored as an upper reference.
- `--task glitch_vs_chirp` and `--task glitch_present` swap the HDF5 keys for two glitch classification tasks on `data/glitch_v3` products; see `docs/experiments/glitch-robustness.md`. The default is `--task detect`.
- Run matrix: init {random, EMA, contrastive} x {probe, finetune}, fine-tuning at label budgets of 1k, 10k and 100k events, with the full `train.json` as an optional fourth point.

## Files

- `probes/detection_probe.py`: modes `probe`, `finetune`, `aggregate`.
- `configurations/config_log_pretrained_ema.json`: default config (any GraviBERTFlow config whose architecture matches the weights works). It supplies the architecture and window length only; weights come from `--weights`.
- `pretrain.py` with `configurations/pretrain_ema.json`, `pretrain_mae.json` and `pretrain_contrastive_config.json`: produce the `best_pretrained_weights.pth` files passed as `--weights`.
- `data_tools/subsample_train_json.py`: nested label-budget subsets of `train.json`.

## How to run

On a cluster, the commands below can be wrapped in the job templates `examples/pbs/{generate_data,pretrain,finetune,evaluate}.sh`.

1. Smoke test on a synthetic shard (CPU: about 2 min for the probe, 10 to 15 min per fine-tune epoch):
   ```bash
   python - <<'PY'
   import h5py, json, os, numpy as np
   out = "/tmp/detprobe_smoke"; os.makedirs(out, exist_ok=True); shard = f"{out}/shard0.h5"
   L, rng, t, gi = 16384, np.random.default_rng(0), np.arange(16384) / 4096.0, 0
   with h5py.File(shard, "w") as f:
       for split, n in {"train": 24, "val": 12, "test": 12}.items():
           entries = []
           for _ in range(n):
               g = f"waveform_{gi:06d}"; gi += 1; snr = float(rng.uniform(5, 35))
               noise = (1e-21 * rng.standard_normal(L)).astype(np.float32)
               sig = (1e-21 * snr / 8 * np.sin(2 * np.pi * rng.uniform(30, 120) * t) * np.hanning(L)).astype(np.float32)
               grp = f.create_group(g); grp["noisy_signal_hp"] = sig + noise; grp["noise_signal"] = noise
               grp.attrs["target_snr"] = snr; entries.append({"shard": shard, "group": g})
           json.dump({"entries": entries, "source_dir": ""}, open(f"{out}/{split}.json", "w"))
   PY
   S=/tmp/detprobe_smoke; C=configurations/config_log_pretrained_ema.json
   for mode in probe finetune; do
     python -m probes.detection_probe --mode $mode --label random_$mode --epochs 1 --config $C \
         --train_path $S/train.json --val_path $S/val.json --test_path $S/test.json \
         --output_dir /tmp/detprobe_out --batch_size 8 --num_workers 0 --device cpu
   done
   python -m probes.detection_probe --mode aggregate --output_dir /tmp/detprobe_out
   ```
2. Backbone weights (skip for the random init; a masked-autoencoder backbone comes from `configurations/pretrain_mae.json` with `--exp_dir experiments/pretrain_mae` in the same way). Contrastive pretraining is a second stage on top of the EMA weights: first set `pretrain.pretrained_weights_path` in `configurations/pretrain_contrastive_config.json` (shipped as `REPLACE_WITH_STAGE1_WEIGHTS_PATH`) to `experiments/pretrain_ema/best_pretrained_weights.pth`.
   ```bash
   python pretrain.py --config configurations/pretrain_ema.json --exp_dir experiments/pretrain_ema
   python pretrain.py --config configurations/pretrain_contrastive_config.json --exp_dir experiments/pretrain_contrastive
   ```
3. Label-budget subsets, once. Subsets are seeded (`--seed 42` by default) prefixes of one permutation, so existing `train_10000.json` and `train_100000.json` are rewritten with identical content:
   ```bash
   python -m data_tools.subsample_train_json --input data/splits_et_dataset_v3_300k/train.json \
       --output_dir data/splits_et_dataset_v3_300k --sizes 1000 10000 100000
   ```
4. Frozen probes, one run per backbone. Results go to the default `--output_dir detection_probe_results`:
   ```bash
   C=configurations/config_log_pretrained_ema.json
   python -m probes.detection_probe --mode probe --label random --config $C
   for m in ema contrastive; do
     python -m probes.detection_probe --mode probe --label $m --config $C \
         --weights experiments/pretrain_$m/best_pretrained_weights.pth
   done
   ```
5. Full fine-tunes per init and budget (a GPU is strongly recommended). `aggregate` groups fine-tune runs into one curve per init by the label prefix before `_ft`:
   ```bash
   D=data/splits_et_dataset_v3_300k
   for n in 1000 10000 100000; do k=$((n / 1000))k
     python -m probes.detection_probe --mode finetune --label random_ft$k --config $C --train_path $D/train_$n.json
     for m in ema contrastive; do
       python -m probes.detection_probe --mode finetune --label ${m}_ft$k --config $C \
           --weights experiments/pretrain_$m/best_pretrained_weights.pth --train_path $D/train_$n.json
     done
   done
   ```
   Add `--resume` with the same `--label` to continue an interrupted fine-tune from `det_<label>_last.pth`. `--use_wandb` logs val AUC to the W&B project `GraviBERT-Detection` (needs `wandb` installed and logged in; if initialisation fails, the run continues without logging). `--data_root <dir>` resolves the relative shard paths of the indexes against `<dir>` instead of the `source_dir` stored in them, for a dataset moved after `prepare_dataset`.
6. Combine all per-run results:
   ```bash
   python -m probes.detection_probe --mode aggregate --output_dir detection_probe_results
   ```

## Outputs

All files go to `--output_dir` (default `detection_probe_results/` under `parameter_inference/`).

- `detection_<label>_<task>_<mode>.json`: test AUC (per readout in probe mode, with val AUC and the chosen C), efficiency per SNR bin, ROC curve and matched-filter reference. Fine-tune results also carry `label_budget` (number of positives) and `best_val_auc`.
- `detection_<label>_<task>_<mode>.{png,pdf}`: ROC and efficiency vs SNR for that run.
- `features_<label>.npz` (probe): cached CLS and mean-pool features, labels and SNR per split.
- `det_<label>_best.pth` (best val AUC, loaded for the final test) and `det_<label>_last.pth` (model, optimizer and epoch counters, written every epoch) (finetune).
- After `aggregate`: `detection_summary.md` (AUC table per task, backbone and regime), `auc_vs_labelbudget.{png,pdf}` and `efficiency_vs_snr.{png,pdf}`. Glitch tasks get a `_<task>` suffix on the plots.

## Notes

- Only contrastive pretraining saves a trained `cls_token`. For EMA, masked-autoencoder and random backbones the CLS readout is a random query over the encoder output, so mean-pool is the readout that is comparable across inits and is the fine-tune default.
- Checkpoint names and the W&B run id (`det_<label>`) do not contain the task. Use a unique `--label` per task and budget.
- `--resume` only warns and starts from scratch when `det_<label>_last.pth` is missing from `--output_dir`.
- Injected SNR is uniform in [5, 35], so AUC pooled over the test set is dominated by easy high-SNR events. The per-bin efficiency curve resolves the low-SNR range. The matched-filter curve assumes a known template and Gaussian noise; it is an upper reference, not a competing detector.

---

*Written by Claude Code.*
