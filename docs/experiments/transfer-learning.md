# Cross-PSD transfer: ET-B → aLIGO

This experiment tests whether the self-supervised encoder, pretrained with an EMA teacher on waveforms in Einstein Telescope ET-B noise, transfers to the advanced-LIGO noise floor, and how much LIGO training data fine-tuning needs. A LIGO dataset is generated with the same v3 pipeline, changing only the PSD and the seed. GraviBERTFlow is then fine-tuned from the pretrained encoder or trained from scratch at three label budgets, and the ET-B-trained flow is also evaluated on LIGO data without adaptation (zero-shot).

## What it does

- **Target data:** 30k draws from `data_tools.generate_datasetv3` with `aLIGO_PSD.txt` (aLIGO zero-detuned high-power design curve, 5 to 2048 Hz) and seed 43. The ET-B source data uses seed 42, so the two sets share no samples. All other settings are the v3 defaults: IMRPhenomD, m1, m2 in [5, 100] M☉, aligned spins in [-0.4, 0.4], target SNR uniform in [5, 35], f_low = 10 Hz, 4 s at 4096 Hz with the merger at sample 14746.
- **What differs between domains:** the noise colouring, the noise realisation and the SNR-to-distance mapping, since the distance is rescaled against the domain PSD. The clean h+ morphology does not differ, because there is no antenna pattern.
- **Split:** 80/10/10 (seed 43) with nested training subsets of 1000 and 5000. The 24k budget is the full train split.
- **Run matrix** (6 training runs + 1 evaluation):

| Arm | Initialisation | Budgets |
|---|---|---|
| transfer | EMA-pretrained encoder, flow head random | 1k, 5k, 24k |
| scratch | random | 1k, 5k, 24k |
| zero-shot | the EMA-pretrained ET-B flow `experiments/IPhenom_300k_dataset_pretrained_EMA_log`, no fine-tuning | LIGO test set |

- **Held fixed:** architecture and all hyperparameters (AdamW, lr 1e-4, cosine schedule with warmup, batch 90, early-stopping patience 25 on the LIGO validation set, `log_distance` target scaling, training seed 42). Full fine-tuning runs at a flat learning rate. Training lasts 120 epochs at 1k and 5k and 200 epochs at 24k. Only N and the initialisation vary.
- **Optional:** a nessai nested-sampling reference with the aLIGO PSD on 7 LIGO test injections, and seed replicas of any cell. The six training runs take roughly 30 to 50 GPU-h in total.

## Files

All under `parameter_inference/`:
- `aLIGO_PSD.txt`, written by `data_tools/make_aligo_psd.py` (needs pycbc).
- `configurations/config_ligo_{transfer,scratch}_N{1k,5k,24k}.json`. The transfer configs read the encoder from `dataset.pretrained_model_path = pretrained_weights/best_pretrained_weights.pth`.
- Prerequisite configs: `configurations/pretrain_ema.json` (EMA pretraining) and `configurations/config_log_pretrained_ema.json` (the ET-B flow used for zero-shot).
- `evaluation/zero_shot_eval.py`, `evaluation/nessai_comparison.py`, `evaluation/aggregate_results.py`, `visualizations/plot_transfer_results.py`.

## How to run

All commands run from `parameter_inference/`. On a cluster, wrap them in the templates `examples/pbs/{generate_data,pretrain,finetune,evaluate}.sh`. The configs log to Weights & Biases: export `WANDB_API_KEY` or set `wandb.use_wandb` to `false`.

```bash
# 0. Prerequisites: ET-B data, EMA pretraining, and the ET-B flow (zero-shot model)
python -m data_tools.generate_datasetv3 --n-samples 300000 --output data/et_dataset_v3_300k --seed 42
python -m data_tools.prepare_dataset --input_dir data/et_dataset_v3_300k \
    --output_dir data/splits_et_dataset_v3_300k --seed 42 --subsets 20000 50000 80000
python pretrain.py --config configurations/pretrain_ema.json --exp_dir experiments/pretrain_ema
mkdir -p pretrained_weights && cp experiments/pretrain_ema/best_pretrained_weights.pth pretrained_weights/
python main.py --config configurations/config_log_pretrained_ema.json

# 1. LIGO data (CPU). aLIGO_PSD.txt ships with the code; python -m data_tools.make_aligo_psd rewrites it
python -m data_tools.generate_datasetv3 --n-samples 30000 --output data/ligo_dataset_v3_30k \
    --seed 43 --sensitivity-file aLIGO_PSD.txt
python -m data_tools.prepare_dataset --input_dir data/ligo_dataset_v3_30k \
    --output_dir data/splits_ligo_dataset_v3_30k --subsets 1000 5000 --seed 43

# 2. Training: 6 GPU runs, independent of each other (add --resume to continue an interrupted run)
for v in transfer scratch; do for n in 1k 5k 24k; do
  python main.py --config configurations/config_ligo_${v}_N${n}.json
done; done

# 3. Zero-shot: the ET-B flow with its own ET-B scaler on the LIGO test set
T=experiments/IPhenom_300k_dataset_pretrained_EMA_log
python -m evaluation.zero_shot_eval --model_path $T/best.pth --scaler_path $T/scaler_targets.joblib \
    --config configurations/config_log_pretrained_ema.json \
    --data_path data/splits_ligo_dataset_v3_30k/test.json --device cpu --output_dir zero_shot_results

# 4. Optional nessai reference for both 24k runs (CPU, needs pip install nessai pycbc corner)
for v in transfer scratch; do
  E=LIGO_scratch_N24k; [ $v = transfer ] && E=LIGO_transfer_EMA_N24k
  python -m evaluation.nessai_comparison --model_path experiments/$E/best.pth \
      --config configurations/config_ligo_${v}_N24k.json --data_path data/splits_ligo_dataset_v3_30k/test.json \
      --et_psd_file aLIGO_PSD.txt --sample_indices 0 1 2 3 4 5 6 --nlive 1000 --n_pool 8 \
      --sample_inclination --device cpu --output_dir nessai_comparison_results_ligo_$v
done
```

**Seed replicas:** copy a config, change `dataset.seed`, `wandb.hyperparameters.seed` and `experiment_name` (append ` seed<SEED>`, e.g. `LIGO transfer EMA N5k seed123`), then run `main.py` on the copy. For a contrastive-encoder replica, run `python pretrain.py --config configurations/pretrain_contrastive_config.json --exp_dir experiments/pretrain_contrastive`, point `dataset.pretrained_model_path` at its `best_pretrained_weights.pth` and rename `transfer EMA` to `transfer contrastive`.

**Aggregation and figures.** `aggregate_results` resolves manifest paths against the current directory and `plot_transfer_results` against the repository root, so write absolute paths. The plot script parses the run names `transfer_N<n>k`, `scratch_N<n>k` and `zeroshot`, and keeps one nessai summary per arm:

```bash
R=test_results/test_results.json; X=$PWD/experiments
cat > transfer_manifest.json <<EOF
{"target_params": ["mass1", "mass2", "chi_eff", "distance"], "runs": [
 {"name": "transfer_N1k", "test_results": "$X/LIGO_transfer_EMA_N1k/$R"},
 {"name": "transfer_N5k", "test_results": "$X/LIGO_transfer_EMA_N5k/$R"},
 {"name": "transfer_N24k", "test_results": "$X/LIGO_transfer_EMA_N24k/$R",
  "nessai_summary": "$PWD/nessai_comparison_results_ligo_transfer/summary_metrics.json"},
 {"name": "scratch_N1k", "test_results": "$X/LIGO_scratch_N1k/$R"},
 {"name": "scratch_N5k", "test_results": "$X/LIGO_scratch_N5k/$R"},
 {"name": "scratch_N24k", "test_results": "$X/LIGO_scratch_N24k/$R",
  "nessai_summary": "$PWD/nessai_comparison_results_ligo_scratch/summary_metrics.json"},
 {"name": "zeroshot", "test_results": "$PWD/zero_shot_results/test_results.json"}]}
EOF
python -m evaluation.aggregate_results --manifest transfer_manifest.json --output_dir transfer_report
python -m visualizations.plot_transfer_results --manifest "$PWD/transfer_manifest.json"
```

## Outputs

All under `parameter_inference/`:
- `data/ligo_dataset_v3_30k/` (`h5/waveforms_batch_*.h5`, `metadata.csv`) and `data/splits_ligo_dataset_v3_30k/{train,val,test,train_1000,train_5000}.json`.
- `experiments/LIGO_transfer_EMA_N{1k,5k,24k}/` and `experiments/LIGO_scratch_N{1k,5k,24k}/`, with `best.pth`, `last_checkpoint.pth`, `scaler_targets.joblib`, `training_log.csv` and `test_results/` (`test_results.json` with test NLL and per-parameter MAE, R², CRPS and coverage; `test_outputs_raw.npz`; `posterior_samples.npy`). Seed replicas append `_seed<SEED>`, and contrastive replicas are named `LIGO_transfer_contrastive_N*_seed*`.
- `zero_shot_results/test_results.json` (same schema) and `posterior_samples.npy`.
- `nessai_comparison_results_ligo_{transfer,scratch}/summary_metrics.json` plus corner plots.
- `transfer_report/aggregate.{csv,md}`. Figures go to `visualizations/transfer/`: `test_nll_vs_N`, `delta_nll_vs_N`, `eta_mae_vs_N`, `crps_vs_N`, `coverage90_vs_N`, `nessai_jsd` (each as `.pdf` and `.png`).

## Notes

- Zero-shot evaluation must use the source-domain (ET-B) `scaler_targets.joblib` of the evaluated model, never a scaler fit on LIGO data. `zero_shot_eval.py` refuses to run without a scaler and prints the frozen mean and scale it uses.
- Do not use `main.py --test_only` for zero-shot. In test mode `main.py` still re-fits the target scaler on the config's `simGWpath` and overwrites `scaler_targets.joblib` in the experiment directory. With a LIGO config, that silently replaces the ET-B scaler.
- `prepare_dataset.py` writes the absolute `--input_dir` into each index as `source_dir`, and both `main.py` and the standalone evaluators resolve shards against it. Generate the data at its final location, and re-run the split if the data is moved.
- If `dataset.pretrained_model_path` does not exist, `main.py` stops with an error before loading any data. The log of each transfer run shows the loaded file, its md5 and the pretraining method under `Loaded pretrained backbone`.
- `zero_shot_eval.py` and `nessai_comparison.py` default to `--device cuda`. The commands above pass `cpu`.

---

*Written by Claude Code.*
