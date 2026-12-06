# Cross-approximant transfer: IMRPhenomD → SEOBNRv4

This experiment tests whether the EMA-pretrained encoder, trained on IMRPhenomD waveforms in ET-B noise, transfers to a different waveform approximant (SEOBNRv4) at the same PSD. A SEOBNRv4 dataset is generated under the v3 protocol with its parameter support matched to the IMRPhenomD data. GraviBERTFlow is trained from scratch or fine-tuned from the pretrained encoder at three label budgets, alongside in-domain IMRPhenomD anchors, a supervised-initialisation control and a mixed-approximant training set. The 24k models are then evaluated on both approximants' test sets.

## What it does

- **SEOBNRv4 data** (`data_configs/seobnr_v3_36k.json`): 36k draws with the ET-B PSD and seed 450000, which is disjoint from the IMRPhenomD noise seeds. Settings: m1 in [13.2, 100] M☉, chirp-mass floor `mc_min = 11.4468` M☉ (the lower chirp-mass edge of the delivered IMRPhenomD data), spins in [-0.4, 0.4], SNR uniform in [5, 35], f_low = 10 Hz, 300 s generation timeout. With `taper_start: true` the first 0.1 s get a half-Kaiser roll-up, because SEOBNRv4 switches on abruptly at f_low. Waveforms shorter than the 4 s window are zero-padded in front with the peak at sample 14746, the same position as in the IMRPhenomD data, and the noise is one continuous stream. Draws below the floor or past the duration and timeout gates are skipped, so fewer than 36k events are delivered.
- **Splits:** SEOBNRv4 80/10/10 (seed 45) with subsets of 1000 and 5000, plus `train_24000` (seed 42). The IMRPhenomD side is the ET-B v3 300k dataset `et_dataset_v3_300k` (seed 42) with nested subsets of 1000, 5000 and 24000 (seed 42). The mixed set takes 12k + 12k training events (seed 42) and 1.5k + 1.5k validation events (seed 43).
- **Run matrix** (15 GPU runs; each scratch/transfer pair differs only in `pretrained` / `pretrained_model_path`):

| Slug | Training data | Initialisation | Budgets | In-run test set |
|---|---|---|---|---|
| `seobnr_{scratch,transfer}` | SEOBNRv4 | random / EMA-pretrained encoder | 1k, 5k, 24k | SEOBNRv4 |
| `imrd_{scratch,transfer}` | IMRPhenomD | random / EMA-pretrained encoder | 1k, 5k, 24k | IMRPhenomD |
| `mixed_{scratch,transfer}` | 12k IMRPhenomD + 12k SEOBNRv4 | random / EMA-pretrained encoder | 24k | SEOBNRv4 |
| `seobnr_supinit` | SEOBNRv4 | encoder of the fine-tuned ET-B flow `IPhenom_300k_dataset_pretrained_EMA_log` | 24k | SEOBNRv4 |

- **Held fixed:** architecture, lr 1e-4, batch 90, early-stopping patience 25, 120 epochs at 1k and 5k and 200 epochs at 24k, training seed 42, full fine-tuning, W&B project `GraviBERTFlow-cross-approximant`.
- **Evaluation:** the fine-tuned ET-B flow `experiments/IPhenom_300k_dataset_pretrained_EMA_log` (config `config_log_pretrained_ema.json`) is evaluated zero-shot on the SEOBNRv4 test set. Each of the seven 24k models (imrd, seobnr and mixed, scratch and transfer, plus seobnr_supinit) is evaluated on both test sets, which gives a 7×2 matrix. All these evaluations use the first 3000 events of each test set; the seed replicas are compared on the in-run results over the full test set.

## Files

All under `parameter_inference/`:
- `data_configs/seobnr_v3_36k.json` and the configs `configurations/config_<slug>_N<n>.json` for every slug and budget in the table (e.g. `config_seobnr_supinit_N24k.json`).
- Tools: `data_tools/subsample_train_json.py`, `data_tools/merge_index_json.py`, `data_tools/convert_supervised_to_pretrained.py`, `evaluation/zero_shot_eval.py`, `evaluation/aggregate_results.py`. Unit test of the padded generation path: `tests/test_truncation_padding.py` (needs pycbc).

## How to run

All commands run from `parameter_inference/`. On a cluster, wrap them in the templates `examples/pbs/{generate_data,pretrain,finetune,evaluate}.sh`. The configs log to Weights & Biases: export `WANDB_API_KEY` or set `wandb.use_wandb` to `false`.

**Supervised init:** this arm starts from the encoder of the fine-tuned ET-B flow (EMA pretraining followed by supervised fine-tuning), not from the self-supervised checkpoint. Step 2 exports it to `experiments/supervised_encoder_weights/best_pretrained_weights.pth`. `config_seobnr_supinit_N24k.json`, like every transfer config, reads `pretrained_weights/best_pretrained_weights.pth`; copy it to `configurations/config_seobnr_supinit_local.json` and point `dataset.pretrained_model_path` at the supervised encoder. Otherwise the run starts from whatever encoder is in `pretrained_weights/`. The run writes to `experiments/SEOBNR_transfer_SUP_N24k/`.

**Seed replicas** (seeds 123 and 271 next to the base seed 42): copy `config_{imrd,seobnr}_{scratch,transfer}_N<n>.json`, change `dataset.seed`, `wandb.hyperparameters.seed` and `experiment_name` (append ` seed<SEED>`), then run `main.py` on the copy. For a contrastive-encoder replica, run `python pretrain.py --config configurations/pretrain_contrastive_config.json --exp_dir experiments/pretrain_contrastive`, point `dataset.pretrained_model_path` at its `best_pretrained_weights.pth` and rename `transfer EMA` to `transfer contrastive`.

```bash
# 0. Prerequisites, as in step 0 of transfer-learning.md: ET-B data in data/et_dataset_v3_300k, the EMA
#    encoder in pretrained_weights/, and the ET-B flow experiments/IPhenom_300k_dataset_pretrained_EMA_log

# 1. SEOBNRv4 data (CPU, several hours): generate from the config file, split, write train_24000
python -m data_tools.generate_datasetv3 --config data_configs/seobnr_v3_36k.json --output data/seobnr_dataset_v4_36k
python -m data_tools.prepare_dataset --input_dir data/seobnr_dataset_v4_36k \
    --output_dir data/splits_seobnr_dataset_v4_36k --subsets 1000 5000 --seed 45
python -m data_tools.subsample_train_json --input data/splits_seobnr_dataset_v4_36k/train.json \
    --output_dir data/splits_seobnr_dataset_v4_36k --sizes 24000 --seed 42

# 2. IMRPhenomD subsets, mixed indices, supervised-init encoder weights
python -m data_tools.subsample_train_json --input data/splits_et_dataset_v3_300k/train.json \
    --output_dir data/splits_et_dataset_v3_300k --sizes 1000 5000 24000 --seed 42
for s in train:12000:42 val:1500:43; do IFS=: read split n seed <<<"$s"
  python -m data_tools.merge_index_json --input_a data/splits_et_dataset_v3_300k/$split.json \
      --input_b data/splits_seobnr_dataset_v4_36k/$split.json --n_per_source $n --seed $seed \
      --output data/splits_mixed_imrd_seobnr_24k/$split.json
done
python -m data_tools.convert_supervised_to_pretrained \
    --checkpoint experiments/IPhenom_300k_dataset_pretrained_EMA_log/best.pth \
    --output experiments/supervised_encoder_weights/best_pretrained_weights.pth

# 3. Training: 15 GPU runs, independent of each other (add --resume to continue an interrupted run)
for d in seobnr imrd; do for v in scratch transfer; do for n in 1k 5k 24k; do
  python main.py --config configurations/config_${d}_${v}_N${n}.json
done; done; done
for c in mixed_scratch_N24k mixed_transfer_N24k seobnr_supinit_local; do python main.py --config configurations/config_$c.json; done

# 4. Evaluation (CPU), first 3000 events of each test set, each model with its own config and scaler.
#    Zero-shot: the fine-tuned ET-B flow on the SEOBNRv4 test set
T=experiments/IPhenom_300k_dataset_pretrained_EMA_log
python -m evaluation.zero_shot_eval --model_path $T/best.pth --scaler_path $T/scaler_targets.joblib \
    --config configurations/config_log_pretrained_ema.json --data_path data/splits_seobnr_dataset_v4_36k/test.json \
    --max_injections 3000 --device cpu --output_dir zero_shot_results_seobnr
#    7x2 matrix: every 24k model on both test sets (14 runs)
while read run cfg; do for split in splits_et_dataset_v3_300k splits_seobnr_dataset_v4_36k; do
  python -m evaluation.zero_shot_eval --model_path experiments/$run/best.pth \
      --scaler_path experiments/$run/scaler_targets.joblib --config configurations/config_$cfg.json \
      --data_path data/$split/test.json --max_injections 3000 --device cpu \
      --output_dir xtest_${cfg}_on_${split} < /dev/null
done; done <<'EOF'
IMRD_scratch_N24k        imrd_scratch_N24k
IMRD_transfer_EMA_N24k   imrd_transfer_N24k
SEOBNR_scratch_N24k      seobnr_scratch_N24k
SEOBNR_transfer_EMA_N24k seobnr_transfer_N24k
SEOBNR_transfer_SUP_N24k seobnr_supinit_N24k
MIXED_scratch_N24k       mixed_scratch_N24k
MIXED_transfer_EMA_N24k  mixed_transfer_N24k
EOF

# 5. Aggregation: one manifest entry per cell, absolute paths (relative ones resolve against the cwd)
cat > xapprox_manifest.json <<EOF
{"runs": [
 {"name": "seobnr_transfer_N24k", "test_results": "$PWD/experiments/SEOBNR_transfer_EMA_N24k/test_results/test_results.json"},
 {"name": "imrd_transfer_N24k_on_seobnr", "test_results": "$PWD/xtest_imrd_transfer_N24k_on_splits_seobnr_dataset_v4_36k/test_results.json"},
 {"name": "zeroshot_seobnr", "test_results": "$PWD/zero_shot_results_seobnr/test_results.json"}]}
EOF
python -m evaluation.aggregate_results --manifest xapprox_manifest.json --output_dir xapprox_report
```

## Outputs

All under `parameter_inference/`:
- `data/seobnr_dataset_v4_36k/` (`h5/`, `metadata.csv`) and `data/splits_seobnr_dataset_v4_36k/{train,val,test,train_1000,train_5000,train_24000}.json`. Also `data/splits_et_dataset_v3_300k/train_{1000,5000,24000}.json` and `data/splits_mixed_imrd_seobnr_24k/{train,val}.json`.
- `experiments/{SEOBNR,IMRD}_scratch_N{1k,5k,24k}/`, `experiments/{SEOBNR,IMRD}_transfer_EMA_N{1k,5k,24k}/`, `experiments/MIXED_{scratch,transfer_EMA}_N24k/` and `experiments/SEOBNR_transfer_SUP_N24k/`. Each holds `best.pth`, `scaler_targets.joblib`, `training_log.csv` and `test_results/test_results.json`. Seed replicas are named `{IMRD,SEOBNR}_{scratch,transfer_EMA,transfer_contrastive}_N*_seed<SEED>`.
- `zero_shot_results_seobnr/` and `xtest_<config slug>_on_<split dir>/`, each with `test_results.json` and `posterior_samples.npy`. `xapprox_report/aggregate.{csv,md}`.

## Notes

- Every cross-test cell must use the evaluated model's own `scaler_targets.joblib` and training config, never a scaler fit on the test domain. Do not use `main.py --test_only` for these cells: test mode re-fits the scaler on the config's `simGWpath` and overwrites the saved one.
- `test_nll` is the joint density in each model's own scaler space, and the IMRPhenomD, SEOBNRv4 and mixed scalers differ. Before comparing NLL across them, add Σ log(`scale_`) of the model's inner StandardScaler (`zero_shot_eval.py` prints `scale_`), or compare per-parameter MAE. Scratch/transfer pairs share a scaler and are directly comparable.
- The mixed indices store entries as `<dataset_dir>/h5/...` under one common `source_dir`, the shared parent of both datasets (`data/`). If the two dataset directories have different parents, `merge_index_json.py` stops and `--source_root` must be passed.
- `--max_injections 3000` evaluates the first 3000 entries of each test index, so every cell of the matrix sees the same injections. The in-run test results in `experiments/<run>/test_results/` cover the full in-domain test set and are the ones the seed replicas are compared on.
- `mc_min` and `taper_start` have no CLI flags, so SEOBNRv4 generation runs from the config file. `taper_start` defaults to off, so IMRPhenomD generation is unchanged. Checks that the delivered windows peak at sample 14746 and that the delivered priors match the IMRPhenomD data are optional and not included.
- The converter exports only the encoder components (no `cls_token`), the same components the EMA arm transfers. If `dataset.pretrained_model_path` does not exist, `main.py` stops with an error; each transfer log shows the loaded file and its md5 under `Loaded pretrained backbone`, which tells the supervised and the EMA encoder apart.

---

*Written by Claude Code.*
