# GraviBERTFlow pipeline

How to go from nothing to a trained and evaluated GraviBERTFlow model, and what each step does.
All commands run from `parameter_inference/`. For a cluster, `examples/pbs/` has job templates that
wrap the same commands.

| Step | Command | Main output |
|---|---|---|
| 1. Generate data | `python -m data_tools.generate_datasetv3` | `<dataset>/h5/waveforms_batch_*.h5` |
| 2. Split | `python -m data_tools.prepare_dataset` | `train.json`, `val.json`, `test.json` |
| 3. Pretrain (optional) | `python pretrain.py --config ...` | `best_pretrained_weights.pth` |
| 4. Fine-tune or train from scratch | `python main.py --config ...` | `best.pth`, `training_log.csv` |
| 5. Test | runs after step 4 (or `--test_only`) | `test_results/` |
| 6. Evaluate | `python -m evaluation.<tool>` | PP plots, conformal intervals, nessai comparison |

## 1. Generate data

```bash
python -m data_tools.generate_datasetv3 --n-samples 300000 --output data/et_dataset_v3_300k --seed 42
python -m data_tools.generate_datasetv3 --n-samples 30000 --output data/ligo_dataset_v3_30k --seed 43 \
    --sensitivity-file aLIGO_PSD.txt
python -m data_tools.generate_datasetv3 --config data_configs/seobnr_v3_36k.json --output data/seobnr_dataset_v4_36k
```

The generator draws source parameters from the priors (masses, aligned spins, inclination, sky
position), simulates the plus polarisation with the chosen approximant (IMRPhenomD by default),
rescales the distance so that the signal reaches a target SNR drawn uniformly from
`[--snr-min, --snr-max]`, adds coloured Gaussian noise from the PSD file (ET-B by default,
`--sensitivity-file aLIGO_PSD.txt` for aLIGO) and high-passes both at 10 Hz. Each sample is a 4 s
window at 4096 Hz (16384 samples). The output is a set of sharded HDF5 files with one group per
sample (`noisy_signal_hp`, `clean_signal_hp`, `noise_signal`, ... plus the source parameters as
attributes). The detector antenna pattern is not applied, so the network sees `h+` only.

## 2. Split into train / val / test

```bash
python -m data_tools.prepare_dataset --input_dir data/et_dataset_v3_300k \
    --output_dir data/splits_et_dataset_v3_300k --seed 42 --subsets 20000 50000 80000
```

Writes `train.json`, `val.json`, `test.json` (80/10/10 by default) and nested training subsets
`train_<N>.json`. These are index files that point into the original shards, so no data is copied.
The index stores the absolute path of `--input_dir` as `source_dir` and shards are resolved against
it, so re-run the split if the data moves. (`dataset.lazy_data_root` overrides that location, but
only the pretraining loaders read it.)
The scaling-law configs (`config_log_*_N{10k,30k,100k,200k}.json`) read nested subsets drawn from
`train.json`:

```bash
python -m data_tools.subsample_train_json --input data/splits_et_dataset_v3_300k/train.json \
    --output_dir data/splits_et_dataset_v3_300k --sizes 10000 30000 100000 200000 --seed 42
```

## 3. Pretrain the encoder (self-supervised)

```bash
python pretrain.py --config configurations/pretrain_ema.json --exp_dir experiments/pretrain_ema
python pretrain.py --config configurations/pretrain_ema.json --exp_dir experiments/pretrain_ema --resume
```

Pretraining uses only the waveforms, not the labels. The objective is selected in the `pretrain`
section of the config:

| Objective | Config | What is learned |
|---|---|---|
| Masked prediction (MAE-style) | `use_ema: false` | Predict the projected CNN features of the unmasked waveform at the masked positions (MSE on masked tokens). |
| EMA teacher | `use_ema: true` (`deep_teacher: true` for a contextualised teacher) | Same task, but the targets come from an exponential-moving-average copy of the encoder (`ema_momentum` → `ema_momentum_end`). |
| Contrastive (stage 2) | `use_contrastive: true`, `pretrained_weights_path: <stage-1 weights>` | Starts from stage-1 weights; two noise realisations of the same signal must give the same `[CLS]` embedding (InfoNCE). |

`masking_ratio` and `mask_segment_len` set how much of the waveform is masked and in how long
segments. The run writes `experiments/<experiment_name>_pretrain_<timestamp>/` (or `--exp_dir`)
with `best_pretrained_weights.pth`: the weights of `feature_extractor`, `projection`,
`transformer_encoder`, the positional-encoding table, an `encoding` tag and a `pretrain_method` tag,
plus `cls_token` for contrastive weights.

## 4. Fine-tune (or train from scratch)

```bash
python main.py --config configurations/config_log_pretrained_ema.json   # from pretrained weights
python main.py --config configurations/config_log_nopretrain_N300k.json  # from scratch
python main.py --config <config> --resume        # continue from last_checkpoint.pth
python main.py --config <config> --train_only    # skip the test step
```

With `dataset.pretrained: true` the backbone weights are read from `dataset.pretrained_model_path`
(relative to `parameter_inference/`). The provided configs expect
`pretrained_weights/best_pretrained_weights.pth`: copy your `best_pretrained_weights.pth` there or
edit the path. The log prints the loaded file, its md5, the pretraining method and the loaded
components. The conditioning network and the flow head always start from random initialisation. The model is
trained by maximum likelihood: loss = `-mean(log q(θ | x))` with `θ = (m1, m2, chi_eff, d_L)` in
scaled space. Targets are standardised on the training set (`log_distance: true` takes the log of
`d_L` first, `logit_boundary: true` maps bounded parameters through a logit first); the fitted
scaler is saved as `scaler_targets.joblib`. Optimisation: AdamW, cosine schedule with warmup stepped
every batch, gradient clipping (`max_grad_norm`, default 5), early stopping on the validation loss
(`early_stopping_patience`). Every 5 epochs the flow is sampled on 8 fixed validation waveforms to
monitor how the posteriors evolve.

Outputs go to `experiments/<experiment_name>/`: `best.pth` (lowest validation loss),
`best_checkpoint.pth`, `last_checkpoint.pth` (for `--resume`), `training_log.csv`,
`scaler_targets.joblib`. Fine-tuning strategies (flat LR, lower encoder LR, frozen encoder) are
described in `docs/finetune_cookbook.md`.

## 5. Test

Runs automatically after training, or alone with `python main.py --config <config> --test_only`.
It loads `best.pth`, evaluates the test NLL, draws `num_posterior_samples` (default 1500) posterior
samples per test event, maps them back to physical units and writes `experiments/<run>/test_results/`:
`test_results.json` (NLL, per-parameter MAE, R², CRPS, coverage at 50/68/90 %),
`test_outputs_raw.npz` (truths, posterior means and standard deviations, log-probabilities),
`posterior_samples.npy` (all samples) and calibration plots. `--test_only` refits the scaler from
`simGWpath`, so it must point to the same training data as the original run.

## 6. Evaluation tools

| Module | What it does |
|---|---|
| `evaluation.pp_plot` | PP (calibration) plots and KS statistics on N random test injections. |
| `evaluation.conformal` | Split-conformal 90 % intervals from a finished run's cached test outputs. |
| `evaluation.benchmark` | PP diagnostics and, optionally, nessai reference posteriors on the same injections. |
| `evaluation.nessai_comparison` | nessai nested sampling with a matched-filter likelihood vs the flow posterior. |
| `evaluation.zero_shot_eval` | Applies a trained model to another dataset with the original scaler. |
| `evaluation.aggregate_results` | Collects several runs into one CSV and Markdown table (manifest-driven). |
| `evaluation.time_inference` | Measures per-event inference time. |

Each module documents its options under `--help`; the experiment runbooks in `docs/experiments/`
show complete invocations.

## Model at a glance

```
x: [B, 16384] strain × 1e21
 → InceptionTime CNN (stem + 3 blocks, MaxPool /2 after each)  [B, 256, 2048]
 → linear projection to d_model, prepend [CLS], positional encoding  [B, 2049, d_model]
 → Transformer encoder  → [CLS] output  [B, d_model]
 → conditioning MLP  → context [B, context_dim]
 → conditional rational-quadratic spline coupling flow over θ  [B, 4]
```

| Setting | Code default | Reported runs |
|---|---|---|
| `d_model` / `n_heads` / `num_layers` / `dim_feedforward` | 512 / 8 / 6 / 1024 | 256 / 4 / 4 / 512 |
| `num_transforms` / `num_bins` / `tail_bound` | 10 / 16 / 5.0 | 32 / 32 / 5.0 |
| `context_dim`, `flow_hidden_dims`, `conditioning_hidden_dims` | 256, [256, 256], [512, 512] | same |

The point-estimate variant (`"architecture": "GraviBERT"`, MLP head, MC-dropout uncertainty) is
still selectable.

## Configuration files

A config is a JSON file with `dataset`, `wandb` (training hyperparameters live in
`wandb.hyperparameters`), `pretrain`, `experiment_name` and `output_dir`. The configs in
`configurations/` are the ones used for the reported runs; copy one as a starting point.
`wandb.hyperparameters` is read as a whole, so a key missing from the JSON falls back to the
default in the code that reads it, not to the dataclass defaults in `config/config.py`.
`dataset.target_params` sets the inferred parameters; `out_dim` and `target_names` are derived
from it. Set `wandb.use_wandb: false` to run without Weights & Biases.

## Running on a cluster

`examples/pbs/{generate_data,pretrain,finetune,evaluate}.sh` are PBS templates for steps 1 to 6.
Each activates the Python environment, changes to `parameter_inference/` and runs the commands
above; settings are variables at the top (override with `qsub -v VAR=value`, `RESUME=1` continues
an interrupted run). `finetune.sh` writes a per-job copy of the config with
`dataset.pretrained_model_path` set to the chosen weights. Adapt the resource lines, paths and
environment setup to your system.

---

*Written by Claude Code.*
