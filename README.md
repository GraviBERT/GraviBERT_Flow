# GraviBERTFlow: foundation-model capabilities for gravitational-wave science

This is the PyTorch codebase for **GraviBERTFlow**, and is accompanied by the paper **"GraviBERTFlow: foundation-model capabilities for gravitational-wave science"**, by **Martin Benedikt** and **Ippocratis D. Saltas**.


**GraviBERTFlow** is to our knowledge the first demonstration of
**foundation-model capabilities** for gravitational-wave science: a single self-supervised
pretrained encoder that serves as the shared basis for multiple downstream analysis tasks,
without re-pretraining. 
An InceptionTime convolutional front end feeds a Transformer encoder
that turns a 4 s strain window into a context vector; task-specific he ads then convert that
context into posterior samples, class logits, or clean strain. The encoder is first pretrained
on unlabelled waveforms and then either fine-tuned, light-tuned, or kept entirely frozen
depending on the downstream task. GraviBERTFlow performs parameter inference with calibrated uncertainty through normalising flows. 

From the same set of weights (pretraining), the Teacher and Contrastive backbones support **six downstream capabilities**:

- **Bayesian parameter inference** (conditional neural spline flow, `nflows`), 3–16 % lower
  posterior-mean error across `(m1, m2, chi_eff, d_L)` and 5–19 % narrower 90 % credible
  intervals at conformally guaranteed coverage against a matched from-scratch training baseline, with
  Jensen–Shannon divergence 0.074 nat against `nessai` nested sampling at ~12× CPU speed-up.


- **Signal detection** from a **frozen linear probe**, AUC 0.98 with no fine-tuning (random
  init: 0.82).


- **Glitch classification**, AUC 0.985 ("Teacher" model)/ 0.999 ("Contrastive" model) separating glitch-only
  windows from simulated chirps; AUC 0.822 / 0.844 detecting a glitch on top of a chirp.


- **Glitch-robust inference** via light augmentation: clean-vs-glitched ΔNLL drops by one to
  two orders of magnitude without re-pretraining the backbone.


- **Waveform denoising** from the same encoder: fine-tuned head reaches mean overlap 0.94 at
  100 k training pairs (≈6–7× training-data reduction over from-scratch), and a frozen linear
  probe on the pretrained features matches a classical Wiener filter with no encoder update.


- **Cross-detector and cross-approximant transfer** — ET-B → Advanced LIGO and
  IMRPhenomD → SEOBNRv4 — preserves the pretraining advantage at every training-set size
  tested; the Contrastive backbone wins 25 / 27 paired-seed comparisons overall and dominates
  the data-scarce regime (N ≤ 5 k).


- **Real-event stress test** on public GWOSC strain of four GWTC-2.1 events: the
  aLIGO-fine-tuned Contrastive backbone recovers the LVK component-mass medians to within a
  few solar masses on the symmetric-mass events (GW150914, GW170814), without ever having
  been trained on real detector noise, precessing waveforms, higher-order modes or a coherent
  detector network.

![Capability matrix: six pretraining strategies × eight downstream axes](docs/capability_matrix_new.png)

**Architecture at a glance.**

```
strain window (4 s @ 4096 Hz)
      │
      ▼
InceptionTime feature extractor  ─┐
      │                           │  shared encoder,
      ▼                           │  pretrained without labels
Transformer encoder ([CLS])      ─┘
      │
      ├─────────► linear head  → signal / glitch / glitch-vs-chirp classification
      │
      ├─────────► ConvTranspose1d head → denoised strain
      │
      └─────────► conditioning MLP → conditional neural spline flow
                                            │
                                            ▼
                                     posterior samples over (m1, m2, chi_eff, d_L)
```

Five pretraining strategies are compared under matched optimisation (Standard legacy SNR10,
Standard legacy SNR30, Standard (same-data), Teacher with EMA target dynamics, and Contrastive
stacked on the Teacher), plus a no-pretrain Scratch baseline. All heads attach to the same
frozen or lightly-tuned encoder: no capability in the list above requires re-pretraining.

This repository is an adaptable **framework** rather than a fully-calibrated pipeline.
The training corpus uses waveform IMRPhenomD (optimised for speed) with aligned spins and no higher-order modes, single polarisation `h_+` with no antenna response, and single-detector inference on four parameters.
We do not aim to beat task-specific supervised estimators (the DINGO family being the natural
reference) on their own axis; we aim to show that one pretrained backbone can carry all of the
tasks above. Full scope, limitations and planned extensions (precessing waveforms with
higher-order modes, detector-response layer, coherent multi-detector inference, real-noise
fine-tuning) are in the paper's conclusions.

The earlier point-estimate model (`GraviBERT`, MLP regression head with MC dropout) is still
selectable with `"architecture": "GraviBERT"`. (See also Benedikt & Saltas, 2025.)

## Repository layout

All Python code lives in `parameter_inference/`. Run every command from that folder.
Tool packages (`data_tools/`, `evaluation/`, `probes/`) are invoked as
`python -m <pkg>.<tool>`; training entry points (`main.py`, `pretrain.py`) are plain scripts.

```
parameter_inference/
│
│  # training entry points
├── main.py                   supervised training / fine-tuning / test  (--train_only, --test_only, --resume)
├── pretrain.py               self-supervised pretraining
│
│  # library source
├── config/  models/  trainer/  dataset/  encoder_layer/  positional_encodings/  loss_functions/  utils/
│
│  # configs
├── configurations/           JSON configs: pretrain_*.json and config_*.json of the reported runs
├── data_configs/             generator configs (see data_configs/README.md)
│
│  # tools — invoked as `python -m <pkg>.<tool>`
├── data_tools/               generate_datasetv3, prepare_dataset, subsample_train_json,
│                             inject_glitches, make_aligo_psd, ...
├── evaluation/               pp_plot, benchmark, nessai_comparison, zero_shot_eval,
│                             conformal, time_inference, aggregate_results
├── probes/                   detection_probe, denoise_probe, denoise_random_head
│
│  # real-event and figure/notebook tooling
├── real_events/              GraviBERTFlow on public GWOSC strain (raw strain, matched-filter alignment)
├── visualizations/           figure scripts that read run outputs
├── notebooks/                paper_figures.ipynb: the paper's data figures from the run outputs
│
│  # misc
├── tests/                    unit tests (python tests/test_<name>.py)
├── ETB_PSD.txt, aLIGO_PSD.txt
└── requirements.txt, requirements-lock.txt

examples/                     smoke_test.sh (whole pipeline on tiny data, CPU) and pbs/ job templates
docs/                         pipeline.md (how to run, step by step), finetune_cookbook.md,
                              reproduce.md (paper tables/figures → configs and commands),
                              experiments/ (one runbook per experiment)
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r parameter_inference/requirements.txt
pip install nflows            # GraviBERTFlow
pip install pycbc lalsuite    # data generation, glitch injection, matched filters
pip install nessai corner     # nested-sampling benchmark only
```

A GPU with ≥ 40 GB of memory is recommended for training (batch size 90 in the provided configs);
the evaluation tools also run on a CPU.

**Reference environment.** The reported runs used one virtual environment on a Linux GPU cluster:

| Component | Version |
|---|---|
| Python | 3.11.11 (CPython, Debian 11, x86_64) |
| PyTorch | 2.10.0+cu128 (CUDA 12.8) |
| nflows | 0.14 |
| NumPy / SciPy | 2.4.2 / 1.17.1 |
| PyCBC / lalsuite | 2.10.0 / 7.26.4 |
| nessai | 0.15.2 |
| h5py / scikit-learn / pandas | 3.15.1 / 1.8.0 / 3.0.1 |

Its full `pip freeze` is `parameter_inference/requirements-lock.txt` (`pip install -r
requirements-lock.txt` on Linux x86_64 reproduces it). `requirements.txt` is the unpinned list for
new installs; the code also runs under Python 3.12.

## Quick start (command line)

To check an installation first, `bash examples/smoke_test.sh` runs the whole pipeline (data,
pretraining, fine-tuning, test, evaluation) on a few dozen waveforms on CPU in a few minutes; the
numbers it produces are meaningless, it only checks that every step runs.

All commands run from `parameter_inference/`. Lower `--n-samples` for a quick test; the config
paths stay the same.

```bash
cd parameter_inference

# 1. data: generate the ET-B dataset and split it into index files (no data copying)
python -m data_tools.generate_datasetv3 --n-samples 300000 --output data/et_dataset_v3_300k --seed 42
python -m data_tools.prepare_dataset --input_dir data/et_dataset_v3_300k \
    --output_dir data/splits_et_dataset_v3_300k --seed 42

# 2. self-supervised pretraining (EMA teacher)
python pretrain.py --config configurations/pretrain_ema.json --exp_dir experiments/pretrain_ema

# 3. fine-tuning with the flow head; the config reads the encoder from pretrained_weights/
mkdir -p pretrained_weights
cp experiments/pretrain_ema/best_pretrained_weights.pth pretrained_weights/
python main.py --config configurations/config_log_pretrained_ema.json

# 4. evaluation of the finished run
#    RUN is experiments/<experiment_name>, where <experiment_name> is the field of the same
#    name in the fine-tuning config above.
RUN=experiments/IPhenom_300k_dataset_pretrained_EMA_log
python -m evaluation.pp_plot --model_path $RUN/best.pth --data_path data/splits_et_dataset_v3_300k/test.json \
    --config configurations/config_log_pretrained_ema.json --num_injections 100
python -m evaluation.conformal --run_dir $RUN            # distribution-free 90 % intervals
```

Configs are JSON with three sections (`dataset`, `wandb.hyperparameters`, `pretrain`); see
`docs/pipeline.md` for what each step does and `docs/finetune_cookbook.md` for the fine-tuning
strategies (`encoder_lr_factor`, `freeze_encoder`).

**Weights & Biases.** The provided configs log to W&B. Without a W&B account, pick one of:

- `export WANDB_MODE=disabled` — no tracking.
- `export WANDB_MODE=offline` — local logs only (sync later with `wandb sync`).
- set `"use_wandb": false` in the config.

Without any of the above, an interactive run shows the W&B login dialog (option 3,
*"Don't visualize my results"*, continues offline). A **batch job without an API key will fail
at the login prompt**, so always set one of the three options above when submitting to a cluster.

Training outputs land in `experiments/<experiment_name>/` (`best.pth`, `training_log.csv`,
`test_results/` with `test_results.json`, `test_outputs_raw.npz`, `posterior_samples.npy` and the
calibration diagnostics).

## Reproducing the paper

`docs/reproduce.md` maps every table and figure of the paper to the configs and commands behind
it. `parameter_inference/notebooks/paper_figures.ipynb` redraws the data figures from the run
outputs (see the README in that folder for the expected input layout). The trained weights are
on Google Drive (next section); run outputs are not included.

## Trained weights

The pretrained encoders and the fine-tuned models of the paper (≈5 GB) are in the Google Drive
folder [**GraviBERTFlow_weights**](https://drive.google.com/drive/folders/1DohY0abCHoZrim5QVPkXk186zdrZ5a4l?usp=sharing).
Single folders can be downloaded on their own. `MANIFEST.json` in the folder lists every file with its size, md5 and sha256, and for every
run the name in the paper, the config and the encoder it was fine-tuned from; `README.txt`
describes the same layout.

```
GraviBERTFlow_weights/
├── README.txt, MANIFEST.json
├── pretrained_encoders/            best_pretrained_weights.pth (+ pretrain_config.json) of
│   ├── ema_teacher/                  EMA-teacher masked feature prediction (Teacher)
│   ├── contrastive/                  contrastive stage 2 on top of ema_teacher
│   ├── mae/                          masked prediction without the EMA teacher (Standard, same-data)
│   └── supervised_teacher/           encoder of the fine-tuned Teacher (SUP-init, cross-approximant)
├── et_main/<run>/                  Table I and II models (full ET-B training split)
├── et_scaling/<run>/               Fig. 1 training subsets 10k, 30k, 100k (the ≈200k points are the
│                                     full-split Teacher and Scratch runs in et_main/)
├── aligo_transfer/<run>/           Fig. 5, Tables A4, A5, A8 and the Sec. VI models
├── cross_approximant/<run>/        Tables A6 to A8 (SEOBNRv4, IMRPhenomD in-domain, mixed, SUP-init)
├── glitch_augmentation/<run>/      Tables A9 to A11
└── denoising/denoisers/            denoising-probe checkpoints den_<label>_best.pth (Fig. 4)
```

Every `<run>/` folder holds `best.pth`, `scaler_targets.joblib` and `training_config.json` and is
named after the run's `experiment_name`, so it can be copied unchanged into
`parameter_inference/experiments/`. Of the runs repeated with several seeds only seed 42 is
included, plus the three seed-271 aLIGO runs of Sec. VI.

```bash
cd parameter_inference

# fine-tune from a released encoder (the configs read pretrained_weights/)
mkdir -p pretrained_weights
cp <download>/pretrained_encoders/ema_teacher/best_pretrained_weights.pth pretrained_weights/
python main.py --config configurations/config_log_pretrained_ema.json

# test a released model on the ET-B test split (data from step 1 of the quick start)
cp -r <download>/et_main/IPhenom_300k_dataset_pretrained_EMA_log experiments/
python main.py --config experiments/IPhenom_300k_dataset_pretrained_EMA_log/training_config.json --test_only
python -m evaluation.pp_plot --model_path experiments/IPhenom_300k_dataset_pretrained_EMA_log/best.pth \
    --config experiments/IPhenom_300k_dataset_pretrained_EMA_log/training_config.json \
    --data_path data/splits_et_dataset_v3_300k/test.json --num_injections 100
```

To use a model on your own strain window in Python (from `parameter_inference/`):

```python
from evaluation.pp_plot import Config, FlowModelLoader, load_injection

run = "experiments/IPhenom_300k_dataset_pretrained_EMA_log"
cfg = Config.load_json(f"{run}/training_config.json")
flow = FlowModelLoader(f"{run}/best.pth", device="cpu", config=cfg, train_config=cfg)

# x: 4 s of strain at 4096 Hz (16,384 samples), not whitened, multiplied by 1e21, with the
# merger at sample 14,746 (3.6 s) as in the training data. Here: test event 0 of the split.
_, x, truth, _ = load_injection("data/splits_et_dataset_v3_300k/test.json", 0, 4096.0)
samples, log_probs, seconds = flow.get_posterior_samples(x, num_samples=1500)
# samples: [1500, 4] posterior samples of (m1 [M_sun], m2 [M_sun], chi_eff, d_L [Mpc])
```

The ET-B models expect ET-B noise and the `aligo_transfer/` models aLIGO noise (single
polarisation `h_+`, no detector response, as in the training data). The denoisers load with
`probes.denoise_probe` (`--mode pe_export --checkpoint <den_..._best.pth>`, see
`docs/experiments/denoising.md`).

`main.py --test_only` refits the target scaler on the training split named in the config and
overwrites `scaler_targets.joblib` with it. This reproduces the released scaler only with the
paper's training split (regenerated with the commands in `data_configs/README.md`); with other
data use `FlowModelLoader` or `evaluation.pp_plot`, which read the released scaler.

When it loads an encoder, `main.py` prints the md5 of the file; compare it with `MANIFEST.json`.
For Sec. VI, copy the run folders into `$REAL_EVENTS_DIR/checkpoints/` (`docs/reproduce.md`).

**Teacher checkpoint.** Two Teacher checkpoints are relevant:

- **Paper Tables I and II** report test NLL **−2.135** on the 25,478-event test set. These
  come from an **earlier checkpoint** (epoch 76) of the same configuration whose weights were
  not kept.
- **The released checkpoint** `et_main/IPhenom_300k_dataset_pretrained_EMA_log` is a
  **re-run** of the same configuration, epoch 68, with test NLL **−1.973**. This is the
  checkpoint behind every downstream Teacher evaluation in the paper (Table III, the
  cross-approximant and glitch evaluations, the supervised-encoder cross-approximant row and
  the Sec. VI real-event analysis).

The paper notes this split in the captions of Tables I and II. Numbers derived from the
released checkpoint may therefore differ slightly from the Tables I / II row values.

The Standard (SNR10) and (SNR30) runs do not currently ship `scaler_targets.joblib`; it will
be added to the Google Drive folder later. In the meantime, `main.py` and `evaluation.pp_plot`
refit the target scaler from the training split named in the config, so the two runs can still
be evaluated — only the scaler will be refit rather than loaded. The fixed-SNR encoders
themselves come from an earlier version of the pipeline and are not included in this release.

## Running on a cluster

`examples/pbs/` contains PBS job templates for the four steps above
(`generate_data.sh`, `pretrain.sh`, `finetune.sh`, `evaluate.sh`). They only activate the Python
environment and call the same commands; adapt the resource lines, paths and environment setup to
your system. The experiment runbooks in `docs/experiments/` list the commands for each experiment.

Minimal example — submit the EMA pretraining job on a PBS cluster:

```bash
export WANDB_MODE=offline            # see the "Weights & Biases" note above
qsub examples/pbs/pretrain.sh
```

Other schedulers (Slurm, LSF) can reuse the same script bodies; only the resource directives at
the top of each `.sh` file need to be rewritten.
