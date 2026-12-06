#!/bin/bash
# Example PBS job: train GraviBERTFlow (fine-tune from pretrained weights or from scratch)
# and evaluate it on the test split.
#
# This is a template. Adapt the #PBS lines, the paths and the environment setup
# below to your cluster. Without a scheduler, run the python command at the
# bottom directly from parameter_inference/.
#
#   qsub examples/pbs/finetune.sh
#   qsub -v CONFIG=configurations/config_log_nopretrain_N300k.json,PRETRAINED= examples/pbs/finetune.sh   # from scratch
#   qsub -v RESUME=1 examples/pbs/finetune.sh        # continue from last_checkpoint.pth
#
#PBS -N gravibert_finetune
#PBS -l select=1:ncpus=4:mem=64gb:ngpus=1
#PBS -l walltime=48:00:00

# ── Adapt these ──────────────────────────────────────────────
REPO_DIR=${REPO_DIR:-"$HOME/transformer-parameter-inference"}   # this repository
VENV_DIR=${VENV_DIR:-"$REPO_DIR/.venv"}                         # Python environment
CONFIG=${CONFIG:-"configurations/config_log_pretrained_ema.json"}  # relative to parameter_inference/
# Encoder weights from pretrain.sh. Leave empty to use dataset.pretrained_model_path from the
# config as it is (or for configs with "pretrained": false).
PRETRAINED=${PRETRAINED-"experiments/pretrain_ema/best_pretrained_weights.pth"}
RESUME=${RESUME:-0}

source "$VENV_DIR/bin/activate"
cd "$REPO_DIR/parameter_inference" || exit 1
# Weights & Biases: export WANDB_API_KEY=... here, or run without it:
export WANDB_MODE=${WANDB_MODE:-disabled}   # "online" with an API key, "offline" for local logs

# Point the config at the pretrained weights by writing a per-job copy of it.
if [ -n "$PRETRAINED" ]; then
    JOB_CONFIG="experiments/job_configs/${PBS_JOBID:-local}_$(basename "$CONFIG")"
    mkdir -p "$(dirname "$JOB_CONFIG")"
    python - "$CONFIG" "$PRETRAINED" "$JOB_CONFIG" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
cfg["dataset"]["pretrained_model_path"] = sys.argv[2]
json.dump(cfg, open(sys.argv[3], "w"), indent=2)
EOF
    CONFIG="$JOB_CONFIG"
fi

ARGS=(--config "$CONFIG")
if [ "$RESUME" = "1" ]; then ARGS+=(--resume); fi
python main.py "${ARGS[@]}"
# Results: experiments/<experiment_name>/ (best.pth, training_log.csv, test_results/)
