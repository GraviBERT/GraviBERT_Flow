#!/bin/bash
# Example PBS job: self-supervised pretraining of the encoder.
#
# This is a template. Adapt the #PBS lines, the paths and the environment setup
# below to your cluster. Without a scheduler, run the python command at the
# bottom directly from parameter_inference/.
#
#   qsub examples/pbs/pretrain.sh
#   qsub -v CONFIG=configurations/pretrain_mae.json,EXP_DIR=experiments/pretrain_mae examples/pbs/pretrain.sh
#   qsub -v RESUME=1 examples/pbs/pretrain.sh        # continue from last_checkpoint.pth
#
#PBS -N gravibert_pretrain
#PBS -l select=1:ncpus=4:mem=64gb:ngpus=1
#PBS -l walltime=48:00:00

# ── Adapt these ──────────────────────────────────────────────
REPO_DIR=${REPO_DIR:-"$HOME/transformer-parameter-inference"}   # this repository
VENV_DIR=${VENV_DIR:-"$REPO_DIR/.venv"}                         # Python environment
CONFIG=${CONFIG:-"configurations/pretrain_ema.json"}            # relative to parameter_inference/
EXP_DIR=${EXP_DIR:-"experiments/pretrain_ema"}                  # output directory
RESUME=${RESUME:-0}

source "$VENV_DIR/bin/activate"
cd "$REPO_DIR/parameter_inference" || exit 1
# Weights & Biases: export WANDB_API_KEY=... here, or run without it:
export WANDB_MODE=${WANDB_MODE:-disabled}   # "online" with an API key, "offline" for local logs

ARGS=(--config "$CONFIG" --exp_dir "$EXP_DIR")
if [ "$RESUME" = "1" ]; then ARGS+=(--resume); fi
python pretrain.py "${ARGS[@]}"
# Result: $EXP_DIR/best_pretrained_weights.pth
