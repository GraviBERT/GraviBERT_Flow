#!/bin/bash
# Example PBS job: calibration diagnostics of a finished run.
#
# This is a template. Adapt the #PBS lines, the paths and the environment setup
# below to your cluster. Without a scheduler, run the python commands at the
# bottom directly from parameter_inference/.
#
#   qsub -v RUN_DIR=experiments/<run>,CONFIG=configurations/<config>.json examples/pbs/evaluate.sh
#
#PBS -N gravibert_evaluate
#PBS -l select=1:ncpus=8:mem=32gb
#PBS -l walltime=12:00:00

# ── Adapt these ──────────────────────────────────────────────
REPO_DIR=${REPO_DIR:-"$HOME/transformer-parameter-inference"}   # this repository
VENV_DIR=${VENV_DIR:-"$REPO_DIR/.venv"}                         # Python environment
RUN_DIR=${RUN_DIR:?set RUN_DIR=experiments/<run>}               # output directory of main.py
CONFIG=${CONFIG:?set CONFIG to the training config of the run}
TEST_PATH=${TEST_PATH:-"data/splits_et_dataset_v3_300k/test.json"}
NUM_INJECTIONS=${NUM_INJECTIONS:-100}
DEVICE=${DEVICE:-cpu}

source "$VENV_DIR/bin/activate"
cd "$REPO_DIR/parameter_inference" || exit 1

# PP plots and KS statistics on random test injections
python -m evaluation.pp_plot --model_path "$RUN_DIR/best.pth" --data_path "$TEST_PATH" \
    --config "$CONFIG" --num_injections "$NUM_INJECTIONS" --device "$DEVICE" \
    --output_dir "$RUN_DIR/pp_plot_results"

# Split-conformal intervals from the cached test outputs (needs test_results/posterior_samples.npy)
python -m evaluation.conformal --run_dir "$RUN_DIR"
