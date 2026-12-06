#!/bin/bash
# Example PBS job: generate a v3 training dataset and split it into index files.
#
# This is a template. Adapt the #PBS lines, the paths and the environment setup
# below to your cluster. Without a scheduler, run the two python commands at the
# bottom directly from parameter_inference/.
#
#   qsub examples/pbs/generate_data.sh
#   qsub -v N_SAMPLES=30000,OUTPUT=data/ligo_dataset_v3_30k,SEED=43,PSD=aLIGO_PSD.txt examples/pbs/generate_data.sh
#
#PBS -N gravibert_data
#PBS -l select=1:ncpus=8:mem=32gb
#PBS -l walltime=24:00:00

# ── Adapt these ──────────────────────────────────────────────
REPO_DIR=${REPO_DIR:-"$HOME/transformer-parameter-inference"}   # this repository
VENV_DIR=${VENV_DIR:-"$REPO_DIR/.venv"}                         # Python environment (needs pycbc)
N_SAMPLES=${N_SAMPLES:-300000}
OUTPUT=${OUTPUT:-"data/et_dataset_v3_300k"}                     # relative to parameter_inference/
SEED=${SEED:-42}
PSD=${PSD:-"ETB_PSD.txt"}                                       # ETB_PSD.txt or aLIGO_PSD.txt

source "$VENV_DIR/bin/activate"
cd "$REPO_DIR/parameter_inference" || exit 1

python -m data_tools.generate_datasetv3 \
    --n-samples "$N_SAMPLES" --output "$OUTPUT" --seed "$SEED" \
    --sensitivity-file "$PSD" --batch-size 5000 || exit 1

# train/val/test index files (80/10/10) next to the dataset: data/splits_<name>/
python -m data_tools.prepare_dataset \
    --input_dir "$OUTPUT" \
    --output_dir "$(dirname "$OUTPUT")/splits_$(basename "$OUTPUT")" \
    --seed "$SEED"
