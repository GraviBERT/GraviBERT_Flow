#!/bin/bash
# Smoke test: the whole pipeline on a tiny dataset, on CPU, in a few minutes.
#
# Generates a few dozen waveforms, splits them, pretrains the encoder for one epoch,
# fine-tunes GraviBERTFlow for one epoch, tests it and runs the PP-plot and conformal
# evaluation. It checks that the installation works and that the steps connect
# (configs, paths, hand-over of the pretrained weights, evaluation of the outputs).
# The numbers it produces are meaningless: one epoch on a few dozen waveforms.
#
# The tiny configs are derived at run time from configurations/pretrain_ema.json and
# configurations/config_log_pretrained_ema.json; only the data paths, the number of
# epochs, the batch size and the number of posterior samples change.
#
# Run from any directory, inside the Python environment of the project (needs pycbc
# and nflows; no GPU, no W&B account):
#
#   bash examples/smoke_test.sh
#   N_SAMPLES=100 WORK=/tmp/gravibert_smoke bash examples/smoke_test.sh
#
# WORK must be a new directory or the output of an earlier smoke test (it is emptied).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK=${WORK:-"$REPO_DIR/smoke_test_output"}   # everything the test writes goes here
N_SAMPLES=${N_SAMPLES:-60}                     # generated waveforms (a few are cut by the generator)
export WANDB_MODE=${WANDB_MODE:-disabled}
MARKER=".gravibert_smoke_test"

fail() { echo "FAILED: $*"; exit 1; }

case "$WORK" in /*) ;; *) WORK="$PWD/$WORK" ;; esac   # relative to where the script was called
[ "$N_SAMPLES" -ge 40 ] 2>/dev/null || fail "N_SAMPLES must be at least 40 (got '$N_SAMPLES')"
command -v python > /dev/null || fail "no 'python' on PATH; activate the project environment first"
python -c "import torch, nflows, pycbc" 2> /dev/null \
    || fail "python cannot import torch, nflows and pycbc; activate the project environment first"

# Never delete a directory this script did not create.
if [ -e "$WORK" ] && [ ! -f "$WORK/$MARKER" ] && [ -n "$(ls -A "$WORK" 2> /dev/null)" ]; then
    fail "$WORK exists and is not a smoke-test output directory; choose another WORK"
fi
rm -rf "$WORK"
mkdir -p "$WORK/logs"
touch "$WORK/$MARKER"

cd "$REPO_DIR/parameter_inference"
START=$SECONDS

run() {  # run <step name> <command...>: log to $WORK/logs/, print the log tail on failure
    local name=$1; shift
    local t0=$SECONDS
    printf '  %-34s' "$name"
    if "$@" > "$WORK/logs/$name.log" 2>&1; then
        echo "ok ($((SECONDS - t0)) s)"
    else
        echo "FAILED (log: $WORK/logs/$name.log)"
        tail -n 30 "$WORK/logs/$name.log"
        exit 1
    fi
}

echo "GraviBERTFlow smoke test -> $WORK"

run 1_generate_data python -m data_tools.generate_datasetv3 \
    --n-samples "$N_SAMPLES" --output "$WORK/data" --seed 0
run 2_split python -m data_tools.prepare_dataset \
    --input_dir "$WORK/data" --output_dir "$WORK/splits" --seed 0

# Tiny configs derived from the reported ones.
run 3_write_configs python - "$WORK" <<'EOF'
import json, sys
w = sys.argv[1]
paths = {"simGWpath": f"{w}/splits/train.json", "val_path": f"{w}/splits/val.json",
         "test_path": f"{w}/splits/test.json", "batch_size": 4, "num_workers": 0}
p = json.load(open("configurations/pretrain_ema.json"))
p["dataset"].update(paths)
p["pretrain"].update(epochs=1, batch_size=4)
p["experiment_name"] = "smoke pretrain"
json.dump(p, open(f"{w}/smoke_pretrain.json", "w"), indent=2)
f = json.load(open("configurations/config_log_pretrained_ema.json"))
f["dataset"].update(paths, pretrained_model_path=f"{w}/pretrain/best_pretrained_weights.pth")
f["wandb"]["hyperparameters"].update(epochs=1, num_posterior_samples=300)
f["experiment_name"] = "smoke finetune"
json.dump(f, open(f"{w}/smoke_finetune.json", "w"), indent=2)
EOF

run 4_pretrain python pretrain.py --config "$WORK/smoke_pretrain.json" --exp_dir "$WORK/pretrain"
run 5_finetune_and_test python main.py --config "$WORK/smoke_finetune.json" \
    --output_dir "$WORK/experiments"
RUN="$WORK/experiments/smoke_finetune"
run 6_pp_plot python -m evaluation.pp_plot --model_path "$RUN/best.pth" \
    --data_path "$WORK/splits/test.json" --config "$WORK/smoke_finetune.json" \
    --num_injections 3 --num_posterior_samples 200 --device cpu \
    --output_dir "$RUN/pp_plot_results"
run 7_conformal python -m evaluation.conformal --run_dir "$RUN"

for f in pretrain/best_pretrained_weights.pth experiments/smoke_finetune/best.pth \
         experiments/smoke_finetune/test_results/test_results.json \
         experiments/smoke_finetune/pp_plot_results/pp_summary.json; do
    [ -f "$WORK/$f" ] || fail "missing $WORK/$f"
done
# The fine-tuning run must have loaded exactly the encoder written by step 4.
WEIGHTS_MD5=$(python -c "import hashlib, sys; print(hashlib.md5(open(sys.argv[1], 'rb').read()).hexdigest())" \
    "$WORK/pretrain/best_pretrained_weights.pth")
grep -q "md5: *$WEIGHTS_MD5" "$WORK/logs/5_finetune_and_test.log" \
    || fail "the fine-tuning log does not show the encoder from the pretraining step being loaded"

echo "Smoke test passed in $(( (SECONDS - START) / 60 )) min. Outputs and logs: $WORK"
