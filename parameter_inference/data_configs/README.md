# Data generation configuration files

Configuration files for the v3 waveform generator
(`parameter_inference/data_tools/generate_datasetv3.py` + `noise_data_gen_v3.py`).
Commands run from `parameter_inference/`.

## Datasets of the reported runs

| Dataset | Used by | Generation |
|---|---|---|
| `et_dataset_v3_300k` (ET-B, IMRPhenomD) | pretraining, main fine-tuning and scaling runs | CLI flags, seed 42 |
| `ligo_dataset_v3_30k` (aLIGO design PSD) | cross-PSD transfer | CLI flags, seed 43 |
| `seobnr_dataset_v4_36k` (SEOBNRv4; "v4" is the approximant) | cross-approximant transfer | `seobnr_v3_36k.json` |

```bash
# ET-B
python -m data_tools.generate_datasetv3 --n-samples 300000 --output data/et_dataset_v3_300k --seed 42
python -m data_tools.prepare_dataset --input_dir data/et_dataset_v3_300k \
    --output_dir data/splits_et_dataset_v3_300k --seed 42 --subsets 20000 50000 80000

# aLIGO
python -m data_tools.generate_datasetv3 --n-samples 30000 --output data/ligo_dataset_v3_30k --seed 43 \
    --sensitivity-file aLIGO_PSD.txt
python -m data_tools.prepare_dataset --input_dir data/ligo_dataset_v3_30k \
    --output_dir data/splits_ligo_dataset_v3_30k --seed 43 --subsets 1000 5000

# SEOBNRv4
python -m data_tools.generate_datasetv3 --config data_configs/seobnr_v3_36k.json --output data/seobnr_dataset_v4_36k
python -m data_tools.prepare_dataset --input_dir data/seobnr_dataset_v4_36k \
    --output_dir data/splits_seobnr_dataset_v4_36k --seed 45 --subsets 1000 5000
python -m data_tools.subsample_train_json --input data/splits_seobnr_dataset_v4_36k/train.json \
    --output_dir data/splits_seobnr_dataset_v4_36k --sizes 24000 --seed 42
```

`prepare_dataset` stores the absolute `--input_dir` in each index file, so generate the data at its
final location. `python -m data_tools.generate_datasetv3 --help` lists every parameter; a config
file sets the same fields as the CLI flags.

## Output structure

```
<output>/
├── h5/waveforms_batch_*.h5   # sharded waveforms, one group per event
├── sampled_parameters.csv    # drawn source parameters (before any gate)
├── metadata.csv              # per-event attributes of the delivered waveforms
└── generation_config.json    # configuration actually used
```
