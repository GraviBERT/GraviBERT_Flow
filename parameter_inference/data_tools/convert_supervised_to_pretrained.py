"""Convert a full supervised checkpoint into pretrained-weights format.

For the supervised-init transfer arm of the cross-approximant experiment:
extracts the encoder backbone (feature_extractor, projection,
transformer_encoder, pos_encoder.pe) from a full model `best.pth` (a flat
state_dict of GraviBERTFlow) and saves it in the exact dict layout produced by
trainer/pretrainer.py `_save_best_weights`, so main.py's pretrained-loading
path consumes it unchanged.

The cls_token is deliberately NOT exported: the EMA (SSL) weights transfer the
encoder only, and the supervised-init arm must transfer the same components to
stay comparable.

Usage:
  python -m data_tools.convert_supervised_to_pretrained \
      --checkpoint experiments/IPhenom_300k_dataset_pretrained_EMA_log/best.pth \
      --output experiments/supervised_encoder_weights/best_pretrained_weights.pth
"""

import argparse
import os

import torch

COMPONENTS = ["feature_extractor", "projection", "transformer_encoder"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="full model best.pth")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    shared = {}
    for comp in COMPONENTS:
        prefix = comp + "."
        sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if not sub:
            raise KeyError(
                f"no keys with prefix {prefix!r} in {args.checkpoint} "
                f"(sample keys: {list(state)[:5]})"
            )
        shared[comp] = sub
        print(f"{comp}: {len(sub)} tensors")

    pe_key = "pos_encoder.pe"
    if pe_key in state:
        shared[pe_key] = state[pe_key]
        print(f"{pe_key}: shape {tuple(state[pe_key].shape)}")
    else:
        # non-persistent tables and rope/none encodings carry no PE state
        print(f"{pe_key}: not in checkpoint, skipping")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    torch.save(shared, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
