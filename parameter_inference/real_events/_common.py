"""Shared constants and helpers for running GraviBERTFlow on GWOSC strain.

Import this module first in every real_events script: it imports pp_plot, which
installs the sys.modules shim needed to unpickle the target scalers.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)  # parameter_inference/
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)

from evaluation import pp_plot as pp  # noqa: E402  (scaler shim + FlowModelLoader)
from data_tools.inject_glitches import (  # noqa: E402  (training window constants)
    DT,
    FS,
    N_SAMPLES,
    PEAK_IDX,
)

from pycbc.filter import highpass as _pycbc_highpass  # noqa: E402
from pycbc.types import TimeSeries  # noqa: E402

__all__ = [
    "pp", "DT", "FS", "N_SAMPLES", "PEAK_IDX",
    "SCALE", "F_HP", "SEG_S", "SEG_N",
    "ANALYSIS_ROOT", "CACHE_DIR", "CKPT_DIR", "DESIGN_PSD_FILE", "ET_PSD_FILE",
    "MODELS", "load_manifest", "load_model",
    "highpass_like_generator", "to_flow_input", "draw_posterior",
]

SCALE = 1e21          # dataset.py: waveform * 1e21
F_HP = 10.0           # noise_data_gen_v3: f_cutoff -> highpass corner
SEG_S = 64.0          # analysis segment length (PSD estimate + matched-filter trigger)
SEG_N = int(SEG_S * FS)

# Working directory for downloaded strain (cache/), model checkpoints
# (checkpoints/<slug>/ with best.pth + training_config.json + scaler) and all
# outputs. Override with the REAL_EVENTS_DIR environment variable.
ANALYSIS_ROOT = os.environ.get(
    "REAL_EVENTS_DIR", os.path.join(PKG_DIR, "real_events_output")
)
CACHE_DIR = os.path.join(ANALYSIS_ROOT, "cache")
CKPT_DIR = os.path.join(ANALYSIS_ROOT, "checkpoints")
DESIGN_PSD_FILE = os.path.join(PKG_DIR, "aLIGO_PSD.txt")
ET_PSD_FILE = os.path.join(PKG_DIR, "ETB_PSD.txt")

# Checkpoint directory name under CKPT_DIR -> (family, PSD file the model was
# trained on).
MODELS = {
    "LIGO_transfer_contrastive_N24k_seed271": ("ligo", DESIGN_PSD_FILE),
    "LIGO_transfer_EMA_N24k_seed271": ("ligo", DESIGN_PSD_FILE),
    "LIGO_scratch_N24k_seed271": ("ligo", DESIGN_PSD_FILE),
    "IPhenom_300k_dataset_pretrained_EMA_log": ("et", ET_PSD_FILE),
}
LIGO_MODELS = [k for k, v in MODELS.items() if v[0] == "ligo"]


def load_manifest():
    with open(os.path.join(HERE, "events.json")) as f:
        return json.load(f)


def load_model(slug: str, device: str = "cpu"):
    """FlowModelLoader for a checkpoint under CKPT_DIR/<slug>/ (best.pth + scaler + config)."""
    d = os.path.join(CKPT_DIR, slug)
    ckpt = os.path.join(d, "best.pth")
    cfg_path = os.path.join(d, "training_config.json")
    if not (os.path.isfile(ckpt) and os.path.isfile(cfg_path)):
        raise FileNotFoundError(f"missing best.pth/training_config.json under {d}")
    cfg = pp.Config.load_json(cfg_path)
    loader = pp.FlowModelLoader(ckpt, device=device, config=cfg, train_config=cfg)
    if loader.scaler_y is None:
        raise RuntimeError(f"{slug}: scaler not found — refusing to run in normalised space")
    loader.model.eval()
    return loader


def highpass_like_generator(x: np.ndarray, f_cut: float = F_HP) -> np.ndarray:
    """``pycbc.filter.highpass`` with the generator's defaults (Butterworth order 8, attn 0.1)."""
    ts = TimeSeries(np.asarray(x, dtype=np.float64), delta_t=DT)
    return np.array(_pycbc_highpass(ts, f_cut))


def to_flow_input(window: np.ndarray) -> np.ndarray:
    w = np.asarray(window, dtype=np.float64)
    if w.shape != (N_SAMPLES,):
        raise ValueError(f"window must have shape ({N_SAMPLES},), got {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError("window contains NaN/Inf")
    return (w * SCALE).astype(np.float32)


def draw_posterior(loader, flow_input: np.ndarray, num_samples: int = 1500):
    """(samples[S,4] physical units [m1, m2, chi_eff, d_Mpc], log_probs[S] scaler space, seconds)."""
    return loader.get_posterior_samples(flow_input, num_samples)
