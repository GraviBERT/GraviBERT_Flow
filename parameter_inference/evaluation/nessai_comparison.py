"""
Posterior Comparison Script: GraviBERTFlow vs nessai (Standalone Version)

Runs nessai nested sampling on test set injections from the GraviBERTFlow
training pipeline, then overlays both posteriors in corner plots.

This is a self-contained script that does NOT depend on local codebase imports.
Only depends on: standard library + pip-installable packages
(torch, numpy, h5py, matplotlib, corner, joblib, nflows, scikit-learn, pycbc, nessai).

Usage:
    python -m evaluation.nessai_comparison \
        --model_path /path/to/best.pth \
        --data_path /path/to/test.h5 \
        --config /path/to/config.json \
        --et_psd_file /path/to/ETB_PSD.txt \
        --sample_indices 0 1 2 \
        --nlive 500
"""

# ===========================================================================
# Imports
# ===========================================================================

import argparse
import json
import logging
import math
import os
import random
import sys
import time

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import h5py
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

# nflows (pip install nflows)
from nflows.distributions.normal import ConditionalDiagonalNormal, StandardNormal
from nflows.flows.base import Flow
from nflows.nn.nets import ResidualNet
from nflows.transforms.autoregressive import (
    MaskedPiecewiseRationalQuadraticAutoregressiveTransform,
)
from nflows.transforms.base import CompositeTransform
from nflows.transforms.coupling import PiecewiseRationalQuadraticCouplingTransform
from nflows.transforms.normalization import BatchNorm
from nflows.transforms.permutations import RandomPermutation, ReversePermutation
from scipy.interpolate import interp1d

try:
    import corner
except ImportError:
    raise ImportError("Please install corner: pip install corner")

# PyCBC
# nessai
from nessai.flowsampler import FlowSampler
from nessai.model import Model as NessaiModel
from pycbc.filter import matched_filter, sigmasq
from pycbc.types import FrequencySeries, TimeSeries
from pycbc.waveform import get_fd_waveform, get_td_waveform

# Suppress excessive logging
logging.getLogger("nessai").setLevel(logging.WARNING)
logging.getLogger("glasflow").setLevel(logging.WARNING)
logging.getLogger("torch").setLevel(logging.WARNING)


# ===========================================================================
# Inlined Config Classes (from config/config.py)
# ===========================================================================


@dataclass
class DatasetConfig:
    name: str = "Datasetnoise"
    simGWpath: str = "splits/train.json"
    val_path: str = "splits/val.json"
    test_path: str = "splits/test.json"
    output_dir: str = "newapprox_training_from_scratch"
    shuffle: bool = True
    batch_size: int = 250
    num_workers: int = 0
    pin_memory: bool = False
    pretrained: bool = True
    pretrained_model_path: str = "mae_snr10_100000/best_pretrained_weights.pth"
    test_size: float = 0.1
    test_ratio: float = 0.1 / 0.9
    seed: int = 42
    t_samples: int = 16384
    # v4: PE table sized by the longest window class (None = t_samples)
    t_samples_max: int = None
    length_classes: list = None
    normalize: bool = True
    min_max: bool = False
    scale_targets: bool = True
    log_distance: bool = False
    logit_boundary: bool = False
    lazy_loading: bool = False
    lazy_data_root: str = ""
    target_params: Optional[List[str]] = None


@dataclass
class WandBConfig:
    project: str = "GraviBERTFlow-testing"
    entity: str = "default_entity"
    log_interval: int = 10
    use_wandb: bool = True
    hyperparameters: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.hyperparameters = {
            "architecture": "GraviBERTFlow",
            "lr": 5e-5,
            "epochs": 120,
            "loss_function": "NLL",
            "loss_w": [1.0, 1.0, 1.0, 1.0],
            "huber_delta": 0.1,
            "optimizer": "AdamW",
            "momentum": 0.9,
            "weight_decay": 0.01,
            "scheduler": "CosineWithWarmup",
            "scheduler_gamma": 0.9,
            "scheduler_step_size": 10,
            "warmup_ratio": 0.1,
            "min_lr_ratio": 0.01,
            "total_steps": None,
            "early_stopping_patience": None,
            "accumulation_steps": 1,
            "log_interval": 10,
            "visualize": False,
            "use_test_loader": True,
            "target_names": ["mass1", "mass2", "chi_eff", "distance"],
            # Encoder
            "encoding": "sinusoidal",
            "num_layers": 6,
            "dim_feedforward": 1024,
            "n_heads": 8,
            "seq_len": 4096,
            "d_model": 512,
            "dropout": 0.2,
            "input_size": 1,
            "out_dim": 4,
            "activation": "gelu",
            "feature_extractor": "Inception time network",
            # Mass regression head
            "hidden_dims": [64],
            "mass_constraint": "raw",
            # Inception time
            "initial_conv_out_channels": 64,
            "num_blocks": 3,
            "modules_per_block": 3,
            "bottleneck_channels_module": 32,
            "filters_per_branch_module": [32, 48, 64],
            "kernel_sizes_module": [10, 20, 40],
            "downsample_stride": 2,
            "downsample_kernel": 2,
            # flows
            "num_transforms": 10,
            "num_bins": 16,
            "tail_bound": 5.0,
            "context_dim": 256,
            "flow_hidden_dims": [256, 256],
            "conditioning_hidden_dims": [512, 512],
            "type": "coupling",
            "details": "",
            "filters": "time domain",
        }

    def update_from_dataset(self, dataset_config: DatasetConfig):
        self.hyperparameters.update(
            {
                "t_samples": dataset_config.t_samples,
                "batch_size": dataset_config.batch_size,
                "seed": dataset_config.seed,
                "normalize": dataset_config.normalize,
                "min_max": dataset_config.min_max,
                "name": dataset_config.name,
                "seq_len": dataset_config.t_samples,
            }
        )


@dataclass
class PretrainConfig:
    project: str = "GraviBERTFlow-testing"
    pretrain_output_dir: str = "pretraining"
    epochs: int = 200
    batch_size: int = 256
    lr: float = 1e-4
    masking_ratio: float = 0.15
    mask_segment_len: int = 32


@dataclass
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)

    experiment_name: str = "First NF testing, large SNR10 dataset, pretrained, 5e-3lr"
    output_dir: str = "experiments"

    def __post_init__(self):
        self.wandb.update_from_dataset(self.dataset)

    def to_dict(self):
        return {
            "dataset": self.dataset.__dict__,
            "wandb": {
                "project": self.wandb.project,
                "entity": self.wandb.entity,
                "log_interval": self.wandb.log_interval,
                "use_wandb": self.wandb.use_wandb,
                "hyperparameters": self.wandb.hyperparameters,
            },
            "pretrain": self.pretrain.__dict__,
            "experiment_name": self.experiment_name,
            "output_dir": self.output_dir,
        }

    def save_json(self, filename=None):
        if filename is None:
            os.makedirs(self.output_dir, exist_ok=True)
            filename = os.path.join(self.output_dir, f"{self.experiment_name}.json")
        with open(filename, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return filename

    @classmethod
    def load_json(cls, filename):
        with open(filename, "r") as f:
            config_dict = json.load(f)

        dataset_config = DatasetConfig(**config_dict.get("dataset", {}))

        wandb_dict = config_dict.get("wandb", {})
        wandb_config = WandBConfig(
            project=wandb_dict.get("project", "test_model"),
            entity=wandb_dict.get("entity", "default_entity"),
            log_interval=wandb_dict.get("log_interval", 10),
            use_wandb=wandb_dict.get("use_wandb", True),
        )
        wandb_config.hyperparameters = wandb_dict.get("hyperparameters", {})

        # Drop unknown keys so configs saved by newer training code (use_ema, deep_teacher,
        # use_contrastive, ema_momentum, ...) stay loadable by this inlined PretrainConfig.
        _pretrain = {
            k: v
            for k, v in (config_dict.get("pretrain", {}) or {}).items()
            if k in PretrainConfig.__dataclass_fields__
        }
        pretrain_config = PretrainConfig(**_pretrain)

        config = cls(
            dataset=dataset_config,
            wandb=wandb_config,
            pretrain=pretrain_config,
            experiment_name=config_dict.get("experiment_name", "default_experiment"),
            output_dir=config_dict.get("output_dir", "configurations"),
        )
        return config

    def update_hyperparameter(self, key, value):
        self.wandb.hyperparameters[key] = value
        if key == "t_samples" and hasattr(self.dataset, "t_samples"):
            self.dataset.t_samples = value
            self.wandb.hyperparameters["seq_len"] = value
        elif key == "seq_len" and hasattr(self.dataset, "t_samples"):
            self.dataset.t_samples = value


def get_default_config():
    return Config()


# ===========================================================================
# Inlined Positional Encodings (from positional_encodings/encodings.py)
# ===========================================================================


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x, has_cls=True):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 100):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Parameter(torch.empty(max_len, 1, d_model))
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x, has_cls=True):
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class EndAlignedPositionalEncoding(nn.Module):
    """Sinusoidal PE indexed from the END of the table; row 0 reserved for CLS.

    Mirrors positional_encodings/encodings.py (see there for rationale).
    """

    def __init__(self, d_model, total_len, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.max_content = total_len - 1
        position = torch.arange(0, total_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(total_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x, has_cls=True):
        content_len = x.size(1) - int(has_cls)
        if content_len > self.max_content:
            raise ValueError(
                f"content length {content_len} exceeds the end-aligned PE table "
                f"({self.max_content})"
            )
        start = 1 + self.max_content - content_len
        content_pe = self.pe[:, start:1 + self.max_content]
        if has_cls:
            x = x + torch.cat((self.pe[:, :1], content_pe), dim=1)
        else:
            x = x + content_pe
        return self.dropout(x)


class NullPositionalEncoding(nn.Module):
    """Identity PE (for 'rope' and 'none'); deliberately has no `pe` attribute."""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, has_cls=True):
        return self.dropout(x)


# ===========================================================================
# Inlined RoPE encoder stack (from encoder_layer/encoder.py)
# ===========================================================================


def build_rope_cache(head_dim, max_positions, base=160000.0):
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = torch.arange(max_positions, dtype=torch.float32).unsqueeze(1) * inv_freq
    return torch.cos(angles), torch.sin(angles)


def _rotate_half(x, cos, sin):
    x1, x2 = x[..., : x.size(-1) // 2], x[..., x.size(-1) // 2 :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class RoPESelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.constant_(self.in_proj_bias, 0.0)
        nn.init.constant_(self.out_proj.bias, 0.0)

    def forward(self, x, cos, sin, key_padding_mask=None, num_prefix_tokens=1):
        batch, seq_len, d_model = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        p = num_prefix_tokens
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        q = torch.cat((q[:, :, :p], _rotate_half(q[:, :, p:].float(), cos, sin).to(q.dtype)), dim=2)
        k = torch.cat((k[:, :, :p], _rotate_half(k[:, :, p:].float(), cos, sin).to(k.dtype)), dim=2)
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = ~key_padding_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(batch, seq_len, d_model)
        return self.out_proj(out)


class RoPEEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dim_feedforward, dropout=0.0):
        super().__init__()
        self.self_attn = RoPESelfAttention(d_model, n_heads, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, src, cos, sin, src_key_padding_mask=None, num_prefix_tokens=1):
        attn = self.self_attn(src, cos, sin, src_key_padding_mask, num_prefix_tokens)
        src = self.norm1(src + self.dropout1(attn))
        ff = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(ff))
        return src


class RoPETransformerEncoder(nn.Module):
    """Mirrors encoder_layer/encoder.py — state-dict compatible with
    nn.TransformerEncoder; content positions end-aligned by default."""

    def __init__(self, num_layers, d_model, n_heads, dim_feedforward, dropout,
                 max_content_len, rope_base=160000.0):
        super().__init__()
        self.layers = nn.ModuleList([
            RoPEEncoderLayer(d_model, n_heads, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.rope_base = float(rope_base)
        cos, sin = build_rope_cache(d_model // n_heads, max_content_len, rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=False,
                num_prefix_tokens=1, pos_offset=None):
        if mask is not None:
            raise ValueError("RoPETransformerEncoder does not support attn_mask")
        content_len = src.size(1) - num_prefix_tokens
        if pos_offset is None:
            pos_offset = self.rope_cos.size(0) - content_len
        if pos_offset < 0 or pos_offset + content_len > self.rope_cos.size(0):
            raise ValueError(
                f"content length {content_len} (+offset {pos_offset}) exceeds "
                f"the RoPE cache ({self.rope_cos.size(0)})"
            )
        cos = self.rope_cos[pos_offset:pos_offset + content_len]
        sin = self.rope_sin[pos_offset:pos_offset + content_len]
        if src_key_padding_mask is not None and not src_key_padding_mask.any():
            src_key_padding_mask = None
        for layer in self.layers:
            src = layer(src, cos, sin, src_key_padding_mask, num_prefix_tokens)
        return src


def get_positional_encoding(encoding_type, d_model, dropout, seq_len):
    et = encoding_type.lower()
    if et == "learnable":
        return LearnablePositionalEncoding(d_model, dropout, seq_len)
    if et == "sinusoidal":
        return PositionalEncoding(d_model, seq_len)
    if et == "sinusoidal_end":
        return EndAlignedPositionalEncoding(d_model, seq_len)
    if et in ("rope", "none"):
        return NullPositionalEncoding()
    raise ValueError(f"Unknown positional encoding: {encoding_type!r}")


def build_transformer_encoder(encoding_type, d_model, n_heads, dim_feedforward,
                              dropout, num_layers, max_content_len,
                              rope_base=160000.0):
    if encoding_type.lower() == "rope":
        return RoPETransformerEncoder(
            num_layers, d_model, n_heads, dim_feedforward, dropout,
            max_content_len, rope_base,
        )
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
    )
    return nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=num_layers)


def run_transformer_encoder(encoder, x, src_key_padding_mask=None,
                            num_prefix_tokens=1):
    if isinstance(encoder, RoPETransformerEncoder):
        return encoder(x, src_key_padding_mask=src_key_padding_mask,
                       num_prefix_tokens=num_prefix_tokens)
    return encoder(x, src_key_padding_mask=src_key_padding_mask)


# ===========================================================================
# Inlined Model Classes (from models/encoder_transformer.py)
# ===========================================================================


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_activation_function(activation_name):
    activations = {
        "relu": nn.ReLU(),
        "gelu": nn.GELU(),
        "leaky_relu": nn.LeakyReLU(),
        "sigmoid": nn.Sigmoid(),
        "selu": nn.SELU(),
        "elu": nn.ELU(),
    }
    return activations.get(activation_name.lower(), nn.ReLU())


class ConditioningNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list = [256, 256],
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = []
        dims = [input_dim] + hidden_dims + [output_dim]

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def create_conditioner_net(
    input_dim: int,
    output_dim: int,
    context_dim: int,
    hidden_dims: list = [128, 128],
):
    return ResidualNet(
        in_features=input_dim,
        out_features=output_dim,
        hidden_features=hidden_dims[0],
        context_features=context_dim,
        num_blocks=len(hidden_dims),
        activation=nn.GELU(),
        dropout_probability=0.1,
        use_batch_norm=False,
    )


class CouplingNSFHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 4,
        context_dim: int = 128,
        num_transforms: int = 8,
        num_bins: int = 16,
        tail_bound: float = 5.0,
        flow_hidden_dims: list = [128, 128],
        conditioning_hidden_dims: list = [256, 256],
        dropout: float = 0.1,
    ):
        super().__init__()

        self.output_dim = output_dim
        self.context_dim = context_dim

        self.condition_net = ConditioningNetwork(
            input_dim=input_dim,
            output_dim=context_dim,
            hidden_dims=conditioning_hidden_dims,
            dropout=dropout,
        )

        transforms = []

        for i in range(num_transforms):
            mask = torch.arange(output_dim) % 2 == (i % 2)

            transforms.append(
                PiecewiseRationalQuadraticCouplingTransform(
                    mask=mask,
                    transform_net_create_fn=lambda in_features, out_features, _hdims=flow_hidden_dims: (
                        create_conditioner_net(
                            input_dim=in_features,
                            output_dim=out_features,
                            context_dim=context_dim,
                            hidden_dims=_hdims,
                        )
                    ),
                    num_bins=num_bins,
                    tails="linear",
                    tail_bound=tail_bound,
                    apply_unconditional_transform=False,
                )
            )

            if i < num_transforms - 1:
                transforms.append(RandomPermutation(features=output_dim))
                transforms.append(BatchNorm(features=output_dim))

        base_distribution = StandardNormal([output_dim])

        self.flow = Flow(
            transform=CompositeTransform(transforms),
            distribution=base_distribution,
        )

    def forward(self, x: torch.Tensor, num_samples: int = 1):
        context = self.condition_net(x)

        try:
            samples, log_prob = self.flow.sample_and_log_prob(
                num_samples=num_samples, context=context
            )
        except Exception:
            B = x.shape[0]
            context_expanded = (
                context.unsqueeze(1)
                .expand(-1, num_samples, -1)
                .reshape(B * num_samples, -1)
            )
            samples, log_prob = self.flow.sample_and_log_prob(
                num_samples=1, context=context_expanded
            )
            samples = samples.view(B, num_samples, -1)
            log_prob = log_prob.view(B, num_samples)

        return samples, log_prob

    def log_prob(self, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        context = self.condition_net(x)
        return self.flow.log_prob(targets, context=context)

    def sample(self, x: torch.Tensor, num_samples: int = 1000) -> torch.Tensor:
        samples, _ = self.forward(x, num_samples=num_samples)
        return samples


class InceptionTimeModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        bottleneck_channels: int = 32,
        kernel_sizes: list = [10, 20, 40],
        num_filters_per_branch: int = 32,
        use_relu_after_bottleneck: bool = True,
    ):
        super().__init__()

        self.kernel_sizes = kernel_sizes
        self.num_filters_per_branch = num_filters_per_branch
        self.bottleneck_channels = bottleneck_channels

        if self.bottleneck_channels > 0 and self.bottleneck_channels != in_channels:
            self.bottleneck = nn.Conv1d(
                in_channels,
                self.bottleneck_channels,
                kernel_size=1,
                stride=1,
                bias=False,
            )
        else:
            self.bottleneck = nn.Identity()
            self.bottleneck_channels = in_channels

        self.use_relu_after_bottleneck = use_relu_after_bottleneck
        if self.use_relu_after_bottleneck and isinstance(self.bottleneck, nn.Conv1d):
            self.bottleneck_relu = nn.ReLU()
        else:
            self.bottleneck_relu = None

        self.conv_branches = nn.ModuleList()
        for ks in self.kernel_sizes:
            padding = (ks - 1) // 2
            self.conv_branches.append(
                nn.Conv1d(
                    self.bottleneck_channels,
                    self.num_filters_per_branch,
                    kernel_size=ks,
                    stride=1,
                    padding=padding,
                )
            )

        self.pool_branch_pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.pool_branch_conv = nn.Conv1d(
            in_channels,
            self.num_filters_per_branch,
            kernel_size=1,
            stride=1,
            bias=False,
        )

        self.output_channels = self.num_filters_per_branch * (
            len(self.kernel_sizes) + 1
        )
        self.bn_final = nn.BatchNorm1d(self.output_channels)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_len = x.shape[2]

        bottleneck_input_for_convs = self.bottleneck(x)
        if self.bottleneck_relu is not None:
            bottleneck_input_for_convs = self.bottleneck_relu(
                bottleneck_input_for_convs
            )

        conv_branch_outputs = []
        for conv_branch in self.conv_branches:
            out_b = conv_branch(bottleneck_input_for_convs)
            if out_b.shape[2] < target_len:
                padding_needed = target_len - out_b.shape[2]
                out_b = F.pad(out_b, (0, padding_needed))
            conv_branch_outputs.append(out_b)

        pool_out = self.pool_branch_pool(x)
        pool_out_projected = self.pool_branch_conv(pool_out)

        all_branch_outputs = conv_branch_outputs + [pool_out_projected]

        out = torch.cat(all_branch_outputs, dim=1)
        out = self.bn_final(out)
        return out


class InceptionTimeNetwork(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        initial_conv_out_channels: int = 64,
        num_blocks: int = 3,
        modules_per_block: int = 3,
        bottleneck_channels_module: int = 32,
        filters_per_branch_module: list = [32, 48, 64],
        kernel_sizes_module: list = [10, 20, 40],
        downsample_stride: int = 2,
        downsample_kernel: int = 2,
    ):
        super().__init__()

        if len(filters_per_branch_module) != num_blocks:
            raise ValueError(
                "Length of filters_per_branch_module must match num_blocks"
            )

        self.blocks = nn.ModuleList()
        self.residual_projections = nn.ModuleList()
        self.downsamplers = nn.ModuleList()

        current_channels = in_channels

        if initial_conv_out_channels > 0:
            initial_conv_kernel = 7
            initial_conv_padding = (initial_conv_kernel - 1) // 2
            self.initial_conv = nn.Sequential(
                nn.Conv1d(
                    current_channels,
                    initial_conv_out_channels,
                    kernel_size=initial_conv_kernel,
                    stride=1,
                    padding=initial_conv_padding,
                    bias=False,
                ),
                nn.BatchNorm1d(initial_conv_out_channels),
                nn.ReLU(),
            )
            current_channels = initial_conv_out_channels
        else:
            self.initial_conv = nn.Identity()

        for i in range(num_blocks):
            block_modules = nn.ModuleList()
            block_in_channels = current_channels

            for _ in range(modules_per_block):
                module = InceptionTimeModule(
                    in_channels=current_channels,
                    bottleneck_channels=bottleneck_channels_module,
                    kernel_sizes=kernel_sizes_module,
                    num_filters_per_branch=filters_per_branch_module[i],
                )
                block_modules.append(module)
                current_channels = module.output_channels

            self.blocks.append(block_modules)

            if block_in_channels != current_channels:
                self.residual_projections.append(
                    nn.Conv1d(
                        block_in_channels,
                        current_channels,
                        kernel_size=1,
                        stride=1,
                        bias=False,
                    )
                )
            else:
                self.residual_projections.append(nn.Identity())

            if i < num_blocks:
                if downsample_kernel == 2 and downsample_stride == 2:
                    padding_ds = 0
                elif downsample_kernel == 3 and downsample_stride == 2:
                    padding_ds = 1
                else:
                    padding_ds = (
                        (downsample_kernel - downsample_stride) // 2
                        + ((downsample_kernel - downsample_stride) % 2 > 0)
                        if downsample_kernel >= downsample_stride
                        else 0
                    )

                self.downsamplers.append(
                    nn.MaxPool1d(
                        kernel_size=downsample_kernel,
                        stride=downsample_stride,
                        padding=padding_ds,
                        ceil_mode=True,
                    )
                )

        self.out_channels = current_channels
        self.final_bn = nn.BatchNorm1d(self.out_channels)
        self.relu = nn.ReLU()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.initial_conv(x)

        for i, block_module_list in enumerate(self.blocks):
            identity = x

            for module_idx, module in enumerate(block_module_list):
                x = module(x)

            projected_identity = self.residual_projections[i](identity)
            x = x + projected_identity
            x = self.relu(x)

            if i < len(self.downsamplers):
                x = self.downsamplers[i](x)

        x = self.final_bn(x)
        return x


class GraviBERTFlow(nn.Module):
    def __init__(self, config, device):
        super().__init__()

        model_config = config.wandb.hyperparameters

        self.default_seq_len = (
            getattr(config.dataset, "t_samples_max", None)
            or config.dataset.t_samples
        )
        self.d_model = model_config.get("d_model", 256)
        self.device = device
        self.n_heads = model_config.get("n_heads", 8)
        self.num_layers = model_config.get("num_layers", 6)
        self.dim_feedforward = model_config.get("dim_feedforward", 1024)
        self.dropout_rate = model_config.get("dropout", 0.1)
        self.hidden_dims = model_config.get("hidden_dims", [64])
        self.out_dim = model_config.get("out_dim", 9)

        inception_initial_features = model_config.get("initial_conv_out_channels", 64)
        inception_num_blocks = model_config.get("num_blocks", 3)
        inception_modules_per_block = model_config.get("modules_per_block", 3)
        inception_bottleneck_channels = model_config.get(
            "bottleneck_channels_module", 32
        )
        inception_filters_per_branch = model_config.get(
            "filters_per_branch_module", [32, 48, 64]
        )
        inception_kernel_sizes = model_config.get("kernel_sizes_module", (10, 20, 40))

        self.num_downsampling_layers = inception_num_blocks

        self.feature_extractor = InceptionTimeNetwork(
            in_channels=1,
            initial_conv_out_channels=inception_initial_features,
            num_blocks=inception_num_blocks,
            modules_per_block=inception_modules_per_block,
            bottleneck_channels_module=inception_bottleneck_channels,
            filters_per_branch_module=list(inception_filters_per_branch),
            kernel_sizes_module=list(inception_kernel_sizes),
            downsample_stride=2,
            downsample_kernel=2,
        )

        self.downsample_stride = 2
        self.downsample_kernel = 2

        expected_reduced_seq_len = self.default_seq_len
        for _ in range(self.num_downsampling_layers):
            expected_reduced_seq_len = math.ceil(
                expected_reduced_seq_len / self.downsample_stride
            )

        self.transformer_seq_len = int(expected_reduced_seq_len) + 1

        feature_out_channels = self.feature_extractor.out_channels

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_model))

        self.projection = nn.Linear(feature_out_channels, self.d_model)

        nn.init.kaiming_normal_(self.projection.weight)
        nn.init.constant_(self.projection.bias, 0.001)

        encoding_type = model_config.get("encoding", "sinusoidal")

        self.pos_encoder = get_positional_encoding(
            encoding_type,
            self.d_model,
            self.dropout_rate,
            self.transformer_seq_len,
        )

        self.transformer_encoder = build_transformer_encoder(
            encoding_type,
            d_model=self.d_model,
            n_heads=self.n_heads,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout_rate,
            num_layers=self.num_layers,
            max_content_len=self.transformer_seq_len - 1,
            rope_base=model_config.get("rope_base", 160000.0),
        )

        self.num_flow_transforms = model_config.get("num_transforms", 8)
        self.num_bins = model_config.get("num_bins", 16)
        self.tail_bound = model_config.get("tail_bound", 5.0)
        self.context_dim = model_config.get("context_dim", 128)
        self.flow_hidden_dims = model_config.get("flow_hidden_dims", [128, 128])
        self.conditioning_hidden_dims = model_config.get(
            "conditioning_hidden_dims", [256, 256]
        )
        self.flow_type = model_config.get("type", "coupling")

        self.flow_head = CouplingNSFHead(
            input_dim=self.d_model,
            output_dim=self.out_dim,
            context_dim=self.context_dim,
            num_transforms=self.num_flow_transforms,
            num_bins=self.num_bins,
            tail_bound=self.tail_bound,
            flow_hidden_dims=self.flow_hidden_dims,
            conditioning_hidden_dims=self.conditioning_hidden_dims,
            dropout=self.dropout_rate,
        )

    def forward_features(self, x, src_key_padding_mask=None):
        if x.dim() == 2:
            x = x.unsqueeze(1)

        features = self.feature_extractor(x)
        features = features.transpose(1, 2)
        features = self.projection(features)

        batch_size, seq_len, _ = features.shape

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        features = torch.cat((cls_tokens, features), dim=1)

        transformer_mask = None
        if src_key_padding_mask is not None:
            mask_float = src_key_padding_mask.float().unsqueeze(1)
            downsampled_mask = mask_float

            for i in range(self.num_downsampling_layers):
                temp_pool_layer = nn.MaxPool1d(
                    kernel_size=self.downsample_kernel,
                    stride=self.downsample_stride,
                    padding=0,
                    ceil_mode=True,
                )
                downsampled_mask = temp_pool_layer(downsampled_mask)

            downsampled_mask = downsampled_mask.squeeze(1)
            downsampled_mask_bool = downsampled_mask > 0.5
            inverted_mask_bool = ~downsampled_mask_bool
            cls_mask = torch.zeros(
                x.shape[0], 1, dtype=torch.bool, device=features.device
            )
            transformer_mask = torch.cat((cls_mask, inverted_mask_bool), dim=1)

        features = self.pos_encoder(features, has_cls=True)
        features = run_transformer_encoder(
            self.transformer_encoder, features,
            src_key_padding_mask=transformer_mask, num_prefix_tokens=1,
        )

        pooled = features[:, 0]  # CLS token
        return pooled

    def forward(self, x, src_key_padding_mask=None, num_samples=1):
        pooled = self.forward_features(x, src_key_padding_mask)
        samples, log_prob = self.flow_head(pooled, num_samples=num_samples)
        return samples, log_prob

    def log_prob(self, x, targets, src_key_padding_mask=None):
        pooled = self.forward_features(x, src_key_padding_mask)
        return self.flow_head.log_prob(pooled, targets)

    def sample(self, x, num_samples=1000, src_key_padding_mask=None):
        pooled = self.forward_features(x, src_key_padding_mask)
        return self.flow_head.sample(pooled, num_samples=num_samples)


def get_model_by_name(config, device):
    architecture = config.wandb.hyperparameters.get("architecture", "GraviBERTFlow")
    if architecture != "GraviBERTFlow":
        raise ValueError(
            f"This script only supports GraviBERTFlow, got: {architecture}"
        )
    return GraviBERTFlow(config, device).to(device)


def load_model_safely(model_path: str, device: torch.device, config: Any):
    model = get_model_by_name(config, device)
    checkpoint = torch.load(model_path, map_location=device)
    # older checkpoints carry the deterministic sinusoidal PE table;
    # the buffer is non-persistent now, so drop the stale key
    checkpoint = {k: v for k, v in checkpoint.items()
                  if not k.endswith("pos_encoder.pe")}
    model.load_state_dict(checkpoint)
    return model


def load_scaler(model_path: str):
    model_dir = os.path.dirname(model_path)
    candidates = [
        os.path.join(model_dir, "scaler_targets.joblib"),
        model_path.replace("best.pth", "scaler_targets.joblib"),
        os.path.join(model_dir, "scaler_targets.pkl"),
        model_path.replace("best.pth", "scaler_targets.pkl"),
        "scaler_targets.joblib",
        "scaler_targets.pkl",
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"  Scaler loaded from: {path}")
            return joblib.load(path)
    print("  WARNING: scaler_targets.joblib/pkl not found.")
    return None


# ===========================================================================
# Scaler classes (inlined from dataset/dataset.py)
# ===========================================================================

from scipy.special import expit  # sigmoid
from sklearn.preprocessing import StandardScaler


class LogDistanceScaler:
    """Wraps StandardScaler with log-transform on the distance column."""

    def __init__(self, inner_scaler, distance_col=3):
        self.inner = inner_scaler
        self.distance_col = distance_col

    def fit_transform(self, y):
        y = y.copy()
        y[:, self.distance_col] = np.log(y[:, self.distance_col])
        return self.inner.fit_transform(y)

    def transform(self, y):
        y = y.copy()
        y[:, self.distance_col] = np.log(y[:, self.distance_col])
        return self.inner.transform(y)

    def inverse_transform(self, y):
        out = self.inner.inverse_transform(y).copy()
        out[..., self.distance_col] = np.exp(out[..., self.distance_col])
        return out


class LogitBoundaryScaler:
    """Applies logit/log transforms to bounded columns before StandardScaler."""

    def __init__(self, bounds=None, log_columns=None, eps=1e-6):
        self.bounds = bounds or {}
        self.log_columns = log_columns or []
        self.eps = eps
        self.inner = StandardScaler()

    def _forward(self, y):
        y = y.copy()
        for col, (lo, hi) in self.bounds.items():
            normed = (y[:, col] - lo) / (hi - lo)
            normed = np.clip(normed, self.eps, 1.0 - self.eps)
            y[:, col] = np.log(normed / (1.0 - normed))
        for col in self.log_columns:
            y[:, col] = np.log(np.maximum(y[:, col], self.eps))
        return y

    def fit_transform(self, y):
        return self.inner.fit_transform(self._forward(y))

    def transform(self, y):
        return self.inner.transform(self._forward(y))

    def inverse_transform(self, y):
        orig_shape = y.shape
        if y.ndim == 3:
            n, s, d = y.shape
            y = y.reshape(-1, d)
        out = self.inner.inverse_transform(y).copy()
        for col, (lo, hi) in self.bounds.items():
            out[..., col] = expit(out[..., col]) * (hi - lo) + lo
        for col in self.log_columns:
            out[..., col] = np.exp(out[..., col])
        if len(orig_shape) == 3:
            out = out.reshape(orig_shape)
        return out


# ---------------------------------------------------------------------------
# Register inlined scaler classes so joblib/pickle can resolve the original
# module path (dataset.dataset) used when the scaler was saved during training.
# Without this, unpickling fails with "No module named 'dataset'" when
# this script runs standalone outside the parameter_inference package.
# ---------------------------------------------------------------------------
import types as _types

_fake_dataset_pkg = _types.ModuleType("dataset")
_fake_dataset_mod = _types.ModuleType("dataset.dataset")
_fake_dataset_mod.LogDistanceScaler = LogDistanceScaler
_fake_dataset_mod.LogitBoundaryScaler = LogitBoundaryScaler
_fake_dataset_pkg.dataset = _fake_dataset_mod
sys.modules.setdefault("dataset", _fake_dataset_pkg)
sys.modules.setdefault("dataset.dataset", _fake_dataset_mod)

# Parameter registry (from dataset/dataset.py)
PARAM_REGISTRY = {
    "mass1": ("mass1", (5.0, 150.0), "logit"),
    "mass2": ("mass2", (5.0, 150.0), "logit"),
    "chi_eff": ("chi_eff", (-1.0, 1.0), "logit"),
    "distance": ("final_distance_for_snr", None, "log"),
    "inclination": ("inclination", (0.0, np.pi), "logit"),
}
DEFAULT_TARGET_PARAMS = ["mass1", "mass2", "chi_eff", "distance"]


def _load_targets_from_index(index_path, target_keys):
    """Load only targets (no waveforms) from a JSON index file. Fast."""
    with open(index_path, "r") as f:
        index = json.load(f)

    entries = index["entries"]
    source_dir = index.get("source_dir", "")
    n = len(entries)
    y = np.empty((n, len(target_keys)), dtype=np.float32)

    # Group by shard to minimize file opens
    from collections import defaultdict

    shard_to_indices = defaultdict(list)
    for i, entry in enumerate(entries):
        shard = entry["shard"]
        if not os.path.isabs(shard) and source_dir:
            shard = os.path.join(source_dir, shard)
        shard_to_indices[shard].append((i, entry["group"]))

    for shard_path, items in shard_to_indices.items():
        with h5py.File(shard_path, "r") as f:
            for i, group_name in items:
                grp = f[group_name]
                for j, key in enumerate(target_keys):
                    y[i, j] = float(grp.attrs[key])

    return y


def _load_targets_from_h5(h5_path, target_keys):
    """Load only targets (no waveforms) from a single HDF5 file. Fast."""
    y_labels = []
    with h5py.File(h5_path, "r") as f:
        for entry in sorted(f.keys()):
            row = [float(f[entry].attrs[k]) for k in target_keys]
            y_labels.append(row)
    return np.array(y_labels, dtype=np.float32)


def reconstruct_scaler(train_config, save_path=None):
    """
    Reconstruct the target scaler from training data when scaler_targets.pkl
    is missing. Only reads target attributes (no waveform data), so it's fast.

    Parameters
    ----------
    train_config : Config
        The training config (loaded from the same JSON used for training).
    save_path : str, optional
        If provided, save the reconstructed scaler here for future use.

    Returns
    -------
    scaler : LogDistanceScaler, LogitBoundaryScaler, StandardScaler, or None
    """
    dataset_cfg = train_config.dataset
    target_params = getattr(dataset_cfg, "target_params", None) or DEFAULT_TARGET_PARAMS

    # Determine HDF5 keys and transform metadata
    target_keys = []
    logit_bounds = {}
    log_columns = []
    for i, p in enumerate(target_params):
        hdf5_key, bounds, transform = PARAM_REGISTRY[p]
        target_keys.append(hdf5_key)
        if transform == "logit" and bounds is not None:
            logit_bounds[i] = bounds
        elif transform == "log":
            log_columns.append(i)

    # Load training targets
    train_path = dataset_cfg.simGWpath
    print(f"  Reconstructing scaler from training data: {train_path}")

    if train_path.endswith(".json"):
        y_train = _load_targets_from_index(train_path, target_keys)
    else:
        y_train = _load_targets_from_h5(train_path, target_keys)

    print(f"  Loaded {len(y_train)} training targets.")

    # Build scaler using same logic as dataset.py:_build_scaler
    logit_boundary = getattr(dataset_cfg, "logit_boundary", False)
    if logit_boundary:
        scaler = LogitBoundaryScaler(bounds=logit_bounds, log_columns=log_columns)
    elif getattr(dataset_cfg, "min_max", False):
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()
    elif getattr(dataset_cfg, "normalize", True):
        inner_scaler = StandardScaler()
        log_dist = getattr(dataset_cfg, "log_distance", False)
        if log_dist and log_columns:
            scaler = LogDistanceScaler(inner_scaler, distance_col=log_columns[0])
        else:
            scaler = inner_scaler
    else:
        print("  WARNING: No scaling configured. Returning None.")
        return None

    scaler.fit_transform(y_train)
    print(f"  Scaler reconstructed: {type(scaler).__name__}")

    if save_path:
        joblib.dump(scaler, save_path)
        print(f"  Scaler saved to: {save_path}")

    return scaler


class FlowModelLoader:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        config: Any = None,
        train_config: Any = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = load_model_safely(model_path, self.device, config)
        self.model.eval()
        self.model.to(self.device)

        # Try loading saved scaler, reconstruct from training data if missing
        self.scaler_y = load_scaler(model_path)
        if self.scaler_y is None and train_config is not None:
            print("  Attempting to reconstruct scaler from training data...")
            save_path = os.path.join(
                os.path.dirname(model_path), "scaler_targets.joblib"
            )
            self.scaler_y = reconstruct_scaler(train_config, save_path)
        if self.scaler_y is None:
            print(
                "  CRITICAL WARNING: No scaler available! "
                "Flow samples will be in normalized space, not physical units."
            )

    def get_posterior_samples(
        self, waveform: np.ndarray, num_samples: int
    ) -> Tuple[np.ndarray, float]:
        with torch.no_grad():
            waveform_t = (
                torch.tensor(waveform, dtype=torch.float32).unsqueeze(0).to(self.device)
            )

            start_time = time.time()
            samples_scaled, _ = self.model(
                waveform_t, src_key_padding_mask=None, num_samples=num_samples
            )
            inference_time = time.time() - start_time

            samples_np = samples_scaled[0].cpu().numpy()  # [num_samples, 4]

            if self.scaler_y is not None:
                samples_np = self.scaler_y.inverse_transform(samples_np)

        return samples_np, inference_time


# ===========================================================================
# PSD Loading (from noise_data_gen_v3.py)
# ===========================================================================


def load_et_psd(
    psd_file: str,
    segment_duration: float,
    sampling_frequency: float,
    f_lower: float,
) -> FrequencySeries:
    """
    Load ETB_PSD.txt and create a PyCBC FrequencySeries.
    Replicates logic from noise_data_gen_v3.py:426-468.
    """
    data = np.loadtxt(psd_file)
    frequencies = data[:, 0]
    asd_values = data[:, 1]
    psd_values = asd_values**2  # ASD -> PSD

    delta_f = 1.0 / segment_duration
    freqs = np.arange(0, sampling_frequency / 2 + delta_f, delta_f)

    # Log-log interpolation
    log_freq = np.log10(frequencies)
    log_psd = np.log10(psd_values)
    psd_interp = interp1d(
        log_freq,
        log_psd,
        bounds_error=False,
        fill_value=(log_psd[0], log_psd[-1]),
        kind="linear",
    )

    uniform_psd = np.zeros(len(freqs))
    valid_indices = (
        (freqs > 0) & (freqs >= np.min(frequencies)) & (freqs <= np.max(frequencies))
    )
    uniform_psd[valid_indices] = 10 ** psd_interp(np.log10(freqs[valid_indices]))
    uniform_psd[freqs <= 0] = 0
    uniform_psd[0] = uniform_psd[1] if len(uniform_psd) > 1 else 1e-48

    # Ensure no zeros in PSD
    psd_mask = psd_values > 0
    if np.any(psd_mask):
        min_psd_value = np.min(psd_values[psd_mask])
        uniform_psd = np.maximum(uniform_psd, min_psd_value * 1e-6)

    return FrequencySeries(uniform_psd, delta_f=delta_f)


# ===========================================================================
# nessai GW Model
# ===========================================================================


class GWNessaiModel(NessaiModel):
    """
    nessai model for gravitational wave parameter estimation.
    """

    def __init__(
        self,
        strain_data: np.ndarray,
        psd: FrequencySeries,
        sampling_frequency: float,
        f_lower: float,
        approximant: str,
        fixed_params: dict,
        mass1_min: float = 5.0,
        mass1_max: float = 100.0,
        mass2_min: float = 5.0,
        spin_min: float = -0.4,
        spin_max: float = 0.4,
        distance_min: float = 50.0,
        distance_max: float = 100000.0,
        sample_inclination: bool = False,
    ):
        self.sample_inclination = sample_inclination

        # Build parameter name list (5D default, 6D with inclination)
        base_names = [
            "mass_1",
            "mass_2",
            "spin_1z",
            "spin_2z",
            "luminosity_distance",
        ]
        if sample_inclination:
            self.names = base_names + ["iota"]
        else:
            self.names = list(base_names)

        self.bounds = {
            "mass_1": (mass1_min, mass1_max),
            "mass_2": (mass2_min, mass1_max),
            "spin_1z": (spin_min, spin_max),
            "spin_2z": (spin_min, spin_max),
            "luminosity_distance": (distance_min, distance_max),
        }
        if sample_inclination:
            # Isotropic prior on iota via uniform cos(iota) has support [0, pi]
            self.bounds["iota"] = (0.0, np.pi)

        self.sampling_frequency = sampling_frequency
        self.f_lower = f_lower
        self.approximant = approximant
        self.fixed_params = fixed_params

        # Pre-compute frequency-domain strain
        dt = 1.0 / sampling_frequency
        self.duration = len(strain_data) * dt
        self.delta_f = 1.0 / self.duration

        strain_ts = TimeSeries(strain_data.astype(np.float64), delta_t=dt)
        self.strain_fd = strain_ts.to_frequencyseries()
        self.psd = psd

        # Pre-compute prior normalization constants
        self._log_prior_mass1 = -np.log(mass1_max - mass1_min)
        self._log_prior_spin = -np.log(spin_max - spin_min)
        self._log_prior_dist = -np.log(distance_max - distance_min)
        # Isotropic inclination prior: p(iota) = sin(iota)/2 on [0, pi].
        # Normalizing constant: int_0^pi sin(iota)/2 d iota = 1, so
        # log p(iota) = log(sin(iota)) - log(2).
        self._log_iota_norm = -np.log(2.0)

    def log_prior(self, x):
        """Log prior matching training data priors."""
        # nessai may pass a single structured scalar (0-d) to test vectorisation
        scalar_input = x.ndim == 0
        if scalar_input:
            x = np.atleast_1d(x)

        log_p = np.zeros(x.shape[0])

        m1 = x["mass_1"]
        m2 = x["mass_2"]

        # Enforce m2 <= m1
        invalid = m2 > m1
        log_p[invalid] = -np.inf

        # mass_1: uniform in [m1_min, m1_max]
        log_p[~invalid] += self._log_prior_mass1

        # mass_2: uniform in [m2_min, m1], conditional prior
        m2_range = m1[~invalid] - self.bounds["mass_2"][0]
        m2_range = np.maximum(m2_range, 1e-10)
        log_p[~invalid] += -np.log(m2_range)

        # spin_1z, spin_2z: uniform
        log_p[~invalid] += 2 * self._log_prior_spin

        # distance: uniform
        log_p[~invalid] += self._log_prior_dist

        # inclination: isotropic, p(iota) = sin(iota)/2 on [0, pi]
        if self.sample_inclination:
            iota = x["iota"]
            sin_iota = np.sin(iota[~invalid])
            # Guard against log(0) at boundaries
            sin_iota = np.maximum(sin_iota, 1e-30)
            log_p[~invalid] += np.log(sin_iota) + self._log_iota_norm

        return float(log_p[0]) if scalar_input else log_p

    def log_likelihood(self, x):
        """Matched-filter log-likelihood using PyCBC."""
        # nessai may pass a single structured scalar (0-d) to test vectorisation
        scalar_input = x.ndim == 0
        if scalar_input:
            x = np.atleast_1d(x)

        log_l = np.zeros(x.shape[0])

        for i in range(x.shape[0]):
            m1 = float(x["mass_1"][i])
            m2 = float(x["mass_2"][i])
            s1z = float(x["spin_1z"][i])
            s2z = float(x["spin_2z"][i])
            dist = float(x["luminosity_distance"][i])
            if self.sample_inclination:
                iota = float(x["iota"][i])
            else:
                iota = float(self.fixed_params.get("inclination", 0.0))

            try:
                # Generate frequency-domain template
                hp_fd, _ = get_fd_waveform(
                    approximant=self.approximant,
                    mass1=m1,
                    mass2=m2,
                    spin1z=s1z,
                    spin2z=s2z,
                    inclination=iota,
                    distance=dist,
                    delta_f=self.delta_f,
                    f_lower=self.f_lower,
                )

                # Resize template to match data length
                hp_fd.resize(len(self.strain_fd))

                # <h|h> = sigma^2
                h_h = float(
                    sigmasq(
                        hp_fd,
                        psd=self.psd,
                        low_frequency_cutoff=self.f_lower,
                    )
                )
                sigma = np.sqrt(h_h)

                # matched_filter returns z(t) = <d|h(t)> / sigma
                # so |<d|h>| = |z(t)| * sigma
                mf = matched_filter(
                    hp_fd,
                    self.strain_fd,
                    psd=self.psd,
                    low_frequency_cutoff=self.f_lower,
                )
                snr_peak = float(abs(mf).max())
                d_h = snr_peak * sigma  # |<d|h>|

                # log L = |<d|h>| - 0.5 <h|h>  (maximized over time & phase)
                log_l[i] = d_h - 0.5 * h_h

            except Exception as e:
                log_l[i] = -np.inf

        return float(log_l[0]) if scalar_input else log_l


# ===========================================================================
# Data Loading
# ===========================================================================


def _load_group(grp, sampling_frequency):
    """Extract waveform and params from an HDF5 group."""
    noisy_signal_raw = np.array(grp["noisy_signal_hp"])

    attrs = grp.attrs
    true_params = {
        "mass_1": float(attrs["mass1"]),
        "mass_2": float(attrs["mass2"]),
        "chi_eff": float(attrs["chi_eff"]),
        "luminosity_distance": float(attrs["final_distance_for_snr"]),
        "spin_1z": float(attrs["spin1z"]),
        "spin_2z": float(attrs["spin2z"]),
        "target_snr": float(attrs["target_snr"]),
        "inclination": float(attrs.get("inclination", 0.0)),
        "polarization": float(attrs.get("polarization", 0.0)),
        "ra": float(attrs.get("ra", 0.0)),
        "dec": float(attrs.get("dec", 0.0)),
    }

    waveform_flow = noisy_signal_raw * 1e21
    duration = len(noisy_signal_raw) / sampling_frequency

    return noisy_signal_raw, waveform_flow, true_params, duration


def load_injection(
    data_path: str, idx: int, sampling_frequency: float
) -> Tuple[np.ndarray, np.ndarray, Dict, float]:
    """
    Load injection from HDF5 file or JSON index file.

    Supports both:
    - Direct HDF5 files: loads the idx-th group (sorted by key)
    - JSON index files: resolves idx to the correct shard and group

    Returns
    -------
    raw_strain : np.ndarray
        Raw noisy_signal_hp (for nessai likelihood)
    flow_waveform : np.ndarray
        Scaled waveform (raw * 1e21, for GraviBERTFlow)
    true_params : dict
        All true injection parameters
    duration : float
        Segment duration in seconds
    """
    if data_path.endswith(".json"):
        # JSON index file: resolve idx -> shard + group
        with open(data_path, "r") as f:
            index = json.load(f)

        entries = index["entries"]
        source_dir = index.get("source_dir", "")

        if idx >= len(entries):
            raise IndexError(
                f"Sample index {idx} out of range (index has {len(entries)} entries)"
            )

        entry = entries[idx]
        shard = entry["shard"]
        group = entry["group"]

        if not os.path.isabs(shard) and source_dir:
            shard = os.path.join(source_dir, shard)

        with h5py.File(shard, "r") as f:
            grp = f[group]
            return _load_group(grp, sampling_frequency)

    else:
        # Direct HDF5 file
        with h5py.File(data_path, "r") as f:
            keys = sorted(f.keys())
            if idx >= len(keys):
                raise IndexError(
                    f"Sample index {idx} out of range (file has {len(keys)} samples)"
                )
            key = keys[idx]
            grp = f[key]
            return _load_group(grp, sampling_frequency)


# ===========================================================================
# Plotting
# ===========================================================================


def _project_nessai_to_4d(nessai_samples: np.ndarray) -> np.ndarray:
    """
    Project nessai samples (5D or 6D) to the shared 4D space
    (mass1, mass2, chi_eff, distance). The 5th column (distance) is at
    index 4 in both layouts; iota (if present) is simply dropped.
    """
    m1 = nessai_samples[:, 0]
    m2 = nessai_samples[:, 1]
    s1z = nessai_samples[:, 2]
    s2z = nessai_samples[:, 3]
    dist = nessai_samples[:, 4]
    chi_eff = (m1 * s1z + m2 * s2z) / (m1 + m2)
    return np.column_stack([m1, m2, chi_eff, dist])


PARAM_LABELS_LATEX = [
    r"$m_1\ [M_{\odot}]$",
    r"$m_2\ [M_{\odot}]$",
    r"$\chi_{\mathrm{eff}}$",
    r"$d_L\ [\mathrm{Mpc}]$",
]

PARAM_LABELS_SHORT = ["m1", "m2", "chi_eff", "dL"]


def plot_comparison(
    flow_samples: np.ndarray,
    nessai_samples: np.ndarray,
    true_params: dict,
    idx: int,
    output_dir: str,
):
    """
    Corner plot comparing nessai and GraviBERTFlow posteriors (corner.py).

    Parameters
    ----------
    flow_samples : np.ndarray, shape [N, 4]
        GraviBERTFlow samples: [mass1, mass2, chi_eff, distance]
    nessai_samples : np.ndarray, shape [M, 5] or [M, 6]
        nessai samples: [mass1, mass2, spin1z, spin2z, distance, (iota)]
    true_params : dict
    idx : int
    output_dir : str
    """
    nessai_4d = _project_nessai_to_4d(nessai_samples)

    truth = [
        true_params["mass_1"],
        true_params["mass_2"],
        true_params["chi_eff"],
        true_params["luminosity_distance"],
    ]

    # Publication-ready matplotlib rcParams. Scoped inside the function
    # via rc_context so other plots aren't affected.
    rc = {
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(14, 14))

        # Plot nessai (Blue)
        corner.corner(
            nessai_4d,
            labels=PARAM_LABELS_LATEX,
            truths=truth,
            truth_color="red",
            color="C0",
            fig=fig,
            hist_kwargs={"density": True, "linewidth": 1.5},
            weights=np.ones(len(nessai_4d)) / len(nessai_4d),
            label="nessai (Nested Sampling)",
            plot_datapoints=False,
            smooth=1.0,
            levels=(0.5, 0.9),
        )

        # Plot Flow (Orange) - Overlay
        corner.corner(
            flow_samples,
            labels=PARAM_LABELS_LATEX,
            color="C1",
            fig=fig,
            hist_kwargs={"density": True, "linewidth": 1.5},
            weights=np.ones(len(flow_samples)) / len(flow_samples),
            label="GraviBERTFlow",
            plot_datapoints=False,
            smooth=1.0,
            levels=(0.5, 0.9),
        )

        # Custom Legend
        blue_line = mlines.Line2D(
            [], [], color="C0", label="nessai (Nested Sampling)", lw=2
        )
        orange_line = mlines.Line2D([], [], color="C1", label="GraviBERTFlow", lw=2)
        red_line = mlines.Line2D(
            [], [], color="red", linestyle="--", label="Truth", lw=2
        )
        plt.legend(
            handles=[blue_line, orange_line, red_line],
            loc="upper right",
            frameon=True,
            fontsize=13,
        )

        snr = true_params.get("target_snr", 0)
        plt.suptitle(
            f"Posterior Comparison - Sample {idx} (SNR={snr:.1f})", fontsize=17
        )

        # Save as both PNG and PDF
        for ext in ["png", "pdf"]:
            out_file = os.path.join(output_dir, f"comparison_corner_{idx}.{ext}")
            plt.savefig(out_file, bbox_inches="tight")
            print(f"  Plot saved: {out_file}")
        plt.close(fig)


def plot_comparison_seaborn(
    flow_samples: np.ndarray,
    nessai_samples: np.ndarray,
    true_params: dict,
    idx: int,
    output_dir: str,
):
    """
    Corner-like comparison using seaborn.PairGrid with KDE contours.

    Produces a visually cleaner alternative to the corner.py plot. Both
    posteriors are overlaid as KDE contour levels on the lower triangle,
    KDE densities on the diagonal, and truth values as dashed red lines.
    """
    try:
        import pandas as pd
        import seaborn as sns
    except ImportError as e:
        print(f"  Seaborn plot skipped: {e}")
        return

    nessai_4d = _project_nessai_to_4d(nessai_samples)

    truth = {
        "m1": true_params["mass_1"],
        "m2": true_params["mass_2"],
        "chi_eff": true_params["chi_eff"],
        "dL": true_params["luminosity_distance"],
    }

    df_nessai = pd.DataFrame(nessai_4d, columns=PARAM_LABELS_SHORT)
    df_nessai["source"] = "nessai"
    df_flow = pd.DataFrame(flow_samples, columns=PARAM_LABELS_SHORT)
    df_flow["source"] = "GraviBERTFlow"
    df = pd.concat([df_nessai, df_flow], ignore_index=True)

    palette = {"nessai": "#0072B2", "GraviBERTFlow": "#D55E00"}

    sns.set_theme(style="white", context="paper", font_scale=1.4)

    try:
        g = sns.PairGrid(
            df,
            vars=PARAM_LABELS_SHORT,
            hue="source",
            palette=palette,
            diag_sharey=False,
            height=3.0,
            corner=True,
        )
        g.map_diag(sns.kdeplot, lw=2, common_norm=False, fill=False)
        g.map_lower(
            sns.kdeplot,
            levels=[0.1, 0.5, 0.9],
            common_norm=False,
            linewidths=1.5,
            alpha=0.9,
        )

        # Truth lines
        for i, col in enumerate(PARAM_LABELS_SHORT):
            for j in range(i + 1):
                ax = g.axes[i, j]
                if ax is None:
                    continue
                # vertical truth line for x-axis (column) param
                ax.axvline(
                    truth[PARAM_LABELS_SHORT[j]],
                    color="red",
                    linestyle="--",
                    lw=1.5,
                    alpha=0.8,
                )
                # horizontal truth line for y-axis (row) param, except diag
                if i != j:
                    ax.axhline(
                        truth[col],
                        color="red",
                        linestyle="--",
                        lw=1.5,
                        alpha=0.8,
                    )

        # Replace short axis labels with LaTeX versions
        label_map = dict(zip(PARAM_LABELS_SHORT, PARAM_LABELS_LATEX))
        for i, col in enumerate(PARAM_LABELS_SHORT):
            for j in range(i + 1):
                ax = g.axes[i, j]
                if ax is None:
                    continue
                if j == 0:
                    ax.set_ylabel(label_map[col])
                if i == len(PARAM_LABELS_SHORT) - 1:
                    ax.set_xlabel(label_map[PARAM_LABELS_SHORT[j]])

        g.add_legend(title="", loc="upper right")

        snr = true_params.get("target_snr", 0)
        g.figure.suptitle(
            f"Posterior Comparison - Sample {idx} (SNR={snr:.1f})",
            fontsize=16,
            y=1.02,
        )

        for ext in ["png", "pdf"]:
            out_file = os.path.join(output_dir, f"comparison_seaborn_{idx}.{ext}")
            g.figure.savefig(out_file, bbox_inches="tight", dpi=300)
            print(f"  Plot saved: {out_file}")
        plt.close(g.figure)
    finally:
        # Reset seaborn theme so subsequent matplotlib plots use defaults
        sns.reset_defaults()


# ===========================================================================
# JS Divergence (flow vs nessai agreement metric)
# ===========================================================================


def _hist1d_js(a: np.ndarray, b: np.ndarray, num_bins: int = 50) -> float:
    """
    Jensen-Shannon divergence between two 1D sample sets via histograms.

    Returns the actual JS divergence in [0, log(2)], i.e. the square of
    scipy.spatial.distance.jensenshannon.
    """
    from scipy.spatial.distance import jensenshannon

    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi <= lo:
        return 0.0
    # Small padding to avoid boundary effects
    pad = 1e-6 * (hi - lo)
    edges = np.linspace(lo - pad, hi + pad, num_bins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    # Normalize (in case density doesn't sum to 1 exactly)
    pa = pa / max(pa.sum(), 1e-30)
    pb = pb / max(pb.sum(), 1e-30)
    # jensenshannon returns sqrt of actual JS; square it
    d = jensenshannon(pa, pb, base=np.e)
    return float(d**2) if np.isfinite(d) else float("nan")


def _hist2d_js(a: np.ndarray, b: np.ndarray, num_bins: int = 50) -> float:
    """
    Jensen-Shannon divergence between two 2D sample sets (shape [N, 2]).
    """
    from scipy.spatial.distance import jensenshannon

    lo0 = float(min(a[:, 0].min(), b[:, 0].min()))
    hi0 = float(max(a[:, 0].max(), b[:, 0].max()))
    lo1 = float(min(a[:, 1].min(), b[:, 1].min()))
    hi1 = float(max(a[:, 1].max(), b[:, 1].max()))
    if hi0 <= lo0 or hi1 <= lo1:
        return 0.0
    pad0 = 1e-6 * (hi0 - lo0)
    pad1 = 1e-6 * (hi1 - lo1)
    edges0 = np.linspace(lo0 - pad0, hi0 + pad0, num_bins + 1)
    edges1 = np.linspace(lo1 - pad1, hi1 + pad1, num_bins + 1)
    pa, _, _ = np.histogram2d(a[:, 0], a[:, 1], bins=[edges0, edges1], density=True)
    pb, _, _ = np.histogram2d(b[:, 0], b[:, 1], bins=[edges0, edges1], density=True)
    pa = pa.ravel() / max(pa.sum(), 1e-30)
    pb = pb.ravel() / max(pb.sum(), 1e-30)
    d = jensenshannon(pa, pb, base=np.e)
    return float(d**2) if np.isfinite(d) else float("nan")


def compute_js_divergence(
    flow_samples: np.ndarray,
    nessai_4d: np.ndarray,
    param_names: List[str] = None,
    num_bins: int = 50,
) -> Dict[str, Any]:
    """
    Compute JS divergence between flow and nessai posteriors in the shared
    4D space (mass1, mass2, chi_eff, distance).

    Parameters
    ----------
    flow_samples : np.ndarray, shape [N, 4]
    nessai_4d : np.ndarray, shape [M, 4]
    param_names : list of str
        Default ["mass1", "mass2", "chi_eff", "distance"].
    num_bins : int

    Returns
    -------
    dict with keys:
        js_per_param : {param: float}
        js_mean : float (mean of per-param JS)
        js_2d_pairs : {"<p1>_<p2>": float}
    """
    if param_names is None:
        param_names = ["mass1", "mass2", "chi_eff", "distance"]

    # Per-parameter 1D JS
    js_per_param = {}
    for i, name in enumerate(param_names):
        js_per_param[name] = _hist1d_js(
            flow_samples[:, i], nessai_4d[:, i], num_bins=num_bins
        )

    js_mean = float(np.mean([v for v in js_per_param.values() if np.isfinite(v)]))

    # All 2D pairs
    js_2d_pairs = {}
    for i in range(len(param_names)):
        for j in range(i + 1, len(param_names)):
            key = f"{param_names[i]}_{param_names[j]}"
            js_2d_pairs[key] = _hist2d_js(
                flow_samples[:, [i, j]],
                nessai_4d[:, [i, j]],
                num_bins=num_bins,
            )

    return {
        "js_per_param": js_per_param,
        "js_mean": js_mean,
        "js_2d_pairs": js_2d_pairs,
    }


# ===========================================================================
# Orchestrator
# ===========================================================================


@dataclass
class NessaiComparisonConfig:
    model_path: str
    data_path: str
    et_psd_file: str
    output_dir: str
    device: str
    num_flow_samples: int

    # Physics settings (match training data generation)
    sampling_frequency: float = 4096.0
    f_lower: float = 10.0
    approximant: str = "IMRPhenomD"
    segment_duration: float = 4.0

    # nessai settings
    nlive: int = 500
    stopping: float = 0.1
    n_pool: int = 1
    seed: int = 42
    cooldown: int = 50
    flow_n_neurons: int = 32
    flow_n_layers: int = 4

    # Prior bounds (match training data priors)
    mass1_min: float = 5.0
    mass1_max: float = 100.0
    mass2_min: float = 5.0
    spin_min: float = -0.4
    spin_max: float = 0.4
    distance_min: float = 50.0
    distance_max: float = 100000.0

    # When True, nessai also samples inclination (6D) with an isotropic
    # prior matching the training data. This makes the comparison
    # apples-to-apples with the flow, which marginalizes over iota.
    sample_inclination: bool = False


class NessaiComparison:
    def __init__(self, config: NessaiComparisonConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)

    def run(self, sample_indices: list, model_config):
        print(f"Loading GraviBERTFlow model from {self.config.model_path}...")
        flow_loader = FlowModelLoader(
            self.config.model_path,
            self.config.device,
            config=model_config,
            train_config=model_config,
        )

        print(f"Loading ET PSD from {self.config.et_psd_file}...")
        psd = load_et_psd(
            self.config.et_psd_file,
            self.config.segment_duration,
            self.config.sampling_frequency,
            self.config.f_lower,
        )

        metrics = []

        for idx in sample_indices:
            print(f"\n{'=' * 60}")
            print(f"Processing Sample Index: {idx}")
            print(f"{'=' * 60}")

            try:
                # Load data
                raw_strain, flow_waveform, true_params, duration = load_injection(
                    self.config.data_path,
                    idx,
                    self.config.sampling_frequency,
                )

                print(
                    f"True Params: M1={true_params['mass_1']:.1f}, "
                    f"M2={true_params['mass_2']:.1f}, "
                    f"chi_eff={true_params['chi_eff']:.3f}, "
                    f"dL={true_params['luminosity_distance']:.1f}, "
                    f"SNR={true_params['target_snr']:.1f}"
                )
                print(
                    f"Data: {len(raw_strain)} samples ({duration:.1f}s @ "
                    f"{self.config.sampling_frequency}Hz)"
                )

                # --- GraviBERTFlow inference ---
                print("Running GraviBERTFlow inference...")
                flow_samples, flow_time = flow_loader.get_posterior_samples(
                    flow_waveform, self.config.num_flow_samples
                )
                print(f"  Done in {flow_time * 1000:.2f} ms")

                # Save flow samples
                np.save(
                    os.path.join(self.config.output_dir, f"flow_posterior_{idx}.npy"),
                    flow_samples,
                )

                # --- nessai inference ---
                print("Running nessai nested sampling...")
                fixed_params = {
                    "inclination": true_params.get("inclination", 0.0),
                    "polarization": true_params.get("polarization", 0.0),
                    "ra": true_params.get("ra", 0.0),
                    "dec": true_params.get("dec", 0.0),
                    "phase": 0.0,
                }

                # Rebuild PSD at data's actual duration/delta_f if needed
                if abs(duration - self.config.segment_duration) > 0.01:
                    print(f"  Re-computing PSD for duration={duration:.3f}s...")
                    psd_for_sample = load_et_psd(
                        self.config.et_psd_file,
                        duration,
                        self.config.sampling_frequency,
                        self.config.f_lower,
                    )
                else:
                    psd_for_sample = psd

                gw_model = GWNessaiModel(
                    strain_data=raw_strain,
                    psd=psd_for_sample,
                    sampling_frequency=self.config.sampling_frequency,
                    f_lower=self.config.f_lower,
                    approximant=self.config.approximant,
                    fixed_params=fixed_params,
                    mass1_min=self.config.mass1_min,
                    mass1_max=self.config.mass1_max,
                    mass2_min=self.config.mass2_min,
                    spin_min=self.config.spin_min,
                    spin_max=self.config.spin_max,
                    distance_min=self.config.distance_min,
                    distance_max=self.config.distance_max,
                    sample_inclination=self.config.sample_inclination,
                )

                nessai_outdir = os.path.join(
                    self.config.output_dir, f"nessai_sample_{idx}"
                )

                sampler = FlowSampler(
                    gw_model,
                    output=nessai_outdir,
                    resume=False,
                    seed=self.config.seed,
                    pytorch_threads=1,
                    nlive=self.config.nlive,
                    n_pool=self.config.n_pool,
                    stopping=self.config.stopping,
                    cooldown=self.config.cooldown,
                    flow_config=dict(
                        n_neurons=self.config.flow_n_neurons,
                        n_layers=self.config.flow_n_layers,
                    ),
                    plot=False,
                    proposal_plots=False,
                )

                nessai_start = time.time()
                sampler.run(plot=False)
                nessai_time = time.time() - nessai_start

                print(f"  Done in {nessai_time / 60:.2f} minutes")

                # Extract nessai posterior samples. 5D stores
                # (m1, m2, s1z, s2z, dL); 6D additionally appends iota.
                nessai_result = sampler.posterior_samples
                nessai_cols = [
                    nessai_result["mass_1"],
                    nessai_result["mass_2"],
                    nessai_result["spin_1z"],
                    nessai_result["spin_2z"],
                    nessai_result["luminosity_distance"],
                ]
                if self.config.sample_inclination:
                    nessai_cols.append(nessai_result["iota"])
                nessai_samples = np.column_stack(nessai_cols)

                # Project to shared 4D space for plots + JS divergence:
                # (mass1, mass2, chi_eff, distance). chi_eff is derived from
                # the individual spins; iota is marginalized by dropping it.
                m1 = nessai_samples[:, 0]
                m2 = nessai_samples[:, 1]
                s1z = nessai_samples[:, 2]
                s2z = nessai_samples[:, 3]
                dist = nessai_samples[:, 4]
                chi_eff = (m1 * s1z + m2 * s2z) / (m1 + m2)
                nessai_4d = np.column_stack([m1, m2, chi_eff, dist])

                # Save nessai samples (full dimensional)
                np.save(
                    os.path.join(self.config.output_dir, f"nessai_posterior_{idx}.npy"),
                    nessai_samples,
                )

                print(
                    f"  nessai: {len(nessai_result)} posterior samples, "
                    f"log Z = {sampler.log_evidence:.2f} "
                    f"+/- {sampler.log_evidence_error:.2f}"
                )

                # Plot comparison (passes full nessai samples; the plot fn
                # derives its own 4D projection internally)
                plot_comparison(
                    flow_samples,
                    nessai_samples,
                    true_params,
                    idx,
                    self.config.output_dir,
                )
                # Also produce the seaborn-styled variant for publication.
                plot_comparison_seaborn(
                    flow_samples,
                    nessai_samples,
                    true_params,
                    idx,
                    self.config.output_dir,
                )

                # Compute JS divergence in shared 4D space
                js_metrics = compute_js_divergence(flow_samples, nessai_4d)
                print(
                    f"  JS divergence: mean={js_metrics['js_mean']:.4f}, "
                    f"per-param={js_metrics['js_per_param']}"
                )

                # Collect metrics
                metrics.append(
                    {
                        "id": idx,
                        "snr": true_params["target_snr"],
                        "true_params": {
                            "mass_1": true_params["mass_1"],
                            "mass_2": true_params["mass_2"],
                            "chi_eff": true_params["chi_eff"],
                            "luminosity_distance": true_params["luminosity_distance"],
                            "inclination": true_params.get("inclination", 0.0),
                        },
                        "sample_inclination": self.config.sample_inclination,
                        "flow_time_sec": flow_time,
                        "nessai_time_sec": nessai_time,
                        "speedup": nessai_time / max(flow_time, 1e-10),
                        "nessai_log_evidence": float(sampler.log_evidence),
                        "nessai_log_evidence_error": float(sampler.log_evidence_error),
                        "nessai_n_posterior": len(nessai_result),
                        "flow_n_posterior": len(flow_samples),
                        "js_per_param": js_metrics["js_per_param"],
                        "js_mean": js_metrics["js_mean"],
                        "js_2d_pairs": js_metrics["js_2d_pairs"],
                    }
                )

            except Exception as e:
                print(f"  ERROR processing sample {idx}: {e}")
                import traceback

                traceback.print_exc()

        # Save summary
        if metrics:
            summary_path = os.path.join(self.config.output_dir, "summary_metrics.json")
            with open(summary_path, "w") as f:
                json.dump(metrics, f, indent=4)
            print(f"\nSummary saved to {summary_path}")

            # Print summary table
            print(f"\n{'=' * 60}")
            print("Summary")
            print(f"{'=' * 60}")
            print(
                f"{'ID':>4s}  {'SNR':>6s}  {'Flow(ms)':>10s}  "
                f"{'nessai(min)':>12s}  {'Speedup':>8s}  {'log Z':>8s}"
            )
            for m in metrics:
                print(
                    f"{m['id']:4d}  {m['snr']:6.1f}  "
                    f"{m['flow_time_sec'] * 1000:10.1f}  "
                    f"{m['nessai_time_sec'] / 60:12.1f}  "
                    f"{m['speedup']:8.0f}x  "
                    f"{m['nessai_log_evidence']:8.2f}"
                )


# ===========================================================================
# CLI Entry Point
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare nessai vs GraviBERTFlow Posteriors",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required paths
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to GraviBERTFlow checkpoint (best.pth)",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to test HDF5 file",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to training config JSON (for model architecture)",
    )
    parser.add_argument(
        "--et_psd_file",
        type=str,
        required=True,
        help="Path to ETB_PSD.txt",
    )

    # Output
    parser.add_argument(
        "--output_dir",
        type=str,
        default="nessai_comparison_results_v3",
        help="Output directory",
    )

    # Sample selection
    parser.add_argument(
        "--sample_indices",
        type=int,
        nargs="+",
        default=[9775, 11430, 5045],
        help="Test sample indices to process",
    )

    # nessai sampler settings
    parser.add_argument("--nlive", type=int, default=500, help="nessai live points")
    parser.add_argument(
        "--num_flow_samples",
        type=int,
        default=5000,
        help="Number of GraviBERTFlow posterior samples",
    )
    parser.add_argument(
        "--stopping",
        type=float,
        default=0.1,
        help="nessai dlogZ stopping criterion",
    )
    parser.add_argument(
        "--n_pool",
        type=int,
        default=1,
        help="nessai multiprocessing workers",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument(
        "--cooldown",
        type=int,
        default=50,
        help="Iterations between nessai flow training",
    )
    parser.add_argument(
        "--flow_n_neurons",
        type=int,
        default=32,
        help="nessai flow network neurons",
    )
    parser.add_argument(
        "--flow_n_layers",
        type=int,
        default=4,
        help="nessai flow network layers",
    )

    # Physics settings
    parser.add_argument(
        "--f_lower",
        type=float,
        default=10.0,
        help="Lower frequency cutoff (Hz)",
    )
    parser.add_argument(
        "--approximant",
        type=str,
        default="IMRPhenomD",
        help="Waveform approximant",
    )

    # Prior bounds
    parser.add_argument("--mass1_min", type=float, default=5.0, help="Min mass1 (Msun)")
    parser.add_argument(
        "--mass1_max", type=float, default=100.0, help="Max mass1 (Msun)"
    )
    parser.add_argument(
        "--distance_min", type=float, default=50.0, help="Min distance (Mpc)"
    )
    parser.add_argument(
        "--distance_max",
        type=float,
        default=100000.0,
        help="Max distance (Mpc)",
    )

    # Apples-to-apples comparison mode
    parser.add_argument(
        "--sample_inclination",
        action="store_true",
        help="Sample inclination in nessai with an isotropic prior (6D). "
        "Use this for a fair comparison with the flow, which "
        "marginalizes over inclination.",
    )

    args = parser.parse_args()

    # Load training config
    print(f"Loading training config from {args.config}...")
    model_config = Config.load_json(args.config)

    # Build comparison config
    comp_config = NessaiComparisonConfig(
        model_path=args.model_path,
        data_path=args.data_path,
        et_psd_file=args.et_psd_file,
        output_dir=args.output_dir,
        device=args.device,
        num_flow_samples=args.num_flow_samples,
        f_lower=args.f_lower,
        approximant=args.approximant,
        nlive=args.nlive,
        stopping=args.stopping,
        n_pool=args.n_pool,
        seed=args.seed,
        cooldown=args.cooldown,
        flow_n_neurons=args.flow_n_neurons,
        flow_n_layers=args.flow_n_layers,
        mass1_min=args.mass1_min,
        mass1_max=args.mass1_max,
        distance_min=args.distance_min,
        distance_max=args.distance_max,
        sample_inclination=args.sample_inclination,
    )

    set_seed(args.seed)

    runner = NessaiComparison(comp_config)
    runner.run(args.sample_indices, model_config)
