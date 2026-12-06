"""
PP Plot Calibration Script for GraviBERTFlow (Standalone Version)

Runs GraviBERTFlow on randomly selected test injections and produces
PP (probability-probability) plots to assess posterior calibration.

This is a self-contained script that does NOT depend on local codebase imports.
Only depends on: standard library + pip-installable packages
(torch, numpy, h5py, matplotlib, joblib, nflows, scikit-learn, scipy, tqdm).

Usage:
    python -m evaluation.pp_plot \
        --model_path /path/to/best.pth \
        --data_path /path/to/test.json \
        --config /path/to/config.json \
        --num_injections 100

    # Quick local smoke test
    python -m evaluation.pp_plot \
        --model_path /path/to/best.pth \
        --data_path /path/to/test.json \
        --config /path/to/config.json \
        --num_injections 5 --num_posterior_samples 100 --device cpu
"""

# ===========================================================================
# Imports
# ===========================================================================

import os
import sys
import argparse
import time
import json
import math
import random
import logging

import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py

from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
from scipy import stats
from scipy.special import expit  # sigmoid
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# nflows (pip install nflows)
from nflows.distributions.normal import StandardNormal
from nflows.flows.base import Flow
from nflows.nn.nets import ResidualNet
from nflows.transforms.base import CompositeTransform
from nflows.transforms.coupling import PiecewiseRationalQuadraticCouplingTransform
from nflows.transforms.normalization import BatchNorm
from nflows.transforms.permutations import RandomPermutation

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
        div = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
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
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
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
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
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

        inception_initial_features = model_config.get(
            "initial_conv_out_channels", 64
        )
        inception_num_blocks = model_config.get("num_blocks", 3)
        inception_modules_per_block = model_config.get("modules_per_block", 3)
        inception_bottleneck_channels = model_config.get(
            "bottleneck_channels_module", 32
        )
        inception_filters_per_branch = model_config.get(
            "filters_per_branch_module", [32, 48, 64]
        )
        inception_kernel_sizes = model_config.get(
            "kernel_sizes_module", (10, 20, 40)
        )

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
            transformer_mask = torch.cat(
                (cls_mask, inverted_mask_bool), dim=1
            )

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
    architecture = config.wandb.hyperparameters.get(
        "architecture", "GraviBERTFlow"
    )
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
# Scaler Classes (inlined from dataset/dataset.py)
# ===========================================================================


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
# pp_plot.py runs as a standalone script outside the parameter_inference package.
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

# Map from target_params names to true_params dict keys (from _load_group)
TRUTH_KEY_MAP = {
    "mass1": "mass_1",
    "mass2": "mass_2",
    "chi_eff": "chi_eff",
    "distance": "luminosity_distance",
    "inclination": "inclination",
}


# ===========================================================================
# Scaler Reconstruction
# ===========================================================================


def _load_targets_from_index(index_path, target_keys):
    """Load only targets (no waveforms) from a JSON index file. Fast."""
    with open(index_path, "r") as f:
        index = json.load(f)

    entries = index["entries"]
    source_dir = index.get("source_dir", "")
    n = len(entries)
    y = np.empty((n, len(target_keys)), dtype=np.float32)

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
    """
    dataset_cfg = train_config.dataset
    target_params = getattr(dataset_cfg, "target_params", None) or DEFAULT_TARGET_PARAMS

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

    train_path = dataset_cfg.simGWpath
    print(f"  Reconstructing scaler from training data: {train_path}")

    if train_path.endswith(".json"):
        y_train = _load_targets_from_index(train_path, target_keys)
    else:
        y_train = _load_targets_from_h5(train_path, target_keys)

    print(f"  Loaded {len(y_train)} training targets.")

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


# ===========================================================================
# FlowModelLoader (extended with log-prob support)
# ===========================================================================


class FlowModelLoader:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        config: Any = None,
        train_config: Any = None,
    ):
        self.device = torch.device(
            device if torch.cuda.is_available() else "cpu"
        )
        self.model = load_model_safely(model_path, self.device, config)
        self.model.eval()
        self.model.to(self.device)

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
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Generate posterior samples and their log-probabilities.

        Returns
        -------
        samples_np : np.ndarray, shape [num_samples, D]
            Posterior samples in physical space (inverse-transformed).
        log_probs_np : np.ndarray, shape [num_samples]
            Log-probabilities in scaled (flow-native) space.
        inference_time : float
            Wall-clock time for inference in seconds.
        """
        with torch.no_grad():
            waveform_t = (
                torch.tensor(waveform, dtype=torch.float32)
                .unsqueeze(0)
                .to(self.device)
            )

            start_time = time.time()
            samples_scaled, log_probs = self.model(
                waveform_t, src_key_padding_mask=None, num_samples=num_samples
            )
            inference_time = time.time() - start_time

            samples_np = samples_scaled[0].cpu().numpy()  # [num_samples, D]
            log_probs_np = log_probs[0].cpu().numpy()  # [num_samples]

            if self.scaler_y is not None:
                samples_np = self.scaler_y.inverse_transform(samples_np)

        return samples_np, log_probs_np, inference_time

    def get_true_log_prob(
        self, waveform: np.ndarray, true_params_scaled: np.ndarray
    ) -> float:
        """
        Compute log-probability of true parameters under the flow.

        Parameters
        ----------
        waveform : np.ndarray
            Flow-ready waveform (already * 1e21).
        true_params_scaled : np.ndarray, shape [D]
            True parameters in scaled (flow-native) space.

        Returns
        -------
        float
            Log-probability of true params.
        """
        with torch.no_grad():
            waveform_t = (
                torch.tensor(waveform, dtype=torch.float32)
                .unsqueeze(0)
                .to(self.device)
            )
            targets_t = (
                torch.tensor(true_params_scaled, dtype=torch.float32)
                .unsqueeze(0)
                .to(self.device)
            )
            log_prob = self.model.log_prob(waveform_t, targets_t)
        return float(log_prob[0].cpu().numpy())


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

    Returns
    -------
    raw_strain, flow_waveform, true_params, duration
    """
    if data_path.endswith(".json"):
        with open(data_path, "r") as f:
            index = json.load(f)

        entries = index["entries"]
        source_dir = index.get("source_dir", "")

        if idx >= len(entries):
            raise IndexError(
                f"Sample index {idx} out of range "
                f"(index has {len(entries)} entries)"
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
        with h5py.File(data_path, "r") as f:
            keys = sorted(f.keys())
            if idx >= len(keys):
                raise IndexError(
                    f"Sample index {idx} out of range "
                    f"(file has {len(keys)} samples)"
                )
            key = keys[idx]
            grp = f[key]
            return _load_group(grp, sampling_frequency)


def get_num_injections(data_path: str) -> int:
    """Return total number of entries in the dataset."""
    if data_path.endswith(".json"):
        with open(data_path, "r") as f:
            index = json.load(f)
        return len(index["entries"])
    else:
        with h5py.File(data_path, "r") as f:
            return len(f.keys())


# ===========================================================================
# PP Plot Functions
# ===========================================================================

# Parameter display names for plots
PARAM_LABELS = {
    "mass1": r"$m_1\ [M_{\odot}]$",
    "mass2": r"$m_2\ [M_{\odot}]$",
    "chi_eff": r"$\chi_{\mathrm{eff}}$",
    "distance": r"$d_L\ [\mathrm{Mpc}]$",
    "inclination": r"$\iota\ [\mathrm{rad}]$",
}

# Color palette for the combined plot (colorblind-safe)
PARAM_COLORS = {
    "mass1": "#0072B2",  # blue
    "mass2": "#D55E00",  # vermilion
    "chi_eff": "#009E73",  # teal
    "distance": "#CC79A7",  # pink
    "inclination": "#E69F00",  # amber
}


def _confidence_band(N, alpha_conf=0.95):
    """Compute Beta-distribution confidence band for N order statistics from U(0,1)."""
    k = np.arange(1, N + 1)
    x_values = (k - 0.5) / N
    lower = stats.beta.ppf((1 - alpha_conf) / 2, k, N + 1 - k)
    upper = stats.beta.ppf((1 + alpha_conf) / 2, k, N + 1 - k)
    return x_values, lower, upper


def plot_pp_per_parameter(all_ranks, target_params, N, output_dir):
    """
    Per-parameter PP plots: one subplot per parameter.

    Returns dict of {param: (ks_stat, ks_pvalue)}.
    """
    x_values, lower, upper = _confidence_band(N)

    fig, axes = plt.subplots(
        1, len(target_params), figsize=(5 * len(target_params), 5)
    )
    if len(target_params) == 1:
        axes = [axes]

    ks_results = {}

    for ax, param in zip(axes, target_params):
        ranks = all_ranks[param]
        ranks_sorted = np.sort(ranks)

        ax.plot(x_values, ranks_sorted, color="#0072B2", lw=2, label="Empirical")
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal")

        ax.fill_between(
            x_values,
            lower,
            upper,
            color="gray",
            alpha=0.2,
            label="95% Confidence",
        )

        ks_stat, ks_pvalue = stats.kstest(ranks, "uniform")
        ks_results[param] = (float(ks_stat), float(ks_pvalue))

        ax.text(
            0.05,
            0.95,
            f"KS p = {ks_pvalue:.3f}",
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        label = PARAM_LABELS.get(param, param)
        ax.set_xlabel("Theoretical Probability")
        ax.set_ylabel("Empirical Cumulative Probability")
        ax.set_title(label)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(
            os.path.join(output_dir, f"pp_per_parameter.{ext}"),
            bbox_inches="tight",
            dpi=150,
        )
    plt.close(fig)

    return ks_results


def plot_pp_combined(all_ranks, target_params, N, output_dir):
    """
    Combined PP plot: all parameters on one figure with different colors.

    Returns dict of {param: (ks_stat, ks_pvalue)}.
    """
    x_values, lower, upper = _confidence_band(N)

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.fill_between(
        x_values,
        lower,
        upper,
        color="gray",
        alpha=0.2,
        label="95% Confidence",
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal")

    ks_results = {}

    for param in target_params:
        ranks = all_ranks[param]
        ranks_sorted = np.sort(ranks)
        color = PARAM_COLORS.get(param, "#333333")

        ks_stat, ks_pvalue = stats.kstest(ranks, "uniform")
        ks_results[param] = (float(ks_stat), float(ks_pvalue))

        label = PARAM_LABELS.get(param, param)
        ax.plot(
            x_values,
            ranks_sorted,
            color=color,
            lw=2,
            label=f"{label} (KS p={ks_pvalue:.3f})",
        )

    ax.set_xlabel("Theoretical Probability", fontsize=12)
    ax.set_ylabel("Empirical Cumulative Probability", fontsize=12)
    ax.set_title("PP Plot — All Parameters", fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(
            os.path.join(output_dir, f"pp_combined.{ext}"),
            bbox_inches="tight",
            dpi=150,
        )
    plt.close(fig)

    return ks_results


def plot_pp_joint_hpd(joint_credible_levels, N, output_dir):
    """
    Joint HPD PP plot using flow log-probabilities.

    Returns (ks_stat, ks_pvalue).
    """
    x_values, lower, upper = _confidence_band(N)

    fig, ax = plt.subplots(figsize=(7, 7))

    levels_sorted = np.sort(joint_credible_levels)

    ax.fill_between(
        x_values,
        lower,
        upper,
        color="gray",
        alpha=0.2,
        label="95% Confidence",
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal")
    ax.plot(x_values, levels_sorted, color="#0072B2", lw=2, label="Joint HPD")

    ks_stat, ks_pvalue = stats.kstest(joint_credible_levels, "uniform")

    ax.text(
        0.05,
        0.95,
        f"KS p = {ks_pvalue:.3f}",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("Theoretical Probability", fontsize=12)
    ax.set_ylabel("Empirical Cumulative Probability", fontsize=12)
    ax.set_title("PP Plot — Joint HPD (flow log-prob)", fontsize=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    for ext in ["pdf", "png"]:
        plt.savefig(
            os.path.join(output_dir, f"pp_joint_hpd.{ext}"),
            bbox_inches="tight",
            dpi=150,
        )
    plt.close(fig)

    return float(ks_stat), float(ks_pvalue)


# ===========================================================================
# Summary Statistics
# ===========================================================================


def _mean_abs_dev_from_diagonal(samples):
    """L1 deviation between empirical CDF of `samples` and U(0,1).

    Equivalent to mean over sorted ranks of |r_i - (i + 0.5)/N|. This is the
    average vertical gap between the PP curve and the diagonal — a softer
    summary than the KS sup-norm.
    """
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    if n == 0:
        return float("nan")
    expected = (np.arange(n) + 0.5) / n
    return float(np.mean(np.abs(s - expected)))


def compute_summary_statistics(all_ranks, joint_credible_levels, target_params):
    """Compute coverage and KS statistics for all parameters + joint."""
    summary = {"per_parameter": {}, "joint": {}}

    for param in target_params:
        ranks = all_ranks[param]
        ks_stat, ks_pvalue = stats.kstest(ranks, "uniform")

        coverages = {}
        for level in [0.50, 0.68, 0.90]:
            lo = (1 - level) / 2
            hi = (1 + level) / 2
            cov = float(np.mean((ranks >= lo) & (ranks <= hi)))
            coverages[f"{int(level * 100)}%"] = cov

        summary["per_parameter"][param] = {
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
            "mean_abs_dev": _mean_abs_dev_from_diagonal(ranks),
            "coverage": coverages,
            "mean_rank": float(np.mean(ranks)),
            "std_rank": float(np.std(ranks)),
        }

    # Joint
    ks_stat, ks_pvalue = stats.kstest(joint_credible_levels, "uniform")
    coverages = {}
    for level in [0.50, 0.68, 0.90]:
        lo = (1 - level) / 2
        hi = (1 + level) / 2
        cov = float(np.mean((joint_credible_levels >= lo) & (joint_credible_levels <= hi)))
        coverages[f"{int(level * 100)}%"] = cov

    summary["joint"] = {
        "ks_stat": float(ks_stat),
        "ks_pvalue": float(ks_pvalue),
        "mean_abs_dev": _mean_abs_dev_from_diagonal(joint_credible_levels),
        "coverage": coverages,
        "mean_level": float(np.mean(joint_credible_levels)),
        "std_level": float(np.std(joint_credible_levels)),
    }

    return summary


# ===========================================================================
# Orchestrator
# ===========================================================================


@dataclass
class PPPlotConfig:
    model_path: str
    data_path: str
    config_path: str
    output_dir: str
    num_injections: int
    num_posterior_samples: int
    seed: int
    device: str
    target_params: List[str]
    sampling_frequency: float = 4096.0


class PPPlotRunner:
    def __init__(self, config: PPPlotConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)

    def run(self, model_config):
        cfg = self.config

        # --- Load model ---
        print(f"Loading GraviBERTFlow model from {cfg.model_path}...")
        flow_loader = FlowModelLoader(
            cfg.model_path,
            cfg.device,
            config=model_config,
            train_config=model_config,
        )

        # --- Select random injection indices ---
        total = get_num_injections(cfg.data_path)
        n_requested = min(cfg.num_injections, total)
        rng = np.random.default_rng(cfg.seed)
        indices = sorted(rng.choice(total, size=n_requested, replace=False))
        print(f"Selected {n_requested} random injections from {total} total.")

        # --- Determine parameter columns ---
        # The flow output columns match the config's target_params order.
        # We only plot the params requested by the user.
        config_target_params = (
            getattr(model_config.dataset, "target_params", None)
            or DEFAULT_TARGET_PARAMS
        )
        param_to_col = {p: i for i, p in enumerate(config_target_params)}

        for p in cfg.target_params:
            if p not in param_to_col:
                print(
                    f"  WARNING: {p} not in model's target_params "
                    f"{config_target_params}, skipping."
                )
        active_params = [p for p in cfg.target_params if p in param_to_col]

        if not active_params:
            print("ERROR: No valid target parameters to evaluate.")
            return

        print(f"Evaluating parameters: {active_params}")

        # --- Process injections ---
        all_ranks = {p: [] for p in active_params}
        all_sample_log_probs = []
        all_true_log_probs = []
        timing_stats = []
        failed_indices = []
        processed_indices = []

        for idx in tqdm(indices, desc="Processing injections"):
            try:
                _, flow_waveform, true_params, _ = load_injection(
                    cfg.data_path, idx, cfg.sampling_frequency
                )

                # Get posterior samples + log probs
                samples_np, sample_log_probs, inf_time = (
                    flow_loader.get_posterior_samples(
                        flow_waveform, cfg.num_posterior_samples
                    )
                )
                timing_stats.append(inf_time)

                # Compute per-parameter percentile ranks
                for p in active_params:
                    col = param_to_col[p]
                    truth_key = TRUTH_KEY_MAP[p]
                    true_val = true_params[truth_key]
                    rank = float(np.mean(samples_np[:, col] < true_val))
                    all_ranks[p].append(rank)

                # For joint HPD: compute log_prob of true params in scaled space
                true_values_physical = np.array(
                    [true_params[TRUTH_KEY_MAP[p]] for p in config_target_params],
                    dtype=np.float32,
                )
                if flow_loader.scaler_y is not None:
                    true_scaled = flow_loader.scaler_y.transform(
                        true_values_physical.reshape(1, -1)
                    )[0]
                    true_log_prob = flow_loader.get_true_log_prob(
                        flow_waveform, true_scaled
                    )
                    all_true_log_probs.append(true_log_prob)
                    all_sample_log_probs.append(sample_log_probs)

                processed_indices.append(idx)

            except Exception as e:
                print(f"  ERROR on index {idx}: {e}")
                failed_indices.append(idx)

        # --- Convert to arrays ---
        N = len(processed_indices)
        if N == 0:
            print("ERROR: No injections processed successfully.")
            return

        for p in active_params:
            all_ranks[p] = np.array(all_ranks[p])

        print(f"\nSuccessfully processed {N}/{n_requested} injections.")
        if failed_indices:
            print(f"Failed indices ({len(failed_indices)}): {failed_indices[:20]}")

        # --- Compute joint credible levels ---
        has_joint = len(all_true_log_probs) == N
        joint_credible_levels = None

        if has_joint:
            all_sample_log_probs_arr = np.array(all_sample_log_probs)  # [N, S]
            all_true_log_probs_arr = np.array(all_true_log_probs)  # [N]
            # Fraction of posterior samples with log_prob <= log_prob(true).
            # NOTE (noticed after the reported runs): this is 1 - (HPD level of
            # the truth). KS statistic and the central-band coverage below are
            # unchanged by u -> 1 - u; the PP curve is mirrored through
            # (0.5, 0.5) and "mean_level" is 1 - the HPD mean. The central-band
            # "coverage" is the fraction of levels in [(1-c)/2, (1+c)/2], not
            # the fraction of truths inside the c-level HPD region.
            joint_credible_levels = np.mean(
                all_sample_log_probs_arr <= all_true_log_probs_arr[:, None],
                axis=1,
            )
        else:
            print(
                "  WARNING: Joint HPD not available "
                "(scaler missing or some injections failed)."
            )

        # --- Generate plots ---
        print("\nGenerating PP plots...")
        ks_per_param = plot_pp_per_parameter(
            all_ranks, active_params, N, cfg.output_dir
        )
        print(f"  Saved: pp_per_parameter.pdf/png")

        plot_pp_combined(all_ranks, active_params, N, cfg.output_dir)
        print(f"  Saved: pp_combined.pdf/png")

        if joint_credible_levels is not None:
            ks_joint = plot_pp_joint_hpd(
                joint_credible_levels, N, cfg.output_dir
            )
            print(f"  Saved: pp_joint_hpd.pdf/png")
        else:
            ks_joint = None

        # --- Save raw data ---
        save_dict = {f"rank_{p}": all_ranks[p] for p in active_params}
        save_dict["sample_indices"] = np.array(processed_indices)
        save_dict["target_params"] = np.array(active_params)
        if joint_credible_levels is not None:
            save_dict["joint_credible_levels"] = joint_credible_levels
        if all_true_log_probs:
            save_dict["all_true_log_probs"] = np.array(all_true_log_probs)
        np.savez(os.path.join(cfg.output_dir, "pp_plot_data.npz"), **save_dict)
        print(f"  Saved: pp_plot_data.npz")

        # --- Compute and save summary ---
        summary = compute_summary_statistics(
            all_ranks,
            joint_credible_levels if joint_credible_levels is not None else np.array([]),
            active_params,
        )
        summary["meta"] = {
            "num_injections": N,
            "num_posterior_samples": cfg.num_posterior_samples,
            "seed": cfg.seed,
            "model_path": cfg.model_path,
            "data_path": cfg.data_path,
            "mean_inference_time_sec": float(np.mean(timing_stats)) if timing_stats else 0,
            "total_inference_time_sec": float(np.sum(timing_stats)) if timing_stats else 0,
        }
        summary_path = os.path.join(cfg.output_dir, "pp_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Saved: pp_summary.json")

        # --- Print summary table ---
        print(f"\n{'=' * 60}")
        print(f"PP Plot Summary ({N} injections, {cfg.num_posterior_samples} samples each)")
        print(f"{'=' * 60}")
        print(f"{'Parameter':<15s}  {'KS stat':>8s}  {'KS p':>8s}  "
              f"{'Cov 50%':>8s}  {'Cov 68%':>8s}  {'Cov 90%':>8s}")
        print("-" * 60)

        for p in active_params:
            s = summary["per_parameter"][p]
            print(
                f"{p:<15s}  {s['ks_stat']:8.4f}  {s['ks_pvalue']:8.3f}  "
                f"{s['coverage']['50%']:8.1%}  {s['coverage']['68%']:8.1%}  "
                f"{s['coverage']['90%']:8.1%}"
            )

        if joint_credible_levels is not None:
            s = summary["joint"]
            print(
                f"{'Joint HPD':<15s}  {s['ks_stat']:8.4f}  {s['ks_pvalue']:8.3f}  "
                f"{s['coverage']['50%']:8.1%}  {s['coverage']['68%']:8.1%}  "
                f"{s['coverage']['90%']:8.1%}"
            )

        print(f"\nMean inference time: {np.mean(timing_stats)*1000:.1f} ms/injection")
        print(f"Total time: {np.sum(timing_stats):.1f} s")


# ===========================================================================
# CLI Entry Point
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PP Plot for GraviBERTFlow Calibration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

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
        help="Path to test data (test.json or test.h5)",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to training config JSON",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="pp_plot_results",
        help="Output directory",
    )
    parser.add_argument(
        "--num_injections",
        type=int,
        default=100,
        help="Number of test injections to process",
    )
    parser.add_argument(
        "--num_posterior_samples",
        type=int,
        default=1500,
        help="Posterior samples per injection",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (cuda/cpu)",
    )
    parser.add_argument(
        "--target_params",
        type=str,
        nargs="+",
        default=["mass1", "mass2", "chi_eff", "distance"],
        help="Target parameters to include in PP plot",
    )

    args = parser.parse_args()

    model_config = Config.load_json(args.config)

    pp_config = PPPlotConfig(
        model_path=args.model_path,
        data_path=args.data_path,
        config_path=args.config,
        output_dir=args.output_dir,
        num_injections=args.num_injections,
        num_posterior_samples=args.num_posterior_samples,
        seed=args.seed,
        device=args.device,
        target_params=args.target_params,
    )

    set_seed(args.seed)

    runner = PPPlotRunner(pp_config)
    runner.run(model_config)
