import math

# ----------------------------------------------------------#
import random

import numpy as np
import torch
import torch.nn as nn
from encoder_layer.encoder import (
    BatchNormEncoderLayer,
    RoPETransformerEncoder,
    TransformerBlock,
)

# ----------------------------------------------------------#
from library import *
from nflows.distributions.normal import ConditionalDiagonalNormal, StandardNormal

# ----------------------------------------------------------#
from nflows.flows.base import Flow
from nflows.nn.nets import ResidualNet
from nflows.transforms.autoregressive import (
    MaskedPiecewiseRationalQuadraticAutoregressiveTransform,
)
from nflows.transforms.base import CompositeTransform
from nflows.transforms.coupling import PiecewiseRationalQuadraticCouplingTransform
from nflows.transforms.normalization import BatchNorm
from nflows.transforms.permutations import RandomPermutation, ReversePermutation
from positional_encodings.encodings import (
    EndAlignedPositionalEncoding,
    LearnablePositionalEncoding,
    NullPositionalEncoding,
    PositionalEncoding,
)

"""
Defines the deep learning models for gravitational wave parameter inference.

This module contains the implementation of several architectures, including:
- InceptionTimeNetwork: A feature extractor based on the InceptionTime architecture.
- GraviBERT: A Transformer model that uses the InceptionTimeNetwork
  as a feature extractor for processing 1D gravitational wave time-series data.
- TransformerEncoder: A baseline Transformer model. Useful for some experiment work
- GWPretrainer: A model that encapsulates the pretraining task

The main model used in the study is GraviBERT. The models are built using PyTorch.
"""


def set_seed(seed):
    """
    Sets the random seeds for pytorch, numpy and random for reproducibility.

    Args:
        seed (int): The integer value to use as the seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_activation_function(activation_name):
    """
    Get activation function from name

    Args:
        activation_name (str): Chooses which activation function will be used, the default function is ReLU.
    """
    activations = {
        "relu": nn.ReLU(),
        "gelu": nn.GELU(),
        "leaky_relu": nn.LeakyReLU(),
        "sigmoid": nn.Sigmoid(),
        "selu": nn.SELU(),
        "elu": nn.ELU(),
    }
    return activations.get(activation_name.lower(), nn.ReLU())


def get_positional_encoding(encoding_type, d_model, dropout, seq_len):
    """
    Get positional encoding from type

    Args:
        encoding_type (str): One of 'sinusoidal', 'sinusoidal_end', 'learnable',
            'rope', 'none'. For 'rope' the positions live inside the encoder
            layers; the input-side module is an identity (plus dropout).
        d_model (int): Dimension parameter of used model
        dropout (float): The dropout rate
        seq_len (int): PE table size (transformer_seq_len = content + CLS)
    """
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
    """Build the encoder stack; 'rope' selects the rotary drop-in replacement."""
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
    """Forward through either encoder flavor; only RoPE needs the prefix count."""
    if isinstance(encoder, RoPETransformerEncoder):
        return encoder(x, src_key_padding_mask=src_key_padding_mask,
                       num_prefix_tokens=num_prefix_tokens)
    return encoder(x, src_key_padding_mask=src_key_padding_mask)


def strip_stale_pe(state_dict):
    """Drop sinusoidal PE tables saved by older checkpoints.

    PositionalEncoding.pe is deterministic and registered persistent=False
    since the v4 upgrade, so new checkpoints do not carry it; old ones do and
    would fail a strict load ("unexpected key"). The table is recomputed at
    model init (identical values for any table size >= the sequence length).
    """
    return {k: v for k, v in state_dict.items() if not k.endswith("pos_encoder.pe")}


def check_nan(tensor, name="tensor"):
    """
    Checks if Nan appears in tensor.

    Args:
        tensor (Pytorch Tensor): The tensor to be checked
        name (str): Name of the tensor
    """
    if torch.isnan(tensor).any():
        print(f" NaN detected in {name}")
        print(f"  - Shape: {tensor.shape}")
        print(
            f"  - Min: {tensor[~torch.isnan(tensor)].min() if torch.sum(~torch.isnan(tensor)) > 0 else 'all NaN'}"
        )
        print(
            f"  - Max: {tensor[~torch.isnan(tensor)].max() if torch.sum(~torch.isnan(tensor)) > 0 else 'all NaN'}"
        )
        print(f"  - Fraction of NaNs: {torch.isnan(tensor).float().mean().item():.4f}")
        return True
    return False


class ConditioningNetwork(nn.Module):
    """
    Processes CLS token into conditioning vector for the flow.
    """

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
            if i < len(dims) - 2:  # No activation after last layer
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def create_conditioner_net(
    input_dim: int, output_dim: int, context_dim: int, hidden_dims: list = [128, 128]
):
    """
    Factory function for conditioner networks used in coupling transforms.

    The conditioner takes [input_features, context] and outputs transform parameters.
    """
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

        # Conditioning network: CLS token -> context vector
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

        # Base distribution
        base_distribution = StandardNormal([output_dim])

        self.flow = Flow(
            transform=CompositeTransform(transforms), distribution=base_distribution
        )

    def forward(self, x: torch.Tensor, num_samples: int = 1):
        context = self.condition_net(x)  # [B, context_dim]

        try:
            samples, log_prob = self.flow.sample_and_log_prob(
                num_samples=num_samples, context=context
            )
        except Exception:
            # Fallback if nflows would have problems with dimensions [B, context_dim]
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
        """ """
        context = self.condition_net(x)
        return self.flow.log_prob(targets, context=context)

    def sample(self, x: torch.Tensor, num_samples: int = 1000) -> torch.Tensor:
        """
        Draw posterior samples for inference.

        Args:
            x: CLS token features [B, input_dim]
            num_samples: Number of posterior samples

        Returns:
            samples: [B, num_samples, output_dim]
        """
        samples, _ = self.forward(x, num_samples=num_samples)
        return samples


def _make_norm(norm_type: str, channels: int) -> nn.Module:
    """Normalization layer factory for the InceptionTime stack.

    "batch" (default) keeps the original nn.BatchNorm1d and is bit-compatible
    with every existing checkpoint. "group" swaps in nn.GroupNorm, which has no
    running statistics and computes per-sample statistics over channel groups,
    so a single channel cannot collapse its own normalizer. Group count is 32 reduced to the nearest divisor of
    `channels` (all current widths 64/128/192/256 divide 32 exactly).
    """
    if norm_type == "batch":
        return nn.BatchNorm1d(channels)
    if norm_type == "group":
        num_groups = min(32, channels)
        while channels % num_groups:
            num_groups -= 1
        return nn.GroupNorm(num_groups, channels)
    raise ValueError(f"Unknown norm_type '{norm_type}' (expected 'batch' or 'group')")


class InceptionTimeModule(nn.Module):
    """
    A single InceptionTime module inspired from Fawaz et al. (2019).

    This module consists of a bottleneck layer to reduce dimensionality, followed by
    multiple parallel 1D convolutions with different kernel sizes, and a parallel
    max-pooling branch. The outputs are concatenated and returned.

    Reference:
        InceptionTime: Finding AlexNet for Time-Series Classification.
        arXiv: https://arxiv.org/abs/1909.04939

    Args:
        in_channels (int): Number of input channels.
        bottleneck_channels (int): The number of channels after the initial 1x1 convolution.
                                   If 0, the bottleneck layer is skipped. Defaults to 32.
        kernel_sizes (list[int]): A list of kernel sizes for the parallel convolutional branches.
                                  Defaults to [10, 20, 40].
        num_filters_per_branch (int): Number of output filters for each convolutional and pooling branch.
                                      Defaults to 32.
        use_relu_after_bottleneck (bool): Whether to apply a ReLU activation after the bottleneck layer.
                                          Defaults to True.
    """

    def __init__(
        self,
        in_channels: int,
        bottleneck_channels: int = 32,
        kernel_sizes: list = [10, 20, 40],
        num_filters_per_branch: int = 32,
        use_relu_after_bottleneck: bool = True,
        norm_type: str = "batch",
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
        self.bn_final = _make_norm(norm_type, self.output_channels)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )  # use kaiming normal
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor of shape `[batch_size, in_channels, seq_len]`.

        Returns:
            torch.Tensor: Output tensor of shape `[batch_size, output_channels, seq_len]`.
        """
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

        out = torch.cat(all_branch_outputs, dim=1)  # concatenate along ch. dimension
        out = self.bn_final(out)
        return out


class InceptionTimeNetwork(nn.Module):
    """
    Feature extractor based on a deep InceptionTime architecture.

    This network stacks several blocks of InceptionTimeModules. Each block consists
    of multiple InceptionTimeModules, followed by a residual connection. After each
    block (except the last), a MaxPool1d layer is used to downsample the sequence.

    Args:
        in_channels (int): Number of input channels. Defaults to 1.
        initial_conv_out_channels (int): Number of output channels for the initial
                                         convolutional stem. If 0, stem is skipped. Defaults to 64.
        num_blocks (int): The number of inception blocks to stack. Each block has its own
                          residual connection and is followed by downsampling. Defaults to 3.
        modules_per_block (int): The number of InceptionTimeModules within each block. Defaults to 3.
        bottleneck_channels_module (int): Bottleneck channels for each InceptionTimeModule. Defaults to 32.
        filters_per_branch_module (list[int]): A list of integers where each element specifies the
                                               number of filters per branch for modules in the corresponding block.
                                               Must have length equal to `num_blocks`.
        kernel_sizes_module (list[int]): Kernel sizes used in each InceptionTimeModule.
        downsample_stride (int): Stride for the max-pooling downsampler. Defaults to 2.
        downsample_kernel (int): Kernel size for the max-pooling downsampler. Defaults to 2.
    """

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
        norm_type: str = "batch",
    ):
        super().__init__()

        if len(filters_per_branch_module) != num_blocks:
            raise ValueError(
                "Length of filters_per_branch_module must match num_blocks"
            )

        self.blocks = nn.ModuleList()
        self.residual_projections = nn.ModuleList()
        self.downsamplers = nn.ModuleList()

        # print(filters_per_branch_module)
        # print(kernel_sizes_module)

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
                _make_norm(norm_type, initial_conv_out_channels),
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
                    norm_type=norm_type,
                )
                block_modules.append(module)
                current_channels = module.output_channels

            self.blocks.append(block_modules)

            # Residual projection for the block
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
        self.final_bn = _make_norm(norm_type, self.out_channels)
        self.relu = nn.ReLU()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.GroupNorm)):
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input time-series of shape `[batch_size, seq_len]` or
                              `[batch_size, in_channels, seq_len]`.

        Returns:
            torch.Tensor: Output feature map of shape `[batch_size, out_channels, final_seq_len]`.
        """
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


class MassRegressionHead(nn.Module):
    """
    A simple MLP regression head to predict mass parameters.

    This network takes flattened features from an encoder, passes them through
    a series of dense layers, and outputs the final regression values.

    Args:
        input_dim (int): The number of input features from the encoder.
        hidden_dims (list[int]): A list of hidden layer sizes. Defaults to [512, 256].
        dropout (float): The dropout rate to apply after each hidden layer. Defaults to 0.1.
    """

    def __init__(self, input_dim, output_dim=4, hidden_dims=[512, 256], dropout=0.1):
        super().__init__()

        layers = []
        dims = [input_dim] + hidden_dims

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))

        final_linear = nn.Linear(dims[-1], output_dim)
        nn.init.kaiming_normal_(
            final_linear.weight
        )  # this could be initialize differently
        nn.init.constant_(final_linear.bias, 0.001)

        layers.append(final_linear)
        self.network = nn.Sequential(*layers)

    def forward(self, x, constraint_type="raw"):
        """
        Args:
            x: Input tensor
            constraint_type: One of 'raw', 'softplus'
        """

        check_nan(x, "mass_head_input")

        raw_masses = self.network(x)
        check_nan(
            raw_masses, "raw_masses_before_constraint"
        )  # test for nans, could happen in the training process

        # print(f"Output of regression head: {raw_masses}")

        if constraint_type == "softplus":  # output is only positive
            masses = nn.functional.softplus(raw_masses, beta=1)

        elif constraint_type == "raw":  # raw outputs
            masses = raw_masses

        else:
            raise ValueError(f"Unknown constraint type: {constraint_type}")

        return masses


# -------------------------------------------------------------------------------------------------------------------------------------#


class _EncoderFreezeMixin:
    """Adds true encoder freezing to GraviBERT(Flow).

    Setting requires_grad=False alone is not enough: nn.Module.train() puts every
    submodule (including the encoder's BatchNorms) back into training mode, so
    running stats keep drifting on every forward. This mixin overrides train()
    to re-snap the encoder modules to eval() whenever the model is set to train.

    Top-level nn.Parameters on the model (notably `cls_token`) must also be
    frozen explicitly — they live on the model object, not inside the encoder
    submodules. If left trainable, the moment cls_token is concatenated into
    the sequence, autograd builds a graph through the transformer encoder and
    backward still runs through it, defeating the whole point of freezing.
    """

    _ENCODER_ATTRS = (
        "feature_extractor",
        "projection",
        "transformer_encoder",
        "pos_encoder",
    )
    _ENCODER_PARAMS = ("cls_token",)

    def freeze_encoder(self):
        self._encoder_frozen = True
        for attr in self._ENCODER_ATTRS:
            mod = getattr(self, attr, None)
            if mod is None:
                continue
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()
        for name in self._ENCODER_PARAMS:
            p = getattr(self, name, None)
            if isinstance(p, nn.Parameter):
                p.requires_grad = False
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self, "_encoder_frozen", False):
            for attr in self._ENCODER_ATTRS:
                mod = getattr(self, attr, None)
                if mod is not None:
                    mod.eval()
        return self


class GraviBERTFlow(_EncoderFreezeMixin, nn.Module):
    """
    A Transformer model for inferring GW parameters (distribution), using a CNN feature extractor.

    """

    def __init__(self, config, device):
        super().__init__()

        model_config = config.wandb.hyperparameters
        # set_seed(config.dataset.seed)

        # encoder and regression head
        # v4 variable-length: size the PE table by the LONGEST window class
        # (t_samples_max); sinusoidal PE slices shorter inputs natively.
        self.default_seq_len = (
            getattr(config.dataset, "t_samples_max", None)
            or config.dataset.t_samples
        )
        if (
            getattr(config.dataset, "length_classes", None)
            and str(config.wandb.hyperparameters.get("encoding", "")).lower()
            == "learnable"
        ):
            raise ValueError(
                "encoding='learnable' is not supported with multiple length "
                "classes (LearnablePositionalEncoding has a fixed table and a "
                "known batch-dim slicing quirk). Use sinusoidal."
            )
        self.d_model = model_config.get("d_model", 256)
        self.device = device
        self.n_heads = model_config.get("n_heads", 8)
        self.num_layers = model_config.get("num_layers", 6)
        self.dim_feedforward = model_config.get("dim_feedforward", 1024)
        self.dropout_rate = model_config.get("dropout", 0.1)
        self.hidden_dims = model_config.get("hidden_dims", [64])
        self.out_dim = model_config.get("out_dim", 9)

        # inception network configuration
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
        inception_norm_type = model_config.get("norm_type", "batch")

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
            norm_type=inception_norm_type,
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
        # nn.init.normal_(self.cls_token, std=0.02)

        # self.projection = nn.Linear(1, self.d_model)
        self.projection = nn.Linear(feature_out_channels, self.d_model)

        nn.init.kaiming_normal_(self.projection.weight)
        nn.init.constant_(self.projection.bias, 0.001)

        encoding_type = model_config.get("encoding", "sinusoidal")

        self.pos_encoder = get_positional_encoding(
            encoding_type,
            self.d_model,
            self.dropout_rate,
            self.transformer_seq_len,  # we will cut the seq length in the positional_encodings file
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
        """
        Extract CLS token features from the transformer encoder.

        Useful for separating feature extraction from the flow head.

        Returns:
            pooled: CLS token embedding [B, d_model]
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        features = self.feature_extractor(x)
        features = features.transpose(1, 2)
        features = self.projection(features)

        batch_size, seq_len, _ = features.shape

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        features = torch.cat((cls_tokens, features), dim=1)

        # Handle padding mask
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
        """
        Full forward pass: waveform -> posterior samples.

        Args:
            x: Input waveform [B, seq_len] or [B, 1, seq_len]
            src_key_padding_mask: Optional padding mask [B, seq_len]
            num_samples: Number of posterior samples to draw

        Returns:
            samples: [B, num_samples, 4] mass parameter samples
            log_prob: [B, num_samples] log probabilities
        """
        pooled = self.forward_features(x, src_key_padding_mask)
        samples, log_prob = self.flow_head(pooled, num_samples=num_samples)

        return samples, log_prob

    def log_prob(self, x, targets, src_key_padding_mask=None):
        """
        Compute log p(targets | x) for training.

        Args:
            x: Input waveform [B, seq_len]
            targets: Ground truth masses [B, 4]
            src_key_padding_mask: Optional padding mask

        Returns:
            log_prob: [B] log probabilities
        """
        pooled = self.forward_features(x, src_key_padding_mask)
        return self.flow_head.log_prob(pooled, targets)

    def sample(self, x, num_samples=1000, src_key_padding_mask=None):
        """
        Draw posterior samples for inference.

        Args:
            x: Input waveform [B, seq_len]
            num_samples: Number of samples to draw

        Returns:
            samples: [B, num_samples, 4]
        """
        pooled = self.forward_features(x, src_key_padding_mask)
        return self.flow_head.sample(pooled, num_samples=num_samples)


# --------------------------------------------------------------------------------------------------------------------------------------#


class GraviBERT(_EncoderFreezeMixin, nn.Module):
    """
    A Transformer model for inferring GW parameters, using a CNN feature extractor.

    This model implements a hybrid CNN-Transformer architecture.
    1.  An `InceptionTimeNetwork` acts as a patch embedding/feature extraction layer,
        processing the raw 1D time-series and downsampling it.
    2.  The extracted feature sequence is projected into the Transformer's embedding space.
    3.  A learnable `[CLS]` token is prepended to the sequence.
    4.  A standard Transformer Encoder processes the sequence of feature vectors.
    5.  The final output state of the `[CLS]` token is passed to an MLP (`MassRegressionHead`)
        to predict the final parameters.

    The model expects a configuration object (`config`) during initialization, from which
    it pulls all necessary hyperparameters.

    Expected `config.wandb.hyperparameters`:
        - d_model (int): The dimensionality of the Transformer's hidden state.
        - n_heads (int): The number of attention heads.
        - num_layers (int): The number of layers in the Transformer Encoder.
        - dim_feedforward (int): The dimension of the feed-forward network in the Transformer.
        - dropout (float): The dropout rate.
        - hidden_dims (list[int]): Hidden dimensions for the final MLP head.
        - initial_conv_out_channels (int): See `InceptionTimeNetwork`.
        - num_blocks (int): See `InceptionTimeNetwork`.
        - modules_per_block (int): See `InceptionTimeNetwork`.
        - bottleneck_channels_module (int): See `InceptionTimeNetwork`.
        - filters_per_branch_module (list[int]): See `InceptionTimeNetwork`.
        - kernel_sizes_module (list[int]): See `InceptionTimeNetwork`.
        - encoding (str): Type of positional encoding ('sinusoidal' or 'learnable').
        - mass_constraint (str): Output constraint for the regression head ('raw' or 'softplus').
    """

    def __init__(self, config, device):
        super().__init__()

        model_config = config.wandb.hyperparameters
        # set_seed(config.dataset.seed)

        # encoder and regression head
        # v4 variable-length: size the PE table by the LONGEST window class
        # (t_samples_max); sinusoidal PE slices shorter inputs natively.
        self.default_seq_len = (
            getattr(config.dataset, "t_samples_max", None)
            or config.dataset.t_samples
        )
        if (
            getattr(config.dataset, "length_classes", None)
            and str(config.wandb.hyperparameters.get("encoding", "")).lower()
            == "learnable"
        ):
            raise ValueError(
                "encoding='learnable' is not supported with multiple length "
                "classes (LearnablePositionalEncoding has a fixed table and a "
                "known batch-dim slicing quirk). Use sinusoidal."
            )
        self.d_model = model_config.get("d_model", 256)
        self.device = device
        self.n_heads = model_config.get("n_heads", 8)
        self.num_layers = model_config.get("num_layers", 6)
        self.dim_feedforward = model_config.get("dim_feedforward", 1024)
        self.dropout_rate = model_config.get("dropout", 0.1)
        self.hidden_dims = model_config.get("hidden_dims", [64])

        # inception network configuration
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
        inception_norm_type = model_config.get("norm_type", "batch")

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
            norm_type=inception_norm_type,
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
        # nn.init.normal_(self.cls_token, std=0.02)

        # self.projection = nn.Linear(1, self.d_model)
        self.projection = nn.Linear(feature_out_channels, self.d_model)

        nn.init.kaiming_normal_(self.projection.weight)
        nn.init.constant_(self.projection.bias, 0.001)

        encoding_type = model_config.get("encoding", "sinusoidal")

        self.pos_encoder = get_positional_encoding(
            encoding_type,
            self.d_model,
            self.dropout_rate,
            self.transformer_seq_len,  # we will cut the seq length in the positional_encodings file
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

        mass_constraint = model_config.get("mass_constraint", "raw")
        self.mass_constraint = mass_constraint
        self.out_dim = model_config.get("out_dim", 9)

        self.mass_head = MassRegressionHead(
            input_dim=int(self.d_model),
            output_dim=self.out_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout_rate,
        )

    def forward(self, x, src_key_padding_mask=None):
        """
        Args:
            x (torch.Tensor): Input tensor of shape `[batch_size, seq_len]`.
            src_key_padding_mask (torch.Tensor, optional): Boolean mask for padding in `x`.
                                                        Shape `[batch_size, seq_len]`.
                                                        `True` indicates a real value

        Returns:
            torch.Tensor: Predicted parameters of shape `[batch_size, out_dim]`.
        """
        # Extract features
        check_nan(x, "model_input")
        features = self.feature_extractor(x)
        check_nan(features, "features_after_extractor")

        features = features.transpose(
            1, 2
        )  # now it is [b,s,channels], the transpose is because of the linear layer!
        # check_nan(features, "features_after_transpose")

        features = self.projection(features)
        check_nan(features, "features_after_projection")

        # features = features.transpose(1, 2)
        # Output shape: [B, L_out, D]
        check_nan(features, "features_after_transpose")
        batch_size, seq_len, _ = features.shape  # Get L_out

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        features = torch.cat((cls_tokens, features), dim=1)
        check_nan(features, "features_after_cls_concat")

        transformer_mask = None
        if src_key_padding_mask is not None:
            mask_float = src_key_padding_mask.float()
            mask_float = mask_float.unsqueeze(1)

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

            inverted_mask_bool = ~downsampled_mask_bool  # True=Pad, False=Real
            cls_mask = torch.zeros(
                x.shape[0], 1, dtype=torch.bool, device=features.device
            )
            transformer_mask = torch.cat((cls_mask, inverted_mask_bool), dim=1)

        features = self.pos_encoder(features, has_cls=True)
        check_nan(features, "features_after_pos_encoder")
        features = run_transformer_encoder(
            self.transformer_encoder, features,
            src_key_padding_mask=transformer_mask, num_prefix_tokens=1,
        )
        check_nan(features, "features_after_transformer")

        pooled = features[:, 0]  # this is CLS token
        check_nan(pooled, "pooled_features")

        masses = self.mass_head(pooled, constraint_type=self.mass_constraint)

        return masses


# ---------------------------------------------------------------------------------------#


class TransformerEncoder(nn.Module):
    def __init__(self, config, device):

        super(TransformerEncoder, self).__init__()

        # set_seed(config.dataset.seed)

        input_length = 4096
        d_model = 128
        n_head = 4
        num_layers = 4
        dim_feedforward = 512
        dropout = 0.1

        self.input_embedding = nn.Linear(1, d_model)
        self.pos_encoder = PositionalEncoding(d_model, input_length)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer, num_layers=num_layers
        )

        self.output_layer = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 3)
        )

    def forward(self, x):
        # print(x.shape)
        x = x.unsqueeze(-1)
        # print(x.shape)
        batch_size, seq_len, _ = (
            x.shape
        )  # Unpack shape. Shape = (batch, channels=1, sequence)
        # x = x.permute(0, 1, 2)
        x = self.input_embedding(x)  # Shape = (batch, sequence, d_model)
        # print(x.shape)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        # print(x.size())
        x = torch.mean(
            x, dim=1
        )  # Shape = (batch, d_model) # I take a simple average across the GW sequence as pooling(dim=1)
        # print(x.size())
        x = self.output_layer(x)  # Output [M1, M2] for each batch

        return x


# ---------------------------------------------------------------------------------------#


class GWPretrainer(nn.Module):
    """
    A wrapper model for self-supervised pre-training.

    This class takes the components of a GraviBERT model and wires them
    together to perform a masked autoencoding task. The model is fed a corrupted
    (masked) waveform and is trained to predict the feature representations of the
    original, uncorrupted waveform for the masked-out segments.
    """

    def __init__(
        self,
        gravibert_model: GraviBERT,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
    ):
        """
        Initializes the GWPretrainer.

        Args:
            gravibert_model (GraviBERT): Our GraviBERT model
            device (torch.device): The device to run the model on.
        """
        super().__init__()

        # if hasattr(feature_extractor, 'output_feature_size'):
        #     self.feature_out_channels = feature_extractor.output_feature_size
        # elif hasattr(feature_extractor, 'out_channels'):
        #     self.feature_out_channels = feature_extractor.out_channels
        # else:
        #     raise ValueError("Out feature channels missing from model!!")

        self.feature_extractor = gravibert_model.feature_extractor
        if hasattr(self.feature_extractor, "output_feature_size"):
            self.feature_out_channels = self.feature_extractor.output_feature_size
        elif hasattr(self.feature_extractor, "out_channels"):
            self.feature_out_channels = self.feature_extractor.out_channels
        else:
            raise ValueError("Out feature channels missing from model!!")

        # self.projection = gravibert_model.projection
        self.pos_encoder = gravibert_model.pos_encoder
        self.transformer_encoder = gravibert_model.transformer_encoder
        self.d_model = gravibert_model.d_model

        self.device = device

        self.projection = nn.Linear(self.feature_out_channels, self.d_model)
        # self.pos_encoder = pos_encoder

        # self.transformer_encoder = transformer_encoder

        self.prediction_head = nn.Linear(self.d_model, self.d_model, bias=True)

        # Must match the downsampling factor of the GraviBERT feature extractor
        num_ds = gravibert_model.num_downsampling_layers
        self.mask_downsampler = nn.Sequential(
            *[
                nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
                for _ in range(num_ds)
            ]
        ).to(self.device)

        print(
            f"Model d_model={self.d_model}, "
            f"num_downsampling_layers={num_ds}"
        )

    def forward(
        self,
        original_waveforms: torch.Tensor,
        masked_waveforms: torch.Tensor,
        padding_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ):
        """
        Performs the forward pass for the masked autoencoding task.

        Args:
            original_waveforms (torch.Tensor): The ground truth waveforms, shape `[B, L]`.
            masked_waveforms (torch.Tensor): The corrupted input waveforms with masked segments
                                             zeroed out, shape `[B, L]`.
            padding_mask (torch.Tensor): A boolean mask indicating real data vs. padding,
                                         shape `[B, L]`. `True` indicates a real value.
            loss_mask (torch.Tensor): A boolean mask indicating which tokens were masked
                                      and should be included in the loss calculation,
                                      shape `[B, L]`.

        Returns:
            torch.Tensor: A scalar tensor representing the final calculated loss.
        """

        B = original_waveforms.shape[0]

        if masked_waveforms.dim() == 2:
            masked_waveforms = masked_waveforms.unsqueeze(1)

        masked_cnn_features = self.feature_extractor(masked_waveforms)  # [B, C, L_out]
        L_out = masked_cnn_features.shape[2]
        masked_cnn_features_permuted = masked_cnn_features.transpose(
            1, 2
        )  # [B, L_out, C]
        masked_tokens = self.projection(masked_cnn_features_permuted)  # [B, L_out, D]
        masked_tokens_pe = self.pos_encoder(masked_tokens, has_cls=False)

        # Downsample masks to match the feature sequence length (L_out)
        # Unsqueeze to add a channel dimension for MaxPool1d
        padding_mask_out = padding_mask.float().unsqueeze(1)
        loss_mask_out = loss_mask.float().unsqueeze(1)

        padding_mask_out = self.mask_downsampler(padding_mask_out)
        loss_mask_out = self.mask_downsampler(loss_mask_out)

        # Squeeze channel dim and convert back to boolean
        padding_mask_out = padding_mask_out.squeeze(1) > 0.5
        loss_mask_out = loss_mask_out.squeeze(1) > 0.5

        # Pass tokens through the Transformer
        # Transformer's `src_key_padding_mask` expects True for PADDED values, so we invert our mask.
        encoder_padding_mask = ~padding_mask_out
        encoded_masked_tokens = run_transformer_encoder(
            self.transformer_encoder, masked_tokens_pe,
            src_key_padding_mask=encoder_padding_mask, num_prefix_tokens=0,
        )
        predicted_tokens = self.prediction_head(encoded_masked_tokens)

        # Generate the ground truth tokens from the original waveform (no gradients)
        with torch.no_grad():
            if original_waveforms.dim() == 2:
                original_waveforms = original_waveforms.unsqueeze(1)
            original_cnn_features = self.feature_extractor(original_waveforms)
            original_cnn_features_permuted = original_cnn_features.transpose(1, 2)
            target_tokens = self.projection(original_cnn_features_permuted)

        # Select only the masked tokens for loss calculation
        # The loss_mask_out tells us which positions in the sequence were originally masked.
        target = target_tokens[loss_mask_out]
        prediction = predicted_tokens[loss_mask_out]

        if target.numel() == 0:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        else:
            loss = F.mse_loss(prediction, target)

        return loss


# ---------------------------------------------------------------------------------------#


class GWPretrainerEMA(nn.Module):
    """
    Self-supervised pre-training with an EMA (Exponential Moving Average) teacher.

    The student processes masked waveforms through the full pipeline
    (feature_extractor -> projection -> transformer -> prediction_head) and
    predicts the target representations produced by a slowly-updated teacher.
    The teacher weights are an exponential moving average of the student
    weights, updated after each optimizer step. This decouples the target from
    the student's gradient updates and prevents representation collapse.

    Two teacher depths are supported via ``deep_teacher``:
      * False (default): teacher = feature_extractor + projection only.
        Target tokens are local CNN-level features. No leakage of context
        through teacher self-attention; cheap.
      * True: teacher = feature_extractor + projection + pos_encoder +
        transformer_encoder. Target tokens are contextualised, data2vec-style.
        Roughly doubles the teacher forward cost.
    """

    def __init__(
        self,
        gravibert_model: GraviBERT,
        ema_momentum: float = 0.999,
        ema_momentum_end: float = 0.9999,
        ema_schedule_steps: int = 0,
        deep_teacher: bool = False,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
    ):
        super().__init__()
        self.deep_teacher = deep_teacher

        # --- Student components (trained via backprop) ---
        self.feature_extractor = gravibert_model.feature_extractor
        if hasattr(self.feature_extractor, "output_feature_size"):
            self.feature_out_channels = self.feature_extractor.output_feature_size
        elif hasattr(self.feature_extractor, "out_channels"):
            self.feature_out_channels = self.feature_extractor.out_channels
        else:
            raise ValueError("Out feature channels missing from model!!")

        self.pos_encoder = gravibert_model.pos_encoder
        self.transformer_encoder = gravibert_model.transformer_encoder
        self.d_model = gravibert_model.d_model
        self.device = device

        self.projection = nn.Linear(self.feature_out_channels, self.d_model)

        # Prediction head: 2-layer MLP with BatchNorm (BYOL-style predictor).
        # The asymmetry between student (has predictor) and teacher (no predictor)
        # is critical for preventing representation collapse.
        self.prediction_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.BatchNorm1d(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

        # --- Teacher components (updated via EMA, no gradients) ---
        import copy

        self.teacher_feature_extractor = copy.deepcopy(self.feature_extractor)
        self.teacher_projection = copy.deepcopy(self.projection)
        for p in self.teacher_feature_extractor.parameters():
            p.requires_grad = False
        for p in self.teacher_projection.parameters():
            p.requires_grad = False

        if self.deep_teacher:
            # Extend the teacher through pos_encoder + transformer_encoder so
            # target tokens are contextualised (data2vec-style).
            self.teacher_pos_encoder = copy.deepcopy(self.pos_encoder)
            self.teacher_transformer_encoder = copy.deepcopy(self.transformer_encoder)
            for p in self.teacher_pos_encoder.parameters():
                p.requires_grad = False
            for p in self.teacher_transformer_encoder.parameters():
                p.requires_grad = False

        # --- EMA schedule ---
        self.ema_momentum_start = ema_momentum
        self.ema_momentum_end = ema_momentum_end
        self.ema_schedule_steps = ema_schedule_steps
        self._ema_step = 0

        # --- Mask downsampler (matches GraviBERT's CNN downsampling) ---
        num_ds = gravibert_model.num_downsampling_layers
        self.mask_downsampler = nn.Sequential(
            *[
                nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
                for _ in range(num_ds)
            ]
        ).to(self.device)

        print(
            f"EMA Pretrainer initialized. d_model={self.d_model}, "
            f"num_downsampling_layers={num_ds}, "
            f"tau={ema_momentum}->{ema_momentum_end} over {ema_schedule_steps} steps, "
            f"deep_teacher={self.deep_teacher}"
        )

    @property
    def current_tau(self) -> float:
        if self.ema_schedule_steps <= 0:
            return self.ema_momentum_start
        t = min(self._ema_step / self.ema_schedule_steps, 1.0)
        return (
            self.ema_momentum_start
            + (self.ema_momentum_end - self.ema_momentum_start) * t
        )

    @torch.no_grad()
    def update_teacher(self):
        """Update teacher weights as EMA of student weights. Call after optimizer.step()."""
        tau = self.current_tau
        for sp, tp in zip(
            self.feature_extractor.parameters(),
            self.teacher_feature_extractor.parameters(),
        ):
            tp.data.mul_(tau).add_(sp.data, alpha=1.0 - tau)
        for sp, tp in zip(
            self.projection.parameters(), self.teacher_projection.parameters()
        ):
            tp.data.mul_(tau).add_(sp.data, alpha=1.0 - tau)
        if self.deep_teacher:
            for sp, tp in zip(
                self.pos_encoder.parameters(),
                self.teacher_pos_encoder.parameters(),
            ):
                tp.data.mul_(tau).add_(sp.data, alpha=1.0 - tau)
            for sp, tp in zip(
                self.transformer_encoder.parameters(),
                self.teacher_transformer_encoder.parameters(),
            ):
                tp.data.mul_(tau).add_(sp.data, alpha=1.0 - tau)
        self._ema_step += 1

    def forward(
        self,
        original_waveforms: torch.Tensor,
        masked_waveforms: torch.Tensor,
        padding_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ):
        B = original_waveforms.shape[0]

        # --- Student path: masked waveforms -> predicted tokens ---
        if masked_waveforms.dim() == 2:
            masked_waveforms = masked_waveforms.unsqueeze(1)

        masked_cnn_features = self.feature_extractor(masked_waveforms)
        masked_cnn_features_permuted = masked_cnn_features.transpose(1, 2)
        masked_tokens = self.projection(masked_cnn_features_permuted)
        masked_tokens_pe = self.pos_encoder(masked_tokens, has_cls=False)

        # Downsample masks
        padding_mask_out = (
            self.mask_downsampler(padding_mask.float().unsqueeze(1)).squeeze(1) > 0.5
        )
        loss_mask_out = (
            self.mask_downsampler(loss_mask.float().unsqueeze(1)).squeeze(1) > 0.5
        )

        encoder_padding_mask = ~padding_mask_out
        encoded_masked_tokens = run_transformer_encoder(
            self.transformer_encoder, masked_tokens_pe,
            src_key_padding_mask=encoder_padding_mask, num_prefix_tokens=0,
        )
        # Prediction head has BatchNorm1d which expects (B, C) or (B*L, C)
        B_enc, L_enc, D = encoded_masked_tokens.shape
        predicted_tokens = self.prediction_head(
            encoded_masked_tokens.reshape(-1, D)
        ).reshape(B_enc, L_enc, D)

        # --- Teacher path: original waveforms -> target tokens (no gradients) ---
        with torch.no_grad():
            if original_waveforms.dim() == 2:
                original_waveforms = original_waveforms.unsqueeze(1)
            self.teacher_feature_extractor.eval()
            teacher_cnn_features = self.teacher_feature_extractor(original_waveforms)
            teacher_cnn_features_permuted = teacher_cnn_features.transpose(1, 2)
            target_tokens = self.teacher_projection(teacher_cnn_features_permuted)

            if self.deep_teacher:
                # Extend teacher path through pos_encoder + transformer so the
                # target is contextualised. Uses the same padding mask the
                # student sees.
                self.teacher_transformer_encoder.eval()
                target_tokens = self.teacher_pos_encoder(target_tokens, has_cls=False)
                target_tokens = run_transformer_encoder(
                    self.teacher_transformer_encoder, target_tokens,
                    src_key_padding_mask=encoder_padding_mask, num_prefix_tokens=0,
                )

            # Instance normalization on targets (data2vec-style).
            # Normalizes each sample independently to zero mean and unit variance,
            # preventing target scale drift as the teacher evolves.
            target_mean = target_tokens.mean(dim=1, keepdim=True)
            target_var = target_tokens.var(dim=1, keepdim=True)
            target_tokens = (target_tokens - target_mean) / (target_var.sqrt() + 1e-6)

        # Loss on masked positions only
        target = target_tokens[loss_mask_out]
        prediction = predicted_tokens[loss_mask_out]

        if target.numel() == 0:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        else:
            loss = F.smooth_l1_loss(prediction, target)

        return loss


class GWPretrainerContrastive(nn.Module):
    """
    Stage 2 contrastive pretrainer for noise-invariant [CLS] representations.

    Given two views of the same GW injection (same clean signal, different noise
    realizations), trains the encoder so that the [CLS] token captures physics
    (shared across views) and ignores noise (different across views).

    Uses InfoNCE (NT-Xent) loss: positive pairs are two views of the same
    injection; in-batch negatives are views from different injections.

    The contrastive projection head is discarded after pretraining — only the
    backbone weights (feature_extractor, projection, pos_encoder, transformer,
    cls_token) are saved for downstream fine-tuning.
    """

    def __init__(
        self,
        gravibert_model,
        temperature: float = 0.1,
        proj_dim: int = 128,
        device: torch.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
    ):
        super().__init__()

        # Share components with the GraviBERT model (not copies)
        self.feature_extractor = gravibert_model.feature_extractor
        self.projection = gravibert_model.projection
        self.pos_encoder = gravibert_model.pos_encoder
        self.transformer_encoder = gravibert_model.transformer_encoder
        self.cls_token = gravibert_model.cls_token
        self.d_model = gravibert_model.d_model
        self.num_downsampling_layers = gravibert_model.num_downsampling_layers
        self.downsample_stride = gravibert_model.downsample_stride
        self.downsample_kernel = getattr(gravibert_model, "downsample_kernel", 2)
        self.device = device
        self.temperature = temperature

        # Contrastive projection head (SimCLR-style, discarded after pretraining)
        self.contrastive_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.BatchNorm1d(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, proj_dim),
        )

        print(
            f"Contrastive Pretrainer initialized. d_model={self.d_model}, "
            f"proj_dim={proj_dim}, temperature={temperature}"
        )

    def _encode_cls(self, x):
        """
        Extract [CLS] token embedding from a waveform input.

        Replicates GraviBERTFlow.forward_features() exactly so the [CLS]
        representation is identical at pretraining and fine-tuning time.

        Args:
            x: Input waveform [B, L] or [B, 1, L]

        Returns:
            cls_embedding: [B, d_model]
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        features = self.feature_extractor(x)
        features = features.transpose(1, 2)
        features = self.projection(features)

        batch_size = features.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        features = torch.cat((cls_tokens, features), dim=1)

        features = self.pos_encoder(features, has_cls=True)
        # No padding mask — v3 data is fixed-length, mask is always None
        features = run_transformer_encoder(
            self.transformer_encoder, features,
            src_key_padding_mask=None, num_prefix_tokens=1,
        )

        return features[:, 0]  # [CLS] token

    def _info_nce_loss(self, p1, p2):
        """
        Symmetric InfoNCE (NT-Xent) contrastive loss.

        Args:
            p1: L2-normalized projections from view 1, [B, proj_dim]
            p2: L2-normalized projections from view 2, [B, proj_dim]

        Returns:
            loss: scalar
        """
        B = p1.shape[0]
        # Concatenate both views: [2B, proj_dim]
        features = torch.cat([p1, p2], dim=0)
        # Cosine similarity matrix scaled by temperature: [2B, 2B]
        sim = torch.mm(features, features.t()) / self.temperature
        # Mask out self-similarities (diagonal)
        mask = torch.eye(2 * B, device=sim.device, dtype=torch.bool)
        sim.masked_fill_(mask, float("-inf"))
        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat(
            [
                torch.arange(B, 2 * B, device=sim.device),
                torch.arange(0, B, device=sim.device),
            ]
        )
        return F.cross_entropy(sim, labels)

    def forward(self, view1, view2, padding_mask=None):
        """
        Compute contrastive loss between two noise views of the same injections.

        Args:
            view1: [B, L] first noisy view (clean + original noise)
            view2: [B, L] second noisy view (clean + shuffled noise)
            padding_mask: [B, L] unused for v3 fixed-length data

        Returns:
            loss: scalar InfoNCE loss
        """
        # Extract [CLS] from both views
        z1 = self._encode_cls(view1)  # [B, d_model]
        z2 = self._encode_cls(view2)  # [B, d_model]

        # Project through contrastive head
        p1 = self.contrastive_head(z1)  # [B, proj_dim]
        p2 = self.contrastive_head(z2)  # [B, proj_dim]

        # L2-normalize for cosine similarity
        p1 = F.normalize(p1, dim=1)
        p2 = F.normalize(p2, dim=1)

        return self._info_nce_loss(p1, p2)


def get_model_by_name(config, device):
    """
    Get model instance based on architecture name in configuration. This is useful for fine-tuning tasks.

    Args:
        config: Configuration object
        device: PyTorch device

    Returns:
        Instantiated model
    """
    architecture = config.wandb.hyperparameters.get("architecture", "GraviBERTFlow")

    models = {
        "GraviBERT": GraviBERT,  # default model
        "GraviBERTFlow": GraviBERTFlow,  # flow model
        "toy": TransformerEncoder,  # test toy model
    }

    model_class = models.get(architecture)

    if model_class is None:
        raise ValueError(f"Unknown model architecture: {architecture}")

    return model_class(config, device).to(device)
