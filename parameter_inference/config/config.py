import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

"""
Configuration file for experiments.

The most simple way to run experiment is to select all experiment parameters here and then run: python main.py
"""


@dataclass
class DatasetConfig:
    # Basic dataset parameters
    name: str = "Datasetnoise"  # default, please use this dataset

    # path to the train dataset (.json for index-based, .h5 for HDF5 copies)
    simGWpath: str = "splits/train.json"

    # path to the test and validation dataset
    val_path: str = "splits/val.json"
    test_path: str = "splits/test.json"

    # for testing the trained model
    output_dir: str = "newapprox_training_from_scratch"

    # basic settings
    shuffle: bool = True
    batch_size: int = 250
    num_workers: int = 4
    pin_memory: bool = False

    # load pretrained weights if initialized
    pretrained: bool = True
    pretrained_model_path: str = "mae_snr10_100000/best_pretrained_weights.pth"  #'mae_snr10_100000/best_pretrained_weights.pth'

    # sizes of test and val split
    test_size: float = 0.1
    test_ratio: float = 0.1 / 0.9

    seed: int = 42
    t_samples: int = 16384

    length_classes: Optional[List[int]] = None
    # Sizes the positional-encoding table (defaults to t_samples). Set to the
    # longest class (e.g. 65536) for v4 runs.
    t_samples_max: Optional[int] = None

    # if we want to use minmax or standardization on the targets
    normalize: bool = True  # works better with NFs
    min_max: bool = False
    scale_targets: bool = True
    # apply log-transform to distance before scaling (reduces heavy tail for NFs)
    log_distance: bool = False
    # apply logit transform to bounded params + log to distance before StandardScaler
    logit_boundary: bool = False

    # Lazy loading: read waveforms from HDF5 on demand instead of loading all into RAM.
    # NOTE: only the pretraining loaders (pretrain.py) use lazy_loading and
    # lazy_data_root. Supervised training / fine-tuning (main.py) currently
    # ignores both and loads the data eagerly.
    lazy_loading: bool = False
    # Override the data root for resolving relative shard paths in JSON index
    # files (e.g. $SCRATCHDIR/dataset when the data is copied to a scratch disk).
    lazy_data_root: str = ""

    # Configurable target parameters — order determines column indices for scalers.
    # Supported: "mass1", "mass2", "chi_eff", "distance", "inclination"
    target_params: List[str] = field(
        default_factory=lambda: ["mass1", "mass2", "chi_eff", "distance"]
    )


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
            "lr": 5e-5,  # 5e-4,
            "epochs": 120,
            "loss_function": "NLL",
            "loss_w": [1.0, 1.0, 1.0, 1.0],
            "huber_delta": 0.1,
            "optimizer": "AdamW",
            "momentum": 0.9,
            "weight_decay": 0.01,
            "scheduler": "CosineWithWarmup",  # [CosineWithWarmup, ReduceLROnPlateau] The trainer code can handle different types of schedulers
            "scheduler_gamma": 0.9,
            "scheduler_step_size": 10,
            "warmup_ratio": 0.1,
            "min_lr_ratio": 0.01,  # not used right now: the cosine schedule decays to 0
            "total_steps": None,
            "early_stopping_patience": None,  # we use best checkpoint strategy
            # Differential learning rate: encoder gets lr * encoder_lr_factor,
            # head (regression/flow) gets full lr. Default 1.0 preserves
            # the original single-LR behavior for all existing configs.
            "encoder_lr_factor": 1.0,
            "accumulation_steps": 1,  # --> 1 = basic, classic training
            "log_interval": 10,
            "visualize": False,  # not working now
            "use_test_loader": True,
            "target_names": ["mass1", "mass2", "chi_eff", "distance"],
            # Encoder
            # encoding: sinusoidal | sinusoidal_end | rope | none | learnable
            "encoding": "sinusoidal",
            # RoPE theta; large base for ~8k-token windows. NB: load_json
            # replaces this dict wholesale, so a JSON config selecting
            # encoding=rope must set rope_base explicitly to override the
            # models' .get() fallback (same value).
            "rope_base": 160000.0,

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
            # Mass regresion head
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
            "num_posterior_samples": 1500,
            "details": "",  # details for the WandB, this is just to have more information about experiment stored
            "filters": "time domain",
        }

    def update_from_dataset(self, dataset_config: DatasetConfig):
        """
        Update hyperparameters from dataset configuration
        """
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
    """
    Configuration settings specific to the pre-training task.
    """

    project: str = "GraviBERTFlow-testing"
    pretrain_output_dir: str = "pretraining"
    epochs: int = 200
    batch_size: int = 256
    lr: float = 1e-4
    masking_ratio: float = 0.15
    mask_segment_len: int = 32
    # EMA teacher settings
    use_ema: bool = False
    ema_momentum: float = 0.999
    ema_momentum_end: float = 0.9999
    ema_schedule_fraction: float = 0.8
    # When True, the EMA teacher also includes pos_encoder + transformer_encoder
    # so target tokens are contextualised (data2vec-style). When False (default),
    # the teacher is shallow: CNN + projection only.
    deep_teacher: bool = False
    # Early stopping: stop if val loss does not improve for this many epochs (None = disabled)
    early_stopping_patience: Optional[int] = None
    # Contrastive (stage 2) settings
    use_contrastive: bool = False
    contrastive_temperature: float = 0.1
    contrastive_proj_dim: int = 128
    pretrained_weights_path: Optional[str] = None


@dataclass
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    wandb: WandBConfig = field(default_factory=WandBConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)

    experiment_name: str = "First NF testing, large SNR10 dataset, pretrained, 5e-3lr"
    output_dir: str = "experiments"

    def __post_init__(self):
        """
        Initialize WandB configuration with dataset parameters.

        Auto-derives out_dim, target_names, and loss_w from dataset.target_params
        so that the user only needs to set one field.
        """
        self.wandb.update_from_dataset(self.dataset)

        # Synchronise target-dependent hyperparameters with target_params
        n_targets = len(self.dataset.target_params)
        hp = self.wandb.hyperparameters
        hp["out_dim"] = n_targets
        hp["target_names"] = list(self.dataset.target_params)
        if len(hp.get("loss_w", [])) != n_targets:
            hp["loss_w"] = [1.0] * n_targets

    def to_dict(self):
        """
        Convert config to dictionary for saving/loading
        """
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
        """
        Save configuration to JSON file
        """
        if filename is None:
            os.makedirs(self.output_dir, exist_ok=True)
            filename = os.path.join(self.output_dir, f"{self.experiment_name}.json")

        with open(filename, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

        return filename

    @classmethod
    def load_json(cls, filename):
        """
        Load configuration from JSON file
        """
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

        pretrain_config = PretrainConfig(**config_dict.get("pretrain", {}))

        config = cls(
            dataset=dataset_config,
            wandb=wandb_config,
            pretrain=pretrain_config,
            experiment_name=config_dict.get("experiment_name", "default_experiment"),
            output_dir=config_dict.get("output_dir", "configurations"),
        )

        return config

    def update_hyperparameter(self, key, value):
        """
        Update a single hyperparameter
        """
        self.wandb.hyperparameters[key] = value

        # special case for seq_len which should match t_samples
        if key == "t_samples" and hasattr(self.dataset, "t_samples"):
            self.dataset.t_samples = value
            self.wandb.hyperparameters["seq_len"] = value
        elif key == "seq_len" and hasattr(self.dataset, "t_samples"):
            self.dataset.t_samples = value


# create a default configuration
def get_default_config():
    """
    Get the default configuration
    """
    return Config()
