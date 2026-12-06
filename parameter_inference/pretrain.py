# ----------------------------------------------------------#
import argparse
import os
from datetime import datetime

import torch

# ----------------------------------------------------------#
from config.config import Config, get_default_config
from dataset.dataset import get_contrastive_dataloaders, get_pretraining_dataloaders
from models.encoder_transformer import (
    GraviBERT,
    GWPretrainer,
    GWPretrainerContrastive,
    GWPretrainerEMA,
)
from positional_encodings.encodings import LearnablePositionalEncoding
from trainer.pretrainer import PreTrainer
from utils.common import get_cosine_schedule_with_warmup, save_experiment_info


def pretrain_pipeline(config: Config, resume: bool = False):
    """
    Sets up and runs the self-supervised pre-training pipeline.
    """

    # Initialize wandb only if use_wandb is True
    if config.wandb.use_wandb:
        try:
            import wandb

            if wandb.run is None:
                exp_dir = config.pretrain.pretrain_output_dir
                os.makedirs(exp_dir, exist_ok=True)
                run_id_path = os.path.join(exp_dir, "wandb_run_id.txt")

                wandb_kwargs = dict(
                    project=config.pretrain.project,
                    name=config.experiment_name + "_pretrain",
                    config=config.to_dict(),
                )

                if resume and os.path.exists(run_id_path):
                    try:
                        with open(run_id_path) as f:
                            prior_id = f.read().strip()
                        if prior_id:
                            wandb_kwargs["id"] = prior_id
                            wandb_kwargs["resume"] = "allow"
                            print(
                                f"W&B: resuming run id '{prior_id}' from {run_id_path}"
                            )
                    except Exception as e:
                        print(
                            f"W&B: could not read {run_id_path} ({e}); creating fresh run."
                        )
                elif resume:
                    print(
                        f"W&B: --resume set but no {run_id_path} — creating new run."
                    )

                wandb.init(**wandb_kwargs)

                try:
                    with open(run_id_path, "w") as f:
                        f.write(wandb.run.id)
                except Exception as e:
                    print(
                        f"W&B: failed to persist run id ({e}); future resumes may fork."
                    )
        except ImportError:
            print("Warning: wandb not installed. Continuing without wandb logging.")
            config.wandb.use_wandb = False

    save_experiment_info(config, config.pretrain.pretrain_output_dir, "pretrain")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    use_contrastive = getattr(config.pretrain, "use_contrastive", False)

    if use_contrastive:
        # --- Stage 2: Contrastive pretraining ---
        train_loader, val_loader = get_contrastive_dataloaders(
            train_file_path=config.dataset.simGWpath,
            val_file_path=config.dataset.val_path,
            batch_size=config.pretrain.batch_size,
            max_length=config.dataset.t_samples,
            lazy_loading=config.dataset.lazy_loading,
            lazy_data_root=config.dataset.lazy_data_root,
        )

        gravibert_model = GraviBERT(config, device).to(device)

        # Load stage 1 pretrained weights
        weights_path = getattr(config.pretrain, "pretrained_weights_path", None)
        if not weights_path or not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Contrastive pretraining requires stage 1 weights. Got: {weights_path}"
            )
        pretrained_weights = torch.load(weights_path, map_location=device)
        gravibert_model.feature_extractor.load_state_dict(
            pretrained_weights["feature_extractor"]
        )
        gravibert_model.projection.load_state_dict(pretrained_weights["projection"])
        gravibert_model.transformer_encoder.load_state_dict(
            pretrained_weights["transformer_encoder"]
        )
        # Only learnable tables carry trained state; deterministic tables are
        # rebuilt at init (a file saved at another t_samples_max would
        # shape-mismatch). Mirrors the main.py fine-tune load.
        if "pos_encoder.pe" in pretrained_weights and isinstance(
            gravibert_model.pos_encoder, LearnablePositionalEncoding
        ):
            gravibert_model.pos_encoder.load_state_dict(
                {"pe": pretrained_weights["pos_encoder.pe"]}, strict=False
            )
        else:
            print("pos_encoder.pe absent or deterministic - using freshly built encoding.")
        print(f"Loaded stage 1 pretrained weights from: {weights_path}")

        mae_model = GWPretrainerContrastive(
            gravibert_model,
            temperature=getattr(config.pretrain, "contrastive_temperature", 0.1),
            proj_dim=getattr(config.pretrain, "contrastive_proj_dim", 128),
            device=device,
        ).to(device)
    else:
        # --- Stage 1: Masked reconstruction pretraining ---
        train_loader, val_loader = get_pretraining_dataloaders(
            train_file_path=config.dataset.simGWpath,
            val_file_path=config.dataset.val_path,
            batch_size=config.pretrain.batch_size,
            masking_ratio=config.pretrain.masking_ratio,
            mask_segment_mean_len=config.pretrain.mask_segment_len,
            max_length=config.dataset.t_samples,
            lazy_loading=config.dataset.lazy_loading,
            lazy_data_root=config.dataset.lazy_data_root,
            length_classes=getattr(config.dataset, "length_classes", None),
        )

        gravibert_model = GraviBERT(config, device).to(device)

        use_ema = config.pretrain.use_ema
        if use_ema:
            steps_per_epoch = len(train_loader)
            total_training_steps = steps_per_epoch * config.pretrain.epochs
            ema_schedule_steps = int(
                total_training_steps * config.pretrain.ema_schedule_fraction
            )

            deep_teacher = getattr(config.pretrain, "deep_teacher", False)
            mae_model = GWPretrainerEMA(
                gravibert_model,
                ema_momentum=config.pretrain.ema_momentum,
                ema_momentum_end=config.pretrain.ema_momentum_end,
                ema_schedule_steps=ema_schedule_steps,
                deep_teacher=deep_teacher,
                device=device,
            ).to(device)
            depth_label = "deep (CNN+proj+pos+transformer)" if deep_teacher \
                else "shallow (CNN+proj)"
            print(
                f"Using EMA pretrainer with {depth_label} teacher "
                f"(tau: {config.pretrain.ema_momentum} -> "
                f"{config.pretrain.ema_momentum_end}, schedule: {ema_schedule_steps} steps)"
            )
        else:
            mae_model = GWPretrainer(gravibert_model).to(device)
            print("Using standard pretrainer (no EMA)")

    optimizer = torch.optim.AdamW(mae_model.parameters(), lr=config.pretrain.lr)

    warmup_ratio = config.wandb.hyperparameters.get("warmup_ratio", 0.1)  # usually 0.1
    steps_per_epoch = len(train_loader)
    total_steps = (
        steps_per_epoch * config.pretrain.epochs if steps_per_epoch > 0 else None
    )

    if total_steps is None:
        raise ValueError(
            "total_steps must be calculated for CosineWithWarmup scheduler"
        )

    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    pretrainer = PreTrainer(
        model=mae_model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        save_dir=config.pretrain.pretrain_output_dir,
        num_epochs=config.pretrain.epochs,
        device=device,
        use_wandb=config.wandb.use_wandb,
        early_stopping_patience=getattr(
            config.pretrain, "early_stopping_patience", None
        ),
    )

    pretrainer.pretrain(resume=resume)

    # Close wandb run if it was used
    if config.wandb.use_wandb:
        try:
            import wandb

            wandb.finish()
        except ImportError:
            pass

    print("Pre-training finished successfully.")


def parse_args():
    """
    Parses command-line arguments for pre-training.
    """
    parser = argparse.ArgumentParser(description="Run Pre-training for GW models.")
    parser.add_argument(
        "--config", type=str, help="Path to the pre-training JSON configuration file."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last_checkpoint.pth in the experiment directory.",
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        default=None,
        help=(
            "Explicit experiment directory (relative or absolute). Bypasses "
            "timestamped auto-naming and glob-based resume lookup. With --resume, "
            "loads last_checkpoint.pth from this directory. Without --resume, "
            "trains fresh into this directory."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = None

    if args.config:
        if os.path.exists(args.config):
            print(f"Loading configuration from: {args.config}")
            config = Config.load_json(args.config)
        else:
            print(f"Error: Config file not found at {args.config}")
            exit()  # Exit if the specified config is not found

    else:
        # A default run might not be as useful for pre-training,
        # but you can keep it for simple tests.
        print("No config specified. Running with default parameters.")
        config = get_default_config()

    if config:
        # Login to wandb only if use_wandb is True
        if config.wandb.use_wandb:
            try:
                import wandb

                wandb.login()
            except ImportError:
                print("Warning: wandb not installed. Disabling wandb logging.")
                config.wandb.use_wandb = False

        if args.exp_dir:
            exp_dir = args.exp_dir
            if args.resume and not os.path.exists(exp_dir):
                print(
                    f"WARNING: --resume set but --exp_dir '{exp_dir}' missing. Training fresh."
                )
            elif (not args.resume) and os.path.exists(exp_dir):
                print(
                    f"NOTE: --exp_dir '{exp_dir}' exists and --resume not set. May overwrite."
                )
            os.makedirs(exp_dir, exist_ok=True)
            config.pretrain.pretrain_output_dir = exp_dir

        elif args.resume:
            # Legacy behaviour preserved unchanged.
            exp_dir = config.pretrain.pretrain_output_dir
            if not os.path.exists(exp_dir):
                import glob

                pattern = os.path.join(
                    "experiments", f"{config.experiment_name}_pretrain_*"
                )
                matches = sorted(glob.glob(pattern))
                if matches:
                    exp_dir = matches[-1]
                    print(f"Resuming from (glob): {exp_dir}")
                else:
                    print(
                        "WARNING: --resume specified but no previous experiment found. Starting fresh."
                    )
                    exp_dir = os.path.join(
                        "experiments",
                        f"{config.experiment_name}_pretrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    )
            config.pretrain.pretrain_output_dir = exp_dir

        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            config.pretrain.pretrain_output_dir = os.path.join(
                "experiments", f"{config.experiment_name}_pretrain_{timestamp}"
            )

        # Run the pre-training pipeline
        pretrain_pipeline(config, resume=args.resume)
