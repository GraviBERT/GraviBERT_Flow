# ----------------------------------------------------------#
import argparse
import hashlib
import math
import os

import torch
import torch.optim as optim

# ----------------------------------------------------------#
from config.config import Config, get_default_config
from dataset.dataset import get_dataset, get_loaders
from joblib import dump
from loss_functions import loss_fun as custom_losses
from models.encoder_transformer import get_model_by_name
from positional_encodings.encodings import LearnablePositionalEncoding
from trainer.trainer import Trainer
from utils.common import get_cosine_schedule_with_warmup, save_experiment_info, set_seed


def get_model(config, device):
    """
    Get model based on config using factory function
    """
    return get_model_by_name(config, device)


def require_pretrained_weights(path):
    """Stop with a clear error if the configured pretrained weights file is missing."""
    if path and os.path.isfile(path):
        return
    raise SystemExit(
        "ERROR: dataset.pretrained is true but the pretrained weights file was not "
        f"found: {path!r} (relative paths resolve from {os.getcwd()}).\n"
        "Set dataset.pretrained_model_path to a best_pretrained_weights.pth produced "
        "by pretrain.py, or set dataset.pretrained to false to train from scratch."
    )


def file_md5(path, chunk_size=1 << 20):
    """MD5 of a file, so the log identifies which weights were loaded."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def recalibrate_encoder_bn_stats(model, train_loader, device, num_batches):
    """Refresh encoder BatchNorm running_mean / running_var on fine-tune data
    before freezing.

    Self-supervised pretraining computes BN stats over masked waveforms (~15%
    zeroed segments). Running those stats in eval() over full-strain fine-tune
    inputs can amplify activations enough to push attention into NaN/Inf and
    surface as cuBLAS errors in the first attention layer. This pass walks
    ``num_batches`` of the train loader through the encoder in train() mode
    under no_grad, so BN buffers update from the actual fine-tune distribution.
    """
    if num_batches <= 0:
        return
    if not hasattr(model, "feature_extractor"):
        print("BN recalibration skipped: model has no feature_extractor.")
        return

    print(f"BN recalibration: warming encoder BN stats over {num_batches} batches...")
    was_training = model.feature_extractor.training
    model.feature_extractor.train()
    seen = 0
    with torch.no_grad():
        for batch_data in train_loader:
            inputs = batch_data[0].to(device)
            if inputs.dim() == 2:
                inputs = inputs.unsqueeze(1)
            _ = model.feature_extractor(inputs)
            seen += 1
            if seen >= num_batches:
                break
    if not was_training:
        model.feature_extractor.eval()
    print(f"BN recalibration done ({seen} batches consumed).")


def get_data_loaders(config):
    """
    Get data loaders based on config
    """
    print("Loading dataset...")

    try:
        # check the val_path and test_path, if these paths are not provided, the training dataset will be split
        train, val, test, y_train, y_val, y_test, scaler2 = get_dataset(
            config.dataset, config.dataset.val_path, config.dataset.test_path
        )

        train_loader, val_loader, test_loader = get_loaders(
            config.dataset, train, val, y_train, y_val, False, test, y_test
        )

        # print(f"Train data shape: {train.shape}")
        print(f"Train loader size: {len(train_loader)}")
        print(f"Val loader size: {len(val_loader)}")
        print(f"Test loader size: {len(test_loader)}")

        return train_loader, val_loader, test_loader, scaler2
    except Exception as e:
        print(f"Error loading dataset: {str(e)}")
        raise


def get_loss_optimizer_scheduler(model, config, train_loader):
    """
    Get loss function, optimizer and scheduler based on config
    """

    loss_type = config.wandb.hyperparameters.get("loss_function", "MSE")

    if loss_type == "MSE":
        loss_function = torch.nn.MSELoss()

    elif loss_type == "Huber":
        delta = config.wandb.hyperparameters.get("huber_delta", 0.1)
        loss_function = torch.nn.HuberLoss(delta=delta)

    elif loss_type == "LMSE":
        loss_function = custom_losses.LMSELoss()

    elif loss_type == "RMSLE":
        loss_function = custom_losses.RMSLELoss()

    elif loss_type == "MassRatioLoss":
        loss_function = custom_losses.MassRatioLoss()

    elif loss_type == "WMSE":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        out_dim = config.wandb.hyperparameters.get("out_dim", 4)
        weights = torch.tensor(
            config.wandb.hyperparameters.get("loss_w", [1.0] * out_dim)
        )
        weights = weights.to(device)
        loss_function = custom_losses.WeightedMSELoss(weights)

    elif loss_type == "L1Loss":
        loss_function = torch.nn.L1Loss()

    elif loss_type == "SmoothL1":
        loss_function = torch.nn.SmoothL1Loss()

    elif loss_type == "NLL":
        # Explicit NLL for flows
        loss_function = None

    else:
        raise ValueError(f"Unknown loss function: {loss_type}")

    print(f"Using loss function: {loss_type}")

    optimizer_type = config.wandb.hyperparameters.get("optimizer", "Adam")
    lr = config.wandb.hyperparameters.get("lr", 0.0001)
    encoder_lr_factor = config.wandb.hyperparameters.get("encoder_lr_factor", 1.0)

    # Optional LR scaling with the emulated (effective) batch size. Default "none"
    # leaves lr untouched, so existing configs are unaffected. Applied before the
    # optimizer is built so it propagates to every param group AND to the cosine
    # base lr (the LambdaLR multiplies the optimizer's base lr).
    lr_scale_mode = config.wandb.hyperparameters.get("lr_scale_with_accum", "none")
    _accum = max(1, int(config.wandb.hyperparameters.get("accumulation_steps", 1)))
    if lr_scale_mode == "linear":
        lr = lr * _accum
    elif lr_scale_mode == "sqrt":
        lr = lr * (_accum ** 0.5)
    elif lr_scale_mode != "none":
        raise ValueError(f"Unknown lr_scale_with_accum: {lr_scale_mode}")
    if lr_scale_mode != "none" and _accum > 1:
        print(
            f"LR scaled by accumulation_steps={_accum} (mode={lr_scale_mode}): "
            f"effective lr={lr:.3e}"
        )

    if encoder_lr_factor == 1.0:
        # === Default path: single learning rate for all parameters ===
        # Existing configs are bit-identical: when nothing is frozen,
        # the requires_grad filter is a no-op.
        trainable = [p for p in model.parameters() if p.requires_grad]
        if optimizer_type == "Adam":
            optimizer = optim.Adam(trainable, lr=lr)

        elif optimizer_type == "SGD":
            momentum = config.wandb.hyperparameters.get("momentum", 0.9)
            optimizer = optim.SGD(trainable, lr=lr, momentum=momentum)

        elif optimizer_type == "AdamW":
            weight_decay = config.wandb.hyperparameters.get("weight_decay", 0.01)
            optimizer = optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

        print(f"Using optimizer: {optimizer_type}, Learning Rate: {lr}")
    else:
        # === Differential learning rate path ===
        # Encoder (pretrained backbone) gets a reduced LR; flow/regression
        # head stays at the full LR. This protects pretrained features
        # from being washed out by noisy early gradients from the head.
        # See docs/finetune_cookbook.md.
        encoder_modules = []
        for attr in ("feature_extractor", "projection", "transformer_encoder"):
            if hasattr(model, attr):
                encoder_modules.append(getattr(model, attr))
        # pos_encoder is usually a non-trainable buffer but include it if
        # any of its parameters are trainable (learnable encoding case).
        if hasattr(model, "pos_encoder") and any(
            p.requires_grad for p in model.pos_encoder.parameters()
        ):
            encoder_modules.append(model.pos_encoder)

        encoder_params = [
            p for m in encoder_modules for p in m.parameters() if p.requires_grad
        ]
        encoder_param_ids = {id(p) for p in encoder_params}
        head_params = [
            p
            for p in model.parameters()
            if p.requires_grad and id(p) not in encoder_param_ids
        ]

        encoder_lr = lr * encoder_lr_factor
        param_groups = [
            {"params": encoder_params, "lr": encoder_lr},
            {"params": head_params, "lr": lr},
        ]

        if optimizer_type == "Adam":
            optimizer = optim.Adam(param_groups, lr=lr)

        elif optimizer_type == "SGD":
            momentum = config.wandb.hyperparameters.get("momentum", 0.9)
            optimizer = optim.SGD(param_groups, lr=lr, momentum=momentum)

        elif optimizer_type == "AdamW":
            weight_decay = config.wandb.hyperparameters.get("weight_decay", 0.01)
            optimizer = optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

        n_enc = sum(p.numel() for p in encoder_params)
        n_head = sum(p.numel() for p in head_params)
        print(f"Using optimizer: {optimizer_type} with differential LR")
        print(
            f"  encoder: lr={encoder_lr:.2e} "
            f"({len(encoder_params)} tensors, {n_enc:,} params)"
        )
        print(f"  head:    lr={lr:.2e} ({len(head_params)} tensors, {n_head:,} params)")
        print(f"  encoder_lr_factor = {encoder_lr_factor}")

    scheduler_type = config.wandb.hyperparameters.get("scheduler", None)

    if scheduler_type == "Exponential":
        gamma = config.wandb.hyperparameters.get("scheduler_gamma", 0.9)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    elif scheduler_type == "StepLR":
        step_size = config.wandb.hyperparameters.get("scheduler_step_size", 10)
        gamma = config.wandb.hyperparameters.get("scheduler_gamma", 0.9)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )

    elif scheduler_type == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, verbose=True
        )

    elif scheduler_type == "CosineWithWarmup":
        warmup_ratio = config.wandb.hyperparameters.get("warmup_ratio", 0.1)
        # Horizon in optimizer steps; ceil counts the end-of-epoch remainder.
        accum = max(1, int(config.wandb.hyperparameters.get("accumulation_steps", 1)))
        # A length-bucketed sampler reports its own optimizer-step count.
        _bsampler = getattr(train_loader, "batch_sampler", None)
        if hasattr(_bsampler, "optimizer_steps"):
            opt_steps_per_epoch = _bsampler.optimizer_steps(accum)
            print(
                f"Bucketed sampler: {len(train_loader)} batches -> "
                f"{opt_steps_per_epoch} optimizer steps/epoch "
                f"(sample budget {accum * _bsampler.base_batch_size})"
            )
            for L, (s_share, b_share, _) in sorted(
                _bsampler.class_step_shares(accum).items()
            ):
                print(
                    f"  class {L:6d}: samples {s_share:6.1%} | "
                    f"batches {b_share:6.1%} | steps {s_share:6.1%}"
                )
        else:
            opt_steps_per_epoch = math.ceil(len(train_loader) / accum)
        total_steps = opt_steps_per_epoch * config.wandb.hyperparameters.get(
            "epochs", 50
        )

        if total_steps is None:
            raise ValueError(
                "total_steps must be calculated for CosineWithWarmup scheduler"
            )

        warmup_steps = int(total_steps * warmup_ratio)

        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

    elif scheduler_type is None:
        scheduler = None

    else:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")

    if scheduler:
        print(f"Using scheduler: {scheduler_type}")

    return loss_function, optimizer, scheduler


def make(config, device, resume=False):
    """
    Create all components for the experiment
    """
    model = get_model(config, device)
    train_loader, val_loader, test_loader, scaler2 = get_data_loaders(config)
    architecture = config.wandb.hyperparameters.get("architecture", "GraviBERT")
    is_flow_model = architecture == "GraviBERTFlow"

    if config.dataset.pretrained:
        pretrained_weights_path = config.dataset.pretrained_model_path
        if os.path.exists(pretrained_weights_path):
            print(f"Loading pretrained weights from: {pretrained_weights_path}")
            pretrained_shared_weights = torch.load(
                pretrained_weights_path, map_location=device
            )
        else:
            # Only reachable with --test_only (model_pipeline stops training runs
            # earlier): the test loads best.pth, so the encoder weights are not needed.
            print(
                f"Note: pretrained weights not found at {pretrained_weights_path}; "
                "not needed for --test_only (best.pth is loaded)."
            )
            pretrained_shared_weights = None

        if pretrained_shared_weights is not None:
            # RoPE and absolute-PE encoders share state-dict keys, so a
            # cross-encoding load would succeed silently — check the tag
            # (absent in files predating it).
            saved_encoding = pretrained_shared_weights.get("encoding")
            model_encoding = config.wandb.hyperparameters.get(
                "encoding", "sinusoidal"
            ).lower()
            if saved_encoding is not None and saved_encoding != model_encoding:
                msg = (
                    f"Pretrained weights were produced with encoding="
                    f"{saved_encoding!r} but this run uses {model_encoding!r}."
                )
                if config.wandb.hyperparameters.get("allow_encoding_mismatch"):
                    print(f"WARNING: {msg} Proceeding (allow_encoding_mismatch).")
                else:
                    raise ValueError(
                        msg + " Set allow_encoding_mismatch=true for a "
                        "deliberate PE-transplant fine-tune."
                    )
            try:
                model.feature_extractor.load_state_dict(
                    pretrained_shared_weights["feature_extractor"]
                )
                model.projection.load_state_dict(
                    pretrained_shared_weights["projection"]
                )
                model.transformer_encoder.load_state_dict(
                    pretrained_shared_weights["transformer_encoder"]
                )
                loaded = ["feature_extractor", "projection", "transformer_encoder"]

                if "pos_encoder.pe" in pretrained_shared_weights and isinstance(
                    model.pos_encoder, LearnablePositionalEncoding
                ):
                    # Only learnable tables carry trained state. Deterministic
                    # (sinusoidal/end-aligned) tables are rebuilt at init and a
                    # file saved at a different t_samples_max would mismatch.
                    model.pos_encoder.load_state_dict(
                        {"pe": pretrained_shared_weights["pos_encoder.pe"]},
                        strict=False,
                    )
                    loaded.append("pos_encoder")

                if "cls_token" in pretrained_shared_weights:
                    model.cls_token.data.copy_(pretrained_shared_weights["cls_token"])
                    loaded.append("cls_token")

                print(
                    "Loaded pretrained backbone\n"
                    f"  file:       {os.path.abspath(pretrained_weights_path)}\n"
                    f"  md5:        {file_md5(pretrained_weights_path)}\n"
                    "  method:     "
                    f"{pretrained_shared_weights.get('pretrain_method', 'not recorded in file')}\n"
                    f"  encoding:   {saved_encoding or 'not recorded in file'}\n"
                    f"  components: {', '.join(loaded)}"
                )

            except KeyError as e:
                print(
                    f"Error loading weights: Missing key {e}. Check saved dictionary structure."
                )
                raise
            except RuntimeError as e:
                print(
                    f"Error loading weights: Mismatched keys or layers {e}. Check model definitions."
                )
                raise
            except Exception as e:
                print(
                    f"Error loading weights from {pretrained_weights_path}: {e}"
                )
                raise

    freeze_encoder = config.wandb.hyperparameters.get("freeze_encoder", False)
    if freeze_encoder:
        if not hasattr(model, "freeze_encoder"):
            raise RuntimeError(
                f"freeze_encoder=True but {type(model).__name__} has no freeze_encoder() method"
            )
        # On resume, the trainer reloads BN buffers from last_checkpoint.pth, so
        # any recal here would be wasted.
        bn_recal_batches = config.wandb.hyperparameters.get(
            "bn_recalibration_batches", 0
        )
        if bn_recal_batches > 0 and not resume:
            recalibrate_encoder_bn_stats(model, train_loader, device, bn_recal_batches)
        model.freeze_encoder()
        encoder_lr_factor = config.wandb.hyperparameters.get("encoder_lr_factor", 1.0)
        if encoder_lr_factor != 0 and encoder_lr_factor != 1.0:
            print(
                f"Warning: freeze_encoder=True overrides encoder_lr_factor={encoder_lr_factor}; "
                "encoder params will be excluded from the optimizer entirely."
            )
        print("Encoder frozen: requires_grad=False + BN forced to eval.")

    loss_function, optimizer, scheduler = get_loss_optimizer_scheduler(
        model, config, train_loader
    )

    return (
        model,
        train_loader,
        val_loader,
        test_loader,
        loss_function,
        optimizer,
        scheduler,
        scaler2,
        is_flow_model,
    )


def model_pipeline(config, output_dir="experiments", mode="both", resume=False):
    """
    Run the model pipeline with the given config
    """
    # Fail before any data loading or W&B init: training with "pretrained": true
    # must not silently fall back to a randomly initialised encoder.
    if config.dataset.pretrained and mode != "test":
        require_pretrained_weights(config.dataset.pretrained_model_path)

    experiment_slug = config.experiment_name.replace(", ", "_").replace(" ", "_")
    # experiment_slug = config.experiment_name
    experiment_dir = os.path.join(output_dir, experiment_slug)

    print(
        f"Saving experiment '{config.experiment_name}' to directory: {experiment_dir}"
    )

    save_experiment_info(config, experiment_dir, "training")

    # Initialize wandb only if use_wandb is True
    if config.wandb.use_wandb:
        try:
            import wandb

            if wandb.run is None:
                # Persist a stable run id so RESUME cycles (and walltime-split
                # jobs) continue ONE W&B run instead of creating a new run each
                # time. The id is generated on the first run and stored next to
                # the checkpoints; checkpoint_sync.sh ships wandb_run_id.txt to
                # storage so it survives across cycles.
                os.makedirs(experiment_dir, exist_ok=True)
                run_id_path = os.path.join(experiment_dir, "wandb_run_id.txt")
                if os.path.exists(run_id_path):
                    with open(run_id_path) as f:
                        wandb_run_id = f.read().strip()
                else:
                    wandb_run_id = wandb.util.generate_id()
                    with open(run_id_path, "w") as f:
                        f.write(wandb_run_id)

                wandb.init(
                    project=config.wandb.project,
                    name=config.experiment_name,
                    config=config.wandb.hyperparameters,
                    id=wandb_run_id,
                    resume="allow",
                )
        except ImportError:
            print("Warning: wandb not installed. Continuing without wandb logging.")
            config.wandb.use_wandb = False

    set_seed(config.dataset.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Learning rate: {config.wandb.hyperparameters['lr']}")

    (
        model,
        train_loader,
        val_loader,
        test_loader,
        loss_function,
        optimizer,
        scheduler,
        scaler2,
        is_flow_model,
    ) = make(config, device, resume=resume)

    print(
        f"Model architecture: {config.wandb.hyperparameters.get('architecture', 'unknown')}"
    )
    print(f"Flow-based model: {is_flow_model}")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model has {total_params:,} parameters ({trainable_params:,} trainable)")

    target_dim = config.wandb.hyperparameters.get("out_dim", 4)
    target_names = config.wandb.hyperparameters.get(
        "target_names", [f"target{i + 1}" for i in range(target_dim)]
    )

    print(experiment_dir)

    scaler_name = "scaler_targets.joblib"

    dump(scaler2, os.path.join(experiment_dir, scaler_name))

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        optimizer=optimizer,
        scheduler=scheduler,
        scheduler_type=config.wandb.hyperparameters.get("scheduler", None),
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_epochs=config.wandb.hyperparameters["epochs"],
        save_dir=experiment_dir,
        scaler_y=scaler2,
        device=device,
        early_stopping_patience=config.wandb.hyperparameters.get(
            "early_stopping_patience", 5
        ),
        accumulation_steps=config.wandb.hyperparameters.get("accumulation_steps", 1),
        target_names=target_names,
        use_wandb=config.wandb.use_wandb,
        log_interval=config.wandb.hyperparameters.get("log_interval", 10),
        wandb_config=config.wandb.hyperparameters,
        is_flow_model=is_flow_model,
        num_posterior_samples=config.wandb.hyperparameters.get(
            "num_posterior_samples", 1500
        ),
    )

    results = None

    if mode in ("both", "train"):
        trainer.train(resume_training=resume)

    if mode in ("both", "test"):
        # Test the model
        test_results_dir = os.path.join(experiment_dir, "test_results")
        use_test_loader = config.wandb.hyperparameters.get("use_test_loader", True)
        results = trainer.test(
            mc_dropout_enabled=True,
            num_mc_samples=100,
            test_loader=use_test_loader,
            output_dir=test_results_dir,
        )
    # Close wandb run if it was used
    if config.wandb.use_wandb:
        try:
            import wandb

            wandb.finish()
        except ImportError:
            pass

    return model, results


def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description="Run gravitational wave experiments")
    parser.add_argument("--config", type=str, help="Path to configuration JSON file")
    parser.add_argument(
        "--output_dir", type=str, default="experiments", help="Output directory"
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default="configurations",
        help="Directory containing experiment configs",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the last checkpoint",
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--train_only",
        action="store_true",
        help="Only train the model (skip testing)",
    )
    mode_group.add_argument(
        "--test_only",
        action="store_true",
        help="Only test the model (skip training, loads best checkpoint)",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = None

    if args.config:
        if os.path.exists(args.config):
            config = Config.load_json(args.config)
        else:
            print(f"Config file not found: {args.config}")
            exit(1)
    else:
        # Run with default config, this is the most common way to run experiment
        config = get_default_config()

    # Login to wandb only if use_wandb is True
    if config.wandb.use_wandb:
        try:
            import wandb

            wandb.login()
        except ImportError:
            print("Warning: wandb not installed. Disabling wandb logging.")
            config.wandb.use_wandb = False

    if args.train_only:
        mode = "train"
    elif args.test_only:
        mode = "test"
    else:
        mode = "both"

    model_pipeline(config, args.output_dir, mode=mode, resume=args.resume)
