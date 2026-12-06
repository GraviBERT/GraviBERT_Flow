import json

# ----------------------------------------------------------#
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------#
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb
from library import *

# ----------------------------------------------------------#
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader
from tqdm import tqdm


def infer_encoding_type(model):
    """Derive the encoding name from module types (the pretrainer wrappers do
    not carry the config string). Distinguishes every branch except rope/none,
    which share NullPositionalEncoding — the encoder type resolves those."""
    from positional_encodings.encodings import (
        EndAlignedPositionalEncoding,
        LearnablePositionalEncoding,
        NullPositionalEncoding,
        PositionalEncoding,
    )
    from encoder_layer.encoder import RoPETransformerEncoder

    if isinstance(model.transformer_encoder, RoPETransformerEncoder):
        return "rope"
    pos = model.pos_encoder
    if isinstance(pos, LearnablePositionalEncoding):
        return "learnable"
    if isinstance(pos, EndAlignedPositionalEncoding):
        return "sinusoidal_end"
    if isinstance(pos, NullPositionalEncoding):
        return "none"
    if isinstance(pos, PositionalEncoding):
        return "sinusoidal"
    return "unknown"


def collect_shared_weights(model, is_contrastive, method=None):
    """Gather the shared-component weights saved for downstream fine-tuning.

    The PE table key is written only when the pos encoder actually has one
    (rope/none encodings carry positions inside the encoder layers instead).
    An "encoding" tag records which scheme produced the file — RoPE and
    absolute-PE encoders have interchangeable state-dict keys, so without the
    tag a cross-encoding load would succeed silently. A "pretrain_method" tag
    (e.g. "masked", "ema", "contrastive") is printed when the file is loaded.
    """
    shared_weights = {
        "feature_extractor": model.feature_extractor.state_dict(),
        "projection": model.projection.state_dict(),
        "transformer_encoder": model.transformer_encoder.state_dict(),
        "encoding": infer_encoding_type(model),
    }
    rope_base = getattr(model.transformer_encoder, "rope_base", None)
    if rope_base is not None:
        shared_weights["rope_base"] = rope_base
    pe = getattr(model.pos_encoder, "pe", None)
    if pe is not None:
        shared_weights["pos_encoder.pe"] = pe
    if is_contrastive:
        shared_weights["cls_token"] = model.cls_token.data
    if method is not None:
        shared_weights["pretrain_method"] = method
    return shared_weights


class PreTrainer:
    """
    Handles the self-supervised pre-training loop. Includes training and validation loop and logging to wandb.
    Supports both standard GWPretrainer and EMA-based GWPretrainerEMA models.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        save_dir: str,
        num_epochs: int,
        device: str,
        use_wandb: bool = True,
        early_stopping_patience: Optional[int] = None,
    ):
        """
        Initializes the PreTrainer.

        Args:
            model: The GWPretrainer or GWPretrainerEMA model wrapper.
            optimizer: The optimizer (e.g., AdamW).
            scheduler: The learning rate scheduler.
            train_loader: DataLoader for the training set.
            val_loader: DataLoader for the validation set.
            save_dir: Directory to save checkpoints and logs.
            num_epochs: The total number of epochs to train for.
            device: The device to run on ('cuda' or 'cpu').
            use_wandb (bool): If True, enables logging to Weights & Biases.
            early_stopping_patience: Stop training if validation loss does not
                improve for this many consecutive epochs. None disables early stopping.
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.save_dir = save_dir
        self.num_epochs = num_epochs
        self.device = device
        self.best_val_loss = float("inf")
        self.global_step = 0
        self.early_stopping_patience = early_stopping_patience
        self.epochs_without_improvement = 0

        self.has_ema = hasattr(self.model, "update_teacher")
        self.is_contrastive = hasattr(self.model, "contrastive_head")

        self.use_wandb = use_wandb and (wandb is not None)
        if self.use_wandb:
            # Watch the model to log gradients and parameters, criterion is in model.
            wandb.watch(self.model, log="all", log_freq=100)

        os.makedirs(save_dir, exist_ok=True)
        patience_str = str(early_stopping_patience) if early_stopping_patience else "disabled"
        if self.is_contrastive:
            self.pretrain_method = "contrastive"
        elif self.has_ema:
            deep = getattr(self.model, "deep_teacher", False)
            self.pretrain_method = "ema_deep" if deep else "ema"
        else:
            self.pretrain_method = "masked"
        print(
            f"PreTrainer initialized. Method: {self.pretrain_method}, "
            f"Early stopping: {patience_str}"
        )

    def pretrain(self, resume: bool = False):
        """
        Starts and manages the entire pre-training process.

        Args:
            resume: If True, attempt to load last_checkpoint.pth and continue training.
        """

        log_file_path = os.path.join(self.save_dir, "pretraining_log.csv")
        start_epoch = 0

        if resume:
            start_epoch = self._load_checkpoint()

        if not resume or start_epoch == 0:
            log_df = pd.DataFrame(
                columns=[
                    "epoch",
                    "avg_train_loss",
                    "avg_val_loss",
                    "learning_rate",
                    "duration_sec",
                ]
            )
            log_df.to_csv(log_file_path, index=False)

        training_start_time = time.time()
        print(f"Starting Pre-training from epoch {start_epoch + 1}...")

        for epoch in range(start_epoch, self.num_epochs):
            epoch_start_time = time.time()

            avg_train_loss = self._train_one_epoch(epoch)
            avg_val_loss = self._validate_one_epoch(epoch)

            epoch_duration = time.time() - epoch_start_time
            current_lr = self.optimizer.param_groups[0]["lr"]

            print(
                f"Epoch {epoch + 1} Summary | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | LR: {current_lr:.2e}"
            )

            epoch_results = {
                "epoch": epoch + 1,
                "avg_train_loss": avg_train_loss,
                "avg_val_loss": avg_val_loss,
                "learning_rate": current_lr,
                "duration_sec": epoch_duration,
            }
            pd.DataFrame([epoch_results]).to_csv(
                log_file_path, mode="a", header=False, index=False
            )
            # Flush CSV to disk so cluster cleanup copies the latest version
            with open(log_file_path, "rb") as _f:
                os.fsync(_f.fileno())

            log_dict = {
                "Epoch": epoch + 1,
                "Train Loss (Epoch)": avg_train_loss,
                "Validation Loss (Epoch)": avg_val_loss,
                "Learning Rate": current_lr,
            }
            if self.has_ema:
                log_dict["EMA Momentum (tau)"] = self.model.current_tau

            if self.use_wandb:
                wandb.log(log_dict)

            is_best = avg_val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = avg_val_loss
                self.epochs_without_improvement = 0
                self._save_best_weights()
            else:
                self.epochs_without_improvement += 1

            # Save resumable checkpoint every epoch
            self._save_checkpoint(epoch, avg_train_loss, avg_val_loss)

            if (epoch + 1) % 10 == 0:
                self._save_periodic_checkpoint(epoch + 1)

            # Early stopping check
            if (
                self.early_stopping_patience is not None
                and self.epochs_without_improvement >= self.early_stopping_patience
            ):
                print(
                    f"\nEarly stopping triggered after {self.early_stopping_patience} epochs "
                    f"without improvement (best val loss: {self.best_val_loss:.6f})."
                )
                break

        total_time = time.time() - training_start_time
        print(f"\nPre-training finished in {total_time / 3600:.2f} hours.")
        print(f"Best validation loss: {self.best_val_loss:.6f}")

    def _train_one_epoch(self, epoch_num: int) -> float:
        """
        Runs one epoch of training.
        """
        self.model.train()
        total_loss = 0
        iterator = tqdm(self.train_loader, desc=f"Epoch {epoch_num + 1} Training")

        for batch in iterator:
            if self.is_contrastive:
                view1, view2, padding = [b.to(self.device) for b in batch]
                loss = self.model(view1, view2, padding)
            else:
                original, masked, padding, loss_mask = [b.to(self.device) for b in batch]
                loss = self.model(original, masked, padding, loss_mask)

            if torch.isnan(loss) or torch.isinf(loss):
                print("Warning: NaN or Inf loss detected. Skipping update.")
                continue

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            # EMA teacher update (after optimizer step)
            if self.has_ema:
                self.model.update_teacher()

            if self.scheduler:  # cosine scheduler
                self.scheduler.step()

            self.global_step += 1
            total_loss += loss.item()

            postfix = {"loss": f"{loss.item():.5f}"}
            if self.has_ema:
                postfix["tau"] = f"{self.model.current_tau:.5f}"
            iterator.set_postfix(postfix)

            # Step-level wandb logging
            if self.use_wandb and self.global_step % 50 == 0:
                step_log = {
                    "Train Loss (Step)": loss.item(),
                    "Global Step": self.global_step,
                }
                if self.has_ema:
                    step_log["EMA Momentum (tau)"] = self.model.current_tau
                wandb.log(step_log)

        return total_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0

    def _validate_one_epoch(self, epoch_num: int) -> float:
        """
        Runs one epoch of validation.
        """
        self.model.eval()
        total_loss = 0
        iterator = tqdm(self.val_loader, desc=f"Epoch {epoch_num + 1} Validation")

        with torch.no_grad():
            for batch in iterator:
                if self.is_contrastive:
                    view1, view2, padding = [b.to(self.device) for b in batch]
                    loss = self.model(view1, view2, padding)
                else:
                    original, masked, padding, loss_mask = [
                        b.to(self.device) for b in batch
                    ]
                    loss = self.model(original, masked, padding, loss_mask)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    total_loss += loss.item()
                iterator.set_postfix(loss=loss.item())

        return total_loss / len(self.val_loader) if len(self.val_loader) > 0 else 0

    def _save_checkpoint(self, epoch, train_loss, val_loss):
        """
        Saves a full resumable checkpoint (model, optimizer, scheduler, EMA state).
        """
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict()
            if self.scheduler
            else None,
            "best_val_loss": self.best_val_loss,
            "global_step": self.global_step,
            "epochs_without_improvement": self.epochs_without_improvement,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        # Save EMA-specific state for correct resume
        if self.has_ema:
            checkpoint["ema_step"] = self.model._ema_step

        torch.save(checkpoint, os.path.join(self.save_dir, "last_checkpoint.pth"))

    def _load_checkpoint(self) -> int:
        """
        Loads a checkpoint for resuming training.

        Returns:
            The epoch to resume from (0 if no checkpoint found).
        """
        checkpoint_path = os.path.join(self.save_dir, "last_checkpoint.pth")
        if not os.path.exists(checkpoint_path):
            print("No checkpoint found. Starting from scratch.")
            return 0

        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.best_val_loss = checkpoint["best_val_loss"]
        self.global_step = checkpoint.get("global_step", 0)
        self.epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)

        if self.has_ema and "ema_step" in checkpoint:
            self.model._ema_step = checkpoint["ema_step"]

        start_epoch = checkpoint["epoch"]
        print(
            f"Resumed from epoch {start_epoch} (best val loss: {self.best_val_loss:.6f}, "
            f"global step: {self.global_step})"
        )
        return start_epoch

    def _save_best_weights(self):
        """
        Saves the weights of the core components for downstream fine-tuning.
        """
        shared_weights = collect_shared_weights(
            self.model, self.is_contrastive, method=self.pretrain_method
        )
        save_path = os.path.join(self.save_dir, "best_pretrained_weights.pth")
        torch.save(shared_weights, save_path)
        print(
            f"Saved new best weights to {save_path} (Val Loss: {self.best_val_loss:.6f})"
        )

        if self.use_wandb:
            wandb.run.summary["best_validation_loss"] = self.best_val_loss

    def _save_periodic_checkpoint(self, epoch):
        """
        Saves model every 10 epochs
        """
        save_path = os.path.join(self.save_dir, f"pretrained_weights_epoch_{epoch}.pth")
        torch.save(self.model.state_dict(), save_path)
        print("Periodic checkpoint saved")
