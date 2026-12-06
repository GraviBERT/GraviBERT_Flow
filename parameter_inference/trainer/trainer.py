import json

# ----------------------------------------------------------#
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import aquarel  # for plots

# ----------------------------------------------------------#
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb
from aquarel import load_theme
from library import *
from matplotlib.colors import LogNorm
from scipy.stats import binned_statistic_2d

# ----------------------------------------------------------#
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from trainer.visualizer import Visualizer


class Trainer:
    """
    Trainer class for experiments. The trainer contains training and evaluating scripts.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        criterion: Optional[torch.nn.Module],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        scheduler_type: Optional[str] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        num_epochs: int = 100,
        save_dir: str = "experiments/default",
        scaler_y: Optional[Any] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        early_stopping_patience: Optional[int] = 5,
        accumulation_steps: int = 1,
        target_names: Optional[List[str]] = None,
        use_wandb: bool = True,
        log_interval: int = 10,
        wandb_config: Optional[Dict[str, Any]] = None,
        is_flow_model: bool = False,
        num_posterior_samples: int = 1000,
    ):
        """
        Initialize the Trainer class.

        Args:
            model: The neural network model
            criterion: Loss function
            optimizer: Optimizer algorithm
            scheduler: Learning rate scheduler (optional)
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            test_loader: DataLoader for test data
            num_epochs: Maximum number of training epochs
            save_dir: Directory to save model checkpoints and results
            scaler_y: Scaler for inverse transforming target values
            device: Device to run on ('cuda' or 'cpu')
            early_stopping_patience: Number of epochs with no improvement before stopping
            accumulation_steps: Number of batches to accumulate gradients over
            target_names: List of target names for metrics and visualization
            use_wandb: Whether to use Weights & Biases for logging
            log_interval: Number of batches between logging
            wandb_config: Additional configuration to log to wandb
        """

        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scheduler_type = scheduler_type

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.num_epochs = num_epochs
        self.early_stopping_patience = early_stopping_patience
        self.accumulation_steps = accumulation_steps

        self._bucket_sampler = getattr(train_loader, "batch_sampler", None)
        if not hasattr(self._bucket_sampler, "optimizer_steps"):
            self._bucket_sampler = None
        self._accum_target = (
            max(1, accumulation_steps * self._bucket_sampler.base_batch_size)
            if self._bucket_sampler is not None
            else None
        )
        self.device = device
        self.mae_criterion = torch.nn.L1Loss()  # for calculating MAE inside the training loop and validation loop (better for tensors)

        self.best_val_loss = float("inf")
        self.epoch_no_improvement = 0
        self.train_example_ct = 0
        self.val_example_ct = 0
        self.global_example_ct = 0

        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.scaler_y = scaler_y

        if test_loader is not None and hasattr(test_loader.dataset, "tensors"):
            target_dim = (
                test_loader.dataset.tensors[1].shape[1]
                if len(test_loader.dataset.tensors[1].shape) > 1
                else 1
            )
        elif test_loader is not None and hasattr(test_loader.dataset, "targets"):
            # LazyHDF5Dataset stores targets as a numpy array
            target_dim = test_loader.dataset.targets.shape[1]
        else:
            target_dim = 1

        if target_names is None:
            self.target_names = [f"target{i + 1}" for i in range(target_dim)]
        else:
            self.target_names = target_names

        self.use_wandb = use_wandb
        self.log_interval = log_interval
        self.wandb_config = wandb_config

        # Initialize visualizer
        self.visualizer = Visualizer(target_names=self.target_names)

        self._print_config_summary()

        self.is_flow_model = is_flow_model
        self.num_posterior_samples = num_posterior_samples

        _wc = self.wandb_config or {}
        self.save_swa_checkpoints = bool(_wc.get("save_swa_checkpoints", False))
        self.swa_start_frac = float(_wc.get("swa_start_frac", 0.75))
        self.swa_ckpt_every = max(1, int(_wc.get("swa_ckpt_every", 1)))
        self.swa_start_epoch = max(1, int(self.swa_start_frac * self.num_epochs))
        if self.save_swa_checkpoints:
            print(
                f"SWA tail-checkpoint saving ON: state_dict every {self.swa_ckpt_every} "
                f"epoch(s) from epoch {self.swa_start_epoch} → swa_ckpts/"
            )

        _mgn = _wc.get("max_grad_norm", 5.0)
        self.max_grad_norm = float(_mgn) if _mgn else None

        # Gradient-runaway circuit breaker: abort after grad_runaway_patience
        # consecutive steps above grad_runaway_threshold (0/null disables).
        _grt = _wc.get("grad_runaway_threshold", 1.0e4)
        self.grad_runaway_threshold = float(_grt) if _grt else None
        self.grad_runaway_patience = int(_wc.get("grad_runaway_patience", 200))
        self._grad_runaway_streak = 0
        self._grad_runaway_peak = 0.0
        self.grad_warn_per_epoch = int(_wc.get("grad_warn_per_epoch", 20))
        self._grad_warn_shown = 0
        self._grad_warn_suppressed = 0
        self._grad_norm_by_len = {}

        self.early_stop_metric = _wc.get("early_stop_metric", "val_loss")
        self.calibration_eval_every = max(1, int(_wc.get("calibration_eval_every", 5)))
        self.calibration_eval_events = int(_wc.get("calibration_eval_events", 256))
        self.calibration_combo_weight = float(_wc.get("calibration_combo_weight", 1.0))
        self._calib_inputs = None  # fixed seeded val subset, built lazily
        self._calib_targets = None

        # Contour evolution monitoring (set up lazily in train())
        self._contour_monitor_inputs = None
        self._contour_monitor_targets = None
        self._contour_monitor_indices = None
        self._contour_samples_history = {}  # {epoch: [n_waveforms, n_samples, n_params]}

    def _print_config_summary(self):
        """
        Print a summary of the trainer configuration
        """
        print("\n" + "=" * 50)
        print("TRAINER CONFIGURATION")
        print("=" * 50)
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Criterion: {self.criterion.__class__.__name__}")
        print(f"Optimizer: {self.optimizer.__class__.__name__}")
        print(
            f"Scheduler: {self.scheduler.__class__.__name__ if self.scheduler else 'None'}"
        )
        print(f"Device: {self.device}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Early stopping patience: {self.early_stopping_patience}")
        print(f"Gradient accumulation steps: {self.accumulation_steps}")
        print(f"Target names: {self.target_names}")
        if self.train_loader:
            print(f"Training examples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation examples: {len(self.val_loader.dataset)}")
        if self.test_loader:
            print(f"Test examples: {len(self.test_loader.dataset)}")
        print("=" * 50 + "\n")

    def train(self, resume_training: bool = False) -> pd.DataFrame:
        """
        Train the model with logging, checkpointing, and optional resumption.

        Args:
            resume_training: Whether to resume from the last checkpoint.

        Returns:
            Pandas DataFrame containing the full training history.
        """
        if self.train_loader is None or self.val_loader is None:
            raise ValueError(
                "Training and validation data loaders must be provided for training"
            )

        log_file_path = os.path.join(self.save_dir, "training_log.csv")
        best_checkpoint_info_path = os.path.join(
            self.save_dir, "best_checkpoint_info.json"
        )

        start_epoch = 0

        if not resume_training or not os.path.exists(log_file_path):
            log_df = pd.DataFrame(
                columns=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "learning_rate",
                    "epoch_duration_sec",
                ]
            )
            log_df.to_csv(log_file_path, index=False)
            self.best_val_loss = float("inf")
            best_epoch = 0
        else:
            print(f"Resuming training, loading log from {log_file_path}")
            checkpoint_path = os.path.join(self.save_dir, "last_checkpoint.pth")
            if os.path.exists(checkpoint_path):
                start_epoch = self._load_checkpoint(checkpoint_path)
                print(
                    f"Resumed training from epoch {start_epoch}. Best validation loss so far: {self.best_val_loss:.4f}"
                )
                # Truncate CSV to match checkpoint epoch to avoid duplicate rows
                # (the job may have been killed after writing the CSV row but
                # before saving the checkpoint, or vice versa)
                log_df = pd.read_csv(log_file_path)
                log_df = log_df[log_df["epoch"] < start_epoch + 1]
                log_df.to_csv(log_file_path, index=False)
                with open(log_file_path, "rb") as _f:
                    os.fsync(_f.fileno())
                print(
                    f"Training log truncated to {len(log_df)} rows (up to epoch {start_epoch})."
                )

                # Belt-and-suspenders: a resumed wandb run (resume="allow")
                # keeps its prior internal step. If our reconstructed counter is
                # behind it (e.g. checkpoints predating the global_example_ct
                # key), bump past it so no resumed log is silently dropped.
                if self.use_wandb and wandb.run is not None:
                    self.global_example_ct = max(
                        self.global_example_ct, wandb.run.step + 1
                    )
                    print(
                        f"W&B logging step set to {self.global_example_ct} "
                        f"(wandb.run.step={wandb.run.step})."
                    )

        if self.use_wandb:
            wandb.watch(
                self.model, self.criterion, log="all", log_freq=self.log_interval
            )

        # Set up contour monitoring for flow models
        if self.is_flow_model:
            self._setup_contour_monitoring(n_waveforms=8)

        start_time = time.time()

        for epoch in range(start_epoch, self.num_epochs):
            epoch_start_time = time.time()

            train_loss = self._train_one_epoch(epoch)
            val_loss = self._validate_one_epoch(epoch)

            epoch_time = time.time() - epoch_start_time
            current_lr = self.optimizer.param_groups[0]["lr"]

            epoch_results = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": current_lr,
                "epoch_duration_sec": epoch_time,
            }

            pd.DataFrame([epoch_results]).to_csv(
                log_file_path, mode="a", header=False, index=False
            )
            # Flush CSV to disk so cluster cleanup copies the latest version
            with open(log_file_path, "rb") as _f:
                os.fsync(_f.fileno())

            if self.scheduler:
                if self.scheduler_type == "ReduceLROnPlateau":
                    self.scheduler.step(val_loss)
                elif self.scheduler_type != "CosineWithWarmup":
                    self.scheduler.step()

            print(
                f"Epoch {epoch + 1}/{self.num_epochs} - {epoch_time:.1f}s - "
                f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}"
            )

            # Decide the quantity to select/early-stop on. Default "val_loss"
            # reproduces the original behaviour exactly. In calibration/combo
            # mode selection happens ONLY on calibration-eval epochs, so the
            # patience counter is measured in units of calibration evals.
            monitored = val_loss
            do_selection = True
            if self.early_stop_metric != "val_loss" and self.is_flow_model:
                if (epoch + 1) % self.calibration_eval_every == 0:
                    ks_mean = self._compute_calibration_score()
                    if self.early_stop_metric == "calibration":
                        monitored = ks_mean
                    elif self.early_stop_metric == "combo":
                        monitored = val_loss + self.calibration_combo_weight * ks_mean
                    else:
                        raise ValueError(
                            f"Unknown early_stop_metric: {self.early_stop_metric}"
                        )
                    print(
                        f"  calibration ks_mean={ks_mean:.4f} -> "
                        f"monitored ({self.early_stop_metric})={monitored:.4f}"
                    )
                else:
                    do_selection = False  # not an eval epoch: leave best/patience alone

            if do_selection:
                is_best = monitored < self.best_val_loss
            else:
                is_best = False

            if is_best:
                print(
                    f"New best model found! Monitored improved from {self.best_val_loss:.4f} to {monitored:.4f}."
                )
                self.best_val_loss = monitored
                self.epoch_no_improvement = 0

                best_info = {
                    "best_epoch": epoch + 1,
                    "best_val_loss": self.best_val_loss,
                }
                with open(best_checkpoint_info_path, "w") as f:
                    json.dump(best_info, f, indent=4)
                print(f"Saved best epoch info to {best_checkpoint_info_path}")

            elif do_selection:
                self.epoch_no_improvement += 1

            # Save checkpoint after best_val_loss is up-to-date so resume
            # restores the correct value
            self._save_checkpoint(epoch, train_loss, val_loss, is_best=is_best)

            # SWA: dump a tail checkpoint for post-hoc weight averaging
            if (
                self.save_swa_checkpoints
                and (epoch + 1) >= self.swa_start_epoch
                and (epoch + 1 - self.swa_start_epoch) % self.swa_ckpt_every == 0
            ):
                swa_dir = os.path.join(self.save_dir, "swa_ckpts")
                os.makedirs(swa_dir, exist_ok=True)
                torch.save(
                    self.model.state_dict(),
                    os.path.join(swa_dir, f"epoch_{epoch + 1:03d}.pth"),
                )

            if (
                not is_best
                and self.early_stopping_patience
                and self.epoch_no_improvement >= self.early_stopping_patience
            ):
                print(
                    f"Early stopping triggered. No improvement for {self.early_stopping_patience} epochs."
                )
                break

            # Contour evolution monitoring every 5 epochs (for flow models)
            if self.is_flow_model and (epoch + 1) % 5 == 0:
                self._monitor_contours(epoch, num_samples=5000)

        # Save full contour sample history for post-training analysis
        if self.is_flow_model and self._contour_samples_history:
            history_path = os.path.join(self._contour_dir, "all_samples_history.npz")
            np.savez(
                history_path,
                epochs=np.array(sorted(self._contour_samples_history.keys())),
                **{f"epoch_{e}": s for e, s in self._contour_samples_history.items()},
            )
            print(f"Full contour sample history saved to {history_path}")

        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time / 3600:.2f} hours")

        final_history_df = pd.read_csv(log_file_path)
        return final_history_df

    def test(
        self,
        mc_dropout_enabled=True,
        num_mc_samples=100,
        test_loader=False,
        output_dir=None,
    ) -> Dict[str, float]:
        """
        Test the model on the test dataset and compute metrics.

        For flow models: draws posterior samples and computes statistics.
        For regression models: uses MC Dropout for uncertainty estimation. ---> needs to be probably changed

        Args:
            mc_dropout_enabled (bool): Whether to enable MC Dropout (ignored for flow models).
            num_mc_samples (int): Number of forward passes for MC Dropout (ignored for flow models).
            test_loader (bool): Whether to use test or validation DataLoader.
            output_dir (str): Output directory for results.

        Returns:
            Dictionary containing test metrics including uncertainty estimates.
        """

        if test_loader is False:
            self.test_loader = self.val_loader

        if self.test_loader is None:
            raise ValueError("Test data loader must be provided for testing")

        if output_dir is None:
            output_dir = self.save_dir
        os.makedirs(output_dir, exist_ok=True)
        print(f"Test results will be saved to: {output_dir}")

        # Load best model
        best_model_path = os.path.join(self.save_dir, "best.pth")
        if os.path.exists(best_model_path):
            print(f"Loading best model from {best_model_path} for testing...")
            from models.encoder_transformer import strip_stale_pe
            self.model.load_state_dict(
                strip_stale_pe(torch.load(best_model_path, map_location=self.device))
            )
        else:
            print(
                f"Best model checkpoint not found: {best_model_path}. Using current model state."
            )

        self.model.to(self.device)
        self.model.eval()

        # Route to appropriate test method
        if self.is_flow_model:
            return self._test_flow_model(output_dir)
        else:
            return self._test_regression_model(
                mc_dropout_enabled, num_mc_samples, output_dir
            )

    def _test_flow_model(self, output_dir) -> Dict[str, float]:
        """
        Test flow-based model
        """
        print(
            f"\nTesting flow model with {self.num_posterior_samples} posterior samples..."
        )

        theme = load_theme("scientific")  # more pretty visuals
        theme.apply()

        all_targets_inv = []
        all_mean_predictions_inv = []
        all_std_predictions_inv = []
        all_posterior_samples_inv = []
        all_log_probs = []  # Store per-sample log probs (true targets)
        all_sample_log_probs = []  # Store log probs of posterior samples

        test_nll = 0.0
        total_sampling_time = 0.0

        with torch.no_grad():
            for batch_data in tqdm(self.test_loader, desc="Testing (Flow)"):
                inputs, targets_scaled = batch_data
                batch_size = inputs.size(0)
                inputs = inputs.to(self.device)
                targets_scaled = targets_scaled.to(self.device)

                # Compute log prob for each sample
                log_probs = self.model.log_prob(inputs, targets_scaled)
                all_log_probs.append(log_probs.cpu().numpy())
                test_nll += -log_probs.sum().item()

                # Draw posterior samples
                start_time = time.time()
                samples_scaled, sample_log_probs = self.model(
                    inputs, num_samples=self.num_posterior_samples
                )
                all_sample_log_probs.append(sample_log_probs.cpu().numpy())
                total_sampling_time += time.time() - start_time

                # Convert and inverse transform
                samples_scaled_np = samples_scaled.cpu().numpy()
                targets_scaled_np = targets_scaled.cpu().numpy()

                B, N, D = samples_scaled_np.shape

                if self.scaler_y is not None:
                    samples_flat = samples_scaled_np.reshape(-1, D)
                    samples_inv = self.scaler_y.inverse_transform(samples_flat).reshape(
                        B, N, D
                    )
                    targets_inv = self.scaler_y.inverse_transform(targets_scaled_np)
                else:
                    samples_inv = samples_scaled_np
                    targets_inv = targets_scaled_np

                # Statistics
                mean_predictions_inv = np.mean(samples_inv, axis=1)
                std_predictions_inv = np.std(samples_inv, axis=1, ddof=1)

                all_targets_inv.append(targets_inv)
                all_mean_predictions_inv.append(mean_predictions_inv)
                all_std_predictions_inv.append(std_predictions_inv)
                all_posterior_samples_inv.append(samples_inv)

        # Aggregate
        test_nll /= len(self.test_loader.dataset)
        all_targets = np.vstack(all_targets_inv)
        all_predictions = np.vstack(all_mean_predictions_inv)
        all_uncertainties = np.vstack(all_std_predictions_inv)
        all_posterior_samples = np.concatenate(all_posterior_samples_inv, axis=0)
        all_log_probs = np.concatenate(all_log_probs)
        all_sample_log_probs = np.concatenate(all_sample_log_probs, axis=0)

        print(f"Test NLL: {test_nll:.4f}")

        # Save posterior samples
        np.save(
            os.path.join(output_dir, "posterior_samples.npy"), all_posterior_samples
        )
        print(f"Saved posterior samples: {all_posterior_samples.shape}")

        results = {
            "test_nll": test_nll,
            "num_posterior_samples": self.num_posterior_samples,
        }

        # === Per-target metrics ===
        # Collect per-event CRPS across all targets for corner plot selection
        N_events = len(all_targets)
        per_event_crps = np.zeros(N_events)

        for i, target_name in enumerate(self.target_names):
            if i >= all_targets.shape[1]:
                continue

            true_vals = all_targets[:, i]
            pred_vals = all_predictions[:, i]
            samples = all_posterior_samples[:, :, i]  # [N_total, num_samples]

            # Point estimate metrics
            mae = mean_absolute_error(true_vals, pred_vals)
            r2 = r2_score(true_vals, pred_vals)

            # Credible intervals
            ci_5 = np.percentile(samples, 5, axis=1)
            ci_50 = np.percentile(samples, 50, axis=1)  # Median
            ci_95 = np.percentile(samples, 95, axis=1)

            ci_width_90 = np.mean(ci_95 - ci_5)
            coverage_90 = np.mean((true_vals >= ci_5) & (true_vals <= ci_95))

            # Also compute 50% and 68% coverage
            ci_25 = np.percentile(samples, 25, axis=1)
            ci_75 = np.percentile(samples, 75, axis=1)
            coverage_50 = np.mean((true_vals >= ci_25) & (true_vals <= ci_75))

            ci_16 = np.percentile(samples, 16, axis=1)
            ci_84 = np.percentile(samples, 84, axis=1)
            coverage_68 = np.mean((true_vals >= ci_16) & (true_vals <= ci_84))

            # CRPS (per event) — vectorised O(N·S·log S) instead of O(N·S²)
            crps_values = Visualizer.compute_crps_batch(samples, true_vals)
            per_event_crps += crps_values
            mean_crps = np.mean(crps_values)

            # Store results
            results[f"{target_name}_mae"] = mae
            results[f"{target_name}_mae_median"] = mean_absolute_error(true_vals, ci_50)
            results[f"{target_name}_r2"] = r2
            results[f"{target_name}_mean_std"] = np.mean(all_uncertainties[:, i])
            results[f"{target_name}_90_ci_width"] = ci_width_90
            results[f"{target_name}_50_ci_coverage"] = coverage_50
            results[f"{target_name}_68_ci_coverage"] = coverage_68
            results[f"{target_name}_90_ci_coverage"] = coverage_90
            results[f"{target_name}_crps"] = mean_crps

            if self.use_wandb:
                metric_dict = {
                    f"{target_name}_mae": mae,
                    f"{target_name}_r2": r2,
                    f"{target_name}_mae_median": mean_absolute_error(true_vals, ci_50),
                    f"{target_name}_mean_std": np.mean(all_uncertainties[:, i]),
                    f"{target_name}_90_ci_width": ci_width_90,
                    f"{target_name}_50_ci_coverage": coverage_50,
                    f"{target_name}_68_ci_coverage": coverage_68,
                    f"{target_name}_90_ci_coverage": coverage_90,
                }
                wandb.log(metric_dict, commit=False)

            print(f"\n{target_name} Metrics:")
            print(f"  MAE (mean): {mae:.4f}")
            print(f"  MAE (median): {results[f'{target_name}_mae_median']:.4f}")
            print(f"  R²: {r2:.4f}")
            print(f"  Mean Posterior Std: {results[f'{target_name}_mean_std']:.4f}")
            print(f"  90% CI Width: {ci_width_90:.4f}")
            print(
                f"  Coverage - 50%: {coverage_50:.2%}, 68%: {coverage_68:.2%}, 90%: {coverage_90:.2%}"
            )
            print(f"  CRPS: {mean_crps:.4f}")

        # Calibration PP plot
        self.visualizer.plot_calibration(all_posterior_samples, all_targets, output_dir)

        # PP rank based plot
        self.visualizer.plot_pp_rank_based(
            all_posterior_samples, all_targets, output_dir
        )

        # Joint calibration PP plot (HPD-based)
        self.visualizer.plot_joint_calibration(
            all_posterior_samples,
            all_targets,
            output_dir,
            all_sample_log_probs=all_sample_log_probs,
            all_true_log_probs=all_log_probs,
        )

        # Corner plots selected by aggregate CRPS score (best, median, worst)
        crps_ranking = np.argsort(per_event_crps)
        n = len(crps_ranking)
        corner_selection = {
            "best": crps_ranking[:3],
            "median": crps_ranking[n // 2 - 1 : n // 2 + 2]
            if n >= 3
            else crps_ranking[:n],
            "worst": crps_ranking[-3:],
        }
        for label, indices in corner_selection.items():
            for idx in indices:
                self.visualizer.plot_corner(
                    all_posterior_samples[idx],
                    all_targets[idx],
                    idx,
                    output_dir,
                    title_suffix=f" ({label}, CRPS={per_event_crps[idx]:.4f})",
                )

        #  Prediction vs True plots --- not that informative for NFs
        for i, target_name in enumerate(self.target_names):
            if i >= all_targets.shape[1]:
                continue
            fig = self.visualizer.plot_pred_true_flow(
                all_targets[:, i],
                all_predictions[:, i],
                all_uncertainties[:, i],
                np.percentile(all_posterior_samples[:, :, i], 5, axis=1),
                np.percentile(all_posterior_samples[:, :, i], 95, axis=1),
                target_name,
            )
            plt.savefig(
                os.path.join(output_dir, f"{target_name}_pred_vs_true.pdf"),
                bbox_inches="tight",
            )
            plt.close(fig)

        # Diagnostic visualizations
        self.visualizer.plot_error_vs_parameter(
            all_targets, all_predictions, per_event_crps, output_dir
        )
        self.visualizer.plot_sharpness_calibration(
            all_posterior_samples, all_targets, output_dir
        )
        self.visualizer.plot_prior_vs_posterior(
            all_posterior_samples, all_targets, output_dir
        )
        self.visualizer.plot_crps_histogram(per_event_crps, output_dir)
        self.visualizer.plot_log_prob_histogram(all_log_probs, output_dir)

        self._calibration_diagnostic(all_posterior_samples, all_targets, output_dir)

        # Overall metrics
        results["overall_mae"] = mean_absolute_error(all_targets, all_predictions)
        results["overall_r2"] = r2_score(all_targets, all_predictions)

        if self.use_wandb:
            wandb.log(
                {
                    "test_nll": test_nll,
                    "overall_r2": results["overall_r2"],
                    "overall_mae": results["overall_mae"],
                },
                commit=True,
            )

        theme.apply_transforms()

        # Save
        self._save_results(results, output_dir)

        np.savez(
            os.path.join(output_dir, "test_outputs_raw.npz"),
            targets=all_targets,
            predictions=all_predictions,
            uncertainties=all_uncertainties,
            log_probs=all_log_probs,
        )

        return results

    def _calibration_diagnostic(
        self,
        all_posterior_samples,
        all_targets,
        output_dir,
        levels=(0.50, 0.68, 0.90),
        n_bins=5,
        boundary_frac=0.10,
    ):
        """
        Analyse whether posterior overconfidence is localised to specific
        parameter regions or is a global issue.

        Produces:
          1. Coverage vs M_total, q, distance, chi_eff  (bar charts)
          2. Interior vs boundary coverage comparison
          3. 90% CI width vs true parameter value
          4. Summary table printed to console and saved as JSON

        Call this at the end of _test_flow_model after all_posterior_samples
        and all_targets have been assembled.

        Args:
            all_posterior_samples: (N, num_samples, 4) physical-space samples
            all_targets:           (N, 4) physical-space ground truths
            output_dir:            where to save figures and JSON
            levels:                credible levels to evaluate
            n_bins:                number of bins for conditional coverage
            boundary_frac:         fraction considered "boundary" on each side
        """
        import matplotlib.pyplot as plt

        diag_dir = os.path.join(output_dir, "calibration_diagnostic")
        os.makedirs(diag_dir, exist_ok=True)

        N, S, P = all_posterior_samples.shape
        P = min(P, len(self.target_names))

        # ── Compute per-sample coverage & CI widths ──────────────
        coverage = {}
        ci_widths = {}
        for level in levels:
            alpha = (1 - level) / 2
            lo = np.percentile(all_posterior_samples, alpha * 100, axis=1)
            hi = np.percentile(all_posterior_samples, (1 - alpha) * 100, axis=1)
            coverage[level] = (all_targets[:, :P] >= lo[:, :P]) & (
                all_targets[:, :P] <= hi[:, :P]
            )
            ci_widths[level] = hi[:, :P] - lo[:, :P]

        # ── Helper: binned coverage bar chart ────────────────────
        def _plot_coverage_vs(
            conditioning_vals,
            xlabel,
            color,
            filename,
            suptitle,
            level=0.90,
        ):
            edges = np.percentile(conditioning_vals, np.linspace(0, 100, n_bins + 1))
            fig, axes = plt.subplots(1, P, figsize=(5 * P, 4.5))
            if P == 1:
                axes = [axes]
            fig.suptitle(suptitle, fontsize=13)

            for j, (name, ax) in enumerate(zip(self.target_names[:P], axes)):
                centers, coverages = [], []
                for k in range(n_bins):
                    mask = (conditioning_vals >= edges[k]) & (
                        conditioning_vals < edges[k + 1]
                    )
                    if k == n_bins - 1:
                        mask |= conditioning_vals == edges[k + 1]
                    if mask.sum() < 10:
                        continue
                    centers.append((edges[k] + edges[k + 1]) / 2)
                    coverages.append(coverage[level][mask, j].mean())

                bars = ax.bar(range(len(centers)), coverages, color=color, alpha=0.7)
                ax.axhline(
                    level, color="red", ls="--", lw=1.5, label=f"Ideal ({level})"
                )
                ax.set_xticks(range(len(centers)))
                fmt = ".0f" if max((abs(c) for c in centers), default=0) > 10 else ".2f"
                ax.set_xticklabels([f"{c:{fmt}}" for c in centers], fontsize=8)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(f"{level:.0%} coverage")
                ax.set_ylim(max(0, level - 0.25), min(1.0, level + 0.10))
                ax.set_title(name)
                ax.legend(fontsize=8)

                for bar, val in zip(bars, coverages):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{val:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                    )

            fig.tight_layout()
            fig.savefig(os.path.join(diag_dir, filename), bbox_inches="tight")
            if self.use_wandb:
                wandb.log(
                    {f"calib_diag/{filename.replace('.pdf', '')}": wandb.Image(fig)}
                )
            plt.close(fig)

        # Build a name → column-index lookup from target_names
        _name_to_idx = {name: j for j, name in enumerate(self.target_names[:P])}

        # ── 1. Coverage vs M_total ───────────────────────────────
        m1_idx = _name_to_idx.get("mass1")
        m2_idx = _name_to_idx.get("mass2")
        if m1_idx is not None and m2_idx is not None:
            mtotal = all_targets[:, m1_idx] + all_targets[:, m2_idx]
            _plot_coverage_vs(
                mtotal,
                "$M_{\\rm total}\\;[M_\\odot]$",
                "steelblue",
                "coverage_vs_mtotal.pdf",
                "90% CI Coverage vs Total Mass",
            )

            # ── 2. Coverage vs mass ratio q ──────────────────────────
            q = all_targets[:, m2_idx] / np.maximum(all_targets[:, m1_idx], 1e-10)
            _plot_coverage_vs(
                q,
                "$q = m_2 / m_1$",
                "darkorange",
                "coverage_vs_q.pdf",
                "90% CI Coverage vs Mass Ratio",
            )

        # ── 3. Coverage vs distance ──────────────────────────────
        dist_idx = _name_to_idx.get("distance")
        if dist_idx is not None:
            _plot_coverage_vs(
                all_targets[:, dist_idx],
                "Distance [Mpc]",
                "seagreen",
                "coverage_vs_distance.pdf",
                "90% CI Coverage vs Distance",
            )

        # ── 4. Coverage vs chi_eff ───────────────────────────────
        chi_idx = _name_to_idx.get("chi_eff")
        if chi_idx is not None:
            _plot_coverage_vs(
                all_targets[:, chi_idx],
                "$\\chi_{\\rm eff}$",
                "mediumpurple",
                "coverage_vs_chi_eff.pdf",
                "90% CI Coverage vs $\\chi_{\\rm eff}$",
            )

        # ── 5. Interior vs boundary ──────────────────────────────
        n_cols = min(P, 3)
        n_rows = (P + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        if P == 1:
            axes = np.array([axes])
        axes = np.atleast_2d(axes)
        fig.suptitle("Coverage: Interior vs Boundary (90% CI)", fontsize=13)

        boundary_results = {}
        for j, (name, ax) in enumerate(zip(self.target_names[:P], axes.flat)):
            vals = all_targets[:, j]
            lo_thresh = np.percentile(vals, boundary_frac * 100)
            hi_thresh = np.percentile(vals, (1 - boundary_frac) * 100)

            mask_int = (vals >= lo_thresh) & (vals <= hi_thresh)
            mask_bnd = ~mask_int

            cov_int = coverage[0.90][mask_int, j].mean()
            cov_bnd = (
                coverage[0.90][mask_bnd, j].mean() if mask_bnd.sum() > 0 else np.nan
            )

            boundary_results[name] = {
                "interior": float(cov_int),
                "boundary": float(cov_bnd),
                "n_interior": int(mask_int.sum()),
                "n_boundary": int(mask_bnd.sum()),
            }

            bars = ax.bar(
                ["Interior\n(80%)", "Boundary\n(outer 10%×2)"],
                [cov_int, cov_bnd],
                color=["steelblue", "coral"],
                alpha=0.7,
            )
            ax.axhline(0.90, color="red", ls="--", lw=1.5)
            ax.set_ylim(0.55, 1.0)
            ax.set_title(name)
            ax.set_ylabel("90% coverage")
            ax.text(0, cov_int + 0.01, f"n={mask_int.sum()}", ha="center", fontsize=8)
            ax.text(1, cov_bnd + 0.01, f"n={mask_bnd.sum()}", ha="center", fontsize=8)
            for bar, val in zip(bars, [cov_int, cov_bnd]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() - 0.03,
                    f"{val:.3f}",
                    ha="center",
                    va="top",
                    fontsize=11,
                    fontweight="bold",
                )

        # Hide unused subplots
        for idx in range(P, len(axes.flat)):
            axes.flat[idx].set_visible(False)

        fig.tight_layout()
        fig.savefig(
            os.path.join(diag_dir, "coverage_interior_vs_boundary.pdf"),
            bbox_inches="tight",
        )
        if self.use_wandb:
            wandb.log({"calib_diag/interior_vs_boundary": wandb.Image(fig)})
        plt.close(fig)

        # ── 6. CI width vs true value ────────────────────────────
        n_cols = min(P, 3)
        n_rows = (P + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
        if P == 1:
            axes = np.array([axes])
        axes = np.atleast_2d(axes)
        fig.suptitle("90% CI Width vs True Parameter Value", fontsize=13)

        for j, (name, ax) in enumerate(zip(self.target_names[:P], axes.flat)):
            vals = all_targets[:, j]
            widths = ci_widths[0.90][:, j]

            idx_sub = np.random.choice(len(vals), min(2000, len(vals)), replace=False)
            ax.scatter(
                vals[idx_sub], widths[idx_sub], s=2, alpha=0.2, color="steelblue"
            )

            # Binned mean trend
            n_b = 20
            edges_tmp = np.percentile(vals, np.linspace(0, 100, n_b + 1))
            bc, bm = [], []
            for k in range(n_b):
                m = (vals >= edges_tmp[k]) & (vals < edges_tmp[k + 1])
                if m.sum() > 5:
                    bc.append((edges_tmp[k] + edges_tmp[k + 1]) / 2)
                    bm.append(widths[m].mean())
            ax.plot(bc, bm, "r-o", ms=3, lw=1.5, label="Binned mean")
            ax.set_xlabel(f"True {name}")
            ax.set_ylabel("90% CI width")
            ax.set_title(name)
            ax.legend(fontsize=8)

        for idx in range(P, len(axes.flat)):
            axes.flat[idx].set_visible(False)

        fig.tight_layout()
        fig.savefig(
            os.path.join(diag_dir, "ci_width_vs_value.pdf"), bbox_inches="tight"
        )
        if self.use_wandb:
            wandb.log({"calib_diag/ci_width_vs_value": wandb.Image(fig)})
        plt.close(fig)

        # ── 7. Summary table ─────────────────────────────────────
        print("\n" + "=" * 75)
        print("CALIBRATION DIAGNOSTIC SUMMARY")
        print("=" * 75)
        print(
            f"{'Param':<12s} {'Global 90%':>10s} {'Interior':>10s} "
            f"{'Boundary':>10s} {'Δ':>8s} {'Diagnosis'}"
        )
        print("-" * 75)

        summary = {}
        for j, name in enumerate(self.target_names[:P]):
            c_global = coverage[0.90][:, j].mean()
            c_int = boundary_results[name]["interior"]
            c_bnd = boundary_results[name]["boundary"]
            delta = c_int - c_bnd

            if c_global > 0.88:
                diag = "OK"
            elif delta > 0.05:
                diag = "BOUNDARY ISSUE"
            elif c_global < 0.85:
                diag = "GLOBALLY OVERCONFIDENT"
            else:
                diag = "SLIGHTLY OVERCONFIDENT"

            summary[name] = {
                "global_90": float(c_global),
                "interior_90": float(c_int),
                "boundary_90": float(c_bnd),
                "delta": float(delta),
                "diagnosis": diag,
            }
            print(
                f"{name:<12s} {c_global:10.3f} {c_int:10.3f} "
                f"{c_bnd:10.3f} {delta:8.3f} {diag}"
            )

        print("-" * 75)
        print(
            "  BOUNDARY ISSUE       = overconfidence at parameter edges (scaler/prior)"
        )
        print(
            "  GLOBALLY OVERCONFIDENT = uniform overconfidence (flow capacity/training)"
        )
        print("  SLIGHTLY OVERCONFIDENT = mild, try more samples or longer training")
        print("=" * 75)

        # Save JSON summary
        diag_json = {
            "global_coverage": {
                f"{level:.0%}": {
                    name: float(coverage[level][:, j].mean())
                    for j, name in enumerate(self.target_names[:P])
                }
                for level in levels
            },
            "boundary_analysis": boundary_results,
            "diagnosis": summary,
            "config": {
                "num_posterior_samples": S,
                "n_bins": n_bins,
                "boundary_frac": boundary_frac,
                "n_test_samples": N,
            },
        }
        json_path = os.path.join(diag_dir, "calibration_diagnostic.json")
        with open(json_path, "w") as f:
            json.dump(diag_json, f, indent=2)
        print(f"\nDiagnostic results saved to {diag_dir}/")

        return summary

    def _test_regression_model(
        self, mc_dropout_enabled, num_mc_samples, output_dir
    ) -> Dict[str, float]:
        """
        Test GraviBert, same as before with mc_dropout_enabled
        """

        theme = load_theme("scientific")
        theme.apply()

        if mc_dropout_enabled:
            print(f"Running test with MC Dropout enabled ({num_mc_samples} samples)...")
            self.model.train()
            for module in self.model.modules():
                if isinstance(module, (nn.BatchNorm1d)):  # keep batchnorm in eval mode
                    module.eval()
        else:
            print("Running test in standard evaluation mode...")
            self.model.eval()

        all_targets_inv = []
        all_original_inputs_list = []
        all_mean_predictions_inv = []
        all_std_predictions_inv = []
        all_percentage_uncertainties_inv = []
        all_batched_mc_outputs_inv = [] if mc_dropout_enabled else None

        test_loss = 0.0  # SCALED SPACE (if scaler is used)

        total_mc_sampling_time = 0.0

        with torch.no_grad():
            for batch_data in tqdm(self.test_loader, desc="Testing"):
                inputs, targets_scaled = batch_data
                batch_size = inputs.size(0)
                inputs = inputs.to(self.device)
                model_input = inputs
                targets_scaled = targets_scaled.to(self.device)
                all_original_inputs_list.append(
                    inputs.cpu().numpy().copy()
                )  # Store a copy

                # if 1D targets (only for testing purposes)
                if len(targets_scaled.shape) == 1 or (
                    len(targets_scaled.shape) == 2 and targets_scaled.shape[1] == 1
                ):
                    targets_scaled = targets_scaled.unsqueeze(1)

                if mc_dropout_enabled:
                    start_mc_time = time.time()

                    mc_outputs_scaled_batch = []
                    for _ in range(num_mc_samples):
                        outputs_scaled = self.model(
                            model_input, src_key_padding_mask=None
                        )
                        mc_outputs_scaled_batch.append(outputs_scaled)

                    total_mc_sampling_time += time.time() - start_mc_time

                    mc_outputs_scaled_tensor = torch.stack(mc_outputs_scaled_batch)

                    mean_outputs_scaled = torch.mean(
                        mc_outputs_scaled_tensor, dim=0
                    )  # use mean for test calculation
                    loss = self.criterion(mean_outputs_scaled, targets_scaled)
                    mc_outputs_scaled_np = (
                        mc_outputs_scaled_tensor.detach().cpu().numpy()
                    )  # [N, B, num_params]
                    n_samples_mc, bs, n_params = mc_outputs_scaled_np.shape
                    mc_outputs_scaled_flat = mc_outputs_scaled_np.reshape(-1, n_params)

                    if self.scaler_y is not None:
                        mc_outputs_inv_flat = self.scaler_y.inverse_transform(
                            mc_outputs_scaled_flat
                        )
                    else:
                        mc_outputs_inv_flat = mc_outputs_scaled_flat

                    # reshape back: [N, B, num_params]
                    mc_outputs_inv_tensor_np = mc_outputs_inv_flat.reshape(
                        n_samples_mc, bs, n_params
                    )
                    if all_batched_mc_outputs_inv is not None:
                        all_batched_mc_outputs_inv.append(mc_outputs_inv_tensor_np)

                    mean_predictions_inv = np.mean(mc_outputs_inv_tensor_np, axis=0)
                    std_predictions_inv = np.std(
                        mc_outputs_inv_tensor_np, axis=0, ddof=1
                    )
                    abs_mean_predictions_inv = np.abs(mean_predictions_inv)
                    safe_denominator = np.maximum(abs_mean_predictions_inv, 1e-8)
                    relative_uncertainty_inv = std_predictions_inv / safe_denominator
                    percentage_uncertainty_inv = relative_uncertainty_inv * 100

                else:
                    outputs_scaled = self.model(model_input, src_key_padding_mask=None)
                    loss = self.criterion(outputs_scaled, targets_scaled)

                    outputs_scaled_np = outputs_scaled.detach().cpu().numpy()

                    if self.scaler_y is not None:
                        mean_predictions_inv = self.scaler_y.inverse_transform(
                            outputs_scaled_np
                        )
                    else:
                        mean_predictions_inv = outputs_scaled_np

                    std_predictions_inv = np.zeros_like(mean_predictions_inv)
                    percentage_uncertainty_inv = np.zeros_like(mean_predictions_inv)

                test_loss += loss.item() * batch_size

                targets_scaled_np = targets_scaled.detach().cpu().numpy()
                if self.scaler_y is not None:
                    targets_inv = self.scaler_y.inverse_transform(targets_scaled_np)
                else:
                    targets_inv = targets_scaled_np

                all_targets_inv.append(targets_inv)
                all_mean_predictions_inv.append(mean_predictions_inv)
                all_std_predictions_inv.append(std_predictions_inv)
                all_percentage_uncertainties_inv.append(percentage_uncertainty_inv)
                all_mc_samples_for_all_targets = None
                if mc_dropout_enabled and all_batched_mc_outputs_inv:
                    all_mc_samples_for_all_targets = np.concatenate(
                        all_batched_mc_outputs_inv, axis=1
                    )

        test_loss /= len(self.test_loader.dataset)
        print(f"Test Loss (based on mean pred in scaled space): {test_loss:.4f}")

        if mc_dropout_enabled:
            num_test_samples = len(self.test_loader.dataset)
            avg_time_per_sample = (
                total_mc_sampling_time / num_test_samples if num_test_samples > 0 else 0
            )
            print(f"\n--- MC Dropout Timing Analysis ---")
            print(
                f"Total time for {num_mc_samples} forward passes per sample: {total_mc_sampling_time:.2f} seconds"
            )
            print(f"Average time per test sample: {avg_time_per_sample * 1000:.2f} ms")

        if (
            all_mc_samples_for_all_targets is not None
            and all_mc_samples_for_all_targets.size > 0
        ):
            mc_samples_filepath = os.path.join(
                output_dir, "all_mc_samples_for_all_targets.npy"
            )
            try:
                np.save(mc_samples_filepath, all_mc_samples_for_all_targets)
                print(f"\nSuccessfully saved all MC samples to: {mc_samples_filepath}")
                print(
                    f"Shape of saved MC samples: {all_mc_samples_for_all_targets.shape}"
                )
            except Exception as e:
                print(f"Error saving MC samples: {e}")
        elif mc_dropout_enabled:
            print(
                "\nMC Dropout was enabled, but no MC samples were generated or concatenated to save."
            )

        all_original_inputs = (
            np.concatenate(all_original_inputs_list, axis=0)
            if all_original_inputs_list
            else np.array([])
        )
        all_targets = np.vstack(all_targets_inv)
        all_predictions = np.vstack(all_mean_predictions_inv)
        all_uncertainties = np.vstack(all_std_predictions_inv)
        all_percentage_uncertainties = np.vstack(all_percentage_uncertainties_inv)

        results = {"test_loss": test_loss}

        if mc_dropout_enabled:
            results["total_mc_sampling_time_sec"] = total_mc_sampling_time
            results["avg_mc_time_per_sample_ms"] = avg_time_per_sample * 1000

        for i, target_name in enumerate(self.target_names):
            if i < all_targets.shape[1]:
                target_true = all_targets[:, i]
                target_pred = all_predictions[:, i]
                target_uncertainty = all_uncertainties[:, i]

                mae = mean_absolute_error(target_true, target_pred)
                r2 = r2_score(target_true, target_pred)
                safe_true = np.where(np.abs(target_true) < 1e-7, 1e-7, target_true)
                mape = np.mean(np.abs((target_true - target_pred) / safe_true)) * 100
                residuals = target_pred - target_true

                lower_bound = np.percentile(residuals, 5)
                upper_bound = np.percentile(residuals, 95)
                sigma_90_width = upper_bound - lower_bound

                results[f"{target_name}_residuals_5th_percentile"] = lower_bound
                results[f"{target_name}_residuals_95th_percentile"] = upper_bound
                results[f"{target_name}_sigma_90_width"] = sigma_90_width

                mean_uncertainty = np.mean(target_uncertainty)
                target_perc_uncertainty = all_percentage_uncertainties[:, i]
                mean_perc_uncertainty = np.mean(target_perc_uncertainty)
                median_perc_uncertainty = np.median(target_perc_uncertainty)

                results[f"{target_name}_mae"] = mae
                results[f"{target_name}_r2"] = r2
                results[f"{target_name}_mape"] = mape
                results[f"{target_name}_mean_uncertainty"] = mean_uncertainty
                results[f"{target_name}_mean_perc_uncertainty"] = mean_perc_uncertainty
                results[f"{target_name}_median_perc_uncertainty"] = (
                    median_perc_uncertainty
                )

                current_target_mc_samples = None
                if all_mc_samples_for_all_targets is not None:
                    current_target_mc_samples = all_mc_samples_for_all_targets[:, :, i]

                fig_comp = self.visualizer.plot_pred_true(
                    target_true,
                    target_pred,
                    target_uncertainty,
                    target_name,
                    current_target_mc_samples,
                )

                plt.figure(fig_comp.number)
                plt.tight_layout()
                plt.savefig(
                    os.path.join(
                        output_dir, f"{target_name}_comparison_with_uncertainty.pdf"
                    ),
                    bbox_inches="tight",
                    pad_inches=0.1,
                )
                plt.close(fig_comp)

                if self.use_wandb:
                    metric_dict = {
                        f"{target_name}_mae": mae,
                        f"{target_name}_r2": r2,
                        f"{target_name}_mape": mape,
                        f"{target_name}_mean_uncertainty": mean_uncertainty,
                        f"{target_name}_mean_perc_uncertainty": mean_perc_uncertainty,
                        f"{target_name}_median_perc_uncertainty": median_perc_uncertainty,
                        f"{target_name}_comparison_with_uncertainty": wandb.Image(
                            fig_comp
                        ),
                    }
                    wandb.log(metric_dict, commit=False)

                print(f"{target_name} Metrics:")
                print(f"  MAE: {mae:.4f}")
                print(f"  R²: {r2:.4f}")
                print(f"  MAPE: {mape:.2f}%")
                print(f"  Mean Uncertainty (StdDev): {mean_uncertainty:.4f}")
                print(f"  Mean Pct Uncertainty: {mean_perc_uncertainty:.2f}%")
                print(f"  Median Pct Uncertainty: {median_perc_uncertainty:.2f}%")

        raw_arrays_path = os.path.join(output_dir, "test_outputs_raw.npz")
        np.savez(
            raw_arrays_path,
            targets=all_targets,
            predictions=all_predictions,
            uncertainties=all_uncertainties,
        )
        print(
            f"\nSaved raw targets, predictions, and uncertainties to: {raw_arrays_path}"
        )

        overall_r2 = r2_score(all_targets, all_predictions)
        overall_mae = mean_absolute_error(all_targets, all_predictions)
        results["overall_r2"] = overall_r2
        results["overall_mae"] = overall_mae

        overall_mean_uncertainty = np.mean(all_uncertainties)
        results["overall_mean_uncertainty"] = overall_mean_uncertainty

        overall_mean_perc_uncertainty = np.mean(all_percentage_uncertainties)
        overall_median_perc_uncertainty = np.median(all_percentage_uncertainties)
        results["overall_mean_perc_uncertainty"] = overall_mean_perc_uncertainty
        results["overall_median_perc_uncertainty"] = overall_median_perc_uncertainty
        theme.apply_transforms()

        if self.use_wandb:
            wandb.log(
                {
                    "test_loss": test_loss,
                    "overall_r2": overall_r2,
                    "overall_mae": overall_mae,
                    "overall_mean_uncertainty": overall_mean_uncertainty,
                    "overall_mean_perc_uncertainty": overall_mean_perc_uncertainty,
                    "overall_median_perc_uncertainty": overall_median_perc_uncertainty,
                },
                commit=True,
            )

        self._save_results(results, output_dir)
        return results

    def _setup_contour_monitoring(self, n_waveforms=8):
        """
        Select a fixed set of validation waveforms for contour evolution tracking.

        Called once at the start of training. Picks `n_waveforms` evenly spaced
        indices from the validation set so the same waveforms are monitored
        every 5 epochs.
        """
        if self.val_loader is None:
            return
        val_dataset = self.val_loader.dataset
        n_total = len(val_dataset)

        # Variable-length data: monitor waveforms of the most common length only.
        candidate_indices = np.arange(n_total)
        if hasattr(val_dataset, "datasets"):  # ConcatDataset (bucketed path)
            lengths = np.concatenate([
                np.full(len(ds), ds.tensors[0].shape[1])
                for ds in val_dataset.datasets
            ])
            if len(set(lengths.tolist())) > 1:
                best = max(set(lengths.tolist()), key=lambda L: (lengths == L).sum())
                candidate_indices = np.flatnonzero(lengths == best)
                print(
                    f"Contour monitoring: variable-length val set - using the "
                    f"{int(best)}-sample class ({len(candidate_indices)} events)"
                )

        n_waveforms = min(n_waveforms, len(candidate_indices))
        pick = np.linspace(0, len(candidate_indices) - 1, n_waveforms, dtype=int)
        indices = candidate_indices[pick]
        inputs_list, targets_list = [], []
        for idx in indices:
            x, y = val_dataset[int(idx)]
            inputs_list.append(x)
            targets_list.append(y)

        self._contour_monitor_indices = indices
        self._contour_monitor_inputs = torch.stack(inputs_list).to(self.device)
        self._contour_monitor_targets = torch.stack(targets_list).cpu().numpy()

        # Prepare output directory
        self._contour_dir = os.path.join(self.save_dir, "contour_evolution")
        os.makedirs(self._contour_dir, exist_ok=True)

        print(
            f"Contour monitoring: tracking {n_waveforms} waveforms "
            f"(val indices {indices.tolist()})"
        )

    def _monitor_contours(self, epoch, num_samples=5000):
        """
        Draw posterior samples for the monitored waveforms and create corner
        plots using the `corner` library.  Logs figures to wandb and saves
        raw samples to disk so they can be re-plotted after training.
        """
        if self._contour_monitor_inputs is None:
            return

        import corner

        self.model.eval()
        with torch.no_grad():
            # samples: [n_waveforms, num_samples, n_params]
            samples, _ = self.model(
                self._contour_monitor_inputs, num_samples=num_samples
            )
            samples_np = samples.cpu().numpy()

        # Inverse-transform to original scale if scaler exists
        if self.scaler_y is not None:
            n_wave, n_samp, n_par = samples_np.shape
            samples_np = self.scaler_y.inverse_transform(
                samples_np.reshape(-1, n_par)
            ).reshape(n_wave, n_samp, n_par)
            truths_orig = self.scaler_y.inverse_transform(self._contour_monitor_targets)
        else:
            truths_orig = self._contour_monitor_targets

        # Store for post-training analysis
        self._contour_samples_history[epoch + 1] = samples_np.copy()

        # Save samples to disk (one file per epoch)
        samples_path = os.path.join(
            self._contour_dir, f"samples_epoch_{epoch + 1:04d}.npy"
        )
        np.save(samples_path, samples_np)

        # Save ground truths once
        truths_path = os.path.join(self._contour_dir, "monitor_truths.npy")
        if not os.path.exists(truths_path):
            np.save(truths_path, truths_orig)
            np.save(
                os.path.join(self._contour_dir, "monitor_indices.npy"),
                self._contour_monitor_indices,
            )

        # Create corner plots
        for wi in range(samples_np.shape[0]):
            fig = corner.corner(
                samples_np[wi],
                labels=self.target_names,
                truths=truths_orig[wi],
                quantiles=[0.05, 0.5, 0.95],
                show_titles=True,
                title_kwargs={"fontsize": 11},
                truth_color="red",
                title_fmt=".2f",
            )
            fig.suptitle(
                f"Waveform #{self._contour_monitor_indices[wi]} — Epoch {epoch + 1}",
                fontsize=13,
                y=1.02,
            )

            # Save figure
            fig_path = os.path.join(
                self._contour_dir,
                f"corner_wf{self._contour_monitor_indices[wi]}_epoch{epoch + 1:04d}.png",
            )
            fig.savefig(fig_path, dpi=100, bbox_inches="tight")

            if self.use_wandb:
                wandb.log(
                    {
                        f"contour/waveform_{self._contour_monitor_indices[wi]}": wandb.Image(
                            fig
                        ),
                        "epoch": epoch + 1,
                    },
                    step=self.global_example_ct,
                )

            plt.close(fig)

        # Restore training mode
        self.model.train()
        print(f"Contour plots saved for epoch {epoch + 1} -> {self._contour_dir}")

    def _compute_calibration_score(self):
        """Per-parameter PP calibration score (KS sup-norm vs U(0,1); lower=better).

        Flow models only. Draws posterior samples on a FIXED seeded validation
        subset (cached across epochs so the metric is comparable epoch-to-epoch),
        computes the percentile rank of each scaled truth within its 1-D marginal,
        and returns the mean over parameters of the KS distance of those ranks
        from uniform. Everything stays in the scaler's space: the scaler is
        per-dim monotonic, so the rank of the truth among samples is identical in
        scaled and physical space (no inverse transform needed).
        """
        # Build + cache the fixed subset once (in scaled space, as the loader yields).
        if self._calib_inputs is None:
            xs, ys = [], []
            collected = 0
            for batch in self.val_loader:
                bx, by = batch
                xs.append(bx)
                ys.append(by)
                collected += bx.size(0)
                if collected >= self.calibration_eval_events:
                    break
            self._calib_inputs = torch.cat(xs, dim=0)[: self.calibration_eval_events]
            self._calib_targets = torch.cat(ys, dim=0)[: self.calibration_eval_events]

        was_training = self.model.training
        self.model.eval()
        ranks = []  # list of [B, P] percentile ranks of truth in each marginal
        bs = 32
        n = self._calib_inputs.size(0)
        with torch.no_grad():
            for b in range(0, n, bs):
                inp = self._calib_inputs[b : b + bs].to(self.device)
                tgt = self._calib_targets[b : b + bs].to(self.device)  # [B, P] scaled
                if tgt.dim() == 1:
                    tgt = tgt.unsqueeze(1)
                samples_scaled, _ = self.model(
                    inp, num_samples=self.num_posterior_samples
                )  # [B, S, P]
                below = (samples_scaled < tgt.unsqueeze(1)).float().mean(dim=1)  # [B, P]
                ranks.append(below.cpu().numpy())
        if was_training:
            self.model.train()

        ranks = np.concatenate(ranks, axis=0)  # [N, P]
        n_events, n_params = ranks.shape
        ks_per_param = []
        for d in range(n_params):
            u = np.sort(ranks[:, d])
            cdf = np.arange(1, n_events + 1) / n_events
            ks_per_param.append(float(np.max(np.abs(cdf - u))))  # sup-norm vs U(0,1)
        return float(np.mean(ks_per_param))

    def _save_checkpoint(self, epoch, train_loss, val_loss, is_best=False):
        """
        Save a checkpoint of the model.

        Args:
            epoch: Current epoch
            train_loss: Training loss
            val_loss: Validation loss
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict()
            if self.scheduler
            else None,
            "best_val_loss": self.best_val_loss,
            "epoch_no_improvement": self.epoch_no_improvement,
            "train_loss": train_loss,
            "val_loss": val_loss,
            # W&B logging step (cumulative examples seen). Persisted so resume
            # continues a monotonically increasing step; otherwise wandb (resumed
            # via resume="allow") keeps its old step and silently drops every
            # resumed log whose step counter has reset to 0.
            "global_example_ct": self.global_example_ct,
        }

        torch.save(checkpoint, os.path.join(self.save_dir, "last_checkpoint.pth"))

        # Periodic checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            periodic_path = os.path.join(
                self.save_dir, f"checkpoint_epoch_{epoch + 1:04d}.pth"
            )
            torch.save(checkpoint, periodic_path)
            print(f"Periodic checkpoint saved: {periodic_path}")

            # Safety net for cluster runs: also write last_checkpoint.pth
            # directly to long-term storage so progress survives even if the
            # PBS cleanup trap is SIGKILL'd before it can copy from scratch.
            # Path comes from $RESULTS_STORAGE_DIR (set by the cluster job script).
            # Unset = no-op for local runs.
            storage_root = os.environ.get("RESULTS_STORAGE_DIR")
            if storage_root:
                exp_slug = os.path.basename(os.path.normpath(self.save_dir))
                storage_dir = os.path.join(storage_root, exp_slug)
                try:
                    os.makedirs(storage_dir, exist_ok=True)
                    torch.save(
                        checkpoint,
                        os.path.join(storage_dir, "last_checkpoint.pth"),
                    )
                    print(f"Synced last_checkpoint.pth to storage: {storage_dir}")
                except OSError as e:
                    print(f"Warning: failed to sync checkpoint to storage: {e}")

        if is_best:
            torch.save(self.model.state_dict(), os.path.join(self.save_dir, "best.pth"))
            torch.save(checkpoint, os.path.join(self.save_dir, "best_checkpoint.pth"))

    def _load_checkpoint(self, checkpoint_path):
        """
        Load a checkpoint.

        Args:
            checkpoint_path: Path to the checkpoint file

        Returns:
            Start epoch for resuming training
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        from models.encoder_transformer import strip_stale_pe
        self.model.load_state_dict(strip_stale_pe(checkpoint["model_state_dict"]))
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler and checkpoint["scheduler_state_dict"]:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.best_val_loss = checkpoint["best_val_loss"]
        self.epoch_no_improvement = checkpoint["epoch_no_improvement"]
        start_epoch = checkpoint["epoch"]

        # Restore the W&B logging step so it stays monotonic across resume.
        # Older checkpoints predate this key — reconstruct it from the epoch
        # count (≈ examples seen) so the step never resets to 0 and wandb does
        # not drop the resumed segment.
        examples_per_epoch = (
            len(self.train_loader.dataset) if self.train_loader is not None else 0
        )
        self.global_example_ct = checkpoint.get(
            "global_example_ct", start_epoch * examples_per_epoch
        )

        # Free the transient buffers held by torch.load before the first forward
        # so cuBLAS has headroom to allocate its workspace. Without this, resume
        # can hit CUBLAS_STATUS_NOT_INITIALIZED at the first Linear call.
        del checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return start_epoch

    def _save_results(self, results, output_dir=None):
        """
        Save test results to a file.

        Args:
            results: Dictionary of test results
        """
        import json

        if output_dir is None:
            output_dir = self.save_dir

        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer, np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, (np.floating, np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super(NumpyEncoder, self).default(obj)

        serializable_results = {}
        for key, value in results.items():
            if isinstance(value, (np.integer, np.int32, np.int64)):
                serializable_results[key] = int(value)
            elif isinstance(value, (np.floating, np.float32, np.float64)):
                serializable_results[key] = float(value)
            elif isinstance(value, np.ndarray):
                serializable_results[key] = value.tolist()
            else:
                serializable_results[key] = value

        results_file = os.path.join(output_dir, "test_results.json")
        with open(results_file, "w") as f:
            json.dump(serializable_results, f, indent=4, cls=NumpyEncoder)

        print(f"Test results saved to {results_file}")

    def _train_log(self, loss, mae, example_ct, epoch):
        """
        Log training metrics to wandb

        Args:
            loss: Current batch loss
            mae: Current batch MAE
            example_ct: Number of examples processed
            epoch: Current epoch
        """
        if self.use_wandb:
            current_lr = self.optimizer.param_groups[0]["lr"]
            log_dict = {
                "epoch": epoch,
                "train_loss": loss,
                "learning_rate": current_lr,
            }
            if mae is not None:  # mae is None for flow models (no point pred in train)
                log_dict["train_mae"] = mae
            wandb.log(log_dict, step=self.global_example_ct)
        mae_str = f", MAE: {mae:.3f}" if mae is not None else ""
        print(
            f"Loss after {str(example_ct).zfill(5)} examples: {loss:.3f}{mae_str}"
        )

    def _validate_log(self, loss, mae, example_ct, epoch):
        """
        Log validation metrics to wandb

        Args:
            loss: Current batch loss
            mae: Current batch MAE
            example_ct: Number of examples processed
            epoch: Current epoch
        """
        if self.use_wandb:
            wandb.log(
                {"epoch": epoch, "val_loss": loss, "val_mae": mae},
                step=self.global_example_ct,
            )
        print(
            f"Validation Loss after {str(example_ct).zfill(5)} examples: {loss:.3f}, MAE: {mae:.3f}"
        )

    def _check_gradients(self):
        """
        Check gradients for NaN/exploding values and log detailed per-component
        gradient statistics to wandb for diagnostics.
        """
        has_nan = False
        has_large = False

        # Collect gradient norms per model component
        component_grad_norms = {}
        component_grad_max = {}

        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue

            grad = param.grad
            grad_norm = grad.norm(2).item()
            grad_max = grad.abs().max().item()

            if torch.isnan(grad).any():
                print(f" NaN gradient detected in {name}")
                has_nan = True
            if grad_max > 100:
                # Rate-limited to grad_warn_per_epoch messages per epoch.
                if self._grad_warn_shown < self.grad_warn_per_epoch:
                    print(f" Large gradient in {name}: {grad_max:.4f}")
                    self._grad_warn_shown += 1
                else:
                    self._grad_warn_suppressed += 1
                has_large = True

            # Bucket into component groups
            if "flow_head" in name or "condition_net" in name:
                if "condition_net" in name:
                    component = "flow/conditioning_net"
                elif "flow" in name:
                    component = "flow/transforms"
                else:
                    component = "flow/other"
            elif "feature_extractor" in name:
                component = "backbone/feature_extractor"
            elif "transformer_encoder" in name:
                component = "backbone/transformer"
            elif "projection" in name:
                component = "backbone/projection"
            elif "regression_head" in name:
                component = "regression_head"
            else:
                component = "other"

            if component not in component_grad_norms:
                component_grad_norms[component] = []
                component_grad_max[component] = []
            component_grad_norms[component].append(grad_norm)
            component_grad_max[component].append(grad_max)

        # Log aggregated gradient stats to wandb
        if self.use_wandb and component_grad_norms:
            grad_log = {}
            for comp, norms in component_grad_norms.items():
                norms_t = torch.tensor(norms)
                grad_log[f"grad_norm/{comp}_mean"] = norms_t.mean().item()
                grad_log[f"grad_norm/{comp}_max"] = max(component_grad_max[comp])
            # Total gradient norm (already clipped, but log pre-clip would need
            # a separate call — this captures the post-clip state)
            total_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=float("inf")
            )
            grad_log["grad_norm/total"] = total_norm.item()
            grad_log["grad/has_nan"] = int(has_nan)
            grad_log["grad/has_large"] = int(has_large)
            wandb.log(grad_log, step=self.global_example_ct)

        return has_nan, has_large

    def _collect_nf_diagnostics(self):
        """
        Collect per-epoch diagnostics for the normalizing flow head.

        Logs weight norms, BatchNorm running stats, and conditioning network
        activations to help diagnose numerical instability.
        """
        metrics = {}
        for name, param in self.model.named_parameters():
            if not any(k in name for k in ("flow_head", "condition_net")):
                continue
            w = param.detach()
            metrics[f"nf_weight/{name}_norm"] = w.norm(2).item()
            metrics[f"nf_weight/{name}_absmax"] = w.abs().max().item()
            if torch.isnan(w).any():
                print(f" [NF WARNING] NaN in parameter {name}")
                metrics[f"nf_weight/{name}_has_nan"] = 1

        # Log BatchNorm running mean/var inside the flow transforms
        for name, buf in self.model.named_buffers():
            if not any(k in name for k in ("flow_head",)):
                continue
            if "running_mean" in name or "running_var" in name:
                b = buf.detach()
                tag = "running_mean" if "running_mean" in name else "running_var"
                metrics[f"nf_bn/{name}_{tag}_mean"] = b.mean().item()
                metrics[f"nf_bn/{name}_{tag}_max"] = b.abs().max().item()
                if torch.isnan(b).any() or torch.isinf(b).any():
                    print(f" [NF WARNING] Non-finite BatchNorm stat in {name}")
                    metrics[f"nf_bn/{name}_non_finite"] = 1

        return metrics

    def _compute_loss(self, model, inputs, targets):
        """
        Compute loss for both regression and flow models.

        Args:
            model: The model
            inputs: Input waveforms [B, seq_len]
            targets: Target values [B, num_params]

        Returns:
            loss: Scalar loss tensor
            outputs: Model outputs (predictions for regression, mean samples for flow)
        """
        if self.is_flow_model:
            # Flow model: compute negative log-likelihood
            log_probs = model.log_prob(inputs, targets)

            # --- NF diagnostic monitoring ---
            with torch.no_grad():
                lp = log_probs.detach()
                n_nan = torch.isnan(lp).sum().item()
                n_inf = torch.isinf(lp).sum().item()
                finite_lp = lp[torch.isfinite(lp)]

                if finite_lp.numel() > 0:
                    lp_mean = finite_lp.mean().item()
                    lp_min = finite_lp.min().item()
                    lp_max = finite_lp.max().item()
                    lp_std = finite_lp.std().item()
                else:
                    lp_mean = lp_min = lp_max = lp_std = float("nan")

                if n_nan > 0 or n_inf > 0:
                    print(
                        f" [NF WARNING] log_prob has {n_nan} NaN, {n_inf} Inf "
                        f"out of {lp.numel()} samples"
                    )

                if self.use_wandb:
                    wandb.log(
                        {
                            "nf/log_prob_mean": lp_mean,
                            "nf/log_prob_min": lp_min,
                            "nf/log_prob_max": lp_max,
                            "nf/log_prob_std": lp_std,
                            "nf/log_prob_nan_count": n_nan,
                            "nf/log_prob_inf_count": n_inf,
                        },
                        step=self.global_example_ct,
                    )

            # Clamp log_probs to prevent -inf/inf from blowing up the loss, needs to be careful here. VALIDATION IN WANDB NEEDED
            # log_probs = torch.clamp(log_probs, min=-1e4, max=1e4)
            # Replace any remaining NaN with a large negative value
            # log_probs = torch.nan_to_num(log_probs, nan=-1e4, posinf=1e4, neginf=-1e4)

            loss = -log_probs.mean()

            # Sample only if we are not in the training mode (this is because of BatchNorm)
            if not model.training:
                with torch.no_grad():
                    samples, _ = model(inputs, num_samples=10)
                    outputs = samples.mean(dim=1)  # [B, num_params]
            else:
                outputs = torch.zeros_like(targets)
        else:
            # Regression model: standard forward pass
            outputs = model(inputs)
            loss = self.criterion(outputs, targets)

        return loss, outputs

    def _note_grad_norm(self, norm, epoch_idx=None, seq_len=None):
        """Feed the pre-clip gradient norm to the runaway breaker.

        Trips only on a sustained excursion. A single large step happens in
        healthy training (a hard batch, a boundary event) and clipping handles
        it.
        """
        self._grad_runaway_peak = max(self._grad_runaway_peak, norm)
        if seq_len is not None:
            acc = self._grad_norm_by_len.setdefault(seq_len, [0.0, 0.0, 0])
            acc[0] += norm
            acc[1] = max(acc[1], norm)
            acc[2] += 1
        if self.grad_runaway_threshold is None:
            return
        if norm <= self.grad_runaway_threshold:
            self._grad_runaway_streak = 0
            return

        self._grad_runaway_streak += 1
        if self._grad_runaway_streak < self.grad_runaway_patience:
            return

        raise RuntimeError(
            f"GRADIENT RUNAWAY: pre-clip gradient norm stayed above "
            f"{self.grad_runaway_threshold:.3g} for {self._grad_runaway_streak} "
            f"consecutive optimizer steps (peak {self._grad_runaway_peak:.3g}) "
            f"at epoch {epoch_idx}.\n"
            f"Clipping keeps the update finite, so training would continue for "
            f"hours without learning: at this norm the effective learning rate "
            f"is max_grad_norm/||g||. Aborting instead. Inspect the per-component "
            f"gradient norms above to see which module is diverging, and see "
            f"grad_runaway_threshold / grad_runaway_patience to tune or disable."
        )

    def _bn_health(self):
        """Smallest/largest BatchNorm running_var across the model.

        A BatchNorm whose running_var collapses toward zero amplifies the
        gradient that flows through it.
        """
        lo, hi, worst = float("inf"), 0.0, None
        n_bad, n_found = 0, 0
        for name, mod in self.model.named_modules():
            rv = getattr(mod, "running_var", None)
            if rv is None:
                continue
            n_found += 1
            if not torch.isfinite(rv).all():
                n_bad += 1
                continue
            v = float(rv.min())
            if v < lo:
                lo, worst = v, name
            hi = max(hi, float(rv.max()))
        # Report on n_found, not on worst: once EVERY BatchNorm has gone
        # non-finite there is no finite minimum to name, and that is precisely
        # the state this function exists to surface. Returning None there would
        # hide the diagnosis exactly when it matters. (Caught by the unit test.)
        if not n_found:
            return None
        return {
            "min_running_var": lo if worst is not None else float("nan"),
            "max_running_var": hi,
            "argmin": worst if worst is not None else "(all non-finite)",
            "n_nonfinite": n_bad,
            "n_batchnorm": n_found,
        }

    def _train_one_epoch(self, epoch):
        """
        Train one epoch with individual target metrics.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        running_train_loss = 0.0
        accum_samples = 0  # sample-budget accumulator (bucketed path only)
        self._grad_warn_shown = 0
        self._grad_warn_suppressed = 0
        self._grad_runaway_peak = 0.0
        self._grad_norm_by_len = {}

        target_count = len(self.target_names)
        running_train_mae_per_target = [0.0] * target_count
        running_train_preds = [[] for _ in range(target_count)]
        running_train_targets = [[] for _ in range(target_count)]

        self.optimizer.zero_grad()

        for batch_idx, batch_data in enumerate(
            tqdm(
                self.train_loader,
                desc=f"Epoch {epoch + 1}/{self.num_epochs} [Training]",
            )
        ):
            inputs, targets = batch_data
            batch_size = inputs.size(0)
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            loss, outputs = self._compute_loss(self.model, inputs, targets)

            with torch.no_grad():
                if len(targets.shape) == 1:
                    targets = targets.unsqueeze(1)
                if len(outputs.shape) == 1:
                    outputs = outputs.unsqueeze(1)

                # Flow models have no cheap point prediction during training:
                # sampling the flow in train() mode trips its internal BatchNorm,
                # so _compute_loss returns zeros as a placeholder. Accumulating
                # MAE/R² off those zeros produces meaningless numbers, so skip it
                # — the native training signal is the NLL (avg_train_loss), and
                # the eval-mode validation pass reports real per-target metrics.
                if not self.is_flow_model:
                    for i in range(min(target_count, outputs.shape[1])):
                        target_mae = self.mae_criterion(
                            outputs[:, i], targets[:, i]
                        ).item()
                        running_train_mae_per_target[i] += target_mae * batch_size

                        running_train_preds[i].extend(outputs[:, i].cpu().numpy())
                        running_train_targets[i].extend(targets[:, i].cpu().numpy())

            # `loss` stays the raw per-sample mean for logging; only the
            # backward copy is rescaled.
            is_last_batch = (batch_idx + 1) == len(self.train_loader)
            if self._accum_target is not None:
                # Sample budget: each sample contributes 1/_accum_target.
                backward_loss = loss * (batch_size / self._accum_target)
                accum_samples += batch_size
                do_step = accum_samples >= self._accum_target or is_last_batch
            else:
                backward_loss = loss / self.accumulation_steps
                do_step = (
                    (batch_idx + 1) % self.accumulation_steps == 0 or is_last_batch
                )
            backward_loss.backward()

            # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            if do_step:
                has_nan, has_large = self._check_gradients()
                if not has_nan:
                    # clip_grad_norm_ returns the PRE-clip total norm, so the
                    # breaker gets its input for free — no second pass over the
                    # parameters. Without clipping we still need the number, so
                    # take it with max_norm=inf (a no-op clip).
                    if self.max_grad_norm is not None:
                        total_norm = torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=self.max_grad_norm
                        )
                    elif self.grad_runaway_threshold is not None:
                        total_norm = torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=float("inf")
                        )
                    else:
                        total_norm = None
                    if total_norm is not None:
                        # Track the gradient norm per input length.
                        self._note_grad_norm(
                            float(total_norm),
                            epoch_idx=epoch,
                            seq_len=int(inputs.shape[-1]),
                        )
                    self.optimizer.step()
                else:
                    print(f"\n [WARNING] Skipped {batch_idx} because of NaN gea!")

                self.optimizer.zero_grad()
                if self._accum_target is not None:
                    # Carry the overshoot so the step count matches optimizer_steps().
                    accum_samples = max(0, accum_samples - self._accum_target)

                # Step the per-batch scheduler once per optimizer step.
                if self.scheduler_type == "CosineWithWarmup":
                    self.scheduler.step()
                    if (batch_idx + 1) % max(1, self.log_interval // 2) == 0:
                        current_lr = self.optimizer.param_groups[0]["lr"]
                        if self.use_wandb:
                            wandb.log(
                                {"batch_lr": current_lr},
                                step=self.global_example_ct,
                            )

            running_train_loss += loss.item() * batch_size
            self.train_example_ct += batch_size
            self.global_example_ct += batch_size

            if (batch_idx + 1) % self.log_interval == 0:
                overall_mae = (
                    None
                    if self.is_flow_model
                    else sum(running_train_mae_per_target)
                    / (len(running_train_mae_per_target) * self.train_example_ct)
                )
                self._train_log(
                    loss.item(),
                    overall_mae,
                    self.train_example_ct,
                    epoch,
                )

        avg_train_loss = running_train_loss / len(self.train_loader.dataset)

        target_metrics = {}
        # Regression models only: flow training outputs are placeholders.
        if not self.is_flow_model:
            print("\nTraining metrics per target:")
            for i, target_name in enumerate(self.target_names):
                if i < target_count:
                    avg_target_mae = running_train_mae_per_target[i] / len(
                        self.train_loader.dataset
                    )

                    if len(running_train_preds[i]) > 1:
                        target_r2 = r2_score(
                            running_train_targets[i], running_train_preds[i]
                        )
                    else:
                        target_r2 = 0.0

                    print(
                        f"  {target_name}: MAE = {avg_target_mae:.4f}, R² = {target_r2:.4f}"
                    )

                    target_metrics[f"train_{target_name}_mae"] = avg_target_mae
                    target_metrics[f"train_{target_name}_r2"] = target_r2

        # --- Per-epoch stability line: peak pre-clip grad norm, BN running_var range ---
        bn = self._bn_health()
        stab = f"  [stability] peak pre-clip grad norm {self._grad_runaway_peak:.3g}"
        if self._grad_warn_suppressed:
            stab += (
                f" | {self._grad_warn_suppressed} large-gradient warnings suppressed"
            )
        if len(self._grad_norm_by_len) > 1:
            per = " ".join(
                f"{L}:mean{v[0] / max(1, v[2]):.3g}/max{v[1]:.3g}"
                for L, v in sorted(self._grad_norm_by_len.items())
            )
            stab += f"\n  [stability] grad norm by input length -> {per}"
        if bn is not None:
            stab += (
                f" | BN running_var min {bn['min_running_var']:.3g} "
                f"({bn['argmin']}) max {bn['max_running_var']:.3g}"
            )
            if bn["n_nonfinite"]:
                stab += f" | {bn['n_nonfinite']} NON-FINITE BN buffers"
        print(stab)

        if self.use_wandb:
            metrics_dict = {
                "epoch": epoch,
                "epoch_train_loss": avg_train_loss,
                "stability/grad_norm_peak": self._grad_runaway_peak,
                "stability/grad_warn_suppressed": self._grad_warn_suppressed,
            }
            if bn is not None:
                metrics_dict["stability/bn_running_var_min"] = bn["min_running_var"]
                metrics_dict["stability/bn_running_var_max"] = bn["max_running_var"]
                metrics_dict["stability/bn_nonfinite"] = bn["n_nonfinite"]
            metrics_dict.update(target_metrics)

            # --- Per-epoch NF component diagnostics ---
            if self.is_flow_model:
                nf_metrics = self._collect_nf_diagnostics()
                metrics_dict.update(nf_metrics)

            wandb.log(metrics_dict, step=self.global_example_ct)

        return avg_train_loss

    def _validate_one_epoch(self, epoch):
        """
        Validate for one epoch with individual target metrics.

        Args:
            epoch: Current epoch number

        Returns:
            Average validation loss for the epoch
        """
        self.model.eval()
        running_val_loss = 0.0

        target_count = len(self.target_names)
        running_val_mae_per_target = [0.0] * target_count
        running_val_preds = [[] for _ in range(target_count)]
        running_val_targets = [[] for _ in range(target_count)]

        with torch.no_grad():
            for batch_idx, batch_data in enumerate(
                tqdm(
                    self.val_loader,
                    desc=f"Epoch {epoch + 1}/{self.num_epochs} [Validation]",
                )
            ):
                inputs, targets = batch_data
                batch_size = inputs.size(0)
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                loss, outputs = self._compute_loss(self.model, inputs, targets)

                if len(targets.shape) == 1:
                    targets = targets.unsqueeze(1)
                if len(outputs.shape) == 1:
                    outputs = outputs.unsqueeze(1)

                for i in range(min(target_count, outputs.shape[1])):
                    target_mae = self.mae_criterion(outputs[:, i], targets[:, i]).item()
                    running_val_mae_per_target[i] += target_mae * batch_size

                    running_val_preds[i].extend(outputs[:, i].cpu().numpy())
                    running_val_targets[i].extend(targets[:, i].cpu().numpy())

                running_val_loss += loss.item() * batch_size
                self.val_example_ct += batch_size

                if (batch_idx + 1) % (self.log_interval // 2) == 0:
                    overall_mae = sum(running_val_mae_per_target) / (
                        len(running_val_mae_per_target) * self.val_example_ct
                    )
                    self._validate_log(
                        loss.item(), overall_mae, self.val_example_ct, epoch
                    )

        avg_val_loss = running_val_loss / len(self.val_loader.dataset)

        target_metrics = {}
        print("\nValidation metrics per target:")
        for i, target_name in enumerate(self.target_names):
            if i < target_count:
                avg_target_mae = running_val_mae_per_target[i] / len(
                    self.val_loader.dataset
                )

                if len(running_val_preds[i]) > 1:
                    target_r2 = r2_score(running_val_targets[i], running_val_preds[i])
                else:
                    target_r2 = 0.0

                print(
                    f"  {target_name}: MAE = {avg_target_mae:.4f}, R² = {target_r2:.4f}"
                )

                target_metrics[f"val_{target_name}_mae"] = avg_target_mae
                target_metrics[f"val_{target_name}_r2"] = target_r2

        if self.use_wandb:
            metrics_dict = {
                "epoch": epoch,
                "epoch_val_loss": avg_val_loss,
            }
            metrics_dict.update(target_metrics)
            wandb.log(metrics_dict, step=self.global_example_ct)

        return avg_val_loss

    def benchmark_speed_comprehensive(
        self,
        num_repeats=100,
        num_warmup=100,
        batch_sizes=[1, 8, 32, 64],
        num_mc_samples=100,
        save_results=True,
        output_path="benchmark_results.json",
    ):
        """
        Comprehensive benchmarking for publication-ready results.

        Measures:
        - Latency (mean, std, median, percentiles)
        - Throughput
        - Memory usage
        - MC Dropout overhead
        - Multiple batch sizes

        Args:
            num_repeats: Number of timing measurements
            num_warmup: Number of warmup iterations
            batch_sizes: List of batch sizes to test
            num_mc_samples: Number of MC samples for uncertainty estimation
            save_results: Whether to save results to JSON
            output_path: Path to save results
        """
        print("\n" + "=" * 70)
        print("COMPREHENSIVE NEURAL NETWORK BENCHMARKING")
        print("=" * 70)

        # System information
        print("\n--- System Information ---")
        print(f"Device: {self.device}")
        print(f"PyTorch Version: {torch.__version__}")
        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"cuDNN Version: {torch.backends.cudnn.version()}")

        # Model information
        print("\n--- Model Information ---")
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"Total Parameters: {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        print(f"Model Size: {total_params * 4 / 1e6:.2f} MB (float32)")

        # Get loader
        loader = self.test_loader if self.test_loader is not None else self.val_loader
        if loader is None:
            raise ValueError("No dataloader available for benchmarking.")

        # Collect multiple batches for more robust benchmarking
        print("\n--- Collecting Test Batches ---")
        test_batches = []
        for i, batch_data in enumerate(loader):
            if i >= 5:  # Use 5 different batches
                break
            test_batches.append(batch_data)
        print(f"Collected {len(test_batches)} batches for benchmarking")

        # Storage for all results
        all_results = {
            "system_info": {
                "device": str(self.device),
                "pytorch_version": torch.__version__,
                "cuda_version": torch.version.cuda if self.device == "cuda" else None,
                "gpu_name": torch.cuda.get_device_name(0)
                if self.device == "cuda"
                else None,
            },
            "model_info": {
                "total_params": total_params,
                "trainable_params": trainable_params,
                "model_size_mb": total_params * 4 / 1e6,
            },
            "benchmark_config": {
                "num_repeats": num_repeats,
                "num_warmup": num_warmup,
                "num_mc_samples": num_mc_samples,
            },
            "results": {},
        }

        # Benchmark each batch size
        for batch_size in batch_sizes:
            print("\n" + "=" * 70)
            print(f"BENCHMARKING: Batch Size = {batch_size}")
            print("=" * 70)

            # Find or create batch of desired size
            batch_data = self._get_batch_of_size(test_batches, batch_size)
            if batch_data is None:
                print(f"Skipping batch_size={batch_size} (not enough data)")
                continue

            inputs, _ = batch_data
            inputs = inputs.to(self.device)
            self.model.to(self.device)

            actual_batch_size = inputs.size(0)
            seq_len = inputs.size(1) if len(inputs.shape) > 2 else None

            print(f"Actual Batch Size: {actual_batch_size}")
            if seq_len:
                print(f"Sequence Length: {seq_len}")

            # ==========================================
            # MODE 2: MC Dropout Inference
            # ==========================================
            print("\n--- MC Dropout Inference (Train Mode, Frozen BN) ---")
            self.model.train()

            # Freeze BatchNorm layers
            for module in self.model.modules():
                if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    module.eval()

            # Warmup
            with torch.no_grad():
                for _ in range(num_warmup):
                    _ = self.model(inputs, src_key_padding_mask=None)

            # Measure memory
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    _ = self.model(inputs, src_key_padding_mask=None)
                peak_mem_mc = torch.cuda.max_memory_allocated() / 1e9
                print(f"  > Peak Memory: {peak_mem_mc:.3f} GB")

            # Timing runs
            timings_mc = []
            with torch.no_grad():
                for _ in tqdm(range(num_repeats), desc="MC Dropout", leave=False):
                    if self.device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()

                    _ = self.model(inputs, src_key_padding_mask=None)

                    if self.device == "cuda":
                        torch.cuda.synchronize()
                    timings_mc.append(time.perf_counter() - start)

            # Statistics
            mc_stats = self._compute_statistics(timings_mc, actual_batch_size)
            self._print_statistics(mc_stats, "MC Dropout")

            # ==========================================
            # MODE 1: Standard Inference (No Dropout)
            # ==========================================
            print("\n--- Standard Inference (Eval Mode) ---")
            self.model.eval()

            # Warmup
            with torch.no_grad():
                for _ in range(num_warmup):
                    _ = self.model(inputs, src_key_padding_mask=None)

            # Measure memory (before timing to get stable measurement)
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    _ = self.model(inputs, src_key_padding_mask=None)
                peak_mem_std = torch.cuda.max_memory_allocated() / 1e9
                print(f"  > Peak Memory: {peak_mem_std:.3f} GB")

            # Timing runs
            timings_std = []
            with torch.no_grad():
                for _ in tqdm(
                    range(num_repeats), desc="Standard Inference", leave=False
                ):
                    if self.device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()

                    _ = self.model(inputs, src_key_padding_mask=None)

                    if self.device == "cuda":
                        torch.cuda.synchronize()
                    timings_std.append(time.perf_counter() - start)

            # Statistics
            std_stats = self._compute_statistics(timings_std, actual_batch_size)
            self._print_statistics(std_stats, "Standard")

            # ==========================================
            # MODE 3: Full MC Dropout Pipeline (Multiple Samples)
            # ==========================================
            print(f"\n--- Full MC Pipeline ({num_mc_samples} samples) ---")

            # Warmup
            with torch.no_grad():
                for _ in range(num_warmup):
                    for _ in range(num_mc_samples):
                        _ = self.model(inputs, src_key_padding_mask=None)

            # Measure full pipeline time
            if self.device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            timings_full_mc = []
            with torch.no_grad():
                for _ in tqdm(
                    range(min(num_repeats, 20)),
                    desc=f"Full MC ({num_mc_samples} samples)",
                    leave=False,
                ):
                    if self.device == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()

                    predictions = []
                    for _ in range(num_mc_samples):
                        pred = self.model(inputs, src_key_padding_mask=None)
                        predictions.append(pred)

                    if self.device == "cuda":
                        torch.cuda.synchronize()
                    timings_full_mc.append(time.perf_counter() - start)

            if self.device == "cuda":
                peak_mem_full_mc = torch.cuda.max_memory_allocated() / 1e9
                print(f"  > Peak Memory: {peak_mem_full_mc:.3f} GB")

            full_mc_stats = self._compute_statistics(timings_full_mc, actual_batch_size)
            self._print_statistics(full_mc_stats, f"Full MC ({num_mc_samples} samples)")

            # ==========================================
            # Comparative Analysis
            # ==========================================
            print("\n--- Comparative Analysis ---")
            overhead_percent = (
                (mc_stats["mean"] - std_stats["mean"]) / std_stats["mean"]
            ) * 100
            print(f"MC Dropout Overhead (single pass): {overhead_percent:.2f}%")

            full_overhead = (
                (full_mc_stats["mean"] - std_stats["mean"]) / std_stats["mean"]
            ) * 100
            print(f"Full MC Pipeline Overhead: {full_overhead:.2f}%")

            speedup_ratio = full_mc_stats["mean"] / (mc_stats["mean"] * num_mc_samples)
            print(f"MC Pipeline Efficiency: {speedup_ratio:.2%} (1.0 = ideal)")

            # Practical inference times
            print("\n--- Practical Inference Times ---")
            print(f"Single sample (standard):     {std_stats['per_sample_ms']:.3f} ms")
            print(f"Single sample (MC dropout):   {mc_stats['per_sample_ms']:.3f} ms")
            print(
                f"Single sample (100 MC draws): {full_mc_stats['per_sample_ms']:.3f} ms"
            )

            time_per_sample_with_mc = (full_mc_stats["mean"] / actual_batch_size) * 1000
            samples_per_second_mc = 1000 / time_per_sample_with_mc
            print(f"\nWith {num_mc_samples} MC samples:")
            print(f"  - Time per sample: {time_per_sample_with_mc:.2f} ms")
            print(f"  - Throughput: {samples_per_second_mc:.2f} samples/sec")

            # Store results
            all_results["results"][f"batch_size_{actual_batch_size}"] = {
                "batch_size": actual_batch_size,
                "sequence_length": seq_len,
                "standard": std_stats,
                "mc_dropout": mc_stats,
                "full_mc_pipeline": full_mc_stats,
                "overhead_percent": overhead_percent,
                "full_overhead_percent": full_overhead,
                "memory_gb": {
                    "standard": peak_mem_std if self.device == "cuda" else None,
                    "mc_dropout": peak_mem_mc if self.device == "cuda" else None,
                    "full_mc_pipeline": peak_mem_full_mc
                    if self.device == "cuda"
                    else None,
                },
            }

        # ==========================================
        # Final Summary
        # ==========================================
        print("\n" + "=" * 70)
        print("BENCHMARK SUMMARY")
        print("=" * 70)

        for bs_key, results in all_results["results"].items():
            print(f"\nBatch Size: {results['batch_size']}")
            print(
                f"  Standard:     {results['standard']['mean'] * 1000:.2f} ± {results['standard']['std'] * 1000:.2f} ms "
                f"({results['standard']['throughput']:.1f} samples/s)"
            )
            print(
                f"  MC Dropout:   {results['mc_dropout']['mean'] * 1000:.2f} ± {results['mc_dropout']['std'] * 1000:.2f} ms "
                f"({results['mc_dropout']['throughput']:.1f} samples/s)"
            )
            print(f"  Overhead:     {results['overhead_percent']:.1f}%")

        # Save results
        if save_results:
            with open(output_path, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"\nResults saved to: {output_path}")

        print("\n" + "=" * 70)

        return all_results

    def _compute_statistics(self, timings, batch_size):
        """Compute comprehensive statistics from timing measurements."""
        timings_array = np.array(timings)

        stats = {
            "mean": np.mean(timings_array),
            "std": np.std(timings_array),
            "median": np.median(timings_array),
            "min": np.min(timings_array),
            "max": np.max(timings_array),
            "percentile_5": np.percentile(timings_array, 5),
            "percentile_95": np.percentile(timings_array, 95),
            "percentile_99": np.percentile(timings_array, 99),
            "per_sample_ms": (np.mean(timings_array) / batch_size) * 1000,
            "throughput": batch_size / np.mean(timings_array),
            "all_timings": timings_array.tolist(),
        }

        # Coefficient of variation (relative std)
        stats["cv"] = stats["std"] / stats["mean"] if stats["mean"] > 0 else 0

        return stats

    def _print_statistics(self, stats, mode_name):
        """Pretty print statistics."""
        print(f"  Latency (batch):")
        print(f"    Mean:      {stats['mean'] * 1000:.2f} ms")
        print(f"    Std:       {stats['std'] * 1000:.2f} ms")
        print(f"    Median:    {stats['median'] * 1000:.2f} ms")
        print(
            f"    Min/Max:   {stats['min'] * 1000:.2f} / {stats['max'] * 1000:.2f} ms"
        )
        print(f"    95th %ile: {stats['percentile_95'] * 1000:.2f} ms")
        print(f"  Per-sample:  {stats['per_sample_ms']:.4f} ms")
        print(f"  Throughput:  {stats['throughput']:.1f} samples/sec")
        print(f"  CV:          {stats['cv']:.3f}")

    def _get_batch_of_size(self, test_batches, desired_size):
        """Get or construct a batch of the desired size."""
        # Try to find exact match
        for batch_data in test_batches:
            inputs, labels = batch_data
            if inputs.size(0) == desired_size:
                return batch_data
            elif inputs.size(0) > desired_size:
                return (inputs[:desired_size], labels[:desired_size])

        # Concatenate batches for larger sizes
        all_inputs = torch.cat([b[0] for b in test_batches])
        all_labels = torch.cat([b[1] for b in test_batches])

        if all_inputs.size(0) >= desired_size:
            return (all_inputs[:desired_size], all_labels[:desired_size])

        return None
