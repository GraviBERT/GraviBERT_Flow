"""
Visualization utilities for model evaluation and testing.

This module contains plotting functions for visualizing predictions,
uncertainties, calibration, and posterior distributions.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


class Visualizer:
    """
    Visualization class for creating plots during model evaluation.
    """

    def __init__(self, target_names=None):
        """
        Initialize the Visualizer.

        Args:
            target_names: List of target parameter names for labeling plots
        """
        self.target_names = target_names or []

    def plot_pred_true_flow(
        self, true, pred, uncertainty, ci_lower, ci_upper, title, samples=None
    ):
        """
        Plot predictions vs true values for flow models with credible intervals.

        Args:
            true: True values array
            pred: Predicted values array
            uncertainty: Uncertainty estimates
            ci_lower: Lower credible interval bounds
            ci_upper: Upper credible interval bounds
            title: Plot title
            samples: Optional posterior samples

        Returns:
            matplotlib Figure object
        """
        point_color = "#0072B2"
        ci_color = "#B2B2B2"
        identity_line_color = "black"

        fig, ax = plt.subplots(figsize=(10, 8))

        # Aggregate by true value for cleaner visualization
        df = pd.DataFrame(
            {
                "true": true,
                "pred": pred,
                "uncertainty": uncertainty,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
            }
        )
        aggregated = (
            df.groupby("true")
            .agg(
                mean_pred=("pred", "mean"),
                mean_ci_lower=("ci_lower", "mean"),
                mean_ci_upper=("ci_upper", "mean"),
            )
            .reset_index()
        )

        # Error bars from credible intervals. A strongly skewed posterior can put
        # its mean outside [p5, p95]; clip so matplotlib accepts the bars.
        lower_err = (aggregated["mean_pred"] - aggregated["mean_ci_lower"]).clip(lower=0)
        upper_err = (aggregated["mean_ci_upper"] - aggregated["mean_pred"]).clip(lower=0)

        ax.errorbar(
            aggregated["true"].values,
            aggregated["mean_pred"].values,
            yerr=[lower_err.values, upper_err.values],
            fmt="none",
            ecolor=ci_color,
            elinewidth=1.5,
            capsize=4,
            alpha=0.8,
            zorder=1,
        )

        ax.plot(
            aggregated["true"].values,
            aggregated["mean_pred"].values,
            marker="D",
            linestyle="None",
            color=point_color,
            markersize=6,
            alpha=0.9,
            label="Mean ± 90% CI",
            zorder=2,
        )

        # Identity line
        min_val = min(true.min(), pred.min(), ci_lower.min())
        max_val = max(true.max(), pred.max(), ci_upper.max())

        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            color=identity_line_color,
            linestyle="--",
            label="Target = Pred",
            lw=1.5,
            zorder=3,
        )

        plot_range = max_val - min_val
        ax.set_xlim(min_val - 0.05 * plot_range, max_val + 0.05 * plot_range)
        ax.set_ylim(min_val - 0.05 * plot_range, max_val + 0.05 * plot_range)

        ax.set_xlabel(f"True {title}")
        ax.set_ylabel(f"Predicted {title}")
        ax.set_title(f"{title}: Predictions with 90% Credible Intervals")
        ax.legend(loc="lower right")
        ax.set_facecolor("white")
        ax.grid(True, linestyle="--", color="grey", alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_corner(
        self, posterior_samples, true_values, sample_idx, output_dir, title_suffix=""
    ):
        """
        Create corner plot for a single test sample showing parameter correlations.

        Args:
            posterior_samples: [num_samples, num_params] for one test waveform
            true_values: [num_params] ground truth
            sample_idx: Index of test sample (for filename)
            output_dir: Directory to save the plot
            title_suffix: Optional suffix appended to the figure suptitle (e.g. CRPS info)

        Returns:
            matplotlib Figure object
        """
        import corner

        fig = corner.corner(
            posterior_samples,
            labels=self.target_names,
            truths=true_values,
            quantiles=[0.05, 0.5, 0.95],
            show_titles=True,
            title_kwargs={"fontsize": 12},
            truth_color="red",
        )

        if title_suffix:
            fig.suptitle(f"Sample {sample_idx}{title_suffix}", fontsize=14, y=1.02)

        plt.savefig(
            os.path.join(output_dir, f"corner_sample_{sample_idx}.pdf"),
            bbox_inches="tight",
        )
        plt.close(fig)

        return fig

    def plot_pp_rank_based(self, all_posterior_samples, all_targets, output_dir):
        """
        Generates a Rank-based P-P plot (LIGO/Virgo standard).

        Calculates the percentile rank of the true value within the posterior
        distribution and plots the cumulative distribution of these ranks.

        Args:
            all_posterior_samples: [N_test, num_samples, num_params] posterior samples
            all_targets: [N_test, num_params] ground truth values
            output_dir: Directory to save the plot

        Returns:
            matplotlib Figure object
        """
        # Number of test samples
        N = all_targets.shape[0]

        # Theoretical quantile positions for N order statistics from U(0,1)
        x_values = (np.arange(1, N + 1) - 0.5) / N

        fig, axes = plt.subplots(
            1, len(self.target_names), figsize=(5 * len(self.target_names), 5)
        )
        if len(self.target_names) == 1:
            axes = [axes]

        for i, (ax, target_name) in enumerate(zip(axes, self.target_names)):
            # [N_test, N_samples]
            samples = all_posterior_samples[:, :, i]
            true_vals = all_targets[:, i]

            # --- 1. Compute Ranks ---
            # For each test sample: (number of samples less than truth) / total number of samples
            # This gives us a p-value in the interval [0, 1]
            ranks = np.mean(samples < true_vals[:, None], axis=1)

            # Sort ranks (for plotting CDF)
            ranks_sorted = np.sort(ranks)

            # --- 2. Plotting ---
            ax.plot(x_values, ranks_sorted, color="#0072B2", lw=2, label="Empirical")
            ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal")

            # --- 3. Confidence Intervals (Gray Zone) ---
            # How much can the curve wiggle just by chance, even if the model is good?
            # Use Beta distribution for exact binomial distribution intervals
            alpha_conf = 0.95  # 95% confidence interval (not to be confused with credible interval of posterior)
            k = np.arange(1, N + 1)

            # Lower and upper bounds for ideal uniform distribution with N samples
            lower = stats.beta.ppf((1 - alpha_conf) / 2, k, N + 1 - k)
            upper = stats.beta.ppf((1 + alpha_conf) / 2, k, N + 1 - k)

            ax.fill_between(
                x_values,
                lower,
                upper,
                color="gray",
                alpha=0.2,
                label=f"{int(alpha_conf * 100)}% Confidence",
            )

            # --- 4. Aesthetics ---
            ax.set_xlabel("Theoretical Probability")
            ax.set_ylabel("Empirical Cumulative Probability")
            ax.set_title(f"{target_name}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower right")

            # Compute p-value of Kolmogorov-Smirnov test (higher is better)
            # Tests the hypothesis that ranks come from a uniform distribution
            ks_stat, ks_p_value = stats.kstest(ranks, "uniform")
            ax.text(
                0.05,
                0.95,
                f"KS p-value: {ks_p_value:.1e}",
                transform=ax.transAxes,
                verticalalignment="top",
                fontsize=10,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "calibration_pp_rank_based.pdf"),
            bbox_inches="tight",
        )
        plt.close(fig)

        return fig

    def plot_calibration(self, all_posterior_samples, all_targets, output_dir):
        """
        Plot PP (probability-probability) plot to assess calibration.

        For a well-calibrated model, the fraction of true values falling
        within the X% credible interval should be X%.

        Args:
            all_posterior_samples: [N_test, num_samples, num_params] posterior samples
            all_targets: [N_test, num_params] ground truth values
            output_dir: Directory to save the plot

        Returns:
            matplotlib Figure object
        """
        credible_levels = np.linspace(0, 1, 100)

        fig, axes = plt.subplots(
            1, len(self.target_names), figsize=(4 * len(self.target_names), 4)
        )
        if len(self.target_names) == 1:
            axes = [axes]

        for i, (ax, target_name) in enumerate(zip(axes, self.target_names)):
            samples = all_posterior_samples[:, :, i]  # [N_total, num_samples]
            true_vals = all_targets[:, i]  # [N_total]

            # For each credible level, compute coverage
            coverages = []
            for level in credible_levels:
                lower = np.percentile(samples, 50 - 50 * level, axis=1)
                upper = np.percentile(samples, 50 + 50 * level, axis=1)
                coverage = np.mean((true_vals >= lower) & (true_vals <= upper))
                coverages.append(coverage)

            ax.plot(credible_levels, coverages, "b-", lw=2, label="Model")
            ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
            ax.fill_between(credible_levels, coverages, credible_levels, alpha=0.3)
            ax.set_xlabel("Credible Level")
            ax.set_ylabel("Empirical Coverage")
            ax.set_title(f"{target_name}")
            ax.legend()
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "calibration_pp_plot.pdf"), bbox_inches="tight"
        )
        plt.close(fig)

        return fig

    def plot_pred_true(self, true, pred, uncertainty, title, mc_samples=None):
        """
        Plots predictions vs. true values. The function takes the aggregated prediction
        for each target value and plots it with uncertainty derived from MC dropouts.

        Args:
            true (array): Array of target values
            pred (array): Predictions
            uncertainty (array): Standard deviations from MC dropouts
            title (str): Title for the plot
            mc_samples (array): Optional array for plotting all of the Monte Carlo dropout samples

        Returns:
            matplotlib Figure object
        """
        point_color = "#0072B2"
        error_bar_color = "#B2B2B2"
        identity_line_color = "black"

        fig, ax = plt.subplots(figsize=(10, 8))

        df = pd.DataFrame({"true": true, "pred": pred, "uncertainty": uncertainty})
        aggregated_data = (
            df.groupby("true")
            .agg(
                mean_pred=("pred", "mean"),
                min_uncertainty=("uncertainty", "min"),
                max_uncertainty=("uncertainty", "max"),
            )
            .reset_index()
        )

        symmetric_error = [
            aggregated_data["max_uncertainty"].values,
            aggregated_data["max_uncertainty"].values,
        ]

        ax.errorbar(
            aggregated_data["true"].values,
            aggregated_data["mean_pred"].values,
            yerr=symmetric_error,
            fmt="none",
            ecolor=error_bar_color,
            elinewidth=1.5,
            capsize=4,
            alpha=0.8,
            zorder=1,
        )

        ax.plot(
            aggregated_data["true"].values,
            aggregated_data["mean_pred"].values,
            marker="D",
            linestyle="None",
            color=point_color,
            markersize=6,
            alpha=0.9,
            label="Mean Prediction ± Uncertainty",
            zorder=2,
        )

        min_val_components = []
        max_val_components = []

        if true is not None and true.size > 0:
            min_val_components.append(np.nanmin(true))
            max_val_components.append(np.nanmax(true))
        if pred is not None and pred.size > 0:
            min_val_components.append(np.nanmin(pred))
            max_val_components.append(np.nanmax(pred))

        if not aggregated_data.empty:
            min_val_components.append(
                np.nanmin(
                    aggregated_data["mean_pred"] - aggregated_data["max_uncertainty"]
                )
            )
            max_val_components.append(
                np.nanmax(
                    aggregated_data["mean_pred"] + aggregated_data["max_uncertainty"]
                )
            )

        if mc_samples is not None and mc_samples.size > 0:
            min_val_components.append(np.nanmin(mc_samples))
            max_val_components.append(np.nanmax(mc_samples))

        min_val = (
            np.nanmin(min_val_components)
            if min_val_components and np.any(np.isfinite(min_val_components))
            else 0
        )
        max_val = (
            np.nanmax(max_val_components)
            if max_val_components and np.any(np.isfinite(max_val_components))
            else 1
        )

        if not (np.isfinite(min_val) and np.isfinite(max_val)) or min_val == max_val:
            min_val_fallback = (
                np.nanmin(true) if true is not None and np.any(np.isfinite(true)) else 0
            )
            max_val_fallback = (
                np.nanmax(true) if true is not None and np.any(np.isfinite(true)) else 1
            )
            if not (np.isfinite(min_val_fallback) and np.isfinite(max_val_fallback)):
                min_val_fallback = 0
                max_val_fallback = 1
            min_val = min_val_fallback
            max_val = max_val_fallback
            if min_val == max_val:
                min_val -= 0.5
                max_val += 0.5
            print(
                f"Warning: Non-finite/zero-range plot limits in {title}. Adjusting to [{min_val}, {max_val}]."
            )

        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            color=identity_line_color,
            linestyle="--",
            label="Target = Pred",
            lw=1.5,
            zorder=3,
        )

        plot_range = max_val - min_val
        if plot_range > 1e-9:
            ax.set_xlim(min_val - 0.05 * plot_range, max_val + 0.05 * plot_range)
            ax.set_ylim(min_val - 0.05 * plot_range, max_val + 0.05 * plot_range)
        else:
            ax.set_xlim(min_val - 1, max_val + 1)
            ax.set_ylim(min_val - 1, max_val + 1)

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))

        ax.set_facecolor("white")
        ax.grid(True, linestyle="--", color="grey", alpha=0.3)

        plt.tight_layout()
        return fig

    def plot_joint_calibration(
        self,
        all_posterior_samples,
        all_targets,
        output_dir,
        all_sample_log_probs=None,
        all_true_log_probs=None,
    ):
        """
        Joint calibration PP plot using highest-posterior-density (HPD) credible levels.

        For each test event, computes the fraction of posterior samples with
        log-probability lower than or equal to the true value's log-probability.
        For a well-calibrated model these levels are uniform on [0, 1].

        NOTE (noticed after the reported runs): this fraction is 1 - (HPD level
        of the truth), i.e. the complement of the usual convention, while the
        Mahalanobis fallback below returns the HPD level itself, so the two
        modes are mirror images. The KS statistic/p-value and the central-band
        coverage do not change under u -> 1 - u, but the PP curve is mirrored
        through (0.5, 0.5): with the flow mode, a curve BELOW the diagonal means
        the truth tends to sit in low-density regions (over-confident
        posteriors). evaluation/pp_plot.py and evaluation/benchmark.py use the
        same convention.

        Two modes:
        1. If log-probs are provided (flow model), uses them directly.
        2. Fallback: uses Mahalanobis distance from the posterior mean as a
           proxy for outlyingness (assumes approximately ellipsoidal posteriors).

        Args:
            all_posterior_samples: [N_test, num_samples, num_params]
            all_targets: [N_test, num_params]
            output_dir: Directory to save the plot
            all_sample_log_probs: [N_test, num_samples] log-probs of posterior samples (optional)
            all_true_log_probs: [N_test] log-probs of true targets (optional)

        Returns:
            matplotlib Figure object
        """
        N = all_targets.shape[0]

        if all_sample_log_probs is not None and all_true_log_probs is not None:
            # HPD via flow log-probabilities
            # Credible level = fraction of samples with log_prob <= log_prob(true)
            # i.e. fraction of samples in lower-density regions than the truth
            credible_levels = np.mean(
                all_sample_log_probs <= all_true_log_probs[:, None], axis=1
            )
            method_label = "HPD (flow log-prob)"
        else:
            # Fallback: Mahalanobis distance proxy
            credible_levels = np.empty(N)
            for i in range(N):
                samples_i = all_posterior_samples[i]  # [num_samples, D]
                true_i = all_targets[i]  # [D]

                mean = np.mean(samples_i, axis=0)
                cov = np.cov(samples_i, rowvar=False)

                try:
                    cov_inv = np.linalg.inv(cov)
                except np.linalg.LinAlgError:
                    cov_inv = np.linalg.pinv(cov)

                diff_samples = samples_i - mean
                d_samples = np.einsum(
                    "ij,jk,ik->i", diff_samples, cov_inv, diff_samples
                )

                diff_true = true_i - mean
                d_true = diff_true @ cov_inv @ diff_true

                # Fraction of posterior samples closer to the mean than the
                # truth (= HPD level; the flow mode above returns 1 - this).
                credible_levels[i] = np.mean(d_samples <= d_true)

            method_label = "HPD (Mahalanobis)"

        # --- PP plot ---
        fig, ax = plt.subplots(figsize=(6, 6))

        sorted_levels = np.sort(credible_levels)
        x_values = (np.arange(1, N + 1) - 0.5) / N

        ax.plot(x_values, sorted_levels, color="#0072B2", lw=2, label="Empirical")
        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal")

        # Confidence band
        alpha_conf = 0.95
        k = np.arange(1, N + 1)
        lower = stats.beta.ppf((1 - alpha_conf) / 2, k, N + 1 - k)
        upper = stats.beta.ppf((1 + alpha_conf) / 2, k, N + 1 - k)
        ax.fill_between(
            x_values,
            lower,
            upper,
            color="gray",
            alpha=0.2,
            label=f"{int(alpha_conf * 100)}% Confidence",
        )

        # KS test
        ks_stat, ks_p_value = stats.kstest(credible_levels, "uniform")
        ax.text(
            0.05,
            0.95,
            f"KS p-value: {ks_p_value:.1e}",
            transform=ax.transAxes,
            verticalalignment="top",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        ax.set_xlabel("Theoretical Probability")
        ax.set_ylabel("Empirical Cumulative Probability")
        ax.set_title(f"Joint Calibration ({method_label})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "calibration_joint.pdf"), bbox_inches="tight"
        )
        plt.close(fig)

        return fig

    def plot_error_vs_parameter(
        self, all_targets, all_predictions, per_event_crps, output_dir
    ):
        """
        For each target: bin events by true value, plot mean CRPS and MAE per bin.

        Args:
            all_targets: [N, D] true values
            all_predictions: [N, D] mean predictions
            per_event_crps: [N] aggregate CRPS per event
            output_dir: Directory to save the plot
        """
        D = all_targets.shape[1]
        fig, axes = plt.subplots(D, 2, figsize=(12, 4 * D))
        if D == 1:
            axes = axes[np.newaxis, :]

        for i, target_name in enumerate(self.target_names):
            if i >= D:
                break
            true_vals = all_targets[:, i]
            pred_vals = all_predictions[:, i]
            mae_per_event = np.abs(true_vals - pred_vals)

            bin_edges = np.linspace(true_vals.min(), true_vals.max(), 11)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            bin_idx = np.digitize(true_vals, bin_edges) - 1
            bin_idx = np.clip(bin_idx, 0, 9)

            mean_crps = np.array(
                [
                    per_event_crps[bin_idx == b].mean()
                    if (bin_idx == b).any()
                    else np.nan
                    for b in range(10)
                ]
            )
            mean_mae = np.array(
                [
                    mae_per_event[bin_idx == b].mean()
                    if (bin_idx == b).any()
                    else np.nan
                    for b in range(10)
                ]
            )

            axes[i, 0].bar(
                bin_centers,
                mean_crps,
                width=np.diff(bin_edges)[0] * 0.8,
                color="#0072B2",
                alpha=0.8,
            )
            axes[i, 0].set_xlabel(f"True {target_name}")
            axes[i, 0].set_ylabel("Mean CRPS")
            axes[i, 0].set_title(f"{target_name} — CRPS vs True Value")
            axes[i, 0].grid(True, alpha=0.3)

            axes[i, 1].bar(
                bin_centers,
                mean_mae,
                width=np.diff(bin_edges)[0] * 0.8,
                color="#D55E00",
                alpha=0.8,
            )
            axes[i, 1].set_xlabel(f"True {target_name}")
            axes[i, 1].set_ylabel("Mean MAE")
            axes[i, 1].set_title(f"{target_name} — MAE vs True Value")
            axes[i, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "error_vs_parameter.pdf"), bbox_inches="tight"
        )
        plt.close(fig)
        return fig

    def plot_sharpness_calibration(
        self, all_posterior_samples, all_targets, output_dir
    ):
        """
        Sharpness-calibration plot: CI width vs empirical coverage at multiple credible levels.

        Args:
            all_posterior_samples: [N, S, D] posterior samples
            all_targets: [N, D] true values
            output_dir: Directory to save the plot
        """
        credible_levels = np.arange(0.1, 1.0, 0.1)
        D = all_targets.shape[1]

        fig, axes = plt.subplots(1, D, figsize=(5 * D, 5))
        if D == 1:
            axes = [axes]

        for i, (ax, target_name) in enumerate(zip(axes, self.target_names)):
            if i >= D:
                break
            samples = all_posterior_samples[:, :, i]
            true_vals = all_targets[:, i]

            widths = []
            coverages = []
            for level in credible_levels:
                lower = np.percentile(samples, 50 - 50 * level, axis=1)
                upper = np.percentile(samples, 50 + 50 * level, axis=1)
                widths.append(np.mean(upper - lower))
                coverages.append(np.mean((true_vals >= lower) & (true_vals <= upper)))

            ax.plot(widths, coverages, "o-", color="#0072B2", lw=2, label="Model")
            # Annotate each point with the credible level
            for w, c, lev in zip(widths, coverages, credible_levels):
                ax.annotate(
                    f"{lev:.0%}",
                    (w, c),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                )

            # Ideal reference: coverage = level (plot as horizontal markers at correct coverage)
            ax.axline(
                (0, 0),
                slope=coverages[-1] / widths[-1] if widths[-1] > 0 else 1,
                color="gray",
                ls="--",
                alpha=0.5,
                label="Reference",
            )
            ax.set_xlabel("Mean CI Width")
            ax.set_ylabel("Empirical Coverage")
            ax.set_title(f"{target_name}")
            ax.grid(True, alpha=0.3)
            ax.legend()

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "sharpness_calibration.pdf"), bbox_inches="tight"
        )
        plt.close(fig)
        return fig

    def plot_prior_vs_posterior(self, all_posterior_samples, all_targets, output_dir):
        """
        Histogram of per-event 90% CI widths with test-set range as prior-width proxy.

        Args:
            all_posterior_samples: [N, S, D] posterior samples
            all_targets: [N, D] true values
            output_dir: Directory to save the plot
        """
        D = all_targets.shape[1]
        fig, axes = plt.subplots(1, D, figsize=(5 * D, 5))
        if D == 1:
            axes = [axes]

        for i, (ax, target_name) in enumerate(zip(axes, self.target_names)):
            if i >= D:
                break
            samples = all_posterior_samples[:, :, i]
            ci_5 = np.percentile(samples, 5, axis=1)
            ci_95 = np.percentile(samples, 95, axis=1)
            ci_widths = ci_95 - ci_5

            prior_width = all_targets[:, i].max() - all_targets[:, i].min()

            ax.hist(ci_widths, bins=50, color="#0072B2", alpha=0.7, edgecolor="white")
            ax.axvline(
                prior_width,
                color="red",
                ls="--",
                lw=2,
                label=f"Test-set range ({prior_width:.2f})",
            )
            ax.set_xlabel("90% CI Width")
            ax.set_ylabel("Count")
            ax.set_title(f"{target_name}")
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "prior_vs_posterior_width.pdf"),
            bbox_inches="tight",
        )
        plt.close(fig)
        return fig

    def plot_crps_histogram(self, per_event_crps, output_dir):
        """
        Histogram of aggregate per-event CRPS scores.

        Args:
            per_event_crps: [N] CRPS values
            output_dir: Directory to save the plot
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(per_event_crps, bins=50, color="#0072B2", alpha=0.7, edgecolor="white")

        mean_val = np.mean(per_event_crps)
        median_val = np.median(per_event_crps)
        ax.axvline(mean_val, color="red", ls="--", lw=2, label=f"Mean ({mean_val:.4f})")
        ax.axvline(
            median_val,
            color="orange",
            ls="--",
            lw=2,
            label=f"Median ({median_val:.4f})",
        )

        ax.set_xlabel("Aggregate CRPS")
        ax.set_ylabel("Count")
        ax.set_title("Per-Event CRPS Distribution")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "crps_histogram.pdf"), bbox_inches="tight")
        plt.close(fig)
        return fig

    def plot_log_prob_histogram(self, all_log_probs, output_dir):
        """
        Histogram of log-probabilities assigned to true target values.

        Args:
            all_log_probs: [N] log-probability values
            output_dir: Directory to save the plot
        """
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(all_log_probs, bins=50, color="#0072B2", alpha=0.7, edgecolor="white")

        mean_val = np.mean(all_log_probs)
        median_val = np.median(all_log_probs)
        ax.axvline(mean_val, color="red", ls="--", lw=2, label=f"Mean ({mean_val:.2f})")
        ax.axvline(
            median_val,
            color="orange",
            ls="--",
            lw=2,
            label=f"Median ({median_val:.2f})",
        )

        # Flag outliers below 2 std from mean
        threshold = mean_val - 2 * np.std(all_log_probs)
        n_outliers = np.sum(all_log_probs < threshold)
        if n_outliers > 0:
            ax.axvline(
                threshold,
                color="gray",
                ls=":",
                lw=1.5,
                label=f"2σ threshold ({n_outliers} outliers)",
            )

        ax.set_xlabel("Log-Probability")
        ax.set_ylabel("Count")
        ax.set_title("Log-Prob of True Targets")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, "log_prob_histogram.pdf"), bbox_inches="tight"
        )
        plt.close(fig)
        return fig

    @staticmethod
    def compute_crps(samples, true_value):
        """
        Continuous Ranked Probability Score (single event).

        Uses the O(N log N) sorted-sample identity instead of the
        O(N^2) pairwise difference matrix.

        Args:
            samples: Array of posterior samples (1-D)
            true_value: True value (scalar)

        Returns:
            CRPS score (float)
        """
        sorted_samples = np.sort(samples)
        n = len(sorted_samples)

        mae_term = np.mean(np.abs(sorted_samples - true_value))
        # Gneiting & Raftery identity: E|X-X'| = (2/(n^2)) * sum_i s_i * (2i - n - 1)
        spread_term = (2.0 / (n * n)) * np.sum(
            sorted_samples * (2.0 * np.arange(1, n + 1) - n - 1)
        )

        return mae_term - 0.5 * spread_term

    @staticmethod
    def compute_crps_batch(samples, true_values):
        """
        Vectorised CRPS over many events at once.

        Args:
            samples: [N_events, num_samples] posterior samples
            true_values: [N_events] true values

        Returns:
            crps_values: [N_events] CRPS per event
        """
        sorted_samples = np.sort(samples, axis=1)  # [N, S]
        n = sorted_samples.shape[1]

        mae_term = np.mean(np.abs(sorted_samples - true_values[:, None]), axis=1)
        weights = 2.0 * np.arange(1, n + 1) - n - 1  # [S]
        spread_term = (2.0 / (n * n)) * np.sum(sorted_samples * weights, axis=1)

        return mae_term - 0.5 * spread_term
