"""
Signal-detection probe for GraviBERT backbones (standalone tool).

Classifies "signal+noise" (`noisy_signal_hp`, label 1) vs "noise-only"
(`noise_signal`, label 0). The negatives are the *exact* matched noise
realisation already stored per sample (`noisy = clean_hp + noise_signal`), so
the task is confound-free: identical noise in both classes, the probe must
detect the signal itself. No data regeneration required.

Two adaptation regimes, selected with --mode:

  probe     Freeze the backbone, cache CLS + mean-pool features with ONE forward
            pass, then fit a light linear classifier (logistic regression) on
            top. Canonical SSL representation-quality measurement.

  finetune  Unfreeze the whole backbone + a Linear head and train end-to-end
            with BCE. Transfer-learning test: does pretrained init help, or does
            full fine-tuning wash it out? Run across label budgets to see it.

One backbone per invocation (like pp_plot.py / benchmark.py). Tag it with
--label; weights are optional (omit for the random-init lower bound, or point
--weights at a pretraining's best_pretrained_weights.pth for EMA / contrastive).
A separate `--mode aggregate` globs the per-run JSONs and builds the comparison
table + cross-backbone plots.

Runs from parameter_inference/ (package imports, like main.py). No scaler needed
(labels are binary), so none of the pp_plot.py sys.modules scaler shim applies.

Usage:
    # Frozen linear probe (cheap: one forward + logistic regression)
    python -m probes.detection_probe --mode probe --label ema \
        --config configurations/config_log_pretrained_ema.json \
        --weights <pretrain_run>/best_pretrained_weights.pth \
        --output_dir detection_probe_results

    # Random-init lower bound (no --weights)
    python -m probes.detection_probe --mode probe --label random \
        --config configurations/config_log_pretrained_ema.json \
        --output_dir detection_probe_results

    # Full fine-tune from a pretrained init
    python -m probes.detection_probe --mode finetune --label ema_ft100k \
        --config configurations/config_log_pretrained_ema.json \
        --weights <pretrain_run>/best_pretrained_weights.pth \
        --train_path data/splits_et_dataset_v3_300k/train_100000.json \
        --output_dir detection_probe_results

    # Combine all per-run JSONs into one table + plots
    python -m probes.detection_probe --mode aggregate --output_dir detection_probe_results

    # Local CPU smoke test
    python -m probes.detection_probe --mode probe --label random \
        --config configurations/config_log_pretrained_ema.json \
        --num_samples 400 --batch_size 16 --device cpu \
        --output_dir /tmp/detprobe
"""

import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from config.config import Config
from dataset.lazy_dataset import LazyHDF5Dataset
from models.encoder_transformer import get_model_by_name, run_transformer_encoder
from positional_encodings.encodings import LearnablePositionalEncoding

# HDF5 keys / attrs per classification task. `detect` is the original
# signal-vs-noise task on v3 shards; the two glitch tasks require the enriched
# shards from inject_glitches.py (run them on the p_glitch=1.0 indexes, where
# every window's glitch is real). Pairs share the noise realisation, so all
# tasks are confound-free. The snr_attr is read for POSITIVES only (efficiency
# binning); negatives report snr 0.
TASKS = {
    "detect": dict(pos="noisy_signal_hp", neg="noise_signal",
                   snr_attr="target_snr"),
    "glitch_vs_chirp": dict(pos="noise_glitch_signal",
                            neg="noisy_signal_clean", snr_attr="glitch_snr"),
    "glitch_present": dict(pos="noisy_signal_hp", neg="noisy_signal_clean",
                           snr_attr="glitch_snr"),
}
POS_KEY = TASKS["detect"]["pos"]
NEG_KEY = TASKS["detect"]["neg"]
SNR_ATTR = TASKS["detect"]["snr_attr"]

POOLINGS = ("cls", "meanpool")


# ===========================================================================
# Reproducibility
# ===========================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ===========================================================================
# Backbone construction
# ===========================================================================
def build_backbone(config, device, weights_path=None):
    """Build the model from config and (optionally) load pretrained backbone weights.

    Mirrors main.py:make() weight loading. For the random-init lower bound, pass
    weights_path=None. The model is built as configured (GraviBERTFlow); only its
    backbone submodules are used downstream — the flow head is ignored.
    """
    model = get_model_by_name(config, device)

    if weights_path is None:
        print("No --weights: random-initialised backbone (lower bound).")
        return model

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Pretrained weights not found: {weights_path}")

    w = torch.load(weights_path, map_location=device)
    model.feature_extractor.load_state_dict(w["feature_extractor"])
    model.projection.load_state_dict(w["projection"])
    model.transformer_encoder.load_state_dict(w["transformer_encoder"])
    if "pos_encoder.pe" in w and isinstance(
        model.pos_encoder, LearnablePositionalEncoding
    ):
        model.pos_encoder.load_state_dict({"pe": w["pos_encoder.pe"]}, strict=False)
    else:
        print("pos_encoder.pe absent or deterministic - using freshly built encoding.")
    if "cls_token" in w:
        model.cls_token.data.copy_(w["cls_token"])
        print("Loaded weights + pretrained cls_token (contrastive-style).")
    else:
        print(
            "Loaded weights; NO cls_token in file (masked-AE / EMA) -> "
            "cls_token stays random. CLS-probe reads a random query over "
            "pretrained keys/values; mean-pool is the fairer readout."
        )
    return model


class DetectionModel(nn.Module):
    """Backbone submodules + a Linear(d_model, 1) detection head.

    Registers ONLY the backbone pieces (drops the flow head), so .parameters()
    is exactly {backbone, head} — clean for the fine-tune optimizer. `pooling`
    selects which encoder readout feeds the head in finetune mode.
    """

    def __init__(self, base, pooling="meanpool"):
        super().__init__()
        self.feature_extractor = base.feature_extractor
        self.projection = base.projection
        self.pos_encoder = base.pos_encoder
        self.transformer_encoder = base.transformer_encoder
        self.cls_token = base.cls_token
        self.head = nn.Linear(base.d_model, 1)
        self.pooling = pooling

    def extract_tokens(self, x):
        """Run the backbone, return the full token sequence [B, L+1, d_model].

        Replicates GraviBERTFlow.forward_features but returns all tokens (so both
        CLS and mean-pool can be read). No padding mask: v3 data is fixed-length,
        matching the supervised pipeline (src_key_padding_mask=None).
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        f = self.feature_extractor(x)
        f = f.transpose(1, 2)
        f = self.projection(f)
        cls = self.cls_token.expand(f.shape[0], -1, -1)
        f = torch.cat((cls, f), dim=1)
        f = self.pos_encoder(f, has_cls=True)
        f = run_transformer_encoder(self.transformer_encoder, f, num_prefix_tokens=1)
        return f

    @staticmethod
    def pool(tokens, pooling):
        if pooling == "cls":
            return tokens[:, 0]
        return tokens[:, 1:].mean(dim=1)  # mean over real tokens (exclude CLS)

    def forward(self, x):
        return self.head(self.pool(self.extract_tokens(x), self.pooling)).squeeze(-1)


# ===========================================================================
# Detection dataset (matched positives + negatives from one index)
# ===========================================================================
class DetectionDataset(Dataset):
    """Positives (`noisy_signal_hp`, label 1) + matched negatives (`noise_signal`,
    label 0) drawn from the SAME index file, so a sample's two halves never cross
    a train/val/test split (no noise-memorisation leakage). Balanced 50/50.
    """

    def __init__(self, index_path, max_length, data_root="", num_samples=None,
                 pos_key=POS_KEY, neg_key=NEG_KEY, snr_attr=SNR_ATTR):
        self.pos = LazyHDF5Dataset(
            index_path, max_length, pos_key, target_keys=[snr_attr], data_root=data_root
        )
        self.neg = LazyHDF5Dataset(
            index_path, max_length, neg_key, target_keys=[snr_attr], data_root=data_root
        )
        self.n = len(self.pos)
        if num_samples is not None:
            self.n = min(self.n, num_samples)

    def __len__(self):
        return 2 * self.n

    def __getitem__(self, idx):
        if idx < self.n:
            x, snr = self.pos[idx]
            return x, torch.tensor(1.0), torch.tensor(float(snr[0]))
        x, _ = self.neg[idx - self.n]
        return x, torch.tensor(0.0), torch.tensor(0.0)  # noise-only -> snr 0


def make_loader(index_path, max_length, data_root, batch_size, num_workers,
                num_samples, shuffle, task="detect"):
    cfg = TASKS[task]
    ds = DetectionDataset(index_path, max_length, data_root, num_samples,
                          pos_key=cfg["pos"], neg_key=cfg["neg"],
                          snr_attr=cfg["snr_attr"])
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )


# ===========================================================================
# Metrics
# ===========================================================================
def efficiency_vs_snr(scores, labels, snr, fap, snr_edges):
    """Detection efficiency per SNR bin at a fixed false-alarm probability.

    Threshold set so a `fap` fraction of NEGATIVES exceed it; efficiency in a bin
    is the fraction of POSITIVES in that SNR bin above the threshold.
    """
    scores, labels, snr = map(np.asarray, (scores, labels, snr))
    neg = scores[labels == 0]
    thr = float(np.quantile(neg, 1.0 - fap))
    pos = labels == 1
    ps, psnr = scores[pos], snr[pos]
    centers, eff, counts = [], [], []
    for lo, hi in zip(snr_edges[:-1], snr_edges[1:]):
        m = (psnr >= lo) & (psnr < hi)
        if m.sum() == 0:
            continue
        centers.append(0.5 * (lo + hi))
        eff.append(float((ps[m] > thr).mean()))
        counts.append(int(m.sum()))
    return {
        "snr_centers": centers,
        "efficiency": eff,
        "counts": counts,
        "threshold": thr,
        "fap": fap,
    }


def mf_reference(snr_centers, fap):
    """Analytic single-template matched-filter ceiling: Φ(snr − z_FAP).

    Known template + Gaussian coloured noise => MF SNR ~ N(snr, 1) for signals,
    N(0, 1) for noise. Threshold z_FAP = Φ⁻¹(1−FAP) on the noise distribution.
    An honest *upper* reference: real searches lose SNR to template-bank mismatch
    and non-Gaussianity. Not a competitor — a ceiling line on the same axes.
    """
    z = float(norm.ppf(1.0 - fap))
    return [float(norm.cdf(c - z)) for c in snr_centers]


# ===========================================================================
# Mode: probe (freeze backbone, cache features, fit linear probe)
# ===========================================================================
@torch.no_grad()
def calibrate_bn(model, loader, device, num_batches):
    """Recalibrate BatchNorm running stats on the detection input mix.

    A random-init backbone has never seen data: its BN running stats are the
    init values (mean 0, var 1), mismatched to the actual activations, so
    eval-mode features measure "random weights through mis-calibrated BN"
    rather than random features — artificially weakening the lower bound.
    Pretrained backbones keep their pretraining stats (faithful frozen eval).

    Only BN modules are put in train mode (dropout etc. stay in eval);
    momentum=None gives the exact cumulative average over the seen batches.
    The loader MUST be shuffled — DetectionDataset orders all positives
    before all negatives.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    model.eval()
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    for i, (x, _, _) in enumerate(loader):
        if i >= num_batches:
            break
        model.extract_tokens(x.to(device))
    model.eval()
    print(f"[probe] BN recalibrated on {min(i + 1, num_batches)} shuffled train batches "
          f"({len(bns)} BN modules).")


@torch.no_grad()
def cache_features(model, loader, device):
    """One forward pass over a split -> CLS + mean-pool features, labels, snr."""
    model.eval()
    cls_f, mean_f, ys, snrs = [], [], [], []
    for x, y, snr in loader:
        x = x.to(device)
        tok = model.extract_tokens(x)
        cls_f.append(tok[:, 0].cpu().numpy())
        mean_f.append(tok[:, 1:].mean(dim=1).cpu().numpy())
        ys.append(y.numpy())
        snrs.append(snr.numpy())
    return (
        np.concatenate(cls_f),
        np.concatenate(mean_f),
        np.concatenate(ys),
        np.concatenate(snrs),
    )


def fit_linear_probe(train_x, train_y, val_x, val_y, test_x, test_y):
    """Standardise + logistic regression; pick C by val AUC. Returns test scores + best C."""
    scaler = StandardScaler().fit(train_x)
    tr, va, te = scaler.transform(train_x), scaler.transform(val_x), scaler.transform(test_x)
    best_auc, best_C, best_scores = -1.0, None, None
    for C in (0.01, 0.1, 1.0, 10.0):
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(tr, train_y)
        val_auc = roc_auc_score(val_y, clf.predict_proba(va)[:, 1])
        if val_auc > best_auc:
            best_auc = val_auc
            best_C = C
            best_scores = clf.predict_proba(te)[:, 1]
    return best_scores, best_C, best_auc


def run_probe(args, config, device):
    max_length = config.dataset.t_samples
    data_root = args.data_root or config.dataset.lazy_data_root

    base = build_backbone(config, device, args.weights)
    model = DetectionModel(base).to(device)

    if args.weights is None and args.bn_calibration_batches > 0:
        cal_loader = make_loader(
            args.train_path, max_length, data_root, args.batch_size, args.num_workers,
            args.num_samples, shuffle=True, task=args.task,
        )
        calibrate_bn(model, cal_loader, device, args.bn_calibration_batches)

    feats = {}
    for split, path in (("train", args.train_path), ("val", args.val_path), ("test", args.test_path)):
        print(f"[probe] caching features for {split}: {path}")
        loader = make_loader(
            path, max_length, data_root, args.batch_size, args.num_workers,
            args.num_samples, shuffle=False, task=args.task,
        )
        feats[split] = cache_features(model, loader, device)

    np.savez(
        os.path.join(args.output_dir, f"features_{args.label}.npz"),
        **{f"{s}_{k}": v for s in feats for k, v in zip(("cls", "mean", "y", "snr"), feats[s])},
    )

    snr_edges = np.arange(args.snr_min, args.snr_max + args.snr_step, args.snr_step)
    result = {"label": args.label, "mode": "probe", "task": args.task, "weights": args.weights, "poolings": {}}

    for pooling, fi in (("cls", 0), ("meanpool", 1)):
        tr_x, tr_y = feats["train"][fi], feats["train"][2]
        va_x, va_y = feats["val"][fi], feats["val"][2]
        te_x, te_y, te_snr = feats["test"][fi], feats["test"][2], feats["test"][3]
        scores, C, val_auc = fit_linear_probe(tr_x, tr_y, va_x, va_y, te_x, te_y)
        test_auc = roc_auc_score(te_y, scores)
        eff = efficiency_vs_snr(scores, te_y, te_snr, args.fap, snr_edges)
        fpr, tpr, _ = roc_curve(te_y, scores)
        result["poolings"][pooling] = {
            "test_auc": float(test_auc),
            "val_auc": float(val_auc),
            "best_C": C,
            "efficiency": eff,
            "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        }
        print(f"[probe] {args.label}/{pooling}: test AUC = {test_auc:.4f} (C={C})")

    # MF reference shares the test SNR bins of the mean-pool result.
    # It is the matched-filter DETECTION ceiling -- meaningless for glitch tasks.
    if args.task == "detect":
        centers = result["poolings"]["meanpool"]["efficiency"]["snr_centers"]
        result["mf_reference"] = {"snr_centers": centers, "efficiency": mf_reference(centers, args.fap)}

    _write_result(args, result)
    _plot_single_run(args, result)
    return result


# ===========================================================================
# Mode: finetune (full backbone + head, BCE, early stop on val AUC)
# ===========================================================================
@torch.no_grad()
def eval_finetune(model, loader, device):
    model.eval()
    scores, ys, snrs = [], [], []
    for x, y, snr in loader:
        logits = model(x.to(device))
        scores.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
        snrs.append(snr.numpy())
    scores, ys, snrs = map(np.concatenate, (scores, ys, snrs))
    return scores, ys, snrs


def run_finetune(args, config, device):
    max_length = config.dataset.t_samples
    data_root = args.data_root or config.dataset.lazy_data_root

    base = build_backbone(config, device, args.weights)
    model = DetectionModel(base, pooling=args.pooling).to(device)

    train_loader = make_loader(
        args.train_path, max_length, data_root, args.batch_size, args.num_workers,
        args.num_samples, shuffle=True, task=args.task,
    )
    val_loader = make_loader(
        args.val_path, max_length, data_root, args.batch_size, args.num_workers,
        args.num_samples, shuffle=False, task=args.task,
    )
    test_loader = make_loader(
        args.test_path, max_length, data_root, args.batch_size, args.num_workers,
        args.num_samples, shuffle=False, task=args.task,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    crit = nn.BCEWithLogitsLoss()

    # Checkpointing: `last` every epoch (resume after walltime kill), `best` on
    # val-AUC improvement (loaded for the final test). Both live in output_dir
    # so the PBS cleanup trap copies them back to /storage.
    last_path = os.path.join(args.output_dir, f"det_{args.label}_last.pth")
    best_path = os.path.join(args.output_dir, f"det_{args.label}_best.pth")

    start_epoch, best_val_auc, since_improve = 0, -1.0, 0
    if args.resume:
        if os.path.exists(last_path):
            ck = torch.load(last_path, map_location=device)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            start_epoch = ck["epoch"] + 1
            best_val_auc = ck["best_val_auc"]
            since_improve = ck["since_improve"]
            print(f"[finetune] resumed from epoch {ck['epoch']} "
                  f"(best val AUC {best_val_auc:.4f}, since_improve {since_improve}).")
        else:
            print(f"[finetune] WARNING: --resume given but {last_path} not found — "
                  "starting from scratch.")

    wandb_run = None
    if args.use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project="GraviBERT-Detection", name=f"det_{args.label}",
                id=f"det_{args.label}", resume="allow",
                config={"label": args.label, "pooling": args.pooling, "lr": args.lr,
                        "train_path": args.train_path, "weights": args.weights},
            )
        except Exception as e:
            print(f"W&B init failed ({e}); continuing without it.")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        for x, y, _ in train_loader:
            opt.zero_grad()
            logits = model(x.to(device))
            loss = crit(logits, y.to(device))
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_loader.dataset)

        val_scores, val_y, _ = eval_finetune(model, val_loader, device)
        val_auc = roc_auc_score(val_y, val_scores)
        print(f"[finetune] epoch {epoch}: train_loss={train_loss:.4f} val_auc={val_auc:.4f}")
        if wandb_run is not None:
            wandb_run.log({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc})

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            since_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            since_improve += 1

        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict(),
             "epoch": epoch, "best_val_auc": best_val_auc, "since_improve": since_improve},
            last_path,
        )

        if args.patience and since_improve >= args.patience:
            print(f"[finetune] early stop at epoch {epoch} (patience {args.patience}).")
            break

    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))

    scores, te_y, te_snr = eval_finetune(model, test_loader, device)
    test_auc = roc_auc_score(te_y, scores)
    snr_edges = np.arange(args.snr_min, args.snr_max + args.snr_step, args.snr_step)
    eff = efficiency_vs_snr(scores, te_y, te_snr, args.fap, snr_edges)
    fpr, tpr, _ = roc_curve(te_y, scores)
    print(f"[finetune] {args.label}: test AUC = {test_auc:.4f} (best val {best_val_auc:.4f})")

    n_train = len(train_loader.dataset) // 2  # positives count = label budget
    result = {
        "label": args.label, "mode": "finetune", "task": args.task, "weights": args.weights,
        "pooling": args.pooling, "label_budget": n_train,
        "test_auc": float(test_auc), "best_val_auc": float(best_val_auc),
        "efficiency": eff, "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "mf_reference": {
            "snr_centers": eff["snr_centers"],
            "efficiency": mf_reference(eff["snr_centers"], args.fap),
        },
    }
    if wandb_run is not None:
        wandb_run.summary["test_auc"] = float(test_auc)
        wandb_run.finish()

    _write_result(args, result)
    _plot_single_run(args, result)
    return result


# ===========================================================================
# Output helpers
# ===========================================================================
def _write_result(args, result):
    path = os.path.join(args.output_dir, f"detection_{args.label}_{result['task']}_{result['mode']}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {path}")


def _plot_single_run(args, result):
    fig, (ax_roc, ax_eff) = plt.subplots(1, 2, figsize=(11, 4.5))

    def _eff_block(eff, mf, tag):
        ax_eff.plot(eff["snr_centers"], eff["efficiency"], "o-", label=tag)
        if mf:
            ax_eff.plot(mf["snr_centers"], mf["efficiency"], "k--", alpha=0.6,
                        label="MF ceiling" if tag.endswith("meanpool") or result["mode"] == "finetune" else None)

    if result["mode"] == "probe":
        for pooling, d in result["poolings"].items():
            ax_roc.plot(d["roc"]["fpr"], d["roc"]["tpr"],
                        label=f"{pooling} (AUC {d['test_auc']:.3f})")
            _eff_block(d["efficiency"], result.get("mf_reference"), f"{result['label']}/{pooling}")
    else:
        d = result
        ax_roc.plot(d["roc"]["fpr"], d["roc"]["tpr"],
                    label=f"{d['pooling']} (AUC {d['test_auc']:.3f})")
        _eff_block(d["efficiency"], result.get("mf_reference"), f"{result['label']} (FT)")

    ax_roc.plot([0, 1], [0, 1], "k:", alpha=0.4)
    ax_roc.set_xlabel("false positive rate")
    ax_roc.set_ylabel("true positive rate")
    ax_roc.set_title(f"ROC — {result['label']} ({result['mode']})")
    ax_roc.legend(loc="lower right", fontsize=8)

    ax_eff.set_xlabel("injected SNR")
    ax_eff.set_ylabel(f"detection efficiency @ FAP={args.fap}")
    ax_eff.set_ylim(-0.02, 1.02)
    ax_eff.set_title("Efficiency vs SNR")
    ax_eff.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.output_dir, f"detection_{result['label']}_{result['task']}_{result['mode']}.{ext}"))
    plt.close(fig)


# ===========================================================================
# Mode: aggregate (combine per-run JSONs into table + cross-backbone plots)
# ===========================================================================
def run_aggregate(args):
    paths = sorted(glob.glob(os.path.join(args.output_dir, "detection_*_*.json")))
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    if not runs:
        print(f"No detection_*.json in {args.output_dir}")
        return

    # --- AUC table -------------------------------------------------------
    rows = []
    for r in runs:
        task = r.get("task", "detect")
        if r["mode"] == "probe":
            for pooling, d in r["poolings"].items():
                rows.append((task, r["label"], f"probe/{pooling}", "", d["test_auc"]))
        else:
            rows.append((task, r["label"], "finetune", r.get("label_budget", ""), r["test_auc"]))
    rows.sort(key=lambda t: (t[0], -t[4]))

    lines = ["# Detection probe — summary", "", "| task | backbone | regime | label budget | test AUC |",
             "|---|---|---|---|---|"]
    for task, label, regime, budget, auc in rows:
        lines.append(f"| {task} | {label} | {regime} | {budget} | {auc:.4f} |")
    md = os.path.join(args.output_dir, "detection_summary.md")
    with open(md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {md}")

    # --- AUC vs label budget (finetune transfer curve) -------------------
    all_runs = runs
    for task in sorted({r.get("task", "detect") for r in all_runs}):
        runs = [r for r in all_runs if r.get("task", "detect") == task]
        _aggregate_task_plots(args, runs, task)


def _aggregate_task_plots(args, runs, task):
    suffix = "" if task == "detect" else f"_{task}"
    ft = [r for r in runs if r["mode"] == "finetune" and r.get("label_budget")]
    if ft:
        by_init = {}
        for r in ft:
            init = r["label"].split("_ft")[0] if "_ft" in r["label"] else r["label"]
            by_init.setdefault(init, []).append((r["label_budget"], r["test_auc"]))
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for init, pts in sorted(by_init.items()):
            pts.sort()
            xs, ys = zip(*pts)
            ax.plot(xs, ys, "o-", label=init)
        ax.set_xscale("log")
        ax.set_xlabel("label budget (positives)")
        ax.set_ylabel("test AUC")
        ax.set_title("Full fine-tune: transfer vs label budget")
        ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.output_dir, f"auc_vs_labelbudget{suffix}.{ext}"))
        plt.close(fig)
        print(f"Wrote auc_vs_labelbudget.{{png,pdf}}")

    # --- Efficiency vs SNR overlay (all runs) ----------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    mf_done = False
    for r in runs:
        if r["mode"] == "probe":
            d = r["poolings"]["meanpool"]
            tag = f"{r['label']} probe/meanpool"
        else:
            d = r
            tag = f"{r['label']} FT"
        e = d["efficiency"]
        ax.plot(e["snr_centers"], e["efficiency"], "o-", alpha=0.8, label=tag)
        if not mf_done and r.get("mf_reference"):
            mf = r["mf_reference"]
            ax.plot(mf["snr_centers"], mf["efficiency"], "k--", label="MF ceiling")
            mf_done = True
    ax.set_xlabel("glitch SNR" if task != "detect" else "injected SNR")
    ax.set_ylabel("detection efficiency")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Efficiency vs SNR — {task}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.output_dir, f"efficiency_vs_snr{suffix}.{ext}"))
    plt.close(fig)
    print(f"Wrote efficiency_vs_snr{suffix}.{{png,pdf}}")


# ===========================================================================
# Main
# ===========================================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["probe", "finetune", "aggregate"], required=True)
    p.add_argument("--task", choices=sorted(TASKS), default="detect",
                   help="Classification task; glitch tasks need inject_glitches.py shards (run on p_glitch=1.0 indexes).")
    p.add_argument("--label", default="run", help="Tag for this backbone (e.g. random/ema/contrastive).")
    p.add_argument("--config", help="Path to a GraviBERTFlow config JSON (probe/finetune).")
    p.add_argument("--weights", default=None, help="best_pretrained_weights.pth; omit for random init.")
    p.add_argument("--train_path", default="data/splits_et_dataset_v3_300k/train.json")
    p.add_argument("--val_path", default="data/splits_et_dataset_v3_300k/val.json")
    p.add_argument("--test_path", default="data/splits_et_dataset_v3_300k/test.json")
    p.add_argument("--data_root", default="", help="Override lazy_data_root (e.g. $SCRATCHDIR/dataset).")
    p.add_argument("--output_dir", default="detection_probe_results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_samples", type=int, default=None,
                   help="Cap positives per split (smoke test). None = all.")
    p.add_argument("--seed", type=int, default=42)
    # probe
    p.add_argument("--bn_calibration_batches", type=int, default=50,
                   help="Recalibrate BN running stats on N shuffled train batches before "
                        "feature caching (random-init backbone only; 0 = off).")
    # finetune
    p.add_argument("--pooling", choices=list(POOLINGS), default="meanpool")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--resume", action="store_true",
                   help="Resume finetune from det_<label>_last.pth in output_dir.")
    p.add_argument("--use_wandb", action="store_true")
    # efficiency binning
    p.add_argument("--fap", type=float, default=0.01, help="False-alarm probability for efficiency.")
    p.add_argument("--snr_min", type=float, default=4.0)
    p.add_argument("--snr_max", type=float, default=36.0)
    p.add_argument("--snr_step", type=float, default=2.0)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    if args.mode == "aggregate":
        run_aggregate(args)
        return

    if not args.config:
        raise SystemExit("--config is required for probe/finetune modes.")
    device = torch.device(args.device)
    config = Config.load_json(args.config)
    print(f"Mode={args.mode} label={args.label} device={device} "
          f"weights={args.weights or 'RANDOM-INIT'}")

    t0 = time.time()
    if args.mode == "probe":
        run_probe(args, config, device)
    else:
        run_finetune(args, config, device)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
