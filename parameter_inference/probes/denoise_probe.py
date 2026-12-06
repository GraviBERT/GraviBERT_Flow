"""Denoising probe for GraviBERT backbones: noisy strain in, clean strain out.

Modes: probe (frozen backbone + linear ConvTranspose decoder), finetune (all
params; omit --weights for scratch), eval_baselines (zero / identity / wavelet),
pe_export (denoised test events -> compact shard for zero_shot_eval.py),
aggregate (summary table + figures), selftest (metric unit tests).
Headline metric is the PSD-weighted overlap (f >= 10 Hz), never raw MSE.
Design: denoising-experiment-plan.md. Runbook: denoising-experiment.md.
"""

import argparse
import contextlib
import csv
import glob
import json
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset

from config.config import Config
from dataset.lazy_dataset import LazyHDF5Dataset
from probes.detection_probe import DetectionModel, build_backbone, calibrate_bn, set_seed
from data_tools.inject_glitches import DF, DT, FREQS, FS, N_SAMPLES, PEAK_IDX, load_et_psd_grid, mf_sigma
from utils.common import get_cosine_schedule_with_warmup

ATTRS = ["target_snr", "mass1", "mass2"]
SNR_EDGES = np.arange(5, 40, 5)
WAVELETS, LEVELS, RULES = ("sym8", "db8", "coif5"), (5, 6, 7, 8), ("visu", "bayes")
METRIC_COLS = ["overlap", "rho_res", "rho_h", "snr_gain_db", "mse", "amp_ratio", "peak_err"]
OUT_SCALE = 1e-2  # clean strain x1e21 has RMS ~5e-3; keeps decoder weights O(0.1-1) for Adam


# ---------------------------------------------------------------- data / model
class DenoiseDataset(Dataset):
    def __init__(self, index_path, max_length, data_root="", num_samples=None):
        self.noisy = LazyHDF5Dataset(index_path, max_length, "noisy_signal_hp",
                                     target_keys=ATTRS, data_root=data_root)
        self.clean = LazyHDF5Dataset(index_path, max_length, "clean_signal_hp",
                                     targets=self.noisy.targets, data_root=data_root)
        self.n = len(self.noisy) if num_samples is None else min(len(self.noisy), num_samples)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x, attrs = self.noisy[idx]
        return x, self.clean[idx][0], attrs


def make_loader(path, max_length, args, shuffle):
    ds = DenoiseDataset(path, max_length, args.data_root, args.num_samples)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers)


class DenoiseModel(DetectionModel):
    def __init__(self, base, decoder="linear", decode_from="tokens", frozen=False, decoder_init="zeros"):
        super().__init__(base)
        del self.head
        self.decoder = nn.ConvTranspose1d(base.d_model, 1, kernel_size=24, stride=8, padding=8)
        if decoder_init == "zeros":
            nn.init.zeros_(self.decoder.weight)
            nn.init.zeros_(self.decoder.bias)
        # decoder_init == "random": keep PyTorch's default (Kaiming-uniform) initialisation
        self.refine = None if decoder == "linear" else nn.Sequential(
            nn.Conv1d(1, 16, 9, padding=4), nn.GELU(), nn.Conv1d(16, 1, 9, padding=4))
        self.decode_from, self.frozen = decode_from, frozen

    def backbone_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(("decoder", "refine"))]

    def features(self, x):
        with torch.no_grad() if self.frozen else contextlib.nullcontext():
            if self.decode_from == "cnn":
                return self.feature_extractor(x.unsqueeze(1))
            return self.extract_tokens(x)[:, 1:].transpose(1, 2)

    def forward(self, x):
        y = self.decoder(self.features(x))
        if self.refine is not None:
            y = y + self.refine(y)
        return y.squeeze(1) * OUT_SCALE

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            for m in (self.feature_extractor, self.projection, self.pos_encoder, self.transformer_encoder):
                m.eval()
        return self


def build_model(args, config, device):
    if args.weights:
        saved = torch.load(args.weights, map_location="cpu").get("encoding")
        used = config.wandb.hyperparameters.get("encoding", "sinusoidal").lower()
        if saved is not None and saved != used:
            raise ValueError(f"weights encoding={saved!r} but config uses {used!r}")
    base = build_backbone(config, device, args.weights)
    model = DenoiseModel(base, args.decoder, args.decode_from, frozen=args.mode == "probe",
                         decoder_init=getattr(args, "decoder_init", "zeros")).to(device)
    if model.frozen:
        for p in model.backbone_parameters():
            p.requires_grad_(False)
    return model


# ---------------------------------------------------------------- metrics
BAND = FREQS >= 10.0


def psd_inner(a, b, psd):
    fa, fb = np.fft.rfft(a, axis=-1) * DT, np.fft.rfft(b, axis=-1) * DT
    return 4.0 * DF * np.sum((fa[..., BAND] * np.conj(fb[..., BAND])).real / psd[BAND], axis=-1)


def event_metrics(yhat, y, x, psd):
    yhat, y, x = (np.asarray(a, dtype=np.float64) for a in (yhat, y, x))
    hh, yy, hy = psd_inner(yhat, yhat, psd), psd_inner(y, y, psd), psd_inner(yhat, y, psd)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "overlap": np.where(hh > 0, hy / np.sqrt(hh * yy), np.nan),
            "rho_res": np.sqrt(psd_inner(yhat - y, yhat - y, psd)),
            "rho_h": np.sqrt(yy),
            "snr_gain_db": 10 * np.log10(((x - y) ** 2).sum(-1) / ((yhat - y) ** 2).sum(-1)),
            "mse": ((yhat - y) ** 2).mean(-1),
            "amp_ratio": np.sqrt(hh / yy),
            "peak_err": np.abs(yhat).argmax(-1) - PEAK_IDX,
        }


def chirp_mass(m1, m2):
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def summarize(rows):
    o, ratio = rows["overlap"], rows["rho_res"] / rows["rho_h"]

    def block(m):
        return {"n": int(m.sum()), "mean_overlap": float(np.nanmean(o[m])),
                "median_overlap": float(np.nanmedian(o[m])),
                "frac_gt_0.9": float(np.nanmean(o[m] > 0.9)), "frac_gt_0.95": float(np.nanmean(o[m] > 0.95)),
                "median_rho_ratio": float(np.median(ratio[m])),
                "mean_snr_gain_db": float(np.mean(rows["snr_gain_db"][m])), "mean_mse": float(np.mean(rows["mse"][m]))}

    snr, mc = rows["target_snr"], chirp_mass(rows["mass1"], rows["mass2"])
    q = np.quantile(mc, np.linspace(0, 1, 6))
    out = block(np.ones(len(o), bool))
    out["by_snr"] = [dict(lo=float(lo), hi=float(hi), **block((snr >= lo) & (snr < hi)))
                     for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:]) if ((snr >= lo) & (snr < hi)).any()]
    out["by_mc"] = [dict(lo=float(lo), hi=float(hi), **block((mc >= lo) & (mc <= hi)))
                    for lo, hi in zip(q[:-1], q[1:])]
    return out


def evaluate(predict, loader, psd, n_examples=0):
    rows, ex = {k: [] for k in METRIC_COLS + ATTRS}, {"x": [], "y": [], "yhat": [], "attrs": []}
    for x, y, attrs in loader:
        yhat = predict(x, y)
        for k, v in event_metrics(yhat, y.numpy(), x.numpy(), psd).items():
            rows[k].append(v)
        for j, k in enumerate(ATTRS):
            rows[k].append(attrs[:, j].numpy())
        if sum(len(a) for a in ex["x"]) < n_examples:
            for k, v in zip(("x", "y", "yhat", "attrs"), (x.numpy(), y.numpy(), yhat, attrs.numpy())):
                ex[k].append(v)
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    ex = {k: np.concatenate(v)[:n_examples] for k, v in ex.items()} if n_examples else None
    return rows, ex


def torch_predict(model, device):
    @torch.no_grad()
    def predict(x, y=None):
        model.eval()
        return model(x.to(device)).cpu().numpy()
    return predict


# ---------------------------------------------------------------- classical baselines
def signal_psd(y):
    return 2.0 * DF * np.abs(np.fft.rfft(y, axis=-1) * DT) ** 2


def apply_filter(x, H):
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * H, n=N_SAMPLES, axis=-1)


def bandpass(x, lo=10.0, hi=300.0):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos"), x, axis=-1)


def whiten(a, asd, inverse=False):
    return np.fft.irfft(np.fft.rfft(a, axis=-1) * (asd if inverse else 1.0 / asd), n=N_SAMPLES, axis=-1)


def wavelet_denoise(x, wavelet, level, rule):
    import pywt
    out = np.empty_like(x)
    for i, xi in enumerate(x):
        c = pywt.wavedec(xi, wavelet, level=level)
        sigma = np.median(np.abs(c[-1])) / 0.6745
        for j in range(1, len(c)):
            if rule == "visu":
                lam = sigma * np.sqrt(2 * np.log(len(xi)))
            else:
                sx = np.sqrt(max(np.var(c[j]) - sigma ** 2, 0.0))
                lam = sigma ** 2 / sx if sx > 0 else np.abs(c[j]).max()
            c[j] = pywt.threshold(c[j], lam, "soft")
        out[i] = pywt.waverec(c, wavelet)[:len(xi)]
    return out


def wavelet_predictor(w, l, r, asd=None):
    if asd is None:
        return lambda x, y=None: wavelet_denoise(x.numpy(), w, l, r)
    return lambda x, y=None: whiten(wavelet_denoise(whiten(x.numpy(), asd), w, l, r), asd, inverse=True)


def select_wavelet(args, loader, psd, asd=None, tag="wavelet"):
    if args.wavelet and args.level and args.threshold_rule:
        return args.wavelet, args.level, args.threshold_rule
    best = None
    for w in WAVELETS:
        for l in LEVELS:
            for r in RULES:
                rows, _ = evaluate(wavelet_predictor(w, l, r, asd), loader, psd)
                score = float(np.nanmean(rows["overlap"]))
                print(f"[{tag}] {w} L{l} {r}: val mean overlap {score:.4f}")
                if best is None or score > best[0]:
                    best = (score, w, l, r)
    print(f"[{tag}] selected {best[1:]} (val mean overlap {best[0]:.4f})")
    return best[1:]


# ---------------------------------------------------------------- outputs
def write_outputs(args, label, regime, rows, ex, extra=None):
    result = {"label": label, "mode": regime, "init": label.split("_")[0], "weights": args.weights,
              "decoder": args.decoder, "decode_from": args.decode_from, "seed": args.seed,
              "n_test": int(len(rows["overlap"])), **(extra or {}), "metrics": summarize(rows)}
    path = os.path.join(args.output_dir, f"denoise_{label}_{regime}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.output_dir, f"den_{label}_per_event.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx"] + ATTRS + METRIC_COLS)
        w.writerows(zip(range(len(rows["overlap"])), *(rows[k] for k in ATTRS + METRIC_COLS)))
    if ex is not None:
        np.savez_compressed(os.path.join(args.output_dir, f"den_{label}_examples.npz"), **ex)
    m = result["metrics"]
    print(f"[{label}] mean overlap {m['mean_overlap']:.4f} median {m['median_overlap']:.4f} "
          f"frac>0.9 {m['frac_gt_0.9']:.3f} median rho_res/rho_h {m['median_rho_ratio']:.3f} "
          f"SNR gain {m['mean_snr_gain_db']:.2f} dB -> {path}")
    return result


# ---------------------------------------------------------------- train (probe / finetune)
def val_mse(model, loader, device):
    model.eval()
    se, se0, n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, _ in loader:
            yhat = model(x.to(device)).cpu()
            se, se0, n = se + ((yhat - y) ** 2).sum().item(), se0 + (y ** 2).sum().item(), n + y.numel()
    return se / n, se0 / n


def run_train(args, config, device):
    L = config.dataset.t_samples
    args.data_root = args.data_root or config.dataset.lazy_data_root
    train_loader = make_loader(args.train_path, L, args, shuffle=True)
    val_loader = make_loader(args.val_path, L, args, shuffle=False)
    test_loader = make_loader(args.test_path, L, args, shuffle=False)
    psd = load_et_psd_grid(args.psd_file)
    model = build_model(args, config, device)
    if model.frozen and args.weights is None and args.bn_calibration_batches:
        calibrate_bn(model, train_loader, device, args.bn_calibration_batches)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(train_loader)
    sched = None if model.frozen else get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
    print(f"[{args.mode}] trainable params {sum(p.numel() for p in params):,} "
          f"train {len(train_loader.dataset)} val {len(val_loader.dataset)} test {len(test_loader.dataset)}")

    last_path = os.path.join(args.output_dir, f"den_{args.label}_last.pth")
    best_path = os.path.join(args.output_dir, f"den_{args.label}_best.pth")
    start, best, since = 0, float("inf"), 0
    if args.resume:
        if os.path.exists(last_path):
            ck = torch.load(last_path, map_location=device)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            if sched is not None:
                sched.load_state_dict(ck["scheduler"])
            start, best, since = ck["epoch"] + 1, ck["best"], ck["since"]
            print(f"[{args.mode}] resumed from epoch {ck['epoch']} (best val MSE {best:.4e}).")
        else:
            print(f"[{args.mode}] WARNING: --resume given but {last_path} missing - fresh start.")

    wb = None
    if args.use_wandb:
        try:
            import wandb
            wb = wandb.init(project="GraviBERT-Denoise", name=f"den_{args.label}", id=f"den_{args.label}",
                            resume="allow", config=vars(args))
        except Exception as e:
            print(f"W&B init failed ({e}); continuing without it.")

    for epoch in range(start, args.epochs):
        model.train()
        running = 0.0
        for x, y, _ in train_loader:
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(x.to(device)), y.to(device))
            loss.backward()
            if not model.frozen:
                nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            opt.step()
            if sched is not None:
                sched.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_loader.dataset)
        v, v0 = val_mse(model, val_loader, device)
        print(f"[{args.mode}] epoch {epoch}: train_mse={train_loss:.4e} val_mse={v:.4e} "
              f"(zero-output val_mse={v0:.4e}, ratio {v / v0:.3f})")
        if wb is not None:
            wb.log({"epoch": epoch, "train_mse": train_loss, "val_mse": v, "val_mse_over_zero": v / v0})
        if v < best:
            best, since = v, 0
            torch.save(model.state_dict(), best_path)
        else:
            since += 1
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict() if sched else None,
                    "epoch": epoch, "best": best, "since": since}, last_path)
        if args.patience and since >= args.patience:
            print(f"[{args.mode}] early stop at epoch {epoch}.")
            break

    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    rows, ex = evaluate(torch_predict(model, device), test_loader, psd, args.n_examples)
    result = write_outputs(args, args.label, args.mode, rows, ex,
                           {"label_budget": len(train_loader.dataset), "best_val_mse": best})
    if wb is not None:
        wb.summary.update({k: v for k, v in result["metrics"].items() if not isinstance(v, list)})
        wb.finish()


# ---------------------------------------------------------------- baselines
def run_baselines(args, config):
    L = config.dataset.t_samples
    args.data_root = args.data_root or config.dataset.lazy_data_root
    psd = load_et_psd_grid(args.psd_file)
    test_loader = make_loader(args.test_path, L, args, shuffle=False)
    n_val = args.num_samples
    args.num_samples = min(n_val or args.wavelet_select_n, args.wavelet_select_n)
    val_loader = make_loader(args.val_path, L, args, shuffle=False)
    args.num_samples = n_val

    psd_scaled = psd * 1e42  # data are strain x1e21
    asd = np.sqrt(psd_scaled)
    s_pop = np.zeros(N_SAMPLES // 2 + 1)
    n_pop = 0
    for _, y, _ in val_loader:
        s_pop += signal_psd(y.numpy()).sum(0)
        n_pop += len(y)
    s_pop /= n_pop
    H_pop = s_pop / (s_pop + psd_scaled)
    print(f"[wiener] population signal PSD from {n_pop} val events; max H {H_pop.max():.3f} "
          f"at {FREQS[H_pop.argmax()]:.1f} Hz")

    w, l, r = select_wavelet(args, val_loader, psd)
    ww, wl, wr = select_wavelet(args, val_loader, psd, asd=asd, tag="wavelet_white")
    baselines = {
        "zero": (lambda x, y=None: np.zeros_like(x.numpy()), {}),
        "identity": (lambda x, y=None: x.numpy(), {}),
        "bandpass": (lambda x, y=None: bandpass(x.numpy()), {"band_hz": [10.0, 300.0]}),
        "wiener": (lambda x, y=None: apply_filter(x.numpy(), H_pop), {"signal_psd_events": n_pop}),
        "wiener_oracle": (lambda x, y: apply_filter(
            x.numpy(), signal_psd(y.numpy()) / (signal_psd(y.numpy()) + psd_scaled)), {"oracle": True}),
        "wavelet": (wavelet_predictor(w, l, r), {"wavelet": w, "level": l, "threshold_rule": r}),
        "wavelet_white": (wavelet_predictor(ww, wl, wr, asd),
                          {"wavelet": ww, "level": wl, "threshold_rule": wr}),
    }
    for name, (fn, extra) in baselines.items():
        rows, ex = evaluate(fn, test_loader, psd, args.n_examples)
        write_outputs(args, name, "baseline", rows, ex, extra)


# ---------------------------------------------------------------- pe_export
def run_pe_export(args, config, device):
    L = config.dataset.t_samples
    args.data_root = args.data_root or config.dataset.lazy_data_root
    args.num_samples = args.pe_export_n
    loader = make_loader(args.test_path, L, args, shuffle=False)
    model = build_model(args, config, device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    predict = torch_predict(model, device)

    out_dir = os.path.join(args.pe_export_dir, args.label)
    os.makedirs(out_dir, exist_ok=True)
    shard_rel = os.path.join(args.label, "waveforms_denoised_000.h5")
    shard_path = os.path.join(args.pe_export_dir, shard_rel)
    if os.path.exists(shard_path):
        raise FileExistsError(f"{shard_path} exists; pe_export never overwrites.")
    entries = loader.dataset.noisy._entries
    written, i = [], 0
    with h5py.File(shard_path, "w") as out:
        for x, _, _ in loader:
            yhat = predict(x)
            for k in range(len(x)):
                e = entries[i]
                with h5py.File(e["shard"], "r") as src:
                    g = out.create_group(e["group"])
                    g.create_dataset("noisy_signal_hp", data=(yhat[k] / 1e21).astype(np.float32),
                                     compression="gzip", compression_opts=1)
                    for a, v in src[e["group"]].attrs.items():
                        g.attrs[a] = v
                written.append({"shard": shard_rel, "group": e["group"]})
                i += 1
    index = {"entries": written, "source_dir": args.pe_export_source_dir or os.path.abspath(args.pe_export_dir)}
    index_path = os.path.join(args.pe_export_dir, f"denoised_{args.label}.json")
    with open(index_path, "w") as f:
        json.dump(index, f)
    print(f"[pe_export] {len(written)} events -> {shard_path}; index {index_path}")


# ---------------------------------------------------------------- aggregate
def run_aggregate(args):
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.output_dir, "denoise_*.json")))]
    if not runs:
        print(f"No denoise_*.json in {args.output_dir}")
        return
    lines = ["# Denoising probe - summary", "",
             "| label | regime | init | budget | mean O | median O | O>0.9 | O>0.95 | med rho_res/rho_h | SNR gain [dB] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: -r["metrics"]["mean_overlap"]):
        m = r["metrics"]
        lines.append(f"| {r['label']} | {r['mode']} | {r['init']} | {r.get('label_budget', '')} | "
                     f"{m['mean_overlap']:.4f} | {m['median_overlap']:.4f} | {m['frac_gt_0.9']:.3f} | "
                     f"{m['frac_gt_0.95']:.3f} | {m['median_rho_ratio']:.3f} | {m['mean_snr_gain_db']:.2f} |")
    lines += ["", "## Mean overlap by SNR bin", "", "| label | " + " | ".join(
        f"{b['lo']:.0f}-{b['hi']:.0f}" for b in runs[0]["metrics"]["by_snr"]) + " |",
              "|---|" + "---|" * len(runs[0]["metrics"]["by_snr"])]
    for r in runs:
        lines.append(f"| {r['label']} | " + " | ".join(f"{b['mean_overlap']:.3f}" for b in r["metrics"]["by_snr"]) + " |")
    md = os.path.join(args.output_dir, "denoise_summary.md")
    with open(md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines) + f"\n\nWrote {md}")

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(args.output_dir, f"{name}.{ext}"))
        plt.close(fig)

    for key, ylabel, name in (("mean_overlap", "mean overlap", "overlap_vs_snr"),
                              ("median_rho_ratio", "median rho_res / rho_h", "rho_ratio_vs_snr")):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, regime in zip(axes, ("probe", "finetune")):
            for r in runs:
                if r["mode"] in (regime, "baseline") and r["label"] != "zero":
                    b = r["metrics"]["by_snr"]
                    ax.plot([0.5 * (d["lo"] + d["hi"]) for d in b], [d[key] for d in b], marker="o",
                            ls="--" if r["mode"] == "baseline" else "-", label=r["label"])
            ax.set_xlabel("injected SNR")
            ax.set_title(regime)
            ax.legend(fontsize=7)
        axes[0].set_ylabel(ylabel)
        save(fig, name)

    ft = [r for r in runs if r["mode"] == "finetune"]
    if ft:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for init in sorted({r["init"] for r in ft}):
            pts = sorted((r["label_budget"], r["metrics"]["mean_overlap"]) for r in ft if r["init"] == init)
            ax.plot(*zip(*pts), "o-", label=init)
        for r in runs:
            if r["mode"] == "probe":
                ax.axhline(r["metrics"]["mean_overlap"], ls=":", label=f"{r['label']} (frozen)")
        ax.set_xscale("log")
        ax.set_xlabel("label budget")
        ax.set_ylabel("mean overlap (test)")
        ax.legend(fontsize=7)
        save(fig, "overlap_vs_labelbudget")

    gallery = args.gallery_label or (max(ft, key=lambda r: r["metrics"]["mean_overlap"])["label"] if ft else None)
    ex_path = gallery and os.path.join(args.output_dir, f"den_{gallery}_examples.npz")
    wav_path = os.path.join(args.output_dir, "den_wavelet_examples.npz")
    if ex_path and os.path.exists(ex_path):
        ex = np.load(ex_path)
        wav = np.load(wav_path)["yhat"] if os.path.exists(wav_path) else None
        t = np.arange(N_SAMPLES) * DT
        fig, axes = plt.subplots(3, 1, figsize=(10, 9))
        for ax, target in zip(axes, (8, 15, 30)):
            i = int(np.argmin(np.abs(ex["attrs"][:, 0] - target)))
            sl = slice(PEAK_IDX - 2048, PEAK_IDX + 256)
            ax.plot(t[sl], ex["x"][i][sl], color="0.8", lw=0.5, label="noisy")
            ax.plot(t[sl], ex["y"][i][sl], "k", lw=1, label="clean")
            ax.plot(t[sl], ex["yhat"][i][sl], "C3", lw=1, label=gallery)
            if wav is not None:
                ax.plot(t[sl], wav[i][sl], "C0", lw=0.8, alpha=0.7, label="wavelet")
            ax.set_title(f"SNR {ex['attrs'][i, 0]:.1f}")
            ax.legend(fontsize=7, loc="upper left")
        axes[-1].set_xlabel("t [s]")
        save(fig, "waveform_gallery")
    print("Wrote figures.")


# ---------------------------------------------------------------- selftest
def selftest(args):
    psd = load_et_psd_grid(args.psd_file)
    rng = np.random.default_rng(0)
    g = rng.standard_normal((3, N_SAMPLES))
    assert np.allclose(np.sqrt(psd_inner(g, g, psd)), [mf_sigma(gi, psd) for gi in g], rtol=1e-12)
    m = event_metrics(g, g, g + 1, psd)
    assert np.allclose(m["overlap"], 1.0) and np.allclose(event_metrics(-g, g, g, psd)["overlap"], -1.0)
    n = rng.standard_normal((3, N_SAMPLES))
    assert np.allclose(event_metrics(g + n, g, g + n, psd)["rho_res"], np.sqrt(psd_inner(n, n, psd)))
    z = event_metrics(np.zeros_like(g), g, g + n, psd)
    assert np.all(np.isnan(z["overlap"])) and np.allclose(z["rho_res"], z["rho_h"])
    dec = nn.ConvTranspose1d(256, 1, 24, stride=8, padding=8)
    assert dec(torch.zeros(2, 256, 2048)).shape == (2, 1, N_SAMPLES) and sum(p.numel() for p in dec.parameters()) == 6145
    x = rng.standard_normal((2, N_SAMPLES))
    assert wavelet_denoise(x, "sym8", 6, "visu").shape == x.shape
    print("selftest OK")


# ---------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True,
                   choices=["probe", "finetune", "eval_baselines", "pe_export", "aggregate", "selftest"])
    p.add_argument("--label", default="run")
    p.add_argument("--config", default="configurations/config_log_pretrained_ema.json")
    p.add_argument("--weights", default=None, help="best_pretrained_weights.pth; omit for random init.")
    p.add_argument("--decoder", choices=["linear", "conv"], default="linear")
    p.add_argument("--decoder_init", choices=["zeros", "random"], default="zeros",
                   help="Decoder initialisation: zeros (default, as in the cluster runs) or PyTorch random.")
    p.add_argument("--decode_from", choices=["tokens", "cnn"], default="tokens")
    p.add_argument("--train_path", default="data/splits_et_dataset_v3_300k/train_100000.json")
    p.add_argument("--val_path", default="data/splits_et_dataset_v3_300k/val.json")
    p.add_argument("--test_path", default="data/splits_et_dataset_v3_300k/test.json")
    p.add_argument("--data_root", default="")
    p.add_argument("--output_dir", default="denoise_results")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_samples", type=int, default=None, help="Cap events per split (smoke test).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--psd_file", default="ETB_PSD.txt")
    p.add_argument("--n_examples", type=int, default=200)
    p.add_argument("--bn_calibration_batches", type=int, default=50)
    p.add_argument("--epochs", type=int, default=None, help="Default 15 (probe) / 30 (finetune).")
    p.add_argument("--lr", type=float, default=None, help="Default 1e-3 (probe) / 1e-4 (finetune).")
    p.add_argument("--patience", type=int, default=None, help="Default 5 (probe) / 8 (finetune).")
    p.add_argument("--max_grad_norm", type=float, default=5.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wavelet", default=None)
    p.add_argument("--level", type=int, default=None)
    p.add_argument("--threshold_rule", choices=list(RULES), default=None)
    p.add_argument("--wavelet_select_n", type=int, default=2000, help="Val events used to pick the wavelet.")
    p.add_argument("--checkpoint", default=None, help="pe_export: den_<label>_best.pth to load.")
    p.add_argument("--pe_export_n", type=int, default=3000)
    p.add_argument("--pe_export_dir", default="data/denoised_pe_export")
    p.add_argument("--pe_export_source_dir", default="", help="source_dir written into the index (storage path).")
    p.add_argument("--gallery_label", default=None)
    args = p.parse_args()
    probe = args.mode == "probe"
    args.epochs = args.epochs or (15 if probe else 30)
    args.lr = args.lr or (1e-3 if probe else 1e-4)
    args.patience = args.patience if args.patience is not None else (5 if probe else 8)
    return args


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    if args.mode == "selftest":
        return selftest(args)
    if args.mode == "aggregate":
        return run_aggregate(args)
    config = Config.load_json(args.config)
    device = torch.device(args.device)
    print(f"Mode={args.mode} label={args.label} device={device} weights={args.weights or 'RANDOM-INIT'}")
    t0 = time.time()
    if args.mode == "eval_baselines":
        run_baselines(args, config)
    elif args.mode == "pe_export":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required for pe_export.")
        run_pe_export(args, config, device)
    else:
        run_train(args, config, device)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
