"""Untrained denoising readout: frozen backbone + RANDOM, NEVER-TRAINED ConvTranspose head.

Pure inference. No optimizer, no backward pass, no BatchNorm recalibration:
a noisy waveform goes in, one waveform comes out, for several backbones
(EMA / contrastive pretrained, fine-tuned Teacher, random init) and several
random head seeds. The question is whether a random linear readout of the
frozen features already resembles the clean signal (it is not expected to).

Example (CPU):
    python -m probes.denoise_random_head --config configurations/config_log_pretrained_ema.json \
        --test_path data/splits_et_dataset_v3_300k/test.json --data_root data/et_dataset_v3_300k \
        --ema  experiments/pretrain_ema/best_pretrained_weights.pth \
        --contrastive experiments/pretrain_contrastive/best_pretrained_weights.pth \
        --teacher experiments/IPhenom_300k_dataset_pretrained_EMA_log/best.pth \
        --output_dir denoise_results/random_head
"""

import argparse
import hashlib
import json
import os
import time

import h5py
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.config import Config
from dataset.lazy_dataset import _resolve_shard_paths
from probes.denoise_probe import ATTRS, OUT_SCALE, DenoiseModel, event_metrics
from probes.detection_probe import build_backbone, set_seed
from data_tools.inject_glitches import FS, PEAK_IDX, load_et_psd_grid

BACKBONE_PREFIXES = ("feature_extractor", "projection", "transformer_encoder", "pos_encoder")


# ---------------------------------------------------------------- data
def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_entries(index_path, data_root):
    with open(index_path) as f:
        index = json.load(f)
    return _resolve_shard_paths(index["entries"], index.get("source_dir", ""), data_root)


def scan_attrs(entries):
    """target_snr, mass1, mass2 for every entry (grouped by shard, one open per shard)."""
    out = np.full((len(entries), len(ATTRS)), np.nan, dtype=np.float64)
    by_shard = {}
    for i, e in enumerate(entries):
        by_shard.setdefault(e["shard"], []).append((i, e["group"]))
    for shard, items in by_shard.items():
        with h5py.File(shard, "r") as f:
            for i, g in items:
                out[i] = [float(f[g].attrs[k]) for k in ATTRS]
    return out


def read_event(entry, max_length):
    """Same preprocessing as LazyHDF5Dataset: * 1e21, float32, front-truncate if longer."""
    with h5py.File(entry["shard"], "r") as f:
        g = f[entry["group"]]
        x = np.asarray(g["noisy_signal_hp"], dtype=np.float64) * 1e21
        y = np.asarray(g["clean_signal_hp"], dtype=np.float64) * 1e21
        attrs = {k: float(g.attrs[k]) for k in ATTRS}
    if len(x) > max_length:
        x, y = x[-max_length:], y[-max_length:]
    assert len(x) == max_length == len(y), (len(x), max_length)
    return x.astype(np.float32), y.astype(np.float32), attrs


# ---------------------------------------------------------------- backbones
def load_teacher_backbone(base, ckpt_path):
    """Copy the backbone submodules (and cls_token) out of a fine-tuned GraviBERTFlow best.pth."""
    sd = torch.load(ckpt_path, map_location="cpu")
    if "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    for name in BACKBONE_PREFIXES:
        sub = {k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + ".")}
        if not sub:
            print(f"  [teacher] no keys for {name} (deterministic buffer?) - left as built")
            continue
        if name == "pos_encoder":
            # sinusoidal encoders save 'pe' as a non-persistent buffer: verify it matches the rebuilt one
            built = getattr(base.pos_encoder, "pe", None)
            if built is not None and "pe" in sub and built.shape == sub["pe"].shape:
                print(f"  [teacher] pos_encoder.pe saved vs rebuilt: max|diff| {float((built - sub['pe']).abs().max()):.2e}")
            base.pos_encoder.load_state_dict(sub, strict=False)
            continue
        getattr(base, name).load_state_dict(sub, strict=True)
    base.cls_token.data.copy_(sd["cls_token"])
    n_head = sum(v.numel() for k, v in sd.items() if not k.startswith(BACKBONE_PREFIXES + ("cls_token",)))
    print(f"  [teacher] backbone + cls_token loaded strictly; {n_head:,} flow-head parameters ignored")
    return base


def build_backbones(args, config, device):
    specs = [("ema", args.ema), ("contrastive", args.contrastive), ("teacher", args.teacher), ("random", None)]
    out = {}
    for label, path in specs:
        if label != "random" and not path:
            continue
        print(f"== backbone '{label}': {path or 'random init (no weights, BN stats at init values)'}")
        if path:
            print(f"  md5 {md5(path)}")
        if label == "teacher":
            base = load_teacher_backbone(build_backbone(config, device, None), path)
        else:
            base = build_backbone(config, device, path)
        model = DenoiseModel(base, "linear", "tokens", True).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        out[label] = model
    return out


# ---------------------------------------------------------------- analysis
def decompose(yhat, y, x):
    """Least squares yhat ~ a*clean + b*noise: how much of the output is signal vs noise."""
    n = x - y
    A = np.stack([y, n], axis=1)
    coef, *_ = np.linalg.lstsq(A, yhat, rcond=None)
    fit = A @ coef
    ss = float(np.sum(yhat ** 2))
    return {"coef_clean": float(coef[0]), "coef_noise": float(coef[1]),
            "r2_clean_plus_noise": float(1 - np.sum((yhat - fit) ** 2) / ss) if ss > 0 else float("nan"),
            "corr_clean": float(np.corrcoef(yhat, y)[0, 1]), "corr_noise": float(np.corrcoef(yhat, n)[0, 1]),
            "corr_input": float(np.corrcoef(yhat, x)[0, 1])}


def one_row(yhat, y, x, psd):
    m = {k: float(np.asarray(v).ravel()[0]) for k, v in event_metrics(yhat[None], y[None], x[None], psd).items()}
    m.update(decompose(yhat.astype(np.float64), y.astype(np.float64), x.astype(np.float64)))
    m["rms_out_over_clean"] = float(yhat.std() / max(y.std(), 1e-12))
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configurations/config_log_pretrained_ema.json")
    ap.add_argument("--test_path", default="data/splits_et_dataset_v3_300k/test.json")
    ap.add_argument("--data_root", default="")
    ap.add_argument("--ema", default=None, help="best_pretrained_weights.pth of the EMA pretrain")
    ap.add_argument("--contrastive", default=None, help="best_pretrained_weights.pth of the contrastive pretrain")
    ap.add_argument("--teacher", default=None, help="best.pth of the fine-tuned Teacher flow model")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 271], help="random-head seeds")
    ap.add_argument("--snr_pick", type=float, nargs="+", default=[30.0, 15.0],
                    help="one event per value: the scanned test event with target_snr closest to it")
    ap.add_argument("--scan", type=int, default=400, help="how many leading test entries to scan for the pick")
    ap.add_argument("--psd_file", default="ETB_PSD.txt")
    ap.add_argument("--output_dir", default="denoise_results/random_head")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("PBS_NCPUS", os.environ.get("OMP_NUM_THREADS", 4))))
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    os.makedirs(args.output_dir, exist_ok=True)
    config = Config.load_json(args.config)
    device = torch.device(args.device)
    L = config.dataset.t_samples
    psd = load_et_psd_grid(args.psd_file)
    print(f"threads {torch.get_num_threads()}  device {device}  window {L} samples  "
          f"NO optimizer / NO backward / NO BN recalibration")

    # ---- events
    entries = load_entries(args.test_path, args.data_root)
    t0 = time.time()
    scanned = entries[:args.scan]
    attrs = scan_attrs(scanned)
    print(f"scanned {len(scanned)} test entries in {time.time() - t0:.1f} s "
          f"(SNR {attrs[:, 0].min():.1f}-{attrs[:, 0].max():.1f})")
    picks = []
    for target in args.snr_pick:
        i = int(np.argmin(np.abs(attrs[:, 0] - target)))
        if i not in picks:
            picks.append(i)
    events = []
    for i in picks:
        x, y, a = read_event(scanned[i], L)
        events.append({"index": i, "entry": scanned[i], "attrs": a, "x": x, "y": y})
        print(f"event test[{i}] {os.path.basename(scanned[i]['shard'])}:{scanned[i]['group']}  "
              f"SNR {a['target_snr']:.1f}  m1 {a['mass1']:.1f}  m2 {a['mass2']:.1f}  "
              f"rms noisy {x.std():.3f}  rms clean {y.std():.4f}  peak idx {int(np.abs(y).argmax())}")

    # ---- backbones
    models = build_backbones(args, config, device)

    # ---- forward: features once per backbone/event, then every random head on top
    rows, store = [], {}
    for ev in events:
        xt = torch.from_numpy(ev["x"])[None].to(device)
        store[f"x/{ev['index']}"] = ev["x"]; store[f"y/{ev['index']}"] = ev["y"]
        rows.append({"event": ev["index"], "backbone": "identity(noisy input)", "seed": None,
                     **one_row(ev["x"], ev["y"], ev["x"], psd)})
        for label, model in models.items():
            with torch.no_grad():
                t0 = time.time()
                feat = model.features(xt)
                t_feat = time.time() - t0
            for seed in args.seeds:
                set_seed(seed)
                model.decoder.reset_parameters()      # PyTorch default (Kaiming-uniform) init, fresh per seed
                with torch.no_grad():
                    yhat = (model.decoder(feat).squeeze(1) * OUT_SCALE)[0].cpu().numpy()
                store[f"yhat/{ev['index']}/{label}/{seed}"] = yhat
                r = {"event": ev["index"], "backbone": label, "seed": seed, **one_row(yhat, ev["y"], ev["x"], psd)}
                rows.append(r)
                print(f"  ev {ev['index']:>4} {label:<12} seed {seed:>4}  overlap {r['overlap']:+.3f}  "
                      f"corr(clean) {r['corr_clean']:+.3f}  corr(noise) {r['corr_noise']:+.3f}  "
                      f"rms out/clean {r['rms_out_over_clean']:.2f}  peak_err {int(r['peak_err']):+d}  "
                      f"[features {t_feat:.1f} s]")

    # ---- outputs
    np.savez_compressed(os.path.join(args.output_dir, "random_head_examples.npz"), **store)
    meta = {"config": args.config, "test_path": args.test_path, "seeds": args.seeds,
            "weights": {k: v for k, v in (("ema", args.ema), ("contrastive", args.contrastive), ("teacher", args.teacher)) if v},
            "events": [{"index": e["index"], "entry": e["entry"], "attrs": e["attrs"]} for e in events],
            "out_scale": OUT_SCALE, "protocol": "frozen backbone, ConvTranspose1d(d_model->1,k=24,s=8) head with "
                                                "PyTorch default init, no training of any kind"}
    with open(os.path.join(args.output_dir, "random_head_metrics.json"), "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)

    # markdown summary
    lines = ["# Frozen backbone + random untrained head (pure inference)", "",
             f"seeds {args.seeds}; overlap = PSD-weighted (f>=10 Hz) normalised inner product with the clean h+; "
             "corr = time-domain Pearson correlation of the output with the clean signal / the noise (x-y).", ""]
    for ev in events:
        a = ev["attrs"]
        lines += [f"## test[{ev['index']}]  SNR {a['target_snr']:.1f}, m1 {a['mass1']:.1f}, m2 {a['mass2']:.1f}", "",
                  "| backbone | seed | overlap | corr clean | corr noise | rms out/clean | peak err [samples] |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["event"] == ev["index"]:
                lines.append(f"| {r['backbone']} | {r['seed'] if r['seed'] is not None else '-'} | {r['overlap']:+.3f} | "
                             f"{r['corr_clean']:+.3f} | {r['corr_noise']:+.3f} | {r['rms_out_over_clean']:.2f} | {int(r['peak_err']):+d} |")
        lines.append("")
    with open(os.path.join(args.output_dir, "random_head_summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))

    # ---- figures
    labels = list(models)
    t = np.arange(L) / FS
    zoom = slice(PEAK_IDX - int(0.35 * FS), PEAK_IDX + int(0.10 * FS))
    colors = ["C1", "C2", "C4"]
    fig, axes = plt.subplots(len(events), 1 + len(labels), figsize=(4.0 * (1 + len(labels)), 3.1 * len(events)), squeeze=False)
    for r_, ev in enumerate(events):
        x, y, a = ev["x"], ev["y"], ev["attrs"]
        ax = axes[r_, 0]
        ax.plot(t[zoom], x[zoom], color="0.75", lw=0.6, label="noisy input")
        ax.plot(t[zoom], y[zoom], color="k", lw=1.0, label="clean h+")
        ax.set_title(f"test[{ev['index']}]: SNR {a['target_snr']:.1f}, m1 {a['mass1']:.0f}, m2 {a['mass2']:.0f}", fontsize=9)
        ax.set_ylabel("strain x1e21"); ax.legend(fontsize=7, loc="upper left")
        for c, label in enumerate(labels, start=1):
            ax = axes[r_, c]
            ax.plot(t[zoom], y[zoom] / y[zoom].std(), color="k", lw=1.0, label="clean (unit rms)")
            txt = []
            for s_, seed in enumerate(args.seeds):
                yh = store[f"yhat/{ev['index']}/{label}/{seed}"]
                ax.plot(t[zoom], yh[zoom] / max(yh[zoom].std(), 1e-12), color=colors[s_ % len(colors)], lw=0.6, alpha=0.8,
                        label=f"random head, seed {seed}")
                rr = next(r for r in rows if r["event"] == ev["index"] and r["backbone"] == label and r["seed"] == seed)
                txt.append(f"s{seed}: ovl {rr['overlap']:+.2f}, corr {rr['corr_clean']:+.2f}")
            ax.text(0.02, 0.03, "\n".join(txt), transform=ax.transAxes, fontsize=7, va="bottom")
            if r_ == 0:
                ax.set_title(f"{label} backbone (frozen) + random head", fontsize=9)
            if r_ == 0 and c == 1:
                ax.legend(fontsize=6, loc="upper left")
            ax.set_ylabel("unit rms (zoom)")
    for ax in axes[-1]:
        ax.set_xlabel("t [s] (zoom around merger)")
    fig.suptitle("Frozen backbone + RANDOM ConvTranspose head, NO training: output vs clean signal "
                 "(outputs rms-normalised; raw amplitude in the table)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(args.output_dir, "random_head_gallery.png"), dpi=130)
    fig.savefig(os.path.join(args.output_dir, "random_head_gallery.pdf"))

    # full-window view, first seed, raw amplitude
    fig, axes = plt.subplots(len(events), 1 + len(labels), figsize=(4.0 * (1 + len(labels)), 2.6 * len(events)), squeeze=False)
    for r_, ev in enumerate(events):
        axes[r_, 0].plot(t, ev["x"], color="0.75", lw=0.4); axes[r_, 0].plot(t, ev["y"], color="k", lw=0.8)
        axes[r_, 0].set_title(f"test[{ev['index']}] noisy (grey) + clean (black)", fontsize=9)
        for c, label in enumerate(labels, start=1):
            yh = store[f"yhat/{ev['index']}/{label}/{args.seeds[0]}"]
            axes[r_, c].plot(t, yh, color="C1", lw=0.4)
            axes[r_, c].axvline(PEAK_IDX / FS, color="k", lw=0.5, ls="--")
            axes[r_, c].set_title(f"{label}: raw output, seed {args.seeds[0]} (rms {yh.std():.2e})", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("t [s]")
    fig.suptitle("Full 4 s window, raw output amplitude (dashed = training merger position)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(args.output_dir, "random_head_full.png"), dpi=130)
    print(f"wrote {args.output_dir}/random_head_{{examples.npz,metrics.json,summary.md,gallery.png,full.png}}")


if __name__ == "__main__":
    main()
