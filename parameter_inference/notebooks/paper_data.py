"""Loaders and derived quantities for the paper figures.

Everything is read from ./data (the run outputs, see README.md in this folder). No result is typed into this
file: every number a figure shows is computed here from a per-run output. What IS written here
is metadata (which run folder plays which role, display names, plot order), kept in the
registries below so the notebook can show or change it.
"""
from __future__ import annotations

import glob
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(__file__).resolve().parent / "data"
PARAMS = ("mass1", "mass2", "chi_eff", "distance")

# --------------------------------------------------------------------------- registries
# Scaling sweep (Fig. 1, Fig. A2). The largest point is the full v3 training pool, run under
# the folder name "N300k" but holding 203,824 events (paper: "≈200k").
SCALING_RUNS = {
    ("Scratch", "10k"): "scaling/scratch_10k",
    ("Scratch", "30k"): "scaling/scratch_30k",
    ("Scratch", "100k"): "scaling/scratch_100k",
    ("Scratch", "200k"): "scaling/scratch_full",
    ("Teacher", "10k"): "scaling/teacher_10k",
    ("Teacher", "30k"): "scaling/teacher_30k",
    ("Teacher", "100k"): "scaling/teacher_100k",
    ("Teacher", "200k"): "scaling/teacher_full",
}
SCALING_SIZES = ("10k", "30k", "100k", "200k")

# P-P calibration (Fig. A1): display name -> data/calibration/<key>_quantile_cache.npz
CALIBRATION_MODELS = {
    "Scratch": "scratch",
    "Teacher": "teacher",
    "Contrastive (frozen)": "contrastive_frozen",
    "Standard (SNR10)": "standard_snr10",
    "Standard (same-data)": "standard_samedata",
}

# Backbone labels used by the probe JSON files
BACKBONES = {"ema": "Teacher", "contrastive": "Contrastive", "random": "Random init"}

# Denoising (Fig. 4): display name -> data/denoising/den_<key>_examples.npz
DENOISING_METHODS = {
    "Contrastive, fine-tuned": "contrastive_ft100000",
    "Teacher, frozen linear probe": "ema_probe",
    "Wiener filter": "wiener",
}
DENOISING_SAMPLE_RATE_HZ = 4096.0     # v3 data format: 4 s windows of 16,384 samples

# Cross-detector transfer (Fig. 5): arm name -> folder-name pattern in data/transfer
TRANSFER_ARMS = {
    "scratch": r"^LIGO_scratch_N",
    "transfer_EMA": r"^LIGO_transfer_EMA_N",
    "transfer_contrastive": r"^LIGO_transfer_contrastive_N",
}

# Real events (Fig. A5), raw-strain arm: display name -> (npz suffix, sample key)
REAL_EVENT_MODELS = {
    "Contrastive (aLIGO fine-tuned)": ("raw_design", "LIGO_transfer_contrastive_N24k_seed271"),
    "Teacher, aLIGO fine-tuned (EMA)": ("raw_design", "LIGO_transfer_EMA_N24k_seed271"),
    "Scratch (aLIGO)": ("raw_design", "LIGO_scratch_N24k_seed271"),
    "Teacher (ET-B only)": ("raw_et", "IPhenom_300k_dataset_pretrained_EMA_log"),
}


# --------------------------------------------------------------------------- helpers
def _read_json(path) -> dict:
    with open(path) as f:
        return json.load(f)


def split_sizes(data_dir: Path = DATA_DIR) -> dict:
    """Entries per training index file (data/split_sizes.json)."""
    return _read_json(Path(data_dir) / "split_sizes.json")["entries"]


_EPOCH_LINE = re.compile(r"Epoch (\d+)/\d+ - ([\d.]+)s - Train Loss: ([-\d.]+), "
                         r"Val Loss: ([-\d.]+), LR: ([\d.e+-]+)")
_TRAIN_PATH_LINE = re.compile(r"Loading main/training data from: (\S+)")


def read_training_log(run_dir) -> pd.DataFrame:
    """Per-epoch train/val NLL of one run.

    training_log.csv is the trainer's own record. When a cluster job was killed and resumed,
    the CSV can stop early; the epochs after its last row are then taken from
    the console log(s) output*.log. If a console log repeats an epoch (rerun after a kill),
    the later line wins.
    """
    run_dir = Path(run_dir)
    csv = run_dir / "training_log.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    if len(df):
        df = df[["epoch", "train_loss", "val_loss"]].assign(source="training_log.csv")
    rows = {}
    for log in sorted(run_dir.glob("output*.log")):
        with open(log, errors="replace") as f:
            for line in f:
                m = _EPOCH_LINE.search(line)
                if m:
                    rows[int(m.group(1))] = (float(m.group(3)), float(m.group(4)), log.name)
    if rows:
        extra = pd.DataFrame([(e, t, v, s) for e, (t, v, s) in rows.items()],
                             columns=["epoch", "train_loss", "val_loss", "source"])
        if len(df):
            shared = df.merge(extra, on="epoch", suffixes=("", "_log"))
            bad = shared[(shared["val_loss"] - shared["val_loss_log"]).abs() > 1e-3]
            if len(bad):
                warnings.warn(f"{run_dir.name}: training_log.csv and console log disagree on epochs "
                              f"{bad['epoch'].tolist()[:10]} (CSV kept); check which lineage is right")
            extra = extra[extra["epoch"] > df["epoch"].max()]
        df = pd.concat([df, extra], ignore_index=True)
    if not len(df):
        raise FileNotFoundError(f"no training log in {run_dir}")
    df = df.sort_values("epoch").reset_index(drop=True)
    df["epoch"] = df["epoch"].astype(int)
    return df


def train_split_of(run_dir) -> str | None:
    """Training index file of a run, from training_config.json or the console log."""
    run_dir = Path(run_dir)
    cfg = run_dir / "training_config.json"
    if cfg.exists():
        return _read_json(cfg)["dataset"]["simGWpath"]
    for log in sorted(run_dir.glob("output*.log")):
        with open(log, errors="replace") as f:
            for line in f:
                m = _TRAIN_PATH_LINE.search(line)
                if m:
                    return m.group(1)
    return None


# --------------------------------------------------------------------------- Fig. 1, A2: scaling
def load_scaling(data_dir: Path = DATA_DIR) -> dict:
    """{(arm, size): {"curve": DataFrame, "test": test_results.json, "calib": calibration
    diagnostic, "train_split": str, "train_size": int}}"""
    sizes = split_sizes(data_dir)
    out = {}
    for key, rel in SCALING_RUNS.items():
        d = Path(data_dir) / rel
        split = train_split_of(d)
        out[key] = {
            "curve": read_training_log(d),
            "test": _read_json(d / "test_results.json"),
            "calib": _read_json(d / "calibration_diagnostic.json"),
            "train_split": split,
            "train_size": sizes.get(split),
        }
    return out


def scaling_summary(scaling: dict, gap_epochs_after_best: int | None = None) -> pd.DataFrame:
    """One row per (arm, size): test NLL, generalisation gaps, chi_eff boundary deficit.

    gap_best   val - train NLL at the epoch with the lowest validation NLL (the deployed checkpoint)
    gap_final  val - train NLL at the last trained epoch (paper Fig. 1b, solid lines). Runs stop at
               different distances past their optimum (early-stopping patience 25 for most runs,
               15 for the full-pool Teacher). Pass gap_epochs_after_best=k to read every run k
               epochs after its best epoch instead, so all runs are compared at the same distance.
    chi_eff_deficit  interior minus prior-boundary 90 % coverage of chi_eff (calibration_diagnostic)
    """
    rows = []
    for (arm, size), r in scaling.items():
        c = r["curve"]
        ib = c["val_loss"].idxmin()
        best_ep = int(c.loc[ib, "epoch"])
        if gap_epochs_after_best is None:
            row_f = c.iloc[-1]
        else:
            target = best_ep + gap_epochs_after_best
            hit = c[c["epoch"] == target]
            if not len(hit):
                raise ValueError(f"{arm} {size}: no epoch {target} (last {int(c['epoch'].max())})")
            row_f = hit.iloc[0]
        rows.append({
            "arm": arm, "size": size, "train_size": r["train_size"],
            "test_nll": r["test"]["test_nll"],
            "best_epoch": best_ep, "best_val_nll": float(c.loc[ib, "val_loss"]),
            "gap_best": float(c.loc[ib, "val_loss"] - c.loc[ib, "train_loss"]),
            "final_epoch": int(row_f["epoch"]), "last_epoch": int(c["epoch"].max()),
            "gap_final": float(row_f["val_loss"] - row_f["train_loss"]),
            "chi_eff_deficit": r["calib"]["diagnosis"]["chi_eff"]["delta"],
        })
    df = pd.DataFrame(rows)
    df["size"] = pd.Categorical(df["size"], categories=SCALING_SIZES, ordered=True)
    return df.sort_values(["arm", "size"]).reset_index(drop=True)


def convergence_speedup(scaling: dict) -> pd.DataFrame:
    """Epoch at which the Teacher first reaches the best validation NLL Scratch ever reaches
    (paper Table A3 and the markers of Fig. A2), and the ratio of the two epochs."""
    rows = []
    for size in SCALING_SIZES:
        sc = scaling[("Scratch", size)]["curve"]
        te = scaling[("Teacher", size)]["curve"]
        ib = sc["val_loss"].idxmin()
        best, best_ep = float(sc.loc[ib, "val_loss"]), int(sc.loc[ib, "epoch"])
        hit = te[te["val_loss"] <= best]
        cross = int(hit["epoch"].iloc[0]) if len(hit) else None
        rows.append({"size": size, "scratch_best_val_nll": best, "scratch_best_epoch": best_ep,
                     "teacher_reaches_it_at_epoch": cross,
                     "epoch_speedup": (best_ep / cross) if cross else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Fig. A1: calibration
def load_calibration(data_dir: Path = DATA_DIR) -> dict:
    """{model: {"ranks": (n, 4), "targets": (n, 4)}}. ranks = fraction of the 1,500 posterior
    samples below the true value, per test event and parameter (conformal quantile cache)."""
    out = {}
    for name, key in CALIBRATION_MODELS.items():
        z = np.load(Path(data_dir) / "calibration" / f"{key}_quantile_cache.npz")
        assert tuple(z["target_names"]) == PARAMS, z["target_names"]
        out[name] = {"ranks": z["ranks"], "targets": z["targets"]}
    return out


def pp_coverage(ranks: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Central-interval coverage: fraction of events whose truth lies inside the central
    credible interval of each level (the paper's P-P curve). Shape (n_params, n_levels).

    From ranks: the truth is inside the central c-interval when |rank - 0.5| <= c / 2. This
    equals the percentile-interval construction of the trainer up to the 1/1500 resolution of
    the samples (largest difference ≈ 0.002, plus 0.008 at the single level c = 1).
    """
    r = np.asarray(ranks)
    return np.stack([(np.abs(r[:, j, None] - 0.5) <= np.asarray(levels)[None, :] / 2).mean(0)
                     for j in range(r.shape[1])])


def rank_cdf(ranks: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empirical CDF of the ranks on a grid (the rank-based P-P curve). Shape (n_params, n_grid)."""
    r = np.sort(np.asarray(ranks), axis=0)
    return np.stack([np.searchsorted(r[:, j], grid, side="right") / len(r) for j in range(r.shape[1])])


def calibration_table(calib: dict, levels=(0.5, 0.68, 0.9)) -> pd.DataFrame:
    """KS statistic of the ranks against Uniform[0, 1] (with p-value) and coverage per level."""
    rows = []
    for model, d in calib.items():
        r = d["ranks"]
        cov = pp_coverage(r, np.asarray(levels))
        for j, p in enumerate(PARAMS):
            ks = stats.kstest(r[:, j], "uniform")
            row = {"model": model, "param": p, "n": len(r), "KS": ks.statistic, "KS_p": ks.pvalue}
            row.update({f"coverage_{int(round(100 * c))}": cov[j, k] for k, c in enumerate(levels)})
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Fig. 2: detection
def _best_pooling(poolings: dict, select_by: str) -> tuple[str, dict]:
    """select_by: "val_auc" or "test_auc" (best pooling by that AUC), or a pooling name ("meanpool", "cls")."""
    if select_by in poolings:
        return select_by, poolings[select_by]
    name = max(poolings, key=lambda k: poolings[k][select_by])
    return name, poolings[name]


def load_detection(data_dir: Path = DATA_DIR, select_pooling_by: str = "meanpool") -> pd.DataFrame:
    """Signal-vs-noise detection: full fine-tuning at each label budget plus the frozen probe.

    label_budget is the number of signal (positive) training windows; the classes are balanced,
    so the classifier saw twice as many windows (probes/detection_probe.py: n_train // 2).
    The frozen probe uses mean pooling by default, the method the paper describes;
    select_pooling_by="val_auc" picks the better pooling on validation instead (for the
    Contrastive backbone that is CLS, by 2e-5 in AUC).
    """
    rows = []
    for p in sorted(glob.glob(str(Path(data_dir) / "detection" / "detection_*.json"))):
        d = _read_json(p)
        bb = BACKBONES[os.path.basename(p).split("_")[1]]
        if d["mode"] == "finetune":
            rows.append({"backbone": bb, "mode": "fine-tune", "label_budget": d["label_budget"],
                         "pooling": d["pooling"], "val_auc": d["best_val_auc"], "test_auc": d["test_auc"]})
        else:
            name, v = _best_pooling(d["poolings"], select_pooling_by)
            rows.append({"backbone": bb, "mode": "frozen probe", "label_budget": np.nan,
                         "pooling": name, "pooling_selected_by": select_pooling_by,
                         "val_auc": v["val_auc"], "test_auc": v["test_auc"]})
    return pd.DataFrame(rows).sort_values(["mode", "backbone", "label_budget"]).reset_index(drop=True)


# --------------------------------------------------------------------------- Fig. 3: glitch classification
def load_glitch_classification(data_dir: Path = DATA_DIR, select_pooling_by: str = "val_auc") -> pd.DataFrame:
    """Glitch-present and glitch-vs-chirp classification AUCs for frozen probes and fine-tunes.

    The default picks the probe pooling on validation AUC; select_pooling_by="test_auc" picks
    it on test AUC instead. On the current data both choices give mean pooling for every
    backbone and task.
    """
    rows = []
    for p in sorted(glob.glob(str(Path(data_dir) / "glitch_classification" / "detection_*.json"))):
        d = _read_json(p)
        bb = BACKBONES[os.path.basename(p).split("_")[1]]
        if d["mode"] == "finetune":
            rows.append({"task": d["task"], "backbone": bb, "mode": "fine-tune",
                         "label_budget": d["label_budget"], "pooling": d["pooling"],
                         "val_auc": d["best_val_auc"], "test_auc": d["test_auc"]})
        else:
            name, v = _best_pooling(d["poolings"], select_pooling_by)
            rows.append({"task": d["task"], "backbone": bb, "mode": "frozen probe", "label_budget": np.nan,
                         "pooling": name, "pooling_selected_by": select_pooling_by,
                         "val_auc": v["val_auc"], "test_auc": v["test_auc"]})
    return pd.DataFrame(rows).sort_values(["task", "mode", "backbone", "label_budget"]).reset_index(drop=True)


# --------------------------------------------------------------------------- Fig. 4: denoising
def load_denoising(data_dir: Path = DATA_DIR) -> dict:
    """Noisy input x, clean target y, per-method reconstructions, and per-event SNR, m1, m2.
    All methods were evaluated on the same 200 test events (checked here)."""
    rec, ref = {}, None
    for name, key in DENOISING_METHODS.items():
        z = np.load(Path(data_dir) / "denoising" / f"den_{key}_examples.npz")
        if ref is None:
            ref = {k: z[k] for k in ("x", "y", "attrs")}
        else:
            assert np.array_equal(ref["x"], z["x"]) and np.allclose(ref["attrs"], z["attrs"]), key
        rec[name] = z["yhat"].astype(np.float64)
    a = ref["attrs"]
    return {"x": ref["x"].astype(np.float64), "y": ref["y"].astype(np.float64), "recon": rec,
            "snr": a[:, 0], "m1": a[:, 1], "m2": a[:, 2], "fs": DENOISING_SAMPLE_RATE_HZ}


def pick_events_by_snr(den: dict, target_snrs=(8, 15, 30)) -> list[int]:
    """Index of the event whose SNR is closest to each target (the paper's selection rule)."""
    return [int(np.argmin(np.abs(den["snr"] - t))) for t in target_snrs]


# --------------------------------------------------------------------------- Fig. 5: transfer
def load_transfer(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One row per aLIGO run: arm, seed, training split and its size, test NLL.

    The arm comes from the folder name: the saved configs of these runs record the same
    pretrained-weights path for the EMA and the contrastive encoder, so they cannot tell
    the two apart."""
    sizes = split_sizes(data_dir)
    rows = []
    for d in sorted((Path(data_dir) / "transfer").iterdir()):
        arm = next((a for a, pat in TRANSFER_ARMS.items() if re.match(pat, d.name)), None)
        if arm is None:
            continue
        cfg = _read_json(d / "training_config.json")
        split = cfg["dataset"]["simGWpath"]
        rows.append({"run": d.name, "arm": arm, "seed": cfg["dataset"]["seed"], "train_split": split,
                     "train_size": sizes[split], "test_nll": _read_json(d / "test_results.json")["test_nll"]})
    return pd.DataFrame(rows).sort_values(["arm", "train_size", "seed"]).reset_index(drop=True)


def transfer_summary(runs: pd.DataFrame, baseline: str = "scratch", arm: str = "transfer_EMA") -> dict:
    """Seed mean and sample SD (ddof=1) per arm and size, and the paired difference
    baseline - arm over the seeds both arms share."""
    sub = runs[runs["arm"].isin([baseline, arm])]
    per_arm = (sub.groupby(["arm", "train_size"])["test_nll"]
               .agg(mean="mean", sd=lambda s: s.std(ddof=1), n="count").reset_index())
    piv = sub.pivot_table(index=["train_size", "seed"], columns="arm", values="test_nll").dropna()
    d = (piv[baseline] - piv[arm]).rename("delta").reset_index()
    deltas = (d.groupby("train_size")["delta"]
              .agg(mean="mean", sd=lambda s: s.std(ddof=1), n="count", n_positive=lambda s: int((s > 0).sum()))
              .reset_index())
    return {"runs": sub.reset_index(drop=True), "per_arm": per_arm, "deltas": deltas,
            "baseline": baseline, "arm": arm}


# --------------------------------------------------------------------------- Fig. A3: nessai
def nessai_to_4d(samples: np.ndarray) -> np.ndarray:
    """nessai columns (m1, m2, s1z, s2z, d_L[, iota]) -> (m1, m2, chi_eff, d_L)."""
    m1, m2, s1, s2, d = (samples[:, k] for k in range(5))
    return np.column_stack([m1, m2, (m1 * s1 + m2 * s2) / (m1 + m2), d])


def nessai_injections(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """The injections of the 7-event nessai run with their SNR, mass ratio and stored JSD."""
    rows = []
    for e in _read_json(Path(data_dir) / "nessai" / "summary_metrics.json"):
        t = e["true_params"]
        rows.append({"id": e["id"], "snr": e["snr"], "q": t["mass_1"] / t["mass_2"],
                     "js_mean": e["js_mean"], **{f"js_{k}": v for k, v in e["js_per_param"].items()},
                     "speedup": e["speedup"]})
    return pd.DataFrame(rows)


def load_nessai(injection_id: int, data_dir: Path = DATA_DIR) -> dict:
    d = Path(data_dir) / "nessai"
    e = next(x for x in _read_json(d / "summary_metrics.json") if x["id"] == injection_id)
    t = e["true_params"]
    return {"id": injection_id, "snr": e["snr"], "q": t["mass_1"] / t["mass_2"],
            "flow": np.load(d / f"flow_posterior_{injection_id}.npy"),
            "nessai": nessai_to_4d(np.load(d / f"nessai_posterior_{injection_id}.npy")),
            "truth": np.array([t["mass_1"], t["mass_2"], t["chi_eff"], t["luminosity_distance"]]),
            "js_per_param": e["js_per_param"], "js_mean": e["js_mean"]}


# --------------------------------------------------------------------------- Fig. A5: real events
def load_real_events(data_dir: Path = DATA_DIR) -> dict:
    """{(event, ifo): {...}} for the four GWTC-2.1 events, raw-strain arm.

    gwtc           GWTC-2.1 samples in the model's space (m1, m2, chi_eff, d_eq); d_eq is the
                   distance at which a pure h+ signal has the detector's amplitude
    models         {display name: posterior samples on the window containing the event,
                   matched-filter alignment}
    noalign        Contrastive samples, window placed at the public GWOSC event time
    """
    d = Path(data_dir) / "real_events"
    events = _read_json(d / "events.json")["events"]
    noalign = np.load(d / "contrastive_raw_noalign_samples.npz")
    out = {}
    for ev in events:
        for ifo in ev["detectors"]:
            key = f"{ev['name']}_{ifo}"
            models = {}
            for label, (suffix, slug) in REAL_EVENT_MODELS.items():
                z = np.load(d / "events" / f"{key}_{suffix}.npz")
                models[label] = z[f"samples/{slug}"]
            out[(ev["common"], ifo)] = {
                "event": ev["name"], "gwtc": np.load(d / "gwtc_reference" / f"{key}.npz")["ref4d_deq"],
                "models": models, "noalign": noalign[key]}
    return out


def real_event_medians(real: dict, model: str = "Contrastive (aLIGO fine-tuned)") -> pd.DataFrame:
    """Posterior medians on the event window and the GWTC medians, per event and detector."""
    rows = []
    for (ev, ifo), r in real.items():
        on = np.median(r["models"][model], 0)
        g = np.median(r["gwtc"], 0)
        row = {"event": ev, "ifo": ifo}
        for j, p in enumerate(PARAMS):
            row[f"{p}_gwtc"] = g[j]
            row[f"{p}_event"] = on[j]
        rows.append(row)
    return pd.DataFrame(rows)
