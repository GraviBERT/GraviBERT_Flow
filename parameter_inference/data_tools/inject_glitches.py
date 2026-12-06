# -*- coding: utf-8 -*-
"""Post-hoc sine-Gaussian glitch injector for v3 datasets.

Reads an existing split index JSON (entries referencing v3 shards), adds a
sine-Gaussian glitch with a target matched-filter SNR against the ET-B PSD to
each window, and writes NEW compact self-contained shards + a new index JSON +
a per-product metadata CSV. Base events and noise realisations stay IDENTICAL
to the source, so clean/glitched comparisons are paired per event.

Glitch model (glitches.ipynb cell 3, v3 conventions):
    g(t) = A * exp(-(t - t0)^2 / (2 sigma_t^2)) * cos(2 pi f0 (t - t0) + phi)
    sigma_t = Q / (sqrt(2) * pi * f0)
    A chosen so that the matched-filter SNR of g against the ET-B PSD on the
    4 s window equals the target (numpy formula == pycbc.filter.sigma, verified
    to 2e-16 relative).

Placement (window = 4 s @ 4096 Hz, waveform peak fixed at sample 14746):
    inside  : t0 ~ U(T_PEAK +- inside_halfwidth)
    outside : length-weighted uniform over
              [edge_sigma_margin*sigma_t, T_PEAK - outside_margin] u
              [T_PEAK + outside_margin, 4 - edge_sigma_margin*sigma_t]
              NOTE: the post-peak segment is empty for the default margins
              (T_PEAK + 0.5 > 4.0) -- all outside glitches are pre-merger.
    auto    : per-event 50/50 inside/outside.

Determinism: per-entry SeedSequence([seed, waveform_id]); the has_glitch coin
is drawn LAST, so p_glitch=0.5 and p_glitch=1.0 products share identical
glitch parameters per event.

Per-group output datasets (float32, gzip-1):
    noisy_signal_hp     source noisy + glitch (if has_glitch) -- loaders just work
    noisy_signal_clean  verbatim source noisy window
    noise_signal        verbatim source noise-only window
    noise_glitch_signal noise + glitch (ALWAYS built, even if has_glitch=0)
Attrs: all source attrs verbatim + glitch_* provenance attrs.

Usage examples (see glitch-robustness-experiment.md for the full product list):
  python -m data_tools.inject_glitches --index data/splits_et_dataset_v3_300k/test.json \
      --dataset_root data/glitch_v3 --subdir test_p100 --p_glitch 1.0
  python -m data_tools.inject_glitches --index .../train_24000.json --subdir train24k_p50 \
      --p_glitch 0.5 --subset_index .../train_5000.json
  python -m data_tools.inject_glitches --dataset_root data/glitch_v3 --subdir test_p100 --verify_only
"""

import argparse
import csv
import json
import os
from collections import defaultdict

import h5py
import numpy as np
from scipy.interpolate import interp1d

HERE = os.path.dirname(os.path.abspath(__file__))

FS = 4096.0
N_SAMPLES = 16384
DT = 1.0 / FS
DF = 1.0 / (N_SAMPLES * DT)  # 0.25 Hz
PEAK_IDX = 14746
T_PEAK = PEAK_IDX / FS  # 3.60009765625 s
WINDOW_T = N_SAMPLES / FS  # 4.0 s
TIME = np.arange(N_SAMPLES) * DT
FREQS = np.arange(N_SAMPLES // 2 + 1) * DF

COPY_KEYS = ["noise_signal"]  # copied verbatim; noisy handled explicitly
SHARD_PREFIX = "waveforms_glitch_"  # NOT waveforms_batch_* (staging/prepare globs)

CSV_FIELDS = [
    "group", "source_shard", "out_shard", "has_glitch", "placement",
    "f0", "Q", "snr_target", "snr_achieved", "t0", "sigma_t", "phase",
    "amplitude", "glitch_seed",
]


# ---------------------------------------------------------------- core math
def load_et_psd_grid(psd_file, f_lower=10.0):
    """ET-B ASD file -> PSD on the rfft grid of the 4 s window.

    Numpy port of nessai_comparison.load_et_psd (ASD^2, log-log interpolation,
    edge fill) minus the pycbc FrequencySeries wrapper.
    """
    raw = np.loadtxt(psd_file)
    f_asd, asd = raw[:, 0], raw[:, 1]
    psd_vals = asd ** 2
    lg = interp1d(
        np.log10(f_asd), np.log10(psd_vals), bounds_error=False,
        fill_value=(np.log10(psd_vals[0]), np.log10(psd_vals[-1])),
    )
    psd = np.empty_like(FREQS)
    psd[1:] = 10 ** lg(np.log10(FREQS[1:]))
    psd[0] = psd[1]
    return psd


def mf_sigma(g, psd, f_lower=10.0):
    """Matched-filter norm of g against the one-sided PSD (pycbc sigma conv.)."""
    gt = np.fft.rfft(g) * DT
    band = FREQS >= f_lower
    return float(np.sqrt(4.0 * DF * np.sum(np.abs(gt[band]) ** 2 / psd[band])))


def sine_gaussian(t0, f0, Q, phase):
    """Unit-amplitude sine-Gaussian on the window grid; returns (g, sigma_t)."""
    sigma_t = Q / (np.sqrt(2.0) * np.pi * f0)
    g = np.exp(-((TIME - t0) ** 2) / (2.0 * sigma_t ** 2)) * np.cos(
        2.0 * np.pi * f0 * (TIME - t0) + phase
    )
    return g, sigma_t


def draw_glitch_params(rng, args):
    """Fixed draw order (placement coin, t0, f0, Q, snr, phase) -> dict.

    The has_glitch coin is drawn by the CALLER afterwards so that products
    with different p_glitch share identical parameters per event.
    """
    placement = args.placement
    if placement == "auto":
        placement = "inside" if rng.random() < 0.5 else "outside"

    f0 = rng.uniform(args.f0_min, args.f0_max)
    Q = rng.uniform(args.q_min, args.q_max)
    sigma_t = Q / (np.sqrt(2.0) * np.pi * f0)

    if placement == "inside":
        t0 = rng.uniform(T_PEAK - args.inside_halfwidth,
                         T_PEAK + args.inside_halfwidth)
    else:
        edge = args.edge_sigma_margin * sigma_t
        segs = []
        lo1, hi1 = edge, T_PEAK - args.outside_margin
        if hi1 > lo1:
            segs.append((lo1, hi1))
        lo2, hi2 = T_PEAK + args.outside_margin, WINDOW_T - edge
        if hi2 > lo2:  # empty for default margins (T_PEAK + 0.5 > 4.0)
            segs.append((lo2, hi2))
        if not segs:
            raise RuntimeError(
                f"no valid outside segment (sigma_t={sigma_t:.3f}); "
                "check margins"
            )
        lengths = np.array([hi - lo for lo, hi in segs])
        k = rng.choice(len(segs), p=lengths / lengths.sum())
        t0 = rng.uniform(*segs[k])

    if args.fixed_snr is not None:
        snr = float(args.fixed_snr)
        _ = rng.uniform(args.snr_min, args.snr_max)  # keep draw order stable
    else:
        snr = rng.uniform(args.snr_min, args.snr_max)

    phase = rng.uniform(0.0, 2.0 * np.pi)
    return dict(placement=placement, f0=f0, Q=Q, sigma_t=sigma_t, t0=t0,
                snr=snr, phase=phase)


def entry_rng(base_seed, group):
    """Collision-free per-entry RNG keyed by the integer waveform id."""
    wid = int(group.split("_")[-1])
    return np.random.default_rng(np.random.SeedSequence([base_seed, wid])), wid


# ---------------------------------------------------------------- injection
def resolve_shard(shard, source_dir, data_root):
    if os.path.isabs(shard):
        return shard
    base = data_root or source_dir
    return os.path.join(base, shard)


def run_inject(args):
    with open(args.index) as f:
        index = json.load(f)
    entries = index["entries"]
    source_dir = index.get("source_dir", "")
    if args.max_entries > 0:
        entries = entries[: args.max_entries]
    n = len(entries)

    psd = load_et_psd_grid(args.psd_file, args.f_lower)

    out_dir = os.path.join(args.dataset_root, args.subdir, "h5")
    meta_dir = os.path.join(args.dataset_root, "meta")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    # group source reads by shard, but PRESERVE output entry order
    src_of = {}
    for i, e in enumerate(entries):
        src_of[i] = (resolve_shard(e["shard"], source_dir, args.data_root),
                     e["group"])

    new_entries = [None] * n
    group_to_out = {}
    csv_rows = []
    open_src = {}

    def src_file(path):
        if path not in open_src:
            open_src[path] = h5py.File(path, "r")
        return open_src[path]

    n_shards = (n + args.groups_per_shard - 1) // args.groups_per_shard
    print(f"{args.subdir}: {n} entries -> {n_shards} shards in {out_dir}")

    written = 0
    for s in range(n_shards):
        shard_name = f"{SHARD_PREFIX}{s * args.groups_per_shard:06d}.h5"
        shard_rel = os.path.join(args.subdir, "h5", shard_name)
        shard_path = os.path.join(out_dir, shard_name)
        with h5py.File(shard_path, "w") as out:
            for i in range(s * args.groups_per_shard,
                           min((s + 1) * args.groups_per_shard, n)):
                spath, group = src_of[i]
                grp_src = src_file(spath)[group]
                noisy_clean = np.asarray(grp_src["noisy_signal_hp"],
                                         dtype=np.float64)
                noise = np.asarray(grp_src["noise_signal"], dtype=np.float64)
                if len(noisy_clean) != N_SAMPLES:
                    raise ValueError(
                        f"{group}: unexpected length {len(noisy_clean)}"
                    )

                rng, wid = entry_rng(args.seed, group)
                p = draw_glitch_params(rng, args)
                g1, sigma_t = sine_gaussian(p["t0"], p["f0"], p["Q"],
                                            p["phase"])
                norm = mf_sigma(g1, psd, args.f_lower)
                amp = p["snr"] / norm
                glitch = amp * g1
                snr_achieved = mf_sigma(glitch, psd, args.f_lower)
                has_glitch = int(rng.random() < args.p_glitch)  # coin LAST

                noisy_out = noisy_clean + glitch if has_glitch else noisy_clean
                noise_glitch = noise + glitch

                og = out.create_group(group)
                kw = dict(compression="gzip", compression_opts=1)
                og.create_dataset("noisy_signal_hp",
                                  data=noisy_out.astype(np.float32), **kw)
                og.create_dataset("noisy_signal_clean",
                                  data=noisy_clean.astype(np.float32), **kw)
                og.create_dataset("noise_signal",
                                  data=noise.astype(np.float32), **kw)
                og.create_dataset("noise_glitch_signal",
                                  data=noise_glitch.astype(np.float32), **kw)
                for k, v in grp_src.attrs.items():
                    og.attrs[k] = v
                og.attrs["has_glitch"] = has_glitch
                og.attrs["glitch_placement"] = p["placement"]
                og.attrs["glitch_f0"] = p["f0"]
                og.attrs["glitch_Q"] = p["Q"]
                og.attrs["glitch_sigma_t"] = p["sigma_t"]
                og.attrs["glitch_t0"] = p["t0"]
                og.attrs["glitch_snr"] = p["snr"]
                og.attrs["glitch_snr_achieved"] = snr_achieved
                og.attrs["glitch_phase"] = p["phase"]
                og.attrs["glitch_amplitude"] = amp
                og.attrs["glitch_seed"] = wid

                new_entries[i] = {"shard": shard_rel, "group": group}
                group_to_out[group] = shard_rel
                csv_rows.append([
                    group, spath, shard_rel, has_glitch, p["placement"],
                    f"{p['f0']:.4f}", f"{p['Q']:.4f}", f"{p['snr']:.4f}",
                    f"{snr_achieved:.6f}", f"{p['t0']:.6f}",
                    f"{p['sigma_t']:.6f}", f"{p['phase']:.6f}",
                    f"{amp:.6e}", wid,
                ])
                written += 1
        print(f"  {shard_name}: total {written}/{n}")

    for f in open_src.values():
        f.close()

    index_name = args.index_name or f"{args.subdir}.json"
    out_source = args.index_source_dir or os.path.abspath(args.dataset_root)
    out_index = {"entries": new_entries, "source_dir": out_source}
    with open(os.path.join(args.dataset_root, index_name), "w") as f:
        json.dump(out_index, f)
    print(f"index -> {os.path.join(args.dataset_root, index_name)}")

    csv_path = os.path.join(meta_dir, f"glitch_metadata_{args.subdir}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS)
        w.writerows(csv_rows)
    print(f"metadata -> {csv_path}")

    # nested subset indexes remapped onto the new shards
    for sub in args.subset_index or []:
        with open(sub) as f:
            sub_idx = json.load(f)
        missing = [e["group"] for e in sub_idx["entries"]
                   if e["group"] not in group_to_out]
        if missing:
            raise RuntimeError(
                f"{sub}: {len(missing)} groups not in {args.subdir} "
                f"(e.g. {missing[:3]}) -- subset must be nested in --index"
            )
        sub_entries = [{"shard": group_to_out[e["group"]], "group": e["group"]}
                       for e in sub_idx["entries"]]
        base = os.path.splitext(os.path.basename(sub))[0]
        suffix = args.subdir.split("_")[-1]  # e.g. p50 / p100
        sub_name = f"{base}_{suffix}.json"
        with open(os.path.join(args.dataset_root, sub_name), "w") as f:
            json.dump({"entries": sub_entries, "source_dir": out_source}, f)
        print(f"subset index -> {sub_name} ({len(sub_entries)} entries)")

    frac = np.mean([int(r[3]) for r in csv_rows]) if csv_rows else 0.0
    print(f"done: {n} groups, has_glitch fraction {frac:.3f} "
          f"(p_glitch={args.p_glitch})")


# ---------------------------------------------------------------- verify
def run_verify(args):
    """Post-generation checks of one product dir (reads shards + CSV + index)."""
    index_name = args.index_name or f"{args.subdir}.json"
    index_path = os.path.join(args.dataset_root, index_name)
    csv_path = os.path.join(args.dataset_root, "meta",
                            f"glitch_metadata_{args.subdir}.csv")
    with open(index_path) as f:
        index = json.load(f)
    entries = index["entries"]
    # the trap this catches: source_dir baked to a dead scratch path -- every
    # downstream loader resolves through it, so verify it, not --dataset_root
    src_dir = index.get("source_dir", "")
    first = os.path.join(src_dir, entries[0]["shard"])
    assert os.path.exists(first), (
        f"index source_dir does not resolve: {first}\n"
        f"(source_dir={src_dir!r} -- likely baked to a generation scratch "
        f"path; rewrite it to the storage location)"
    )
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(entries), \
        f"CSV rows {len(rows)} != index entries {len(entries)}"
    order_ok = all(r["group"] == e["group"] for r, e in zip(rows, entries))
    assert order_ok, "CSV order does not match index order"

    psd = load_et_psd_grid(args.psd_file, args.f_lower)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(entries), size=min(100, len(entries)),
                        replace=False)
    max_rel = 0.0
    n_glitched = 0
    root = os.path.abspath(args.dataset_root)
    for i in sample:
        e, r = entries[i], rows[i]
        with h5py.File(os.path.join(root, e["shard"]), "r") as f:
            grp = f[e["group"]]
            noisy = np.asarray(grp["noisy_signal_hp"], dtype=np.float64)
            clean = np.asarray(grp["noisy_signal_clean"], dtype=np.float64)
            for a in ("mass1", "mass2", "chi_eff", "final_distance_for_snr",
                      "glitch_snr", "has_glitch"):
                assert a in grp.attrs, f"{e['group']}: missing attr {a}"
            has = int(grp.attrs["has_glitch"])
        assert has == int(r["has_glitch"]), f"{e['group']}: has_glitch mismatch"
        if has:
            n_glitched += 1
            snr = mf_sigma(noisy - clean, psd, args.f_lower)
            rel = abs(snr - float(r["snr_target"])) / float(r["snr_target"])
            max_rel = max(max_rel, rel)
        else:
            assert np.array_equal(noisy, clean), \
                f"{e['group']}: has_glitch=0 but noisy != clean"
    frac_all = np.mean([int(r["has_glitch"]) for r in rows])
    print(f"VERIFY {args.subdir}: {len(entries)} entries, order OK, "
          f"sampled {len(sample)} ({n_glitched} glitched), "
          f"max |SNR-target|/target = {max_rel:.2e}, "
          f"has_glitch fraction {frac_all:.4f}")
    assert max_rel < 1e-3, "achieved SNR deviates from target"
    print("OK")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--index", help="source split index JSON")
    ap.add_argument("--dataset_root", required=True,
                    help="output dataset root (single lazy_data_root base)")
    ap.add_argument("--subdir", required=True,
                    help="product subdirectory under dataset_root")
    ap.add_argument("--index_name", default="",
                    help="output index filename (default <subdir>.json)")
    ap.add_argument("--p_glitch", type=float, default=1.0)
    ap.add_argument("--placement", default="auto",
                    choices=["inside", "outside", "auto"])
    ap.add_argument("--f0_min", type=float, default=80.0)
    ap.add_argument("--f0_max", type=float, default=300.0)
    ap.add_argument("--q_min", type=float, default=5.0)
    ap.add_argument("--q_max", type=float, default=40.0)
    ap.add_argument("--snr_min", type=float, default=5.0)
    ap.add_argument("--snr_max", type=float, default=35.0)
    ap.add_argument("--fixed_snr", type=float, default=None,
                    help="override the SNR prior with a fixed value (grid mode)")
    ap.add_argument("--inside_halfwidth", type=float, default=0.15)
    ap.add_argument("--outside_margin", type=float, default=0.5)
    ap.add_argument("--edge_sigma_margin", type=float, default=3.0)
    ap.add_argument("--psd_file", default=os.path.join(os.path.dirname(HERE), "ETB_PSD.txt"))
    ap.add_argument("--f_lower", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--groups_per_shard", type=int, default=1000)
    ap.add_argument("--max_entries", type=int, default=0,
                    help="take only the first N index entries (0 = all)")
    ap.add_argument("--subset_index", action="append", default=[],
                    help="nested subset index to remap onto the new shards "
                         "(repeatable)")
    ap.add_argument("--data_root", default="",
                    help="override base for resolving SOURCE shard paths")
    ap.add_argument("--index_source_dir", default="",
                    help="source_dir written into the OUTPUT index JSONs "
                         "(default abspath(dataset_root)). Set this to the "
                         "FINAL storage location when generating on a scratch "
                         "dir that is copied back afterwards.")
    ap.add_argument("--verify_only", action="store_true",
                    help="verify an existing product instead of generating")
    args = ap.parse_args()

    if args.verify_only:
        run_verify(args)
    else:
        if not args.index:
            ap.error("--index is required unless --verify_only")
        run_inject(args)


if __name__ == "__main__":
    main()
