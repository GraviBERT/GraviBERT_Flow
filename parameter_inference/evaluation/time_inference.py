#!/usr/bin/env python3
"""Per-event inference timing for GraviBERTFlow (GPU or CPU).

Standalone: reuses the inlined model + FlowModelLoader from pp_plot.py (same directory).
Measures, for one checkpoint and the first N test events:
  * batch-1 latency: seconds per event for drawing S posterior samples (device-synchronised,
    after warm-up), split into encoder (context) and flow-sampling parts when possible;
  * batched throughput: events per second when B events are processed together (OOM -> skipped);
  * optional CPU reference on the same node (few events, batch 1);
  * a projection of the full-test-set cost (25,478 events x 1,500 samples) from the best throughput.
Writes timing_<label>.json + prints a table. fp32, no autocast (the production setting).

python -m evaluation.time_inference --model_path best.pth --data_path test.json --config cfg.json \
    --device cuda --num_events 512 --latency_events 200 --batch_sizes 1 8 32 64 \
    --num_samples 1500 5000 --cpu_reference 10 --output_dir inference_timing
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch

from evaluation import pp_plot as pp  # noqa: E402

FULL_TEST_EVENTS = 25478
FULL_TEST_SAMPLES = 1500
ENCODER_CANDIDATES = ("encode", "_encode", "extract_features", "get_features", "forward_features",
                      "_forward_features", "get_context", "get_pooled", "_get_pooled", "pool")


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def load_events(data_path, n, fs):
    X = []
    for i in range(n):
        _, flow_wave, _, _ = pp.load_injection(data_path, i, fs)
        X.append(np.asarray(flow_wave, dtype=np.float32))
    return np.stack(X)


def find_encoder_fn(model, x):
    """Return a method that maps a waveform batch to the flow context, or None."""
    for name in ENCODER_CANDIDATES:
        fn = getattr(model, name, None)
        if not callable(fn):
            continue
        try:
            out = fn(x)
        except TypeError:
            try:
                out = fn(x, None)
            except Exception:
                continue
        except Exception:
            continue
        if torch.is_tensor(out) and out.dim() == 2 and out.shape[0] == x.shape[0]:
            return name, fn
    return None, None


@torch.no_grad()
def time_batches(model, X, dev, S, B, repeats):
    n = len(X)
    per_rep = []
    for _ in range(repeats):
        sync(dev)
        t0 = time.perf_counter()
        for s in range(0, n, B):
            xb = torch.from_numpy(X[s:s + B]).to(dev)
            model(xb, src_key_padding_mask=None, num_samples=S)
        sync(dev)
        per_rep.append(time.perf_counter() - t0)
    t = min(per_rep)
    return {"num_samples": S, "batch_size": B, "events": n, "repeats": repeats,
            "total_sec_best": t, "total_sec_all": per_rep,
            "sec_per_event": t / n, "events_per_sec": n / t}


@torch.no_grad()
def time_latency(model, X, dev, S, n_events, enc_fn):
    lat, enc, flow = [], [], []
    for i in range(n_events):
        x = torch.from_numpy(X[i:i + 1]).to(dev)
        sync(dev)
        t0 = time.perf_counter()
        model(x, src_key_padding_mask=None, num_samples=S)
        sync(dev)
        lat.append(time.perf_counter() - t0)
        if enc_fn is not None:
            sync(dev)
            t0 = time.perf_counter()
            ctx = enc_fn(x)
            sync(dev)
            enc.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            model.flow_head(ctx, num_samples=S)
            sync(dev)
            flow.append(time.perf_counter() - t0)

    def stats(v):
        return None if not v else {"median": statistics.median(v), "mean": statistics.fmean(v),
                                   "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                                   "n": len(v)}
    return {"num_samples": S, "events": n_events, "total_sec": stats(lat),
            "encoder_sec": stats(enc), "flow_sampling_sec": stats(flow)}


def run(args):
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    cfg = pp.Config.load_json(args.config)
    fs = float(getattr(cfg.dataset, "sampling_frequency", 4096.0) or 4096.0)
    print(f"[timing] device={dev} torch={torch.__version__} threads={torch.get_num_threads()}")
    if dev.type == "cuda":
        print(f"[timing] GPU: {torch.cuda.get_device_name(0)}")
    t0 = time.perf_counter()
    X = load_events(args.data_path, args.num_events, fs)
    print(f"[timing] loaded {len(X)} events of {X.shape[1]} samples in {time.perf_counter() - t0:.1f}s")

    loader = pp.FlowModelLoader(args.model_path, device=str(dev), config=cfg, train_config=cfg)
    model = loader.model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    with torch.no_grad():
        xw = torch.from_numpy(X[:1]).to(dev)
        for _ in range(args.warmup):
            model(xw, src_key_padding_mask=None, num_samples=max(args.num_samples))
        sync(dev)
        enc_name, enc_fn = find_encoder_fn(model, xw)
    print(f"[timing] encoder split via model.{enc_name}" if enc_fn else "[timing] no encoder split available")

    out = {"meta": {"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                    "cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
                    "threads": torch.get_num_threads(), "model_path": args.model_path, "config": args.config,
                    "num_events": len(X), "seq_len": int(X.shape[1]), "n_params": n_params,
                    "precision": "fp32", "warmup": args.warmup, "repeats": args.repeats},
           "latency_batch1": [], "throughput": []}
    for S in args.num_samples:
        r = time_latency(model, X, dev, S, min(args.latency_events, len(X)), enc_fn)
        out["latency_batch1"].append(r)
        print(f"[latency] S={S}: median {r['total_sec']['median'] * 1e3:.1f} ms/event "
              f"(p10 {r['total_sec']['p10'] * 1e3:.1f}, p90 {r['total_sec']['p90'] * 1e3:.1f})"
              + (f"; encoder {r['encoder_sec']['median'] * 1e3:.1f} ms, flow {r['flow_sampling_sec']['median'] * 1e3:.1f} ms"
                 if r["encoder_sec"] else ""))
        for B in args.batch_sizes:
            try:
                rb = time_batches(model, X, dev, S, B, args.repeats)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rb = {"num_samples": S, "batch_size": B, "oom": True}
                print(f"[throughput] S={S} B={B}: OOM, skipped")
                out["throughput"].append(rb)
                continue
            out["throughput"].append(rb)
            print(f"[throughput] S={S} B={B}: {rb['sec_per_event'] * 1e3:.2f} ms/event, "
                  f"{rb['events_per_sec']:.1f} events/s")

    ok = [r for r in out["throughput"] if not r.get("oom") and r["num_samples"] == FULL_TEST_SAMPLES]
    if ok:
        best = min(ok, key=lambda r: r["sec_per_event"])
        out["projection_full_test"] = {"events": FULL_TEST_EVENTS, "num_samples": FULL_TEST_SAMPLES,
                                       "batch_size": best["batch_size"],
                                       "sec": FULL_TEST_EVENTS * best["sec_per_event"]}
        print(f"[projection] full test set ({FULL_TEST_EVENTS} x {FULL_TEST_SAMPLES} samples) at B={best['batch_size']}: "
              f"{out['projection_full_test']['sec']:.0f} s")

    if args.cpu_reference > 0 and dev.type == "cuda":
        cpu = torch.device("cpu")
        loader_cpu = pp.FlowModelLoader(args.model_path, device="cpu", config=cfg, train_config=cfg)
        mc = loader_cpu.model.eval()
        with torch.no_grad():
            mc(torch.from_numpy(X[:1]), src_key_padding_mask=None, num_samples=100)
        out["cpu_reference"] = [time_latency(mc, X, cpu, S, args.cpu_reference, None) for S in args.num_samples]
        for r in out["cpu_reference"]:
            print(f"[cpu ref] S={r['num_samples']}: median {r['total_sec']['median']:.2f} s/event "
                  f"({args.cpu_reference} events, {torch.get_num_threads()} threads)")

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"timing_{args.label}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[timing] saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--label", default="teacher")
    p.add_argument("--num_events", type=int, default=512)
    p.add_argument("--latency_events", type=int, default=200)
    p.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 8, 32, 64])
    p.add_argument("--num_samples", type=int, nargs="+", default=[1500, 5000])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cpu_reference", type=int, default=10, help="Events for the CPU batch-1 reference (0 = skip).")
    p.add_argument("--output_dir", default="inference_timing")
    run(p.parse_args())
