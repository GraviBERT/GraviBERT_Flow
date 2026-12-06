#!/usr/bin/env python3
"""Aggregate test_results.json + pp_summary.json + nessai summary_metrics.json
across N runs into a single wide CSV plus a multi-table Markdown report.

Manifest format (JSON):
    {
      "target_params": ["mass1", "mass2", "chi_eff", "distance"],
      "runs": [
        {
          "name": "EMA_log",
          "test_results":  "experiments/<run>/test_results/test_results.json",
          "pp_summary":    "<pp_plot_output_dir>/pp_summary.json",
          "nessai_summary":"<nessai_output_dir>/summary_metrics.json"
        },
        {
          "name": "Contrastive",
          "test_results":  "experiments/.../test_results/test_results.json",
          "pp_summary":    null,
          "nessai_summary":null
        }
      ]
    }

Any missing source file is silently skipped — the run still appears with blanks.

Usage:
    python -m evaluation.aggregate_results --manifest manifest.json --output_dir reports/
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional


def _safe_load(path: Optional[str]) -> Any:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"  WARN: missing {p}")
        return None
    with p.open() as f:
        return json.load(f)


def _agg_jsd(nessai_records: Optional[list], param: str) -> Optional[float]:
    """Mean of per-event js_per_param[param] over all events that have it."""
    if not nessai_records:
        return None
    vals = [
        r["js_per_param"][param]
        for r in nessai_records
        if isinstance(r, dict)
        and "js_per_param" in r
        and isinstance(r["js_per_param"], dict)
        and param in r["js_per_param"]
    ]
    return mean(vals) if vals else None


def _agg_jsd_overall(nessai_records: Optional[list]) -> Optional[float]:
    if not nessai_records:
        return None
    vals = [r["js_mean"] for r in nessai_records if isinstance(r, dict) and "js_mean" in r]
    return mean(vals) if vals else None


def _n_compared(nessai_records: Optional[list]) -> Optional[int]:
    if not nessai_records:
        return None
    return sum(1 for r in nessai_records if isinstance(r, dict) and "js_mean" in r)


def collect_row(run: Dict[str, Any], target_params: List[str]) -> Dict[str, Any]:
    """One row of metrics for one run. Missing sources -> blank cells."""
    name = run["name"]
    print(f"Aggregating: {name}")
    test = _safe_load(run.get("test_results"))
    pp = _safe_load(run.get("pp_summary"))
    nessai = _safe_load(run.get("nessai_summary"))

    row: Dict[str, Any] = {"run": name}

    # --- test_results ---
    if test is not None:
        row["test_nll"] = test.get("test_nll")
        row["num_posterior_samples"] = test.get("num_posterior_samples")
        for p in target_params:
            for key in ("mae", "r2", "crps", "mean_std", "90_ci_coverage"):
                row[f"{p}_{key}"] = test.get(f"{p}_{key}")

    # --- pp_summary ---
    if pp is not None:
        per = pp.get("per_parameter", {})
        for p in target_params:
            ps = per.get(p, {})
            row[f"{p}_pp_ks"] = ps.get("ks_stat")
            row[f"{p}_pp_mad"] = ps.get("mean_abs_dev")
            cov = ps.get("coverage", {})
            row[f"{p}_pp_cov50"] = cov.get("50%")
            row[f"{p}_pp_cov90"] = cov.get("90%")
        joint = pp.get("joint", {})
        row["joint_pp_ks"] = joint.get("ks_stat")
        row["joint_pp_mad"] = joint.get("mean_abs_dev")

    # --- nessai_summary (per-event JSD averaged) ---
    if nessai is not None:
        for p in target_params:
            row[f"{p}_jsd"] = _agg_jsd(nessai, p)
        row["jsd_overall"] = _agg_jsd_overall(nessai)
        row["jsd_n_events"] = _n_compared(nessai)

    return row


# --- output helpers ---


def _fmt(v: Any, kind: str = "g") -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if kind == "pct":
            return f"{v:.1%}"
        return f"{v:.4f}"
    return str(v)


def write_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    cols: List[str] = ["run"]
    seen = set(cols)
    for r in rows:
        for k in r:
            if k not in seen:
                cols.append(k)
                seen.add(k)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {out_path}  ({len(rows)} rows × {len(cols)} cols)")


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def write_md(rows: List[Dict[str, Any]], target_params: List[str], out_path: Path) -> None:
    """Multi-section Markdown: easier to scan than one wide table."""
    blocks: List[str] = ["# Aggregate results\n"]

    # 1. Headline: test_nll + JSD overall + #events
    headers = ["run", "test_nll", "jsd_overall", "jsd_n_events"]
    table_rows = [
        [r["run"], _fmt(r.get("test_nll")), _fmt(r.get("jsd_overall")), _fmt(r.get("jsd_n_events"))]
        for r in rows
    ]
    blocks.append("## Headline\n\n" + _md_table(headers, table_rows) + "\n")

    # 2. Posterior point-estimate quality (MAE per target)
    headers = ["run"] + [f"{p}_mae" for p in target_params]
    table_rows = [[r["run"]] + [_fmt(r.get(f"{p}_mae")) for p in target_params] for r in rows]
    blocks.append("## Posterior mean MAE (lower is better)\n\n" + _md_table(headers, table_rows) + "\n")

    # 3. Per-target NLL surrogate: CRPS
    headers = ["run"] + [f"{p}_crps" for p in target_params]
    table_rows = [[r["run"]] + [_fmt(r.get(f"{p}_crps")) for p in target_params] for r in rows]
    blocks.append("## CRPS per target (lower is better)\n\n" + _md_table(headers, table_rows) + "\n")

    # 4. PP-plot calibration: KS + mean abs deviation per target
    headers = ["run"] + sum([[f"{p}_KS", f"{p}_MAD"] for p in target_params], [])
    table_rows = []
    for r in rows:
        row = [r["run"]]
        for p in target_params:
            row.extend([_fmt(r.get(f"{p}_pp_ks")), _fmt(r.get(f"{p}_pp_mad"))])
        table_rows.append(row)
    blocks.append("## PP calibration: KS sup-norm and L1 mean abs deviation\n\n"
                  + _md_table(headers, table_rows) + "\n")

    # 5. PP coverage at 90%
    headers = ["run"] + [f"{p}_cov90" for p in target_params] + ["joint_KS", "joint_MAD"]
    table_rows = []
    for r in rows:
        row = [r["run"]] + [_fmt(r.get(f"{p}_pp_cov90"), "pct") for p in target_params]
        row.extend([_fmt(r.get("joint_pp_ks")), _fmt(r.get("joint_pp_mad"))])
        table_rows.append(row)
    blocks.append("## PP coverage at 90% nominal + joint HPD\n\n" + _md_table(headers, table_rows) + "\n")

    # 6. JSD vs nessai reference, per target
    headers = ["run"] + [f"{p}_jsd" for p in target_params] + ["jsd_n_events"]
    table_rows = []
    for r in rows:
        row = [r["run"]] + [_fmt(r.get(f"{p}_jsd")) for p in target_params]
        row.append(_fmt(r.get("jsd_n_events")))
        table_rows.append(row)
    blocks.append("## JSD vs nessai reference (mean over events)\n\n" + _md_table(headers, table_rows) + "\n")

    out_path.write_text("\n".join(blocks))
    print(f"  wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="Path to manifest.json")
    p.add_argument("--output_dir", default=".", help="Where to write aggregate.{csv,md}")
    args = p.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    target_params = manifest.get("target_params", ["mass1", "mass2", "chi_eff", "distance"])

    rows = [collect_row(r, target_params) for r in manifest["runs"]]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out_dir / "aggregate.csv")
    write_md(rows, target_params, out_dir / "aggregate.md")


if __name__ == "__main__":
    main()
