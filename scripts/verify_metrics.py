#!/usr/bin/env python3
"""Recompute routing metrics from this release's frozen test signals.

Copyright (c) 2026 Haoyang Chen. All rights reserved.

NumPy-only verification: does not load a checkpoint, CLIP, CUB images, PyTorch,
or any upstream source file. ``results/test_signals.npz`` contains derived
labels, predictions, margins, confidences and reconstruction cosines, but no
raw images, embeddings, or model weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def summarize(preds: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    preds = preds.astype(np.int64)
    labels = labels.astype(np.int64)
    groups = groups.astype(np.int64)
    group_acc = {}
    for g in sorted(int(x) for x in np.unique(groups)):
        mask = groups == g
        group_acc[str(g)] = float((preds[mask] == labels[mask]).mean() * 100.0)
    avg = float((preds == labels).mean() * 100.0)
    worst = min(group_acc.values())
    return {"avg": avg, "worst": worst, "gap": avg - worst, "groups": group_acc}


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def compare(actual: dict, expected: dict, tol: float, label: str, errors: list[str]) -> None:
    for key in ("avg", "worst", "gap"):
        if not close(actual[key], expected[key], tol):
            errors.append(f"{label}.{key}: recomputed {actual[key]:.10f} vs file {expected[key]:.10f}")
    if actual["groups"].keys() != expected["groups"].keys():
        errors.append(f"{label}.groups: recomputed {sorted(actual['groups'])} vs file {sorted(expected['groups'])}")
        return
    for g, expected_value in expected["groups"].items():
        if not close(actual["groups"][g], expected_value, tol):
            errors.append(
                f"{label}.groups.{g}: recomputed {actual['groups'][g]:.10f} vs file {expected_value:.10f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", default="results/test_signals.npz")
    parser.add_argument("--hybrid-json", default="results/canonical_hybrid/hybrid_metrics.json")
    parser.add_argument("--official-json", default="results/canonical_official/metrics.json")
    parser.add_argument("--out-csv", default="results/recomputed_metrics.csv")
    parser.add_argument("--tol", type=float, default=1e-3, help="tolerance in percentage points")
    args = parser.parse_args()

    root = Path.cwd()
    signals_path = (root / args.signals).resolve() if not Path(args.signals).is_absolute() else Path(args.signals)
    hybrid_path = (root / args.hybrid_json).resolve() if not Path(args.hybrid_json).is_absolute() else Path(args.hybrid_json)
    official_path = (root / args.official_json).resolve() if not Path(args.official_json).is_absolute() else Path(args.official_json)
    out_path = (root / args.out_csv).resolve() if not Path(args.out_csv).is_absolute() else Path(args.out_csv)

    z = np.load(signals_path)
    required = {
        "labels", "groups", "pred_before", "pred_after", "pred_soft_blend",
        "margin_before", "margin_after", "conf_before", "conf_after", "recon_cos",
    }
    if not required.issubset(set(z.files)):
        raise SystemExit(f"missing arrays: {sorted(required - set(z.files))}")
    labels, groups = z["labels"], z["groups"]
    before_pred, after_pred = z["pred_before"], z["pred_after"]
    delta_conf = z["conf_after"] - z["conf_before"]
    metrics = json.loads(hybrid_path.read_text(encoding="utf-8"))
    expected_configs = metrics["configs"]
    errors: list[str] = []

    if len(labels) != 5794 or len(groups) != 5794:
        errors.append(f"expected 5794 test samples, got {len(labels)} labels / {len(groups)} groups")

    # Rebuild each policy from per-sample evidence and the recorded thresholds.
    masks = {
        "best_margin": z["margin_after"] >= z["margin_before"],
        "best_conf": z["conf_after"] >= z["conf_before"],
        "calibrated_delta": delta_conf >= expected_configs["calibrated_delta"]["delta_threshold"],
        "calibrated_recon": z["recon_cos"] >= expected_configs["calibrated_recon"]["recon_threshold"],
        "combined": (
            (delta_conf >= expected_configs["combined"]["delta_threshold"])
            & (z["recon_cos"] >= expected_configs["combined"]["recon_threshold"])
        ),
    }
    static_mode = expected_configs["static_group"]["static_group_mode"]
    masks["static_group"] = np.isin(groups, [int(g) for g, mode in static_mode.items() if mode == "debias"])
    masks["experiment_static"] = masks["static_group"]
    correct_before = before_pred == labels
    correct_after = after_pred == labels
    masks["oracle_per_sample"] = np.where(
        correct_after & ~correct_before,
        True,
        np.where(correct_before & ~correct_after, False, z["conf_after"] >= z["conf_before"]),
    )

    rows = []
    recalculated = {"before": summarize(before_pred, labels, groups)}
    compare(recalculated["before"], metrics["before"], args.tol, "before", errors)
    rows.append(("before", *[recalculated["before"][k] for k in ("avg", "worst", "gap")], 0, len(labels)))
    recalculated["after_debias"] = summarize(after_pred, labels, groups)
    compare(recalculated["after_debias"], metrics["after_debias"], args.tol, "after_debias", errors)
    rows.append(("after_debias", *[recalculated["after_debias"][k] for k in ("avg", "worst", "gap")], len(labels), len(labels)))

    max_abs_diff = 0.0
    policies = set(masks) | {"soft_blend"}
    for section in ("hybrid_results", "routing_stats"):
        keys = set(metrics[section])
        if keys != policies:
            errors.append(f"{section}: missing {sorted(policies - keys)}, unexpected {sorted(keys - policies)}")

    for name, expected in metrics["hybrid_results"].items():
        if name not in policies or name not in metrics["routing_stats"]:
            continue
        if name == "soft_blend":
            pred = z["pred_soft_blend"]
            use_count = len(labels)
        else:
            mask = masks[name]
            pred = np.where(mask, after_pred, before_pred)
            use_count = int(mask.sum())
        got = summarize(pred, labels, groups)
        recalculated[name] = got
        compare(got, expected, args.tol, name, errors)
        for key in ("avg", "worst", "gap"):
            max_abs_diff = max(max_abs_diff, abs(got[key] - expected[key]))
        stats = metrics["routing_stats"][name]
        for field, count in (("n_total", len(labels)), ("n_use_debias", use_count),
                             ("n_use_original", len(labels) - use_count)):
            if stats.get(field) != count:
                errors.append(f"{name}.{field}: recomputed {count} vs file {stats.get(field)}")
        rows.append((name, got["avg"], got["worst"], got["gap"], use_count, len(labels)))

    official = json.loads(official_path.read_text(encoding="utf-8"))
    for key in ("eval_before", "eval_after"):
        label = "before" if key == "eval_before" else "after_debias"
        compare(recalculated[label], official[key], args.tol, f"official.{key}", errors)

    if errors:
        print("FAILED", file=sys.stderr)
        for error in errors:
            print(" - " + error, file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["policy", "avg_acc_pct", "worst_group_acc_pct", "gap_pp", "n_use_debias", "n_total"])
        for row in rows:
            writer.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in row])

    print(f"Samples: {len(labels)}; groups: {sorted(int(g) for g in np.unique(groups))}")
    print(f"Policies/rows checked: {len(rows)}; max |recomputed - saved| = {max_abs_diff:.3e} pp")
    print(f"Tolerance: {args.tol} percentage points")
    print(f"Wrote: {out_path}")
    print("PASS: recomputed metrics match canonical JSON and official/hybrid baselines agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
