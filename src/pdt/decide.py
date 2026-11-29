"""`python -m pdt.decide`: Calibrated Small-Scale Decisions for your own data recipes.

Input: a CSV with one row per (recipe, proxy size, seed, task) and columns
    recipe, size, compute, seed, task, score
where `compute` is the training compute of that proxy run (FLOPs, e.g. 6 * params *
tokens) and higher `score` is better. Give the target's compute with --target-compute.

For each task, using the largest proxy size in the file (or --proxy-size), it prints:
  * P(A beats B at the target) for every recipe pair, marking "too close to call"
    pairs (no side reaches --confidence);
  * P(each recipe is the best at the target) -- model-based, not separately validated;
  * advisory next-run options: one more seed at the proxy size vs. the same seeds at
    a 2x / 4x larger proxy, by how many pairs they would likely settle per unit compute.

Method and evidence: pdt.analysis.csd; docs/preregistration.md Addendum 2;
results/n7_14_confirmatory.json (calibrated on held-out benchmarks for 150M-530M
proxies -> 1B targets). The transfer curve below was fit on the DataDecide ladder with
targets up to 530M. Beyond a 1B-scale target, or beyond the ladder's compute ratios, the
reordering risk is extrapolated and the tool says so.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np

from pdt.analysis import csd

# Frozen transfer curve (results/n7_14_confirmatory.json,
# "frozen_curve_from_olmes10_targets_le_530M").
CURVE = {"a": 2.4711, "b": -0.5050}
# Validated range: DataDecide target compute up to the 1B run (~7.1e20 FLOPs) and log10
# compute ratios covered by the ladder fit (up to ~4.25 decades).
MAX_VALIDATED_TARGET_FLOPS = 7.1e20
MAX_LADDER_LOG_RATIO = 4.25


def _read(path: str):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    need = {"recipe", "size", "compute", "seed", "task", "score"}
    if not rows or not need <= set(rows[0]):
        raise SystemExit(f"CSV must have columns {sorted(need)}")
    return rows


def _matrix(rows, task, size):
    cell = defaultdict(dict)
    comp = set()
    for r in rows:
        if r["task"] == task and r["size"] == size:
            cell[r["recipe"]][r["seed"]] = float(r["score"])
            comp.add(float(r["compute"]))
    recipes = sorted(cell)
    k = min(len(v) for v in cell.values())
    if k < 2:
        raise SystemExit(f"{task}/{size}: need >= 2 seeds per recipe (found {k})")
    m = np.array([[cell[rc][s] for s in sorted(cell[rc])[:k]] for rc in recipes])
    return recipes, m, float(np.mean(sorted(comp)))


def analyse(rows, target_compute, confidence=0.9, proxy_size=None):
    """Return a dict per task with probabilities, P(best), ties and next-run options."""
    out = {}
    for task in sorted({r["task"] for r in rows}):
        sizes = {r["size"]: float(r["compute"]) for r in rows if r["task"] == task}
        size = proxy_size or max(sizes, key=sizes.get)
        recipes, m, c_s = _matrix(rows, task, size)
        log_ratio = float(np.log10(target_compute / c_s))
        rho = csd.curve_rho(CURVE, log_ratio)
        pred = csd.csd_predict(m, rho, 1.0)
        p = pred["P"]
        pairs, ties = [], []
        for i in range(len(recipes)):
            for j in range(i + 1, len(recipes)):
                pij = float(p[i, j])
                win, lose, pw = (i, j, pij) if pij >= 0.5 else (j, i, 1 - pij)
                entry = (recipes[win], recipes[lose], pw)
                (pairs if pw >= confidence else ties).append(entry)
        pbest = csd.prob_best(pred["z"], pred["c"])
        # Advisory next runs: assume the current standardised gaps persist; more seeds
        # raise reliability, a larger proxy raises rho (and keeps the seed count).
        k = m.shape[1]
        lam, v, n = pred["lam"], pred["V"], pred["noise_var"]
        sig = max(v - n, 1e-12)

        def settled(c, z=pred["z"]):
            pp = csd.pairwise_win_prob(z, c)
            iu = np.triu_indices(len(z), 1)
            return int(np.sum(np.maximum(pp[iu], 1 - pp[iu]) >= confidence))

        options = []
        lam_more = sig / (sig + n * k / (k + 1)) if n > 0 else lam
        options.append(("+1 seed at " + size, len(recipes) * c_s, settled(rho * np.sqrt(lam_more))))
        for mult in (2, 4):
            rho_up = csd.curve_rho(CURVE, float(np.log10(target_compute / (mult * c_s))))
            options.append(
                (
                    f"{k} seeds at {mult}x the proxy compute",
                    len(recipes) * k * mult * c_s,
                    settled(rho_up * np.sqrt(lam)),
                )
            )
        warnings = []
        if target_compute > MAX_VALIDATED_TARGET_FLOPS:
            warnings.append(
                "target is larger than the 1B-scale targets CSD was validated on; the "
                "reordering risk is extrapolated"
            )
        if log_ratio > MAX_LADDER_LOG_RATIO:
            warnings.append("target/proxy compute ratio exceeds the calibration ladder")
        if lam < 0.5:
            warnings.append(
                f"proxy is noisy here (reliability {lam:.2f}): more seeds will help most"
            )
        out[task] = {
            "proxy_size": size,
            "seeds": k,
            "rho": rho,
            "proxy_reliability": lam,
            "decided": sorted(pairs, key=lambda e: -e[2]),
            "too_close_to_call": sorted(ties, key=lambda e: -e[2]),
            "p_best": dict(zip(recipes, map(float, pbest), strict=True)),
            "next_runs": options,
            "current_settled": settled(pred["c"]),
            "warnings": warnings,
        }
    return out


def _print(res, confidence):
    for task, r in res.items():
        print(
            f"\n== {task}: proxy {r['proxy_size']} x {r['seeds']} seeds | transfer "
            f"rho {r['rho']:.2f} | proxy reliability {r['proxy_reliability']:.2f}"
        )
        for w in r["warnings"]:
            print(f"   WARNING: {w}")
        print("   P(best at target):")
        for rec, pb in sorted(r["p_best"].items(), key=lambda e: -e[1])[:5]:
            print(f"     {pb:6.1%}  {rec}")
        print(f"   Decided (>= {confidence:.0%}): {len(r['decided'])} pairs")
        for a, b, p in r["decided"][:10]:
            print(f"     {p:6.1%}  {a} > {b}")
        print(f"   Too close to call: {len(r['too_close_to_call'])} pairs")
        for a, b, p in r["too_close_to_call"][:5]:
            print(f"     {p:6.1%}  {a} vs {b}")
        print(f"   Next runs (advisory; pairs settled now: {r['current_settled']}):")
        for name, cost, settled in r["next_runs"]:
            print(f"     {name:38s} ~{cost:.2e} FLOPs -> ~{settled} pairs settled")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pdt.decide", description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--target-compute", type=float, required=True, help="target FLOPs")
    ap.add_argument("--confidence", type=float, default=0.9)
    ap.add_argument("--proxy-size", default=None)
    args = ap.parse_args(argv)
    res = analyse(_read(args.csv), args.target_compute, args.confidence, args.proxy_size)
    _print(res, args.confidence)
    return 0


if __name__ == "__main__":
    sys.exit(main())
