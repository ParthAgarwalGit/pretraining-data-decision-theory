"""N7-14 development (EXPLORATORY, OLMES-10 only): fit and choose the CSD variant.

1. Transfer-curve data: for every task and every ladder pair (s < T, 750M excluded),
   the EB transfer correlation rho(s -> T) against log10(compute_T / compute_s).
2. Leave-one-task-out evaluation of predicting the observed 3-seed 1B pair outcomes from
   3-seed proxies at 60M / 150M / 300M / 530M, with the transfer curve fitted on the
   other 9 tasks under two regimes: all targets up to 1B ("in_range"), and targets up to
   530M only ("scale_extrapolation" -- the lab's situation of predicting a larger model
   than the ladder covers).
Methods: CSD-pooled (rho from the curve), CSD-anchored (task level from the adjacent
smaller proxy scale, pooled slope), noise-only (rho = 1), plain ranking (P in {0, 1}),
log-linear extrapolation over proxy sizes up to s (P in {0, 1}), and ranking_constant:
the proxy ranking with every decision given the average decision accuracy at that proxy
size on the other 9 tasks (what a lab could do with published DataDecide numbers).
Scores: Brier (primary), accuracy, ECE; recipe-cluster bootstrap CIs of Brier
differences vs CSD-pooled. The SciQ/LAMBADA/BLiMP data are NOT used here.
Writes results/n7_14_dev.json.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import sys

for _blas_env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_env_var, "1")

import numpy as np  # noqa: E402

from pdt import provenance  # noqa: E402
from pdt.analysis import csd  # noqa: E402
from pdt.analysis import reliability as rl  # noqa: E402
from pdt.data import datadecide as dd  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "n7_02_reliability", os.path.join(os.path.dirname(__file__), "n7_02_reliability.py")
)
n702 = importlib.util.module_from_spec(_SPEC)
sys.modules["n7_02_reliability"] = n702
_SPEC.loader.exec_module(n702)

_SEED = 20261201
_B = 200
_TARGET = "1B"
_AGG = "olmes_10_macro_avg"
_EXCLUDE = ("750M",)
_PROXIES = ("60M", "150M", "300M", "530M")
_ANCHOR = {"60M": "20M", "150M": "90M", "300M": "150M", "530M": "300M"}
_REGIMES = {"in_range": "1B", "scale_extrapolation": "530M"}
_METHODS = (
    "csd_pooled",
    "csd_anchored",
    "noise_only",
    "ranking",
    "ranking_constant",
    "extrapolation",
)


def _ladder(arr, tasks, sizes, compute):
    pts = []
    usable = [s for s in sizes if s not in _EXCLUDE]
    for t in tasks:
        for a, b in itertools.combinations(usable, 2):
            rho = csd.transfer_rho(arr[t][a], arr[t][b])
            pts.append(
                {
                    "task": t,
                    "s": a,
                    "T": b,
                    "r": float(np.log10(compute[b] / compute[a])),
                    "log_cs": float(np.log10(compute[a])),
                    "rho": rho,
                }
            )
    return pts


def _fit(pts, tasks, max_target, sizes):
    order = {s: k for k, s in enumerate(sizes)}
    sel = [p for p in pts if p["task"] in tasks and order[p["T"]] <= order[max_target]]
    return csd.fit_transfer_curve([p["r"] for p in sel], [p["rho"] for p in sel])


def _extrap_prob(arr_t, s, sizes, compute):
    """Deterministic sign from per-recipe log-linear extrapolation over proxy sizes from
    60M up to s (needs >= 2 sizes)."""
    order = {x: k for k, x in enumerate(sizes)}
    use = [x for x in sizes if x not in _EXCLUDE and order["60M"] <= order[x] <= order[s]]
    if len(use) < 2:
        return None
    x = np.log10([compute[u] for u in use])
    y = np.stack([arr_t[u].mean(1) for u in use], 1)  # (R, n_sizes)
    coef = np.polyfit(x, y.T, 1)  # (2, R)
    pred = coef[0] * np.log10(compute[_TARGET]) + coef[1]
    d = pred[:, None] - pred[None, :]
    return np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))


def _probs(arr_t, s, curve, compute, sizes, lam_t):
    r_st = float(np.log10(compute[_TARGET] / compute[s]))
    out = {}
    rho_p = csd.curve_rho(curve, r_st)
    out["csd_pooled"] = csd.csd_predict(arr_t[s], rho_p, lam_t)["P"]
    anc = _ANCHOR[s]
    rho_obs = csd.transfer_rho(arr_t[anc], arr_t[s])
    r_anc = float(np.log10(compute[s] / compute[anc]))
    rho_a = rho_p if np.isnan(rho_obs) else csd.anchored_rho(curve, rho_obs, r_anc, r_st)
    out["csd_anchored"] = csd.csd_predict(arr_t[s], rho_a, lam_t)["P"]
    out["noise_only"] = csd.csd_predict(arr_t[s], 1.0, lam_t)["P"]
    z = csd.proxy_standardise(arr_t[s])["z"]
    d = z[:, None] - z[None, :]
    out["ranking"] = np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))
    ex = _extrap_prob(arr_t, s, sizes, compute)
    if ex is not None:
        out["extrapolation"] = ex
    return out, {"rho_pooled": rho_p, "rho_anchored": rho_a}


def main() -> None:
    arr, sizes, _tok, compute, recipes, tasks = n702._load()
    comps = [t for t in tasks if t != _AGG]
    r = len(recipes)
    pts = _ladder(arr, comps, sizes, compute)
    curve_all = {k: _fit(pts, comps, mt, sizes) for k, mt in _REGIMES.items()}
    # Does the proxy size matter beyond the compute ratio? (diagnostic)
    ok = [p for p in pts if not np.isnan(p["rho"])]
    xx = np.column_stack([np.ones(len(ok)), [p["r"] for p in ok], [p["log_cs"] for p in ok]])
    yy = np.arctanh(np.clip([p["rho"] for p in ok], -0.999, 0.999))
    beta, *_ = np.linalg.lstsq(xx, yy, rcond=None)

    idx = rl.cluster_bootstrap_indices(r, B=_B, seed=_SEED)
    results = {}
    for regime, max_t in _REGIMES.items():
        results[regime] = {}
        for s in _PROXIES:
            per_task = {}
            store = {m: [] for m in _METHODS}  # per task: (P matrix, outcome matrix)
            acc_s = {}
            for t in comps:  # observed decision accuracy of the plain ranking per task
                zt = csd.proxy_standardise(arr[t][s])["z"]
                dt = zt[:, None] - zt[None, :]
                rk = np.where(dt > 0, 1.0, np.where(dt < 0, 0.0, 0.5))
                acc_s[t] = csd.score_pairs(rk, csd.pair_outcomes(arr[t][_TARGET]))["accuracy"]
            for held in comps:
                curve = _fit(pts, [t for t in comps if t != held], max_t, sizes)
                lam_t = csd.proxy_standardise(arr[held][_TARGET])["lam"]
                probs, rhos = _probs(arr[held], s, curve, compute, sizes, lam_t)
                outc = csd.pair_outcomes(arr[held][_TARGET])
                per_task[held] = rhos
                const = float(np.mean([acc_s[t] for t in comps if t != held]))
                rk = probs["ranking"]
                probs["ranking_constant"] = np.where(
                    rk == 1.0, const, np.where(rk == 0.0, 1.0 - const, 0.5)
                )
                for m, pm in probs.items():
                    store[m].append((pm, outc))
            summ = {}
            for m, lst in store.items():
                if not lst:
                    continue
                sc = [csd.score_pairs(pm, oc) for pm, oc in lst]
                p = np.concatenate([x["p"] for x in sc])
                y = np.concatenate([x["y"] for x in sc])
                summ[m] = {
                    "brier": float(np.mean([x["brier"] for x in sc])),
                    "accuracy": float(np.mean([x["accuracy"] for x in sc])),
                    "ece": csd.expected_calibration_error(p, y)["ece"],
                }
            # recipe-cluster bootstrap of Brier differences vs CSD-pooled (curves fixed)
            diffs = {m: [] for m in store if m != "csd_pooled" and store[m]}
            for ii in idx:
                base = np.mean(
                    [
                        csd.score_pairs(pm[np.ix_(ii, ii)], oc[np.ix_(ii, ii)], ii)["brier"]
                        for pm, oc in store["csd_pooled"]
                    ]
                )
                for m in diffs:
                    other = np.mean(
                        [
                            csd.score_pairs(pm[np.ix_(ii, ii)], oc[np.ix_(ii, ii)], ii)["brier"]
                            for pm, oc in store[m]
                        ]
                    )
                    diffs[m].append(base - other)
            for m, v in diffs.items():
                summ[m]["brier_csd_pooled_minus_this"] = {
                    "estimate": summ["csd_pooled"]["brier"] - summ[m]["brier"],
                    "ci95": [float(x) for x in np.percentile(v, [2.5, 97.5])],
                }
            results[regime][s] = {"methods": summ, "rho_per_task": per_task}
    payload = {
        "status": "EXPLORATORY development of CSD on OLMES-10 (new benchmarks untouched)",
        "target": _TARGET,
        "transfer_curves": curve_all,
        "curve_diagnostic_with_log_proxy_compute": {
            "intercept": float(beta[0]),
            "b_log_ratio": float(beta[1]),
            "b_log_proxy_compute": float(beta[2]),
        },
        "ladder_points": pts,
        "loto": results,
        "bootstrap": {"B": _B, "seed": _SEED, "unit": "recipe (cluster)"},
    }
    provenance.write_result(
        "results/n7_14_dev.json",
        payload=payload,
        config={
            "task": "N7-14-dev",
            "seed": _SEED,
            "dataset_revision": dd.cached_revision("macro_avg"),
        },
    )
    print("wrote results/n7_14_dev.json")


if __name__ == "__main__":
    main()
