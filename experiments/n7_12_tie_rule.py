"""N7-12 (EXPLORATORY, stretch): a tie-aware decision rule for small-scale data decisions.

Rule R_c at proxy size s: for a recipe pair, compute the proxy z-score
z = |gap of 3-seed proxy means| / (pooled proxy seed SD * sqrt(2/3)). If z >= c, declare
the proxy's winner; otherwise report "too close to call at this scale".
For each c, coverage = share of pairs decided; selective accuracy = share of decided
pairs whose declared winner is right, judged against
  * latent: the noise-free 1B means (posterior probability from the N7-03 Gaussian
    empirical-Bayes model; posterior mean over draws), and
  * observed: the 3-seed 1B target (DataDecide-style, includes target noise).
Calibration is leave-one-task-out: c is the smallest grid value whose pooled latent
selective accuracy on the other 9 tasks is >= the requested level; it is then applied to
the held-out task. Also reported: how large the true 1B gap is (posterior mean |gap| in
1B seed-SD units) for pairs the rule calls ties vs pairs it decides.
Writes results/n7_12_tie_rule.json.
"""

from __future__ import annotations

import importlib.util
import os
import sys

for _blas_env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_env_var, "1")

import numpy as np  # noqa: E402

from pdt import provenance  # noqa: E402
from pdt.analysis import decomposition as dc  # noqa: E402
from pdt.analysis import reliability as rl  # noqa: E402
from pdt.data import datadecide as dd  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "n7_02_reliability", os.path.join(os.path.dirname(__file__), "n7_02_reliability.py")
)
n702 = importlib.util.module_from_spec(_SPEC)
sys.modules["n7_02_reliability"] = n702
_SPEC.loader.exec_module(n702)

_SEED = 20261130
_DRAWS = 2000
_TARGET = "1B"
_AGG = "olmes_10_macro_avg"
_SIZES = ("60M", "150M", "300M", "530M")
_LEVELS = (0.90, 0.95)
_GRID = np.round(np.arange(0.0, 8.01, 0.1), 2)


def _pair_table(p, t, seed):
    """Per pair: proxy z, proxy sign, observed target sign, latent P(proxy sign is right),
    posterior mean |1B gap| in 1B seed-SD units."""
    r = p.shape[0]
    i, j = rl.pair_index(np.arange(r))
    pm = p.mean(1)
    gap = pm[i] - pm[j]
    z = np.abs(gap) / (rl.pooled_sd(p) * np.sqrt(2.0 / 3.0))
    sgn = np.sign(gap)
    obs = np.sign(t.mean(1)[i] - t.mean(1)[j])
    post = dc._posterior(p, t)
    mu = dc._draw_mu(post, _DRAWS, np.random.default_rng(seed))[:, :, 1]  # (D, R) target
    dmu = mu[:, i] - mu[:, j]
    p_right = np.mean(np.sign(dmu) == sgn[None, :], axis=0)
    true_gap = np.abs(dmu.mean(0)) / rl.pooled_sd(t)
    return {"z": z, "sgn": sgn, "obs": obs, "p_right": p_right, "true_gap": true_gap}


def _curve(tabs, c):
    dec = np.concatenate([tb["z"] >= c for tb in tabs])
    pr = np.concatenate([tb["p_right"] for tb in tabs])
    ok = np.concatenate([(tb["sgn"] == tb["obs"]) & (tb["obs"] != 0) for tb in tabs])
    if not dec.any():
        return 0.0, np.nan, np.nan
    return float(dec.mean()), float(pr[dec].mean()), float(ok[dec].mean())


def main() -> None:
    arr, _sizes, _tok, _comp, _recipes, tasks = n702._load()
    comps = [t for t in tasks if t != _AGG]
    rng = np.random.default_rng(_SEED)
    results = {}
    for size in _SIZES:
        tabs = {
            t: _pair_table(arr[t][size], arr[t][_TARGET], int(rng.integers(2**31))) for t in comps
        }
        curve = [
            dict(
                zip(
                    ("c", "coverage", "sel_acc_latent", "sel_acc_observed"),
                    (float(c), *_curve(list(tabs.values()), c)),
                    strict=True,
                )
            )
            for c in _GRID
        ]
        loto = {}
        for level in _LEVELS:
            per_task = {}
            for held in comps:
                train = [tabs[t] for t in comps if t != held]
                c_star = next((c for c in _GRID if _curve(train, c)[1] >= level), _GRID[-1])
                cov, lat, obs = _curve([tabs[held]], c_star)
                tb = tabs[held]
                tie = tb["z"] < c_star
                per_task[held] = {
                    "c": float(c_star),
                    "coverage": cov,
                    "sel_acc_latent": lat,
                    "sel_acc_observed": obs,
                    "true_gap_sd_ties_median": float(np.median(tb["true_gap"][tie]))
                    if tie.any()
                    else None,
                    "true_gap_sd_decided_median": float(np.median(tb["true_gap"][~tie]))
                    if (~tie).any()
                    else None,
                }
            vals = list(per_task.values())
            loto[str(level)] = {
                "per_task": per_task,
                "mean": {
                    k: float(np.nanmean([v[k] for v in vals if v[k] is not None]))
                    for k in (
                        "c",
                        "coverage",
                        "sel_acc_latent",
                        "sel_acc_observed",
                        "true_gap_sd_ties_median",
                        "true_gap_sd_decided_median",
                    )
                },
                "min_sel_acc_latent": float(np.nanmin([v["sel_acc_latent"] for v in vals])),
            }
        unrestricted = _curve(list(tabs.values()), 0.0)
        results[size] = {
            "always_decide": {
                "coverage": unrestricted[0],
                "sel_acc_latent": unrestricted[1],
                "sel_acc_observed": unrestricted[2],
            },
            "curve_pooled": curve,
            "loto": loto,
        }
    payload = {
        "status": "EXPLORATORY (stretch N7-12) -- tie-aware rule, leave-one-task-out calibrated",
        "target": _TARGET,
        "levels": list(_LEVELS),
        "grid": {"min": float(_GRID[0]), "max": float(_GRID[-1]), "step": 0.1},
        "posterior_draws": _DRAWS,
        "results": results,
    }
    provenance.write_result(
        "results/n7_12_tie_rule.json",
        payload=payload,
        config={
            "task": "N7-12",
            "seed": _SEED,
            "dataset_revision": dd.cached_revision("macro_avg"),
        },
    )
    print("wrote results/n7_12_tie_rule.json")


if __name__ == "__main__":
    main()
