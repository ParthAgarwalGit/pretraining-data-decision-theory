"""N7-08 (EXPLORATORY): does the N7-06 decomposition depend on the choice of target?

Repeats the N7-06 decomposition (pdt.analysis.decomposition, Gaussian empirical Bayes)
under alternative target definitions on the same DataDecide final checkpoints:
  * target scale 530M instead of 1B (proxies below it: 60M, 150M, 300M);
  * metric `acc_per_char` instead of the per-task `primary_metric` (1B and 530M targets).
Questions: is the target ceiling (1 - target_noise_err) similarly below 1, and does true
cross-scale reordering still shrink as the proxy approaches the target? 750M is
off-ladder and never used. The data were examined before (exploratory throughout);
`acc_per_char` shares models and items with primary_metric, so it is a sensitivity
check, not independent evidence. 10-task means use shared recipe-cluster resamples.
Writes results/n7_08_alt_targets.json.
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

_SEED = 20261129
_B = 200
_DRAWS = 300
_AGG = "olmes_10_macro_avg"
_CONFIGS = [  # (metric, target, proxies)
    ("primary_metric", "1B", ("60M", "150M", "300M", "530M")),
    ("primary_metric", "530M", ("60M", "150M", "300M")),
    ("acc_per_char", "1B", ("60M", "150M", "300M", "530M")),
    ("acc_per_char", "530M", ("60M", "150M", "300M")),
]
_KEYS = ("da_obs", "ceiling", "reorder", "proxy_noise_err")


def _vec(p, t, ids, seed):
    f = dc.fit_decomposition(p, t, ids, n_draws=_DRAWS, seed=seed)
    return [f[k] for k in _KEYS]


def _config(arr, tasks, target, proxies, r):
    comps = [t for t in tasks if t != _AGG]
    idx = rl.cluster_bootstrap_indices(r, B=_B, seed=_SEED)
    seeds = np.random.default_rng(_SEED + 1).integers(2**31, size=_B + 1)
    out = {"retest": {}, "proxies": {}}
    retest_pt = [rl.retest_agreement(arr[t][target], np.arange(r))["mean"] for t in comps]
    retest_bs = [
        np.mean([rl.retest_agreement(arr[t][target][i], i)["mean"] for t in comps]) for i in idx
    ]
    out["retest"] = {
        "mean10": float(np.mean(retest_pt)),
        "ci95": [float(x) for x in np.percentile(retest_bs, [2.5, 97.5])],
    }
    for size in proxies:
        pt = np.mean(
            [_vec(arr[t][size], arr[t][target], np.arange(r), int(seeds[0])) for t in comps], axis=0
        )
        bs = np.array(
            [
                np.mean(
                    [_vec(arr[t][size][i], arr[t][target][i], i, int(s)) for t in comps], axis=0
                )
                for i, s in zip(idx, seeds[1:], strict=True)
            ]
        )
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out["proxies"][size] = {
            k: {"estimate": float(pt[n]), "ci95": [float(lo[n]), float(hi[n])]}
            for n, k in enumerate(_KEYS)
        }
    return out


def main() -> None:
    results = {}
    for metric in sorted({c[0] for c in _CONFIGS}):
        n702._METRIC = metric
        arr, _sizes, _tok, _comp, recipes, tasks = n702._load()
        for m, target, proxies in _CONFIGS:
            if m == metric:
                results[f"{metric}|{target}"] = _config(arr, tasks, target, proxies, len(recipes))
        del arr
    payload = {
        "status": "EXPLORATORY -- target-definition sensitivity of the N7-06 decomposition",
        "configs": [{"metric": m, "target": t, "proxies": list(p)} for m, t, p in _CONFIGS],
        "estimands": list(_KEYS),
        "bootstrap": {"B": _B, "seed": _SEED, "unit": "recipe (cluster)"},
        "posterior_draws": _DRAWS,
        "results": results,
    }
    provenance.write_result(
        "results/n7_08_alt_targets.json",
        payload=payload,
        config={
            "task": "N7-08",
            "seed": _SEED,
            "dataset_revision": dd.cached_revision("macro_avg"),
        },
    )
    print("wrote results/n7_08_alt_targets.json")


if __name__ == "__main__":
    main()
