"""N7-14 CONFIRMATORY test of Calibrated Small-Scale Decisions (CSD) on benchmarks it
was never developed on (docs/preregistration.md, Addendum 2 -- frozen before this
script was first run).

Frozen method: CSD-pooled. The transfer curve atanh(rho) = a + b*log10(C_T/C_s) is fit on
all 10 OLMES-10 tasks using ladder targets up to 530M only (the lab's situation: the
target, 1B, is beyond the calibration ladder). Predictions: 3-seed proxies at 150M, 300M
and 530M on SciQ, LAMBADA and BLiMP (re-scored DataDecide checkpoints,
data/n7_11_outputs) -> observed 3-seed 1B pair outcomes; the target reliability enters
only to make the probability refer to the observed (noisy) target ranking.

Baselines: noise-only (rho = 1); ranking with constant confidence (the OLMES-10 average
decision accuracy at that proxy size); log-linear extrapolation over 150M..s (defined
at 300M and 530M); plain ranking (descriptive only).
Hypotheses (pooled over benchmarks x proxy sizes; recipe-cluster bootstrap, B=200):
  H1  Brier(CSD) < Brier(ranking_constant)       -- CI upper bound of difference < 0
  H2  ECE(CSD) <= 0.05 and ECE(CSD) < ECE(noise_only)
  H3  Brier(CSD) < Brier(extrapolation)          -- CI upper bound < 0 (300M, 530M)
  H4  Brier(CSD) - Brier(noise_only)             -- CI upper bound < 0.005 (non-inferior)
Decision rule: criterion on the pooled value AND the predicted direction on >= 2 of 3
benchmarks (pooled over proxy sizes). Writes results/n7_14_confirmatory.json.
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


def _load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(os.path.dirname(__file__), file)
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


n702 = _load("n7_02_reliability", "n7_02_reliability.py")
n711 = _load("n7_11_analysis", "n7_11_analysis.py")

_SEED = 20261202
_B = 200
_TARGET = "1B"
_CURVE_MAX_TARGET = "530M"
_PROXIES = ("150M", "300M", "530M")
_BENCH = ("sciq", "lambada_openai", "blimp")
_AGG = "olmes_10_macro_avg"
_EXCLUDE = ("750M",)
_METHODS = ("csd", "noise_only", "ranking_constant", "extrapolation", "ranking")


def _rank_probs(z):
    d = z[:, None] - z[None, :]
    return np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))


def main() -> None:
    # ---- frozen ingredients from OLMES-10 (exploratory data) ----
    arr, sizes, _tok, compute, _recipes, tasks = n702._load()
    comps = [t for t in tasks if t != _AGG]
    order = {s: k for k, s in enumerate(sizes)}
    usable = [s for s in sizes if s not in _EXCLUDE]
    xs, ys = [], []
    for t in comps:
        for a, b in itertools.combinations(usable, 2):
            if order[b] <= order[_CURVE_MAX_TARGET]:
                xs.append(float(np.log10(compute[b] / compute[a])))
                ys.append(csd.transfer_rho(arr[t][a], arr[t][b]))
    curve = csd.fit_transfer_curve(xs, ys)
    const = {}
    for s in _PROXIES:
        accs = [
            csd.score_pairs(
                _rank_probs(csd.proxy_standardise(arr[t][s])["z"]),
                csd.pair_outcomes(arr[t][_TARGET]),
            )["accuracy"]
            for t in comps
        ]
        const[s] = float(np.mean(accs))
    del arr

    # ---- confirmatory data ----
    mats, recipes, missing = n711.load_matrices()
    if missing:
        raise SystemExit(f"incomplete outputs: {missing}")
    r = len(recipes)
    store = {m: {b: {} for b in _BENCH} for m in _METHODS}  # m -> b -> s -> (P, O)
    for b in _BENCH:
        tgt = mats[b][_TARGET]
        lam_t = csd.proxy_standardise(tgt)["lam"]
        outc = csd.pair_outcomes(tgt)
        for s in _PROXIES:
            p = mats[b][s]
            rho = csd.curve_rho(curve, float(np.log10(compute[_TARGET] / compute[s])))
            store["csd"][b][s] = (csd.csd_predict(p, rho, lam_t)["P"], outc)
            store["noise_only"][b][s] = (csd.csd_predict(p, 1.0, lam_t)["P"], outc)
            rk = _rank_probs(csd.proxy_standardise(p)["z"])
            store["ranking"][b][s] = (rk, outc)
            c = const[s]
            store["ranking_constant"][b][s] = (
                np.where(rk == 1.0, c, np.where(rk == 0.0, 1 - c, 0.5)),
                outc,
            )
            use = [x for x in _PROXIES if order[x] <= order[s]]
            if len(use) >= 2:
                xx = np.log10([compute[u] for u in use])
                yy = np.stack([mats[b][u].mean(1) for u in use], 1)
                coef = np.polyfit(xx, yy.T, 1)
                store["extrapolation"][b][s] = (
                    _rank_probs(coef[0] * np.log10(compute[_TARGET]) + coef[1]),
                    outc,
                )

    def brier(m, sel, bench=_BENCH, sizes_=_PROXIES):
        vals = [
            csd.score_pairs(pm[np.ix_(sel, sel)], oc[np.ix_(sel, sel)], sel)["brier"]
            for b in bench
            for s in sizes_
            if s in store[m][b]
            for pm, oc in [store[m][b][s]]
        ]
        return float(np.mean(vals))

    def ece(m):
        sc = [
            csd.score_pairs(*store[m][b][s]) for b in _BENCH for s in _PROXIES if s in store[m][b]
        ]
        return csd.expected_calibration_error(
            np.concatenate([x["p"] for x in sc]), np.concatenate([x["y"] for x in sc])
        )

    full = np.arange(r)
    idx = rl.cluster_bootstrap_indices(r, B=_B, seed=_SEED)
    ext_sizes = ("300M", "530M")
    point = {
        m: brier(m, full, sizes_=ext_sizes if m == "extrapolation" else _PROXIES) for m in _METHODS
    }
    comparisons = {
        "H1_csd_minus_ranking_constant": ("ranking_constant", _PROXIES),
        "H3_csd_minus_extrapolation": ("extrapolation", ext_sizes),
        "H4_csd_minus_noise_only": ("noise_only", _PROXIES),
    }
    diffs = {}
    for key, (m, sz) in comparisons.items():
        est = brier("csd", full, sizes_=sz) - brier(m, full, sizes_=sz)
        bs = [brier("csd", ii, sizes_=sz) - brier(m, ii, sizes_=sz) for ii in idx]
        per_b = {
            b: brier("csd", full, bench=(b,), sizes_=sz) - brier(m, full, bench=(b,), sizes_=sz)
            for b in _BENCH
        }
        diffs[key] = {
            "estimate": est,
            "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
            "per_benchmark": per_b,
        }
    eces = {m: ece(m) for m in _METHODS}
    per_b_ece = {
        b: {
            m: csd.expected_calibration_error(
                np.concatenate([csd.score_pairs(*store[m][b][s])["p"] for s in _PROXIES]),
                np.concatenate([csd.score_pairs(*store[m][b][s])["y"] for s in _PROXIES]),
            )["ece"]
            for m in ("csd", "noise_only")
        }
        for b in _BENCH
    }
    h = {
        "H1": (
            diffs["H1_csd_minus_ranking_constant"]["ci95"][1] < 0,
            sum(v < 0 for v in diffs["H1_csd_minus_ranking_constant"]["per_benchmark"].values()),
        ),
        "H2": (
            eces["csd"]["ece"] <= 0.05 and eces["csd"]["ece"] < eces["noise_only"]["ece"],
            sum(v["csd"] < v["noise_only"] for v in per_b_ece.values()),
        ),
        "H3": (
            diffs["H3_csd_minus_extrapolation"]["ci95"][1] < 0,
            sum(v < 0 for v in diffs["H3_csd_minus_extrapolation"]["per_benchmark"].values()),
        ),
        "H4": (
            diffs["H4_csd_minus_noise_only"]["ci95"][1] < 0.005,
            sum(v < 0.005 for v in diffs["H4_csd_minus_noise_only"]["per_benchmark"].values()),
        ),
    }
    decisions = {
        k: {
            "pooled_criterion_met": bool(c),
            "n_benchmarks_in_direction": int(n),
            "supported": bool(c and n >= 2),
        }
        for k, (c, n) in h.items()
    }
    per_size = {
        s: {m: brier(m, full, sizes_=(s,)) for m in _METHODS if s in store[m]["sciq"]}
        for s in _PROXIES
    }
    payload = {
        "status": "CONFIRMATORY (pre-registered N7-14, docs/preregistration.md Addendum 2)",
        "frozen_curve_from_olmes10_targets_le_530M": curve,
        "ranking_constant_confidence": const,
        "brier_pooled": point,
        "brier_by_proxy_size": per_size,
        "ece_pooled": {m: v["ece"] for m, v in eces.items()},
        "reliability_bins_csd": eces["csd"]["bins"],
        "ece_by_benchmark": per_b_ece,
        "differences": diffs,
        "decisions": decisions,
        "bootstrap": {"B": _B, "seed": _SEED, "unit": "recipe (cluster)"},
    }
    provenance.write_result(
        "results/n7_14_confirmatory.json",
        payload=payload,
        config={
            "task": "N7-14",
            "seed": _SEED,
            "dataset_revision": dd.cached_revision("macro_avg"),
        },
    )
    print(
        "wrote results/n7_14_confirmatory.json", {k: v["supported"] for k, v in decisions.items()}
    )


if __name__ == "__main__":
    main()
