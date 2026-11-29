"""Calibrated Small-Scale Decisions (CSD, Phase 7 N7-14).

Turns small-scale proxy runs into calibrated probabilities that one data recipe beats
another at a larger target scale, accounting for three error sources:

* proxy seed noise -- estimated from the lab's own seeds;
* true cross-scale reordering -- via the *transfer correlation* rho(s -> T) between true
  recipe means at proxy scale s and target scale T, learned from a model ladder
  (DataDecide) as a function of the compute ratio;
* target noise -- only when the event of interest is the lab's own noisy target
  measurement (used for evaluation), not the true target means.

Model (Gaussian, per task). Recipe r has true means (mu_s,r, mu_T,r), jointly Gaussian
across recipes with correlation rho. The lab observes the k-seed proxy mean
ybar_r = mu_s,r + noise (variance n = sigma_s^2 / k). With V = Var_r(ybar_r) and proxy
reliability lam = (V - n) / V, the correlation between ybar_r and mu_T,r is
c = rho * sqrt(lam). In standard units z_r = (ybar_r - mean) / sqrt(V):

    mu_T,r (standardised) | ybar  ~  N(c z_r, 1 - c^2),  independently across recipes,

so P(mu_T,a > mu_T,b) = Phi(c (z_a - z_b) / sqrt(2 (1 - c^2))). Everything except rho
comes from the lab's own runs. The *noise-only* baseline is rho = 1 (no reordering).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import norm

from pdt.analysis.decomposition import _posterior
from pdt.analysis.reliability import pair_index, pooled_sd

_RHO_CLIP = 0.999


# ------------------------------------------------------------------ transfer curve


def transfer_rho(proxy: np.ndarray, target: np.ndarray) -> float:
    """EB estimate of the correlation between true recipe means at two scales (from the
    PSD-projected between-recipe covariance of N7-03). NaN if either variance is ~0."""
    sigma = _posterior(np.asarray(proxy, float), np.asarray(target, float))["Sigma"]
    sp, st = float(sigma[0, 0]), float(sigma[1, 1])
    if sp <= 1e-12 * (sp + st + 1e-300) or st <= 1e-12 * (sp + st + 1e-300):
        return float("nan")
    return float(np.clip(sigma[0, 1] / np.sqrt(sp * st), -_RHO_CLIP, _RHO_CLIP))


def fit_transfer_curve(log_ratio: Sequence[float], rho: Sequence[float]) -> dict:
    """Least-squares fit of atanh(rho) = a + b * log10(C_T / C_s) over ladder points
    (NaNs dropped). Returns {"a", "b", "n", "resid_sd"}."""
    x = np.asarray(log_ratio, float)
    y = np.arctanh(np.clip(np.asarray(rho, float), -_RHO_CLIP, _RHO_CLIP))
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        raise ValueError("need at least 3 ladder points to fit the transfer curve")
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    return {"a": float(a), "b": float(b), "n": int(len(x)), "resid_sd": float(np.std(resid))}


def curve_rho(curve: dict, log_ratio: float) -> float:
    return float(np.clip(np.tanh(curve["a"] + curve["b"] * log_ratio), -_RHO_CLIP, _RHO_CLIP))


def anchored_rho(curve: dict, rho_anchor: float, r_anchor: float, r_target: float) -> float:
    """'Ladder' variant: keep the pooled slope b but take the task's own level from an
    observed rho between two of the lab's proxy scales (log ratio r_anchor)."""
    a_task = np.arctanh(np.clip(rho_anchor, -_RHO_CLIP, _RHO_CLIP)) - curve["b"] * r_anchor
    return float(np.clip(np.tanh(a_task + curve["b"] * r_target), -_RHO_CLIP, _RHO_CLIP))


# --------------------------------------------------------------------- predictions


def proxy_standardise(proxy: np.ndarray) -> dict:
    """Standardised proxy means z_r and reliability lam from a (R, k) seed matrix."""
    p = np.asarray(proxy, float)
    k = p.shape[1]
    ybar = p.mean(1)
    v = float(np.var(ybar, ddof=1))
    n = pooled_sd(p) ** 2 / k if k > 1 else 0.0
    lam = float(np.clip((v - n) / v, 0.0, 1.0)) if v > 0 else 0.0
    z = (ybar - ybar.mean()) / np.sqrt(v) if v > 0 else np.zeros_like(ybar)
    return {"z": z, "lam": lam, "V": v, "noise_var": n}


def pairwise_win_prob(z: np.ndarray, c: float) -> np.ndarray:
    """(R, R) matrix of P(recipe a beats recipe b) for correlation c between the observed
    proxy means and the quantity being predicted. Diagonal is 0.5."""
    c = float(np.clip(c, -_RHO_CLIP, _RHO_CLIP))
    d = z[:, None] - z[None, :]
    if c <= 0:
        return np.full(d.shape, 0.5)
    return norm.cdf(c * d / np.sqrt(2.0 * (1.0 - c * c)))


def prob_best(z: np.ndarray, c: float, n_draws: int = 20000, seed: int = 0) -> np.ndarray:
    """P(recipe r has the highest true target mean), by Monte Carlo from the per-recipe
    conditional N(c z_r, 1 - c^2)."""
    rng = np.random.default_rng(seed)
    c = float(np.clip(c, 0.0, _RHO_CLIP))
    draws = c * z[None, :] + np.sqrt(1 - c * c) * rng.standard_normal((n_draws, len(z)))
    return np.bincount(draws.argmax(1), minlength=len(z)) / n_draws


def csd_predict(
    proxy: np.ndarray,
    rho: float,
    target_reliability: float = 1.0,
) -> dict:
    """Pairwise win probabilities at the target.

    ``target_reliability`` = 1 predicts the TRUE target means (what a lab wants). For
    evaluation against a noisy k-seed target measurement, pass that measurement's
    reliability lam_T, so the probability refers to the observed target ranking.
    """
    st = proxy_standardise(proxy)
    c = float(rho) * np.sqrt(st["lam"]) * np.sqrt(float(np.clip(target_reliability, 0, 1)))
    return {"P": pairwise_win_prob(st["z"], c), "c": c, **st}


# ------------------------------------------------------------------------ scoring


def pair_outcomes(target: np.ndarray) -> np.ndarray:
    """(R, R) sign matrix of the observed target-mean differences."""
    tm = np.asarray(target, float).mean(1)
    return np.sign(tm[:, None] - tm[None, :])


def score_pairs(prob: np.ndarray, outcome_sign: np.ndarray, ids: Sequence | None = None) -> dict:
    """Brier score, accuracy of the more-likely winner, and calibration data over the
    unordered recipe pairs (i < j, different ids) whose observed outcome is not a tie."""
    r = prob.shape[0]
    i, j = pair_index(np.arange(r) if ids is None else ids)
    p = prob[i, j]
    o = outcome_sign[i, j]
    keep = o != 0
    p, y = p[keep], (o[keep] > 0).astype(float)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "accuracy": float(np.mean((p > 0.5) == (y == 1))) if len(p) else float("nan"),
        "p": p,
        "y": y,
    }


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    """ECE on the folded probability of the predicted winner (in [0.5, 1])."""
    q = np.where(p >= 0.5, p, 1 - p)
    hit = np.where(p >= 0.5, y, 1 - y)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(q, edges[1:-1]), 0, n_bins - 1)
    ece, bins = 0.0, []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(q[m].mean() - hit[m].mean())
            bins.append(
                {
                    "lo": float(edges[b]),
                    "hi": float(edges[b + 1]),
                    "n": int(m.sum()),
                    "mean_p": float(q[m].mean()),
                    "freq": float(hit[m].mean()),
                }
            )
    return {"ece": float(ece), "bins": bins}
