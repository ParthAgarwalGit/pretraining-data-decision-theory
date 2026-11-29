"""Tests for pdt.analysis.csd (N7-14)."""

from __future__ import annotations

import numpy as np
import pytest

from pdt.analysis import csd


def _suite(rng, r, rho, sd_p, sd_t, k=3):
    cov = np.array([[1.0, rho], [rho, 1.0]])
    mu = rng.multivariate_normal([0.0, 0.0], cov, size=r)
    p = mu[:, [0]] + rng.normal(0, sd_p, (r, k))
    t = mu[:, [1]] + rng.normal(0, sd_t, (r, k))
    return p, t


def test_pairwise_probabilities_are_coherent():
    z = np.array([-1.0, 0.0, 0.5, 2.0])
    p = csd.pairwise_win_prob(z, 0.7)
    assert np.allclose(p + p.T, 1.0)
    assert np.allclose(np.diag(p), 0.5)
    assert p[3, 0] > p[2, 1] > 0.5
    assert np.allclose(csd.pairwise_win_prob(z, 0.0), 0.5)
    pb = csd.prob_best(z, 0.7, n_draws=5000)
    assert pb.sum() == pytest.approx(1.0) and pb.argmax() == 3


def test_transfer_rho_and_curve_recovery():
    rng = np.random.default_rng(0)
    p, t = _suite(rng, 400, 0.6, 0.3, 0.3)
    assert csd.transfer_rho(p, t) == pytest.approx(0.6, abs=0.08)
    x = np.array([0.5, 1.0, 1.5, 2.0])
    curve = csd.fit_transfer_curve(x, np.tanh(2.0 - 0.6 * x))
    assert curve["a"] == pytest.approx(2.0) and curve["b"] == pytest.approx(-0.6)
    assert csd.curve_rho(curve, 1.0) == pytest.approx(np.tanh(1.4))
    # anchored: same slope, level from an observed anchor point on the true curve
    assert csd.anchored_rho(curve, np.tanh(2.0 - 0.6 * 0.5), 0.5, 2.0) == pytest.approx(
        np.tanh(2.0 - 1.2)
    )


def test_ece_perfect_and_bad():
    p = np.array([0.9] * 10 + [0.6] * 10)
    y = np.array([1] * 9 + [0] + [1] * 6 + [0] * 4, float)
    assert csd.expected_calibration_error(p, y)["ece"] == pytest.approx(0.0, abs=1e-12)
    assert csd.expected_calibration_error(np.full(10, 0.99), np.zeros(10))["ece"] > 0.9


def test_csd_is_calibrated_and_noise_only_is_overconfident():
    """With reordering (rho = 0.6), CSD using the true rho is calibrated against the
    noisy observed target; the noise-only baseline (rho = 1) is overconfident."""
    rng = np.random.default_rng(1)
    ps, ys, pn = [], [], []
    for _ in range(150):
        p, t = _suite(rng, 25, 0.6, 0.4, 0.4)
        lam_t = csd.proxy_standardise(t)["lam"]
        out = csd.pair_outcomes(t)
        a = csd.score_pairs(csd.csd_predict(p, 0.6, lam_t)["P"], out)
        b = csd.score_pairs(csd.csd_predict(p, 1.0, lam_t)["P"], out)
        ps.append(a["p"]), ys.append(a["y"]), pn.append(b["p"])
    ps, ys, pn = map(np.concatenate, (ps, ys, pn))
    brier_csd = np.mean((ps - ys) ** 2)
    brier_noise = np.mean((pn - ys) ** 2)
    assert csd.expected_calibration_error(ps, ys)["ece"] < 0.03
    assert csd.expected_calibration_error(pn, ys)["ece"] > 0.06
    assert brier_csd < brier_noise
