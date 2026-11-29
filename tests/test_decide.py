"""Tests for the `python -m pdt.decide` CLI (N7-14)."""

from __future__ import annotations

import csv

import numpy as np

from pdt import decide
from pdt.analysis import csd


def _write(tmp_path, means, sd=0.01, k=3, compute=1e19, seed=0):
    rng = np.random.default_rng(seed)
    path = tmp_path / "runs.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recipe", "size", "compute", "seed", "task", "score"])
        for r, mu in enumerate(means):
            for s in range(k):
                w.writerow([f"R{r}", "150M", compute, s, "taskA", mu + rng.normal(0, sd)])
    return str(path)


def test_analyse_matches_csd_and_is_coherent(tmp_path):
    path = _write(tmp_path, [0.40, 0.41, 0.50, 0.60, 0.605])
    rows = decide._read(path)
    res = decide.analyse(rows, target_compute=7e20)["taskA"]
    n_pairs = len(res["decided"]) + len(res["too_close_to_call"])
    assert n_pairs == 10
    assert abs(sum(res["p_best"].values()) - 1.0) < 1e-9
    # same numbers as the library for the same inputs
    _, m, c_s = decide._matrix(rows, "taskA", "150M")
    rho = csd.curve_rho(decide.CURVE, float(np.log10(7e20 / c_s)))
    p = csd.csd_predict(m, rho, 1.0)["P"]
    top = res["decided"][0]
    i, j = int(top[0][1:]), int(top[1][1:])
    assert abs(top[2] - p[i, j]) < 1e-12
    assert all(p_ >= 0.9 for _, _, p_ in res["decided"])
    assert all(p_ < 0.9 for _, _, p_ in res["too_close_to_call"])
    assert res["warnings"] == []


def test_warns_outside_validated_range(tmp_path):
    path = _write(tmp_path, [0.4, 0.5, 0.6])
    res = decide.analyse(decide._read(path), target_compute=1e24)["taskA"]
    assert any("extrapolated" in w for w in res["warnings"])
    assert any("ladder" in w for w in res["warnings"])


def test_cli_runs(tmp_path, capsys):
    path = _write(tmp_path, [0.4, 0.5, 0.6])
    assert decide.main([path, "--target-compute", "7e20"]) == 0
    out = capsys.readouterr().out
    assert "P(best at target)" in out and "Next runs" in out
