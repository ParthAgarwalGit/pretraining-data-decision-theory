"""Figures for the EACL 2027 SRW paper, drawn only from committed results/*.json.

fig1_decomposition.pdf  (a) decision accuracy vs proxy compute with the target ceiling;
                        (b) the three error components by proxy scale (OLMES-10, [E]).
fig2_csd_reliability.pdf CSD reliability diagram on the held-out benchmarks ([C]).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results")
OUT = Path("paper/eacl2027_srw/figures")
SIZES = ("60M", "150M", "300M", "530M")
OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "grey": "#7f7f7f",
    "purple": "#CC79A7",
}

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))["data"]


def fig1():
    d06 = load("n7_06_decomposition.json")["by_task"]["MEAN10"]
    d02 = load("n7_02_reliability.json")
    comp = d02["compute_by_size"]
    x = [comp[s] / comp["1B"] for s in SIZES]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 1.95))

    def series(key):
        est = [d06[s][key]["estimate"] for s in SIZES]
        lo = [d06[s][key]["ci95"][0] for s in SIZES]
        hi = [d06[s][key]["ci95"][1] for s in SIZES]
        return est, lo, hi

    ce, cl, ch = series("ceiling")
    a.fill_between(
        x, cl, ch, color=OKABE["grey"], alpha=0.25, lw=0, label="ceiling (target vs. its truth)"
    )
    a.plot(x, ce, color=OKABE["grey"], lw=1)
    rt = d02["by_task"]["MEAN10"]["retest_1B"]["estimate"]
    a.axhline(rt, color=OKABE["grey"], ls=":", lw=1, label="1B test-retest")
    for key, col, lab in (
        ("da_obs", OKABE["blue"], "observed accuracy"),
        ("da_latent", OKABE["green"], "vs. noise-free 1B"),
    ):
        e, lo, hi = series(key)
        a.errorbar(
            x,
            e,
            yerr=[
                [m - low for m, low in zip(e, lo, strict=True)],
                [h - m for m, h in zip(e, hi, strict=True)],
            ],
            color=col,
            marker="o",
            ms=3,
            lw=1,
            capsize=1.5,
            label=lab,
        )
    a.set_xscale("log")
    a.set_xticks(x)
    a.set_xticklabels(SIZES)
    a.set_xlabel("proxy size (compute relative to 1B, log scale)")
    a.set_ylabel("pairs ranked as at 1B")
    a.set_ylim(0.5, 1.0)
    a.set_title("(a) decision accuracy and the target ceiling")
    a.legend(loc="lower right", frameon=False, fontsize=6, handlelength=1.5)

    for key, col, lab in (
        ("reorder", OKABE["red"], "true reordering"),
        ("proxy_noise_err", OKABE["orange"], "proxy noise"),
        ("target_noise_err", OKABE["purple"], "target noise"),
    ):
        e, lo, hi = series(key)
        b.errorbar(
            x,
            e,
            yerr=[
                [m - low for m, low in zip(e, lo, strict=True)],
                [h - m for m, h in zip(e, hi, strict=True)],
            ],
            color=col,
            marker="o",
            ms=3,
            lw=1,
            capsize=1.5,
            label=lab,
        )
    b.set_xscale("log")
    b.set_xticks(x)
    b.set_xticklabels(SIZES)
    b.set_xlabel("proxy size (compute relative to 1B, log scale)")
    b.set_ylabel("share of recipe pairs")
    b.set_ylim(0, 0.42)
    b.set_title("(b) error sources (each vs. its own truth)")
    b.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT / "fig1_decomposition.pdf")


def fig2():
    d14 = load("n7_14_confirmatory.json")
    bins = d14["reliability_bins_csd"]
    fig, ax = plt.subplots(figsize=(3.0, 2.25))
    ax.plot([0.5, 1.0], [0.5, 1.0], color=OKABE["grey"], ls=":", lw=1, label="perfect calibration")
    tot = sum(b["n"] for b in bins)
    ax.scatter(
        [b["mean_p"] for b in bins],
        [b["freq"] for b in bins],
        s=[8 + 220 * b["n"] / tot for b in bins],
        color=OKABE["blue"],
        zorder=3,
        label="CSD (marker area = share of pairs)",
    )
    ax.plot([b["mean_p"] for b in bins], [b["freq"] for b in bins], color=OKABE["blue"], lw=0.8)
    ece, brier = d14["ece_pooled"], d14["brier_pooled"]
    rows = [
        ("CSD", "csd"),
        ("noise-only", "noise_only"),
        ("rank+const", "ranking_constant"),
        ("extrapol.", "extrapolation"),
    ]
    txt = "           ECE   Brier\n" + "\n".join(
        f"{n:<10s} {ece[k]:.3f} {brier[k]:.3f}" for n, k in rows
    )
    ax.text(0.995, 0.505, txt, va="bottom", ha="right", family="monospace", fontsize=5.6)
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("predicted P(proxy winner wins at 1B)")
    ax.set_ylabel("observed frequency")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig2_csd_reliability.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
