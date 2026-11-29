"""Write paper/eacl2027_srw/numbers.tex: every number quoted in the EACL 2027 SRW paper as
a LaTeX macro, read from the committed results/*.json files (Rule 1: no hand-typed
results). Re-run after any result changes; the paper only uses these macros.
"""

from __future__ import annotations

import json
from pathlib import Path

R = Path("results")
OUT = Path("paper/eacl2027_srw/numbers.tex")


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))["data"]


def f3(x):
    return f"{x:.3f}"


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def ci(e, fmt=f3):
    return f"[{fmt(e['ci95'][0])}, {fmt(e['ci95'][1])}]"


def main() -> None:
    m = {}
    d02 = load("n7_02_reliability.json")["by_task"]["MEAN10"]
    m["retest"] = f3(d02["retest_1B"]["estimate"])
    m["retestCI"] = ci(d02["retest_1B"])
    for s in ("150M", "300M", "530M"):
        key = s.replace("M", "m")
        m[f"oneseed{key}"] = f3(d02["proxies"][s]["k1"]["estimate"])
    m["heldoutTopFiveThirty"] = f3(d02["proxies"]["530M"]["strata"]["heldout"][3]["estimate"])
    m["heldoutTopFiveThirtyCI"] = ci(d02["proxies"]["530M"]["strata"]["heldout"][3])
    m["internalTop"] = f3(d02["proxies"]["530M"]["strata"]["internal"][3]["estimate"])

    d06 = load("n7_06_decomposition.json")["by_task"]
    for s in ("60M", "150M", "300M", "530M"):
        key = s.replace("M", "m")
        e = d06["MEAN10"][s]
        m[f"daobs{key}"] = f3(e["da_obs"]["estimate"])
        m[f"reorder{key}"] = f3(e["reorder"]["estimate"])
        m[f"reorder{key}CI"] = ci(e["reorder"])
        m[f"pnoise{key}"] = f3(e["proxy_noise_err"]["estimate"])
    m["ceiling"] = f3(d06["MEAN10"]["530M"]["ceiling"]["estimate"])
    m["ceilingCI"] = ci(d06["MEAN10"]["530M"]["ceiling"])
    m["targetNoiseExpl"] = f3(d06["MEAN10"]["530M"]["target_noise_err"]["estimate"])
    tasks = {
        t: v["530M"]["ceiling"]["estimate"]
        for t, v in d06.items()
        if t not in ("MEAN10", "olmes_10_macro_avg")
    }
    m["ceilingMin"] = f3(min(tasks.values()))
    m["ceilingMinTask"] = min(tasks, key=tasks.get).replace("_", "\\_")
    m["ceilingMax"] = f3(max(tasks.values()))
    m["ceilingMaxTask"] = max(tasks, key=tasks.get).replace("_", "\\_")

    d03 = load("n7_03_simulation.json")
    cov = [
        d03["simulation"][g]["MEAN_OVER_CELLS"][k]["coverage"]
        for g in ("gaussian", "empirical", "hetero_t")
        for k in ("da_latent", "reorder", "target_noise_err")
    ]
    shr = [
        d03["simulation"][g]["MEAN_OVER_CELLS"][k]["coverage"]
        for g in ("gaussian", "empirical", "hetero_t")
        for k in ("share_target_noise", "share_reorder")
    ]
    m["covMin"], m["covMax"] = f3(min(cov)), f3(max(cov))
    m["shareCovMin"], m["shareCovMax"] = f3(min(shr)), f3(max(shr))
    m["ppcInside"] = str(d03["ppc"]["retest_inside_count"])
    m["ppcN"] = str(d03["ppc"]["retest_n"])

    d09 = load("n7_09_instances.json")
    m["itemShare"] = f3(d09["i1_item_vs_seed_variance"]["mean10_median_item_share"])
    i2 = d09["i2_population_ceiling"]
    m["ceilFixed"] = f3(i2["mean10_ceiling_fixed"])
    m["ceilPop"] = f3(i2["mean10_ceiling_population"])
    m["ceilDiffCI"] = (
        f"[{f3(i2['mean10_difference_ci95'][0])}, {f3(i2['mean10_difference_ci95'][1])}]"
    )

    d11 = load("n7_11_confirmatory.json")
    for h in ("C1", "C2", "C3", "C4", "C5"):
        e = d11["mean_over_kept"][h]
        m[f"{h}est"] = f3(e["estimate"])
        m[f"{h}ci"] = ci(e)
        m[f"{h}dir"] = str(d11["decisions"][h]["n_benchmarks_in_direction"])

    d14 = load("n7_14_confirmatory.json")
    cur = d14["frozen_curve_from_olmes10_targets_le_530M"]
    m["curveA"], m["curveB"] = f"{cur['a']:.2f}", f"{cur['b']:.2f}"
    for k, v in d14["ece_pooled"].items():
        m["ece" + k.replace("_", "").replace("ranking", "rank")] = f3(v)
    for k, v in d14["brier_pooled"].items():
        m["brier" + k.replace("_", "").replace("ranking", "rank")] = f3(v)
    for key, name in (
        ("H1_csd_minus_ranking_constant", "HOne"),
        ("H3_csd_minus_extrapolation", "HThree"),
        ("H4_csd_minus_noise_only", "HFour"),
    ):
        e = d14["differences"][key]
        m[f"{name}est"] = f3(e["estimate"])
        m[f"{name}ci"] = ci(e)
    bins = d14["reliability_bins_csd"]
    top = [b for b in bins if b["mean_p"] >= 0.9]
    m["relTopP"] = f"{top[0]['mean_p']:.2f}"
    m["relTopFreq"] = f"{top[0]['freq']:.2f}"
    m["relLastP"] = f"{bins[-1]['mean_p']:.2f}"
    m["relLastFreq"] = f"{bins[-1]['freq']:.2f}"
    m["relLastShare"] = pct(bins[-1]["n"] / sum(b["n"] for b in bins), 0)

    s2 = load("n7_10_s2_polypythia.json")
    m["sTwoObs"] = f3(s2["s2a_calibrated_three_seed_sd"]["observed_median"])
    m["sTwoQ"] = f3(s2["s2a_calibrated_three_seed_sd"]["null_quantile"])
    m["sTwoP"] = f"{s2['s2a_calibrated_three_seed_sd']['p_value_one_sided']:.2f}"
    m["sTwoShapiro"] = pct(s2["s2b_shapiro"]["share_above_alpha"], 0)
    s1 = load("n7_10_seed_noise.json")
    m["sOneIn"], m["sOneN"] = str(s1["n_ratio_in_range"]), str(s1["n_shared_tasks"])

    d08 = load("n7_08_alt_targets.json")["results"]
    ceils = [v["proxies"][s]["ceiling"]["estimate"] for v in d08.values() for s in v["proxies"]]
    m["altCeilMin"], m["altCeilMax"] = f3(min(ceils)), f3(max(ceils))

    svs = load("n7_02_reliability.json")["seeds_vs_scale_mean10"]["comparisons"]

    def cmp(a, b):
        c = next(
            x
            for x in svs
            if (x["a"]["size"], x["a"]["k"]) == a and (x["b"]["size"], x["b"]["k"]) == b
        )
        return c

    c = cmp(("300M", 2), ("530M", 1))
    m["svsTwoByThreeHundred"] = (
        f"{c['diff']:.3f} [{c['diff_ci95'][0]:.3f}, {c['diff_ci95'][1]:.3f}]"
    )
    m["svsTwoByThreeHundredCost"] = f"{c['a']['cost']:.2f}"
    m["svsFiveThirtyCost"] = f"{c['b']['cost']:.2f}"
    c = cmp(("530M", 3), ("1B", 1))
    m["svsThreeByFiveThirty"] = (
        f"{c['diff']:.3f} [{c['diff_ci95'][0]:.3f}, {c['diff_ci95'][1]:.3f}]"
    )
    m["svsThreeByFiveThirtyCost"] = f"{c['a']['cost']:.2f}"
    c = cmp(("150M", 3), ("300M", 1))
    m["svsScaleWins"] = f"{c['diff']:.3f} [{c['diff_ci95'][0]:.3f}, {c['diff_ci95'][1]:.3f}]"

    dev = load("n7_14_dev.json")["loto"]["scale_extrapolation"]
    ce = [v["methods"]["csd_pooled"]["ece"] for v in dev.values()]
    ne = [v["methods"]["noise_only"]["ece"] for v in dev.values()]
    rb = [
        v["methods"]["ranking_constant"]["brier_csd_pooled_minus_this"]["estimate"]
        for v in dev.values()
    ]
    m["devEceCsdMin"], m["devEceCsdMax"] = f3(min(ce)), f3(max(ce))
    m["devEceNoiseMin"], m["devEceNoiseMax"] = f3(min(ne)), f3(max(ne))
    m["devBrierConstMin"], m["devBrierConstMax"] = f3(max(rb)), f3(min(rb))

    words = {
        "60m": "Sixty",
        "150m": "OneFifty",
        "300m": "ThreeHundred",
        "530m": "FiveThirty",
        "C1": "COne",
        "C2": "CTwo",
        "C3": "CThree",
        "C4": "CFour",
        "C5": "CFive",
    }

    def name(k):
        for a, b in words.items():
            k = k.replace(a, b)
        if any(ch.isdigit() for ch in k):
            raise ValueError(f"macro name {k!r} contains a digit")
        return k

    lines = ["% Auto-generated by experiments/n7_13_paper_numbers.py -- do not edit by hand."]
    lines += [f"\\newcommand{{\\n{name(k)}}}{{{v}}}" for k, v in sorted(m.items())]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(m)} macros)")


if __name__ == "__main__":
    main()
