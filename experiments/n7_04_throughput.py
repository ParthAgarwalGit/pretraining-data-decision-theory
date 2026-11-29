"""N7-04 (owed): scoring throughput and wall time per checkpoint, aggregated from the
done.json records of all N7-11 / N7-10-S2 jobs (data/n7_11_outputs). Replaces the
single-checkpoint timing run that the shared laptop GPU could not complete.
Writes results/n7_04_throughput.json.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from pdt import provenance

OUT = Path("data/n7_11_outputs")


def main() -> None:
    groups: dict[str, dict] = {}
    for p in sorted(OUT.glob("*/done.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        job = d["job"]
        key = f"{job['kind']}|{job['size']}|{d['gpu']}"
        g = groups.setdefault(key, {"n": 0, "seconds": [], "load": [], "tps": {}})
        g["n"] += 1
        g["seconds"].append(d["seconds"])
        g["load"].append(d["model"].get("load_seconds", float("nan")))
        for b, st in d["stats"].items():
            g["tps"].setdefault(b, []).append(st["tokens_per_second"])
    summary = {
        k: {
            "n_jobs": g["n"],
            "median_job_seconds": statistics.median(g["seconds"]),
            "median_load_seconds_incl_download": statistics.median(g["load"]),
            "median_tokens_per_second": {b: statistics.median(v) for b, v in g["tps"].items()},
        }
        for k, g in sorted(groups.items())
    }
    payload = {
        "status": "scoring throughput from the completed N7-11 / S2 runs (fp16)",
        "n_jobs": sum(g["n"] for g in groups.values()),
        "by_kind_size_gpu": summary,
    }
    provenance.write_result(
        "results/n7_04_throughput.json", payload=payload, config={"task": "N7-04"}
    )
    print("wrote results/n7_04_throughput.json", payload["n_jobs"])


if __name__ == "__main__":
    main()
