"""Compare two runs query by query and decide whether the change may merge.

python -m eval_gate.gate main.json pr.json --committed baseline.json --report report.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml


def compare(before: np.ndarray, after: np.ndarray, samples: int = 10_000) -> dict[str, float]:
    """Paired bootstrap: would the change hold up on a different draw of queries?"""
    diff = after - before
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (samples, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"change": float(diff.mean()), "low": float(low), "high": float(high)}


def verdict(c: dict[str, float], rule: dict[str, float]) -> str:
    drop = -c["change"]
    if drop > rule["always_block_drop"]:
        return "block"
    if drop > rule["max_drop"]:
        # Between the two limits, block only when the drop is clearly more than chance.
        return "block" if c["high"] < 0 else "warn"
    return "pass"


def reproduces(measured: dict, committed: dict, tolerance: float) -> bool:
    """The baseline in the pull request must be what its own code produces."""
    same_config = measured["config"] == committed["config"]
    gaps = [abs(measured["means"][m] - committed["means"][m]) for m in measured["means"]]
    return same_config and max(gaps) <= tolerance


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--committed", type=Path, help="baseline.json from the pull request")
    ap.add_argument("--rules", type=Path, default=Path("gate.yaml"))
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    before, after = json.loads(args.before.read_text()), json.loads(args.after.read_text())
    rules = yaml.safe_load(args.rules.read_text())
    if before["per_query"].keys() != after["per_query"].keys():
        raise SystemExit("The two runs did not score the same queries.")

    ids = list(before["per_query"])
    lines = [
        "| Metric | Main | This PR | Change (95% interval) | Result |",
        "|---|---|---|---|---|",
    ]
    results = []
    for metric, rule in rules["metrics"].items():
        a, b = (np.array([r["per_query"][q][metric] for q in ids]) for r in (before, after))
        c = compare(a, b)
        results.append(verdict(c, rule))
        # Adding 0.0 turns -0.0 into 0.0
        change, low, high = (round(c[k], 3) + 0.0 for k in ("change", "low", "high"))
        interval = f"{change:+.3f} ({low:+.3f} to {high:+.3f})"
        lines.append(f"| {metric} | {a.mean():.3f} | {b.mean():.3f} | {interval} | {results[-1]} |")

    main_metric = next(iter(rules["metrics"]))
    diffs = {
        q: after["per_query"][q][main_metric] - before["per_query"][q][main_metric] for q in ids
    }
    worse = sorted((q for q in ids if diffs[q] < 0), key=diffs.get)
    better = sum(d > 0 for d in diffs.values())
    lines += ["", f"{main_metric} got worse for {len(worse)} of {len(ids)} queries, better for "]
    lines[-1] += f"{better}."
    if worse:
        lines[-1] += " Largest drops: " + ", ".join(f"#{q}" for q in worse[:5]) + "."

    blocked = "block" in results
    if args.committed:
        committed = json.loads(args.committed.read_text())
        if not reproduces(after, committed, rules["reproduce_tolerance"]):
            blocked = True
            lines += ["", "`baseline.json` does not match this code. Run "]
            lines[-1] += "`python -m eval_gate.run --out baseline.json` and commit it."
    title = "Retrieval gate: **blocked**" if blocked else "Retrieval gate: **passed**"
    report = "\n".join([title, "", *lines]) + "\n"
    print(report)
    if args.report:
        args.report.write_text(report)
    sys.exit(blocked)


if __name__ == "__main__":
    main()
