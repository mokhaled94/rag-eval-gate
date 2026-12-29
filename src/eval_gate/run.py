"""Score a configuration and save the result for every single query.

python -m eval_gate.run --out baseline.json
"""

import argparse
import json
import math
from pathlib import Path

from .dataset import load
from .retrieval import load_config, search

K = 10


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    gains = [doc in relevant for doc in ranked[:K]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(K, len(relevant))))
    first = next((i for i, g in enumerate(gains) if g), None)
    return {
        "ndcg@10": round(dcg / ideal, 4),
        "recall@10": round(sum(gains) / len(relevant), 4),
        "mrr@10": 0.0 if first is None else round(1 / (first + 1), 4),
    }


def evaluate(config_path: str | Path, split: str) -> dict:
    config, data = load_config(config_path), load(split)
    ranked = search(data.docs, list(data.queries.values()), config)
    per_query = {q: score(r, data.relevant[q]) for q, r in zip(data.queries, ranked, strict=True)}
    metrics = next(iter(per_query.values()))
    means = {m: round(sum(s[m] for s in per_query.values()) / len(per_query), 4) for m in metrics}
    return {
        "split": split,
        "config": config.model_dump(),
        "queries": len(per_query),
        "means": means,
        "per_query": per_query,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = evaluate(args.config, args.split)
    # One query per line keeps the file reviewable in a diff.
    rows = ",\n".join(f"  {json.dumps(q)}: {json.dumps(s)}" for q, s in result["per_query"].items())
    head = json.dumps({k: v for k, v in result.items() if k != "per_query"}, indent=1)
    args.out.write_text(f'{head[:-2]},\n "per_query": {{\n{rows}\n }}\n}}\n')
    print(result["means"])


if __name__ == "__main__":
    main()
