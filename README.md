# RAG Eval Gate

[![CI](https://github.com/mokhaled94/rag-eval-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/mokhaled94/rag-eval-gate/actions/workflows/ci.yml)

Change a chunk size, a model or a reranker, and search quality moves without anyone noticing. This project measures every such change in the pull request, and blocks the merge when quality really drops.

```mermaid
flowchart LR
    P[Pull request] --> R[Run 300 expert-labelled queries]
    B[(Scores on main)] --> C
    R --> C[Compare query by query]
    C --> D{Drop larger than chance?}
    D -->|no| M[Pass]
    D -->|maybe| W[Pass with a warning]
    D -->|yes| X[Block]
    C --> T[Score table in the pull request]
```

## The gate at work

Three real pull requests in this repository:

| Pull request | nDCG@10 | Change (95% interval) | Gate |
|---|---|---|---|
| [Switch to a stronger embedding model](../../pull/1) | 0.684 → 0.713 | +0.029 (0.000 to +0.059) | Passed, merged |
| [Use a smaller model to save time](../../pull/2) | 0.713 → 0.645 | -0.068 (-0.094 to -0.041) | **Blocked** |
| [Add hybrid search and a reranker](../../pull/3) | 0.713 → 0.694 | -0.019 (-0.048 to +0.010) | Warning |

## What the experiments showed

Adding more parts did not help. Tested on [SciFact](https://github.com/allenai/scifact): 5,183 abstracts, with claims matched to evidence by experts. Configurations were chosen on the training split.

| Configuration | nDCG@10, train (809 queries) | nDCG@10, test (300) | Recall@10, test |
|---|---|---|---|
| BM25 | 0.658 | 0.652 | 0.776 |
| MiniLM | 0.660 | 0.645 | 0.783 |
| MiniLM, 120-word chunks | 0.678 | 0.674 | 0.823 |
| MiniLM + BM25 | 0.694 | 0.684 | 0.806 |
| **bge-small** | **0.747** | **0.713** | **0.836** |
| bge-small + BM25 | 0.725 | 0.708 | 0.814 |
| bge-small + BM25 + reranker | 0.715 | 0.694 | 0.824 |

BM25 helped the weaker embedding model and slightly hurt the stronger one. The reranker was trained on web searches, which probably explains why it did not help with scientific claims. On other data the order may differ, which is the reason to measure.

## How it decides

- **Queries are compared in pairs.** The same 300 queries run before and after, and 10,000 resamples show how far the average change could move by chance.
- **Small drops** (up to 0.01) pass. **Medium drops** block if the interval excludes zero, and warn otherwise. **Large drops** (over 0.03) always block. The limits are in [`gate.yaml`](gate.yaml).
- **The rules and the baseline come from `main`**, so a pull request cannot loosen its own gate. Edits to the workflow or the gate code still need a reviewer.
- **The new baseline must be reproducible.** A pull request commits its own scores, and CI checks that its code produces them.
- **Data and settings are fixed.** The dataset is pinned to one revision, and unknown settings are errors, so a typo cannot silently test the wrong thing.

A warning means 300 queries cannot settle it. For the reranker, the 809 training queries point the same way (0.747 to 0.715), so it was not merged.

## Try a change

```bash
pip install -e ".[dev]"
cp baseline.json before.json
# edit config.yaml, then:
python -m eval_gate.run --out baseline.json
python -m eval_gate.gate before.json baseline.json
```

`python -m eval_gate.sweep` scores every file in [`experiments/`](experiments). It takes about an hour on 2 CPU cores.

To make the gate binding, require the "gate" check in the branch protection rules for `main`. Without that, a red check is only advice.

## Limits

- It tests retrieval only. Whether the final answer is right needs its own evaluation.
- The test split is reused for every pull request, so many small changes could slowly overfit to it. Refresh the queries now and then.
- Each claim lists the evidence experts found. Relevant abstracts they missed count as errors.

MIT licensed. SciFact is downloaded, not included, and keeps its own licence.
