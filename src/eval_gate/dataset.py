"""SciFact: scientific claims, matched by experts to the abstracts that settle them."""

import json
from dataclasses import dataclass
from pathlib import Path

import httpx

# A fixed revision, so scores cannot move because the data did.
REVISION = "cf10ab6856b15b0e670ef8ae5dae4e266c12d035"
BASE = f"https://huggingface.co/datasets/mteb/scifact/resolve/{REVISION}"


@dataclass(frozen=True)
class Dataset:
    docs: dict[str, str]
    queries: dict[str, str]
    relevant: dict[str, set[str]]


def _fetch(name: str, folder: Path) -> str:
    path = folder / name.replace("/", "-")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        r = httpx.get(f"{BASE}/{name}", follow_redirects=True, timeout=120)
        path.write_bytes(r.raise_for_status().content)
    return path.read_text("utf-8")


def load(split: str, folder: Path = Path("data")) -> Dataset:
    """`test` is what the gate scores. Tune on `train`, or the gate stops meaning anything."""
    relevant: dict[str, set[str]] = {}
    for line in _fetch(f"qrels/{split}.tsv", folder).splitlines()[1:]:
        query, doc, score = line.split("\t")
        if int(score) > 0:
            relevant.setdefault(query, set()).add(doc)
    docs = {}
    for line in _fetch("corpus.jsonl", folder).splitlines():
        d = json.loads(line)
        docs[d["_id"]] = f"{d['title']}\n{d['text']}"
    queries = {}
    for line in _fetch("queries.jsonl", folder).splitlines():
        q = json.loads(line)
        if q["_id"] in relevant:
            queries[q["_id"]] = q["text"]
    return Dataset(docs, queries, relevant)
