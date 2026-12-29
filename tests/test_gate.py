import json
import subprocess
import sys

import numpy as np
import pytest
from pydantic import ValidationError

from eval_gate.gate import compare, reproduces, verdict
from eval_gate.retrieval import Config, chunk, fuse, search
from eval_gate.run import score

RULE = {"max_drop": 0.01, "always_block_drop": 0.03}


def test_scores_match_hand_calculation():
    s = score(["x", "a", "y", "b"], {"a", "b"})
    assert s["recall@10"] == 1 and s["mrr@10"] == 0.5
    # (1/log2(3) + 1/log2(5)) / (1 + 1/log2(3))
    assert s["ndcg@10"] == pytest.approx(0.6509, abs=1e-4)
    assert score(["x"] * 10 + ["a"], {"a"}) == {"ndcg@10": 0, "recall@10": 0, "mrr@10": 0}


def test_consistent_small_drop_blocks_but_noisy_one_warns():
    before = np.full(300, 0.5)
    assert verdict(compare(before, before - 0.02), RULE) == "block"
    noise = np.random.default_rng(1).normal(0, 0.4, 300)
    noisy = before - 0.02 + noise - noise.mean()
    assert verdict(compare(before, noisy), RULE) == "warn"


def test_large_drop_always_blocks_and_gain_passes():
    before = np.full(10, 0.5)
    noise = np.array([0.5, -0.5] * 5)
    assert verdict(compare(before, before - 0.04 + noise), RULE) == "block"
    assert verdict(compare(before, before + 0.1), RULE) == "pass"


def test_baseline_must_match_config_and_numbers():
    run = {"config": {"mode": "bm25"}, "means": {"ndcg@10": 0.5}}
    assert reproduces(run, run | {"means": {"ndcg@10": 0.502}}, 0.003)
    assert not reproduces(run, run | {"means": {"ndcg@10": 0.6}}, 0.003)
    assert not reproduces(run, run | {"config": {"mode": "dense"}}, 0.003)


def test_command_exits_with_an_error_when_blocked(tmp_path):
    def write(name, value):
        path = tmp_path / name
        scores = {str(i): {"ndcg@10": value, "recall@10": value} for i in range(20)}
        path.write_text(json.dumps({"per_query": scores}))
        return str(path)

    good, bad = write("good.json", 0.8), write("bad.json", 0.6)
    gate = [sys.executable, "-m", "eval_gate.gate"]
    assert subprocess.run([*gate, good, bad]).returncode == 1
    assert subprocess.run([*gate, bad, good]).returncode == 0


def test_chunks_cover_every_word():
    text = " ".join(map(str, range(250)))
    parts = chunk(text, 100)
    assert set(" ".join(parts).split()) == set(text.split())
    assert all(len(p.split()) <= 100 for p in parts)
    assert chunk(text, 0) == [text]


def test_fusion_rewards_agreement():
    assert fuse([["a", "b", "c"], ["b", "d", "a"]])[0] == "b"


def test_bm25_search_and_unknown_settings():
    docs = {"1": "MRI of the knee", "2": "CT of the chest", "3": "ultrasound of the liver"}
    assert search(docs, ["chest ct"], Config(mode="bm25"))[0][0] == "2"
    with pytest.raises(ValidationError):
        Config(mode="bm25", top_k=5)
