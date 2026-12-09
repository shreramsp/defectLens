"""Offline tests for the RAG index and the agent workflow (no API calls)."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from defectlens.agents.llm import LLM, estimate_cost
from defectlens.agents.workflow import DEFECT_TYPES, description_schema, make_overlay, retrieval_query
from defectlens.rag.index import Retriever, chunk_guides, load_guides

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "data" / "guides"
INDEX = ROOT / "data" / "index"


def test_one_guide_per_defect_type():
    guides = load_guides(GUIDES)
    expected = {f"{c}__{d}" for c, ds in DEFECT_TYPES.items() for d in ds}
    assert set(guides) == expected  # 18 guides, names match MVTec folders
    for text in guides.values():
        assert "Synthetic guide" in text  # every guide is labelled as synthetic


def test_chunks_have_all_sections():
    chunks = chunk_guides(load_guides(GUIDES))
    assert len(chunks) == 18 * 5
    assert {c.section for c in chunks} == {
        "What it looks like",
        "Likely causes",
        "Severity",
        "Handling and repair steps",
        "Quick inspection checks",
    }


def test_committed_index_matches_guides():
    chunks = json.loads((INDEX / "chunks.json").read_text())
    emb = np.load(INDEX / "embeddings.npy")
    assert emb.shape[0] == len(chunks) == 90
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-3)  # unit vectors → dot = cosine


def test_retriever_ranks_and_filters(monkeypatch, tmp_path):
    r = Retriever(INDEX, GUIDES, client=None, cache_dir=tmp_path)
    target = next(i for i, c in enumerate(r.chunks) if c.guide_id == "grid__glue")
    monkeypatch.setattr(r, "embed_query", lambda q: r.emb[target])  # a query identical to one chunk
    hits = r.search("anything", k=3)
    assert hits[0]["guide_id"] == "grid__glue" and hits[0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert all(h["guide_id"].startswith("bottle__") for h in r.search("anything", k=3, category="bottle"))


def test_description_schema_restricts_defect_types():
    schema = description_schema("bottle")
    ok = {
        "defect_type": "broken_small",
        "location": "rim",
        "size": "small",
        "severity": "high",
        "visual_description": "chip",
        "confidence": 0.9,
    }
    assert schema.model_validate(ok).defect_type == "broken_small"
    with pytest.raises(ValidationError):
        schema.model_validate({**ok, "defect_type": "scratch_head"})  # a screw type is not allowed for bottle


def test_overlay_and_query():
    img = Image.new("RGB", (100, 80), "gray")
    amap = np.zeros((32, 32), dtype=np.float32)
    amap[10:20, 10:20] = 1.0
    ov = make_overlay(img, amap, threshold=0.5)
    assert ov.size == img.size
    desc = description_schema("screw").model_validate(
        {
            "defect_type": "thread_side",
            "location": "middle of shank",
            "size": "small",
            "severity": "high",
            "visual_description": "dented thread",
            "confidence": 0.7,
        }
    )
    q = retrieval_query("screw", desc)
    assert "thread side" in q and "dented thread" in q


def test_llm_offline_cache_miss_raises(tmp_path):
    llm = LLM(cache_dir=tmp_path, offline=True)
    with pytest.raises(LookupError):
        llm.generate("describe", "m", "sys", ["hi"], description_schema("bottle"))


def test_cost_estimate_counts_thinking_as_output():
    usage = {"prompt_tokens": 1_000_000, "output_tokens": 500_000, "thinking_tokens": 500_000}
    assert estimate_cost(usage, {"m": {"input": 1.0, "output": 2.0}}, "m") == pytest.approx(3.0)


def test_track_counts_only_this_threads_calls(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from pydantic import BaseModel

    from defectlens.agents.llm import LLM

    class Out(BaseModel):
        x: int

    llm = LLM(api_key="unused", cache_dir=tmp_path / "c", usage_log=tmp_path / "u.jsonl")
    llm._call = lambda *a, **k: {"output": {"x": 1}, "usage": [10, 2, 0], "latency_s": 0.0}

    def run(i):
        with llm.track() as calls:
            for j in range(3):
                llm.generate("s", "m", "sys", [f"{i}-{j}"], Out)
        return LLM.summarize(calls)["calls"]

    with ThreadPoolExecutor(8) as ex:
        counts = list(ex.map(run, range(16)))
    assert counts == [3] * 16
    assert len(llm.records) == 48
    assert len((tmp_path / "u.jsonl").read_text().splitlines()) == 48
