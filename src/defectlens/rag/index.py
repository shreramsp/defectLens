"""Chunk the repair guides, embed them with Gemini, and search them.

Why chunk by section? Each guide has fixed sections (what it looks like, causes, severity,
steps, checks). A query written from an image description matches the "what it looks
like" section best, while the report needs the "steps" section. Embedding sections
separately lets the matching section decide the ranking; the retriever then returns the
**whole guide**, since the guides are short.

The index is two small files (``chunks.json`` + ``embeddings.npy``) committed to the repo, so
the demo app and the notebooks never need to re-embed the library. A vector database would
be overkill for about 90 vectors: a NumPy dot product searches them in microseconds.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768  # reduced from 3072: plenty for 90 short chunks, smaller index file


@dataclass
class Chunk:
    guide_id: str  # "<category>__<defect_type>"
    category: str
    defect_type: str
    title: str
    section: str
    text: str  # title + section heading + section body (so each chunk stands alone)


def load_guides(guide_dir: Path) -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted(Path(guide_dir).glob("*__*.md"))}


def chunk_guides(guides: dict[str, str]) -> list[Chunk]:
    chunks = []
    for gid, text in guides.items():
        category, defect_type = gid.split("__", 1)
        title = text.splitlines()[0].lstrip("# ").strip()
        for block in re.split(r"\n(?=## )", text)[1:]:  # one block per "## Section"
            heading, _, body = block.partition("\n")
            section = heading.lstrip("# ").strip()
            chunks.append(Chunk(gid, category, defect_type, title, section, f"{title}\n{section}\n{body.strip()}"))
    return chunks


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def embed_texts(client, texts: list[str], task_type: str, titles: list[str] | None = None) -> np.ndarray:
    """Embed with Gemini. ``task_type`` RETRIEVAL_DOCUMENT for guides, RETRIEVAL_QUERY for searches."""
    from google.genai import types

    vectors = []
    for i in range(0, len(texts), 50):  # batches of 50
        batch = texts[i : i + 50]
        cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM)
        if titles and task_type == "RETRIEVAL_DOCUMENT" and len(batch) == 1:
            cfg.title = titles[i]
        resp = client.models.embed_content(model=EMBED_MODEL, contents=batch, config=cfg)
        vectors += [e.values for e in resp.embeddings]
    return _normalize(np.array(vectors, dtype=np.float32))  # unit length → dot product = cosine similarity


def build_index(client, guide_dir: Path, out_dir: Path) -> None:
    chunks = chunk_guides(load_guides(guide_dir))
    emb = embed_texts(client, [c.text for c in chunks], "RETRIEVAL_DOCUMENT")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "chunks.json").write_text(json.dumps([c.__dict__ for c in chunks], indent=1))
    print(f"Indexed {len(chunks)} chunks from {len({c.guide_id for c in chunks})} guides → {out_dir}")


class Retriever:
    """Top-k guide search over the saved index. Query embeddings are cached on disk."""

    def __init__(self, index_dir: Path, guide_dir: Path, client=None, cache_dir: Path | str = ".cache/embed"):
        self.chunks = [Chunk(**c) for c in json.loads((Path(index_dir) / "chunks.json").read_text())]
        self.emb = np.load(Path(index_dir) / "embeddings.npy")
        self.guides = load_guides(guide_dir)
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def embed_query(self, query: str) -> np.ndarray:
        f = self.cache_dir / (hashlib.sha256(f"{EMBED_MODEL}|{EMBED_DIM}|{query}".encode()).hexdigest() + ".npy")
        if f.exists():
            return np.load(f)
        if self.client is None:
            raise LookupError("Query embedding not cached and no Gemini client given.")
        v = embed_texts(self.client, [query], "RETRIEVAL_QUERY")[0]
        np.save(f, v)
        return v

    def search(self, query: str, k: int = 3, category: str | None = None) -> list[dict]:
        """Return the ``k`` best guides: id, score (best chunk similarity), best section and full text."""
        sims = self.emb @ self.embed_query(query)
        best: dict[str, tuple[float, str]] = {}
        for c, s in zip(self.chunks, sims, strict=True):
            if category and c.category != category:
                continue
            if c.guide_id not in best or s > best[c.guide_id][0]:
                best[c.guide_id] = (float(s), c.section)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:k]
        return [
            {"guide_id": gid, "score": score, "matched_section": section, "text": self.guides[gid]}
            for gid, (score, section) in ranked
        ]
