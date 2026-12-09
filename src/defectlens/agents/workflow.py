"""The four-step inspection workflow: describe → retrieve → report → judge.

1. **Describe agent** (multimodal): looks at the product photo *and* the detector's heatmap
   overlay, and returns a structured description: defect type (chosen from the
   category's known types), location, size, severity, and a short visual description.
2. **Retrieve agent** (RAG): turns that description into a search query and fetches the
   best-matching repair guides from the vector index.
3. **Report agent**: writes the inspection report (decision, cause hypotheses, actions,
   disposition), grounded in the retrieved guides and citing them.
4. **Judge agent**: a different, stronger model scores the report against a written
   rubric (accuracy, completeness, actionability) and returns JSON. This is the
   automatic evaluation step; its agreement with human scores is measured in notebook 05.

Switches for the ablations: ``with_heatmap=False`` hides the heatmap from the describe
agent; ``with_rag=False`` gives the report agent no guides.
"""

from __future__ import annotations

import os
import time
from functools import cache
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, create_model

from defectlens.agents.llm import LLM, image_to_bytes
from defectlens.rag.index import Retriever

DESCRIBE_MODEL = "gemini-3.5-flash-lite"
REPORT_MODEL = "gemini-3.5-flash-lite"
JUDGE_MODEL = "gemini-3.8-flash"

# Known defect types per category (MVTec folder names); the describe agent must pick one of these.
DEFECT_TYPES: dict[str, list[str]] = {
    "bottle": ["broken_large", "broken_small", "contamination"],
    "carpet": ["color", "cut", "hole", "metal_contamination", "thread"],
    "grid": ["bent", "broken", "glue", "metal_contamination", "thread"],
    "screw": ["manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"],
}


# ----------------------------------------------------------------------------- schemas
@cache
def description_schema(category: str) -> type[BaseModel]:
    """Describe-agent output. ``defect_type`` is restricted to this category's types (+ 'none')."""
    options = tuple(DEFECT_TYPES[category]) + ("none",)
    return create_model(
        f"DefectDescription_{category}",
        defect_type=(Literal[options], Field(description="The single best-matching defect type, or 'none'.")),
        location=(str, Field(description="Where on the product, e.g. 'upper-left part of the rim'.")),
        size=(Literal["small", "medium", "large"], ...),
        severity=(Literal["low", "medium", "high", "critical"], ...),
        visual_description=(str, Field(description="One or two sentences describing what is visible.")),
        confidence=(float, Field(description="0 to 1: how sure you are about the defect type.")),
    )


class InspectionReport(BaseModel):
    decision: Literal["FAIL", "REVIEW", "PASS"]
    summary: str = Field(description="Two or three sentences an operator can read in ten seconds.")
    defect_type: str
    location: str
    severity: Literal["low", "medium", "high", "critical"]
    probable_causes: list[str]
    recommended_actions: list[str] = Field(description="Ordered, concrete steps.")
    disposition: Literal["scrap", "rework", "quarantine_for_review", "accept"]
    cited_guides: list[str] = Field(description="Guide ids the actions came from; empty if none were given.")


class JudgeVerdict(BaseModel):
    accuracy: int = Field(description="1-5: does the report match what is visible in the image and heatmap?")
    completeness: int = Field(description="1-5: are decision, defect, location, severity, causes, actions present?")
    actionability: int = Field(description="1-5: could an operator act on the steps without asking questions?")
    issues: list[str] = Field(description="Concrete problems found; empty if none.")
    rationale: str = Field(description="Two or three sentences justifying the scores.")


# ----------------------------------------------------------------------------- prompts
DESCRIBE_SYSTEM = """You are a visual quality inspector on a factory line. You receive a product photo and,
when available, a heatmap overlay from an anomaly detector (red/yellow = most unusual regions, blue = normal;
the outlined area is where the detector's score is above its threshold). The detector can be wrong: trust what
you can see in the photo, and use the heatmap as a pointer to where to look.
Describe the most important defect. Choose defect_type ONLY from the allowed list; use 'none' if you see no defect.
Be specific about location (use positions like top/bottom/left/right/centre, rim, head, tip, thread)."""

REPORT_SYSTEM = """You are a quality engineer writing a short inspection report for line operators.
Use the detector result and the inspector's description. When repair guides are provided, base the causes and
recommended actions on them and list their ids in cited_guides; do not invent steps that contradict them.
When no guides are provided, use your own engineering knowledge and leave cited_guides empty.
Decision rules: FAIL when a defect is confirmed; REVIEW when the detector and the description disagree or
confidence is low (< 0.5); PASS only when no defect is found. Keep it concise and practical."""

JUDGE_SYSTEM = """You are a strict senior quality auditor. You grade an automatically generated inspection report
using the product photo, the detector heatmap overlay, and the report itself. Score each criterion from 1 to 5:
- accuracy: 5 = defect type, location and severity match what is visible; 3 = partly right; 1 = wrong or invented.
- completeness: 5 = decision, defect, location, severity, causes, actions and disposition are all present and
  consistent; 3 = some missing or inconsistent; 1 = mostly missing.
- actionability: 5 = clear, ordered, specific steps an operator can follow immediately; 3 = generic advice;
  1 = no usable action.
Be critical: give 5 only when nothing could reasonably be improved. List concrete issues."""


def make_overlay(image: Image.Image, anomaly_map: np.ndarray, threshold: float | None = 0.5, alpha: float = 0.45):
    """Blend a heatmap over the photo (jet colours) and outline the above-threshold region."""
    import matplotlib

    img = image.convert("RGB")
    amap = np.asarray(anomaly_map, dtype=np.float32)
    amap_img = Image.fromarray(np.uint8(np.clip(amap, 0, 1) * 255)).resize(img.size, Image.BILINEAR)
    a = np.asarray(amap_img, dtype=np.float32) / 255
    heat = matplotlib.colormaps["jet"](a)[..., :3]
    out = (1 - alpha) * np.asarray(img, dtype=np.float32) / 255 + alpha * heat
    if threshold is not None:
        mask = a >= threshold
        edge = mask ^ np.roll(mask, 1, 0) | mask ^ np.roll(mask, 1, 1)
        out[edge] = [1.0, 1.0, 1.0]
    return Image.fromarray(np.uint8(np.clip(out, 0, 1) * 255))


def _guide_definitions(retriever: Retriever, category: str) -> str:
    """One line per allowed defect type: its 'what it looks like' text, so the agent knows the vocabulary."""
    lines = []
    for dtype in DEFECT_TYPES[category]:
        text = retriever.guides.get(f"{category}__{dtype}", "")
        look = text.split("## What it looks like", 1)[-1].split("##", 1)[0].strip() if text else ""
        lines.append(f"- {dtype}: {look}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- steps
def describe(llm: LLM, retriever: Retriever, image, overlay, category: str, detection: dict, with_heatmap=True):
    text = (
        f"Product category: {category}\n"
        f"Detector: {detection.get('model')} | anomaly score {detection.get('score', float('nan')):.3f} "
        f"(threshold {detection.get('threshold', 0.5):.3f}) → flagged as "
        f"{'DEFECTIVE' if detection.get('is_anomalous') else 'GOOD'}\n"
        f"Allowed defect types and what they look like:\n{_guide_definitions(retriever, category)}\n"
        + (
            "Image 1 is the photo; image 2 is the heatmap overlay."
            if with_heatmap
            else "Only the photo is provided (no heatmap)."
        )
    )
    parts = [text, image_to_bytes(image)] + ([image_to_bytes(overlay)] if with_heatmap and overlay else [])
    return llm.generate("describe", DESCRIBE_MODEL, DESCRIBE_SYSTEM, parts, description_schema(category))


def retrieval_query(category: str, desc) -> str:
    """Search text built from the agent's own description (never from the ground-truth label)."""
    dtype = desc.defect_type.replace("_", " ")
    return f"{category} defect: {dtype}. {desc.visual_description} Located: {desc.location}."


def report(llm: LLM, category: str, detection: dict, desc, guides: list[dict] | None):
    guide_text = (
        "\n\n".join(f"[guide id: {g['guide_id']}]\n{g['text']}" for g in guides) if guides else "No guides provided."
    )
    text = (
        f"Category: {category}\nDetector result: {detection}\n"
        f"Inspector description (JSON): {desc.model_dump_json()}\n\nRepair guides:\n{guide_text}"
    )
    return llm.generate("report", REPORT_MODEL, REPORT_SYSTEM, [text], InspectionReport)


def judge(llm: LLM, image, overlay, category: str, rep: InspectionReport):
    text = (
        f"Category: {category}\nReport to grade (JSON):\n{rep.model_dump_json(indent=1)}\n"
        "Image 1: photo. Image 2: heatmap overlay."
    )
    parts = [text, image_to_bytes(image)] + ([image_to_bytes(overlay)] if overlay else [])
    verdict = llm.generate("judge", JUDGE_MODEL, JUDGE_SYSTEM, parts, JudgeVerdict, thinking="LOW")
    for f in ("accuracy", "completeness", "actionability"):
        setattr(verdict, f, int(min(5, max(1, getattr(verdict, f)))))
    return verdict


def run_inspection(
    llm: LLM,
    retriever: Retriever,
    image: Image.Image,
    overlay: Image.Image | None,
    category: str,
    detection: dict,
    with_heatmap: bool = True,
    with_rag: bool = True,
    with_judge: bool = True,
    k: int = 3,
    restrict_category: bool = True,
) -> dict:
    """Run the full workflow for one flagged image and return every intermediate result."""
    t0 = time.perf_counter()
    with llm.track() as calls, _trace("inspection") as root:
        root.set_inputs(
            {"category": category, "detection": detection, "with_heatmap": with_heatmap, "with_rag": with_rag}
        )
        desc = describe(llm, retriever, image, overlay, category, detection, with_heatmap)
        with _trace("retrieve") as span:
            query = retrieval_query(category, desc)
            hits = retriever.search(query, k=k, category=category if restrict_category else None)
            span.set_inputs({"query": query})
            span.set_outputs([{"guide_id": h["guide_id"], "score": h["score"]} for h in hits])
        rep = report(llm, category, detection, desc, hits if with_rag else None)
        verdict = judge(llm, image, overlay, category, rep) if with_judge else None
        result = {
            "category": category,
            "detection": detection,
            "description": desc.model_dump(),
            "query": query,
            "retrieved": [{"guide_id": h["guide_id"], "score": h["score"]} for h in hits],
            "report": rep.model_dump(),
            "judge": verdict.model_dump() if verdict else None,
            "usage": llm.summarize(calls),
            "wall_s": time.perf_counter() - t0,
        }
        root.set_outputs({"decision": rep.decision, "judge": result["judge"]})
    return result


class _NoSpan:
    """Stand-in for an MLflow span when tracing is off or MLflow is not installed (e.g. the demo server)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def set_inputs(self, *_):
        pass

    def set_outputs(self, *_):
        pass


def _trace(name: str):
    """An MLflow tracing span when tracing is enabled (DEFECTLENS_TRACING=1, the default), else a no-op."""
    if os.environ.get("DEFECTLENS_TRACING", "1") != "1":
        return _NoSpan()
    try:
        import mlflow
    except ImportError:
        return _NoSpan()
    return mlflow.start_span(name=name)


def report_markdown(result: dict) -> str:
    """Human-readable report for the demo app and the hand-scoring sheet."""
    r, d = result["report"], result["description"]
    lines = [
        f"### Decision: **{r['decision']}** · disposition: {r['disposition'].replace('_', ' ')}",
        r["summary"],
        "",
        f"- **Defect:** {r['defect_type']} · **location:** {r['location']} · **severity:** {r['severity']}",
        f"- **Inspector saw:** {d['visual_description']} (confidence {d['confidence']:.2f})",
        "",
        "**Probable causes**",
        *[f"- {c}" for c in r["probable_causes"]],
        "",
        "**Recommended actions**",
        *[f"{i}. {a}" for i, a in enumerate(r["recommended_actions"], 1)],
    ]
    if r["cited_guides"]:
        lines += ["", "**Sources:** " + ", ".join(f"`{g}`" for g in r["cited_guides"])]
    return "\n".join(lines)
