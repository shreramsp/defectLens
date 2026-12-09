"""DefectLens demo: upload or pick a product photo → heatmap → AI description → repair steps → judge score.

Runs on a free CPU server (Hugging Face Spaces). Configuration (environment variables):
- ``MODELS_REPO``: Hugging Face model repo with the trained detectors (default below), or
- ``MODELS_DIR``: a local folder with ``<model>/<category>/{model.ckpt, meta.json}`` (for local testing);
- ``GEMINI_API_KEY``: enables the live agents (set as a Space secret; never in code);
- ``DAILY_AGENT_LIMIT``: max live agent runs per day (protects the API budget), default 40.

Example images come with precomputed agent results, so they work instantly and cost nothing.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from collections import deque
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from defectlens.agents.workflow import make_overlay, report_markdown, run_inspection  # noqa: E402
from defectlens.monitoring.drift import drift_report, flag_rate_alert, image_stats  # noqa: E402

os.environ.setdefault("DEFECTLENS_TRACING", "0")  # no MLflow server in the Space
HERE = Path(__file__).resolve().parent
REPO = HERE if (HERE / "data" / "guides").exists() else HERE.parent  # Space layout vs. repo layout
ASSETS = HERE / "assets"
CATEGORIES = ["bottle", "carpet", "grid", "screw"]
MODEL_KEYS = {"EfficientAD": "efficientad", "PatchCore": "patchcore"}
DAILY_LIMIT = int(os.environ.get("DAILY_AGENT_LIMIT", "40"))
LOG: deque = deque(maxlen=500)  # recent requests for the monitoring tab
_usage = {"day": dt.date.today(), "count": 0}


# ----------------------------------------------------------------------------- resources
def models_root() -> Path:
    if os.environ.get("MODELS_DIR"):
        return Path(os.environ["MODELS_DIR"])
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(os.environ.get("MODELS_REPO", "shreramsp/defectlens-models")))


MODELS_ROOT = models_root()


def detector(model_key: str, category: str):
    from defectlens.models.infer import get_detector

    return get_detector(str(MODELS_ROOT / model_key / category))


def load_examples() -> tuple[list, dict]:
    index_file = HERE / "examples" / "index.json"
    if not index_file.exists():
        return [], {}
    index = json.loads(index_file.read_text())
    rows = [[str(HERE / "examples" / e["file"]), e["category"]] for e in index]
    by_hash = {e["hash"]: e for e in index}
    return rows, by_hash


EXAMPLES, EXAMPLE_BY_HASH = load_examples()
REFERENCE = json.loads((ASSETS / "reference_stats.json").read_text())


def image_hash(img: Image.Image) -> str:
    return hashlib.sha1(np.asarray(img.convert("RGB")).tobytes()).hexdigest()


_agents = {}


def agents():
    """Create the Gemini client and retriever on first use (only if a key is configured)."""
    if "llm" not in _agents:
        from defectlens.agents.llm import LLM
        from defectlens.rag.index import Retriever

        llm = LLM(cache_dir="/tmp/defectlens_llm_cache")
        _agents["llm"] = llm
        _agents["retriever"] = Retriever(REPO / "data" / "index", REPO / "data" / "guides", client=llm.client,
                                         cache_dir="/tmp/defectlens_embed_cache")
    return _agents["llm"], _agents["retriever"]


# ----------------------------------------------------------------------------- actions
def inspect(image: Image.Image | None, category: str, model_label: str, use_agents: bool):
    if image is None:
        return "Upload a photo or pick an example first.", None, "", None, None, None
    model_key = MODEL_KEYS[model_label]
    det = detector(model_key, category)
    res = det.predict(image)
    overlay = make_overlay(image.convert("RGB").resize((384, 384)), res["anomaly_map"], threshold=res["threshold"])
    stats = image_stats(image)
    LOG.append({"time": dt.datetime.now().strftime("%H:%M:%S"), "category": category, "model": model_label,
                "score": round(res["score"], 3), "flagged": res["is_anomalous"], **stats})

    verdict = (
        f"## {'🔴 Defect suspected' if res['is_anomalous'] else '🟢 Looks good'}\n"
        f"**{model_label}** anomaly score **{res['score']:.3f}** (threshold {res['threshold']:.3f}, chosen on "
        f"validation) · {res['latency_ms']:.0f} ms on CPU"
    )
    if not res["is_anomalous"]:
        return verdict, overlay, "_No defect flagged, so the agents are not needed._", None, None, None
    if not use_agents:
        return verdict, overlay, "_Agents switched off._", None, None, None

    detection = {k: res[k] for k in ("model", "score", "threshold", "is_anomalous")}
    example = EXAMPLE_BY_HASH.get(image_hash(image))
    cached = HERE / "examples" / "results" / f"{example['id']}__{model_key}.json" if example else None
    if cached and cached.exists():
        result = json.loads(cached.read_text())
        note = "\n\n_Precomputed agent result for this example image (no API call)._"
    else:
        if not os.environ.get("GEMINI_API_KEY"):
            return verdict, overlay, "_Live agents are not configured on this server (no API key)._", None, None, None
        if _usage["day"] != dt.date.today():
            _usage.update(day=dt.date.today(), count=0)
        if _usage["count"] >= DAILY_LIMIT:
            limit_msg = f"_Daily limit of {DAILY_LIMIT} live agent runs reached; try an example._"
            return verdict, overlay, limit_msg, None, None, None
        _usage["count"] += 1
        llm, retriever = agents()
        result = run_inspection(llm, retriever, image.convert("RGB").resize((384, 384)), overlay, category, detection)
        note = f"\n\n_Live run: {result['usage']['calls']} model calls, {result['wall_s']:.1f} s._"

    judge = result.get("judge") or {}
    if judge:
        mean = np.mean([judge["accuracy"], judge["completeness"], judge["actionability"]])
        note = (f"\n\n**Judge agent score:** accuracy {judge['accuracy']}/5 · completeness {judge['completeness']}/5 · "
                f"actionability {judge['actionability']}/5 (mean {mean:.1f})" + note)
    retrieved = pd.DataFrame(result["retrieved"]).round(3) if result.get("retrieved") else None
    return verdict, overlay, report_markdown(result) + note, result["description"], retrieved, judge


def monitoring():
    if not LOG:
        return "No requests yet in this session.", None, None
    df = pd.DataFrame(LOG)
    lines = ["### Drift check (recent uploads vs. training images, KS test, α = 0.01)"]
    for cat, grp in df.groupby("category"):
        rep = drift_report(grp[["brightness", "contrast", "sharpness"]].to_dict("records"), REFERENCE[cat])
        flags = flag_rate_alert(grp.flagged.tolist(), expected_rate=0.5)
        feats = ", ".join(f"{k}: p={v['p_value']:.3f}{' ⚠️' if v['drift'] else ''}" for k, v in rep["features"].items())
        lines.append(f"- **{cat}** ({rep['n_recent']} images): {rep['status']}. {feats} · flag rate "
                     f"{flags.get('recent_rate', 0):.0%}")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(df.score, bins=20, range=(0, 1), color="#4C72B0")
    ax.set(xlabel="anomaly score", ylabel="requests", title="Scores of recent requests")
    plt.tight_layout()
    return "\n".join(lines), fig, df.tail(50)


# ----------------------------------------------------------------------------- UI
def metrics_tab():
    table = None
    for p in (ASSETS / "test_results.csv", REPO / "results" / "metrics" / "test_results.csv"):
        if p.exists():
            table = pd.read_csv(p)
            break
    fig_dir = ASSETS / "figures" if (ASSETS / "figures").exists() else REPO / "results" / "figures" / "03_evaluate"
    figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
    return table, [(str(f), f.stem.replace("_", " ")) for f in figs]


HEADER = """# 🔍 DefectLens: automated visual inspection
Pick an example (or upload a photo of a **bottle, carpet, grid or screw**), choose a detector, and press **Inspect**.
A detector trained only on *good* products flags anomalies and shows **where** they are; for flagged items, AI agents
**describe** the defect, **retrieve** repair steps from a guide library (RAG), **write a report**, and a separate
**judge** agent scores it."""

ABOUT = """### How it works
1. **Detect**: PatchCore (memory bank of pretrained features) or EfficientAD (student–teacher + autoencoder), trained
   with anomalib on MVTec AD good images only. Threshold chosen on a validation split.
2. **Describe**: Gemini (multimodal) reads the photo and the heatmap and returns a structured description.
3. **Retrieve**: the description is embedded and matched against 18 synthetic repair guides (vector search).
4. **Report**: Gemini writes an inspection report grounded in the retrieved guides.
5. **Judge**: a stronger Gemini model grades the report (accuracy, completeness, actionability).

**Monitoring:** every request's image statistics are compared with the training images (KS test) to detect drift.

**Code, notebooks, evaluation:** https://github.com/shreramsp/defectLens
**Team:** Shreram Palanisamy, Sankalp Wahane.

**Data:** MVTec AD © MVTec Software GmbH, CC BY-NC-SA 4.0 (non-commercial). Example images are from MVTec AD and
shared under the same license. Repair guides are synthetic, written for this project, and not real procedures."""

with gr.Blocks(title="DefectLens") as demo:
    gr.Markdown(HEADER)
    with gr.Tab("Inspect"):
        with gr.Row():
            with gr.Column(scale=1):
                category = gr.Dropdown(CATEGORIES, value="bottle", label="Product category")
                model = gr.Radio(list(MODEL_KEYS), value="EfficientAD", label="Detector")
                image = gr.Image(type="pil", label="Product photo", height=300)
                use_agents = gr.Checkbox(True, label="Run AI agents on flagged items")
                btn = gr.Button("Inspect", variant="primary")
                if EXAMPLES:
                    gr.Examples(EXAMPLES, inputs=[image, category], label="Examples (MVTec AD test images)")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                overlay = gr.Image(label="Heatmap (red = most anomalous; white outline = above threshold)", height=300)
                report = gr.Markdown()
                with gr.Accordion("Agent details", open=False):
                    desc = gr.JSON(label="Describe agent output")
                    retrieved = gr.Dataframe(label="Retrieved repair guides (RAG)")
                    judge = gr.JSON(label="Judge agent verdict")
        btn.click(inspect, [image, category, model, use_agents], [verdict, overlay, report, desc, retrieved, judge])
    with gr.Tab("Metrics"):
        table, gallery_items = metrics_tab()
        gr.Markdown("### Held-out test results (threshold fixed on validation)")
        if table is not None:
            gr.Dataframe(table.round(3))
        if gallery_items:
            gr.Gallery(gallery_items, columns=2, height="auto", label="Evaluation figures")
    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        mon_text, mon_plot, mon_table = gr.Markdown(), gr.Plot(), gr.Dataframe()
        refresh.click(monitoring, None, [mon_text, mon_plot, mon_table])
    with gr.Tab("About"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch()
