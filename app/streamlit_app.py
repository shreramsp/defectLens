"""DefectLens web demo (Streamlit): photo → heatmap → AI description → repair steps → judge score.

Hosted on Streamlit Community Cloud (free CPU). Configuration:
- ``MODELS_REPO`` (env var or secret): Hugging Face model repo with the trained detectors and the example images;
  ``MODELS_DIR`` instead points to a local folder with the same layout (for local testing);
- ``GEMINI_API_KEY`` (secret): enables live agent runs on uploaded photos; never stored in code;
- ``DAILY_AGENT_LIMIT``: max live agent runs per day across all visitors (protects the API budget), default 40.

Example images come with precomputed agent results, so they work instantly and cost nothing.
Run locally:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CATEGORIES = ["bottle", "carpet", "grid", "screw"]
MODEL_KEYS = {"PatchCore": "patchcore", "EfficientAD": "efficientad"}

st.set_page_config(page_title="DefectLens", page_icon="🔍", layout="wide")

# Secrets (Streamlit Cloud) → environment, so the defectlens package finds them the usual way.
try:
    for key in ("GEMINI_API_KEY", "MODELS_REPO", "DAILY_AGENT_LIMIT"):
        if key in st.secrets and not os.environ.get(key):
            os.environ[key] = str(st.secrets[key])
except FileNotFoundError:  # no secrets file when running locally
    pass
os.environ.setdefault("DEFECTLENS_TRACING", "0")  # no MLflow on the demo server
DAILY_LIMIT = int(os.environ.get("DAILY_AGENT_LIMIT", "40"))

from defectlens.agents.workflow import make_overlay, report_markdown, run_inspection  # noqa: E402
from defectlens.monitoring.drift import drift_report, flag_rate_alert, image_stats  # noqa: E402


# ----------------------------------------------------------------------------- shared resources
@st.cache_resource(show_spinner="Downloading the trained detectors (first visit only)…")
def models_root() -> Path:
    if os.environ.get("MODELS_DIR"):
        return Path(os.environ["MODELS_DIR"])
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(os.environ.get("MODELS_REPO", "Shreram/defectlens-models")))


@st.cache_resource(max_entries=2, show_spinner="Loading the detector…")
def detector(model_key: str, category: str):
    from defectlens.models.infer import Detector

    return Detector(models_root() / model_key / category)


@st.cache_resource
def server_state() -> dict:
    """Shared by every visitor: the daily counter for live agent runs and the request log for monitoring."""
    return {"day": dt.date.today(), "count": 0, "log": deque(maxlen=500)}


@st.cache_resource(show_spinner=False)
def agents():
    from defectlens.agents.llm import LLM
    from defectlens.rag.index import Retriever

    llm = LLM(cache_dir="/tmp/defectlens_llm_cache")
    retriever = Retriever(REPO / "data" / "index", REPO / "data" / "guides", client=llm.client,
                          cache_dir="/tmp/defectlens_embed_cache")
    return llm, retriever


def examples_dir() -> Path | None:
    for d in (models_root() / "examples", HERE / "examples"):
        if (d / "index.json").exists():
            return d
    return None


@st.cache_data
def load_examples() -> list[dict]:
    d = examples_dir()
    return json.loads((d / "index.json").read_text()) if d else []


@st.cache_data
def reference_stats() -> dict:
    return json.loads((HERE / "assets" / "reference_stats.json").read_text())


# ----------------------------------------------------------------------------- inspection
def inspect(image: Image.Image, category: str, model_label: str, use_agents: bool, example: dict | None) -> dict:
    model_key = MODEL_KEYS[model_label]
    res = detector(model_key, category).predict(image)
    overlay = make_overlay(image.convert("RGB").resize((384, 384)), res["anomaly_map"], threshold=res["threshold"])
    state = server_state()
    state["log"].append({"time": dt.datetime.now().strftime("%H:%M:%S"), "category": category, "model": model_label,
                         "score": round(res["score"], 3), "flagged": res["is_anomalous"], **image_stats(image)})
    out = {"res": res, "overlay": overlay, "result": None, "note": ""}
    if not res["is_anomalous"]:
        out["note"] = "No defect flagged, so the agents are not needed."
        return out
    if not use_agents:
        out["note"] = "Agents switched off."
        return out

    cached = examples_dir() / "results" / f"{example['id']}__{model_key}.json" if example else None
    if cached and cached.exists():
        out["result"] = json.loads(cached.read_text())
        out["note"] = "Precomputed agent result for this example image (no API call)."
        return out
    if not os.environ.get("GEMINI_API_KEY"):
        out["note"] = "Live agents are not configured on this server (no API key). Try an example image."
        return out
    if state["day"] != dt.date.today():
        state.update(day=dt.date.today(), count=0)
    if state["count"] >= DAILY_LIMIT:
        out["note"] = f"Daily limit of {DAILY_LIMIT} live agent runs reached; try an example image."
        return out
    state["count"] += 1
    llm, retriever = agents()
    detection = {k: res[k] for k in ("model", "score", "threshold", "is_anomalous")}
    result = run_inspection(llm, retriever, image.convert("RGB").resize((384, 384)), overlay, category, detection)
    out["result"] = result
    out["note"] = f"Live run: {result['usage']['calls']} model calls, {result['wall_s']:.1f} s."
    return out


def show_result(out: dict, model_label: str) -> None:
    res = out["res"]
    if res["is_anomalous"]:
        st.error(f"### 🔴 Defect suspected\n**{model_label}** anomaly score **{res['score']:.3f}** "
                 f"(threshold {res['threshold']:.3f}, chosen on validation) · {res['latency_ms']:.0f} ms on CPU")
    else:
        st.success(f"### 🟢 Looks good\n**{model_label}** anomaly score **{res['score']:.3f}** "
                   f"(threshold {res['threshold']:.3f}, chosen on validation) · {res['latency_ms']:.0f} ms on CPU")
    st.image(out["overlay"], caption="Heatmap: red = most anomalous; white outline = above the threshold", width=384)
    result = out["result"]
    if result is None:
        st.caption(out["note"])
        return
    judge = result.get("judge") or {}
    if judge:
        c1, c2, c3 = st.columns(3)
        c1.metric("Judge: accuracy", f"{judge['accuracy']}/5")
        c2.metric("Judge: completeness", f"{judge['completeness']}/5")
        c3.metric("Judge: actionability", f"{judge['actionability']}/5")
    st.markdown(report_markdown(result))
    st.caption(out["note"])
    with st.expander("Agent details: describe output, retrieved guides (RAG), judge verdict"):
        st.markdown("**Describe agent output**")
        st.json(result["description"])
        if result.get("retrieved"):
            st.markdown("**Retrieved repair guides**")
            st.dataframe(pd.DataFrame(result["retrieved"]).round(3), hide_index=True)
        if judge:
            st.markdown("**Judge agent verdict**")
            st.json(judge)


# ----------------------------------------------------------------------------- page
st.title("🔍 DefectLens: automated visual inspection")
st.markdown(
    "Pick an example or upload a photo of a **bottle, carpet, grid or screw**, choose a detector and press "
    "**Inspect**. A detector trained only on *good* products flags anomalies and shows **where** they are. For flagged "
    "items, AI agents **describe** the defect, **retrieve** repair steps from a guide library (RAG), **write a "
    "report**, and a separate **judge** agent scores it."
)

tab_inspect, tab_metrics, tab_monitor, tab_about = st.tabs(["Inspect", "Metrics", "Monitoring", "About"])

with tab_inspect:
    left, right = st.columns([1, 2], gap="large")
    with left:
        examples = load_examples()
        source = st.radio("Photo", ["Example image", "Upload my own"], horizontal=True)
        image, example = None, None
        if source == "Example image" and examples:
            labels = [f"{e['category']} · {e['id'].split('__')[1].replace('_', ' ')}" for e in examples]
            pick = st.selectbox("Example (MVTec AD held-out test image)", range(len(examples)),
                                format_func=lambda i: labels[i])
            example = examples[pick]
            image = Image.open(examples_dir() / example["file"]).convert("RGB")
            category = example["category"]
            st.caption(f"Product category: **{category}**")
        else:
            category = st.selectbox("Product category", CATEGORIES)
            upload = st.file_uploader("Product photo", type=["png", "jpg", "jpeg"])
            if upload is not None:
                image = Image.open(upload).convert("RGB")
        if image is not None:
            st.image(image, width=300)
        model_label = st.radio("Detector", list(MODEL_KEYS), horizontal=True,
                               help="PatchCore is more accurate; EfficientAD is 8× smaller.")
        use_agents = st.checkbox("Run AI agents on flagged items", value=True)
        go = st.button("Inspect", type="primary", disabled=image is None, width="stretch")
    with right:
        if go and image is not None:
            with st.spinner("Inspecting… (live agent runs take about 10 seconds)"):
                st.session_state["last"] = (inspect(image, category, model_label, use_agents, example), model_label)
        if "last" in st.session_state:
            show_result(*st.session_state["last"])
        else:
            st.info("Results appear here.")

with tab_metrics:
    st.subheader("Held-out test results (threshold fixed on the validation split)")
    table = REPO / "results" / "metrics" / "test_results.csv"
    if table.exists():
        st.dataframe(pd.read_csv(table).round(3), hide_index=True)
    fig_dir = REPO / "results" / "figures" / "03_evaluate"
    figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
    for f in figs:
        st.markdown(f"**{f.stem.replace('_', ' ').capitalize()}**")
        st.image(str(f), width="stretch")

with tab_monitor:
    st.subheader("Monitoring: recent requests and drift check")
    st.caption("Each request's brightness, contrast and sharpness are compared with the training images (KS test, "
               "α = 0.01). A drift warning means new photos no longer look like the ones the detector learned from.")
    log = list(server_state()["log"])
    if not log:
        st.info("No requests yet since the server started.")
    else:
        df = pd.DataFrame(log)
        ref = reference_stats()
        for cat, grp in df.groupby("category"):
            rep = drift_report(grp[["brightness", "contrast", "sharpness"]].to_dict("records"), ref[cat])
            flags = flag_rate_alert(grp.flagged.tolist(), expected_rate=0.5)
            feats = ", ".join(f"{k}: p={v['p_value']:.3f}{' ⚠️' if v['drift'] else ''}"
                              for k, v in rep["features"].items())
            st.markdown(f"- **{cat}** ({rep['n_recent']} images): {rep['status']}. {feats} · flag rate "
                        f"{flags.get('recent_rate', 0):.0%}")
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.hist(df.score, bins=20, range=(0, 1), color="#2a6fdb")
        ax.set(xlabel="anomaly score", ylabel="requests", title="Scores of recent requests")
        plt.tight_layout()
        st.pyplot(fig, width="content")
        st.dataframe(df.tail(50), hide_index=True)
    st.caption(f"Live agent runs today: {server_state()['count']} of {DAILY_LIMIT}.")

with tab_about:
    st.markdown("""
### How it works
1. **Detect**: PatchCore (memory bank of pretrained features) or EfficientAD (student–teacher + autoencoder), trained
   with anomalib on MVTec AD *good* images only. The threshold was chosen on a validation split, never on test.
2. **Describe**: Gemini (multimodal) reads the photo and the heatmap and returns a structured description.
3. **Retrieve**: the description is embedded and matched against 18 synthetic repair guides (vector search).
4. **Report**: Gemini writes an inspection report grounded in the retrieved guides.
5. **Judge**: a stronger Gemini model grades the report for accuracy, completeness and actionability.

**Monitoring:** every request's image statistics are compared with the training images to detect drift.

**Code, notebooks and evaluation:** https://github.com/shreramsp/defectLens
**Team:** Shreram Palanisamy, Sankalp Wahane.

**Data:** MVTec AD © MVTec Software GmbH, CC BY-NC-SA 4.0 (non-commercial). Example images are from MVTec AD and
shared under the same license. The repair guides are synthetic, written for this project, and are not real procedures.
""")
