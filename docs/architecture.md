# DefectLens — Architecture

Status: **approved 2026-12-08 (Phase 0); §4 updated 2026-12-09 with what was actually built.**

## 1. Inputs and outputs

| | What |
|---|---|
| **Input** | One RGB product photo (MVTec AD style, e.g. a bottle seen from above or a carpet close-up). |
| **Detector output** | Image anomaly score (0–1), a good/defective decision at a threshold chosen on the validation split, and a pixel anomaly heatmap + binary mask. |
| **Agent output** | A structured defect description (type, location, severity), the top-k matching repair-guide passages, an inspection report, and a judge score (accuracy, completeness, actionability, 1–5 each) as JSON. |
| **Key metrics** | Detector: image AUROC, pixel AUROC, AUPRO, F1/precision/recall at the chosen threshold, latency per image, model size. Agents: describe accuracy, retrieval hit@k, judge–human agreement, end-to-end correctness, cost and latency per report. |

## 2. System diagram

```mermaid
flowchart LR
    subgraph DATA["1 · Data"]
        A1["MVTec AD download<br/>4 categories"] --> A2["Stratified splits<br/>train / val / test<br/>saved CSVs, fixed seed"]
    end

    subgraph TRAIN["2 · Training on Colab T4"]
        B1["PatchCore<br/>anomalib"]
        B2["EfficientAD<br/>anomalib"]
        B3["Tuning sweep"]
    end

    subgraph EVAL["3 · Evaluation"]
        C1["Threshold picked<br/>on validation only"] --> C2["Held-out test metrics<br/>AUROC, AUPRO, F1"]
        C2 --> C3["Plots, failure gallery,<br/>paper comparison"]
    end

    subgraph TRACK["Tracking and registry"]
        D1["MLflow runs<br/>+ TensorBoard logs"]
        D2["Model registry<br/>versioned checkpoints"]
    end

    subgraph AGENTS["4 · Agents on Gemini"]
        E1["Describe agent<br/>image + heatmap"] --> E2["Retrieve agent<br/>RAG over repair guides"]
        E2 --> E3["Report agent"] --> E4["Judge agent<br/>JSON scores"]
        G1[("Guide library<br/>vector index")] --> E2
    end

    subgraph APP["5 · Demo app"]
        F1["Streamlit app on<br/>Streamlit Community Cloud, CPU"]
    end

    subgraph OPS["6 · Cloud pipeline and monitoring"]
        H1["Cloud job:<br/>train → eval → register"]
        H2["CI: tests + lint<br/>GitHub Actions"]
        H3["Monitoring:<br/>score drift, cost, latency"]
    end

    A2 --> B1 & B2
    B3 -.-> B1 & B2
    B1 & B2 --> C1
    B1 & B2 --> D1
    C2 --> D1
    C2 --> D2
    D2 --> F1
    F1 -->|"flagged image + heatmap"| E1
    E4 --> F1
    D2 --> H1
    F1 --> H3
    AGENTS -->|"traces, tokens, cost"| H3
```

**How to read it:** data is split once and the split lists are saved (1). Both detectors train on good images only (2). A threshold is chosen on the validation split, and the held-out test split is scored once (3). The best checkpoint of each model goes to the registry. The demo app (5) loads a registered model, runs it on an uploaded photo, and passes flagged items to the agent chain (4). The cloud pipeline re-runs train → eval → register, CI tests the code, and monitoring watches score drift and agent cost (6).

## 3. Proposed folder structure

```
defectLens/
├── README.md                  # front page: purpose, results, links, team contributions
├── CLAUDE.md                  # project memory for the AI build partner
├── pyproject.toml             # package + pinned dependencies (anomalib==2.9.0 etc.)
├── .env.example               # placeholder secrets; real .env is git-ignored
├── configs/                   # YAML configs: data, patchcore, efficientad, agents, pipeline
├── notebooks/
│   ├── 00_colab_check.ipynb   # GPU + key + storage check
│   ├── 01_data.ipynb          # download, EDA, splits, augmentation reasoning
│   ├── 02_train.ipynb         # smoke test, training, sweep, MLflow/TensorBoard
│   ├── 03_evaluate.ipynb      # metrics, plots, failure gallery (20% of grade)
│   ├── 04_agents.ipynb        # guide library, RAG, 4-agent workflow
│   └── 05_agent_eval.ipynb    # describe accuracy, hit@k, judge agreement, ablations
├── src/defectlens/            # importable package used by notebooks, app, pipeline, tests
│   ├── data/                  # split building, transforms
│   ├── models/                # train / infer / export / registry helpers
│   ├── eval/                  # metrics, plotting
│   ├── rag/                   # chunking, embeddings, vector index, retriever
│   ├── agents/                # Gemini client (cache, retries, cost log), 4 agents, workflow
│   ├── monitoring/            # drift checks, request logging
│   └── utils/                 # seeding, storage (Drive / HF Hub), config loading
├── data/
│   ├── splits/                # committed CSVs listing each image's split (no images in git)
│   └── guides/                # synthetic repair guides (Markdown, labelled as synthetic)
├── results/                   # committed small outputs: metrics JSON/CSV, figures, TB logs
├── app/                       # Streamlit demo (public) + Gradio version (local)
├── pipelines/                 # databricks/: train → evaluate → register job
├── tests/                     # pytest unit tests
├── docs/                      # architecture, rubric map, data card, model card, report outline…
├── deliverables/              # slide deck (.pptx), video link
└── .github/workflows/ci.yml   # lint + tests on every push
```

**Deviation from the master prompt:** agents live in `src/defectlens/agents/` instead of `src/agents/`. One installable package means the notebooks (on Colab), the app (on HF Spaces), the cloud pipeline and the tests all import the same code, with `pip install git+https://github.com/shreramsp/defectLens`.

## 4. Key design decisions (Phase 0 defaults; each re-explained in its notebook)

| Decision | Choice | Why |
|---|---|---|
| Library | `anomalib` 2.9.0, pinned | Ready-made, maintained implementations of both models; the rubric prefers libraries. Pinned because its API changes between versions. |
| Categories | **carpet, grid** (textures) + **bottle, screw** (objects) | Two textures and two objects. Screw and grid are known to be harder, which gives real failure cases to analyze; bottle is easy to explain in the demo. Hazelnut is the optional fifth if GPU time allows. 18 defect types → 18 repair guides. |
| Splits | MVTec train (good only) → train. MVTec test → **50% validation / 50% test, stratified by defect type**, seed 42, saved to CSV | Validation is needed to pick thresholds and hyperparameters without touching test. anomalib's default (`SAME_AS_TEST`) would reuse test images for validation, which is leakage, so we override it. |
| EfficientAD steps | **6,000** (paper: 70,000), chosen by a 3k vs. 6k sweep on screw | Fits free Colab GPU time; the cost (screw AUROC 0.880 vs. ~0.96 published) is measured and reported. |
| Tracking | MLflow (runs, params, metrics, artifacts) + TensorBoard (training curves, the rubric's "eval dashboard") | Both named in the brief. |
| Storage across disconnects | **Google Drive** (`drive.mount`, tested in the VS Code Colab extension); Hugging Face Hub as the model registry for the demo | The Colab runtime is wiped on disconnect; finished runs on Drive are skipped on re-run. |
| Describe / report LLM | `gemini-3.5-flash-lite` | The lightest current Flash-tier model that accepts images: fast and inexpensive, enough for short structured descriptions and reports. |
| Judge LLM | `gemini-3.8-flash` | A stronger, different model judges, which reduces the "grading its own homework" bias. |
| Embeddings | `gemini-embedding-001` | The guide library is small (about 20k tokens), so it is indexed once and stored as a file. |
| Vector index | Plain NumPy cosine search over 90 section chunks, stored in `data/index/` | 18 guides need no vector database; a small file deploys easily to the CPU demo. |
| Agent tracing | **MLflow Tracing** (a span per agent step) + JSONL token/latency logs | Works offline with the same MLflow store as training, so one tool covers MLOps and AgentOps. |
| Demo | **Streamlit on Streamlit Community Cloud** (free CPU); models and example images load from the Hugging Face Hub | Planned as Gradio on HF Spaces, but HF Spaces began requiring a paid plan for Gradio apps (Dec 2026). The Gradio version (`app/app.py`) still runs locally. |
| Cloud pipeline | **Databricks Free Edition**: Jobs (3 tasks), MLflow, Unity Catalog registry with a quality gate | Chosen by the team; no billing, full MLOps lifecycle. See `pipelines/databricks/README.md`. |
