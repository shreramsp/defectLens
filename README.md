# DefectLens: automated visual inspection with anomaly detection and AI agents

**Shreram Palanisamy · Sankalp Wahane**

<a href="https://youtu.be/9qgrB7kG2-U" title="Watch the DefectLens presentation and demo on YouTube">
  <img src="https://img.youtube.com/vi/9qgrB7kG2-U/maxresdefault.jpg" alt="DefectLens presentation and demo video on YouTube" width="720">
</a>

▶️ **[Watch the presentation and live demo on YouTube (12 min)](https://youtu.be/9qgrB7kG2-U)** · 📄 **[Read the project report](deliverables/DefectLens_report.pdf)**

DefectLens inspects factory product photos. Two anomaly detectors, **PatchCore** and **EfficientAD**, learn what a *good* product looks like from defect-free photos only. They then flag defective items and show **where** the defect is with a heatmap. For each flagged item, a chain of multimodal **AI agents**:
1. **describes** the defect;
2. **retrieves** repair steps from a guide library (RAG);
3. **writes an inspection report**;
4. passes it to a separate **judge** agent, which scores it.

| | Link |
|---|---|
| 🌐 **Live demo** (no login needed) | **https://defectlens-demo.streamlit.app/** |
| 📦 Trained models (8 detectors) | https://huggingface.co/Shreram/defectlens-models |
| ☁️ Cloud pipeline (Databricks) | [`pipelines/databricks/`](pipelines/databricks/) · screenshots in [`media/screenshots/`](media/screenshots/) |
| 📄 **Project report** (PDF, 18 pages) | **[`deliverables/DefectLens_report.pdf`](deliverables/DefectLens_report.pdf)** · [read on GitHub](deliverables/DefectLens_report.md) |
| 🎞️ Presentation deck | [`deliverables/DefectLens_slides.pptx`](deliverables/DefectLens_slides.pptx) |
| 🎬 Presentation video (12 min) | https://youtu.be/9qgrB7kG2-U |

*Course final project (group of two). Who built what: see [Team contributions](#8-team-contributions).*

### Demo screenshots

| A defect is found and located | The agents' inspection report |
|---|---|
| ![PatchCore flags a screw with a deformed tip; the heatmap marks the tip, and the judge scores the report 4/5 on all three criteria](media/screenshots/demo_1_defect_found.png) | ![Report: decision FAIL, scrap the part; probable causes and four recommended actions, citing the retrieved repair guide](media/screenshots/demo_2_inspection_report.png) |
| **A good part passes** (score 0.354 < 0.5; agents not needed) | **Metrics page:** our scores vs. published results |
| ![An uploaded good screw is marked Looks good](media/screenshots/demo_3_good_part_passes.png) | ![Bar chart comparing our image AUROC with the PatchCore paper and anomalib benchmarks](media/screenshots/demo_4_metrics_page.png) |

**Monitoring page:** every request is logged and checked for drift against the training photos.

<img src="media/screenshots/demo_5_monitoring.png" alt="Monitoring tab: per-category flag rates, drift status and a histogram of recent anomaly scores" width="640">

---

## 1. The problem and our approach

- **The problem.** Inspecting products by eye is slow and inconsistent. Defects are also rare and varied, so there are never enough labelled defect photos to train a normal classifier.
- **Our approach.** We frame inspection as **anomaly detection**: learn "normal" from good photos, and flag anything that doesn't fit. A score and a heatmap alone don't tell a worker what to do, so an agent workflow turns each detection into a plain-language report with repair steps, and an independent judge checks it.

```mermaid
flowchart LR
    P["Product photo<br/>+ category"] --> D{"Detector<br/>PatchCore / EfficientAD"}
    D -->|"score < threshold"| G["🟢 Good"]
    D -->|"score ≥ threshold<br/>+ heatmap"| A1["Describe agent<br/>Gemini 3.5 Flash-Lite<br/>photo + heatmap"]
    A1 --> A2["Retrieve<br/>embeddings + vector search<br/>18 repair guides"]
    A2 --> A3["Report agent<br/>grounded, cites guides"]
    A3 --> A4["Judge agent<br/>Gemini 3.8 Flash<br/>accuracy · completeness · actionability"]
    A4 --> R["Scored inspection report"]
```

Full architecture (data → training → evaluation → registry → agents → app → cloud pipeline → monitoring): [`docs/architecture.md`](docs/architecture.md).

## 2. Inputs, outputs and key metrics

| | |
|---|---|
| **Input** | One RGB product photo and its category (bottle, carpet, grid, screw). |
| **Detector output** | Anomaly score in [0, 1], a good/defective decision at a threshold fixed on the validation split, and a pixel heatmap. |
| **Agent output** | Structured description (defect type, location, severity, confidence), the top-3 retrieved guides, a report (decision, disposition, causes, numbered actions, cited sources) and judge scores (1–5 each) as JSON. |
| **Detector metrics** | Image AUROC (finds defective images), pixel AUROC and AUPRO (finds *where*), F1, precision and recall at the frozen threshold, latency, model size. |
| **Agent metrics** | Describe accuracy against the dataset's defect labels, retrieval hit@1/@3, end-to-end correctness, judge sanity test, judge–human agreement, tokens and latency per report. |

## 3. Data

- **Dataset:** [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), four categories: two textures (**carpet, grid**) and two objects (**bottle, screw**), covering 18 defect types.
- **Training data:** good images only (1,073).
- **The split:** MVTec's test folder is split **50/50 into validation (212) and held-out test (226)**, stratified by defect type, with seed 42.
  - All thresholds and tuning use validation only; the test split is scored once.
  - We override anomalib's default, which reuses the test set for validation (leakage).
- **Augmentation:** none for training. Flips, rotations, colour jitter and similar changes can turn a good image into one that looks defective.
- **Details:** [`notebooks/01_data.ipynb`](notebooks/01_data.ipynb) and the [data card](docs/data_card.md).

## 4. Results

### Detectors (held-out test split)

| | PatchCore | EfficientAD (S) |
|---|---|---|
| Mean image AUROC | **0.985** | 0.965 |
| Mean pixel AUROC | **0.986** | 0.961 |
| Mean AUPRO (FPR ≤ 30%) | **0.931** | 0.911 |
| Mean F1 at the validation threshold | **0.964** | 0.952 |
| Latency, T4 GPU | 44 ms | 52 ms |
| Size | 268 MB | **32 MB** |

| Image AUROC per category | bottle | carpet | grid | screw |
|---|---|---|---|---|
| PatchCore | 1.000 | 0.983 | 0.997 | 0.961 |
| EfficientAD | 1.000 | 0.980 | 1.000 | 0.880 |

**Comparison with published results.**
- **PatchCore** reproduces the paper: 0.986 vs. 0.982–0.984 mean image AUROC on the full test folder.
- **EfficientAD** matches anomalib's benchmark on three categories, but is under-trained on screw: we used 6,000 of the paper's 70,000 steps to fit the free GPU. Our sweep shows screw improving from 0.669 to 0.880 validation AUROC between 3,000 and 6,000 steps.

**Failure modes:**
- defects smaller than about 0.5% of the image;
- defects that look like normal variation;
- false alarms on screws in unusual poses.

Every figure is in [`results/figures/03_evaluate/`](results/figures/03_evaluate/): ROC/PR curves, threshold selection, confusion matrices, score distributions, per-defect detection, heatmaps, training curves, failure galleries and the paper comparison. The full analysis is in [`notebooks/03_evaluate.ipynb`](notebooks/03_evaluate.ipynb), and the [model card](docs/model_card.md) summarizes it.

### Agents (held-out test images, PatchCore heatmaps)

| Metric | Result |
|---|---|
| Describe accuracy (defect type), photo + heatmap | **68%** (61% photo only; chance 17–25%) |
| ↳ screw, where the heatmap helps most | 66% with heatmap vs. 44% without |
| Retrieval hit@1 / hit@3 | 72% / **90%** |
| Reports citing the correct guide | 72% with RAG vs. 0% without |
| Recommended actions per report | 4.05 with RAG vs. 2.9 without; judge actionability 4.0 vs. 3.7 |
| Judge sanity test: report paired with the wrong photo | accuracy score drops for **20 of 20** (4.3 → 2.35 / 5) |
| Judge vs. human scores (15 reports) | Within ±1 point: 100% / 93% / 87% (accuracy / completeness / actionability). The judge is stricter (mean 4.2 vs. 4.8). Weighted κ ≈ 0 (−0.29 / −0.06 / 0.10), because our own scores were nearly all 5s; see notebook 05. |
| Tokens per full report (3 model calls) | ~6,500; API latency ~11 s (judge ~9 s) |

Details: [`notebooks/05_agent_eval.ipynb`](notebooks/05_agent_eval.ipynb) and [`results/agent_eval/`](results/agent_eval/).

## 5. How to retrain and infer

**Retrain** (Google Colab with a T4 GPU, run from VS Code with Google's Colab extension or in the browser):
1. [`notebooks/01_data.ipynb`](notebooks/01_data.ipynb): checks the MVTec archives (from Google Drive, `defectlens/raw/`), extracts them, rebuilds and verifies the split (about 5 min).
2. [`notebooks/02_train.ipynb`](notebooks/02_train.ipynb): smoke test, tuning sweep, then the 8 final runs, logged to MLflow and TensorBoard. Checkpoints are saved to Drive, and finished runs are skipped after a disconnect (about 2 h on a T4).
3. [`notebooks/03_evaluate.ipynb`](notebooks/03_evaluate.ipynb): all metrics and figures, then publishes the detectors to the Hugging Face Hub (CPU is enough, about 15 min).
4. [`notebooks/04_agents.ipynb`](notebooks/04_agents.ipynb) and [`05_agent_eval.ipynb`](notebooks/05_agent_eval.ipynb): agents and their evaluation. These run locally and need `GEMINI_API_KEY` in `.env`.

**Infer** in Python (CPU is fine):
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision && pip install -e ".[train,agents]"
```
```python
from huggingface_hub import snapshot_download
from PIL import Image
from defectlens.models.infer import Detector

root = snapshot_download("Shreram/defectlens-models")
det = Detector(f"{root}/patchcore/screw")
print(det.predict(Image.open("screw.png")))   # score, threshold, is_anomalous, anomaly_map, latency_ms
```

**Run the web demo locally:** `pip install streamlit && streamlit run app/streamlit_app.py`. A Gradio version, [`app/app.py`](app/app.py), runs locally too. Hugging Face Spaces now requires a paid plan for Gradio apps, so the public demo runs on Streamlit Community Cloud.

**Cloud pipeline:** a Databricks job with three tasks, `prepare_data → train_evaluate → register`. It runs PatchCore on bottle on serverless CPU, logs to MLflow, and registers the model in Unity Catalog only if it passes a quality gate (AUROC ≥ 0.90). The cloud run gave test image AUROC 1.000 and pixel AUROC 0.986, matching the Colab run. See [`pipelines/databricks/README.md`](pipelines/databricks/README.md).

## 6. MLOps and AgentOps

Each practice from Ben Wilson's *Machine Learning Engineering in Action* is mapped to the file that implements it in [`docs/mlops_book_map.md`](docs/mlops_book_map.md). In short:

| Practice | Where |
|---|---|
| Experiment tracking | MLflow ([`results/mlflow/`](results/mlflow/)) and TensorBoard ([`results/tensorboard/`](results/tensorboard/)): parameters, metrics, losses, timing |
| Reproducibility | Pinned `anomalib==2.9.0`, fixed seeds, committed split CSVs ([`data/splits/`](data/splits/)), archive SHA-256 checks, deterministic run IDs |
| Model registry and versioning | Hugging Face Hub (demo) and Databricks Unity Catalog (`@champion` alias, quality gate) |
| Documentation | [Data card](docs/data_card.md), [model card](docs/model_card.md), [architecture](docs/architecture.md), [progress log](docs/PROGRESS.md) |
| Tests and CI | `pytest` ([`tests/`](tests/)) and `ruff` on every push ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) |
| Monitoring | Drift check on every uploaded image (KS test on brightness, contrast and sharpness against the training images) and the flag rate, on the demo's **Monitoring** tab ([`src/defectlens/monitoring/drift.py`](src/defectlens/monitoring/drift.py)) |
| AgentOps | Structured (schema-validated) outputs, retries, response caching, per-call token and latency logs ([`results/agent_runs/`](results/agent_runs/)), MLflow traces of every agent step, an LLM judge, and a daily cap on live agent runs in the demo |

## 7. Repository layout

```
notebooks/        00–05: Colab check, data, training, evaluation, agents, agent evaluation (saved with outputs)
src/defectlens/   installable package: data/ models/ eval/ rag/ agents/ monitoring/
app/              streamlit_app.py (public demo) and app.py (Gradio, local)
pipelines/        databricks/: three-task job, bundle definition, local simulator
data/             splits/ (CSV, committed), guides/ (18 synthetic repair guides), index/ (embeddings)
results/          metrics, figures, MLflow and TensorBoard logs, agent evaluation outputs
docs/             architecture, data and model cards, MLOps book map, rubric map, report outline, video plan
media/            screenshots for the deck and video
deliverables/     slide deck
tests/            pytest suite
```

## 8. Team contributions

| | Shreram Palanisamy: vision and MLOps | Sankalp Wahane: agents and product |
|---|---|---|
| Built | Data pipeline and leak-free split; PatchCore and EfficientAD training, tuning and evaluation; MLflow/TensorBoard tracking; model card; Databricks pipeline with quality gate and registry | Repair-guide library and RAG; four-agent workflow (describe, retrieve, report, judge); agent evaluation and ablations; web demo; CI and monitoring |
| Presents | Problem, data, detectors, tuning, results, cloud pipeline | Agents, agent evaluation, live demo |

We built the project together, so many parts overlap; the split above shows who led each part.

## 9. License and credits

- **Code:** MIT.
- **Data:** MVTec AD © MVTec Software GmbH, CC BY-NC-SA 4.0 (non-commercial). The dataset is not included in this repository. The trained weights and the demo's example images are shared under the same non-commercial terms.
- **Repair guides:** synthetic, written for this project. They are not real manufacturing procedures.
- **References:** Bergmann et al., *MVTec AD* (CVPR 2019); Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore, CVPR 2022); Batzner et al., *EfficientAD* (WACV 2024); Akçay et al., *Anomalib* (2022).
