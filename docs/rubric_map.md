# Rubric → artifact map (final audit, 9 Dec 2026)

Every rubric requirement, the artifact that covers it, and who led it. **S** = Shreram Palanisamy, **K** = Sankalp Wahane.
✅ done and checked · 🟡 waiting on a team action (noted in the row).

## Deliverables

| # | Rubric requirement | Artifact | Owner | Status |
|---|---|---|---|---|
| D1 | SOTA ML topic (anomaly detection, LLM agents, MLOps) | PatchCore + EfficientAD ([`notebooks/02_train.ipynb`](../notebooks/02_train.ipynb)); agents ([`src/defectlens/agents/`](../src/defectlens/agents/)) | S, K | ✅ |
| D2 | Streamlit / Gradio / web demo with a proper scenario | https://defectlens-demo.streamlit.app/ ([`app/streamlit_app.py`](../app/streamlit_app.py)) | K | ✅ public, opens without login |
| D3 | Public GitHub URL, accessible without login | https://github.com/shreramsp/defectLens | S | ✅ |
| D4 | README with details | [`README.md`](../README.md): purpose, architecture, inputs/outputs, metrics, results, retrain/infer, links, contributions | S + K | ✅ (video link pending) |
| D5 | Presentation deck in the repo | [`deliverables/DefectLens_slides.pptx`](../deliverables/DefectLens_slides.pptx), 15 slides with speaker notes | S + K | ✅ |
| D6 | 15-minute video, all members present their contributions | https://youtu.be/9qgrB7kG2-U (11:54, on YouTube, opens without signing in); plan in [`docs/video_run_of_show.md`](video_run_of_show.md); linked from the README | S + K | ✅ |
| D7 | Video covers purpose, alternatives, tuning, deployment, it works, MLOps/AgentOps, evaluation | Run-of-show maps each item to a slide or demo step | S + K | ✅ planned |
| D8 | Cloud MLOps lifecycle | Databricks job, prepare → train/eval → gate → register ([`pipelines/databricks/`](../pipelines/databricks/), [`media/screenshots/`](../media/screenshots/)) | S | ✅ ran green |
| D9 | Multimodal, multi-agent, multi-step workflow | Describe (image + heatmap) → Retrieve → Report → Judge ([`workflow.py`](../src/defectlens/agents/workflow.py), [`04_agents.ipynb`](../notebooks/04_agents.ipynb)) | K | ✅ |
| D10 | RAG | [`src/defectlens/rag/index.py`](../src/defectlens/rag/index.py), [`data/guides/`](../data/guides/), [`data/index/`](../data/index/) | K | ✅ |
| D11 | Auto-evaluation | Judge agent + [`05_agent_eval.ipynb`](../notebooks/05_agent_eval.ipynb): mismatch test, judge vs. human | K | 🟡 hand scores → re-run the agreement cell |
| D12 | Frontier models | Gemini 3.5 Flash-Lite (describe, report), Gemini 3.8 Flash (judge), gemini-embedding-001 | K | ✅ |

## MLOps (Ben Wilson, *Machine Learning Engineering in Action*)

Chapter-by-chapter map: [`docs/mlops_book_map.md`](mlops_book_map.md).

| # | Practice / artifact | Artifact | Owner | Status |
|---|---|---|---|---|
| M1 | Experiment tracking | MLflow ([`results/mlflow/mlflow.db`](../results/mlflow/), `agents.db`), TensorBoard ([`results/tensorboard/`](../results/tensorboard/)) | S | ✅ |
| M2 | Reproducible configs, pinned environment, fixed seeds | [`src/defectlens/config.py`](../src/defectlens/config.py) (seed, categories, archive SHA-256), [`pyproject.toml`](../pyproject.toml) (anomalib 2.9.0), [`data/splits/splits.csv`](../data/splits/), deterministic run IDs | S | ✅ |
| M3 | Model registry and versioning | Hugging Face Hub [`Shreram/defectlens-models`](https://huggingface.co/Shreram/defectlens-models); Databricks Unity Catalog `patchcore_bottle` v1 `@champion` | S | ✅ |
| M4 | Data card | [`docs/data_card.md`](data_card.md) | S | ✅ |
| M5 | Model card | [`docs/model_card.md`](model_card.md) | S | ✅ |
| M6 | Code tests | [`tests/`](../tests/): 25 tests (splits, agents, monitoring) | K | ✅ pass |
| M7 | CI (tests + lint) | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml): ruff + pytest on every push | K | ✅ green |
| M8 | Logging | Per-call agent JSONL logs ([`results/agent_runs/`](../results/agent_runs/)); training timing and metrics in MLflow; request log in the demo | K | ✅ |
| M9 | Monitoring / drift checks on new images | [`src/defectlens/monitoring/drift.py`](../src/defectlens/monitoring/drift.py) + the demo's Monitoring tab | K | ✅ |
| M10 | Production pipeline on a cloud provider (train, eval, register) | Databricks ([`pipelines/databricks/README.md`](../pipelines/databricks/README.md)) | S | ✅ |
| M11 | Runnable "retrain and infer" | Notebooks 01–03 re-run end to end, skipping finished runs; [`src/defectlens/models/infer.py`](../src/defectlens/models/infer.py); README §5 | S | ✅ |
| M12 | Execution summary and results in GitHub, not just a Colab | Notebooks saved with outputs; [`results/`](../results/); [`docs/PROGRESS.md`](PROGRESS.md); Colab GPU session log ([`results/logs/`](../results/logs/)) | S + K | ✅ |
| M13 | Eval dashboards (TensorBoard) | [`results/tensorboard/`](../results/tensorboard/) (`tensorboard --logdir results/tensorboard`); training curves in notebooks 02 and 03 | S | ✅ |
| M14 | AgentOps (traces, cost, latency of agent steps) | MLflow traces per agent step, token/latency logs, retries, cache, demo daily cap | K | ✅ |

## Model metrics and visualization (20% of the grade)

Figures in [`results/figures/03_evaluate/`](../results/figures/03_evaluate/) unless noted.

| # | Rubric requirement | Artifact | Owner | Status |
|---|---|---|---|---|
| V1 | Core metrics defined and reported | Notebook 03 §1–2; [`results/metrics/test_results.csv`](../results/metrics/test_results.csv) (AUROC with 95% CI, pixel AUROC, AUPRO, F1/P/R, latency, size) | S | ✅ |
| V2 | ROC and PR curves | `roc_pr_curves.png` | S | ✅ |
| V3 | Confusion matrices | `confusion_matrices.png` | S | ✅ |
| V4 | Heatmap overlays | `heatmap_gallery.png` | S | ✅ |
| V5 | Score distributions (good vs. defective) | `score_distributions.png`, `threshold_selection.png` | S | ✅ |
| V6 | Per-category / per-defect-type tables | [`per_defect_type.csv`](../results/metrics/per_defect_type.csv), `per_defect_detection.png` | S | ✅ |
| V7 | PatchCore vs. EfficientAD comparison | `model_comparison.png` | S | ✅ |
| V8 | Training curves | `training_and_sweep.png`, [`results/figures/02_train/`](../results/figures/02_train/), TensorBoard | S | ✅ |
| V9 | Failure-case gallery with explanations | `failures_*.png` + notebook 03 §11 | S | ✅ |
| V10 | Comparison with published numbers | `paper_comparison.png`, [`paper_comparison.csv`](../results/metrics/paper_comparison.csv), notebook 03 §12 | S | ✅ |
| V11 | Agent evaluation charts | [`results/figures/05_agent_eval/`](../results/figures/05_agent_eval/): describe accuracy, confusion, hit@k, RAG ablation | K | ✅ (agreement table pending, see D11) |

## Data, methods and notebook documentation

| # | Rubric requirement | Artifact | Owner | Status |
|---|---|---|---|---|
| N1 | Proper dataset split | Notebook 01 "Splits" section, [`data/splits/`](../data/splits/), leakage override in [`datamodule.py`](../src/defectlens/data/datamodule.py) | S | ✅ |
| N2 | Data augmentation principles, including unsafe ones | Notebook 01 "Augmentation" section, [`augmentation_safety.png`](../results/figures/01_data/augmentation_safety.png) | S | ✅ |
| N3 | Heavily documented notebooks | Markdown "why" cells in notebooks 01–05 | S + K | ✅ |
| N4 | "Why these parameters" section (loss, activation, normalization, augmentation, optimizer) | Notebook 02, "Why we chose these settings" | S | ✅ |
| N5 | Ready-made libraries used | anomalib, MLflow, TensorBoard, google-genai, Streamlit, Databricks | S + K | ✅ |
| N6 | Inputs, outputs and key metrics elaborated | README §2, [`architecture.md`](architecture.md) §1, notebook 03 §1 | S + K | ✅ |
| N7 | Original work (Turnitin) | All code and prose written for this project | S + K | ✅ |

## Report (written by the team in their own words)

| # | Section | Artifact | Owner | Status |
|---|---|---|---|---|
| R1–R9 | Abstract, Introduction, Related work, Data, Methods, Experiments and results, Conclusion, formatting, supplementary | [`deliverables/DefectLens_report.pdf`](../deliverables/DefectLens_report.pdf) (Markdown: [`DefectLens_report.md`](../deliverables/DefectLens_report.md)); facts in [`docs/report_outline.md`](report_outline.md) | S + K | ✅ |

## Remaining team actions

1. ✅ Hand scores (15 reports) done; agreement filled in.
2. ✅ Video recorded and uploaded: https://youtu.be/9qgrB7kG2-U
3. ✅ Report written and reviewed by the team: `deliverables/DefectLens_report.pdf`.
