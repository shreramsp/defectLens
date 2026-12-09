# Rubric → artifact map

Every rubric requirement, the artifact that covers it, and who owns it. Status is updated at the end of every phase; the final audit marks each row ✅ or ❌.

Owners: **S** = Shreram Palanisamy, **K** = Sankalp Wahane (proposed split, see `docs/phase0_plan.md`).

## Deliverables

| # | Rubric requirement | Artifact (path) | Phase | Owner | Status |
|---|---|---|---|---|---|
| D1 | SOTA ML topic (anomaly detection, LLM agents, MLOps) | PatchCore + EfficientAD (`notebooks/02_train.ipynb`); agents (`src/defectlens/agents/`) | 2, 4 | S, K | ⏳ |
| D2 | Streamlit / Gradio / web demo with a proper scenario | `app/` deployed on Hugging Face Spaces; link in `README.md` | 6 | K | ⏳ |
| D3 | Public GitHub URL, accessible without login | https://github.com/shreramsp/defectLens | 0 | S | ✅ public, HTTP 200 logged out |
| D4 | README with details | `README.md` | 8 | S + K | ⏳ |
| D5 | Presentation deck (PowerPoint) in repo | `deliverables/DefectLens_slides.pptx` | 8 | S + K | ⏳ |
| D6 | 15-min video in repo, all members present their contributions | `deliverables/video.md` (link) + run-of-show `docs/video_run_of_show.md` | 8 | S + K | ⏳ |
| D7 | Video covers purpose, alternatives, tuning, deployment, it works, MLOps/AgentOps, evaluation methodology | `docs/video_run_of_show.md` (one section per item) | 8 | S + K | ⏳ |
| D8 | Cloud MLOps/LLMOps lifecycle (Bedrock-like) | Cloud pipeline in `pipelines/` + screenshots in `docs/cloud_pipeline.md` | 7 | S | ⏳ |
| D9 | Multimodal, multi-agent, multi-step workflow | Describe (image + heatmap) → Retrieve → Report → Judge (`src/defectlens/agents/workflow.py`) | 4 | K | ⏳ |
| D10 | RAG | `src/defectlens/rag/`, `data/guides/` | 4 | K | ⏳ |
| D11 | Auto-evaluation | Judge agent + `notebooks/05_agent_eval.ipynb` (judge–human agreement) | 4, 5 | K | ⏳ |
| D12 | Frontier models | Gemini 3.5 Flash-Lite and 3.8 Flash (current Google models) | 4 | K | ⏳ |

## MLOps (Ben Wilson, *Machine Learning Engineering in Action*)

Detailed chapter-by-chapter mapping goes in `docs/mlops_book_map.md` in Phase 7, once we have the book's chapter list.

| # | Practice / artifact | Artifact (path) | Phase | Owner | Status |
|---|---|---|---|---|---|
| M1 | Experiment tracking | MLflow runs + TensorBoard logs (`results/tensorboard/`) | 2 | S | ⏳ |
| M2 | Reproducible configs, pinned environment, fixed seeds | `configs/*.yaml`, `pyproject.toml`, `data/splits/*.csv` | 1–2 | S | ⏳ |
| M3 | Model registry and versioning | MLflow / HF Hub model registry, `docs/model_registry.md` | 2, 7 | S | ⏳ |
| M4 | Data card | `docs/data_card.md` | 1 | S | ⏳ |
| M5 | Model card | `docs/model_card.md` | 3 | S | ⏳ |
| M6 | Code tests | `tests/` (pytest) | every phase | K | ⏳ |
| M7 | CI (tests + lint) | `.github/workflows/ci.yml` | 7 | K | ⏳ |
| M8 | Logging | Structured logs in `src/defectlens/utils/logging.py`; agent cost/latency JSONL | 4, 6 | K | ⏳ |
| M9 | Monitoring / drift checks on new images | `src/defectlens/monitoring/drift.py` + monitoring page in the app | 7 | K | ⏳ |
| M10 | Production pipeline on a cloud provider (train, eval, register) | `pipelines/`, `docs/cloud_pipeline.md` | 7 | S | ⏳ |
| M11 | Runnable "retrain and infer" | `notebooks/02_train.ipynb` (end to end), `src/defectlens/models/infer.py` | 2 | S | ⏳ |
| M12 | Execution summary and results in GitHub, not just a Colab | Notebooks saved with outputs, `results/`, `docs/PROGRESS.md` | every phase | S + K | ⏳ |
| M13 | Eval dashboards (TensorBoard) | `results/tensorboard/` + screenshots in `notebooks/03_evaluate.ipynb` | 2–3 | S | ⏳ |
| M14 | AgentOps (traces, cost, latency of agent steps) | AgentOps / MLflow traces, `results/agent_runs/` | 4–5 | K | ⏳ |

## Model metrics and visualization (20% of grade)

| # | Rubric requirement | Artifact (path) | Phase | Owner | Status |
|---|---|---|---|---|---|
| V1 | Core metrics defined and reported | Image AUROC, pixel AUROC, AUPRO, F1/P/R, latency, size: `notebooks/03_evaluate.ipynb`, `results/metrics/*.json` | 3 | S | ⏳ |
| V2 | ROC and PR curves | `results/figures/roc_*.png`, `pr_*.png` | 3 | S | ⏳ |
| V3 | Confusion matrices | `results/figures/confusion_*.png` | 3 | S | ⏳ |
| V4 | Heatmap overlays | `results/figures/heatmaps/` | 3 | S | ⏳ |
| V5 | Score distributions (good vs. defective) | `results/figures/score_dist_*.png` | 3 | S | ⏳ |
| V6 | Per-category / per-defect-type tables | `results/metrics/per_defect.csv` | 3 | S | ⏳ |
| V7 | PatchCore vs. EfficientAD comparison | `results/figures/model_comparison_*.png` | 3 | S | ⏳ |
| V8 | Training curves | TensorBoard + `results/figures/training_curves.png` | 2–3 | S | ⏳ |
| V9 | Failure-case gallery with explanations | `notebooks/03_evaluate.ipynb` section "Failure cases" | 3 | S | ⏳ |
| V10 | Comparison with published numbers | `notebooks/03_evaluate.ipynb` section "Sanity check vs. papers" | 3 | S | ⏳ |
| V11 | Agent evaluation charts (accuracy, hit@k, agreement, ablations, cost) | `notebooks/05_agent_eval.ipynb`, `results/figures/agents_*.png` | 5 | K | ⏳ |

## Data, methods and notebook documentation

| # | Rubric requirement | Artifact (path) | Phase | Owner | Status |
|---|---|---|---|---|---|
| N1 | Proper dataset split | `notebooks/01_data.ipynb` "Splits" section + `data/splits/` | 1 | S | ⏳ |
| N2 | Data augmentation principles (incl. unsafe ones) | `notebooks/01_data.ipynb` "Augmentation" section | 1 | S | ⏳ |
| N3 | Heavily documented notebooks | Markdown "why" cells in every notebook | all | S + K | ⏳ |
| N4 | "Why these parameters" section (loss, activation, normalization, augmentation, optimizer) | `notebooks/02_train.ipynb` section "Why we chose these settings" | 2 | S | ⏳ |
| N5 | Ready-made libraries used | anomalib, MLflow, Gradio, google-genai | all | S + K | ✅ planned |
| N6 | Inputs, outputs and key metrics elaborated | `README.md` + `docs/architecture.md` §1 | 0, 8 | S + K | 🟡 draft in architecture.md |
| N7 | Original work (Turnitin) | All code and prose written for this project; no copied notebooks | all | S + K | ongoing |

## Report (written by the team in their own words)

| # | Section | Artifact | Phase | Owner | Status |
|---|---|---|---|---|---|
| R1 | Title, authors, abstract ≤300 words | `docs/report_outline.md` → final report | 8 | S + K | ⏳ |
| R2 | Introduction (10%) | same | 8 | S | ⏳ |
| R3 | Related work (10%) | same; papers: PatchCore (Roth et al. 2022), EfficientAD (Batzner et al. 2024), MVTec AD (Bergmann et al. 2019/2021), RAG, LLM-as-judge | 8 | K | ⏳ |
| R4 | Data (10%) | same + `docs/data_card.md` | 8 | S | ⏳ |
| R5 | Methods (30%) | same | 8 | S + K | ⏳ |
| R6 | Experiments and results (30%) | same + figures from `results/` | 8 | S + K | ⏳ |
| R7 | Conclusion (5%) | same | 8 | K | ⏳ |
| R8 | Writing / formatting (5%) | final PDF | 8 | S + K | ⏳ |
| R9 | Supplementary material | Repo link, demo link, video | 8 | S + K | ⏳ |

## Gaps found in review

- **Ben Wilson book mapping (M-rows):** the list above follows the master prompt. The exact chapter mapping needs the book's chapter list (Phase 7).
- **Report PDF location:** the rubric asks for the report but not where to put it. Proposed: `deliverables/DefectLens_report.pdf`.
