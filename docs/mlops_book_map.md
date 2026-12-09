# MLOps artifacts mapped to *Machine Learning Engineering in Action* (Ben Wilson, Manning 2022)

The rubric asks for "all artifacts explained in this book … relevant to your project". This table goes chapter by chapter: the practice the book argues for, and the file in this repository that shows we applied it.

> Chapter titles follow Manning's published table of contents. **S** = Shreram (Vision and MLOps), **K** = Sankalp (Agents and Product).

## Part 1: An introduction to ML engineering

| Ch. | Book practice | Our artifact | Owner |
|---|---|---|---|
| 1. What is a machine learning engineer? | Build the simplest solution that solves the business problem, and own it end to end: data → model → serving → monitoring. | End-to-end system: [`docs/architecture.md`](architecture.md) (diagram of every stage), [`README.md`](../README.md). Off-the-shelf algorithms (anomalib) instead of custom research code. | S + K |
| 2. Your data science could use some engineering | Version control, reproducible environments, packaged code instead of notebook-only code. | Installable package [`src/defectlens/`](../src/defectlens/) used by Colab, the app and Databricks; pinned versions in [`pyproject.toml`](../pyproject.toml) (anomalib 2.9.0) and [`app/requirements.txt`](../app/requirements.txt); public git history. | S |
| 3. Before you model: planning and scoping | Write down the problem, the success criteria and the scope *before* modeling; cut scope deliberately. | [`docs/phase0_plan.md`](phase0_plan.md) (scope, categories, risks with fallbacks, cut order), [`docs/rubric_map.md`](rubric_map.md) (requirement → artifact). | S + K |
| 4. Before you model: communication and logistics | Agree on roles, deadlines and checkpoints; keep stakeholders informed with plain-language updates. | Team split in [`docs/phase0_plan.md`](phase0_plan.md) §2; dated log [`docs/PROGRESS.md`](PROGRESS.md); project memory [`CLAUDE.md`](../CLAUDE.md). | S + K |
| 5. Experimentation: planning and researching | Survey the alternatives, test them quickly on a small sample, and pick a baseline with evidence. | Two detector families compared (memory-bank PatchCore vs. student–teacher EfficientAD); paper reference values in [`src/defectlens/eval/references.py`](../src/defectlens/eval/references.py); smoke test first in [`notebooks/02_train.ipynb`](../notebooks/02_train.ipynb). | S |
| 6. Experimentation: testing and evaluating | Compare candidates with a fixed protocol and fair metrics; don't tune on the test set. | Leak-free val/test split ([`docs/data_card.md`](data_card.md) §4), tuning sweep chosen on validation only (notebook 02), held-out test evaluated once ([`notebooks/03_evaluate.ipynb`](../notebooks/03_evaluate.ipynb)), bootstrap confidence intervals. | S |
| 7. Experimentation: from prototype to MVP | Turn the winning prototype into a minimal but complete product; measure inference cost early. | Gradio MVP [`app/app.py`](../app/app.py) on Hugging Face Spaces (CPU); CPU latency and model size measured for every run (`measure_latency`, `model_size_mb` in [`train.py`](../src/defectlens/models/train.py)). | K + S |
| 8. Finalizing an MVP with MLflow and runtime optimization | Track every experiment in MLflow (params, metrics, artifacts); register models; optimize runtime. | MLflow on Colab (sqlite store synced to Drive) and on Databricks (managed); TensorBoard logs; **Unity Catalog model registry** with champion/challenger aliases ([`pipelines/databricks/03_register.py`](../pipelines/databricks/03_register.py)); the CPU-latency tie-break in the sweep pick rule. | S |

## Part 2: Preparing for production: creating maintainable ML

| Ch. | Book practice | Our artifact | Owner |
|---|---|---|---|
| 9. Modularity for ML: writing testable, legible code | Small single-purpose functions and modules, so each piece can be tested on its own. | Modules: `data/` (download, split, datamodule), `models/` (train, infer, pyfunc), `eval/` (metrics), `rag/`, `agents/`, `monitoring/`. Notebooks only call these functions. | S + K |
| 10. Standards of coding and maintainable ML code | Style rules, linting, no magic numbers, clear names, docstrings. | `ruff` lint enforced in CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)); constants in [`config.py`](../src/defectlens/config.py); docstrings explain the *why*. | K |
| 11. Model measurement and why it's so important | Choose metrics that match the business problem; measure attribution and uncertainty, not just one number. | Image AUROC (sorting good vs. bad), pixel AUROC and AUPRO (localization), F1/precision/recall at the deployed threshold, latency, model size, per-defect-type tables ([`eval/metrics.py`](../src/defectlens/eval/metrics.py), notebook 03). Agent metrics: describe accuracy, retrieval hit@k, judge–human agreement ([`notebooks/05_agent_eval.ipynb`](../notebooks/05_agent_eval.ipynb)). | S + K |
| 12. Holding on to your gains by watching for drift | Monitor input data and predictions in production and alert before quality silently drops. | [`src/defectlens/monitoring/drift.py`](../src/defectlens/monitoring/drift.py): KS tests on brightness, contrast and sharpness of new images against training statistics, plus a flag-rate alert; the **Monitoring** tab in the demo app; LLM token and latency logs. | K |
| 13. ML development hubris | Avoid over-engineering, chasing the newest algorithm, and "fixing" what users don't need. | Pushback decisions in [`docs/phase0_plan.md`](phase0_plan.md): a NumPy vector index instead of a vector database; MLflow Tracing instead of an extra AgentOps service; PatchCore on CPU in the cloud instead of a GPU cluster; cheap models for describe/report, a stronger one only for the judge. | S + K |

## Part 3: Developing production ML code

| Ch. | Book practice | Our artifact | Owner |
|---|---|---|---|
| 14. Writing production code | Validate inputs, fail loudly, handle external-service errors, keep secrets out of code. | Data validation and checksum checks in [`pipelines/databricks/01_prepare_data.py`](../pipelines/databricks/01_prepare_data.py); structured outputs (Pydantic schemas), retries with backoff and disk caching in [`agents/llm.py`](../src/defectlens/agents/llm.py); secrets only in `.env`, Space secrets or `getpass` (never committed). | K + S |
| 15. Quality and acceptance testing | Unit tests, data tests, and acceptance criteria a model must pass before release. | `pytest` suite in [`tests/`](../tests/) run by CI on every push; **quality gate** (minimum test AUROC) before registry promotion; smoke test of the registered model; judge auto-evaluation with a mismatched-report sanity test and human agreement (notebook 05). | K + S |
| 16. Production infrastructure | Model registry, serving, feature/data storage, scheduled pipelines. | **Databricks Job** (prepare → train/evaluate → register) defined as code in [`pipelines/databricks/databricks.yml`](../pipelines/databricks/databricks.yml); data in a Unity Catalog volume; models in the UC registry and on the Hugging Face Hub; serving via the Hugging Face Space. | S |

## Summary of artifacts by type

| Artifact type | Where |
|---|---|
| Project plan and scope | `docs/phase0_plan.md`, `docs/rubric_map.md` |
| Architecture | `docs/architecture.md` |
| Data card | `docs/data_card.md` |
| Model card | `docs/model_card.md` |
| Reproducible config | `src/defectlens/config.py`, `pyproject.toml`, seeds, `data/splits/splits.csv`, archive checksums |
| Experiment tracking | MLflow (Colab + Databricks), TensorBoard (`results/tensorboard/`) |
| Model registry and versioning | Unity Catalog (`workspace.defectlens.patchcore_<category>`, champion/challenger), Hugging Face Hub model repo |
| Tests and CI | `tests/`, `.github/workflows/ci.yml` |
| Production pipeline | `pipelines/databricks/` |
| Serving | `app/` on Hugging Face Spaces |
| Monitoring and logging | `src/defectlens/monitoring/drift.py`, app Monitoring tab, LLM usage logs, MLflow traces |
| LLM/agent ops | `src/defectlens/agents/`, `notebooks/04_agents.ipynb`, `notebooks/05_agent_eval.ipynb` |
