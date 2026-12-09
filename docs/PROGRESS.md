# Progress log

Dated log of what was done and what came out of it. Newest entries at the top.

## 2026-12-08 — Phases 1–7: data done; training running; agents, app, cloud pipeline built

**Phase 1 (data), run on Colab:** `notebooks/01_data.ipynb` saved with outputs.
- MVTec's direct download URL returned HTTP 403, so the four category archives were downloaded through MVTec's form and uploaded to Drive `raw/`. SHA-256 values are recorded in `config.ARCHIVE_SHA256`.
- Split (seed 42, stratified 50/50 of MVTec test): train 1,073 / val 212 / test 226 images. Leakage checks: 0 overlaps.
- `docs/data_card.md` written. Figures are in `results/figures/01_data/`.

**Phase 2 (training):** `notebooks/02_train.ipynb` is running on Colab: smoke test, a 5-config sweep on screw (validation only), then 2 models × 4 categories.

**Phases 3–6 (code ready, waiting for trained models):**
- `notebooks/03_evaluate.ipynb`: our metrics match anomalib's to about 4 decimals on test data. It also writes the agent image pack and publishes the models to the HF Hub.
- `notebooks/04_agents.ipynb` and `05_agent_eval.ipynb`: dry runs pass on a fake pack with a mocked Gemini.
  - Fixed a bug found in the dry run: per-report token counts mixed calls from parallel threads. Now each thread is tracked separately (`LLM.track`), with a regression test.
- Live agent test: bottle broken_small was described correctly, the correct guide was retrieved, and the judge gave 4/4/4 (3 calls, ~15 s).
- Gradio app, inference wrapper and drift monitoring: tested headless with fake models.

**Phase 7 (MLOps):**
- Databricks pipeline in `pipelines/databricks/`: prepare (checksum + split must equal the GitHub copy + image validation) → train/evaluate PatchCore on CPU → quality gate + Unity Catalog registration (champion/challenger) + smoke test from the registry. The job is defined as code in `databricks.yml`.
- Local simulation (`scripts/simulate_databricks.py`) on the real bottle archive passed end to end in about 2 minutes: test image AUROC 1.000, pixel AUROC 0.986, AUPRO 0.947. For reference, the PatchCore paper reports bottle 100 / 98.6.
- `src/defectlens/models/pyfunc.py`: MLflow pyfunc wrapper (base64 image in → score and decision out).
- `docs/mlops_book_map.md`: chapter-by-chapter mapping to *ML Engineering in Action*.
- CI now also lints `app/` and `pipelines/`. 25 tests pass.

## 2026-12-08 — Phase 0: setup and plan

**Setup (done and verified)**
- Installed the VS Code Python, Jupyter and Google Colab extensions. Fixes needed on the way: moved VS Code out of Downloads, updated VS Code 1.104.1 → 1.149.1 (Jupyter 2025.x needs ≥1.105), reinstalled the Colab extension (it had been removed along with Jupyter).
- Connected to a Colab GPU server (runtime 2026-10). `notebooks/00_colab_check.ipynb` output: **Tesla T4, 14.6 GB, CUDA available, PyTorch 2.11.0+cu130**.
- Gemini API key created and stored in `.env` (git-ignored). Verified locally (HTTP 200, model list) and from Colab via a hidden `getpass` prompt (68 models visible). A scan confirmed the key appears in no file other than `.env`.
- Created a public GitHub repo, https://github.com/shreramsp/defectLens (logged-out HTTP 200). First commit `3228abc`: `.gitignore`, `.env.example`, `notebooks/00_colab_check.ipynb`.

**Research findings**
- anomalib latest = 2.9.0 (Python ≥3.11). Its default `val_split_mode=SAME_AS_TEST` would leak test images into validation, so we will override it.
- Current Gemini models that accept images include 3.5 Flash-Lite and 3.8 Flash; embeddings via gemini-embedding-001.
- MVTec AD license: CC BY-NC-SA 4.0.
- Databricks Free Edition: serverless CPU only, 5 concurrent job tasks, daily quota, restricted outbound internet.
- Google Cloud free trial: no GPUs on VMs and no quota increases during the trial.

**Plan:** `docs/architecture.md`, `docs/rubric_map.md`, `docs/phase0_plan.md`, `CLAUDE.md`, `docs/rubric.md`.

**Decisions (user):** cloud pipeline = **Databricks Free Edition**; team split confirmed (Shreram = Vision and MLOps, Sankalp = Agents and Product). Categories carpet, grid, bottle, screw confirmed. License (CC BY-NC-SA 4.0) accepted; the dataset is never uploaded to GitHub. Deadline 10 Dec 2026.

**Storage test:** Google Drive mounts in the VS Code Colab extension (`drive.mount('/content/drive')`, 29 s); a write/read of `MyDrive/defectlens/persistence_check.txt` succeeded. Drive is the persistent store for data cache, checkpoints and logs.

**Phase 0 approved.** Open: the Ben Wilson table of contents (needed in Phase 7).
