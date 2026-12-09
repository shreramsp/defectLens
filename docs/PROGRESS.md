# Progress log

Dated log of what was done and what came out of it. Newest entries at the top.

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
