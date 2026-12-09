# Progress log

Dated log of what was done and what came out of it. Newest entries at the top.

## 2026-12-09 — Training finished, evaluation, agents, demo, deliverables

**Training (notebook 02).**
- All 8 final runs and the 5-run sweep are finished.
- The free Colab GPU dropped mid-run and then hit its quota, so EfficientAD grid and bottle were trained on an Apple M4 GPU (MPS) with the same code, settings, split and run IDs (`scripts/train_local_mps.py`). The results were uploaded to Drive, and notebook 02 was finished on a Colab CPU runtime (finished runs are loaded, not retrained).
- Sweep on screw (validation):
  - PatchCore A/B/C: 0.976 / 0.961 / 0.962;
  - EfficientAD 3k / 6k steps: 0.669 / 0.880. Chosen: A and E.

**Evaluation (notebook 03, held-out test).**

| | Image AUROC | Pixel AUROC | AUPRO | F1 | Size |
|---|---|---|---|---|---|
| PatchCore (mean) | 0.985 | 0.986 | 0.931 | 0.964 | 268 MB |
| EfficientAD (mean) | 0.965 | 0.961 | 0.911 | 0.952 | 32 MB |

- **PatchCore** reproduces the paper: 0.986 vs. 0.982–0.984 on the full test folder.
- **EfficientAD** scores 0.880 on screw vs. 0.96 published, because it trained for 6k steps vs. 70k.
- 13 figures were produced; failure analysis, verdict and summary are written in the notebook.
- The 8 detectors were published to `Shreram/defectlens-models`.
- **Fix:** app inference now resizes like the evaluation path, so app scores equal the reported scores exactly (they were 0.03–0.07 off before).

**Agents (notebooks 04–05, run locally; Gemini spend recorded only in the git-ignored local notes).**

| Test | Result |
|---|---|
| Describe accuracy | 68% with heatmap vs. 61% photo only (screw 66% vs. 44%) |
| Retrieval | hit@1 72%, hit@3 90% |
| RAG ablation | correct guide cited 72% vs. 0%; 4.05 vs. 2.9 actions; judge actionability 4.0 vs. 3.7 |
| Judge mismatch test | score drops for 20/20 swapped pairs (4.3 → 2.35) |
| False alarms | "none" for 3/4 detector false alarms |

- 15-report hand-scoring page generated; waiting on the team's scores.

**Demo.**
- Hugging Face Spaces now requires a paid plan for Gradio apps (HTTP 402).
- **Decision (user): Streamlit Community Cloud (free).** The app was rewritten as `app/streamlit_app.py`. Detectors and example images load from the HF model repo; the Gemini key is a Streamlit secret; live agent runs are capped at 40 per day.
- Live and public: https://defectlens-demo.streamlit.app/ (logged-out access verified).
- `run_inspection` tracing is now optional, so the server runs without MLflow.

**Docs and deliverables.**
- Model card, full README, report outline with every number filled in, architecture updated to what was built, rubric map audited row by row.
- Slide deck (15 slides, speaker notes, native charts) in `deliverables/`; video run-of-show in `docs/video_run_of_show.md` (≈ 12.5 min).

**Open (team):**
1. Hand scores → judge–human κ.
2. Record and upload the video.
3. Write the report prose.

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

## 2026-12-09 (late): hand scores, video pipeline

- **Hand scores** (15 reports, graded by the team without seeing the judge's scores): the judge is within ±1 point in 100% / 93% / 87% of reports (accuracy / completeness / actionability) but stricter (means 4.27 / 4.20 / 4.00 vs. 4.87 / 4.80 / 4.80). Weighted κ −0.29 / −0.06 / 0.10, near zero because the team's scores sit at the ceiling (5/5 accuracy on 13 of 15). Neither the team nor the judge marked down the 7 reports whose defect type differs from the folder label, so label-based describe accuracy remains the real accuracy measure. Written into notebook 05 Findings, the README, the report outline and slide 13. The re-run used cached Gemini answers only.
- **Video pipeline:** `scripts/build_video.py` assembles the slides, the Databricks screenshots, the silent demo recording and one recorded audio file per script part. A synthetic voice was tried and rejected by the team; it remains only as a placeholder for previews.
- **Demo recorded** (4:26, silent). The builder crops the browser bars, blurs the file picker (it showed private folder names) and cuts idle stretches, to about 3.5 minutes.
- **Deck: 17 slides.** Added "How it fits together" (five stages and their tools) after the problem slide, and "Key decisions, and the alternatives we weighed" before the demo, so the video goes from the big picture to the details. The narration script is final; a test build is about 13.5 minutes.
- **Video done** (11:58). The team chose an AI narrator instead of their own voices: Gemini text-to-speech with a Tamil Nadu English voice, disclosed in the first sentence and an on-screen caption. The narration and the video's slides do not name the team. Each generated part was transcribed back and diffed against the script; EfficientAD was respelled for the voice after it was misheard. Loudness normalised to −16 LUFS. The team uploads it to YouTube.
- **Video published** on YouTube: https://youtu.be/9qgrB7kG2-U (11:54). Linked from the README.
- **Demo screenshots** (5, from the demo recording) added to `media/screenshots/` and to a "Demo screenshots" section of the README.
- **Report written** (`deliverables/DefectLens_report.md` and `.pdf`, 18 pages, abstract 297 words): drafted by Claude at the team's request from the report outline and the results files, fact-checked against `results/` and every figure, then reviewed and approved by the team. Linked from the README, the deliverables page and the rubric map. Extra figures in `deliverables/report_figures/` (system overview; one heatmap row per category).
- **Submitted** (9 Dec): the repository link is in the Canvas submission and the class spreadsheet.
