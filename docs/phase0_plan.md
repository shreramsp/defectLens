# Phase 0 plan — proposals and self-review

Status: **approved 2026-12-08.**

## 1. Dataset and license

**MVTec AD** (Bergmann et al., CVPR 2019 / IJCV 2021), from MVTec Software GmbH.

- **License: CC BY-NC-SA 4.0** (Attribution, NonCommercial, ShareAlike).
  - ✅ Class project use is allowed (non-commercial).
  - **Attribution:** we must credit MVTec and cite both papers in the README, report and demo.
  - **ShareAlike:** anything we redistribute that contains the images, such as the sample images in the demo, must carry the same license. We will **not** commit the dataset to git. The notebooks download it from MVTec's official URL, and the demo shows a handful of sample images with a license note.
  - ❌ No commercial use; the demo must not be offered as a product.
- **Download:** anomalib's `MVTecAD` datamodule fetches `mvtec_anomaly_detection.tar.xz` (about 5 GB, all 15 categories) from `mvtec-datasets.com` and checks its hash. Phase 1 extracts only our categories and caches them to persistent storage, so later sessions skip the download.

**Proposed categories (4):**

| Category | Kind | Train (good) | Test good / defective | Defect types |
|---|---|---|---|---|
| carpet | texture | 280 | 28 / 89 | color, cut, hole, metal_contamination, thread |
| grid | texture | 264 | 21 / 57 | bent, broken, glue, metal_contamination, thread |
| bottle | object | 209 | 20 / 63 | broken_large, broken_small, contamination |
| screw | object | 320 | 41 / 119 | manipulated_front, scratch_head, scratch_neck, thread_side, thread_top |

That gives 18 defect types, so 18 repair guides. Optional fifth category if GPU time allows: hazelnut.

## 2. Team split (2 members, about 7.5 min each in the video)

Both of you build together on one laptop. This split decides **who owns and presents which part**; each owner must be able to explain every line of it.

| | **Shreram Palanisamy: "Vision and MLOps"** | **Sankalp Wahane: "Agents and Product"** |
|---|---|---|
| Phases owned | 1 Data, 2 Training and tuning, 3 Evaluation and visualization, 7a Cloud pipeline and model registry | 4 Agents and RAG, 5 Agent evaluation, 6 Demo app, 7b CI, tests, monitoring, AgentOps |
| Video segment | Problem and purpose; data and splits; PatchCore vs. EfficientAD; tuning; metrics dashboards and failure cases; cloud pipeline | Agent workflow and RAG; judge and agent evaluation (agreement, ablations, cost); live demo; CI and monitoring |
| Report sections | Introduction, Data, Methods (detectors), Experiments (detectors) | Related Work, Methods (agents), Experiments (agents), Conclusion |
| Shared | README, slides, abstract, intro and outro of the video | |

This balances the two halves: the 20% visualization weight sits with Shreram, the demo and agent evaluation with Sankalp. Swap or adjust as you like.

## 3. Cloud options for the production pipeline (your decision)

The pipeline must, on a cloud ML platform: train → evaluate → log metrics → register the model, and leave a visible record (runs, registry entries, screenshots). We keep it small: **PatchCore on one category**, because it trains in minutes, even on CPU.

| Option | Cost model | Setup effort | GPU? | MLOps pieces included | Main risks |
|---|---|---|---|---|---|
| **A. Databricks Free Edition** ⭐ recommended | Free, no credit card | Medium (about 2–3 h) | No: serverless CPU only | MLflow tracking (same tool we use on Colab), model registry, Jobs/Workflows to schedule train → eval → register. Databricks is named in the rubric. | Outbound internet is limited to trusted domains, so we may need to upload the category subset to a Databricks Volume. Daily compute quota. CPU only, so we run PatchCore there, not EfficientAD. |
| **B. Google Vertex AI** | Trial credit, card required. GPU jobs effectively need a paid upgrade: free-trial accounts can't add GPUs and can't request quota increases. | High (about 6–10 h: IAM, buckets, container images, Vertex Pipelines) | Only after upgrading to paid | Vertex Pipelines, Experiments, Model Registry, endpoints. Same vendor as Gemini. | Most setup; billing surprises if a resource is left running (budget alert first); trial GPU restrictions. |
| **C. AWS SageMaker** | New-account credits, card required | High (about 6–10 h: IAM roles, S3, SageMaker Pipelines) | GPU quota usually 0 on new accounts; needs a request | SageMaker Pipelines, Experiments, Model Registry; Bedrock is mentioned in the rubric | IAM complexity; quota requests; easy to leave endpoints running. |
| **D. Azure ML (Azure for Students)** | Student credit, no card with a university email | High (about 6–8 h) | Student subscriptions usually have no GPU quota | Azure ML pipelines, MLflow-compatible tracking, model registry | Quota limits; credit expires after 12 months. |

**Why A:** it costs nothing, needs no card, and its MLflow is the same tool we already use on Colab, so our tracking and registry work carries over directly and the cloud step adds the least new learning. The trade-off is CPU only, which is fine because the cloud pipeline only needs to *demonstrate* production training and evaluation. The full GPU experiments stay on Colab.

## 4. Architecture self-review

### 4.1 Does every rubric item have an artifact?
Yes. Every row in `docs/rubric_map.md` names a file. **Gaps:** (1) the Ben Wilson chapter-by-chapter mapping needs the book's chapter list; (2) the rubric doesn't say where the report goes, so we propose `deliverables/`.

### 4.2 Data leakage check
| Risk | Status |
|---|---|
| anomalib's default `val_split_mode=SAME_AS_TEST` reuses the test images for validation | ❌ **would leak**, so we override it with our own saved stratified split |
| Threshold chosen on test | Prevented: the threshold is fitted on validation only; test is scored once at the end |
| Hyperparameter sweep judged on test | Prevented: the sweep is ranked on validation metrics only |
| Same image in two splits | A unit test asserts that the train, val and test file lists don't overlap |
| Agent prompts tuned on test images | Prevented: prompt development uses validation images only |
| Comparing to papers | Papers use the full MVTec test set. We report our held-out numbers as the main result, and full-test numbers *only* for the paper comparison, clearly labelled |

**Weakness to note:** each category has only 20–41 good test images, so validation and test each get roughly 10–20 good images. Thresholds and F1 will be noisy. Mitigations: report **bootstrap confidence intervals**, and (decided in Phase 1) optionally move about 10% of the *training* good images into validation to steady the threshold.

### 4.3 Affordability
| Resource | Estimate | Fits? |
|---|---|---|
| Colab T4: PatchCore, 4 categories | ~5 min each, ~20 min total | ✅ |
| Colab T4: EfficientAD-S, 4 categories at ~15–20k steps | ~30–40 min each, ~2.5 h total | ✅ spread over 2–3 sessions |
| Colab T4: tuning sweep on one category | ~1.5 h | ✅ |
| Gemini API | Small: short prompts, a capped number of evaluation images, every call cached | ✅ |
| Cloud pipeline (Databricks Free) | Free tier | ✅ |
| HF Spaces (CPU basic) | Free tier | ✅ |

### 4.4 Will the demo run on free CPU hosting?
HF Spaces CPU basic gives 2 vCPU and 16 GB RAM. EfficientAD-S is a small CNN (well under 1 s per image on CPU). PatchCore with a WideResNet-50 backbone and a 1% coreset should take about 1–2 s per image. Both fit. Fallback: export to ONNX/OpenVINO (anomalib supports this) and show precomputed results for the example images.

### 4.5 Top 5 risks and fallbacks
| # | Risk | Fallback |
|---|---|---|
| 1 | Colab GPU limits or disconnects in the middle of training | Save checkpoints and logs to persistent storage after every category; resume from there. Backup GPU: Kaggle Notebooks (free T4, about 30 h per week). |
| 2 | MVTec download is slow or the URL changes (5 GB tarball) | Cache the extracted categories once to private persistent storage; mirror datasets on Kaggle/HF as a backup source (with the license kept). |
| 3 | Public demo is abused and runs up API usage | Cached results for the example images; a daily cap on live uploads; a **separate API key** for the demo with its own budget alert; cost logging. |
| 4 | Cloud pipeline setup fails (quota, internet restrictions) | Shrink to the smallest working job (PatchCore, one category, uploaded data). Last resort: run the same pipeline in GitHub Actions on CPU and document why. |
| 5 | Library compatibility (anomalib 2.9 on the Colab 2026-10 runtime, AgentOps with the current Gemini SDK, Python 3.15 on the laptop) | Pin versions; smoke test first; MLflow GenAI tracing in place of AgentOps; a Python 3.12 virtual environment locally (anomalib needs ≥3.11, and PyTorch has no 3.15 builds yet). |

## 5. Pushback on the master plan

1. **Validation split leakage** (above): fixed by overriding anomalib's default.
2. **EfficientAD at full length (70k steps) × 4 categories won't fit free Colab comfortably.** We use about 15–20k steps and show the effect of step count in the sweep.
3. **Describe-accuracy scoring:** free-text defect names are hard to match automatically. The describe agent gets the category's list of possible defect types and must choose one (closed set), *plus* write a free-text description. Accuracy is measured on the closed-set label.
4. **Retrieval hit rate can look falsely high** if we query with the true label. We query with the *agent's own description*, so retrieval is tested on what the system actually knows.
5. **Judge bias:** a model tends to favor its own writing. The judge uses a different, stronger model than the writer, and we measure its agreement with our ~30 hand-scored reports (Cohen's κ / Spearman ρ).
6. **Publicly deployed key** (risk 3): a separate key and caps are essential.

## 6. Decisions needed from you

1. ~~Cloud provider~~ → **Databricks Free Edition** ✅ (decided 2026-12-08)
2. ~~Team split~~ → **confirmed as proposed** ✅
3. ~~Categories~~ → carpet, grid, bottle, screw ✅
4. ~~License~~ → CC BY-NC-SA 4.0 accepted; dataset never uploaded to GitHub ✅
5. ~~Deadline~~ → 10 Dec 2026 ✅
6. **Ben Wilson book:** do you have its table of contents? It's needed for Phase 7, but earlier is better.
