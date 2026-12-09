# Report outline: DefectLens

**For the authors.** This outline gives the structure, the facts and the figures. **You write the prose in your own words**: the course checks originality with Turnitin. Numbers marked ⟨…⟩ are filled in from `results/` once the final runs are evaluated. Figure paths are relative to the repository root.

**Title:** DefectLens: Unsupervised Visual Defect Detection with Agentic Inspection Reports
**Authors:** Shreram Palanisamy, Sankalp Wahane

---

## Abstract (≤ 300 words)

Cover these five points, one or two sentences each:
1. **Problem:** manual visual inspection is slow and inconsistent, and defect examples are rare, so supervised training is impractical.
2. **Approach:**
   - two anomaly detectors (PatchCore, EfficientAD) trained on defect-free images only (MVTec AD; carpet, grid, bottle, screw);
   - a leak-free validation/test split;
   - a multimodal four-agent workflow (describe → retrieve → report → judge) built on Gemini, using RAG over repair guides.
3. **Detection results:** mean test image AUROC ⟨PatchCore⟩ vs. ⟨EfficientAD⟩, AUPRO ⟨…⟩, CPU latency ⟨…⟩.
4. **Agent results:** describe accuracy ⟨…⟩ with the heatmap vs. ⟨…⟩ without; retrieval hit@3 ⟨…⟩; judge–human agreement (weighted κ) ⟨…⟩.
5. **Deployment:** public Gradio demo on Hugging Face Spaces, plus an automated Databricks pipeline with a quality gate and model registry.

## 1. Introduction (10%)

- **Why it matters:** cost of escaped defects; inspector fatigue; defects are rare and varied, so we can't collect labelled examples of every kind.
- **Our framing:** learn "normal" from good images only (anomaly detection), then explain each flagged item in plain language and suggest what to do.
- **Contributions** (bullet list):
  1. A controlled comparison of two state-of-the-art detector families on four categories, with a validation split carved from the test set to avoid leakage.
  2. An agentic inspection workflow: multimodal description, RAG retrieval, a grounded report and an LLM judge.
  3. An evaluation of the agents themselves: accuracy against folder labels, retrieval hit rate, ablations, and judge reliability against human scores.
  4. Production artifacts: a CPU demo, a cloud pipeline with gated registration, CI, monitoring.
- **Headline results** in one sentence each.

## 2. Related work (10%)

Group the papers by approach. For each group, say how our work relates to it.

| Group | Papers to cite | How we relate |
|---|---|---|
| Benchmark | Bergmann et al., MVTec AD (CVPR 2019; IJCV 2021) | our data |
| Memory-bank / embedding methods | PaDiM (Defard et al., 2021); **PatchCore** (Roth et al., CVPR 2022) | we use PatchCore |
| Knowledge distillation | Uninformed Students (Bergmann et al., CVPR 2020); STPM (Wang et al., 2021); **EfficientAD** (Batzner et al., WACV 2024) | we use EfficientAD |
| Reconstruction / generative | autoencoders, DRAEM (Zavrtanik et al., ICCV 2021) | the alternative we didn't use, and why |
| Library | anomalib (Akçay et al., 2022) | our implementation base |
| LLMs for anomaly detection | AnomalyGPT (Gu et al., AAAI 2024); MVTec-AD-based VLM studies | we *combine* a specialist detector with an LLM instead of asking the LLM to detect |
| RAG and LLM-as-judge | Lewis et al. (2020); Zheng et al. (2023) | our retrieval and judge design, and the judge's known biases |

## 3. Data (10%)

Source: [`docs/data_card.md`](data_card.md). Figures: `results/figures/01_data/`.

- What MVTec AD is, its license (CC BY-NC-SA 4.0), our 4 categories and why (2 textures, 2 objects).
- Counts: train 1,073 / val 212 / test 226. Table from data card §4. Figure: `counts.png`.
- **The split:** why a validation set is needed, why it must come from MVTec's test folder, stratified by defect type, seed 42. Figure: `split_per_group.png`. Explain anomalib's `same_as_test` leakage and our override.
- **Preprocessing:** resize to 256 (figure `resize_smallest_defect.png`) and normalization (per model).
- **Augmentation:** none for training, and why. Figure `augmentation_safety.png` shows unsafe augmentations.
- Defect sizes: figure `defect_sizes.png` (why small defects are hard).
- The synthetic repair-guide library (18 guides), clearly labelled synthetic.

## 4. Methods (30%)

### 4.1 System overview
Architecture diagram from [`docs/architecture.md`](architecture.md). Inputs: an RGB image and its product category. Outputs: a score, a decision, a heatmap, and a structured report with a judge score.

### 4.2 PatchCore
- Pretrained WideResNet-50 features from layers 2 and 3, with local neighbourhood aggregation.
- A memory bank of patch features from good images, reduced by greedy coreset subsampling (10%).
- Score = distance to the nearest memory patch.
- **No loss function and no training loop**: explain why that's a strength (fast, stable) and a cost (memory and latency grow with the bank).

### 4.3 EfficientAD
- A small student–teacher pair (PDN networks), plus an autoencoder for logical anomalies.
- **Losses:**
  - hard-feature student–teacher loss;
  - ImageNet (Imagenette) penalty that keeps the student from generalizing;
  - autoencoder and student–autoencoder losses.
- Map normalization from validation quantiles.
- Settings: Adam, batch size 1, no normalization transform, 256 px.
- We cut training from 70k steps to 6k (sweep: 3k vs 6k) and explain the cost of that choice.

### 4.4 Threshold selection and evaluation protocol
- F1-max threshold chosen on **validation only**, then frozen.
- The test split is used once.
- Metrics:
  - image AUROC, pixel AUROC, AUPRO (FPR ≤ 30%);
  - F1, precision and recall at the frozen threshold;
  - latency and model size;
  - bootstrap 95% CIs.

### 4.5 Tuning
- Sweep on screw (the hardest category), validation only:
  - PatchCore backbone × coreset ratio;
  - EfficientAD steps.
- Pick rule: best validation AUROC; within 0.005, prefer the faster model on CPU.

### 4.6 Agent workflow
Diagram in `notebooks/04_agents.ipynb`.
- **Describe:** Gemini 3.5 Flash-Lite, given the photo + heatmap overlay. Output schema is restricted to the category's defect types or "none".
- **Retrieve:** gemini-embedding-001 over 90 section-level chunks. The query is built from the agent's own words; returns the top-3 guides.
- **Report:** a grounded report that must cite the guides it used.
- **Judge:** a different, stronger model (Gemini 3.8 Flash) scores accuracy, completeness and actionability (1–5) as JSON.
- **AgentOps:** structured outputs, retries, caching, token and latency logs, MLflow traces.

### 4.7 Alternatives considered
- PaDiM vs. PatchCore.
- Reconstruction models.
- Asking the LLM to detect directly.
- A vector database vs. a NumPy index.
- The AgentOps service vs. MLflow Tracing.
- Same-model vs. cross-model judge.

## 5. Experiments and results (30%)

Figures: `results/figures/03_evaluate/` and `results/figures/05_agent_eval/`.

1. **Headline table:** per category × model, test image AUROC with CI, pixel AUROC, AUPRO, F1, CPU ms, size. From `results/metrics/test_results.csv`.
2. **ROC / PR curves:** `roc_pr_curves.png`.
3. **Threshold selection:** `threshold_selection.png`. Confusion matrices: `confusion_matrices.png`.
4. **Score distributions** (good vs. defective): `score_distributions.png`.
5. **Per-defect-type detection:** `per_defect_detection.png`. Which defects are hard, and why.
6. **PatchCore vs. EfficientAD:** `model_comparison.png`. The accuracy / latency / size trade-off, and which model the demo uses.
7. **Heatmaps:** `heatmap_gallery.png`.
8. **Tuning and training curves:** `training_and_sweep.png`.
   - EfficientAD on screw: 0.669 → 0.880 validation AUROC from 3k → 6k steps.
   - PatchCore sweep: 0.976 / 0.961 / 0.962.
9. **Failure cases:** `failures_*.png`, with an explanation per case.
10. **Comparison with published numbers:** `paper_comparison.png`. Explain any gap (fewer EfficientAD steps; half-size test split).
11. **Agents:**
    - describe accuracy with vs. without the heatmap: `describe_accuracy.png`;
    - confusions: `describe_confusion.png`;
    - retrieval hit@1/@3: `retrieval_hit_rate.png`;
    - RAG ablation: `e2e_rag_ablation.png`;
    - judge mismatched-report test;
    - judge–human agreement table;
    - tokens and latency per report.
12. **Cloud pipeline run:** Databricks, PatchCore on bottle: test image AUROC 1.000, pixel AUROC 0.986. Screenshots in `media/screenshots/`.

## 6. Conclusion (5%)

- What worked; what we learned (e.g. the value of a leak-free split; heatmaps helping the LLM; judge reliability).
- **Limitations:** a clean lab dataset; few examples per defect type; synthetic guides; fewer EfficientAD steps than the paper.
- **Future work:**
  - more categories;
  - real factory images;
  - a human-in-the-loop review queue;
  - active learning from operator feedback;
  - edge deployment of EfficientAD.

## Writing and formatting (5%)

Use the course template; number figures and tables; cite with one consistent style; keep the abstract ≤ 300 words.

## Supplementary material

Repository link, demo link, video link, the notebooks with outputs, and `docs/mlops_book_map.md`.
