# Report outline: DefectLens

**For the authors.** This outline gives the structure, the facts and the figures. **You write the prose in your own words**: the course checks originality with Turnitin. The numbers below come from `results/` (final runs, 9 Dec 2026); Figure paths are relative to the repository root.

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
3. **Detection results:** mean held-out test image AUROC 0.985 (PatchCore) vs. 0.965 (EfficientAD); AUPRO 0.931 vs. 0.911; PatchCore reproduces the paper (0.986 vs. 0.982–0.984 on the full test folder); EfficientAD is 8× smaller (32 vs. 268 MB) but under-trained on screw (0.880).
4. **Agent results:** describe accuracy 68% with the heatmap vs. 61% without (screw 66% vs. 44%); retrieval hit@3 90%; the judge lowers its accuracy score for 20/20 mismatched reports; on 15 hand-graded reports the judge is within ±1 point of the team 87–100% of the time but stricter, and κ ≈ 0 because the team's scores sit at the ceiling.
5. **Deployment:** a public Streamlit demo (https://defectlens-demo.streamlit.app/), models on the Hugging Face Hub, and an automated Databricks pipeline with a quality gate and model registry.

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
- We cut training from 70k steps to 6k (sweep on screw: 3k → val AUROC 0.669, 6k → 0.880) and explain the cost of that choice.
- Two of the eight final runs (EfficientAD grid and bottle) were trained on an Apple M4 GPU after the free Colab GPU quota ran out: same code, settings, split and seed. Worth one sentence as an honest note on compute limits.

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

1. **Headline table:** per category × model, test image AUROC with CI, pixel AUROC, AUPRO, F1, CPU ms, size. From `results/metrics/test_results.csv` (also in `docs/model_card.md` §4).
   - Means: PatchCore 0.985 / 0.986 / 0.931 / F1 0.964; EfficientAD 0.965 / 0.961 / 0.911 / F1 0.952.
   - Latency: T4 44 ms vs. 52 ms; Colab 1-thread CPU 2.0–2.7 s vs. 1.7–2.2 s (carpet 5.8 s was a busy-machine outlier; say so).
2. **ROC / PR curves:** `roc_pr_curves.png`.
3. **Threshold selection:** `threshold_selection.png`. Confusion matrices: `confusion_matrices.png`.
4. **Score distributions** (good vs. defective): `score_distributions.png`.
5. **Per-defect-type detection:** `per_defect_detection.png`. Which defects are hard, and why (carpet metal contamination and thread, screw scratch head for EfficientAD).
6. **PatchCore vs. EfficientAD:** `model_comparison.png`. The accuracy / latency / size trade-off, and which model the demo uses.
7. **Heatmaps:** `heatmap_gallery.png`.
8. **Tuning and training curves:** `training_and_sweep.png`.
   - EfficientAD on screw: 0.669 → 0.880 validation AUROC from 3k → 6k steps.
   - PatchCore sweep: 0.976 / 0.961 / 0.962.
9. **Failure cases:** `failures_*.png`, with an explanation per case. Three patterns: tiny defects (< 0.5% of the image), defects that look like normal variation (rim reflections, transparent glue, colour-only), and false alarms only on good screws in unusual poses. Explanations are in notebook 03 §11.
10. **Comparison with published numbers:** `paper_comparison.png`. PatchCore within ±0.01 of the paper on every category; EfficientAD screw 0.878 vs. 0.960 (anomalib) because of 6k vs. 70k steps; half-size test split → wide CIs.
11. **Agents:**
    - describe accuracy with vs. without the heatmap: `describe_accuracy.png`;
    - confusions: `describe_confusion.png`;
    - retrieval hit@1/@3: `retrieval_hit_rate.png`;
    - RAG ablation: `e2e_rag_ablation.png`;
    - judge mismatched-report test: accuracy 4.3 → 2.35 on 20 swapped pairs (drops for 20/20);
    - judge–human agreement on 15 hand-scored reports (`results/agent_eval/judge_agreement.csv`): judge within ±1 point of our scores in 100% / 93% / 87% of reports (accuracy / completeness / actionability); judge stricter by 0.6–0.8 points; weighted κ −0.29 / −0.06 / 0.10 (uninformative: we gave 5/5 accuracy to 13 of 15);
    - discuss the ceiling effect (κ needs spread; with almost all 5s it cannot show agreement) and the finding that **neither the team nor the judge, grading from the photo alone, marked down the 7 of 15 reports whose defect type differs from the folder label** (human accuracy 4.86 vs. 4.88, judge 4.29 vs. 4.25). Fine-grained type names (thread_top vs. thread_side) are hard to verify by eye, which is why describe accuracy is measured against the labels and the judge serves as a sanity check, not ground truth;
    - RAG ablation: same defect-type correctness (72%, set by the describe step), but correct guide cited 72% vs. 0%, 4.05 vs. 2.9 actions, judge actionability 4.0 vs. 3.7 (accuracy 4.22 vs. 4.30: discuss);
    - false alarms: the describe agent answered "none" for 3 of 4 detector false alarms;
    - tokens and latency per report: ~6,500 tokens, ~11 s API time (judge ~9 s).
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
