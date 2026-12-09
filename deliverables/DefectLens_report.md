# DefectLens: Unsupervised Visual Defect Detection with Agentic Inspection Reports

**Shreram Palanisamy · Sankalp Wahane**

Code: https://github.com/shreramsp/defectLens · Live demo: https://defectlens-demo.streamlit.app/ · Video: https://youtu.be/9qgrB7kG2-U

---

## Abstract

Visual inspection of manufactured parts is still largely manual and slow, and defects are too rare and varied to collect labelled examples of every type for a supervised classifier. DefectLens treats inspection as anomaly detection: a detector learns what a good product looks like from defect-free photos only, flags anything that deviates and marks where the deviation is. We train and compare two state-of-the-art detectors, PatchCore and EfficientAD, with anomalib on four MVTec AD categories (carpet, grid, bottle, screw), tuning thresholds and hyperparameters on a validation split carved out of the test folder, never on the reported test images. On the held-out test split, PatchCore reaches a mean image AUROC of 0.985 and AUPRO of 0.931, against 0.965 and 0.911 for EfficientAD; PatchCore reproduces the published results (0.986 vs. 0.982–0.984), while EfficientAD is eight times smaller (32 vs. 268 MB) but under-trained on screw. Each flagged item then passes through a multimodal four-agent workflow built on Gemini: a describe agent reads the photo and the heatmap, a retrieve agent searches a library of 18 repair guides (RAG), a report agent writes a grounded inspection report and a separate judge model scores it. Giving the heatmap to the describe agent raises defect-type accuracy from 61% to 68% (screw: 44% to 66%), retrieval finds the right guide in the top three 90% of the time, and RAG raises the share of reports citing the correct guide from 0% to 72%. The judge lowers its accuracy score for 20 of 20 deliberately mismatched reports and stays within one point of our own grades on 87–100% of 15 hand-scored reports. The system runs as a public CPU web demo, with models on the Hugging Face Hub and a Databricks pipeline that retrains, evaluates and registers a model behind a quality gate.

---

## 1. Introduction

A part that leaves a factory with a crack, a scratch or a contaminated surface costs far more than the part itself: it can be returned, cause a field failure or damage the trust of a customer. Most plants still catch these defects by eye. Human inspectors tire over a shift, disagree with each other on borderline cases, and are hard to scale when production speeds up. Automating the task with a standard image classifier runs into a data problem: defects are rare, each product has many defect types, and new types appear that no training set anticipated. Collecting and labelling enough defective examples for every type is slow and never complete.

We therefore frame inspection as **unsupervised anomaly detection**. A detector sees only photos of good products during training and learns their normal appearance. At inspection time it scores how far a new photo is from that normal appearance and produces a heatmap of where it differs. A score alone, however, is not what an operator needs. They need to know what the defect is, how serious it is and what to do about it. DefectLens adds a second stage for this: a chain of language-model agents that describes the defect, retrieves the matching handling procedure from a guide library and writes an inspection report, which a separate judge model scores.

Our contributions are:

1. **A controlled comparison of two detector families**, PatchCore (memory bank of pretrained features) and EfficientAD (student–teacher distillation), on two texture and two object categories, with a leak-free validation split, a validation-only threshold, bootstrap confidence intervals and a sanity check against published numbers.
2. **An agentic inspection workflow** that is multimodal (photo plus heatmap), multi-step (describe → retrieve → report → judge) and grounded in retrieved documents.
3. **An evaluation of the agents themselves**: defect-type accuracy against the dataset labels, retrieval hit rate, two ablations (heatmap and RAG), a stress test of the judge and a comparison of the judge with human grades.
4. **Production artifacts**: a public CPU demo with a model switch, a metrics page and drift monitoring; a model registry on the Hugging Face Hub; a Databricks job that retrains, evaluates and registers a model behind a quality gate; experiment tracking in MLflow and TensorBoard; and tests run by GitHub Actions on every push.

In short, PatchCore detects defects nearly perfectly on three of the four categories and matches its paper; EfficientAD is competitive and much lighter but needs more training than our free GPU budget allowed. The heatmap measurably helps the language model name the defect, and retrieval is what makes reports cite the right procedure. The LLM judge catches gross errors but not fine-grained ones, which is why we treat it as a sanity check rather than ground truth.

## 2. Related Work

**Benchmark.** MVTec AD [1, 2] is the standard benchmark for industrial anomaly detection: fifteen categories of textures and objects, defect-free training images and a test set with pixel-accurate defect masks. Bergmann et al. also introduced the per-region overlap (PRO) metric, which we report as AUPRO. We use four of its categories.

**Embedding and memory-bank methods.** These methods take features from a network pretrained on ImageNet and model their distribution on good images. PaDiM [3] fits a Gaussian per patch position; PatchCore [4] instead stores patch features in a memory bank, reduces it with greedy coreset subsampling and scores a test patch by the distance to its nearest neighbour. PatchCore is among the strongest methods on MVTec AD and needs no gradient training, which made it our first detector. We preferred it to PaDiM because it does not assume aligned images and scales better with image size.

**Knowledge distillation.** Uninformed Students [5] and STPM [6] train a student network to mimic a pretrained teacher on good images; the student fails to mimic the teacher on anomalous regions, and that failure becomes the anomaly map. EfficientAD [7] makes this approach fast with a small patch description network, adds a penalty that stops the student from imitating the teacher outside the normal data, and adds an autoencoder to catch logical anomalies. We chose it as our second detector because it represents a different family and is designed for low latency.

**Reconstruction and generative methods.** Autoencoders and DRAEM [8] learn to reconstruct normal images, or are trained on synthetic defects, and flag regions that reconstruct poorly. We did not use them: plain autoencoders trail the two methods above on MVTec AD, and DRAEM's synthetic-defect training adds a design choice (the anomaly generator) that we could not tune well within our compute budget.

**Library.** anomalib [9] provides tested implementations of both detectors, data modules for MVTec AD and standard metrics. Using it let us spend our effort on the experimental protocol, the agents and deployment rather than on re-implementing published algorithms.

**Language models for anomaly detection.** AnomalyGPT [10] and related studies ask large vision–language models to detect and describe industrial anomalies directly. Those models describe images fluently but localize small defects less reliably than specialist detectors. We take the opposite division of labour: a specialist detector decides and localizes, and the language model only explains, with the detector's heatmap as an extra input.

**Retrieval and LLM-as-judge.** Retrieval-augmented generation [11] grounds a generator in retrieved documents, which we use so that reports quote a procedure rather than invent one. Using a strong LLM to grade the output of another [12] is now common, but judges have known biases (for example towards their own outputs and towards confident text). We therefore use a different, stronger model as the judge and check it with a mismatch test and with human grades.

## 3. Data

**Dataset.** MVTec AD [1, 2] contains high-resolution colour and greyscale photos of industrial products taken under controlled lighting. It is released under CC BY-NC-SA 4.0, which allows non-commercial use with attribution; we do not redistribute the images. We selected four categories to cover both kinds of inspection problem: two textures, **carpet** and **grid**, where defects interrupt a repeating pattern, and two objects, **bottle** and **screw**, where defects change the shape or surface of a single item. Screw is one of the hardest MVTec categories because the screw appears at arbitrary positions and orientations.

**Splits.** MVTec's training folder contains only good images and its test folder is the only source of defects. A threshold or hyperparameter chosen on the test images would make the reported numbers optimistic, and anomalib's default configuration does exactly that: it uses the test set as the validation set (`val_split_mode = same_as_test`). We overrode this. The test folder of each category was split in half, stratified by (category, defect type) with seed 42, into a **validation** split used for thresholds and the tuning sweep, and a **test** split used once for the final numbers. Every defect type appears in both halves, no image appears in two splits, and these rules are checked in code and in unit tests. The split files are committed, and the cloud pipeline rebuilds the split and refuses to run if it differs.

*Table 1. Images per split (train = good only).*

| Category | Type | Train | Val | Test |
|---|---|---:|---:|---:|
| bottle | object | 209 | 41 | 42 |
| carpet | texture | 280 | 56 | 61 |
| grid | texture | 264 | 37 | 41 |
| screw | object | 320 | 78 | 82 |
| **Total** | | **1,073** | **212** | **226** |

![Figure 2](../results/figures/01_data/split_per_group.png)

*Figure 2. Validation and test counts per defect type after the stratified 50/50 split.*

**Preprocessing.** Images are resized to 256 × 256 pixels. We checked that the smallest annotated defects remain visible at that size (`results/figures/01_data/resize_smallest_defect.png`). PatchCore receives ImageNet normalization because its backbone was pretrained with it; EfficientAD receives none, as its implementation normalizes internally.

**Augmentation.** We used no augmentation for training. An anomaly detector learns the exact appearance of normal products, so any augmentation that creates or hides a defect teaches it the wrong notion of normal. Figure 3 sorts common augmentations by this risk: a small brightness change is safe; flips and rotations depend on the product (a rotated grid is still a grid, but a rotated object may be a pose never seen in production); and hue shifts, random erasing, elastic warping and blur are unsafe, because they imitate the *color*, *hole* and *bent* defect types or hide scratches. Neither method needs augmentation to work: PatchCore has no gradient training, and EfficientAD's training images already cover the normal variation of each product.

![Figure 3](../results/figures/01_data/augmentation_safety.png)

*Figure 3. Common augmentations applied to good carpet and grid images, labelled safe, product-dependent or unsafe.*

**Defect sizes.** Many defects are small: every screw defect type and most grid defect types have a median area below 1% of the image, and the smallest are about 0.25% (Figure 4). This explains most of the misses in Section 5.

![Figure 4](../results/figures/01_data/defect_sizes.png)

*Figure 4. Defect area as a percentage of the image, per defect type (log scale).*

**Repair-guide library.** For the retrieval agent we wrote 18 short guides, one per defect type, each with five sections (what it looks like, likely causes, severity, handling and repair steps, and quick inspection checks). They are **synthetic**, written for this project and labelled as such; they are not real factory procedures.

## 4. Methods

### 4.1 System overview

The input is an RGB photo and its product category. The output is an anomaly score, a pass/fail decision, a heatmap and, for flagged items, a structured inspection report with a judge score (Figure 1).

![Figure 1](report_figures/system_overview.png)

*Figure 1. The five stages of DefectLens and the tools behind each.*

### 4.2 PatchCore

PatchCore [4] extracts features from layers 2 and 3 of a WideResNet-50 pretrained on ImageNet, aggregates each patch with its 3 × 3 neighbourhood, and stores the patch features of all training images in a memory bank. Greedy coreset subsampling keeps 10% of the bank while preserving its coverage of feature space. The anomaly score of a test patch is its distance to the nearest memory patch, re-weighted using the neighbours of that patch (9 neighbours); the image score is the maximum over patches, and the patch scores, upsampled, form the heatmap.

PatchCore has **no loss function and no training loop**: "training" is one forward pass over the good images followed by subsampling. This makes it fast to fit and stable, with no learning rate or number of epochs to tune. The cost is that memory and inference time grow with the size of the memory bank.

### 4.3 EfficientAD

EfficientAD [7] uses a small convolutional patch description network as the teacher, pretrained by distillation from a larger ImageNet network, plus a student of the same architecture and an autoencoder. Its training objective combines three terms:

- a **hard-feature student–teacher loss**: the squared difference between student and teacher features, averaged only over the hardest 0.1% of positions, so the student concentrates on what it has not yet learned;
- an **ImageNet penalty**: on images from Imagenette (a small ImageNet subset), the student's outputs are pushed towards zero, which prevents it from imitating the teacher on non-normal content and keeps it from generalizing to anomalies;
- an **autoencoder loss** and a **student–autoencoder loss**, which let the model detect logical anomalies (for example, a missing or misplaced part) that local features alone cannot.

The local (student–teacher) and global (student–autoencoder) maps are normalized with quantiles computed on the good validation images and averaged. We used the small model, Adam with learning rate 10⁻⁴ and weight decay 10⁻⁵ (dropped 10× after 95% of the steps), batch size 1 and 256-pixel images, as required by the anomalib implementation. The paper trains for 70,000 steps; we trained for 6,000, the most the free Colab GPU allowed for four categories, and Section 5 shows the cost of that choice on screw. When the Colab GPU quota ran out, the final EfficientAD runs for grid and bottle were trained on an Apple M4 GPU with the same code, settings, split and seed.

### 4.4 Threshold selection and evaluation protocol

For each model and category the decision threshold is the one that maximizes F1 on the **validation** split. It is then frozen, and anomalib normalizes scores so that this threshold maps to 0.5. The test split is scored once. We report:

- **image AUROC** (detection, threshold-free), with a 95% bootstrap confidence interval;
- **pixel AUROC** and **AUPRO** up to a false-positive rate of 30% (localization; AUPRO weights every defect region equally, so small defects count as much as large ones);
- **F1, precision and recall** at the frozen threshold;
- **latency** per image on GPU and CPU, and **model size**.

### 4.5 Tuning

The sweep ran on screw, the hardest category, and was scored on validation only. For PatchCore we varied the backbone and the coreset ratio; for EfficientAD, the number of training steps. The rule was: highest validation image AUROC, and within 0.005 of the best, prefer the faster model on CPU.

*Table 2. Tuning sweep on screw (validation image AUROC).*

| Run | Model | Setting | Val AUROC | Fit time |
|---|---|---|---:|---:|
| A | PatchCore | WideResNet-50, 10% coreset | **0.976** | 3.2 min |
| B | PatchCore | WideResNet-50, 1% coreset | 0.961 | 0.6 min |
| C | PatchCore | ResNet-18, 10% coreset | 0.962 | 3.1 min |
| D | EfficientAD-S | 3,000 steps | 0.669 | 14.0 min |
| E | EfficientAD-S | 6,000 steps | **0.880** | 26.5 min |

Runs A and E were selected for all four categories. All runs were logged to MLflow (parameters, metrics, timing, artifacts) and TensorBoard (training losses).

### 4.6 Agent workflow

Flagged items pass through four agents, all called through the Gemini API with structured JSON outputs:

1. **Describe** (Gemini 3.5 Flash-Lite) receives the photo and the heatmap overlay and returns the defect type, location, size, severity, a short visual description and a confidence. The output schema restricts the defect type to the category's known types or "none", which prevents invented labels.
2. **Retrieve** embeds a query built from the describe agent's own words (gemini-embedding-001) and searches 90 section-level chunks from the 18 guides by cosine similarity, restricted to the product's category, returning the top three guides.
3. **Report** (Gemini 3.5 Flash-Lite) writes the inspection report: decision, disposition, defect, probable causes and recommended actions. It must cite the guides it used.
4. **Judge** (Gemini 3.8 Flash, a different and stronger model) scores the report from 1 to 5 on accuracy, completeness and actionability, given the photo and heatmap, and returns JSON.

For AgentOps, every call has retries with backoff, responses are cached by input hash (so re-running an evaluation costs nothing), token counts and latency are logged per call, and each inspection is traced step by step in MLflow Tracing.

### 4.7 Alternatives considered

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Memory-bank detector | PatchCore | PaDiM | stronger on MVTec AD; no alignment assumption |
| Second detector | EfficientAD | DRAEM, autoencoders | different family, low latency; no synthetic-defect design |
| Who detects | specialist detector | LLM detects directly | LLMs localize small defects poorly; detector gives calibrated scores |
| Vector index | NumPy cosine search | vector database | 90 chunks fit in memory; nothing to host |
| Tracing | MLflow Tracing | AgentOps service | already used for experiments; no extra account |
| Judge | different, stronger model | same model as the writer | reduces self-preference bias |
| Demo host | Streamlit Community Cloud | Hugging Face Spaces | free CPU Gradio hosting required a paid plan |

### 4.8 Deployment and MLOps

The demo runs on Streamlit Community Cloud on CPU and loads the trained models from the Hugging Face Hub, which serves as our model registry. Users choose an example or upload a photo, select PatchCore or EfficientAD and see the score, heatmap, report and judge scores; a Metrics page shows the evaluation figures and a Monitoring page logs each request and compares its brightness, contrast and sharpness with the training images (Kolmogorov–Smirnov test) to detect drift. The production pipeline runs on Databricks Free Edition as a three-task job: prepare data (checksum, extraction, split check, image validation), train and evaluate (PatchCore on bottle, logged to MLflow) and register (the model is registered in Unity Catalog and given the `@champion` alias only if it passes a quality gate, then loaded back and smoke-tested). A map from the practices of *Machine Learning Engineering in Action* [13] to our artifacts is in `docs/mlops_book_map.md`.

## 5. Experiments and Results

### 5.1 Detection on the held-out test split

*Table 3. Test results per category (images at 256 px; latency on a T4 GPU).*

| Model | Category | Image AUROC (95% CI) | Pixel AUROC | AUPRO | F1 | GPU ms | Size |
|---|---|---|---:|---:|---:|---:|---:|
| PatchCore | bottle | 1.000 [1.000, 1.000] | 0.986 | 0.949 | 0.984 | 39 | 231 MB |
| PatchCore | carpet | 0.983 [0.942, 1.000] | 0.989 | 0.929 | 0.956 | 43 | 276 MB |
| PatchCore | grid | 0.997 [0.982, 1.000] | 0.980 | 0.915 | 0.983 | 42 | 266 MB |
| PatchCore | screw | 0.961 [0.906, 0.997] | 0.988 | 0.929 | 0.934 | 52 | 301 MB |
| **PatchCore** | **mean** | **0.985** | **0.986** | **0.931** | **0.964** | **44** | **268 MB** |
| EfficientAD | bottle | 1.000 [1.000, 1.000] | 0.978 | 0.925 | 0.984 | – | 32 MB |
| EfficientAD | carpet | 0.980 [0.946, 1.000] | 0.959 | 0.897 | 0.944 | 51 | 32 MB |
| EfficientAD | grid | 1.000 [1.000, 1.000] | 0.924 | 0.868 | 1.000 | – | 32 MB |
| EfficientAD | screw | 0.880 [0.797, 0.945] | 0.982 | 0.956 | 0.881 | 53 | 32 MB |
| **EfficientAD** | **mean** | **0.965** | **0.961** | **0.911** | **0.952** | **52** | **32 MB** |

GPU latency is missing for the two EfficientAD runs trained on the Mac. On the free Colab CPU (two cores), all models were re-timed on the same machine: PatchCore took 2.0–2.7 s per image and EfficientAD 1.7–2.2 s (one EfficientAD carpet timing of 5.8 s coincided with a download on the same machine and is an outlier).

PatchCore detects as well as or better than EfficientAD on every category except grid, where both are near perfect, and the gap is largest on screw. For localization the picture is more mixed: EfficientAD has the higher AUPRO on screw (0.956 vs. 0.929), but lower pixel AUROC and AUPRO elsewhere. Because the test split holds only 41–82 images per category, the confidence intervals are wide, and the carpet and grid differences between the two models are within them. EfficientAD's advantage is size: it is eight times smaller and slightly faster on CPU, which would matter for edge deployment. The demo uses PatchCore by default and keeps EfficientAD as a switch.

![Figure 5](../results/figures/03_evaluate/roc_pr_curves.png)

*Figure 5. ROC and precision–recall curves on the test split.*

![Figure 6](../results/figures/03_evaluate/confusion_matrices.png)

*Figure 6. Confusion matrices at the threshold chosen on validation.*

The score distributions (Figure 7) show how well the threshold chosen on validation separates the test images. PatchCore separates good from defective images cleanly except on screw. EfficientAD separates them with smaller margins: good bottle and carpet images score just below the threshold, and on screw the two distributions overlap clearly.

![Figure 7](../results/figures/03_evaluate/score_distributions.png)

*Figure 7. Anomaly scores of good and defective test images; the dashed line is the frozen threshold.*

### 5.2 Which defects are hard

Detection rates per defect type (Figure 8) are 100% for most types. The exceptions are carpet metal contamination (78% PatchCore, 89% EfficientAD) and thread (80% both), grid glue for PatchCore (83%), and the screw thread and scratch types. The hard types share two properties: they are tiny (the median carpet metal contamination covers 0.39% of the image, screw thread side 0.24%) or they look like normal variation of the product.

![Figure 8](../results/figures/03_evaluate/per_defect_detection.png)

*Figure 8. Detection rate per defect type on the test split.*

![Figure 9](report_figures/heatmap_examples.png)

*Figure 9. Heatmaps of both detectors on one test defect per category; the ground truth is outlined in green on the photo and white on the heatmaps. EfficientAD scores the carpet colour stain (0.48) and the screw neck scratch (0.49) just below the 0.5 threshold.*

### 5.3 Failure cases

We inspected every test error (Figures 10 and 11). Three patterns explain them:

1. **Tiny defects.** Most misses are defects covering less than 0.5% of the image, such as a 0.16% metal fleck on carpet or a 0.19% loose thread. At 256 pixels such a defect occupies a few feature-map cells, and the score stays just below the threshold (0.26–0.49).
2. **Defects that resemble normal variation.** A contamination spot near the bottle rim's reflection, transparent glue on the grid and a colour-only stain on carpet (for EfficientAD) change little in the feature space the models learned.
3. **False alarms only on good screws.** All ten false alarms (four PatchCore, six EfficientAD) are good screws, lying at angles or positions that are rare in the training set. The model has seen too few such poses to consider them normal.

![Figure 10](../results/figures/03_evaluate/failures_patchcore_missed.png)

*Figure 10. PatchCore's worst misses on the test split.*

![Figure 11](../results/figures/03_evaluate/failures_efficientad_false_alarm.png)

*Figure 11. EfficientAD's false alarms: all on good screws in unusual poses.*

### 5.4 Tuning and training curves

On screw, doubling EfficientAD training from 3,000 to 6,000 steps raised validation AUROC from 0.669 to 0.880, and the training loss was still decreasing at 6,000 steps (Figure 12). The paper's 70,000 steps would very likely close most of the remaining gap; we could not afford them on the free GPU. For PatchCore, reducing the coreset from 10% to 1% made fitting five times faster but cost 0.015 AUROC, and the lighter ResNet-18 backbone cost 0.014, so the default configuration (run A) was kept.

![Figure 12](../results/figures/03_evaluate/training_and_sweep.png)

*Figure 12. EfficientAD training losses and the tuning sweep on screw.*

### 5.5 Comparison with published results

To compare with the literature we also scored the full MVTec test folder for each category, clearly labelled as a sanity check since half of it is our validation data. PatchCore's mean image AUROC is 0.986 against 0.982–0.984 in the paper [4], and it is within about 0.01 of the paper on every category. EfficientAD matches anomalib's published numbers on bottle, carpet and grid, but reaches 0.878 on screw against 0.960, which we attribute to training for 6,000 instead of 70,000 steps.

![Figure 13](../results/figures/03_evaluate/paper_comparison.png)

*Figure 13. Our image AUROC on the full test folder (solid) against the PatchCore paper and anomalib benchmarks (hatched).*

### 5.6 Agents

All agent experiments use the 170 defective test images and PatchCore heatmaps.

*Table 4. Agent evaluation results.*

| Experiment | Result |
|---|---|
| Describe accuracy, photo + heatmap | **68%** (bottle 66%, carpet 66%, grid 80%, screw 66%) |
| Describe accuracy, photo only | 61% (screw 44%) |
| Retrieval hit@1 / hit@3 | 72% / **90%** |
| Detector false alarms the describe agent called "none" | 3 of 4 |
| Judge accuracy, matched vs. mismatched reports (20 pairs) | 4.30 vs. **2.35** (lower for 20 of 20) |
| Report cites the correct guide, with vs. without RAG (60 reports) | **72%** vs. 0% |
| Recommended actions per report, with vs. without RAG | 4.05 vs. 2.90 |
| Judge actionability, with vs. without RAG | 4.00 vs. 3.70 |
| Tokens and API time per report | ≈ 6,500 tokens, ≈ 11 s (judge ≈ 9 s) |

**Heatmap ablation.** Giving the describe agent the heatmap as well as the photo raises defect-type accuracy from 61% to 68%. Almost all of the gain comes from screw (44% to 66%), where the defect is tiny and its position on the screw (tip, thread, head) determines its type; for textures the defect is usually visible without help. The most frequent errors are between visually similar types (carpet cut read as thread, bottle broken_small as broken_large, screw thread_top as thread_side) and answers of "none" for the smallest screw and bottle defects.

![Figure 14](../results/figures/05_agent_eval/describe_accuracy.png)

*Figure 14. Describe accuracy per category with and without the heatmap.*

**Retrieval.** The correct guide is ranked first 72% of the time and appears in the top three 90% of the time. Restricting the search to the product's category changed hit@3 by less than one point, which suggests the embeddings already separate categories well.

**RAG ablation.** With and without retrieval, the report names the correct defect type equally often (72%), because that is decided by the describe step. Retrieval changes what the report recommends: 72% of reports cite the correct guide with RAG and none without it, reports contain more concrete actions, and the judge rates them more actionable. The judge's accuracy score was slightly *higher* without RAG (4.30 vs. 4.22). We think this is because ungrounded reports are vaguer, and vague statements are harder to mark wrong from a photo.

![Figure 15](../results/figures/05_agent_eval/e2e_rag_ablation.png)

*Figure 15. End-to-end reports with and without retrieval.*

**Judge reliability.** The mismatch test pairs each report with the photo of a different defect. The judge's accuracy score drops from 4.30 to 2.35 and is lower for all 20 pairs, so it notices gross errors. To compare it with humans, we graded 15 reports blind to the judge's scores. The judge was within one point of our grade for 100% (accuracy), 93% (completeness) and 87% (actionability) of reports, but was stricter, by 0.6–0.8 points on average. Weighted Cohen's κ was −0.29, −0.06 and 0.10. These low values reflect a ceiling effect rather than disagreement: we gave 13 of the 15 reports 5/5 for accuracy, and κ cannot measure agreement when one rater's scores barely vary [14]. A more important finding is that 7 of the 15 reports named a defect type different from the dataset label (for example thread_side instead of thread_top), and **neither we nor the judge marked them down** (human accuracy 4.86 vs. 4.88, judge 4.29 vs. 4.25). Fine-grained type names are hard to verify from a photo, by a person or a model. For this reason we measure describe accuracy against the dataset labels and use the judge only as a sanity check, not as ground truth.

### 5.7 Cloud pipeline

The Databricks job ran end to end on serverless CPU. Its first run failed in the training step because the serverless image shipped an older protobuf than TensorBoard required; we upgraded that one library in the install step and used Databricks' repair run to re-run only the failed steps. PatchCore on bottle reached a validation image AUROC of 1.000 and a test image AUROC of 1.000, pixel AUROC 0.986, AUPRO 0.947 and F1 0.984, matching the Colab run, with a 3.6-minute fit and 486 ms per image on CPU. The quality gate passed, the model was registered as version 1 of `workspace.defectlens.patchcore_bottle` with the `@champion` alias, and the smoke test classified three defective bottles and one good bottle correctly.

![Figure 16](../media/screenshots/databricks_job_graph_success.png)

*Figure 16. The three-task Databricks job after the repair run.*

### 5.8 Demonstration

![Figure 17](../media/screenshots/demo_1_defect_found.png)

*Figure 17. The live demo flags a screw with a deformed tip (PatchCore score 0.685 against a threshold of 0.5); the judge scores the report 4/5 on all three criteria.*

## 6. Conclusion

DefectLens shows that a detector trained only on good images can find and localize most industrial defects, and that language-model agents can turn its output into a useful inspection report. PatchCore was the stronger detector, reaching a mean test image AUROC of 0.985 and reproducing its paper; EfficientAD came close on three categories at an eighth of the size but needed more training on screw than we could give it. On the agent side, giving the model the detector's heatmap improved its defect identification most where defects are small, retrieval was what made reports cite the right procedure, and the LLM judge proved useful for catching gross errors but not fine-grained ones.

We learned three practical lessons. First, the evaluation protocol matters as much as the model: the library's default would have tuned the threshold on the test images, and only a separate validation split makes the reported numbers trustworthy. Second, a specialist model and a language model work best when each does what it is good at: the detector decides and localizes, the language model explains. Third, automatic grading needs its own validation; our judge agreed with us mostly because both of us missed the same subtle errors.

**Limitations.** MVTec AD is a clean laboratory dataset with controlled lighting and positioning; real production lines are noisier. Our test split has only a few images per defect type, so the confidence intervals are wide. The repair guides are synthetic, EfficientAD was trained for less than a tenth of the paper's steps, and the human evaluation covers only 15 reports graded by the two authors.

**Future work.** We would add more categories and real factory images, train EfficientAD to convergence and deploy it on an edge device, add a review queue in which operators confirm or correct flagged items, and use that feedback for active learning of both the detector threshold and the describe agent. A larger human evaluation with independent graders and a spread of report quality would give a proper measure of judge agreement.

## References

[1] P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection." *CVPR*, 2019.

[2] P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. "The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection." *International Journal of Computer Vision*, 129(4), 2021.

[3] T. Defard, A. Setkov, A. Loesch, R. Audigier. "PaDiM: A Patch Distribution Modeling Framework for Anomaly Detection and Localization." *ICPR Workshops*, 2021.

[4] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. "Towards Total Recall in Industrial Anomaly Detection." *CVPR*, 2022.

[5] P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. "Uninformed Students: Student–Teacher Anomaly Detection with Discriminative Latent Embeddings." *CVPR*, 2020.

[6] G. Wang, S. Han, E. Ding, D. Huang. "Student-Teacher Feature Pyramid Matching for Anomaly Detection." *BMVC*, 2021.

[7] K. Batzner, L. Heckler, R. König. "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies." *WACV*, 2024.

[8] V. Zavrtanik, M. Kristan, D. Skočaj. "DRAEM — A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection." *ICCV*, 2021.

[9] S. Akçay, D. Ameln, A. Vaidya, B. Lakshmanan, N. Ahuja, U. Genc. "Anomalib: A Deep Learning Library for Anomaly Detection." *ICIP*, 2022.

[10] Z. Gu, B. Zhu, G. Zhu, Y. Chen, M. Tang, J. Wang. "AnomalyGPT: Detecting Industrial Anomalies Using Large Vision-Language Models." *AAAI*, 2024.

[11] P. Lewis et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." *NeurIPS*, 2020.

[12] L. Zheng et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." *NeurIPS Datasets and Benchmarks*, 2023.

[13] B. Wilson. *Machine Learning Engineering in Action*. Manning, 2022.

[14] A. R. Feinstein, D. V. Cicchetti. "High Agreement but Low Kappa: I. The Problems of Two Paradoxes." *Journal of Clinical Epidemiology*, 43(6), 1990.

## Supplementary material

- Repository with code, notebooks (with outputs), results and documentation: https://github.com/shreramsp/defectLens
- Live demo: https://defectlens-demo.streamlit.app/
- Presentation video: https://youtu.be/9qgrB7kG2-U · slides: `deliverables/DefectLens_slides.pptx`
- Trained models: https://huggingface.co/Shreram/defectlens-models
- Data card, model card and MLOps practice map: `docs/data_card.md`, `docs/model_card.md`, `docs/mlops_book_map.md`
- Team contributions: README §8
