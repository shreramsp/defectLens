# Model card: DefectLens detectors (PatchCore and EfficientAD)

**Owners:** Shreram Palanisamy (detectors, evaluation), Sankalp Wahane (demo, agents) · **Date:** 9 Dec 2026
**Weights:** [huggingface.co/Shreram/defectlens-models](https://huggingface.co/Shreram/defectlens-models) (one package per model and category: `model.ckpt` + `meta.json`)
**Cloud registry:** Databricks Unity Catalog model `workspace.defectlens.patchcore_bottle`, version 1, alias `@champion` (see [`pipelines/databricks/README.md`](../pipelines/databricks/README.md))

## 1. What the models do

| | |
|---|---|
| **Task** | Unsupervised visual anomaly detection: flag a product photo as defective and show where the defect is. |
| **Input** | One RGB photo of a known product category (bottle, carpet, grid or screw), resized to 256 × 256. |
| **Output** | An image anomaly score in [0, 1], a good/defective decision (score ≥ threshold), and a 256 × 256 heatmap with one score per pixel. |
| **Training data** | Only the *good* images of MVTec AD's training folders: bottle 209, carpet 280, grid 264, screw 320. No defect examples are used for training. See [`data_card.md`](data_card.md). |
| **Models** | 8 in total: PatchCore and EfficientAD, one per category. |
| **Library** | anomalib 2.9.0 (PyTorch, Lightning). |

## 2. Model details

| | PatchCore | EfficientAD |
|---|---|---|
| Idea | Store features of normal patches from a pretrained network; a test patch's score is the distance to its nearest stored patch. | A small student network learns to copy a pretrained teacher on normal images; where it fails to copy, something is unusual. An autoencoder adds a global view for "logical" anomalies. |
| Backbone | WideResNet-50-2 (ImageNet), layers 2 and 3 | PDN "small" teacher (distilled from WideResNet-101) |
| Training | One pass over the good images; greedy coreset keeps 10% of patch features | Adam, learning rate 1e-4, weight decay 1e-5, batch size 1, **6,000 steps** (paper: 70,000), Imagenette images as the penalty set |
| Loss | None: no gradient training | Hard-feature student–teacher loss + ImageNet penalty + autoencoder and student–autoencoder losses |
| Size on disk | 268 MB on average (memory bank grows with the training set) | 32 MB |
| Hardware used | Colab T4 GPU | Colab T4 (carpet, screw); Apple M4 GPU (grid, bottle) after the Colab GPU quota ran out. Same code, settings and split. |

**Tuning (on screw, validation split only).**
- PatchCore: WideResNet-50 with a 10% coreset (val AUROC 0.976) beat a 1% coreset (0.961) and ResNet-18 (0.962).
- EfficientAD: 6,000 steps (0.880) beat 3,000 steps (0.669).

## 3. Threshold

The anomalib post-processor normalizes scores so that the F1-maximizing threshold on the **validation split** maps to 0.5. The threshold is then frozen. The held-out test split was scored once, at the end, and never used for any choice.

## 4. Evaluation (held-out test split: 226 images, 170 defective)

| Model | Category | Image AUROC (95% CI) | Pixel AUROC | AUPRO | F1 | Precision | Recall |
|---|---|---|---|---|---|---|---|
| PatchCore | bottle | 1.000 [1.000, 1.000] | 0.986 | 0.949 | 0.984 | 1.000 | 0.969 |
| PatchCore | carpet | 0.983 [0.942, 1.000] | 0.989 | 0.929 | 0.956 | 1.000 | 0.915 |
| PatchCore | grid | 0.997 [0.982, 1.000] | 0.980 | 0.915 | 0.983 | 1.000 | 0.967 |
| PatchCore | screw | 0.961 [0.906, 0.997] | 0.988 | 0.929 | 0.934 | 0.934 | 0.934 |
| **PatchCore** | **mean** | **0.985** | **0.986** | **0.931** | **0.964** | **0.984** | **0.946** |
| EfficientAD | bottle | 1.000 [1.000, 1.000] | 0.978 | 0.925 | 0.984 | 1.000 | 0.969 |
| EfficientAD | carpet | 0.980 [0.946, 1.000] | 0.959 | 0.897 | 0.944 | 1.000 | 0.894 |
| EfficientAD | grid | 1.000 [1.000, 1.000] | 0.924 | 0.868 | 1.000 | 1.000 | 1.000 |
| EfficientAD | screw | 0.880 [0.797, 0.945] | 0.982 | 0.956 | 0.881 | 0.808 | 0.967 |
| **EfficientAD** | **mean** | **0.965** | **0.961** | **0.911** | **0.952** | **0.952** | **0.957** |

Full table with every column: [`results/metrics/test_results.csv`](../results/metrics/test_results.csv). Figures: [`results/figures/03_evaluate/`](../results/figures/03_evaluate/).

**Against published numbers** (full MVTec test folder, image AUROC): our PatchCore mean is 0.986, against the paper's 0.982 (1% coreset) and 0.984 (10% coreset). Every category is within ±0.01. Our EfficientAD matches anomalib's benchmark on bottle, carpet and grid, but scores **0.878 on screw** against anomalib's 0.960, because we trained for 6,000 steps instead of 70,000.

**Latency (median per image).**

| Setting | PatchCore | EfficientAD |
|---|---|---|
| T4 GPU | 44 ms | 52 ms |
| Colab CPU, 1 thread | 2.0–2.7 s | 1.7–2.2 s |
| Apple M4 laptop CPU (demo code path) | 140 ms | 92 ms |

## 5. Known failure modes

1. **Tiny defects.** Most misses cover less than 0.5% of the image (carpet metal contamination, carpet thread, grid glue). After resizing to 256 px they are only a few pixels wide.
2. **Defects that look like normal variation:**
   - contamination on reflective bottle rims;
   - transparent glue on the grid;
   - colour-only carpet defects, which EfficientAD misses more often.
3. **False alarms on good screws in unusual poses:**
   - All false alarms in the test split are screws.
   - Rotation and position vary freely in this category, so an unusual angle looks new to the model.
4. **EfficientAD on screw is under-trained** (see above). Its heatmaps also show a faint border frame caused by zero padding.

Galleries: [`failures_*.png`](../results/figures/03_evaluate/).

## 6. Intended use and limits

- **Intended use:** a course project demonstrating unsupervised inspection on the four MVTec AD categories, with a human making the final decision.
- **Not intended for:**
  - production quality control;
  - categories the models were not trained on: a photo of another product gives a meaningless score;
  - photos taken under very different lighting or camera setups. The demo's Monitoring tab checks for this kind of drift.
- **Clean lab data.** MVTec AD images are centred, well lit and taken by one camera per category. Real factory images would need new training data and a new threshold.
- **Small test split.** It has 21–75 images per category, so the confidence intervals are wide (see the table).

## 7. Licensing and ethics

- **License:** the models are trained on MVTec AD (CC BY-NC-SA 4.0), so the weights are shared for **non-commercial** use under the same terms, crediting MVTec Software GmbH.
- **Personal data:** the images contain no people or personal data.
- **Agent reports:** the repair guides the agents cite are **synthetic**, written for this project, and must not be followed as real procedures.

## 8. How to reproduce

- **Retrain:** `notebooks/02_train.ipynb`, Run All on a Colab GPU. Finished runs are skipped; delete the run folders on Drive to retrain everything.
- **Evaluate:** `notebooks/03_evaluate.ipynb`, which works on a CPU.
- **Infer in Python:**

```python
from PIL import Image
from defectlens.models.infer import Detector
det = Detector("path/to/patchcore/screw")       # a folder from the Hugging Face repo
print(det.predict(Image.open("photo.png")))      # score, threshold, is_anomalous, anomaly_map, latency_ms
```
