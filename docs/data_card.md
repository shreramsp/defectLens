# Data card: MVTec AD subset used by DefectLens

**Owner:** Shreram Palanisamy · **Notebook:** [`notebooks/01_data.ipynb`](../notebooks/01_data.ipynb) · **Code:** [`src/defectlens/data/`](../src/defectlens/data/) · **Split file:** [`data/splits/splits.csv`](../data/splits/splits.csv)

## 1. Source and license

| | |
|---|---|
| Dataset | **MVTec Anomaly Detection (MVTec AD)**, MVTec Software GmbH |
| Paper | Bergmann et al., *MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019; extended in IJCV 2021 |
| Where from | https://www.mvtec.com/company/research/datasets/mvtec-ad (download after filling in MVTec's form) |
| License | **CC BY-NC-SA 4.0**: non-commercial use only, attribution required, derivatives under the same license |
| How we comply | The images are **not** stored in this GitHub repository. Notebooks read the archives from our own Google Drive; the Databricks pipeline reads them from a Unity Catalog volume. Only file *names* (the split list) are committed. The few example images shown in the public demo are credited to MVTec and published under the same license. |

## 2. What the data is

RGB photos (bottle, carpet) or grayscale photos (grid, screw) of industrial products, taken under controlled lighting. Each category has:

- **train/good/**: defect-free images only. Anomaly detectors learn what "normal" looks like from these.
- **test/good/** and **test/\<defect type\>/**: good and defective images. The folder name is the defect type.
- **ground_truth/\<defect type\>/**: a pixel mask for every defective test image (white = defect).

Native resolution: 900×900 (bottle), 1024×1024 (carpet, grid, screw).

## 3. Our subset: 4 of the 15 categories

| Category | Kind | Why it's in the subset |
|---|---|---|
| carpet | texture | repeating woven pattern; defects break the regularity |
| grid | texture (grayscale) | a fine metal mesh; defects are often tiny |
| bottle | object | centered, rotation-symmetric; large and small breakage |
| screw | object (grayscale) | position and rotation vary; the hardest category in published results |

The two textures and two objects cover easy and hard cases for both detector families, at a size that trains within free Colab limits.

## 4. Splits (seed 42)

MVTec's own train folder has only good images, and its test folder is the only place with defects. To tune the decision threshold and hyperparameters **without touching the final test images**, we split MVTec's test folder in half:

- **train** = MVTec train (good only), used to fit the detectors;
- **val** = half of MVTec test, **stratified by (category, defect type)**, used to pick the threshold and the sweep winner;
- **test** = the other half, used **once** for the reported numbers.

| Category | train | val | test |
|---|---:|---:|---:|
| bottle | 209 | 41 | 42 |
| carpet | 280 | 56 | 61 |
| grid | 264 | 37 | 41 |
| screw | 320 | 78 | 82 |
| **total** | **1,073** | **212** | **226** |

Per defect type (val / test): bottle broken_large 10/10, broken_small 11/11, contamination 10/11, good 10/10 · carpet color 9/10, cut 8/9, hole 8/9, metal_contamination 8/9, thread 9/10, good 14/14 · grid bent 6/6, broken 6/6, glue 5/6, metal_contamination 5/6, thread 5/6, good 10/11 · screw manipulated_front 12/12, scratch_head 12/12, scratch_neck 12/13, thread_side 11/12, thread_top 11/12, good 20/21.

**Rules, checked in code (`check_splits`) and in the tests:**
- each image is in exactly one split;
- every defect type appears in both val and test;
- val gets the smaller half when a group has an odd count (floor rule), so test is never smaller;
- the split is rebuilt by the Databricks job and must match `splits.csv` exactly, or the job stops.

**Leakage note:** anomalib's default (`val_split_mode = same_as_test`) copies the test set into validation, which would tune the threshold on test images. We override it with our own split (`SplitMVTecAD` in [`datamodule.py`](../src/defectlens/data/datamodule.py)).

**Comparability note:** our test set is half of MVTec's, so our numbers are not directly comparable with published full-test numbers. Notebook 03 also reports full-test numbers, clearly labelled, only for the sanity check against the papers.

## 5. Preprocessing and augmentation

- **Resize to 256×256** (both detectors). Notebook 01 checks that the smallest defects remain visible at this size.
- **ImageNet normalization** for PatchCore (its backbone was pretrained on ImageNet). **None** for EfficientAD, which normalizes internally.
- **No augmentation for training.** Both methods model the normal appearance. Flips, rotations, color jitter or crops could create images that look like defects (for example a rotated screw or a color shift on carpet) and teach the model that those are normal. Notebook 01 shows examples of these unsafe augmentations.

## 6. Integrity and versioning

- The SHA-256 of each archive is recorded in notebook 01's output and re-checked by the Databricks job.
- The split list is versioned in git (`data/splits/splits.csv`) and verified byte-for-byte by notebook 02 before training.

## 7. Known limitations and biases

- **Small, clean, controlled images.** Real factory images have more variation in lighting, pose and background, so expect lower accuracy in deployment until the model is retrained on local good images.
- **Few examples per defect type** (5–12 per split), so the per-type metrics have wide confidence intervals. Notebook 03 reports bootstrap intervals.
- **Defect types are a closed set.** The describe agent chooses from the known types (or "none"); a new kind of defect would be forced into the closest known type.
- **Some labels are ambiguous.** For example, screw `thread_side` and `thread_top` differ only by location.

## 8. Synthetic repair guides (`data/guides/`)

18 short guides, one per defect type, **written by us for this project and labelled synthetic**. They describe plausible causes and handling steps, but they are **not** real manufacturing procedures. They exist to give the RAG step realistic text to retrieve.
