# DefectLens production pipeline on Databricks

**Owner:** Shreram Palanisamy · **Platform:** Databricks Free Edition (serverless CPU, managed MLflow, Unity Catalog)

## What it does

A three-task Databricks **Job**, defined as code in [`databricks.yml`](databricks.yml):

```mermaid
flowchart LR
    V[("UC volume<br/>raw/&lt;category&gt;.tar.xz")] --> T1
    T1["1 · prepare_data<br/>extract · checksum ·<br/>rebuild split = GitHub copy ·<br/>validate images and masks"] --> T2
    T2["2 · train_evaluate<br/>PatchCore on CPU ·<br/>threshold on val · test once ·<br/>MLflow + TensorBoard"] --> T3
    T3["3 · register<br/>quality gate · UC registry ·<br/>champion / challenger ·<br/>smoke test from registry"]
    T2 -.-> M[("MLflow experiment<br/>/Shared/defectlens-cloud")]
    T3 -.-> R[("Unity Catalog model<br/>workspace.defectlens.patchcore_&lt;category&gt;")]
```

| Task | Notebook | Outputs |
|---|---|---|
| prepare_data | [`01_prepare_data.py`](01_prepare_data.py) | extracted images and `splits/<category>.csv` in the volume |
| train_evaluate | [`02_train_evaluate.py`](02_train_evaluate.py) | MLflow run (params, val/test metrics, timing, latency, `summary.json`), model package and TensorBoard logs in the volume |
| register | [`03_register.py`](03_register.py) | a new registered model version with tags, description and an alias; prediction table from the registry smoke test |

The tasks install the same `defectlens` package from GitHub that the Colab notebooks use, so the cloud run and the notebooks share one code path.

**Why only PatchCore on one category:** PatchCore has no training loop (it memorizes features of good images), so it trains in minutes on free serverless CPU. EfficientAD needs thousands of GPU steps, which the Free Edition doesn't offer. The full 2-model × 4-category training runs on the Colab GPU; the cloud pipeline shows the same lifecycle (data checks → training → evaluation → gated registration) as a scheduled, repeatable job.

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `catalog` / `schema` | `workspace` / `defectlens` | Unity Catalog location for the volume and the model |
| `category` | `bottle` | the MVTec category to train |
| `backbone`, `coreset_sampling_ratio` (task 2) | `wide_resnet50_2`, `0.01` | PatchCore settings |
| `min_image_auroc`, `min_pixel_auroc` (task 3) | `0.90`, `0.90` | quality-gate minimums on the test split |

## Running it

**One-time setup:**
1. Upload `bottle.tar.xz` to the volume `workspace.defectlens.data` under `raw/`. Task 1 creates the schema and volume, so run it once first, or create them in Catalog Explorer.
2. Add this repository as a **Git folder** (Workspace → Create → Git folder → `https://github.com/shreramsp/defectLens`).

**Then either:**
- **Jobs UI:** create a job with three notebook tasks pointing at the notebooks in the Git folder, chained in order, on serverless compute; or
- **CLI:** run `databricks bundle deploy` and then `databricks bundle run defectlens_pipeline` from this folder.

**Cost:** the Free Edition has no billing; it uses fixed daily compute quotas instead. A run takes roughly 15–25 minutes, most of it installing PyTorch and extracting features on CPU.

## Local test

[`scripts/simulate_databricks.py`](../../scripts/simulate_databricks.py) runs the three notebooks on a laptop. It uses stand-ins for `dbutils` and `spark`, and a local MLflow registry in place of Unity Catalog. On the real bottle archive, the local run took about 2 minutes:
- the checksum and split checks passed;
- test image AUROC 1.000, pixel AUROC 0.986, AUPRO 0.947;
- version 1 was registered as `@champion`, and the smoke test passed.

It isn't part of CI because it needs the MVTec archive.
