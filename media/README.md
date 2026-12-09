# Media for the slides, report and video

- `screenshots/`: committed to GitHub. Before adding a screenshot, check it shows no email address, API key or token.
- `recordings/`: local only (git-ignored, because recordings are large). The final presentation video is published separately and linked from the main README.

## Screenshots so far

| File | What it shows |
|---|---|
| `databricks_job_first_run_failed.png` | First cloud run: data step passed, training failed on a library version mismatch (protobuf). This is our "how we debugged it" example. |
| `databricks_job_graph_success.png` | After the fix and **Repair run**: all three steps green (prepare_data → train_evaluate → register). |
| `demo_1_defect_found.png` | Live demo: a screw with a deformed tip flagged by PatchCore (score 0.685), with heatmap and judge scores. |
| `demo_2_inspection_report.png` | Live demo: the agents' report (FAIL, scrap), causes, actions and the cited repair guide. |
| `demo_3_good_part_passes.png` | Live demo: an uploaded good screw passes (score 0.354); the agents are skipped. |
| `demo_4_metrics_page.png` | Live demo, Metrics tab: our image AUROC vs. the PatchCore paper and anomalib benchmarks. |
| `demo_5_monitoring.png` | Live demo, Monitoring tab: request log, flag rates and drift check. |
| `databricks_registry_smoke_test.png` | The model loaded back from the Unity Catalog registry (`@champion`) scoring three defective bottles and one good bottle correctly. |

## Cloud run results (Databricks, PatchCore on bottle, serverless CPU)

- validation: image AUROC 1.000 · pixel AUROC 0.985 · AUPRO 0.939
- test: image AUROC 1.000 · pixel AUROC 0.986 · AUPRO 0.947 · F1 0.984
- fit time 3.6 min · 486 ms per image on serverless CPU
- quality gate passed → registered `workspace.defectlens.patchcore_bottle` version 1 → `@champion`
