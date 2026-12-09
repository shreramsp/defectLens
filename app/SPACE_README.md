---
title: DefectLens
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: GRADIO_VERSION
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Anomaly detection + multimodal AI agents for visual inspection
---

# DefectLens demo

Upload or pick a product photo (bottle, carpet, grid, screw). A detector trained only on good products flags and
localizes defects; Gemini agents describe the defect, retrieve repair steps from a synthetic guide library (RAG),
write an inspection report, and a judge agent scores it.

Code, notebooks and evaluation: https://github.com/shreramsp/defectLens

Data: MVTec AD © MVTec Software GmbH, CC BY-NC-SA 4.0 (non-commercial). Example images are from MVTec AD.
