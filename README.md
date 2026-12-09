# DefectLens

Automated visual defect inspection: two anomaly detectors (PatchCore and EfficientAD) trained only on images of good products find and localize defects. Multimodal AI agents then describe each defect, retrieve repair steps from a guide library (RAG), write an inspection report, and a judge agent scores it.

> Work in progress: the full README (results, demo link, how to retrain and infer, team contributions) is written in the final phase.

**Data:** MVTec AD, © MVTec Software GmbH, licensed CC BY-NC-SA 4.0 (non-commercial). The dataset is not included in this repository; the notebooks download it from the official source.
