# Video narration script

**Shreram** reads the slide parts on data, detectors and MLOps, and the closing. **Sankalp** reads the agent parts and the demo. Together that is about 12.5–13 minutes of video, about 6 minutes for each of you.

## How to record

- Record **one file per part**, named after the part: `S01.m4a`, `S02.m4a`, … `D1.m4a` … `S15b.m4a`, and put them in this folder (`media/narration/`). Use QuickTime Player → **File → New Audio Recording** (or the Voice Memos app), in a quiet room, about 20 cm from the microphone.
- **Speak slowly and calmly.** The time in each heading is a guide, not a limit: the video waits for your voice.
- If you stumble, just re-record that part. Leave about a second of silence at the start and end.
- Demo parts (D1–D7) are spoken over the demo recording. The "On screen" line says what the viewer sees at that moment, so watch `DEMO.mov` once before recording them.
- Pronunciation: AUROC = "A-U-ROC"; MVTec = "M-V-Tec"; EfficientAD = "Efficient A-D"; MLflow = "M-L-flow"; RAG = "rag".

---

## Shreram

**S01 · Title · Shreram · 25 s**
> Hi, I'm Shreram Palanisamy, and together with Sankalp Wahane I built DefectLens, an automated visual inspection system. It finds defects in factory product photos, shows where they are, and writes an inspection report with repair steps, which a second AI then checks. I'll cover the data, the detectors and the cloud pipeline, and Sankalp will cover the AI agents, their evaluation, and the live demo.

**S02 · Problem and approach · Shreram · 35 s**
> Many factories still check products by eye, which is slow and inconsistent. The hard part for machine learning is that defects are rare: you can't collect thousands of labelled examples of every scratch or crack. So we treat inspection as anomaly detection. The model only ever sees good products, learns what normal looks like, and flags anything that doesn't fit, with a heatmap showing where. But a heatmap alone doesn't tell a worker what to do, so four steps follow: spot the defect, describe it, retrieve the repair steps, and have an independent judge check the report.

**S02b · How it fits together · Shreram · 30 s**
> Here's the whole system before we go into each part. Data from MVTec AD is split without leakage. Two anomaly detectors are trained with anomalib on a Colab GPU, with every run tracked in MLflow and TensorBoard, then evaluated on held-out data and published to two registries. Gemini agents describe each defect, retrieve repair steps and get graded by a judge, and a Streamlit app serves it all, with tests and drift monitoring. A Databricks job runs the same pipeline in the cloud.

**S03 · Data · Shreram · 30 s**
> We use MVTec AD, the standard benchmark for industrial anomaly detection. We picked four categories: two textures, carpet and grid, and two objects, bottle and screw, with eighteen defect types in total. Screw and grid are known to be hard, which gives us real failure cases to study. Training uses only the one thousand and seventy-three good images. The dataset is licensed for non-commercial use only, so we never store it in our repository: the notebooks download it and verify its checksum.

**S04 · Split and augmentation · Shreram · 35 s**
> Two data decisions matter most. First, the split. Defective images exist only in MVTec's test folder, so we split it fifty-fifty into validation and test, balanced by defect type, with a fixed random seed. Thresholds and tuning only ever see validation, and the test set is scored once, at the end. The library's default reuses the test set for validation, which is data leakage, so we override it. Second, we use no augmentation for training. Flipping a screw or shifting a carpet's colour can create something that looks like a defect, and the model would learn it as normal.

**S05 · Two detectors · Shreram · 40 s**
> We compared two state-of-the-art methods from the anomalib library. PatchCore takes features of normal image patches from a network pretrained on ImageNet, keeps them in a memory bank, and scores a new patch by its distance to the nearest one. It has no loss function, because nothing is trained by gradient descent, so it's very stable, but large. EfficientAD trains a small student network to imitate a pretrained teacher on normal images; where the student can't keep up, the image is unusual. Its loss combines the student-teacher error on the hardest features, an ImageNet penalty, and autoencoder terms.

**S06 · Tuning · Shreram · 35 s**
> We tuned on screw, the hardest category, using only the validation split. For PatchCore, the paper's setup, a Wide ResNet-50 with a ten percent memory bank, beat the smaller options. For EfficientAD, the training budget mattered most: going from three thousand to six thousand steps lifted validation AUROC from 0.67 to 0.88, and it was still improving. The paper trains for seventy thousand steps, which wasn't possible on free GPUs, so this is our biggest trade-off. Every run is logged in MLflow and TensorBoard.

**S07 · Results · Shreram · 35 s**
> These are held-out test results, with the threshold fixed on validation beforehand. PatchCore averages 0.985 image AUROC, and it localizes defects well, with 0.986 pixel AUROC. To sanity-check our evaluation, we compared with the published paper: on the full test folder, our PatchCore scores 0.986 against the paper's 0.984. EfficientAD matches it on bottle, carpet and grid, but drops to 0.88 on screw because of the shorter training. It is eight times smaller, though, so for a small device it would be the better choice.

**S08 · Failure cases · Shreram · 25 s**
> We also studied every mistake. Most missed defects are tiny: under half a percent of the image, just a few pixels after resizing, like this metal speck on the carpet. Others look like normal variation, such as contamination on a reflective rim, or transparent glue on the grid. And every false alarm is a good screw lying at an unusual angle. Higher resolution would help with tiny defects, and rotation handling would help with screws.

**S09 · Databricks pipeline · Shreram · 40 s**
> For production, we built a pipeline on Databricks: one job with three tasks. Prepare data checks the dataset's fingerprint and confirms the split matches our repository. Train and evaluate trains PatchCore in the cloud and logs everything to MLflow, and it reproduced our Colab result exactly. Register is a quality gate: only a model above 0.9 AUROC goes into the Unity Catalog model registry and gets the champion label, and it's then loaded back and tested. Our first run failed on a library version mismatch, so we fixed it and used Databricks' repair run to re-run only the failed step.

**S10 · MLOps practices · Shreram · 30 s**
> Throughout, we followed the practices in Ben Wilson's book, Machine Learning Engineering in Action, and our repository maps each chapter to a file. Every run is tracked. Runs are reproducible from pinned versions, seeds, saved splits and checksums. Models are versioned in two registries. The data and the models have cards. Tests and linting run on every push. And the live demo checks new photos for drift. Now Sankalp will walk you through the AI agents.

**S15b · Next steps and team · Shreram · 30 s**
> Next, we would train EfficientAD for the paper's full budget, split images into tiles to catch tiny defects, and try real factory photos with feedback from operators. I led the vision and MLOps work, and Sankalp led the agents and the product, and we built and reviewed most of it together. Everything, including the notebooks, the results and the live demo, is linked from our GitHub repository. Thank you for watching.

---

## Sankalp

**S11 · Agent workflow · Sankalp · 40 s**
> Thanks, Shreram. When the detector flags a photo, four steps run. The describe agent is multimodal: Gemini gets the photo and the heatmap and must answer in a fixed format, picking the defect type from that product's list. The retrieve step searches eighteen repair guides that we wrote, one per defect type. The report agent writes a decision and numbered actions grounded in those guides, and a judge, a different and stronger Gemini model, grades it. For AgentOps, every call is format-checked, retried, cached, logged with its tokens and latency, and traced in MLflow.

**S12 · Agent evaluation · Sankalp · 30 s**
> We evaluated the agents against the dataset's labels, which give the true defect type. With the heatmap, the describe agent names the right defect 68 percent of the time, against 61 percent from the photo alone, and chance is about 20 percent. The heatmap matters most on screws, from 44 to 66 percent, because the defects are small and the heatmap points to them. Retrieval puts the correct guide in the top three 90 percent of the time, and whenever the description is right, the top guide is always right.

**S13 · RAG and the judge · Sankalp · 40 s**
> We also tested each part on its own. With retrieval, 72 percent of reports cite the correct repair guide, against none without it, and the reports carry more concrete actions. To test the judge, we paired twenty reports with the wrong photo, and its accuracy score dropped every single time, so it really looks at the image. Finally, we graded fifteen reports by hand, without seeing the judge's scores. The judge was within one point of us almost every time, but stricter. But neither we nor the judge noticed when a report named the wrong defect type, so the true labels remain our real measure of accuracy, and the judge is a check, not ground truth.

**S13b · Key decisions · Sankalp · 30 s**
> Looking back, these were our main decisions. Anomaly detection, because labelled defects are rare. Two state-of-the-art detectors from a tested library, rather than code written from scratch. Our own validation split to avoid leakage, and no augmentation, because it can fake defects. A training budget capped by free GPU time. A fast model to draft reports, and a different, stronger one to grade them. And free platforms that still cover the full MLOps life cycle. Now, the live demo.

**D1 · Demo: inspect a defect · Sankalp · 25 s**
> This is the live app, running on Streamlit Community Cloud. I pick an example from the held-out test set: a screw with a damaged tip. The detector is PatchCore, with the AI agents switched on, and I press Inspect. The anomaly score is 0.685, above the 0.5 threshold we chose on validation, so the screw is flagged, and the heatmap points right at the tip.

_On screen: choosing "screw · manipulated front", pressing Inspect, then "Defect suspected" with the heatmap._

**D2 · Demo: the report · Sankalp · 30 s**
> Below is the agents' report. The decision is fail: scrap the part. It names the defect, where it is and how severe, lists probable causes and four numbered actions, and cites the repair guide it used. The judge gave it four out of five for accuracy, completeness and actionability. Under agent details, we can see the raw structured description from the describe agent and the guides that retrieval found.

_On screen: scrolling through the report, then opening "Agent details"._

**D3 · Demo: switch the detector · Sankalp · 25 s**
> Now I switch to EfficientAD on the same photo. It flags the screw too, with a score of 0.697, and its heatmap lands on the same spot. It ran in about 280 milliseconds on this CPU server, against about 680 for PatchCore, and it is eight times smaller. The agents write a very similar report.

_On screen: selecting EfficientAD, Inspect, the new result and report._

**D4 · Demo: a good product · Sankalp · 30 s**
> Next, a good product. I choose Upload my own, set the category to screw, and upload a defect-free screw from the test set. I switch back to PatchCore and press Inspect. The score is 0.354, well under the threshold, so it's marked as good. Nothing was flagged, so the agents don't run at all, which saves time and cost.

_On screen: Upload my own → category screw → upload → PatchCore → Inspect → "Looks good"._

**D5 · Demo: a second opinion · Sankalp · 25 s**
> EfficientAD agrees: 0.47, also good, but closer to the threshold, which fits its weaker results on screws. One practical note: the detectors only know this product, photographed this way. A screw photo from the internet, with different lighting and background, gets flagged as unusual, which is exactly what anomaly detection should do.

_On screen: EfficientAD → Inspect → "Looks good" (0.470), then back to PatchCore._

**D6 · Demo: metrics · Sankalp · 40 s**
> The Metrics tab brings our evaluation into the app. Here is the held-out test table for both detectors and all four products, and the confusion matrices at the validation threshold. Next come the failure galleries, the worst false alarms and the worst misses, with the true defect outlined in green. Then heatmap examples side by side, our comparison with the published results, the detection rate per defect type, the score distributions, and finally the training curves and the tuning sweep.

_On screen: scrolling through the Metrics tab from the results table down to the training curves._

**D7 · Demo: monitoring · Sankalp · 25 s**
> The Monitoring tab is our drift check. The brightness, contrast and sharpness of every uploaded photo are compared with the training images, and below are the scores and a log of recent requests. Finally, the About tab sums up how it all works, with links to the code and the data licence. Now back to the slides.

_On screen: Monitoring tab (histogram, request log), then the About tab._

**S15a · What we learned · Sankalp · 20 s**
> Three lessons. A leak-free split is the basis of every number we report. Pairing a specialist detector with a language model works better than asking the language model to find defects on its own. And heatmaps make the model more accurate, but an AI judge needs its own tests too.
