# Narration script for the video

Each of you records **only your own parts**, one audio file per part. Claude then puts the slides, the Databricks screenshots, the demo recording and your audio together into one video of about 12–13 minutes.

## How to record (one file per part)

1. Find a quiet room and use earphones with a mic, or the laptop mic about 30 cm away.
2. On the Mac: **QuickTime Player → File → New Audio Recording**. Click the small arrow next to the record button and choose **Quality: High**. On a phone, Voice Memos is fine; AirDrop the files to the laptop.
3. Click record, **wait one second**, read the part **slowly and calmly**, wait one second, then stop.
4. **File → Save**, using exactly the file name given below (for example `S01`), into this folder: `media/narration/`. The `.m4a` extension is added automatically.
5. If you stumble, just record that part again and overwrite the file. Each part is short.

Aim for a relaxed pace, about 130 words per minute. The time next to each part is a guide, not a limit.

---

## Shreram's parts (S01–S10, S15a)

**S01 · Title (~15 s)**
> Hi, I'm Shreram Palanisamy, and with Sankalp Wahane I built DefectLens: a system that inspects factory product photos, finds defects, shows where they are, and writes an inspection report with repair steps that a second AI checks. I'll cover the problem, the data, the two detectors and the cloud pipeline. Sankalp covers the AI agents, how we evaluated them, and the live demo.

**S02 · Problem and approach (~35 s)**
> Many factories still check products by eye. It's slow and inconsistent, and for machine learning the hard part is that defects are rare: you can't collect thousands of labelled examples of every scratch or crack. So we treat inspection as anomaly detection. The model only ever sees good products, learns what normal looks like, and flags anything that doesn't fit, with a heatmap showing where. A heatmap alone doesn't tell a worker what to do, so four steps follow: spot, describe, fix using retrieved repair guides, and check, where an independent judge model scores the report.

**S03 · Data (~30 s)**
> We use MVTec AD, the standard benchmark for industrial anomaly detection. We chose four categories: two textures, carpet and grid, and two objects, bottle and screw, which gives eighteen defect types. Screw and grid are known to be hard, so they give us real failure cases to study. Training uses only the one thousand and seventy-three good images. The dataset license is non-commercial, so we never put the images in our repository; the notebooks download and check them.

**S04 · Split and augmentation (~30 s)**
> Two data decisions matter most. First, the split. Defects only exist in MVTec's test folder, so we split it fifty-fifty into validation and test, balanced by defect type, with a fixed seed. Thresholds and tuning only ever see validation, and the test set is scored once, at the end. The library's default would reuse the test set for validation, which is leakage, so we override it. Second, we use no augmentation for training: flipping a screw or shifting a carpet's colour can create something that looks like a defect, and the model would learn it as normal.

**S05 · Two detectors (~45 s)**
> We compared two families of methods, both from the anomalib library rather than written from scratch. PatchCore takes features from a network pretrained on ImageNet, stores the features of normal image patches in a memory bank, and scores a new patch by its distance to the nearest stored one. It has no loss function, because nothing is trained by gradient descent: it's one pass over the data, which makes it stable, but the model is large. EfficientAD trains a small student network to imitate a pretrained teacher on normal images; where the student can't imitate, the image is unusual. Its loss combines the student-teacher error on the hardest features, a penalty on ImageNet images, and autoencoder terms. It's eight times smaller. Our notebooks explain every setting we chose.

**S06 · Tuning (~30 s)**
> We tuned on screw, the hardest category, and only on the validation split. For PatchCore, the paper's setup, WideResNet-50 with a ten percent memory bank, beat the smaller options. For EfficientAD, the training budget mattered most: going from three thousand to six thousand steps lifted validation AUROC from 0.67 to 0.88, and it was still improving. The paper trains for seventy thousand steps, but that wasn't possible on free GPUs, so this is our biggest trade-off. Every run is logged in MLflow and TensorBoard.

**S07 · Results (~45 s)**
> These are held-out test results, with the threshold fixed on validation beforehand. PatchCore averages 0.985 image AUROC, and it localizes defects well too, with a pixel AUROC of 0.986. To check our evaluation, we compared against the published paper: on the full test folder our PatchCore scores 0.986 against the paper's 0.984, within one hundredth on every category. EfficientAD is just as good on bottle, carpet and grid, but drops to 0.88 on screw because of the shorter training. It's eight times smaller, though, so for a small device it would be the better choice.

**S08 · Failure cases (~30 s)**
> We also studied every mistake. Most missed defects are tiny, under half a percent of the image, only a few pixels once resized, like this metal speck on the carpet. Others look like normal variation: contamination on a reflective rim, or transparent glue on the grid. And every false alarm is a good screw lying at an unusual angle. Higher resolution would help with tiny defects, and rotation handling with screws.

**S09 · Databricks pipeline (~45 s)**
> For production, we built a pipeline on Databricks: a job with three tasks. Prepare-data checks the dataset's fingerprint and confirms the split matches our repository exactly. Train-evaluate trains PatchCore in the cloud and logs everything to MLflow; it reproduced our Colab result exactly, with a test AUROC of 1.0. Register is a quality gate: only a model above 0.90 AUROC goes into the Unity Catalog model registry, gets the champion label, and is loaded back and tested. Our first run failed on a library version mismatch; we fixed it and used Databricks' repair run to re-run only the failed steps.

**S10 · MLOps practices (~30 s)**
> We followed the practices from Ben Wilson's book, Machine Learning Engineering in Action, and our repository maps each chapter to a file. In short: every run is tracked; runs are reproducible from pinned versions, seeds, saved split files and checksums; models are versioned in two registries; the data and the models have cards; tests and linting run on every push; and the live demo monitors new photos for drift. Now Sankalp will walk you through the AI agents.

**S15a · What we learned (~20 s)**
> Three lessons. A leak-free split is the basis of every number we report. Pairing a specialist detector with a language model works better than asking the language model to find defects by itself. And heatmaps make the model more accurate, but an AI judge needs its own tests too.

---

## Sankalp's parts (S11–S13, S15b)

**S11 · Agent workflow (~45 s)**
> Thanks, Shreram. When the detector flags a photo, four steps run. The describe agent is multimodal: Gemini gets the photo and the heatmap and must answer in a fixed format, choosing the defect type from that product's list, or "none". The retrieve step searches a library of eighteen repair guides we wrote, one per defect type, clearly labelled as synthetic. The report agent writes a decision and numbered actions based on those guides, and must cite them. Then a judge, a different and stronger Gemini model, grades the report. For AgentOps, every call is format-checked, retried on errors, cached, and logged with its tokens and latency, and every step is traced in MLflow.

**S12 · Agent evaluation (~35 s)**
> We evaluated the agents against the dataset's labels, which tell us the true defect type. With the heatmap, the describe agent names the right defect sixty-eight percent of the time, against sixty-one percent from the photo alone, where chance is about twenty percent. The heatmap matters most on screws, from forty-four to sixty-six percent, because the defects are small and the heatmap points to them. Retrieval puts the correct guide in the top three ninety percent of the time, and whenever the description is right, the top guide is always right.

**S13 · RAG and the judge (~40 s)**
> We tested the parts one at a time. With retrieval, seventy-two percent of reports cite the correct repair guide, against none without it, and reports carry more concrete actions, which the judge rewards. To test the judge itself, we paired twenty reports with the wrong photo, and its accuracy score dropped every single time, so it really looks at the image. Finally, the two of us graded fifteen reports by hand without seeing the judge's scores, and the agreement was ⟨filled in after scoring⟩.

**DEMO · Live demo: screen recording with voice (3.5–4.5 min)**
Record the screen and voice together with QuickTime (**File → New Screen Recording**, choose the microphone in Options), following the demo script in [`docs/video_run_of_show.md`](../../docs/video_run_of_show.md#live-demo-script-slide-14-about-4-minutes). Whoever drives the mouse, **Sankalp should speak**, because the demo is his part. Save it as `media/narration/DEMO.mov`.

**S15b · Next steps and team (~25 s)**
> Next, we would train EfficientAD for the paper's full budget, split images into tiles to catch tiny defects, and try real factory photos with feedback from operators. Shreram led the vision and MLOps side, I led the agents and the product side, and we built and reviewed most of it together. Everything is in our GitHub repository, with the notebooks, results and the live demo. Thank you.
