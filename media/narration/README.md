# Video narration (synthetic voice)

The team chose a **computer-generated narrator** (macOS text-to-speech, voice "Daniel") instead of recording their own voices. The video says so in its first sentence, and the README notes it. The project itself, and every word below, was written by the team and Claude for this project.

`scripts/build_video.py --tts Daniel` turns each part below into audio and lays it over the matching slide. The text is written for the speech engine: some terms are spelled the way they should be pronounced (for example "A U R O C", "M V Tec").

- **Parts S01–S15b** are shown over the slides.
- **Parts D1–D5** are spoken over the demo screen recording, `media/narration/DEMO.mov`, starting at the times in `demo_timing.json`.

---

**S01 · Title**
> This is DefectLens, an automated visual inspection system built by Shreram Palanisamy and Sankalp Wahane. The narration in this video is computer-generated. DefectLens inspects factory product photos, finds defects, shows where they are, and writes an inspection report with repair steps, which a second A I then checks. Shreram led the data, the detectors and the cloud pipeline. Sankalp led the A I agents, their evaluation, and the live demo.

**S02 · Problem and approach**
> Many factories still check products by eye. It is slow and inconsistent. For machine learning, the hard part is that defects are rare: you cannot collect thousands of labelled examples of every scratch or crack. So we treat inspection as anomaly detection. The model only ever sees good products, learns what normal looks like, and flags anything that does not fit, with a heatmap showing where. A heatmap alone does not tell a worker what to do, so four steps follow: spot, describe, fix, using retrieved repair guides, and check, where an independent judge model scores the report.

**S03 · Data**
> We use M V Tec A D, the standard benchmark for industrial anomaly detection. We chose four categories: two textures, carpet and grid, and two objects, bottle and screw. Together they have eighteen defect types. Screw and grid are known to be hard, so they give us real failure cases to study. Training uses only the one thousand and seventy-three good images. The dataset license is non-commercial, so the images are never stored in our repository. The notebooks download and check them.

**S04 · Split and augmentation**
> Two data decisions matter most. First, the split. Defects only exist in M V Tec's test folder, so we split it fifty-fifty into validation and test, balanced by defect type, with a fixed random seed. Thresholds and tuning only ever see validation, and the test set is scored once, at the end. The library's default would reuse the test set for validation, which is data leakage, so we override it. Second, we use no augmentation for training. Flipping a screw or shifting a carpet's colour can create something that looks like a defect, and the model would learn it as normal.

**S05 · Two detectors**
> We compared two families of methods, both from the anomalib library rather than written from scratch. PatchCore takes features from a network pretrained on ImageNet, stores the features of normal image patches in a memory bank, and scores a new patch by its distance to the nearest stored one. It has no loss function, because nothing is trained by gradient descent. It needs a single pass over the data, which makes it stable, but the model is large. Efficient A D trains a small student network to imitate a pretrained teacher on normal images. Where the student cannot imitate, the image is unusual. Its loss combines the student-teacher error on the hardest features, a penalty on ImageNet images, and autoencoder terms. It is eight times smaller.

**S06 · Tuning**
> We tuned on screw, the hardest category, using only the validation split. For PatchCore, the paper's setup, a Wide ResNet fifty with a ten percent memory bank, beat the smaller options. For Efficient A D, the training budget mattered most. Going from three thousand to six thousand steps lifted validation A U R O C from zero point six seven to zero point eight eight, and it was still improving. The paper trains for seventy thousand steps, which was not possible on free G P Us, so this is our biggest trade-off. Every run is logged in M L flow and TensorBoard.

**S07 · Results**
> These are held-out test results, with the threshold fixed on validation beforehand. PatchCore averages zero point nine eight five image A U R O C, and it localizes defects well, with a pixel A U R O C of zero point nine eight six. To check our evaluation, we compared against the published paper. On the full test folder, our PatchCore scores zero point nine eight six, against the paper's zero point nine eight four, within one hundredth on every category. Efficient A D is just as good on bottle, carpet and grid, but drops to zero point eight eight on screw, because of the shorter training. It is eight times smaller, though, so for a small device it would be the better choice.

**S08 · Failure cases**
> We also studied every mistake. Most missed defects are tiny: under half a percent of the image, only a few pixels once the image is resized, like this metal speck on the carpet. Others look like normal variation: contamination on a reflective rim, or transparent glue on the grid. And every false alarm is a good screw lying at an unusual angle. Higher resolution would help with tiny defects, and rotation handling would help with screws.

**S09 · Databricks pipeline**
> For production, we built a pipeline on Databricks: a job with three tasks. Prepare data checks the dataset's fingerprint and confirms the split matches our repository exactly. Train and evaluate trains PatchCore in the cloud and logs everything to M L flow. It reproduced our Colab result exactly, with a test A U R O C of one point zero. Register is a quality gate. Only a model above zero point nine A U R O C goes into the Unity Catalog model registry and gets the champion label. It is then loaded back and tested. Our first run failed on a library version mismatch. We fixed it, and used Databricks' repair run to re-run only the failed steps.

**S10 · MLOps practices**
> We followed the practices from Ben Wilson's book, Machine Learning Engineering in Action, and our repository maps each chapter to a file. Every run is tracked. Runs are reproducible from pinned versions, seeds, saved split files and checksums. Models are versioned in two registries. The data and the models have cards. Tests and linting run on every push. And the live demo monitors new photos for drift. Next, the A I agents, the part led by Sankalp.

**S11 · Agent workflow**
> When the detector flags a photo, four steps run. The describe agent is multimodal. Gemini receives the photo and the heatmap, and must answer in a fixed format, choosing the defect type from that product's list, or none. The retrieve step searches a library of eighteen repair guides that we wrote, one per defect type, clearly labelled as synthetic. The report agent writes a decision and numbered actions based on those guides, and must cite them. Then a judge, a different and stronger Gemini model, grades the report. For agent operations, every call is format-checked, retried on errors, cached, and logged with its tokens and latency, and every step is traced in M L flow.

**S12 · Agent evaluation**
> We evaluated the agents against the dataset's labels, which give the true defect type. With the heatmap, the describe agent names the right defect sixty-eight percent of the time, against sixty-one percent from the photo alone. Chance is about twenty percent. The heatmap matters most on screws, from forty-four to sixty-six percent, because the defects are small and the heatmap points to them. Retrieval puts the correct guide in the top three ninety percent of the time. And whenever the description is right, the top guide is always right.

**S13 · RAG and the judge**
> We also tested each part on its own. With retrieval, seventy-two percent of reports cite the correct repair guide, against none without it, and reports carry more concrete actions, which the judge rewards. To test the judge itself, we paired twenty reports with the wrong photo, and its accuracy score dropped every single time, so it really looks at the image. Finally, the team graded fifteen reports by hand without seeing the judge's scores, to measure how closely the judge agrees with people.

**D1 · Demo: inspect a defect**
> Here is the live demo, running on Streamlit Community Cloud. We pick an example: a screw with a damaged tip. The detector is PatchCore, and the agents are on. We press Inspect. The score is above the threshold chosen on validation, so the screw is flagged, and the heatmap lands right on the defect.

**D2 · Demo: the report**
> Below is the agents' report: the decision, the severity, numbered actions, and the repair guide it cites. The judge scored it for accuracy, completeness and actionability. Under agent details we can see the structured description, the retrieved guides with their similarity scores, and the judge's verdict.

**D3 · Demo: switch the detector**
> Now we switch to Efficient A D on the same photo. It is eight times smaller, and its heatmap is a little coarser.

**D4 · Demo: a good product**
> Next, we upload a photo of a good screw. The score stays below the threshold, so it is marked as good, and the agents are not needed.

**D5 · Demo: metrics and monitoring**
> The metrics tab shows the held-out test results and evaluation charts. The monitoring tab compares every uploaded photo with the training images, to catch drift, and shows the scores of recent requests.

**S15a · What we learned**
> Three lessons. A leak-free split is the basis of every number we report. Pairing a specialist detector with a language model works better than asking the language model to find defects by itself. And heatmaps make the model more accurate, but an A I judge needs its own tests too.

**S15b · Next steps and team**
> Next, we would train Efficient A D for the paper's full budget, split images into tiles to catch tiny defects, and try real factory photos with feedback from operators. Shreram Palanisamy led the vision and M L ops work. Sankalp Wahane led the agents and the product. They built and reviewed most of it together. Everything is in the GitHub repository, with the notebooks, the results, and the live demo. Thank you for watching.
