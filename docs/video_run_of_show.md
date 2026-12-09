# Video run-of-show (target 12–13 minutes, hard limits 10–15)

**Format:** about 8 minutes presented from the slides ([`deliverables/DefectLens_slides.pptx`](../deliverables/DefectLens_slides.pptx)) plus 4–5 minutes of live product demo. Every slide has speaker notes with what to say: in PowerPoint, choose **View → Notes**, or use Presenter View while recording.

**Recording:** Zoom, or QuickTime (**File → New Screen Recording**), with both of you visible or audible. Share the whole screen so switching between PowerPoint and the browser is recorded.

## Timeline

| Time | Slide(s) | Who | Content | Rubric item covered |
|---|---|---|---|---|
| 0:00–0:15 | 1 Title | Shreram | Who we are, what DefectLens does, who presents what | All members present |
| 0:15–0:50 | 2 Problem → approach | Shreram | Why inspection is hard; anomaly detection plus agents; the 4 steps | Purpose |
| 0:50–1:20 | 3 Data | Shreram | MVTec AD, 4 categories, 18 defect types, 1,073 / 212 / 226 | Data |
| 1:20–1:50 | 4 Split + augmentation | Shreram | Leak-free validation split; why no augmentation | Split and augmentation principles |
| 1:50–2:35 | 5 Two detectors | Shreram | PatchCore vs. EfficientAD; losses; why PatchCore has none | Alternatives explored; parameter choices |
| 2:35–3:05 | 6 Tuning | Shreram | Sweep A–E on screw, validation only; the 6k vs. 70k trade-off | How we tuned |
| 3:05–3:50 | 7 Results | Shreram | 0.985 vs. 0.965; paper comparison; size trade-off | Core metrics, evaluation |
| 3:50–4:20 | 8 Failure cases | Shreram | Tiny defects, normal-looking defects, screw poses | Visualization, failure modes |
| 4:20–5:05 | 9 Databricks | Shreram | 3-task job, quality gate, registry; the repair-run story | Cloud production pipeline, deployment |
| 5:05–5:35 | 10 MLOps practices | Shreram → hands over | Book practices mapped to files | MLOps (Ben Wilson) |
| 5:35–6:20 | 11 Agent workflow | Sankalp | Describe → retrieve → report → judge; AgentOps | Multimodal, multi-agent, RAG, AgentOps |
| 6:20–6:55 | 12 Agent evaluation | Sankalp | Heatmap ablation 68% vs. 61%; hit@3 90% | Evaluation methodology |
| 6:55–7:35 | 13 RAG + judge | Sankalp | RAG ablation; judge sanity test; judge vs. human κ | Auto-evaluation |
| 7:35–11:50 | 14 Live demo | Sankalp (Shreram drives the mouse if easier) | See the demo script below | Production demo, "showing it works" |
| 11:50–12:35 | 15 Wrap-up | Both | Learned, next, who built what | Contributions |

Total **≈ 12:35**. If you run long, shorten the demo (skip step 4), not the evaluation slides.

## Live demo script (slide 14, about 4 minutes)

**Before recording:**
- Open https://defectlens-demo.streamlit.app/ and run one example, so the models are already loaded and the app is awake.
- Keep one *good* MVTec photo on the desktop for step 4, for example any image from `datasets/MVTecAD/screw/test/good/`.

1. **Inspect a defect (≈ 60 s).**
   - Choose **Example image → screw · manipulated front** (or scratch neck), **Detector: PatchCore**, agents on, then **Inspect**.
   - Say: "the score is above the validation threshold, so it's flagged; the heatmap lands on the defect".
2. **The report (≈ 70 s).**
   - Read the decision and severity, two of the numbered actions, and the cited guide.
   - Point at the three judge scores.
   - Open **Agent details**: the structured description, the retrieved guides with similarity scores, and the judge's JSON.
   - Say: "example images use cached agent results; uploads run live".
3. **Switch the detector (≈ 30 s).** Choose **EfficientAD** for the same photo, then **Inspect**. Compare the heatmaps and say: "8× smaller, slightly less accurate".
4. **A good product (≈ 30 s).** Choose **Upload my own**, category **screw**, and upload the good photo. It shows **Looks good**, and the agents are skipped.
5. **Metrics and Monitoring tabs (≈ 40 s).**
   - **Metrics:** the held-out test table and the evaluation figures.
   - **Monitoring:** the drift check (KS test) on the requests you just made, and the score histogram.

## Checklist after recording

- [ ] Length between 10:00 and 15:00, with both voices in it.
- [ ] Upload the video: GitHub's file limit is 100 MB, so use YouTube (unlisted) or Google Drive set to "anyone with the link".
- [ ] Paste the link into `README.md`, replacing "⟨video link, added after recording⟩", and into `deliverables/README.md`.
- [ ] Check that the link opens in a logged-out (private) browser window.
