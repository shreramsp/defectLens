# Video run-of-show (target 12–13 minutes, hard limits 10–15)

**Format:** about 8.5 minutes over the slides ([`deliverables/DefectLens_slides.pptx`](../deliverables/DefectLens_slides.pptx)), including two Databricks screenshots, plus about 3.5 minutes of product demo and 1 minute of wrap-up.

**Narration:** Shreram and Sankalp each read their own parts from the script in [`media/narration/README.md`](../media/narration/README.md), one audio file per part. The script is finalised after the demo is recorded, so the demo narration matches it.

**Assembly:** `python scripts/build_video.py --slides media/build/slides` lays each recorded part over the slide images, cuts the demo recording at the times in `media/narration/demo_timing.json`, and writes `media/recordings/DefectLens_video.mp4`. When narration is longer than a stretch of demo video, the last frame is held until it ends.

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
| 8:35–12:05 | 14 Live demo | Sankalp | Silent screen recording, narrated by parts D1–D5 (see below) | Production demo, "showing it works" |
| 12:05–13:00 | 15 Wrap-up | Both | Learned, next, who built what | Contributions |

At a slow reading pace the slide part runs to about 8:35. Total **≈ 13:00** with a 3.5-minute demo. If it runs long, shorten the demo, not the evaluation slides.

## Demo screen recording (slide 14, about 3–3.5 minutes, no sound)

Record the screen only, with **no microphone**: the narration is recorded separately and laid over it. Pause **3–5 seconds** after each result appears, so the narration has time to describe it.

**Before recording:**
- Open https://defectlens-demo.streamlit.app/ and run one example, so the models are already loaded and the app is awake.
- Keep the *good* screw photo `datasets/MVTecAD/screw/test/good/033.png` on the desktop for step 4 (PatchCore score 0.35, well under the 0.5 threshold). Use an MVTec photo: the detectors only know this one screw model, photographed this way, so a screw photo from the web is flagged as unusual.
- Close other tabs and notifications; zoom the browser so the page fills the screen.

**Record:** QuickTime Player → **File → New Screen Recording** → **Options → Microphone: None** → **Record Entire Screen**. Stop with the ■ button in the menu bar. Save it as `media/narration/DEMO.mov`.

| Step | Narration part | What to do on screen | About |
|---|---|---|---|
| 1 | D1 | **Example image → screw · manipulated front** (or scratch neck), **Detector: PatchCore**, agents on, **Inspect**. Wait for the score and heatmap. | 40 s |
| 2 | D2 | Scroll slowly through the report: decision, severity, actions, cited guide, the three judge scores. Open **Agent details** and scroll through it. | 60 s |
| 3 | D3 | Choose **EfficientAD**, same photo, **Inspect**. Let the new heatmap show. | 30 s |
| 4 | D4 | Switch back to **PatchCore**. **Upload my own**, category **screw**, upload the good photo, **Inspect**. It shows **Looks good**. | 30 s |
| 5 | D5 | Open the **Metrics** tab and scroll; then the **Monitoring** tab. | 40 s |

After recording, Claude reads the video, finds the second each step starts, writes `demo_timing.json` and builds the final video.

## Checklist after recording

- [ ] Length between 10:00 and 15:00 (the build script prints the total).
- [ ] Upload the video: GitHub's file limit is 100 MB, so use YouTube (unlisted) or Google Drive set to "anyone with the link".
- [ ] Paste the link into `README.md`, replacing "⟨video link, added after recording⟩", and into `deliverables/README.md`.
- [ ] Check that the link opens in a logged-out (private) browser window.
