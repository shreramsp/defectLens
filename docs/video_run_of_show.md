# Video run-of-show (target 12–13 minutes, hard limits 10–15)

**Format:** the story goes from the big picture to the details: the problem, then how the whole system fits together with its tools, then each part (data, detectors, results, cloud pipeline, MLOps, agents, their evaluation), the key decisions and alternatives, the recorded demo, and the wrap-up. About 9 minutes of slides ([`deliverables/DefectLens_slides.pptx`](../deliverables/DefectLens_slides.pptx), 17 slides, including two Databricks screenshots), 3.5 minutes of demo and 1 minute of wrap-up.

**Narration:** an AI-generated voice (Gemini text-to-speech, voice `ta-in-techagent-2`, a Tamil Nadu English voice), chosen by the team. The video says so in its first sentence and in an on-screen caption. The narration explains the project and does not name the team; the video's slides are rendered without names or presenter labels (the PowerPoint keeps them). Script: [`media/narration/README.md`](../media/narration/README.md). Every generated part was transcribed back and compared with the script.

**Assembly:** `python scripts/build_video.py --slides media/build/slides --voice gemini:ta-in-techagent-2` speaks each part and lays it over the slide images, cuts the demo recording at the times in `media/narration/demo_timing.json`, and writes `media/recordings/DefectLens_video.mp4`. When narration is longer than a stretch of demo video, the last frame is held until it ends.

## Timeline

Times come from a test build read at a slow pace (150 words per minute); the real recordings will shift them a little.

| Time | Slide | Who | Content | Rubric item covered |
|---|---|---|---|---|
| 0:00 | 1 Title | Shreram | Who we are, what DefectLens does, who presents what | All members present |
| 0:29 | 2 Problem → approach | Shreram | Why inspection is hard; anomaly detection plus agents; the 4 steps | Purpose |
| 1:08 | 3 How it fits together | Shreram | The five stages and the tools behind each | Architecture, inputs and outputs, tools |
| 1:40 | 4 Data | Shreram | MVTec AD, 4 categories, 18 defect types | Data |
| 2:15 | 5 Split + augmentation | Shreram | Leak-free validation split; why no augmentation | Split and augmentation principles |
| 2:55 | 6 Two detectors | Shreram | PatchCore vs. EfficientAD; losses; why PatchCore has none | Alternatives; parameter choices |
| 3:35 | 7 Tuning | Shreram | Sweep on screw, validation only; 6k vs. 70k steps | How we tuned |
| 4:10 | 8 Results | Shreram | 0.985 vs. 0.965; paper comparison; size trade-off | Core metrics |
| 4:50 | 9 Failure cases | Shreram | Tiny defects, normal-looking defects, screw poses | Visualization, failure modes |
| 5:20 | 10 Databricks (+ 2 screenshots) | Shreram | 3-task job, quality gate, registry, repair run | Cloud production pipeline |
| 6:00 | 11 MLOps practices | Shreram → Sankalp | Book practices mapped to files | MLOps (Ben Wilson) |
| 6:30 | 12 Agent workflow | Sankalp | Describe → retrieve → report → judge; AgentOps | Multimodal, multi-agent, RAG, AgentOps |
| 7:15 | 13 Agent evaluation | Sankalp | Heatmap ablation; retrieval hit rate | Evaluation methodology |
| 7:50 | 14 RAG + judge | Sankalp | RAG ablation; judge tests; human grading | Auto-evaluation |
| 8:35 | 15 Key decisions | Sankalp | Decisions and the alternatives weighed | Alternatives explored |
| 9:10 | 16 Live demo (D1–D7) | Sankalp | Recorded demo, narrated | Production demo, "showing it works" |
| 12:45 | 17 Wrap-up | Sankalp, then Shreram | Lessons; next steps; who built what | Contributions |

Total **≈ 13:35**. If the recordings run long, the demo's idle stretches are cut first (`cuts` in `media/narration/demo_timing.json`), not the evaluation slides.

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
