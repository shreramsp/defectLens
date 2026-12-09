"""Assemble the presentation video from slide images, the team's narration and the demo recording.

Inputs (see media/narration/README.md):
- slide images rendered from deliverables/DefectLens_slides.pptx (``--slides``: a folder with slide-01.png …);
- one audio file per narration part in media/narration/ (S01 … S13, S15a, S15b; .m4a/.wav/.mp3);
- the demo screen recording with voice, media/narration/DEMO.(mov|mp4).

Each slide is shown for exactly as long as its narration lasts. During S09 the Databricks screenshots are shown full
screen after the slide. Output: media/recordings/DefectLens_video.mp4 (1920x1080, H.264, AAC).

``--preview`` builds the same video with silent placeholders timed from the script, to check the flow before recording.

Usage:  python scripts/build_video.py --slides media/build/slides [--preview]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NARR = ROOT / "media" / "narration"
SHOTS = ROOT / "media" / "screenshots"
W, H, FPS = 1920, 1080, 30
TAIL = 0.6  # seconds of silence after each part, so slides don't cut mid-breath

# (audio part, [(image, share of the part's duration), ...])
PLAN = [
    ("S01", [("slide-01", 1.0)]),
    ("S02", [("slide-02", 1.0)]),
    ("S03", [("slide-03", 1.0)]),
    ("S04", [("slide-04", 1.0)]),
    ("S05", [("slide-05", 1.0)]),
    ("S06", [("slide-06", 1.0)]),
    ("S07", [("slide-07", 1.0)]),
    ("S08", [("slide-08", 1.0)]),
    ("S09", [("slide-09", 0.45), ("shot:databricks_job_graph_success", 0.3),
             ("shot:databricks_registry_smoke_test", 0.25)]),
    ("S10", [("slide-10", 1.0)]),
    ("S11", [("slide-11", 1.0)]),
    ("S12", [("slide-12", 1.0)]),
    ("S13", [("slide-13", 1.0)]),
    ("SILENT:3", [("slide-14", 1.0)]),  # "Live demo" title card
    ("DEMO", []),
    ("S15a", [("slide-15", 1.0)]),
    ("S15b", [("slide-15", 1.0)]),
]


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return float(json.loads(out)["format"]["duration"])


def find(part: str, exts: tuple[str, ...]) -> Path | None:
    for ext in exts:
        p = NARR / f"{part}{ext}"
        if p.exists():
            return p
    return None


def script_words() -> dict[str, int]:
    """Word count of each part in the narration script (for --preview timing)."""
    text = (NARR / "README.md").read_text()
    words = {}
    for m in re.finditer(r"\*\*(S\d+[ab]?) ·[^*]*\*\*\n> (.+?)\n", text):
        words[m.group(1)] = len(m.group(2).split())
    return words


def image_path(name: str, slides: Path) -> Path:
    if name.startswith("shot:"):
        return SHOTS / f"{name[5:]}.png"
    return slides / f"{name}.png"


def still_clip(images: list[tuple[str, float]], audio: Path | None, seconds: float, slides: Path, out: Path) -> None:
    """Show the images for their shares of ``seconds`` with the audio (or silence) underneath."""
    inputs, filters, labels = [], [], []
    for i, (name, share) in enumerate(images):
        img = image_path(name, slides)
        inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{seconds * share:.3f}", "-i", str(img)]
        filters.append(f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=white,"
                       f"setsar=1,fps={FPS},format=yuv420p[v{i}]")
        labels.append(f"[v{i}]")
    filters.append("".join(labels) + f"concat=n={len(images)}:v=1:a=0[v]")
    if audio is not None:
        inputs += ["-i", str(audio)]
        a = f"[{len(images)}:a]aresample=48000,aformat=channel_layouts=stereo,apad=whole_dur={seconds:.3f}[a]"
    else:
        inputs += ["-f", "lavfi", "-t", f"{seconds:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        a = f"[{len(images)}:a]anull[a]"
    filters.append(a)
    run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]",
         "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k",
         "-t", f"{seconds:.3f}", str(out)])


def demo_clip(src: Path, out: Path) -> None:
    run(["ffmpeg", "-y", "-i", str(src), "-vf",
         f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={FPS},format=yuv420p",
         "-af", "aresample=48000,aformat=channel_layouts=stereo", "-c:v", "libx264", "-preset", "medium", "-crf", "23",
         "-c:a", "aac", "-b:a", "160k", str(out)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", type=Path, required=True, help="folder with slide-01.png … rendered from the deck")
    ap.add_argument("--preview", action="store_true", help="silent placeholders timed from the script")
    ap.add_argument("--out", type=Path, default=ROOT / "media" / "recordings" / "DefectLens_video.mp4")
    args = ap.parse_args()

    build = ROOT / "media" / "build" / "clips"
    shutil.rmtree(build, ignore_errors=True)
    build.mkdir(parents=True)
    words = script_words()
    clips, missing, timeline, t = [], [], [], 0.0
    for k, (part, images) in enumerate(PLAN):
        out = build / f"{k:02d}_{part.replace(':', '')}.mp4"
        if part == "DEMO":
            src = find("DEMO", (".mov", ".mp4", ".m4v"))
            if src is None:
                missing.append("DEMO")
                secs = 240.0
                still_clip([("slide-14", 1.0)], None, secs, args.slides, out)  # stand-in so the timing still adds up
            else:
                demo_clip(src, out)
                secs = duration(out)
        elif part.startswith("SILENT:"):
            secs = float(part.split(":")[1])
            still_clip(images, None, secs, args.slides, out)
        else:
            audio = None if args.preview else find(part, (".m4a", ".wav", ".mp3", ".aiff"))
            if audio is None:
                if not args.preview:
                    missing.append(part)
                secs = words.get(part, 60) / 2.2 + TAIL  # ~130 words per minute
            else:
                secs = duration(audio) + TAIL
            still_clip(images, audio, secs, args.slides, out)
        clips.append(out)
        timeline.append((part, t, secs))
        t += secs

    lst = build / "list.txt"
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
         str(args.out)])

    for part, start, secs in timeline:
        print(f"{int(start // 60):2d}:{start % 60:04.1f}  {part:9s} {secs:5.1f} s")
    total = duration(args.out)
    print(f"\nWrote {args.out.relative_to(ROOT)}: {int(total // 60)} min {total % 60:.0f} s, "
          f"{args.out.stat().st_size / 1e6:.0f} MB")
    if missing:
        print("Missing (silent placeholders used):", ", ".join(missing))
    if not 600 <= total <= 900:
        print("WARNING: the course requires 10–15 minutes.")


if __name__ == "__main__":
    main()
