"""Assemble the presentation video: slides + Databricks screenshots + demo recording + synthetic narration.

The narration text lives in media/narration/README.md (parts S01 … S15b over the slides, D1 … D5 over the demo).
Each part is read by a team member and saved as media/narration/<part>.m4a (or .wav / .mp3 / .aiff). For a
preview before the recordings exist, ``--tts VOICE`` fills the missing parts with macOS text-to-speech.

Demo: media/narration/DEMO.(mov|mp4) is a silent screen recording. media/narration/demo_timing.json gives the
second at which each demo part starts, e.g. {"D1": 0, "D2": 38, "D3": 95, "D4": 120, "D5": 150}. When a part's
narration is longer than its stretch of video, the last frame is held until the narration ends. Without a
recording, the demo parts are spoken over the "Live demo" slide (useful as a preview).

Output: media/recordings/DefectLens_video.mp4 (1920x1080, H.264, AAC).

Usage:  python scripts/build_video.py --slides media/build/slides [--tts Daniel --rate 150]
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
BUILD = ROOT / "media" / "build"
W, H, FPS = 1920, 1080, 30
TAIL = 0.7  # seconds of silence after each part
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
VSCALE = (
    f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=white,"
    f"setsar=1,fps={FPS},format=yuv420p"
)

# (narration part, [(image, share of the part's duration), ...]); "DEMO" is the screen recording with D1–D5.
PLAN = [
    ("S01", [("slide-01", 1.0)]),
    ("S02", [("slide-02", 1.0)]),
    ("S03", [("slide-03", 1.0)]),
    ("S04", [("slide-04", 1.0)]),
    ("S05", [("slide-05", 1.0)]),
    ("S06", [("slide-06", 1.0)]),
    ("S07", [("slide-07", 1.0)]),
    ("S08", [("slide-08", 1.0)]),
    (
        "S09",
        [("slide-09", 0.45), ("shot:databricks_job_graph_success", 0.3), ("shot:databricks_registry_smoke_test", 0.25)],
    ),
    ("S10", [("slide-10", 1.0)]),
    ("S11", [("slide-11", 1.0)]),
    ("S12", [("slide-12", 1.0)]),
    ("S13", [("slide-13", 1.0)]),
    ("SILENT:2.5", [("slide-14", 1.0)]),
    ("DEMO", []),
    ("S15a", [("slide-15", 1.0)]),
    ("S15b", [("slide-15", 1.0)]),
]
DEMO_PARTS = ["D1", "D2", "D3", "D4", "D5"]


def run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode:
        raise RuntimeError(f"{cmd[0]} failed:\n{res.stderr[-2000:]}")


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def script_parts() -> dict[str, str]:
    text = (NARR / "README.md").read_text()
    return {
        m.group(1): m.group(2).strip() for m in re.finditer(r"\*\*((?:S\d+[ab]?)|(?:D\d)) ·[^*]*\*\*\n> (.+?)\n", text)
    }


def collect_audio(parts: dict[str, str], voice: str | None, rate: int) -> tuple[dict[str, Path], list[str]]:
    """Use each part's recording; fill missing parts with text-to-speech if a voice is given."""
    out = BUILD / "tts"
    out.mkdir(parents=True, exist_ok=True)
    audio, synthetic = {}, []
    for name, text in parts.items():
        rec = next(
            (NARR / f"{name}{e}" for e in (".m4a", ".wav", ".mp3", ".aiff") if (NARR / f"{name}{e}").exists()), None
        )
        if rec is None:
            if voice is None:
                raise SystemExit(f"No recording for {name} (media/narration/{name}.m4a); pass --tts for a preview.")
            rec = out / f"{name}.aiff"
            run(["say", "-v", voice, "-r", str(rate), "-o", str(rec), text])
            synthetic.append(name)
        audio[name] = rec
    return audio, synthetic


def image_path(name: str, slides: Path) -> Path:
    return SHOTS / f"{name[5:]}.png" if name.startswith("shot:") else slides / f"{name}.png"


def still_clip(images, audio: Path | None, seconds: float, slides: Path, out: Path, caption: str | None = None) -> None:
    """Show the images for their shares of ``seconds`` with the audio (or silence) underneath."""
    inputs, filters, labels = [], [], []
    for i, (name, share) in enumerate(images):
        inputs += [
            "-loop",
            "1",
            "-framerate",
            str(FPS),
            "-t",
            f"{seconds * share:.3f}",
            "-i",
            str(image_path(name, slides)),
        ]
        filters.append(f"[{i}:v]{VSCALE}[v{i}]")
        labels.append(f"[v{i}]")
    vout = "[vc]" if caption else "[v]"
    filters.append("".join(labels) + f"concat=n={len(images)}:v=1:a=0{vout}")
    if caption:
        filters.append(
            f"[vc]drawtext=fontfile={FONT}:text='{caption}':fontsize=26:fontcolor=white:"
            f"box=1:boxcolor=black@0.55:boxborderw=12:x=(w-text_w)/2:y=h-70[v]"
        )
    n = len(images)
    if audio is not None:
        inputs += ["-i", str(audio)]
        filters.append(f"[{n}:a]aresample=48000,aformat=channel_layouts=stereo,apad=whole_dur={seconds:.3f}[a]")
    else:
        inputs += ["-f", "lavfi", "-t", f"{seconds:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        filters.append(f"[{n}:a]anull[a]")
    run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-tune",
            "stillimage",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-t",
            f"{seconds:.3f}",
            str(out),
        ]
    )


def demo_segment(src: Path, start: float, end: float | None, audio: Path, out: Path) -> float:
    """Cut [start, end) from the silent demo, hold the last frame if the narration runs longer, add the narration."""
    narr = duration(audio) + TAIL
    seg = (end - start) if end is not None else max(duration(src) - start, 0.1)
    total = max(seg, narr)
    hold = total - seg
    vf = f"{VSCALE.replace('color=white', 'color=black')},tpad=stop_mode=clone:stop_duration={hold:.3f}"
    cut = ["-ss", f"{start:.3f}"] + (["-t", f"{seg:.3f}"] if end is not None else [])
    run(
        [
            "ffmpeg",
            "-y",
            *cut,
            "-i",
            str(src),
            "-i",
            str(audio),
            "-filter_complex",
            f"[0:v]{vf}[v];[1:a]aresample=48000,aformat=channel_layouts=stereo,apad=whole_dur={total:.3f}[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-t",
            f"{total:.3f}",
            str(out),
        ]
    )
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", type=Path, required=True, help="folder with slide-01.png … rendered from the deck")
    ap.add_argument("--tts", default=None, help="macOS voice for parts not yet recorded (preview only)")
    ap.add_argument("--rate", type=int, default=150, help="speaking rate, words per minute")
    ap.add_argument("--out", type=Path, default=ROOT / "media" / "recordings" / "DefectLens_video.mp4")
    args = ap.parse_args()

    clips_dir = BUILD / "clips"
    shutil.rmtree(clips_dir, ignore_errors=True)
    clips_dir.mkdir(parents=True)
    parts = script_parts()
    missing = [p for p, _ in PLAN if p[0] == "S" and not p.startswith("SILENT") and p not in parts] + [
        d for d in DEMO_PARTS if d not in parts
    ]
    if missing:
        raise SystemExit(f"Missing narration parts in media/narration/README.md: {missing}")
    audio, synthetic = collect_audio(parts, args.tts, args.rate)

    demo_src = next((NARR / f"DEMO{e}" for e in (".mov", ".mp4", ".m4v") if (NARR / f"DEMO{e}").exists()), None)
    timing_file = NARR / "demo_timing.json"
    clips, timeline, t = [], [], 0.0
    for k, (part, images) in enumerate(PLAN):
        if part == "DEMO":
            if demo_src and timing_file.exists():
                timing = json.loads(timing_file.read_text())
                starts = [float(timing[d]) for d in DEMO_PARTS]
                for j, d in enumerate(DEMO_PARTS):
                    out = clips_dir / f"{k:02d}_{d}.mp4"
                    end = starts[j + 1] if j + 1 < len(starts) else None
                    secs = demo_segment(demo_src, starts[j], end, audio[d], out)
                    clips.append(out)
                    timeline.append((d, t, secs))
                    t += secs
            else:
                for d in DEMO_PARTS:  # preview: demo narration over the "Live demo" slide
                    out = clips_dir / f"{k:02d}_{d}.mp4"
                    secs = duration(audio[d]) + TAIL
                    still_clip([("slide-14", 1.0)], audio[d], secs, args.slides, out)
                    clips.append(out)
                    timeline.append((d + " (no recording yet)", t, secs))
                    t += secs
            continue
        out = clips_dir / f"{k:02d}_{part.replace(':', '')}.mp4"
        if part.startswith("SILENT:"):
            secs = float(part.split(":")[1])
            still_clip(images, None, secs, args.slides, out)
        else:
            secs = duration(audio[part]) + TAIL
            caption = "PREVIEW - placeholder voice" if synthetic else None
            still_clip(images, audio[part], secs, args.slides, out, caption)
        clips.append(out)
        timeline.append((part, t, secs))
        t += secs

    lst = clips_dir / "list.txt"
    lst.write_text("".join(f"file '{c.as_posix()}'\n" for c in clips))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(args.out),
        ]
    )

    for part, start, secs in timeline:
        print(f"{int(start // 60):2d}:{start % 60:04.1f}  {part:24s} {secs:5.1f} s")
    total = duration(args.out)
    print(
        f"\nWrote {args.out.relative_to(ROOT)}: {int(total // 60)} min {total % 60:.0f} s, "
        f"{args.out.stat().st_size / 1e6:.0f} MB"
    )
    if synthetic:
        print(f"Placeholder voice used for: {', '.join(synthetic)}")
    if not 600 <= total <= 900:
        print("NOTE: the course requires 10–15 minutes in total.")


if __name__ == "__main__":
    main()
