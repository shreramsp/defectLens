"""Assemble the presentation video: slides + Databricks screenshots + demo recording + synthetic narration.

The narration text lives in media/narration/README.md (parts S01 … S15b over the slides, D1 … D5 over the demo).
Each part is spoken by an AI voice: ``--voice gemini:<voice id>`` (Gemini text-to-speech, needs GEMINI_API_KEY;
each part is cached in media/build/tts/ by its text and voice) or ``--voice say:<name>`` (macOS, for quick
previews). A recording saved as media/narration/<part>.m4a (or .wav / .mp3) takes precedence over the AI voice.

Demo: media/narration/DEMO.(mov|mp4) is a silent screen recording. media/narration/demo_timing.json gives, in the
recording's own seconds: "parts" (when each demo part starts), "cuts" (idle stretches to drop), "crop" (w, h, x, y:
removes the browser's address and bookmarks bars) and "blur" (t0, t1, x, y, w, h: hides private details such as a
file picker). When a part's narration is longer than its stretch of video, the last frame is held until it ends.
Without a recording, the demo parts are spoken over the "Live demo" slide (useful as a preview).

Output: media/recordings/DefectLens_video.mp4 (1920x1080, H.264, AAC).

Usage:  python scripts/build_video.py --slides media/build/slides --voice gemini:en-in-podcaster-3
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
    ("S02b", [("slide-03", 1.0)]),
    ("S03", [("slide-04", 1.0)]),
    ("S04", [("slide-05", 1.0)]),
    ("S05", [("slide-06", 1.0)]),
    ("S06", [("slide-07", 1.0)]),
    ("S07", [("slide-08", 1.0)]),
    ("S08", [("slide-09", 1.0)]),
    (
        "S09",
        [("slide-10", 0.45), ("shot:databricks_job_graph_success", 0.3), ("shot:databricks_registry_smoke_test", 0.25)],
    ),
    ("S10", [("slide-11", 1.0)]),
    ("S11", [("slide-12", 1.0)]),
    ("S12", [("slide-13", 1.0)]),
    ("S13", [("slide-14", 1.0)]),
    ("S13b", [("slide-15", 1.0)]),
    ("SILENT:2.5", [("slide-16", 1.0)]),
    ("DEMO", []),
    ("S15a", [("slide-17", 1.0)]),
    ("S15b", [("slide-17", 1.0)]),
]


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
    text = text.replace("[", "").replace("]", "")
    return {
        m.group(1): m.group(2).strip() for m in re.finditer(r"\*\*((?:S\d+[ab]?)|(?:D\d)) ·[^*]*\*\*\n> (.+?)\n", text)
    }


def gemini_tts(text: str, voice: str, out: Path, model: str = "gemini-3.8-flash-tts") -> None:
    """One request per part; the API returns a 24 kHz mono WAV."""
    import base64
    import os
    import urllib.request

    body = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=300))
            out.write_bytes(base64.b64decode(d["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]))
            usage = d.get("usageMetadata", {})
            with open(BUILD / "tts" / "usage.jsonl", "a") as log:
                log.write(json.dumps({"part": out.stem, "voice": voice, "model": model, **usage}) + "\n")
            return
        except Exception as err:  # noqa: BLE001 - retry transient API errors
            if attempt == 2:
                raise RuntimeError(f"Gemini TTS failed for {out.stem}: {err}") from err


def collect_audio(parts: dict[str, str], voice: str | None) -> tuple[dict[str, Path], list[str]]:
    """Use a part's recording if there is one; otherwise speak it with the AI voice (cached by text and voice)."""
    import hashlib

    out = BUILD / "tts"
    out.mkdir(parents=True, exist_ok=True)
    audio, synthetic = {}, []
    for name, text in parts.items():
        rec = next((NARR / f"{name}{e}" for e in (".m4a", ".wav", ".mp3") if (NARR / f"{name}{e}").exists()), None)
        if rec is None:
            if voice is None:
                raise SystemExit(f"No recording for {name}; pass --voice gemini:<id> or --voice say:<name>.")
            engine, vid = voice.split(":", 1)
            tag = hashlib.sha1(f"{voice}|{text}".encode()).hexdigest()[:10]
            rec = out / f"{name}_{tag}.{'wav' if engine == 'gemini' else 'aiff'}"
            if not rec.exists():
                if engine == "gemini":
                    gemini_tts(text, vid, rec)
                else:
                    run(["say", "-v", vid, "-r", "150", "-o", str(rec), text])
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


def prepare_demo(src: Path, cfg: dict) -> Path:
    """Crop, blur and re-encode the raw recording once (1920x1080, 30 fps); cached in media/build/."""
    out = BUILD / "demo_clean.mp4"
    if out.exists() and out.stat().st_mtime > max(src.stat().st_mtime, (NARR / "demo_timing.json").stat().st_mtime):
        return out
    w, h, x, y = cfg["crop"]
    chain = f"[0:v]crop={w}:{h}:{x}:{y}"
    blurs = cfg.get("blur", [])
    if blurs:
        chain += f",split={len(blurs) + 1}[base]" + "".join(f"[b{i}]" for i in range(len(blurs))) + ";"
        cur = "[base]"
        for i, (t0, t1, bx, by, bw, bh) in enumerate(blurs):
            chain += f"[b{i}]crop={bw}:{bh}:{bx}:{by},boxblur=40:4[bl{i}];"
            chain += f"{cur}[bl{i}]overlay={bx}:{by}:enable='between(t,{t0},{t1})'[o{i}];"
            cur = f"[o{i}]"
        chain += f"{cur}"
    chain += f"scale={W}:{H},setsar=1,fps={FPS},format=yuv420p[v]"
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-filter_complex",
            chain,
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            str(out),
        ]
    )
    return out


def keep_intervals(start: float, end: float, cuts: list) -> list[tuple[float, float]]:
    """[start, end) minus the cut ranges."""
    pieces, t = [], start
    for a, b in sorted(cuts):
        if b <= t or a >= end:
            continue
        if a > t:
            pieces.append((t, a))
        t = max(t, b)
    if t < end:
        pieces.append((t, end))
    return pieces


def demo_segment(src: Path, pieces: list[tuple[float, float]], audio: Path, out: Path) -> float:
    """Join the kept pieces, hold the last frame if the narration runs longer, and add the narration."""
    narr = duration(audio) + TAIL
    seg = sum(b - a for a, b in pieces)
    total = max(seg, narr)
    hold = total - seg
    trims = "".join(f"[0:v]trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS[p{i}];" for i, (a, b) in enumerate(pieces))
    joined = "".join(f"[p{i}]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=0"
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-i",
            str(audio),
            "-filter_complex",
            f"{trims}{joined},tpad=stop_mode=clone:stop_duration={hold:.3f}[v];"
            f"[1:a]aresample=48000,aformat=channel_layouts=stereo,apad=whole_dur={total:.3f}[a]",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "21",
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
    ap.add_argument("--voice", default=None, help="gemini:<voice id> or say:<macOS voice> for parts not recorded")
    ap.add_argument("--out", type=Path, default=ROOT / "media" / "recordings" / "DefectLens_video.mp4")
    args = ap.parse_args()

    clips_dir = BUILD / "clips"
    shutil.rmtree(clips_dir, ignore_errors=True)
    clips_dir.mkdir(parents=True)
    parts = script_parts()
    demo_parts = sorted(p for p in parts if p.startswith("D"))
    timing_path = NARR / "demo_timing.json"
    if timing_path.exists():
        demo_parts = sorted(json.loads(timing_path.read_text())["parts"])
    missing = [p for p, _ in PLAN if p[0] == "S" and not p.startswith("SILENT") and p not in parts] + [
        d for d in demo_parts if d not in parts
    ]
    if missing:
        raise SystemExit(f"Missing narration parts in media/narration/README.md: {missing}")
    audio, synthetic = collect_audio(parts, args.voice)

    demo_src = next((NARR / f"DEMO{e}" for e in (".mov", ".mp4", ".m4v") if (NARR / f"DEMO{e}").exists()), None)
    timing_file = NARR / "demo_timing.json"
    clips, timeline, t = [], [], 0.0
    for k, (part, images) in enumerate(PLAN):
        if part == "DEMO":
            if demo_src and timing_file.exists():
                cfg = json.loads(timing_file.read_text())
                clean = prepare_demo(demo_src, cfg)
                order = sorted(cfg["parts"], key=cfg["parts"].get)
                starts = [float(cfg["parts"][d]) for d in order] + [duration(demo_src)]
                for j, d in enumerate(order):
                    out = clips_dir / f"{k:02d}_{d}.mp4"
                    pieces = keep_intervals(starts[j], starts[j + 1], cfg.get("cuts", []))
                    secs = demo_segment(clean, pieces, audio[d], out)
                    clips.append(out)
                    timeline.append((d, t, secs))
                    t += secs
            else:
                for d in demo_parts:  # preview: demo narration over the "Live demo" slide
                    out = clips_dir / f"{k:02d}_{d}.mp4"
                    secs = duration(audio[d]) + TAIL
                    still_clip([("slide-16", 1.0)], audio[d], secs, args.slides, out)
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
            caption = "Narration by an AI-generated voice" if (part == "S01" and synthetic) else None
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
            str(BUILD / "joined.mp4"),
        ]
    )
    joined_secs = duration(BUILD / "joined.mp4")
    # Final pass: even loudness across parts (EBU R128) and a short fade in and out.
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(BUILD / "joined.mp4"),
            "-vf",
            f"fade=t=in:st=0:d=0.6,fade=t=out:st={joined_secs - 1.2:.3f}:d=1.2",
            "-af",
            f"loudnorm=I=-16:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.4,afade=t=out:st={joined_secs - 1.2:.3f}:d=1.2",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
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
        print(f"AI voice ({args.voice}) used for {len(synthetic)} parts")
    if not 600 <= total <= 900:
        print("NOTE: the course requires 10–15 minutes in total.")


if __name__ == "__main__":
    main()
