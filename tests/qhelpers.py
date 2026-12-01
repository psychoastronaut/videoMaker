"""Synthetic 'good' episode for the validators plus defect injectors (ffmpeg/PIL/numpy only)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DUR, NB = 640, 360, 30, 36.0, 9
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NOUNS = ["board", "servo", "scope", "cable", "bench", "motor", "laser", "lathe", "vise"]
SENTENCES = [
    "First we place the board on the clean table.",
    "Then the servo turns the small arm slowly.",
    "The scope shows a steady green signal today.",
    "A thin cable carries power across the room.",
    "Next the bench holds every tool within reach.",
    "The motor spins up without any noise.",
    "Now the laser marks the metal part.",
    "The lathe cuts brass for version two.",
    "Finally the vise keeps everything perfectly still.",
]
TEMPLATES = ["fullscreen_clip", "punch_in_emphasis", "fullscreen_clip", "split_schematic",
             "fullscreen_clip", "cutout_callout", "punch_in_emphasis", "fullscreen_clip",
             "punch_in_emphasis"]
SOURCES = ["testsrc2", "testsrc", "mandelbrot", "gradients", "sierpinski", "testsrc2", "testsrc",
           "gradients", "mandelbrot"]
CFG: dict[str, Any] = {
    "pipeline": {"resolution": {"width": W, "height": H}, "fps": FPS},
    "audio": {"target_lufs": -16.0}, "package": {"enabled": True}, "theme": "default",
    "validate": {"bitrate_kbps": [20, 30000], "frame_samples": 9},
}


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def write_wav(path: Path, x: np.ndarray, sr: int = 48000) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def speech_like(seconds: float = DUR, sr: int = 48000, seed: int = 1) -> np.ndarray:
    """Harmonic 'voice' with a 3.5 Hz syllable envelope, a pause after every 4 s beat, tiny noise."""
    t = np.arange(int(seconds * sr)) / sr
    f0 = 125 + 12 * np.sin(2 * np.pi * 0.4 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = np.abs(np.sin(np.pi * 3.5 * t)) ** 0.5
    env *= ((t % 4.0) > 0.3) & ((t % 4.0) < 3.6)
    rng = np.random.default_rng(seed)
    return 0.25 * x * env + rng.normal(0, 3e-4, t.size)


def lufs(path: Path) -> float:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128",
                        "-f", "null", "-"], capture_output=True, text=True, check=False)
    m = re.findall(r"I:\s*(-?[0-9.]+) LUFS", r.stderr)
    return float(m[-1])


def png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (1280, 720)) -> None:
    rng = np.random.default_rng(sum(color))
    a = (np.array(color, np.float32) + rng.normal(0, 25, (size[1], size[0], 3))).clip(0, 255)
    Image.fromarray(a.astype(np.uint8)).save(path)


def make_video(out: Path, audio: Path, tmp: Path, *, vf: str | None = None, af: str | None = None,
               size: tuple[int, int] = (W, H), faststart: bool = True) -> None:
    parts = []
    for i, src in enumerate(SOURCES):
        p = tmp / f"p{i}.mp4"
        extra = f",hue=h={i * 37}" if src in ("testsrc2", "testsrc", "gradients") else ""
        run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", "4", "-i",
             f"{src}=s={W}x{H}:r={FPS}", "-vf", f"format=yuv420p{extra}", "-c:v", "libx264",
             "-preset", "ultrafast", "-crf", "23", "-g", "30", "-pix_fmt", "yuv420p", str(p)])
        parts.append(p)
    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    vid = tmp / "video.mp4"
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst)]
    if vf:
        cmd += ["-vf", vf + f",scale={size[0]}:{size[1]},format=yuv420p"]
    elif size != (W, H):
        cmd += ["-vf", f"scale={size[0]}:{size[1]}"]
    run(cmd + ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p", str(vid)])
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(vid), "-i", str(audio)]
    if af:
        cmd += ["-af", af]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"]
    if faststart:
        cmd += ["-movflags", "+faststart"]
    run(cmd + [str(out)])


def thumbs(out: Path) -> None:
    fnt = ImageFont.truetype(FONT, 150)
    specs = [("TESTS", (20, 30, 90), (255, 255, 255), "left"), ("ONE", (150, 20, 20), (255, 255, 255), "diag"),
             ("WRONG", (250, 200, 0), (10, 10, 10), "check")]
    for i, (text, bg, fg, pat) in enumerate(specs, 1):
        im = Image.new("RGB", (1280, 720), bg)
        d = ImageDraw.Draw(im)
        if pat == "left":
            d.rectangle([0, 0, 380, 720], fill=(240, 240, 255))
        elif pat == "diag":
            d.polygon([(0, 720), (1280, 0), (1280, 720)], fill=(40, 40, 40))
        else:
            for x in range(0, 1280, 160):
                for y in range(0, 720, 160):
                    if (x // 160 + y // 160) % 2:
                        d.rectangle([x, y, x + 160, y + 160], fill=(255, 255, 255))
        d.rectangle([0, 560, 1280, 720], fill=(0, 0, 0))
        d.rectangle([0, 0, 1280, 60], fill=(255, 255, 255))
        d.text((640, 360), text, font=fnt, fill=fg, anchor="mm", stroke_width=10,
               stroke_fill=(0, 0, 0) if fg[0] > 128 else (255, 255, 255))
        im.save(out / f"thumb_{i}.jpg", quality=88)


def make_episode(root: Path, name: str = "ep-q") -> Path:
    """Build a clean episode under root/name; every validator should pass on it."""
    ep = root / name
    raw, work, out = ep / "raw", ep / "work", ep / "out"
    for d in (raw / "images", raw / "clips", raw / "schematics", work, out):
        d.mkdir(parents=True, exist_ok=True)
    ids = [("clip_" if i in (5, 6) else "image_") + n for i, n in enumerate(NOUNS)]
    spare = ["image_spare_anvil", "image_spare_gear", "image_spare_wrench"]
    assets: list[dict[str, Any]] = []
    rows = ["| file | URL | licence | author |", "|---|---|---|---|"]
    for k, aid in enumerate(ids + spare + ["schematic_loop"]):
        kind = aid.split("_")[0]
        sub = {"image": "images", "clip": "clips", "schematic": "schematics"}[kind]
        fp = raw / sub / f"{aid.split('_', 1)[1]}.png"
        png(fp, (40 + 20 * k, 90 + 9 * k, 200 - 12 * k))
        word = aid.split("_", 1)[1].replace("spare_", "")
        assets.append({"id": aid, "filepath": str(fp), "asset_type": kind, "filename": fp.name,
                       "duration": 12.0 if kind == "clip" else None, "width": 1280, "height": 720,
                       "fps": None, "aspect_ratio": 1.777, "description":
                       f"{kind} | {word} | photo of a {word}" if kind != "schematic"
                       else "schematic | loop | control loop diagram", "tags": [word],
                       "crop_box": None, "shake_score": 0.0})
        rows.append(f"| {sub}/{fp.name} | https://example.org/{aid} | CC0 | Test Author |")
    (raw / "SOURCES.md").write_text("\n".join(rows) + "\n")
    (work / "local_assets.json").write_text(json.dumps({"assets": assets, "skipped": []}))
    beats, words = [], []
    for i in range(NB):
        s, e = i * 4.0, (i + 1) * 4.0
        sent = SENTENCES[i]
        co = None
        if i in (1, 5):
            co = {1: "Small Arm", 5: "Without Any Noise"}[i]
        beats.append({
            "id": i, "start_time": s, "end_time": e, "duration": 4.0, "visual_template": TEMPLATES[i],
            "primary_source": "local", "source_id": ids[i],
            "overlay_asset": "schematic_loop" if TEMPLATES[i] == "split_schematic" else None,
            "callout_text": co, "tone": "normal", "beat_style": "normal", "match_score": 0.15,
            "transition": "none", "highlights": None})
        for j, w in enumerate(sent.split()):
            words.append({"word": " " + w, "start": round(s + 0.3 + 0.38 * j, 2),
                          "end": round(s + 0.3 + 0.38 * j + 0.34, 2)})
    (work / "scene_plan.json").write_text(json.dumps(
        {"episode_id": name, "beats": beats, "total_duration": DUR}))
    segs = [{"id": i, "start": i * 4.0, "end": i * 4.0 + 3.6, "text": SENTENCES[i],
             "words": [w for w in words if i * 4.0 <= w["start"] < (i + 1) * 4.0]} for i in range(NB)]
    (work / "transcript.json").write_text(json.dumps(
        {"full_text": " ".join(SENTENCES), "language": "en", "duration": DUR, "segments": segs,
         "synthetic": False}))
    (raw / "script.md").write_text("# Episode: Test\n\n" + "\n".join(SENTENCES) + "\n")
    voice = speech_like()
    write_wav(raw / "voiceover.wav", voice)
    t = np.arange(voice.size) / 48000
    music = 0.02 * np.sin(2 * np.pi * 220 * t)
    write_wav(work / "music_ducked.wav", music)
    (work / "music.json").write_text(json.dumps({
        "source": "synth", "title": "synth", "author": "videoMaker procedural synthesizer",
        "license": "original (generated)", "free_license": True, "lead": 0.0, "level_lufs": -29.0}))
    mix = work / "mix.wav"
    write_wav(mix, voice + music)
    g = 10 ** ((-16.0 - lufs(mix)) / 20)
    write_wav(mix, (voice + music) * g)
    tmp = work / "_tmp"
    tmp.mkdir()
    make_video(out / "final_cut.mp4", mix, tmp)
    shutil.rmtree(tmp)
    mix.unlink()
    (out / "qa_report.json").write_text(json.dumps({"expected_duration": DUR, "passed": True}))
    (out / "description.txt").write_text(
        "A short test episode.\n\nChapters\n0:00 Setup\n0:12 Servo and motor\n0:24 Laser and lathe\n\n"
        "Credits\nMedia - CC0: Test Author\nMusic: generated by the pipeline (original (generated)).\n\n"
        "Website: https://example.org\n")
    (out / "youtube_pack.md").write_text("# pack\n")
    (out / "tags.txt").write_text("test, engineering, workshop, servo")
    (out / "titles.md").write_text("1. **Three Servo Tests** (19)\n")
    thumbs(out)
    (out / "package_report.json").write_text(json.dumps({
        "titles_ranked": [{"title": "A Servo Turns The Small Arm", "chars": 27}],
        "thumbnails": [{"file": f"thumb_{i}.jpg", "checks": {"in_bounds": True, "min_font_px_at_170": 20}}
                       for i in (1, 2, 3)]}))
    return ep


def copy_episode(src: Path, dst_root: Path, name: str) -> Path:
    dst = dst_root / name
    shutil.copytree(src, dst)
    # absolute asset paths keep pointing at the template episode (read-only use)
    return dst


def edit_json(path: Path, fn: Any) -> None:
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))
