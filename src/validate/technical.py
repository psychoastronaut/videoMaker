"""Area 1: technical checks of the final file (probe + one decode pass)."""

from __future__ import annotations

import struct

import numpy as np

from src.validate.core import Ctx, fmt_t, rule, runs

rule("TEC-001", "error", "Video resolution equals pipeline.resolution", "exact",
     "re-render with the configured resolution (check pipeline.resolution)")
rule("TEC-002", "warn", "Frame rate equals validate.expect_fps", "exact", "set pipeline.fps and re-render")
rule("TEC-003", "error", "Video codec h264 and pix_fmt yuv420p (plays everywhere)", "h264 + yuv420p",
     "re-render with libx264 / pix_fmt yuv420p")
rule("TEC-004", "error", "Audio is AAC at validate.expect_audio_hz (48 kHz)", "aac, 48000",
     "check pipeline.audio_codec / audio_sample_rate and re-render")
rule("TEC-005", "warn", "Audio has 2 channels (stereo)", "2", "re-render; the mix should be stereo")
rule("TEC-006", "error", "Final duration equals the expected one (audio + intro/outro)", "duration_tol",
     "run `retime <ep>` (plan vs voice) then render", "retime")
rule("TEC-007", "warn", "Bitrate and file size are reasonable", "bitrate_kbps, size_mb_max",
     "adjust pipeline.crf / audio_bitrate and re-render")
rule("TEC-008", "warn", "MP4 has faststart (moov before mdat)", "moov first",
     "re-render (ffmpeg -movflags +faststart) or `ffmpeg -i f.mp4 -c copy -movflags +faststart g.mp4`")
rule("TEC-009", "error", "No black frames in the middle of the video", "black_max seconds",
     "the beat shows missing/black media: replace its asset", "replace_asset")
rule("TEC-010", "warn", "No frozen picture (diagrams exempt)", "freeze_max seconds",
     "a clip ended or the asset is still: replace it or shorten the beat", "replace_asset")
rule("TEC-011", "error", "No 1-frame flash/glitch", "flash_frames",
     "an unexpected transition or a broken frame: make the join a cut", "set_transition")
rule("TEC-012", "error", "Audio/video in sync (no drift)", "av_drift_max seconds",
     "re-render; if it persists, check the voice file with `audio <ep>`", "retime")
rule("TEC-013", "warn", "Cuts per minute inside the style profile", "pace_profile",
     "too many cuts: `polish <ep>` merges short beats; too few: add beats/media", "polish")
rule("TEC-014", "error", "Final video exists and has a video and an audio stream", "-",
     "run `render <ep>`", "render")


def _faststart(path) -> bool | None:
    try:
        with open(path, "rb") as f:
            pos = 0
            for _ in range(20):
                f.seek(pos)
                hdr = f.read(8)
                if len(hdr) < 8:
                    return None
                size, kind = struct.unpack(">I4s", hdr)
                if kind == b"moov":
                    return True
                if kind == b"mdat":
                    return False
                if size == 1:
                    size = struct.unpack(">Q", f.read(8))[0]
                if size < 8:
                    return None
                pos += size
    except OSError:
        return None
    return None


def check(c: Ctx) -> None:
    v = c.v
    if not c.video.is_file():
        c.emit("TEC-014", f"{c.video.name} not found", fix={"action": "render"})
        return
    vs, au = c.stream("video"), c.stream("audio")
    if not vs or not au:
        c.emit("TEC-014", "missing " + ("video" if not vs else "audio") + " stream",
               fix={"action": "render"})
        if not vs:
            return
    res = (c.cfg.get("pipeline") or {}).get("resolution") or {}
    w, h = int(res.get("width", 1920)), int(res.get("height", 1080))
    if (vs["width"], vs["height"]) != (w, h):
        c.emit("TEC-001", f"resolution {vs['width']}x{vs['height']}, expected {w}x{h}")
    if abs(c.fps - float(v["expect_fps"])) > 0.01:
        c.emit("TEC-002", f"frame rate {c.fps:.2f}, expected {v['expect_fps']}")
    if vs.get("codec_name") != "h264" or vs.get("pix_fmt") != "yuv420p":
        c.emit("TEC-003", f"codec {vs.get('codec_name')} / {vs.get('pix_fmt')}")
    if au:
        if au.get("codec_name") != "aac" or int(au.get("sample_rate", 0)) != int(v["expect_audio_hz"]):
            c.emit("TEC-004", f"audio {au.get('codec_name')} @ {au.get('sample_rate')} Hz")
        if int(au.get("channels", 0)) != 2:
            c.emit("TEC-005", f"{au.get('channels')} audio channel(s)")
    dur = c.video_dur
    exp = c.qa.get("expected_duration")
    if exp is None and c.plan_total and c.lead:
        exp = None  # intro/outro length unknown without the QA report
    if exp is None and not c.lead:
        exp = c.plan_total or None
    if exp is not None and abs(dur - float(exp)) > float(v["duration_tol"]):
        c.emit("TEC-006", f"duration {dur:.2f}s, expected {float(exp):.2f}s", t=dur,
               expected=round(float(exp), 2))
    elif exp is None:
        c.skip("TEC-006: no expected duration (run render to get qa_report.json)")
    size = c.video.stat().st_size
    kbps = size * 8 / max(dur, 1e-6) / 1000
    lo, hi = v["bitrate_kbps"]
    if not lo <= kbps <= hi or size > float(v["size_mb_max"]) * 1e6:
        c.emit("TEC-007", f"bitrate {kbps:.0f} kbps, {size / 1e6:.1f} MB (range {lo}-{hi} kbps)")
    if _faststart(c.video) is False:
        c.emit("TEC-008", "moov atom is after mdat: the video cannot start streaming")
    if au:
        vd, ad = float(vs.get("duration") or dur), float(au.get("duration") or dur)
        if abs(vd - ad) > float(v["av_drift_max"]):
            c.emit("TEC-012", f"video stream {vd:.2f}s vs audio stream {ad:.2f}s", t=min(vd, ad))
    _frames(c)


def _frames(c: Ctx) -> None:
    v, fps = c.v, c.fps
    f = c.tiny.astype(np.float32)
    n = len(f)
    if n < 3:
        return
    dur = c.video_dur
    mean = f.mean(axis=(1, 2))
    # black in the middle (fades at both ends, boot cards at the tail are fine)
    for a, b in runs((mean < 10) & (f.std(axis=(1, 2)) < 3)):
        t0, t1 = a / fps, b / fps
        if t0 < 0.15 or t1 > dur - 0.15 or t1 - t0 < float(v["black_max"]):
            continue
        if c.tail and t0 >= dur - c.tail - 0.1:
            continue
        c.emit("TEC-009", f"black picture {fmt_t(t0)}-{fmt_t(t1)}", t=t0, beat=c.beat_at(t0 + 0.05),
               until=round(t1, 2))
    # freeze: consecutive identical frames
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
    still = np.concatenate([[False], d < 0.02])
    static = c.static_spans
    for a, b in runs(still):
        t0, t1 = a / fps, b / fps
        if t1 - t0 < float(v["freeze_max"]) or mean[a] < 10:
            continue
        if any(t0 >= s - 0.3 and t1 <= e + 0.3 for s, e in static):
            continue
        c.emit("TEC-010", f"frozen picture {fmt_t(t0)}-{fmt_t(t1)} ({t1 - t0:.1f}s)", t=t0,
               beat=c.beat_at(t0 + 0.05))
    # one-frame flash: frame i far from i-1 and i+1 while those two agree
    fl = int(v["flash_frames"])
    if fl == 1:
        a, b, m = f[:-2], f[2:], f[1:-1]
        near = np.abs(a - b).mean(axis=(1, 2))
        far = np.minimum(np.abs(m - a).mean(axis=(1, 2)), np.abs(m - b).mean(axis=(1, 2)))
        hits = np.where((far > 25) & (near < far * 0.35))[0] + 1
        for i in hits[:5]:
            t = i / fps
            c.emit("TEC-011", f"1-frame flash at {fmt_t(t)}", t=t, beat=c.beat_at(t))
    # cut rate
    dd = np.concatenate([[0], d])
    cut_idx = np.where(dd > 9)[0]
    cuts = int(sum(1 for k, i in enumerate(cut_idx) if k == 0 or i - cut_idx[k - 1] > fps * 0.4))
    prof = (v["pace_profile"].get(str(c.cfg.get("theme", "default"))) or v["pace_profile"]["default"])
    cpm = cuts / max(dur / 60, 1e-6)
    if dur > 20 and not prof["min"] <= cpm <= prof["max"]:
        c.emit("TEC-013", f"{cpm:.1f} cuts/min, profile {prof['min']}-{prof['max']}",
               sev="warn", cuts=cuts, per_min=round(cpm, 1))

