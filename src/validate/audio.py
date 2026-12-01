"""Area 2: audio of the final file + voice/music stems."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal

from src.audio_analysis import SR, find_tonal_peaks, frame_db, noise_spectrum
from src.validate.core import Ctx, decode_audio, fmt_t, rule, runs

rule("AUD-001", "warn", "Integrated loudness near the target", "audio.target_lufs +- lufs_tol",
     "`audio <ep>` re-normalises the voice; for the final mix adjust music.level_lufs", "audio")
rule("AUD-002", "warn", "Loudness range (LRA) not too wide", "lra_max",
     "`audio <ep> --preset natural` (compressor) and keep music.level_lufs steady", "audio")
rule("AUD-003", "error", "True peak below the ceiling", "true_peak_max dBTP",
     "lower the level: `audio <ep>` (limiter) or music.level_lufs", "music")
rule("AUD-004", "error", "No digital clipping (samples at full scale)", "clip_runs_max",
     "the source is clipped: re-record, or `audio <ep>` limiter; lower music.level_lufs", "music")
rule("AUD-005", "warn", "Short-term loudness stays within a band around the target", "short_term_span",
     "uneven voice level: `audio <ep>`; loud/quiet music: music.level_lufs", "audio")
rule("AUD-006", "warn", "No long silence in the middle", "silence_max seconds",
     "shorten the pause (`audio <ep>` max_pause) or cover it with a beat", "audio")
rule("AUD-007", "warn", "Noise floor far below the voice", "noise_floor_max_db (rel. p90)",
     "`audio <ep> --preset podcast`; if still noisy, re-record in a quieter room", "audio")
rule("AUD-008", "warn", "No residual tone (hum/whine) in the quiet frames", "hum_prominence_db",
     "`audio <ep>` finds and notches the line; force it with audio.notch: [Hz]", "audio")
rule("AUD-009", "warn", "Voice keeps its bandwidth (no 'radio' sound)", "radio_band_loss_db",
     "use `audio <ep> --preset natural` or gentle: less denoise", "audio")
rule("AUD-010", "error", "Music well below the voice during speech", "music_vs_voice_max_db",
     "lower music.level_lufs (`music <ep>`) and render", "music")
rule("AUD-011", "warn", "No audible pumping in the music duck", "pump_swings_per_min",
     "raise music.hold / release in config, `music <ep>`", "music")
rule("AUD-012", "error", "Music licence is CC0/public domain/original, or credited", "licence",
     "pick `music --source synth|library` or credit the author in the description", "music")
rule("AUD-013", "error", "Intro/outro cards present and with sound", "lead_rms_min_db",
     "`brand render-cards --force` then render", "render")


def _ebur(video: Path) -> tuple[dict[str, float], list[tuple[float, float]]]:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(video), "-vn", "-af",
                        "ebur128=peak=true:framelog=verbose", "-f", "null", "-"],
                       capture_output=True, text=True, check=False)
    err = r.stderr or ""
    st = [(float(a), float(b)) for a, b in re.findall(r"t:\s*([0-9.]+)\s.*?S:\s*(-?[0-9.]+)", err)]
    summ = err[err.rfind("Summary:"):] if "Summary:" in err else ""

    def num(label: str) -> float | None:
        m = re.search(rf"{label}:\s*(-?[0-9.]+)", summ)
        return float(m.group(1)) if m else None
    return {"I": num("I"), "LRA": num("LRA"), "peak": num("Peak")}, st  # type: ignore[dict-item]


def _band_levels(x: np.ndarray, voiced: np.ndarray) -> dict[str, float]:
    n = int(SR * 0.05)
    fr = x[: x.size // n * n].reshape(-1, n)[voiced[: x.size // n]]
    if not len(fr):
        return {}
    f, p = signal.welch(fr.reshape(-1), SR, nperseg=2048)
    out = {}
    for lo, hi in ((200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 6400)):
        m = (f >= lo) & (f < hi)
        out[f"{lo}-{hi}"] = 10 * np.log10(max(p[m].sum(), 1e-20))
    ref = 10 * np.log10(max(p[(f >= 200) & (f < 4000)].sum(), 1e-20))
    return {k: v - ref for k, v in out.items()}


def check(c: Ctx) -> None:
    v = c.v
    has_video = c.video.is_file()
    if has_video:
        tgt = float((c.cfg.get("audio") or {}).get("target_lufs", -16.0))
        loud, st = _ebur(c.video)
        if loud["I"] is not None and abs(loud["I"] - tgt) > float(v["lufs_tol"]):
            c.emit("AUD-001", f"integrated {loud['I']:.1f} LUFS, target {tgt:.0f}", lufs=loud["I"])
        if loud["LRA"] is not None and loud["LRA"] > float(v["lra_max"]):
            c.emit("AUD-002", f"LRA {loud['LRA']:.1f} LU > {v['lra_max']}")
        if loud["peak"] is not None and loud["peak"] > float(v["true_peak_max"]):
            c.emit("AUD-003", f"true peak {loud['peak']:.1f} dBTP > {v['true_peak_max']}",
                   fix={"action": "music", "level_lufs": round(
                       float(c.music.get("level_lufs") or -29) - 3, 1)})
        if st:
            s = np.array([b for t, b in st if t > 3.0 and b > -60])
            if s.size > 20:
                lo, hi = v["short_term_span"]
                p95, p5 = float(np.percentile(s, 95)), float(np.percentile(s, 5))
                if p95 > tgt + hi or p5 < tgt + 3 * lo:
                    c.emit("AUD-005", f"short-term loudness p5 {p5:.1f} / p95 {p95:.1f} LUFS "
                                      f"around the {tgt:.0f} target")
        x48 = decode_audio(c.video, 48000)
        hot = np.abs(x48) >= 0.99
        bad = [(a, b) for a, b in runs(hot) if b - a >= 3]
        if len(bad) > int(v["clip_runs_max"]):
            c.emit("AUD-004", f"{len(bad)} clipped run(s), first at {fmt_t(bad[0][0] / 48000)}",
                   t=bad[0][0] / 48000, runs=len(bad))
        # silence in the middle
        x = c.pcm()
        db = frame_db(x)
        for a, b in runs(db < -50):
            t0, t1 = a * 0.05, b * 0.05
            if t1 - t0 > float(v["silence_max"]) and t0 > c.lead + 0.5 and t1 < c.video_dur - 2.0:
                c.emit("AUD-006", f"silence {fmt_t(t0)}-{fmt_t(t1)} ({t1 - t0:.1f}s)", t=t0,
                       beat=c.beat_at(t0 + 0.1))
        # intro / outro with sound
        if c.lead > 0.5:
            r = 20 * np.log10(max(float(np.sqrt(np.mean(x[: int(c.lead * SR)] ** 2))), 1e-7))
            if r < float(v["lead_rms_min_db"]):
                c.emit("AUD-013", f"intro ({c.lead:.1f}s) is silent ({r:.0f} dBFS)", t=0.0)
        if c.tail > 0.5:
            r = 20 * np.log10(max(float(np.sqrt(np.mean(x[-int(c.tail * SR):] ** 2))), 1e-7))
            if r < float(v["lead_rms_min_db"]):
                c.emit("AUD-013", f"outro ({c.tail:.1f}s) is silent ({r:.0f} dBFS)",
                       t=c.video_dur - c.tail)
    else:
        c.skip("AUD: final video missing (loudness/clipping/silence skipped)")
    _voice(c)
    _music(c)


def _voice(c: Ctx) -> None:
    v = c.v
    vp = c.voice
    if not vp.is_file():
        c.skip("AUD-007..009: no voice file")
        return
    x = c.pcm(vp)
    if x.size < SR * 2:
        return
    db = frame_db(x)
    live = db[db > -100]
    if live.size < 20:
        return
    floor, top = float(np.percentile(live, 10)), float(np.percentile(live, 90))
    rel = floor - top
    if rel > float(v["noise_floor_max_db"]):
        c.emit("AUD-007", f"noise floor {rel:.0f} dB under the voice (limit {v['noise_floor_max_db']})",
               rel_db=round(rel, 1))
    try:
        f, pdb, _ = noise_spectrum(x)
        peaks = [p for p in find_tonal_peaks(f, pdb, min_prom=float(v["hum_prominence_db"]))]
    except (ValueError, IndexError):
        peaks = []
    if peaks:
        p = peaks[0]
        c.emit("AUD-008", f"residual tone at {p['freq_hz']:.0f} Hz (+{p['prominence_db']:.0f} dB over "
                          f"the local floor)", freq_hz=p["freq_hz"], fix={
                              "action": "audio", "notch": [p["freq_hz"]]})
    origs = sorted((c.ep / "raw").glob("voiceover.orig.*"))
    if origs and origs[0].is_file():
        o = decode_audio(origs[0], SR)
        co, cc = frame_db(o), db
        bo = _band_levels(o, co >= max(np.percentile(co[co > -100], 60), -60))
        bc = _band_levels(x, cc >= max(np.percentile(live, 60), -60))
        loss = {k: bo[k] - bc[k] for k in bo if k in bc}
        if loss:
            k = max(loss, key=lambda z: loss[z])
            if loss[k] > float(v["radio_band_loss_db"]):
                c.emit("AUD-009", f"band {k} Hz lost {loss[k]:.1f} dB vs the original (radio sound)",
                       band=k, loss_db=round(loss[k], 1),
                       fix={"action": "audio", "preset": "gentle", "denoise_strength": 0.4})
    else:
        c.skip("AUD-009: no raw/voiceover.orig.* to compare")


def _music(c: Ctx) -> None:
    v = c.v
    m = c.music
    ducked = c.work / "music_ducked.wav"
    pooled = None
    if ducked.is_file() and c.voice.is_file():
        vx, mx = c.pcm(c.voice), c.pcm(ducked)
        off = int(c.lead * SR)
        mx = mx[off:off + vx.size]
        n = min(vx.size, mx.size) // 800 * 800
        if n > 0:
            vf, mf = vx[:n].reshape(-1, 800), mx[:n].reshape(-1, 800)
            vdb = 10 * np.log10(np.maximum((vf ** 2).mean(1), 1e-12))
            sp = vdb > np.percentile(vdb, 60) - 6
            if sp.any():
                pooled = 10 * np.log10(max(float((mf[sp] ** 2).sum()), 1e-12)
                                       / max(float((vf[sp] ** 2).sum()), 1e-12))
            # pumping: count big gain swings of the ducked music envelope (2 s smoothing off)
            n2 = n // 4000 * 4000
            env = 10 * np.log10(np.maximum((mx[:n2].reshape(-1, 4000) ** 2).mean(1), 1e-12))
            env = env[env > env.max() - 40]
            if env.size > 10:
                d = np.diff(env)
                swings = int(((np.abs(d) > 6)).sum())
                rate = swings / max(n / SR / 60, 1e-6)
                if rate > float(v["pump_swings_per_min"]):
                    c.emit("AUD-011", f"music level jumps >6 dB {swings}x ({rate:.0f}/min)",
                           swings=swings)
    elif (c.qa.get("music") or {}).get("music_vs_voice_db_pooled") is not None:
        pooled = float(c.qa["music"]["music_vs_voice_db_pooled"])
    if pooled is not None:
        if pooled > float(v["music_vs_voice_max_db"]):
            hi = pooled > -10
            c.emit("AUD-010", f"music is {pooled:.1f} dB vs the voice in speech "
                              f"(limit {v['music_vs_voice_max_db']})", sev="error" if hi else "warn",
                   db=round(pooled, 1), fix={"action": "music", "level_lufs": round(
                       float(m.get("level_lufs") or -29) - (pooled - float(v["music_vs_voice_max_db"])) - 2, 1)})
    elif m:
        c.skip("AUD-010: no music stems/QA to measure the ratio")
    if m:
        lic = str(m.get("license") or "").lower()
        free = bool(m.get("free_license")) or any(k in lic for k in ("cc0", "public domain", "original", "pd"))
        needs_credit = lic.startswith("cc-by") or "cc by" in lic or "attribution" in lic
        desc = ""
        dp = c.out / "description.txt"
        if dp.is_file():
            desc = dp.read_text(encoding="utf-8", errors="ignore").lower()
        if not lic or (not free and not needs_credit):
            c.emit("AUD-012", f"music licence {m.get('license')!r} is not CC0/PD/original",
                   title=m.get("title"))
        elif needs_credit and (str(m.get("author") or "x").lower() not in desc):
            c.emit("AUD-012", f"music licence {m.get('license')!r} needs a credit for "
                              f"{m.get('author')!r} in the description",
                   fix={"action": "regen_package"})
