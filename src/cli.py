"""CLI entry point for the videoMaker pipeline."""

from __future__ import annotations

import atexit
import contextlib
import itertools
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.common import (
    ENV_CONFIG,
    ENV_OFFLINE,
    authoring_signature,
    episode_dir,
    episodes_root,
    is_offline,
    load_config,
    load_dotenv,
    nested_get,
    parse_scalar,
    read_json,
    resolved_signature,
    set_config_override,
    set_yaml_scalar,
    voice_path,
    write_json,
)

app = typer.Typer(
    name="videomaker",
    help="videoMaker: local video automation pipeline (run with no command for an interactive shell)",
    add_completion=False,
)
console = Console()

StageFunc = Callable[[str, Path], Any]
STATE_FILE = ".stage_state.json"
_GPU_CLEANUP_ARMED = False


@app.callback(invoke_without_command=True)
def _main(
    ctx: typer.Context,
    config: Path | None = typer.Option(  # noqa: B008
        None, "--config", "-c", help="Alternative YAML config (default: config/default.yaml)"),
) -> None:
    load_dotenv()
    global _GPU_CLEANUP_ARMED
    if not _GPU_CLEANUP_ARMED:  # free videoMaker's Ollama models from the GPU when the process exits
        atexit.register(_maybe_free_gpu)
        _GPU_CLEANUP_ARMED = True
    if config is not None:
        if not config.is_file():
            console.print(f"[red]Config not found: {config}[/]")
            raise typer.Exit(1)
        os.environ[ENV_CONFIG] = str(config.resolve())
    if ctx.invoked_subcommand is None:  # bare `videomaker` drops into the interactive shell
        shell()
        raise typer.Exit()


def _apply_connectivity(online: bool, offline: bool) -> None:
    """Honour --online/--offline for one invocation, overriding the config's stock setting.

    --offline sets VIDEOMAKER_OFFLINE (no network/LLM); --online forces stock_media.enabled on
    and clears any offline flag. Neither is written to disk."""
    if online and offline:
        console.print("[red]Use either --online or --offline, not both[/]")
        raise typer.Exit(1)
    if offline:
        os.environ[ENV_OFFLINE] = "1"
    elif online:
        os.environ.pop(ENV_OFFLINE, None)
        set_config_override({"stock_media": {"enabled": True}})


def _print_connectivity(ep: Path) -> None:
    """One line: does this episode fetch stock online, and is the offline env set."""
    cfg_path = ep / "config.yaml"
    old = os.environ.get(ENV_CONFIG)
    if cfg_path.is_file():
        os.environ[ENV_CONFIG] = str(cfg_path.resolve())
    try:
        enabled = bool(nested_get(load_config(), "stock_media.enabled", True))
    except (OSError, ValueError):
        enabled = True
    finally:
        if old is None:
            os.environ.pop(ENV_CONFIG, None)
        else:
            os.environ[ENV_CONFIG] = old
    if is_offline():
        console.print("Stock: [red]offline[/] (VIDEOMAKER_OFFLINE set; override with `run --online`)")
    elif enabled:
        console.print("Stock: [green]online[/] (stock_media.enabled: true)")
    else:
        console.print("Stock: [yellow]off[/] (stock_media.enabled: false; "
                      "`config set <ep> stock_media.enabled true` or `run --online`)")


def _brand_name() -> str:
    from src import brand

    try:
        return str(brand.active().get("name") or "videoMaker")
    except Exception:  # noqa: BLE001
        return "videoMaker"


def get_episode_dir(episode_id: str) -> Path:
    base = episode_dir(episode_id)
    for sub in ("raw", "work", "out"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("clips", "images", "schematics"):
        (base / "raw" / sub).mkdir(parents=True, exist_ok=True)
    return base


# --------------------------------------------------------------------------- stage table


@dataclass(frozen=True)
class Stage:
    key: str
    title: str
    module: str


STAGES = [
    Stage("audio", "Stage 0: Voice Chain", "src.audio_clean"),
    Stage("transcribe", "Stage 1: Transcribe", "src.stage1_transcribe"),
    Stage("index", "Stage 2: Index Assets", "src.stage2_index_assets"),
    Stage("semantic", "Stage 2a: Semantic Index", "src.semantic_index"),
    Stage("prefetch", "Stage 2b: Prefetch Stock Pool", "src.stage_prefetch"),
    Stage("vision", "Stage 2c: Vision Score", "src.vision_score"),
    Stage("plan", "Stage 3: Plan Scenes", "src.stage3_plan_scenes"),
    Stage("fetch", "Stage 4: Fetch Stock Media", "src.stage4_fetch_stock"),
    Stage("cutouts", "Stage 5: Cutouts & Overlays", "src.stage5_cutouts"),
    Stage("music", "Stage 5b: Music", "src.music"),
    Stage("render", "Stage 6: Render Final Cut", "src.stage6_render"),
]
STAGE_BY_KEY = {s.key: s for s in STAGES}


def _stage_func(stage: Stage) -> StageFunc:
    import importlib

    return importlib.import_module(stage.module).run


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _newest(paths: list[Path]) -> float:
    return max((_mtime(p) for p in paths), default=0.0)


def _raw_files(ep: Path) -> list[Path]:
    files: list[Path] = []
    for sub in ("clips", "images", "schematics"):
        d = ep / "raw" / sub
        if d.is_dir():
            files += [p for p in d.iterdir() if p.is_file()]
    return files


def _load_state(work: Path) -> dict[str, str]:
    p = work / STATE_FILE
    try:
        return read_json(p) if p.is_file() else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_state(work: Path, state: dict[str, str]) -> None:
    write_json(work / STATE_FILE, state)


def _plan_signatures(work: Path) -> tuple[str, str]:
    plan_path = work / "scene_plan.json"
    if not plan_path.is_file():
        return "", ""
    plan = read_json(plan_path)
    return authoring_signature(plan), resolved_signature(plan)


def stale_reason(key: str, ep: Path, work: Path) -> str | None:
    """Why a stage must (re)run, or None if its artifact is up to date.

    Stages 1-3 compare file mtimes with their inputs. Stages 4-5 mutate scene_plan.json
    themselves, so they compare content signatures of the plan recorded when they last ran.
    """
    state = _load_state(work)
    voice = voice_path(ep)
    if key == "audio":
        from src.audio_clean import find_source, is_enabled

        src = find_source(ep / "raw")
        if src is None or not is_enabled(ep.name) or _transcript_is_synthetic(work):
            return None  # (a synthetic demo transcript is timed to the raw audio)
        art = work / "voiceover_clean.wav"
        if not art.exists():
            return "no clean voice-over"
        return "voiceover newer than clean file" if _mtime(src) > _mtime(art) else None
    if key == "transcribe":
        art = work / "transcript.json"
        if not art.exists():
            return "no transcript"
        return "voiceover newer than transcript" if _mtime(voice) > _mtime(art) else None
    if key == "index":
        art = work / "local_assets.json"
        if not art.exists():
            return "no asset index"
        return "raw assets changed" if _newest(_raw_files(ep)) > _mtime(art) else None
    if key == "semantic":
        from src.semantic import get_backend

        art = work / "semantic_index.json"
        if not (work / "local_assets.json").exists():
            return "no asset index"
        backend = get_backend(quiet=True)
        if backend is None:
            return None  # nothing to build; planner falls back to keyword matching
        if not art.exists():
            return "no semantic index"
        if _mtime(work / "local_assets.json") > _mtime(art):
            return "asset index newer than semantic index"
        try:
            if read_json(art).get("tag") != backend.tag:
                return "semantic backend/model changed"
        except json.JSONDecodeError:
            return "semantic index is corrupt"
        return None
    if key == "prefetch":
        from src.stage_prefetch import prefetch_signature

        if not (work / "stock_pool.json").exists():
            return "no stock pool"
        sig = prefetch_signature(ep, work, stock_policy_signature())
        return "script/transcript/assets/license policy changed" \
            if state.get("prefetch") != sig else None
    if key == "vision":
        from src import vision_score

        if not vision_score.enabled():
            return None
        if not (work / vision_score.SCORES_FILE).exists():
            return "no vision scores" if vision_score.candidates(work) else None
        return "assets/pool/vision config changed" \
            if state.get("vision") != vision_score.vision_signature(work) else None
    if key == "plan":
        art = work / "scene_plan.json"
        if not art.exists():
            return "no scene plan"
        try:
            if not read_json(art).get("beats"):
                return "scene plan has no beats"
        except json.JSONDecodeError:
            return "scene plan is corrupt"
        up = max(_mtime(work / "transcript.json"), _mtime(work / "local_assets.json"),
                 _mtime(work / "stock_pool.json"), _mtime(work / "semantic_index.json"))
        return "transcript/assets/stock pool newer than plan" if up > _mtime(art) else None
    auth, resolved = _plan_signatures(work)
    if key == "fetch":
        if not (work / "licenses_audit.json").exists():
            return "no license audit"
        if state.get("fetch") != f"{auth}:{stock_policy_signature()}":
            return "plan or stock license policy changed since stock fetch"
        return None
    if key == "cutouts":
        if not (work / "cutouts" / ".ready").exists():
            return "no overlays generated"
        return "plan changed since overlays" if state.get("cutouts") != resolved else None
    if key == "music":
        from src import music

        return music.stale_reason(ep, work)
    if key == "render":
        art = ep / "out" / "final_cut.mp4"
        if not art.exists():
            return "no final cut"
        newest_in = max(_mtime(work / "scene_plan.json"), _mtime(voice), _mtime(work / "music.wav"),
                        _newest(list((work / "cutouts").glob("*.png"))))
        return "plan/overlays newer than render" if newest_in > _mtime(art) else None
    return None


def stock_policy_signature() -> str:
    """Signature of the current stock license policy (config + available keys)."""
    from src.common import is_offline, load_config
    from src.stage4_fetch_stock import StockFetcher

    return StockFetcher(load_config().get("stock_media", {}), Path("."),
                        offline=is_offline()).policy_signature()


def plan_is_hand_edited(work: Path) -> bool:
    """True if scene_plan.json exists and differs from what Stage 3 last wrote (or that is
    unknown, e.g. a plan from before this check existed) -- regenerating would lose edits."""
    plan_path = work / "scene_plan.json"
    if not plan_path.is_file():
        return False
    try:
        beats = read_json(plan_path).get("beats")
    except json.JSONDecodeError:
        return False  # corrupt: nothing worth protecting
    if not beats:
        return False
    state = _load_state(work)
    return bool(state.get("hand_edited")) or state.get("plan_sig") != _plan_signatures(work)[0]


def _record_state(key: str, work: Path) -> None:
    auth, resolved = _plan_signatures(work)
    state = _load_state(work)
    if key == "prefetch":
        from src.stage_prefetch import prefetch_signature

        state["prefetch"] = prefetch_signature(work.parent, work, stock_policy_signature())
    elif key == "vision":
        from src import vision_score

        state["vision"] = vision_score.vision_signature(work)
    elif key == "fetch":
        state["fetch"] = f"{auth}:{stock_policy_signature()}"
    elif key == "cutouts":
        state["cutouts"] = resolved
    elif key == "plan":  # a fresh plan invalidates the downstream stamps
        state.pop("fetch", None)
        state.pop("cutouts", None)
        state.pop("hand_edited", None)
        state["plan_sig"] = auth
    else:
        return
    _save_state(work, state)


def _run_log(work: Path, stage: str, seconds: float, status: str, extra: dict[str, Any],
             error: str = "") -> None:
    """Append one JSON line per stage run to work/run_log.jsonl (timings for tuning)."""
    import json

    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage,
           "seconds": round(seconds, 2), "status": status, **{k: v for k, v in extra.items()
                                                              if isinstance(v, (bool, int, str))}}
    if error:
        rec["error"] = error
    try:
        work.mkdir(parents=True, exist_ok=True)
        with (work / "run_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def _elapsed_str(seconds: float) -> str:
    """A short mm:ss-style elapsed label, e.g. 0m00s, 1m05s, 10m00s."""
    s = int(seconds)
    return f"{s // 60}m{s % 60:02d}s"


@contextlib.contextmanager
def _heartbeat(label: str, every: float = 15.0) -> Iterator[None]:
    """Emit a dim 'still working' line with the elapsed time every ``every`` seconds during a long,
    quiet stage, so a silent phase (model load, download, a single long ffmpeg) never looks frozen.
    Interactive terminals only (piped/dashboard runs stay clean); the timer stops when the stage
    returns. Set VIDEOMAKER_NO_HEARTBEAT to switch it off."""
    if not console.is_terminal or os.environ.get("VIDEOMAKER_NO_HEARTBEAT"):
        yield
        return
    stop = threading.Event()
    start = time.monotonic()
    spin = itertools.cycle("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")

    def beat() -> None:
        while not stop.wait(every):
            console.print(f"  [dim]{next(spin)} {label} — still working "
                          f"({_elapsed_str(time.monotonic() - start)})…[/]")

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()


def _ollama_roots(cfg: dict[str, Any]) -> set[str]:
    """Ollama root URLs videoMaker talks to (every base_url with a trailing /v1 stripped)."""
    llm = cfg.get("llm", {}) or {}
    sem = (cfg.get("semantic", {}) or {}).get("ollama", {}) or {}
    vis = cfg.get("vision", {}) or {}
    roots: set[str] = set()
    for base in (os.environ.get("LLM_BASE_URL"), llm.get("base_url"), sem.get("base_url"),
                 vis.get("base_url"), "http://localhost:11434"):
        if base:
            roots.add(re.sub(r"/v1/?$", "", str(base).rstrip("/")))
    return roots


def _llm_model_bases(cfg: dict[str, Any]) -> set[str]:
    """Base names (tag stripped) of every Ollama model videoMaker is configured to use."""
    llm = cfg.get("llm", {}) or {}
    sem = (cfg.get("semantic", {}) or {}).get("ollama", {}) or {}
    vis = cfg.get("vision", {}) or {}
    names = {os.environ.get("LLM_MODEL"), llm.get("model"), sem.get("caption_model"),
             sem.get("embed_model"), vis.get("model")}
    names |= {v for k, v in llm.items() if k.endswith("_model") and isinstance(v, str)}
    return {str(n).split(":")[0] for n in names if n}


def free_gpu(cfg: dict[str, Any] | None = None) -> list[str]:
    """Unload videoMaker's Ollama models (keep_alive=0) so the GPU is freed as soon as videoMaker
    exits; Ollama otherwise keeps a model loaded for its keep_alive window. Only models videoMaker
    is configured to use are touched (matched by name without tag), so a model another app loaded is
    left alone. Best effort; returns the names it unloaded."""
    import httpx

    cfg = cfg if cfg is not None else _safe_config()
    wanted = _llm_model_bases(cfg)
    freed: list[str] = []
    for root in _ollama_roots(cfg):
        try:
            loaded = httpx.get(f"{root}/api/ps", timeout=5.0).json().get("models", [])
        except (httpx.HTTPError, ValueError):
            continue
        for m in loaded if isinstance(loaded, list) else []:
            name = (m.get("model") or m.get("name")) if isinstance(m, dict) else None
            if name and str(name).split(":")[0] in wanted:
                try:
                    httpx.post(f"{root}/api/generate",
                               json={"model": name, "keep_alive": 0}, timeout=10.0)
                    freed.append(str(name))
                except httpx.HTTPError:
                    pass
    return freed


def _safe_config() -> dict[str, Any]:
    try:
        return load_config()
    except (OSError, ValueError):
        return {}


def _maybe_free_gpu() -> None:
    """atexit hook: free the GPU on exit unless offline, disabled in config, or VIDEOMAKER_KEEP_GPU."""
    if is_offline() or os.environ.get("VIDEOMAKER_KEEP_GPU"):
        return
    cfg = _safe_config()
    if (cfg.get("llm", {}) or {}).get("free_gpu_on_exit", True) is False:
        return
    with contextlib.suppress(Exception):  # cleanup must never raise on the way out
        free_gpu(cfg)


def _execute(stage: Stage, episode_id: str, work: Path, **kwargs: Any) -> Any:
    console.print(Panel(f"[bold cyan]Running: {stage.title}[/]", title="Stage"))
    # Stage 4 may downgrade a stock beat to local media (it edits source_id/primary_source).
    # That is the pipeline's own change, not a hand edit: re-stamp the plan signature after it,
    # but only if the plan was untouched before (real hand edits stay protected).
    unedited_before = stage.key == "fetch" and not plan_is_hand_edited(work)
    t0 = time.time()
    try:
        with _heartbeat(stage.title):
            result = _stage_func(stage)(episode_id, work, **kwargs)
        _run_log(work, stage.key, time.time() - t0, "ok", kwargs)
    except Exception as e:
        _run_log(work, stage.key, time.time() - t0, "error", kwargs, str(e)[:300])
        console.print(f"[bold red]Error in {stage.title}:[/]\n  {e}")
        if os.environ.get("VIDEOMAKER_DEBUG"):
            raise
        sys.exit(1)
    if not kwargs.get("draft"):  # a preview must not mark the final render as done
        _record_state(stage.key, work)
    if unedited_before:
        state = _load_state(work)
        state["plan_sig"] = _plan_signatures(work)[0]
        _save_state(work, state)
    if stage.key == "fetch":
        _vision_after_fetch(episode_id, work)
    console.print(f"[bold green]{stage.title} complete[/] [dim]({_elapsed_str(time.time() - t0)})[/]")
    return result


def _vision_after_fetch(episode_id: str, work: Path) -> None:
    """Score the stock Stage 4 just resolved and stamp the beats (best effort, never fatal)."""
    from src import vision_score

    if not vision_score.enabled():
        return
    try:
        vision_score.run(episode_id, work)
        _record_state("vision", work)
    except Exception as e:  # noqa: BLE001 - scoring is advisory
        console.print(f"  [yellow]vision scoring skipped: {type(e).__name__}: {e}[/]")


def _transcript_is_synthetic(work: Path) -> bool:
    p = work / "transcript.json"
    try:
        return bool(p.is_file() and read_json(p).get("synthetic"))
    except json.JSONDecodeError:
        return False


def _run_stage(stage: Stage, episode_id: str, force: bool = False) -> Any:
    ep = get_episode_dir(episode_id)
    work = ep / "work"
    reason = "forced" if force else stale_reason(stage.key, ep, work)
    if reason is None:
        console.print(Panel(f"[bold green]Skipping: {stage.title}[/] (up to date)", title="Stage"))
        return None
    kwargs: dict[str, Any] = {}
    if stage.key == "plan" and not force and plan_is_hand_edited(work):
        console.print(
            f"  [yellow]{stage.title}: inputs changed ({reason}) but scene_plan.json was edited "
            "by hand; keeping it. Run `plan <episode> --force` to regenerate (the current plan "
            "is backed up to scene_plan.prev.json).[/]")
        return None
    if stage.key == "transcribe" and force and _transcript_is_synthetic(work):
        console.print("  [dim]Synthetic demo transcript kept (use `transcribe --force`).[/]")
        force = False
    if stage.key == "transcribe":
        kwargs["force"] = force
    console.print(f"  [dim]{stage.title}: {reason}[/]")
    return _execute(stage, episode_id, work, **kwargs)


# --------------------------------------------------------------------------- commands


@app.command(rich_help_panel="Pipeline")
def run(
    episode_id: str = typer.Argument(..., help="Episode ID (e.g., ep01-sample)"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-run every stage"),
    from_stage: str | None = typer.Option(
        None, "--from-stage", help="Skip every stage before this one (audio|transcribe|index|semantic|"
        "prefetch|vision|plan|fetch|cutouts|music|render)"),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if validation errors remain"),
    online: bool = typer.Option(False, "--online", help="Force stock_media.enabled on for this run"),
    offline: bool = typer.Option(False, "--offline", help="No network/LLM (sets VIDEOMAKER_OFFLINE)"),
) -> None:
    """Run the full pipeline; stages whose inputs did not change are skipped."""
    _apply_connectivity(online, offline)
    if from_stage is not None and from_stage not in STAGE_BY_KEY:
        console.print(f"[red]Unknown stage {from_stage!r}; use one of {', '.join(STAGE_BY_KEY)}[/]")
        raise typer.Exit(1)
    started = from_stage is None
    console.print(Panel(f"[bold green]{_brand_name()} Pipeline[/]",
                        subtitle=f"Episode: {episode_id}"))
    for stage in STAGES:
        started = started or stage.key == from_stage
        if started:
            _run_stage(stage, episode_id, force=force)
    ep = get_episode_dir(episode_id)
    _auto_package(episode_id)
    console.print(Panel("[bold green]Pipeline complete![/]", subtitle=f"Output: {ep / 'out'}"))
    _auto_validate(episode_id, strict)


def _auto_package(episode_id: str) -> None:
    """Stage 7 (package) after run/render when ``package.enabled`` (default true)."""
    try:
        enabled = (load_config().get("package", {}) or {}).get("enabled", True)
    except (OSError, ValueError):
        enabled = True
    if not enabled:
        return
    from src import package as package_mod

    ep = get_episode_dir(episode_id)
    console.print("[bold]Stage 7: Package (thumbnails, titles, description)[/]")
    try:
        package_mod.run(episode_id, ep / "work")
    except Exception as e:  # noqa: BLE001 - packaging must never fail a finished render
        console.print(f"  [yellow]package skipped: {type(e).__name__}: {e}[/]")


def _auto_validate(episode_id: str, strict: bool = False, **kw: Any) -> None:
    """Validation + closed fix loop after run/render/package (``validate.enabled``/``validate.loop``)."""
    from src.validate import loop as vloop

    try:
        vcfg = load_config().get("validate", {}) or {}
    except (OSError, ValueError):
        vcfg = {}
    if not vcfg.get("enabled", True):
        return
    console.print("[bold]Validate / build loop[/]")
    try:
        res = vloop.build(episode_id, render_first=False, loop=bool(vcfg.get("loop", True)),
                          log=lambda m: console.print(f"  [dim]{m}[/]"), **kw)
    except Exception as e:  # noqa: BLE001 - validation must never fail a finished render
        console.print(f"  [yellow]validation skipped: {type(e).__name__}: {e}[/]")
        return
    console.print(res.text(), markup=False)
    if (strict or vcfg.get("strict")) and res.report and res.report.errors:
        raise typer.Exit(1)


def _single(key: str, episode_id: str, **kwargs: Any) -> None:
    ep = get_episode_dir(episode_id)
    _execute(STAGE_BY_KEY[key], episode_id, ep / "work", **kwargs)


@app.command(rich_help_panel="Stages")
def audio(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    report: bool = typer.Option(False, "--report", help="Print before/after metrics"),
    preset: str = typer.Option(None, "--preset", help="podcast | gentle | aggressive"),
    ab: bool = typer.Option(False, "--ab", help="Write original/atual/novo excerpts + spectrograms to work/audio_ab"),
) -> None:
    """Stage 0: clean the voice-over (notches, denoise, expander, EQ, compress, trim silences, -16 LUFS)."""
    _single("audio", episode_id, report=report, preset=preset, ab=ab)


@app.command(rich_help_panel="Stages")
def transcribe(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-transcribe even if up to date"),
) -> None:
    """Stage 1 only: transcribe the voiceover."""
    _single("transcribe", episode_id, force=force)


@app.command(rich_help_panel="Stages")
def index(episode_id: str = typer.Argument(..., help="Episode ID")) -> None:
    """Stage 2 only: index local assets (+ semantic index when a backend is available)."""
    _single("index", episode_id)
    _single("semantic", episode_id)


@app.command(rich_help_panel="Stages")
def stabilize(
    episode_id: str = typer.Argument(..., help="Episode ID (needs work/local_assets.json)"),
    force: bool = typer.Option(False, "--force", "-f", help="Ignore the cache and redo"),
    all_clips: bool = typer.Option(False, "--all", help="Stabilize every clip, not only shaky"),
) -> None:
    """Smooth shaky source clips (vidstab/OpenCV) into work/stabilized/ and update the index."""
    from src.stabilize import apply_to_index

    ep = get_episode_dir(episode_id)
    path = ep / "work" / "local_assets.json"
    if not path.is_file():
        console.print("[red]Run `index` first (no work/local_assets.json).[/]")
        raise typer.Exit(1)
    cfg = load_config()
    if all_clips:
        cfg.setdefault("stabilize", {})["enabled"] = True
    data = read_json(path)
    summary = apply_to_index(data, ep / "work", cfg, log=console.print, force=force)
    write_json(path, data)
    for aid, sc in sorted(summary["scores"].items(), key=lambda kv: -(kv[1] or 0)):
        console.print(f"  shake {sc if sc is not None else '-':>6}  {aid}")
    console.print(f"{len(summary['stabilized'])} stabilized, {summary['skipped']} steady")


@app.command(rich_help_panel="Stages")
def upscale(
    episode_id: str = typer.Argument(..., help="Episode ID (needs work/local_assets.json)"),
    force: bool = typer.Option(False, "--force", "-f", help="Ignore the cache and redo"),
) -> None:
    """Upscale small local photos with Real-ESRGAN (optional extra) and update the asset index."""
    from src.upscale import apply_to_index

    ep = get_episode_dir(episode_id)
    path = ep / "work" / "local_assets.json"
    if not path.is_file():
        console.print("[red]Run `index` first (no work/local_assets.json).[/]")
        raise typer.Exit(1)
    cfg = load_config()
    if force:
        cfg.setdefault("upscale", {})["enabled"] = True
        for f in (ep / "work" / "upscaled").glob("*.png"):
            f.unlink()
    data = read_json(path)
    summary = apply_to_index(data, ep / "work", cfg, log=console.print)
    write_json(path, data)
    console.print(f"{len(summary['upscaled'])} upscaled, {summary['skipped']} skipped")


@app.command(rich_help_panel="Stages")
def semantic(episode_id: str = typer.Argument(..., help="Episode ID")) -> None:
    """Stage 2a only: build the semantic (visual) index of the local assets."""
    _single("semantic", episode_id)


@app.command("eval-matching", rich_help_panel="Quality")
def eval_matching(
    episode_id: str = typer.Argument(..., help="Episode ID (needs work/local_assets.json)"),
    backend: str = typer.Option("all", "--backend", "-b",
                                help="baseline | siglip | ollama | all"),
    pairs: Path | None = typer.Option(None, "--pairs", help="Labelled pairs JSON"),  # noqa: B008
) -> None:
    """Measure top-1/top-3 of sentence -> asset matching against labelled pairs."""
    from src import eval_matching as em

    ep = get_episode_dir(episode_id)
    if not (ep / "work" / "local_assets.json").is_file():
        _single("index", episode_id)
    em.run(ep / "work", backend, pairs)


@app.command("eval-plan", rich_help_panel="Quality")
def eval_plan(
    episode_id: str = typer.Argument(..., help="Episode ID (needs work/scene_plan.json)"),
    scene_map: Path | None = typer.Option(None, "--map", help="scene_map.json (default raw/)"),  # noqa: B008
) -> None:
    """Score the current scene plan against raw/scene_map.json (intended/acceptable assets)."""
    from src import eval_plan as ep_

    ep_.run(get_episode_dir(episode_id) / "work", scene_map)


@app.command(rich_help_panel="Stages")
def prefetch(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    online: bool = typer.Option(False, "--online", help="Force stock_media.enabled on"),
    offline: bool = typer.Option(False, "--offline", help="No network (sets VIDEOMAKER_OFFLINE)"),
) -> None:
    """Stage 2b only: pre-fetch a pool of free stock media from the script/transcript."""
    _apply_connectivity(online, offline)
    _single("prefetch", episode_id)


@app.command(rich_help_panel="Stages")
def vision(episode_id: str = typer.Argument(..., help="Episode ID")) -> None:
    """Stage 2c only: local-VLM description + 0-100 quality score of every candidate asset
    (local assets, stock pool, stock chosen by the plan); stamps the plan's beats."""
    _single("vision", episode_id)


@app.command(rich_help_panel="Stages")
def plan(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    force: bool = typer.Option(False, "--force", "-f",
                               help="Overwrite a hand-edited scene_plan.json (backed up first)"),
    planner: str | None = typer.Option(
        None, "--planner", help="llm | decision | hybrid (overrides llm.planner; see "
        "docs/USAGE.md, Decision planner)"),
) -> None:
    """Stage 3 only: (re)generate scene_plan.json."""
    if planner is not None:
        if planner not in {"llm", "decision", "hybrid"}:
            console.print("[red]--planner must be llm, decision or hybrid[/]")
            raise typer.Exit(2)
        os.environ["VIDEOMAKER_PLANNER"] = planner
    work = get_episode_dir(episode_id) / "work"
    if not force and plan_is_hand_edited(work):
        console.print("[yellow]scene_plan.json was edited by hand; refusing to overwrite it. "
                      "Use `plan --force` (the current plan is saved to scene_plan.prev.json).[/]")
        raise typer.Exit(1)
    _single("plan", episode_id)


@app.command(rich_help_panel="Quality")
def describe(
    episode_id: str = typer.Argument(..., help="Episode ID (needs work/local_assets.json)"),
    vlm: str = typer.Option("qwen2.5vl:3b", "--vlm", help="Ollama vision model "
                            "(qwen2.5vl:3b | qwen3-vl:8b)"),
    write: bool = typer.Option(False, "--write", help="Save to the sidecars (`description:` line)"),
    force: bool = typer.Option(False, "--force", help="Also re-describe assets that have text "
                               "(old text saved to .bak)"),
    list_only: bool = typer.Option(False, "--list", help="Only list assets without description"),
    only: list[str] = typer.Option(None, "--only", help="Asset id (repeatable)"),  # noqa: B008
) -> None:
    """Short factual descriptions (vision model) for assets without or with weak descriptions."""
    from src import describe as d

    ep = get_episode_dir(episode_id)
    if not (ep / "work" / "local_assets.json").is_file():
        _single("index", episode_id)
    d.run(ep / "work", vlm, write, force, only=list(only) if only else None, list_only=list_only)


@app.command(rich_help_panel="Stages")
def fetch(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    online: bool = typer.Option(False, "--online", help="Force stock_media.enabled on"),
    offline: bool = typer.Option(False, "--offline", help="No network (sets VIDEOMAKER_OFFLINE)"),
) -> None:
    """Stage 4 only: fetch CC0/PD stock media for stock beats."""
    _apply_connectivity(online, offline)
    _single("fetch", episode_id)


@app.command(rich_help_panel="Stages")
def cutouts(episode_id: str = typer.Argument(..., help="Episode ID")) -> None:
    """Stage 5 only: generate cutouts, badges and lower-thirds."""
    _single("cutouts", episode_id)


@app.command(rich_help_panel="Stages")
def music(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    source: str | None = typer.Option(
        None, "--source", help="auto|episode|library|openverse|synth|off"),
    mood: str | None = typer.Option(None, "--mood", help="auto|tense|calm|upbeat"),
    preview: bool = typer.Option(
        False, "--preview", help="also write work/music_preview.wav (20 s of voice + music)"),
) -> None:
    """Stage 5b: build work/music.wav (CC0 / original) for the render to mix under the voice."""
    from src import music as music_mod

    if source is not None and source not in music_mod.SOURCES:
        console.print(f"[red]Unknown source {source!r}; use {', '.join(music_mod.SOURCES)}[/]")
        raise typer.Exit(1)
    if mood is not None and mood not in music_mod.MOODS:
        console.print(f"[red]Unknown mood {mood!r}; use {', '.join(music_mod.MOODS)}[/]")
        raise typer.Exit(1)
    _single("music", episode_id, source=source, mood=mood, preview=preview)


@app.command(rich_help_panel="Stages")
def render(episode_id: str = typer.Argument(..., help="Episode ID"),
           draft: bool = typer.Option(False, "--draft", help="Fast low-res preview -> "
                                      "out/draft.mp4 (640x360, x264 ultrafast, no transitions)"),
           strict: bool = typer.Option(False, "--strict", help="Exit 1 if validation errors remain")
           ) -> None:
    """Re-render from scene_plan.json (re-runs stages 4/5 if the plan changed). Unchanged beats
    come from work/render_cache, so editing one beat re-renders only that beat."""
    for key in ("fetch", "cutouts"):
        stage = STAGE_BY_KEY[key]
        ep = get_episode_dir(episode_id)
        reason = stale_reason(key, ep, ep / "work")
        if reason:
            console.print(f"  [dim]{stage.title}: {reason}[/]")
            _execute(stage, episode_id, ep / "work")
    _single("render", episode_id, draft=True) if draft else _single("render", episode_id)
    if not draft:
        _auto_package(episode_id)
        _auto_validate(episode_id, strict)


brand_app = typer.Typer(help="Brand profile tools (boot-card cache)", no_args_is_help=True)
app.add_typer(brand_app, name="brand", rich_help_panel="Brand")


@brand_app.command("render-cards")
def brand_render_cards(force: bool = typer.Option(False, "--force", "-f",
                                                  help="Re-render even if cached")) -> None:
    """Pre-render the intro/outro cards (video + sound) of the active brand into the global cache
    (~/.cache/videomaker/brand), so renders only concatenate them."""
    import time as _t

    from src import brand_cards
    from src import stage6_render as r

    s = r.RenderSettings.from_config(load_config())
    if s.codec == "h264_nvenc" and not r.nvenc_usable():
        s.codec = "libx264"
    t0 = _t.time()
    for c in brand_cards.render_cards(s, force=force):
        console.print(f"  {c.kind}: {c.video} ({c.seconds:.2f}s, "
                      f"{'cached' if c.cached else 'rendered'}, sound: {bool(c.audio)})")
    console.print(f"  done in {_t.time() - t0:.1f}s")


def _use_profile(profile: str | None) -> None:
    if profile:
        os.environ["VIDEOMAKER_BRAND"] = profile


@brand_app.command("build")
def brand_build(
    only: str = typer.Option("", "--only", help="Comma list: avatar,logo,banner,social,cards"),
    force: bool = typer.Option(False, "--force", "-f", help="Rebuild even if up to date"),
    profile: str = typer.Option("", "--profile", "-p", help="Profile name or path (default: active)"),
) -> None:
    """Generate every brand asset (avatar, logo, banner, social preview, intro/outro cards) from the
    profile into branding/<profile>/."""
    from src import brand, brand_assets

    _use_profile(profile)
    b = brand.active()
    kinds = [x.strip() for x in only.split(",") if x.strip()] or None
    try:
        res = brand_assets.build(b, kinds, force, log=lambda m: console.print(m))
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e
    console.print(f"  {b.get('name')}: " + ", ".join(f"{k} {v}" for k, v in res.items())
                  + f" -> {brand_assets.brand_dir(b)}")


@brand_app.command("list")
def brand_list() -> None:
    """Profiles in brands/ and what exists in branding/<profile>/."""
    from src import brand_assets

    for r in brand_assets.listing():
        miss = f" (missing: {', '.join(r['missing'])})" if r["missing"] else ""
        console.print(f"  {r['profile']}: {len(r['files'])} files in {r['dir']}{miss}")


@brand_app.command("path")
def brand_path(profile: str = typer.Option("", "--profile", "-p")) -> None:
    """Print the branding/<profile>/ folder of the active profile."""
    from src import brand_assets

    _use_profile(profile)
    print(brand_assets.brand_dir())


@brand_app.command("clear-cache")
def brand_clear_cache(yes: bool = typer.Option(False, "--yes", "-y", help="No confirmation")
                      ) -> None:
    """Delete the stored intro/outro cards of the active profile (other assets stay)."""
    from src import brand_assets, brand_cards

    where = brand_assets.brand_dir()
    if not yes and not typer.confirm(f"Delete intro/outro cards in {where}?"):
        raise typer.Exit(1)
    console.print(f"  removed {brand_cards.clear_cache()} file(s) from {where}")


@app.command("package", rich_help_panel="Stages")
def package_cmd(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    thumbs: int = typer.Option(3, "--thumbs", min=1, max=6,
                               help="Thumbnail variants (YouTube Test & compare takes up to 3)"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Rules only (no Ollama)"),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if validation errors remain"),
) -> None:
    """Stage 7: thumbnails, title candidates, chapters/credits description and tags in out/."""
    from src import package as package_mod

    ep = get_episode_dir(episode_id)
    package_mod.run(episode_id, ep / "work", thumbs_n=thumbs, use_llm=False if no_llm else None)
    _auto_validate(episode_id, strict)


@app.command(rich_help_panel="Pipeline")
def build(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    no_loop: bool = typer.Option(False, "--no-loop", help="Render + validate only, no corrections"),
    max_iterations: int | None = typer.Option(None, "--max-iterations", min=1,
                                              help="Cap on fix iterations (validate.max_iterations)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the corrections it would apply"),
    only_safe: bool = typer.Option(False, "--only-safe", help="Skip fixes that redo the voice chain"),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 if errors remain"),
) -> None:
    """Closed loop: render -> validate -> apply safe automatic fixes -> re-render, until clean
    (docs/USAGE.md, Build loop). Never touches the recorded voice; backups in work/validate_loop/."""
    from src.validate import loop as vloop

    get_episode_dir(episode_id)
    res = vloop.build(episode_id, loop=not no_loop, max_iterations=max_iterations, dry_run=dry_run,
                      only_safe=only_safe, log=lambda m: console.print(f"  [dim]{m}[/]"))
    console.print(res.text(), markup=False)
    for a in res.planned:
        console.print(f"  would apply {a['action']} {({k: v for k, v in a.items() if k not in ('action',)})}",
                      markup=False)
    if strict and res.report and res.report.errors:
        raise typer.Exit(1)


@app.command(rich_help_panel="Quality")
def polish(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the diff, change nothing"),
) -> None:
    """Editing rules on the existing plan: no sideways transitions, diagram reading time, minimum
    beat length, no repeats in the ending, purposeful overlays (see docs/USAGE.md, Polish)."""
    from src import polish as polish_mod

    get_episode_dir(episode_id)
    try:
        polish_mod.run(episode_id, dry_run=dry_run)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e


@app.command(rich_help_panel="Quality")
def retime(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Write the report only, keep the plan"),
) -> None:
    """Re-transcribe the current voice and move the existing plan onto the new timings
    (same script, new take or new voice chain). Writes work/retime_report.json."""
    from src import retime as retime_mod

    get_episode_dir(episode_id)
    try:
        retime_mod.run(episode_id, dry_run=dry_run)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e


@app.command(rich_help_panel="Quality")
def fix(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    instruction: str | None = typer.Argument(None, help='Correction in PT or EN, e.g. "no 0:08 troque o clipe"'),
    yes: bool = typer.Option(False, "--yes", "-y", help="Apply without asking"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show the diff, change nothing"),
    interactive: bool = typer.Option(False, "--interactive", "-i", help="REPL: several fixes, undo, render"),
    review: bool = typer.Option(False, "--review", help="Auto-review every beat (VLM + SigLIP)"),
    apply: bool = typer.Option(False, "--apply", help="With --review: apply the proposals"),
    scan_text: bool = typer.Option(False, "--scan-text", help="With --review: scan ALL assets for burned-in text"),
    no_render: bool = typer.Option(False, "--no-render", help="Edit the plan only"),
) -> None:
    """Agentic point fixes of scene_plan.json by a local LLM (see docs/USAGE.md, Fix mode)."""
    from src import agent_fix

    get_episode_dir(episode_id)
    try:
        if review:
            agent_fix.review(episode_id, apply=apply, yes=yes, scan_all=scan_text,
                             render=not no_render)
        elif interactive:
            agent_fix.interactive(episode_id, yes=yes, render=not no_render)
        elif instruction:
            agent_fix.run_fix(episode_id, instruction, yes=yes, dry_run=dry_run,
                              render=not no_render)
        else:
            console.print("[red]Give an instruction, or use --interactive / --review.[/]")
            raise typer.Exit(2)
    except agent_fix.FixError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e


@app.command(rich_help_panel="Quality")
def validate(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    strict: bool = typer.Option(False, "--strict", help="Exit 1 when there are errors"),
    json_out: bool = typer.Option(False, "--json", help="Print the report as JSON"),
    only: str | None = typer.Option(None, "--only", help="Comma list of areas: technical,audio,"
                                    "script,edit,visual,content,package"),
    vlm: bool = typer.Option(False, "--vlm", help="Also ask the local VLM (qwen2.5vl:3b) for burned-in text"),
) -> None:
    """Quality validators on the finished episode (docs/QUALITY.md); writes out/validation_report.*."""
    from src import validate as val
    from src.validate import report as vreport

    ep = get_episode_dir(episode_id)
    areas = [a.strip() for a in only.split(",")] if only else None
    bad = [a for a in (areas or []) if a not in val.AREAS]
    if bad:
        console.print(f"[red]Unknown area {bad}; use {', '.join(val.AREAS)}[/]")
        raise typer.Exit(2)
    rep = val.run_validation(ep, load_config(), areas, vlm=vlm)
    vreport.write(rep, ep / "out")
    if json_out:
        typer.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        console.print(f"[bold]Validate:[/] {vreport.summary(rep)}")
        for f in rep.errors + rep.warns:
            console.print(f"  {f.id} {f.message}\n      -> {f.hint}", markup=False)
    if strict and rep.errors:
        raise typer.Exit(1)


@app.command(rich_help_panel="Episode")
def create_demo(
    episode_id: str = typer.Argument("ep-demo", help="Episode ID for the demo"),
) -> None:
    """Generate a synthetic engineering episode with dummy assets (offline)."""
    from src.demo_generator import create_demo_episode

    console.print(Panel("[bold cyan]Generating Demo Episode[/]",
                        subtitle="Creating synthetic assets"))
    ep = get_episode_dir(episode_id)
    work = ep / "work"
    create_demo_episode(ep, work)
    console.print(Panel("[bold green]Demo episode created![/]", subtitle=f"Location: {ep}"))


def _dispatch(line: str) -> None:
    """Parse one shell line and run it through the CLI (used by `shell` and its tests)."""
    import shlex

    args = shlex.split(line)
    if args:
        typer.main.get_command(app).main(args=args, prog_name="videomaker", standalone_mode=False)


@app.command(rich_help_panel="Pipeline")
def shell() -> None:
    """Interactive session: run many commands in one process (like `claude` / `opencode`).

    Type any command without the `python -m src.cli` prefix (e.g. `status ep-hubble`,
    `run ep-hubble --online`, `config set ep-hubble stock_media.enabled true`). `help` lists
    commands; `exit` (or Ctrl-D) quits. Connectivity flags apply to the command they are on."""
    try:
        import readline  # noqa: F401 - gives history + arrow-key editing when available
    except ImportError:
        pass
    console.print(Panel(f"[bold green]{_brand_name()} shell[/]",
                        subtitle="commands without the python -m prefix · help · exit"))
    while True:
        try:
            line = input("videomaker> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        if line in ("exit", "quit", ":q"):
            break
        try:
            _dispatch("--help" if line in ("help", "?") else line)
        except SystemExit:
            pass  # --help and usage errors call sys.exit; keep the session alive
        except Exception as e:  # noqa: BLE001 - one failed command must not kill the shell
            console.print(f"[red]{type(e).__name__}: {e}[/]")


@app.command("free-gpu", rich_help_panel="Episode")
def free_gpu_cmd() -> None:
    """Unload videoMaker's models from the GPU now (Ollama keep_alive=0). Runs automatically on exit."""
    freed = free_gpu()
    console.print(f"[green]Freed GPU[/]: unloaded {', '.join(freed)}" if freed
                  else "[dim]No videoMaker models are loaded (nothing to free).[/]")


config_app = typer.Typer(help="Read or change an episode's config.yaml", no_args_is_help=True)
app.add_typer(config_app, name="config", rich_help_panel="Episode")


@config_app.command("set")
def config_set(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    key: str = typer.Argument(..., help="Dotted key, e.g. stock_media.enabled"),
    value: str = typer.Argument(..., help="New value: true/false, a number, or text"),
) -> None:
    """Set an existing dotted key in the episode's config.yaml, keeping comments and layout."""
    cfg_path = episode_dir(episode_id) / "config.yaml"
    if not cfg_path.is_file():
        console.print(f"[red]No config at {cfg_path}[/]")
        raise typer.Exit(1)
    parsed = parse_scalar(value)
    new_text = set_yaml_scalar(cfg_path.read_text(encoding="utf-8"), key, parsed)
    if new_text is None:
        console.print(f"[red]Key {key!r} is not already in {cfg_path.name}; add it to the file "
                      "first (config set only changes existing keys, to stay safe).[/]")
        raise typer.Exit(1)
    cfg_path.write_text(new_text, encoding="utf-8")
    console.print(f"[green]set[/] {episode_id}  {key} = {parsed!r}")


@config_app.command("get")
def config_get(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    key: str | None = typer.Argument(None, help="Dotted key; omit to print the whole merged config"),
) -> None:
    """Print a key's effective value (episode config merged over defaults), or the whole config."""
    import yaml

    cfg_path = episode_dir(episode_id) / "config.yaml"
    old = os.environ.get(ENV_CONFIG)
    if cfg_path.is_file():
        os.environ[ENV_CONFIG] = str(cfg_path.resolve())
    try:
        cfg = load_config()
    finally:
        if old is None:
            os.environ.pop(ENV_CONFIG, None)
        else:
            os.environ[ENV_CONFIG] = old
    if key is None:
        console.print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), markup=False)
    else:
        console.print(f"{key} = {nested_get(cfg, key)!r}")


@app.command(rich_help_panel="Episode")
def new(
    episode_id: str | None = typer.Argument(None, help="New episode ID (folder under episodes/)"),
    template: str = typer.Option("blank", "--template", "-t", help="blank | tutorial | diy"),
    theme: str = typer.Option("terminal", "--theme", help="Theme written to config.yaml (terminal | classic)"),
    stock: bool = typer.Option(True, "--stock/--no-stock", help="stock_media.enabled in config.yaml"),
    from_ep: str | None = typer.Option(None, "--from", help="Copy config.yaml from another episode"),
    force: bool = typer.Option(False, "--force", help="Fill in missing files of an existing folder"),
    list_templates: bool = typer.Option(False, "--list-templates", help="List templates and exit"),
) -> None:
    """Scaffold a new, empty episode (folders, lean config.yaml, README checklist, sidecar template)."""
    from src import scaffold

    if list_templates:
        for name, desc in scaffold.TEMPLATES.items():
            console.print(f"[bold]{name}[/]  {desc}")
        return
    if not episode_id:
        console.print("[red]Missing episode ID (or use --list-templates)[/]")
        raise typer.Exit(1)
    try:
        res = scaffold.scaffold(episode_id, episodes_root(), template=template, theme=theme, stock=stock,
                                from_ep=from_ep, force=force)
    except (ValueError, OSError) as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    console.print(f"[green]Created[/] {res.ep} ({len(res.created)} files/folders, {len(res.skipped)} kept)")
    console.print("\n[bold]Next steps[/]")
    console.print(scaffold.next_steps(episode_id), markup=False)


@app.command(rich_help_panel="Episode")
def status(episode_id: str = typer.Argument(..., help="Episode ID")) -> None:
    """Show the status of every pipeline stage for an episode."""
    ep = get_episode_dir(episode_id)
    work = ep / "work"
    artifacts = {
        "audio": work / "voiceover_clean.wav",
        "transcribe": work / "transcript.json",
        "index": work / "local_assets.json",
        "semantic": work / "semantic_index.json",
        "prefetch": work / "stock_pool.json",
        "vision": work / "vision_scores.json",
        "plan": work / "scene_plan.json",
        "fetch": work / "licenses_audit.json",
        "cutouts": work / "cutouts" / ".ready",
        "music": work / "music.wav",
        "render": ep / "out" / "final_cut.mp4",
    }
    table = Table(title=f"Pipeline Status — {episode_id}")
    for col in ("Stage", "Artifact", "Status"):
        table.add_column(col)
    for stage in STAGES:
        path = artifacts[stage.key]
        if not path.exists():
            label = "[yellow]PENDING[/]"
        else:
            reason = stale_reason(stage.key, ep, work)
            label = f"[red]STALE[/] ({reason})" if reason else "[green]DONE[/]"
        table.add_row(stage.title, str(path.relative_to(ep)), label)
    console.print(table)
    _print_connectivity(ep)
    from src.scaffold import missing_items

    miss = missing_items(ep)
    if miss:
        console.print("[yellow]Missing:[/]")
        for m in miss:
            console.print(f"  - {m}")
    try:
        assets = read_json(work / "local_assets.json").get("assets", [])
        n_up = sum(1 for a in assets if a.get("upscaled_path"))
        n_img = sum(1 for a in assets if a.get("asset_type") == "image")
        console.print(f"Upscaled photos: {n_up}/{n_img}")
        n_clip = sum(1 for a in assets if a.get("asset_type") == "clip")
        n_st = sum(1 for a in assets if a.get("stabilized_path"))
        console.print(f"Stabilized clips: {n_st}/{n_clip}")
    except (OSError, ValueError):
        pass


@app.command(rich_help_panel="Episode")
def inspect(episode_id: str, stage: str = typer.Argument("plan", help="Stage to inspect")) -> None:
    """Print a stage artifact (transcript, assets, plan, licenses)."""
    work = get_episode_dir(episode_id) / "work"
    stage_files = {
        "transcript": "transcript.json",
        "assets": "local_assets.json",
        "plan": "scene_plan.json",
        "licenses": "licenses_audit.json",
    }
    if stage not in stage_files:
        console.print(f"[red]Unknown stage: {stage}. Available: {', '.join(stage_files)}[/]")
        raise typer.Exit(1)
    path = work / stage_files[stage]
    if not path.exists():
        console.print(f"[red]No data found for stage '{stage}'[/]")
        raise typer.Exit(1)
    console.print(f"[bold cyan]=== {stage.title()} ===[/]")
    console.print(json.dumps(read_json(path), indent=2, ensure_ascii=False), markup=False)


@app.command(rich_help_panel="Episode")
def dashboard(
    episode_id: str = typer.Argument(..., help="Episode ID"),
    theme: str = typer.Option("slate", "--theme", help="slate | terminal (alias: psycho)"),
    replay: bool = typer.Option(False, "--replay", help="Animate a finished run (for screen recording)"),
    speed: float = typer.Option(1.0, "--speed", min=0.1, help="Replay speed multiplier"),
    follow: bool = typer.Option(False, "--follow", help="Follow a running `run`/`render` (polls files)"),
    video: bool = typer.Option(False, "--video", help="Replay: play final_cut.mp4 as ~4 fps frames in the preview"),
    snapshot: Path | None = typer.Option(  # noqa: B008
        None, "--snapshot", help="Write ONE static frame to out.svg|png|txt and exit"),
    size: str = typer.Option("120x40", "--size", help="Snapshot size COLSxROWS"),
    run_pipeline: bool = typer.Option(False, "--run", help="Run the pipeline as a subprocess, dashboard LIVE"),
    force: bool = typer.Option(False, "--force", help="With --run: re-run every stage"),
    from_stage: str | None = typer.Option(None, "--from-stage", help="With --run: first stage to run"),
    record: Path | None = typer.Option(None, "--record", help="With --run: write an asciicast v2 file"),  # noqa: B008
    snapshot_at_end: Path | None = typer.Option(  # noqa: B008
        None, "--snapshot-at-end", help="With --run: save the final frame (svg|png|txt)"),
    preview: str = typer.Option("auto", "--preview", help="auto|kitty|iterm|sixel|blocks|quadrants"),
) -> None:
    """Terminal dashboard (AGENT PIPELINE) for recording the screen / taking screenshots."""
    from src import dashboard as dash

    if theme not in dash.THEMES:
        console.print(f"[red]Unknown theme {theme!r} (slate|terminal|psycho)[/]")
        raise typer.Exit(1)
    th = dash.THEMES[theme]
    if preview not in dash.PREVIEW_MODES:
        console.print(f"[red]--preview must be one of {'|'.join(dash.PREVIEW_MODES)}[/]")
        raise typer.Exit(1)
    # live screen always uses the detected protocol; cast/snapshot frames render with cells (dash.cell_preview)
    dash.set_preview_mode("quadrants" if snapshot is not None and preview == "auto" else preview)
    ep = get_episode_dir(episode_id)
    try:
        from src.common import load_config
        cfg = load_config()
    except (OSError, ValueError):
        cfg = None
    if snapshot is not None:
        try:
            cols, rows = (int(x) for x in size.lower().split("x"))
        except ValueError:
            console.print("[red]--size must look like 120x40[/]")
            raise typer.Exit(1) from None
        d = dash.load_data(ep, episode_id, cfg)
        v = dash.static_view(d, dash.ensure_frames(d))
        console.print(f"[green]Snapshot:[/] {dash.export_snapshot(v, th, snapshot, cols, rows)}")
        return
    if run_pipeline:
        code = dash.run_dashboard(ep, episode_id, cfg, th, force=force, from_stage=from_stage, record=record,
                                  snapshot_at_end=snapshot_at_end)
        raise typer.Exit(code)
    dash.run_live(ep, episode_id, cfg, th, replay=replay, speed=speed, follow=follow, video=video)


if __name__ == "__main__":
    app()
