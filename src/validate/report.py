"""validation_report.json / .md writers and the short console summary."""

from __future__ import annotations

from pathlib import Path

from src.common import write_json
from src.validate import Report
from src.validate.core import fmt_t

ICON = {"error": "ERROR", "warn": "warn", "info": "info"}


def write(rep: Report, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    jp, mp = out / "validation_report.json", out / "validation_report.md"
    write_json(jp, rep.to_dict())
    lines = [f"# Validation report: {rep.episode}", "",
             (f"{len(rep.errors)} error(s), {len(rep.warns)} warning(s), "
             f"{sum(f.severity == 'info' for f in rep.findings)} info; score {rep.score:g} "
             f"(lower is better); areas: {', '.join(rep.areas)}"), ""]
    for sev in ("error", "warn", "info"):
        fs = [f for f in rep.findings if f.severity == sev]
        if not fs:
            continue
        lines += [f"## {ICON[sev].capitalize()}s", ""]
        for f in fs:
            ev = f.evidence
            where = " ".join(x for x in (f"beat {ev['beat']}" if "beat" in ev else "",
                                         f"@{fmt_t(ev['time'])}" if "time" in ev else "") if x)
            fix = "manual" if f.manual else (f"auto: `{f.fix_action['action']}`" if f.fix_action else "-")
            lines.append(f"- **{f.id}** {f.message}{f' ({where})' if where else ''}")
            lines.append(f"  - fix ({fix}): {f.hint}")
        lines.append("")
    if rep.skipped:
        lines += ["## Not checked", ""] + [f"- {s}" for s in rep.skipped] + [""]
    mp.write_text("\n".join(lines), encoding="utf-8")
    return jp, mp


def summary(rep: Report) -> str:
    top = ", ".join(sorted({f.id for f in rep.errors})[:6])
    s = f"{len(rep.errors)} error(s), {len(rep.warns)} warning(s)"
    return s + (f" [{top}]" if top else "") + " -> out/validation_report.md"
