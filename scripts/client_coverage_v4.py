"""Build the committed v4 client-coverage report from the audit summary.

The audit measures components while it streams the rendered cases.  This script joins that
evidence to the canonical matrix in :mod:`tetris_vision.client_matrix_v4` and writes a compact
JSON and Markdown report.  It also points at the committed per-client screenshot sheets.

It does not render cases or change a gate; run the audit first when the corpus changes.

Usage:
    python scripts/client_coverage_v4.py \
        --summary docs/corpus-v4-audit.json \
        --json-output docs/corpus-v4-client-coverage.json \
        --markdown-output docs/corpus-v4-client-coverage.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tetris_vision.client_matrix_v4 import (  # noqa: E402
    CAPTURE_CLASSES, COMPONENTS, client_matrix, expected_component_map,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _posix(value):
    return value.replace("\\", "/") if isinstance(value, str) else value


def _display_path(path: Path | None):
    if path is None:
        return None
    try:
        path = path.relative_to(ROOT)
    except ValueError:
        pass
    return path.as_posix()


def _sheet_path(split: str, client: str, review_dir: Path | None = None) -> str:
    base = review_dir or (ROOT / "docs/corpus-v4-review")
    try:
        relative = base.relative_to(ROOT)
    except ValueError:
        relative = base
    return f"{relative.as_posix()}/{split}-{client}.png"


def build_report(summary: dict, *, summary_path: Path | None = None,
                 review_dir: Path | None = None) -> dict:
    observed = summary.get("client_coverage") or {}
    expected = expected_component_map()
    rows = []
    for client in client_matrix():
        name = client["name"]
        entry = observed.get(name, {})
        counts = entry.get("components") or {}
        expected_declared = [component for component in COMPONENTS
                             if expected[name][component]]
        exercised = [component for component in COMPONENTS if counts.get(component, 0) > 0]
        missing = [component for component in expected_declared
                   if counts.get(component, 0) == 0]
        sheet = _sheet_path(client["split"], name, review_dir)
        rows.append({
            **client,
            "cases": int(entry.get("cases", 0)),
            "cases_by_split": entry.get("splits") or {},
            "captures_observed": entry.get("captures") or {},
            "expected_components": expected_declared,
            "components_exercised": exercised,
            "component_case_counts": {component: int(counts.get(component, 0))
                                      for component in COMPONENTS},
            "missing_components": missing,
            "covered": bool(entry.get("cases", 0)) and not missing,
            "review_sheet": sheet,
            "review_sheet_present": (ROOT / sheet).is_file(),
        })

    clients_expected = sorted(expected)
    uncovered_clients = [name for name in clients_expected
                         if not (observed.get(name) or {}).get("cases")]
    component_rows = []
    for component in COMPONENTS:
        declared = [name for name in clients_expected if expected[name][component]]
        present = [name for name in clients_expected
                   if (observed.get(name) or {}).get("components", {}).get(component, 0) > 0]
        cases = sum(int((observed.get(name) or {}).get("components", {}).get(component, 0))
                    for name in clients_expected)
        component_rows.append({
            "component": component,
            "clients_declared": len(declared),
            "clients_observed": len(present),
            "cases": cases,
            "declared_by": declared,
            "observed_on": present,
            "absent_by_design": not declared,
            "covered": bool(declared) and all(name in present for name in declared),
        })

    viewport_rows = []
    for value in CAPTURE_CLASSES:
        class_clients = [row for row in rows if row["capture"] == value]
        viewport_rows.append({
            "capture": value,
            "clients": [row["name"] for row in class_clients],
            "cases": sum(row["cases"] for row in class_clients),
            "ui": sorted({row["ui"] for row in class_clients}),
            "covered": bool(class_clients) and all(row["covered"] for row in class_clients),
        })

    review_base = review_dir or (ROOT / "docs/corpus-v4-review")
    try:
        review_relative = review_base.relative_to(ROOT)
    except ValueError:
        review_relative = review_base
    uncovered_components = [row["component"] for row in component_rows
                            if not row["absent_by_design"] and not row["covered"]]
    missing_sheets = [row["review_sheet"] for row in rows if not row["review_sheet_present"]]
    render_effects = summary.get("render_effects") or {}
    effect_dimensions = render_effects.get("dimensions") or []
    effect_out_of_scope = render_effects.get("out_of_scope") or []
    effect_defects = render_effects.get("defects") or []
    effect_covered = bool(render_effects) and bool(
        (render_effects.get("checks") or {}).get("declared_dimensions_covered")) \
        and not effect_defects
    uncovered_effects = [row.get("id") for row in effect_dimensions
                         if row.get("status") != "covered"]
    verdict = ("covered" if not uncovered_clients and not uncovered_components
               and not missing_sheets and effect_covered else "uncovered")
    report = {
        "format": "client-coverage-v4/1",
        "corpus": "v4",
        "source_summary": _display_path(summary_path),
        "source_summary_sha256": _sha256(summary_path) if summary_path else None,
        "source_receipt": _posix(summary.get("source_receipt")),
        "audit_verdict": summary.get("verdict"),
        "audit_cases": summary.get("cases"),
        "cases": sum(row["cases"] for row in rows),
        "clients": rows,
        "components": component_rows,
        "component_order": list(COMPONENTS),
        "render_effects": render_effects,
        "effect_dimensions": effect_dimensions,
        "effect_out_of_scope": effect_out_of_scope,
        "effect_defects": effect_defects,
        "uncovered_effects": uncovered_effects,
        "effect_coverage": effect_covered,
        "viewports": viewport_rows,
        "uncovered_clients": uncovered_clients,
        "uncovered_components": uncovered_components,
        "missing_review_sheets": missing_sheets,
        "review_dir": review_relative.as_posix(),
        "verdict": verdict,
        "notes": {
            "occlusion": ("No released client declares a board overlay; stream camera/chat/alert "
                          "chrome is outside the playable well. Occlusion is therefore absent by "
                          "design rather than an unexercised matrix requirement."),
            "shadow": ("active_shadow is the halo/shadow drawn behind every active mino; "
                       "ghost_shadow is the separate shadow-style ghost."),
            "effects": ("Render-effect dimensions are derived from render_v4's effect gates and "
                        "capture-transform fields by src/tetris_vision/render_effects_v4.py; "
                        "out-of-scope rows carry their reason."),
            "screenshot_command": (
                "python scripts/preview_corpus_v4.py --output runs/corpus-preview-v4-rN "
                "--per-client 4 (inside run_bounded.py); copy the training/development/audit "
                "per-client pages into docs/corpus-v4-review/."),
        },
    }
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# Corpus v4 client coverage",
        "",
        f"Verdict: **{report['verdict']}**",
        "",
        f"Source audit: `{report.get('source_summary')}` "
        f"(sha256 `{str(report.get('source_summary_sha256'))[:16]}…`, "
        f"verdict `{report.get('audit_verdict')}`, {report.get('audit_cases')} cases)",
        "",
        f"{report['cases']} corpus cases measured against {len(report['clients'])} clients and "
        f"{len(report['component_order'])} UI components.",
        "",
        "A client is covered only when it has rendered cases and every component declared by its "
        "renderer layout appears in at least one of those cases. Screenshot sheets are in "
        "`docs/corpus-v4-review/`.",
        "",
        "## Clients",
        "",
        "| client | split | UI | capture | cell | cases | components exercised | missing | sheet |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in report["clients"]:
        missing = ", ".join(row["missing_components"]) or "-"
        exercised = ", ".join(row["components_exercised"])
        lines.append(
            f"| `{row['name']}` | {row['split']} | {row['ui']} | {row['capture']} | "
            f"{row['cell']} | {row['cases']} | {exercised} | {missing} | "
            f"`{row['review_sheet']}` |"
        )
    lines += [
        "",
        "## Component coverage",
        "",
        "| component | clients declaring | clients observed | cases | status |",
        "|---|---|---|---|---|",
    ]
    for row in report["components"]:
        status = "absent by design" if row["absent_by_design"] else (
            "covered" if row["covered"] else "MISSING")
        lines.append(f"| `{row['component']}` | {row['clients_declared']} | "
                     f"{row['clients_observed']} | {row['cases']} | {status} |")
    lines += [
        "",
        "## Render-effect coverage",
        "",
        "| dimension | kind | cases | values | status |",
        "|---|---|---|---|---|",
    ]
    for row in report.get("effect_dimensions") or []:
        values = ", ".join(row.get("values") or []) or "-"
        lines.append(f"| `{row.get('id')}` | {row.get('kind')} | {row.get('cases', 0)} | "
                     f"{values} | {row.get('status', 'missing')} |")
    lines += [
        "",
        "| out of scope | reason |",
        "|---|---|",
    ]
    for row in report.get("effect_out_of_scope") or []:
        lines.append(f"| `{row.get('id')}` | {row.get('reason')} |")
    lines += [
        "",
        "## Viewport classes",
        "",
        "| capture | clients | cases | UI families | status |",
        "|---|---|---|---|---|",
    ]
    for row in report["viewports"]:
        lines.append(f"| {row['capture']} | {len(row['clients'])} | {row['cases']} | "
                     f"{', '.join(row['ui']) or '-'} | "
                     f"{'covered' if row['covered'] else 'MISSING'} |")
    lines += [
        "",
        "## Notes",
        "",
        f"- Occlusion: {report['notes']['occlusion']}",
        f"- Shadow: {report['notes']['shadow']}",
        f"- Effects: {report['notes']['effects']}",
        f"- Effect coverage: {'covered' if report.get('effect_coverage') else 'MISSING'} "
        f"({len(report.get('effect_dimensions') or [])} dimensions, "
        f"{len(report.get('effect_out_of_scope') or [])} out of scope)",
        f"- Uncovered clients: {', '.join(report['uncovered_clients']) or 'none'}",
        f"- Uncovered components: {', '.join(report['uncovered_components']) or 'none'}",
        f"- Uncovered effects: {', '.join(report.get('uncovered_effects') or []) or 'none'}",
        f"- Missing screenshot sheets: {', '.join(report['missing_review_sheets']) or 'none'}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "docs/corpus-v4-audit.json")
    parser.add_argument("--json-output", type=Path,
                        default=ROOT / "docs/corpus-v4-client-coverage.json")
    parser.add_argument("--markdown-output", type=Path,
                        default=ROOT / "docs/corpus-v4-client-coverage.md")
    args = parser.parse_args()
    if not args.summary.is_file():
        raise SystemExit(f"missing audit summary: {args.summary}")
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    report = build_report(summary, summary_path=args.summary)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": report["verdict"],
        "cases": report["cases"],
        "clients": len(report["clients"]),
        "uncovered_clients": report["uncovered_clients"],
        "uncovered_components": report["uncovered_components"],
        "missing_review_sheets": len(report["missing_review_sheets"]),
        "effect_coverage": report["effect_coverage"],
        "uncovered_effects": report["uncovered_effects"],
        "json": str(args.json_output),
        "markdown": str(args.markdown_output),
    }, indent=2))


if __name__ == "__main__":
    main()
