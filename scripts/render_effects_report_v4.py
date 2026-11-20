"""Write the committed render-effect coverage report from the v4 audit summary.

The audit measures effect dimensions while streaming rendered cases.  This script only joins that
evidence to the declared generation parameters and the adopted forward compute decision; it never
renders a case or changes a gate.

Usage:
    python scripts/render_effects_report_v4.py \
        --summary docs/corpus-v4-audit.json \
        --json-output docs/corpus-v4-render-effects.json \
        --markdown-output docs/corpus-v4-render-effects.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from m2_stream_v4 import EFFECT_VARIANTS, EVAL_CASES_PER_CLIENT  # noqa: E402

CAPTURE_CLASSES = (384, 512, 640, 960)
VIEWS = (0, 1, 2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _display_path(path: Path | None):
    if path is None:
        return None
    try:
        path = path.relative_to(ROOT)
    except ValueError:
        pass
    return path.as_posix()


def _variant_rows() -> list[dict]:
    rows = []
    for split, group_index, view, client, overrides in EFFECT_VARIANTS:
        rows.append({
            "split": split, "group_index": group_index, "view": view, "client": client,
            "overrides": {key: list(value) if isinstance(value, tuple) else value
                          for key, value in overrides.items()},
        })
    return rows


def build_report(summary: dict, *, summary_path: Path | None = None) -> dict:
    effects = summary.get("render_effects") or {}
    if not effects:
        raise ValueError("audit summary has no render_effects block")
    defects = list(effects.get("defects") or [])
    covered = bool((effects.get("checks") or {}).get("declared_dimensions_covered")) \
        and not defects
    dimensions = effects.get("dimensions") or []
    transform_values = {
        row["id"]: row.get("values", [])
        for row in dimensions
        if str(row.get("id", "")).startswith(("transform.", "effect."))
    }
    return {
        "format": "render-effect-report-v4/1",
        "corpus": "v4",
        "source_summary": _display_path(summary_path),
        "source_summary_sha256": _sha256(summary_path) if summary_path else None,
        "audit_verdict": summary.get("verdict"),
        "cases": summary.get("cases"),
        "dimensions": dimensions,
        "out_of_scope": effects.get("out_of_scope") or [],
        "checks": effects.get("checks") or {},
        "defects": defects,
        "verdict": "covered" if covered else "uncovered",
        "exp_parameters": {
            "generation_device": "cpu",
            "seed": summary.get("seed"),
            "groups": summary.get("groups"),
            "views": list(VIEWS),
            "splits": summary.get("splits"),
            "cases": summary.get("cases"),
            "evaluation_cases_per_client": EVAL_CASES_PER_CLIENT,
            "capture_classes": list(CAPTURE_CLASSES),
            "effect_variants": _variant_rows(),
            "observed_transform_values": dict(sorted(transform_values.items())),
        },
        "forward_decision": {
            "status": "adopted",
            "decision": ("Corpus generation and every corpus gate are CPU-only and deterministic. "
                         "GPU availability is not an input to the corpus and cannot block it. "
                         "CUDA is adopted as the forward training-throughput device; claim "
                         "comparisons remain same-device until the authorized EXP-017 re-baseline "
                         "lands, which is evidence work, not a corpus gate."),
            "gpu_required_for_corpus": False,
            "corpus_device": "cpu",
            "forward_training_device": "cuda",
            "exp017_is_blocker": False,
        },
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Corpus v4 render-effect coverage",
        "",
        f"Verdict: **{report['verdict']}**",
        "",
        f"Source audit: `{report.get('source_summary')}` "
        f"(sha256 `{str(report.get('source_summary_sha256'))[:16]}…`, "
        f"verdict `{report.get('audit_verdict')}`, {report.get('cases')} cases).",
        "",
        f"{report.get('cases')} cases measured against {len(report['dimensions'])} "
        "renderer-declared dimensions. Dimensions are derived from the renderer's own draw gates "
        "and capture-transform fields by `src/tetris_vision/render_effects_v4.py`; this table is "
        "the measured result.",
        "",
        "## Dimensions",
        "",
        "| dimension | kind | cases | values | clients | status |",
        "|---|---|---|---|---|---|",
    ]
    for row in report["dimensions"]:
        values = ", ".join(row.get("values") or []) or "-"
        clients = ", ".join(row.get("clients") or []) or "-"
        lines.append(
            f"| `{row.get('id')}` | {row.get('kind')} | {row.get('cases', 0)} | {values} | "
            f"{clients} | {row.get('status', 'missing')} |")
    lines += [
        "",
        "## Out of scope",
        "",
        "| dimension | kind | reason |",
        "|---|---|---|",
    ]
    for row in report["out_of_scope"]:
        lines.append(f"| `{row.get('id')}` | {row.get('kind')} | {row.get('reason')} |")
    lines += [
        "",
        "## Forward compute decision",
        "",
        f"**{report['forward_decision']['status']}**: "
        f"{report['forward_decision']['decision']}",
        "",
        f"- GPU required for corpus generation: "
        f"`{str(report['forward_decision']['gpu_required_for_corpus']).lower()}`",
        f"- Corpus device: `{report['forward_decision']['corpus_device']}`",
        f"- Forward training device: `{report['forward_decision']['forward_training_device']}`",
        f"- EXP-017 is a corpus blocker: "
        f"`{str(report['forward_decision']['exp017_is_blocker']).lower()}`",
        "",
        "## Generation parameters",
        "",
        "| parameter | value |",
        "|---|---|",
        f"| seed | `{report['exp_parameters']['seed']}` |",
        f"| groups per split | `{report['exp_parameters']['groups']}` |",
        f"| views | `{report['exp_parameters']['views']}` |",
        f"| splits | `{report['exp_parameters']['splits']}` |",
        f"| cases | `{report['exp_parameters']['cases']}` |",
        f"| evaluation cases per client | `{report['exp_parameters']['evaluation_cases_per_client']}` |",
        f"| capture classes | `{report['exp_parameters']['capture_classes']}` |",
        "",
        "The three sparse parameter variants reuse existing cases (they do not add cases or "
        "clients):",
        "",
        "| split | group | view | client | overrides |",
        "|---|---|---|---|---|",
    ]
    for row in report["exp_parameters"]["effect_variants"]:
        lines.append(f"| {row['split']} | {row['group_index']} | {row['view']} | "
                     f"`{row['client']}` | `{row['overrides']}` |")
    lines += [
        "",
        "## Observed transform values",
        "",
        "| dimension | values |",
        "|---|---|",
    ]
    for key, values in report["exp_parameters"]["observed_transform_values"].items():
        lines.append(f"| `{key}` | {', '.join(values) or '-'} |")
    lines += [
        "",
        "## Defects",
        "",
        f"{len(report['defects'])} defects.",
        "",
    ]
    for defect in report["defects"]:
        lines.append(f"- {defect}")
    if not report["defects"]:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "docs/corpus-v4-audit.json")
    parser.add_argument("--json-output", type=Path,
                        default=ROOT / "docs/corpus-v4-render-effects.json")
    parser.add_argument("--markdown-output", type=Path,
                        default=ROOT / "docs/corpus-v4-render-effects.md")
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
        "dimensions": len(report["dimensions"]),
        "out_of_scope": len(report["out_of_scope"]),
        "defects": len(report["defects"]),
        "json": str(args.json_output),
        "markdown": str(args.markdown_output),
    }, indent=2))
    if report["verdict"] != "covered":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
