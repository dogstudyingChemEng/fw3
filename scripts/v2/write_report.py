#!/usr/bin/env python3
"""Generate a human-readable SCFC-Select v2 report from final tables."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ART = Path("/home/kanghouyu/work/first_work_v3/artifacts/scfc_select_v2")
FINAL = ART / "final"


def fmt(value: float) -> str:
    return f"{value:.4f}"


def main() -> None:
    tables = json.loads((FINAL / "final_tables.json").read_text(encoding="utf-8"))
    lines = ["# SCFC-Select v2 report", ""]
    lines.append("Exploratory, test-informed method iteration. See LIMITATIONS.md.")
    lines.append("")
    lines.append("## Independent LoRA (dev)")
    lines.append("")
    lines.append("| seed | " + " | ".join(("conll2003", "scierc", "wnut17", "fewnerd")) + " | macro | bytes |")
    lines.append("|---|" + "---|" * 6)
    for seed, record in tables["independent"]["per_seed"].items():
        scenes = record["scenes"]
        macro = statistics.mean(item["dev_f1"] for item in scenes.values())
        total = sum(item["bytes"] for item in scenes.values())
        lines.append(f"| {seed} | " + " | ".join(fmt(scenes[s]['dev_f1']) for s in ("conll2003", "scierc", "wnut17", "fewnerd")) + f" | {fmt(macro)} | {total} |")
    lines.append("")
    lines.append("## SCFC-Select runs (dev)")
    lines.append("")
    lines.append("| run | conll2003 | scierc | wnut17 | fewnerd | macro | groups | bytes |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, record in tables["scfc_select"]["runs"].items():
        scenes = record["scenes"]
        lines.append(
            f"| {name} | " + " | ".join(fmt(scenes.get(s, 0.0)) for s in ("conll2003", "scierc", "wnut17", "fewnerd"))
            + f" | {fmt(record.get('macro_span_f1', 0.0))} | {record.get('group_count', 0)} | {record['cost']['deployment_total_bytes']} |"
        )
    lines.append("")
    select_runs = tables["scfc_select"]["runs"]
    isolated = 0
    shared = 0
    for record in select_runs.values():
        for scene, state in record.get("scene_states", {}).items():
            if state.get("kind") == "isolated":
                isolated += 1
            elif state.get("kind") == "shared":
                shared += 1
    non_seed = isolated + shared
    lines.append("## Sharing outcome")
    lines.append("")
    lines.append(f"- non-seed scene states: shared={shared}, isolated={isolated}")
    if non_seed and isolated / non_seed >= 0.5:
        lines.append("- Observation: most scenes isolate. The supported conclusion is **strong sharing is infeasible; conditional sharing is limited**, not that a shared basis generally replaces independent LoRA.")
    else:
        lines.append("- Observation: at least half of scene states are shared. Conditional sharing is supported only under the frozen dev acceptance and byte rules; see per-run groups/residual bytes.")
    lines.append("")
    lines.append("## Residual diagnostics (2048-example dev subset)")
    diag = tables.get("residual_diagnostics")
    if diag:
        for scene, record in diag.get("scenes", {}).items():
            lines.append(f"- {scene}: greedy `{record['greedy_rank1']['dev_f1_2048']}`, joint `{record['joint_rank_r']['dev_f1_2048']}`, block `{record['block_sparse']['dev_f1_2048']}`, isolation `{record['isolation']['dev_f1_2048']}`; greedy-missed-joint `{record['greedy_missed_joint_solution']}`")
    else:
        lines.append("- not available")
    lines.append("")
    routing = tables.get("routing")
    if routing:
        lines.append("## Routing (dev)")
        lines.append("")
        lines.append(f"- Oracle macro: `{fmt(routing['oracle']['macro_span_f1'])}`")
        lines.append(f"- Top-1 macro: `{fmt(routing['top1']['macro_span_f1'])}`, scene accuracy `{fmt(routing['top1']['routing_accuracy'])}`, group accuracy `{fmt(routing.get('group_routing_accuracy', 0.0))}`")
        lines.append(f"- selected policy: `{routing['selected_policy']}`")
        lines.append("")
    history = tables.get("history_sensitivity") or {}
    if any(history.values()):
        lines.append("## History sensitivity (dev)")
        lines.append("")
        for mode, record in history.items():
            if record:
                lines.append(f"- {mode}: macro `{fmt(record['macro_span_f1'])}`, bytes `{record['cost']['deployment_total_bytes']}`")
        lines.append("")
    test = tables.get("test_after_freeze") or {}
    if test:
        lines.append("## Test after freeze")
        lines.append("")
        for method, seeds in test.items():
            for seed, scenes in seeds.items():
                macro = statistics.mean(item["f1"] for item in scenes.values()) if scenes else 0.0
                audited = sum(1 for item in scenes.values() if item["audit_matches"])
                lines.append(f"- {method} seed {seed}: macro `{fmt(macro)}`, audited scenes `{audited}/{len(scenes)}`")
        lines.append("")
    lines.append("## Boundaries")
    lines.append("")
    for note in tables.get("notes", []):
        lines.append(f"- {note}")
    lines.append("- The design is test-informed; conclusions are exploratory and not leakage-free.")
    lines.append("- Failed or partial runs never enter means.")
    (FINAL / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", FINAL / "REPORT.md")


if __name__ == "__main__":
    main()
