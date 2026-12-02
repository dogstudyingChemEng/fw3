"""Plot frozen supplemental summaries and separately labelled payload algebra.

No validation/test predictions are selected or regenerated here. Missing complete
summaries produce no empirical plot. Explicit theoretical constants require a
source note; by default tensor sizes are read from actual CPU deployment files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("I8", "F2", "F2-src0", "V", "V2", "P", "O-P")
RISK_METHODS = (*POLICIES, "I3")
METRICS = ("entity_set", "span_multiset")
COLORS = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#882255")
MARKERS = ("o", "s", "^", "D", "P")


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _number(value, label, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid numeric value: {label}")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"Value outside range: {label}")
    return value


def _basis_values(B, C):
    if type(B) is not int or B <= 0 or B % 8 or type(C) is not int or C < 0:
        raise ValueError("B must be a positive multiple of 8; C a nonnegative integer")


def theoretical_rows(B: int, C: int, ns=range(2, 25)) -> list[dict]:
    """Ideal tensor payload; at least one source plus one target, residual rank=2."""
    _basis_values(B, C)
    rows = []
    for n in ns:
        if type(n) is not int or n < 2:
            raise ValueError("Scene counts must be integers >= 2: one source and at least one target")
        reference = n * B
        costs = {"I8": reference, "I3": 3 * n * B // 8,
                 "F2": B + n * (B // 4 + C),
                 "F2-src0": B + (n - 1) * (B // 4) + n * C}
        for method, payload in costs.items():
            savings = Fraction(reference - payload, reference)
            rows.append({"n": n, "method": method, "payload_bytes": payload,
                         "reference_payload_bytes": reference, "savings": float(savings),
                         "savings_exact": str(savings), "payload_per_scene_over_B": float(Fraction(payload, reference)),
                         "B": B, "C": C, "C_over_B_exact": str(Fraction(C, B)),
                         "scope": "theoretical_ideal_payload_not_measured_accuracy"})
    return rows


def derive_cost_basis(campaign, explicit_b=None, explicit_c=None, basis_note=None):
    campaign = Path(campaign)
    if explicit_b is not None or explicit_c is not None:
        _basis_values(explicit_b, explicit_c)
        if not isinstance(basis_note, str) or not basis_note.strip():
            raise ValueError("Explicit constants require a nonempty basis_note")
        return {"B": explicit_b, "C": explicit_c, "kind": "explicit_documented_constants",
                "basis_note": basis_note, "source_files": []}
    config = read(campaign / "protocol.json")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scfc_lora.supplement.packages import load_package, payload_bytes
    for dataset, source in (("crossner", "ai"), ("fewnerd", "source")):
        for seed in config[f"{dataset}_seeds"]:
            directory = campaign / dataset / f"seed_{seed}"
            paths = {"i8": directory / source / "i8/deploy.pt", "r2": directory / source / "r2/deploy.pt",
                     "dictionary": directory / "dictionary.pt", "coefficients": directory / source / "coefficients.pt"}
            if not all(path.is_file() for path in paths.values()):
                continue
            packs = {name: load_package(path) for name, path in paths.items()}
            B, C = payload_bytes(packs["i8"]), payload_bytes(packs["coefficients"])
            _basis_values(B, C)
            if payload_bytes(packs["dictionary"]) != B or payload_bytes(packs["r2"]) * 4 != B:
                raise ValueError("Actual packages do not satisfy the stated fixed-rank payload model")
            modules = set(packs["i8"]["modules"])
            if any(set(pack["modules"]) != modules for pack in packs.values()):
                raise ValueError("Cost-basis packages cover different modules")
            for key in modules:
                if (packs["i8"]["modules"][key]["A"].shape[0] != 8
                        or packs["r2"]["modules"][key]["A"].shape[0] != 2
                        or packs["dictionary"]["modules"][key]["U"].shape[1] != 8
                        or packs["coefficients"]["modules"][key]["c"].numel() != 8):
                    raise ValueError("Cost-basis package ranks differ from I8/r2 assumptions")
            return {"B": B, "C": C, "kind": "actual_tensor_payload_dimensions",
                    "basis_note": "CPU tensor payload: rank-8 adapter/dictionary, rank-2 residual, rank-8 coefficients; no file headers or routing metadata.",
                    "source_files": [{"role": name, "path": str(path.resolve()), "sha256": sha256(path),
                                      "payload_bytes": payload_bytes(packs[name])} for name, path in paths.items()]}
    raise ValueError("No complete package basis; provide both --B/--C and --basis-note")


def _scene_ratios(record):
    scenes = record["per_scene"]
    if not scenes:
        raise ValueError("Empty scene inventory")
    ratios = {}
    for name, row in scenes.items():
        f1 = _number(row["f1"], f"{name}/f1", 0, 1)
        reference = _number(row["i8_f1"], f"{name}/i8_f1", 0, 1)
        ratio = f1 / reference if reference > 0 else None
        stored = row["recovery"]
        if (ratio is None and stored is not None) or (ratio is not None and (
                stored is None or not math.isclose(_number(stored, "recovery", 0), ratio, rel_tol=1e-12, abs_tol=1e-12))):
            raise ValueError("Summary recovery differs from its recorded F1/reference")
        ratios[name] = ratio
    return ratios


def _cost(cost):
    for field in ("payload_bytes", "package_bytes", "reference_payload_bytes", "reference_package_bytes"):
        if type(cost[field]) is not int or cost[field] < (1 if field.startswith("reference_") else 0):
            raise ValueError(f"Invalid byte count: {field}")
    for kind in ("payload", "package"):
        value = _number(cost[f"{kind}_savings"], f"{kind}_savings")
        if not math.isclose(value, 1 - cost[f"{kind}_bytes"] / cost[f"reference_{kind}_bytes"], abs_tol=1e-12):
            raise ValueError("Summary savings differs from actual byte accounting")


def collect_risk_rows(summary: dict, expected_seeds, plan_version: str) -> list[dict]:
    expected = [str(seed) for seed in expected_seeds]
    if (summary.get("status") != "complete" or summary.get("plan_version") != plan_version
            or not expected or len(expected) != len(set(expected))
            or list(map(str, summary["expected_seeds"])) != expected
            or set(summary["per_seed"]) != set(expected)):
        raise ValueError("A complete, matching frozen summary for every registered seed is required")
    i3_present = ["I3" in summary["per_seed"][seed] for seed in expected]
    if any(i3_present) and not all(i3_present):
        raise ValueError("I3 must be measured for every registered seed or absent from the summary")
    risk_methods = RISK_METHODS if all(i3_present) else POLICIES
    rows = []
    for seed in expected:
        methods = summary["per_seed"][seed]
        if not set(POLICIES).issubset(methods):
            raise ValueError("Summary omits a registered strategy")
        for method in risk_methods:
            result = methods[method]
            _cost(result["cost"])
            if set(result["per_scene"]) != set(result["span_evaluation"]["per_scene"]):
                raise ValueError("Entity and span metrics cover different scenes")
            if method == "I3" and set(result["per_scene"]) != set(methods["I8"]["per_scene"]):
                raise ValueError("I3 must cover the same scene inventory as I8")
            for metric, record in (("entity_set", result), ("span_multiset", result["span_evaluation"])):
                ratios = _scene_ratios(record)
                defined = all(value is not None for value in ratios.values())
                minimum = min(ratios.values()) if defined else None
                threshold = _number(record["threshold"], "threshold", 0, 1)
                failed = sum(value is not None and value < threshold for value in ratios.values())
                undefined = sum(value is None for value in ratios.values())
                feasible = defined and failed == 0
                if (type(record["all_feasible"]) is not bool or record["all_feasible"] != feasible
                        or record["violation_count"] != failed or record["undefined_reference_count"] != undefined):
                    raise ValueError("Summary feasibility does not match scene recoveries")
                mean_f1 = _number(record["mean_f1"], "mean_f1", 0, 1)
                rows.append({"dataset": summary["dataset"], "seed": seed, "method": method, "metric": metric,
                             "risk": 1 - minimum if defined else None, "min_recovery": minimum,
                             "risk_definition": "1 - minimum scene F1/I8_F1, including source; undefined if any reference is zero",
                             "status": "defined" if defined else "undefined_reference", "scene_count": len(ratios),
                             "undefined_reference_count": undefined, "violation_count": failed,
                             "violation_fraction": failed / len(ratios) if defined else None, "threshold": threshold,
                             "all_feasible": feasible, "mean_f1": mean_f1,
                             "savings": result["cost"]["payload_savings"],
                             **{key: result["cost"][key] for key in ("payload_bytes", "package_bytes", "payload_savings", "package_savings",
                                                                     "reference_payload_bytes", "reference_package_bytes")}})
    return rows


def summary_tables(summary, risk_rows):
    """Table B: scene results/counts; table C: frozen assignments and full inventory."""
    scenes, strategies = [], []
    risk_index = {(row["seed"], row["method"], row["metric"]): row for row in risk_rows}
    source = summary["source"]
    for seed in map(str, summary["expected_seeds"]):
        for method in POLICIES:
            result = summary["per_seed"][seed][method]
            if source not in result["per_scene"]:
                raise ValueError("Summary omits the dictionary source")
            choices = {scene: value["candidate"] for scene, value in result["per_scene"].items()}
            for scene, value in result["per_scene"].items():
                span = result["span_evaluation"]["per_scene"][scene]
                if value["candidate"] not in {"i8", "r0", "r1", "r2", "r4"} or span["candidate"] != value["candidate"]:
                    raise ValueError("Core strategy contains an unknown or inconsistent frozen choice")
                row = {"dataset": summary["dataset"], "seed": seed, "method": method, "scene": scene,
                       "is_source": scene == source, "candidate": value["candidate"]}
                for label, metric, record, selected in (("entity", "entity_set", result, value),
                                                        ("span", "span_multiset", result["span_evaluation"], span)):
                    recovery = selected["recovery"]
                    row.update({f"{label}_f1": selected["f1"], f"{label}_i8_f1": selected["i8_f1"],
                                f"{label}_recovery": recovery, f"{label}_undefined_reference": recovery is None,
                                f"{label}_violation": recovery is not None and recovery < record["threshold"],
                                f"{label}_feasible": recovery is not None and recovery >= record["threshold"]})
                    for count in ("tp", "fp", "fn"):
                        number = value["metric_counts"][metric][count]
                        if type(number) is not int or number < 0:
                            raise ValueError("Raw TP/FP/FN must be nonnegative integers")
                        row[f"{label}_{count}"] = number
                scenes.append(row)
            entity, span = (risk_index[seed, method, metric] for metric in METRICS)
            independent_targets = sum(candidate == "i8" for scene, candidate in choices.items() if scene != source)
            strategies.append({"dataset": summary["dataset"], "seed": seed, "method": method,
                               "entity_mean_f1": entity["mean_f1"], "span_mean_f1": span["mean_f1"],
                               "entity_all_feasible": entity["all_feasible"], "span_all_feasible": span["all_feasible"],
                               "entity_risk": entity["risk"], "span_risk": span["risk"],
                               "entity_threshold": entity["threshold"], "span_threshold": span["threshold"],
                               "entity_violation_count": entity["violation_count"], "span_violation_count": span["violation_count"],
                               "entity_undefined_reference_count": entity["undefined_reference_count"],
                               "span_undefined_reference_count": span["undefined_reference_count"],
                               "source_candidate": choices[source], "dictionary_open": result["cost"]["dictionary_open"],
                               "independent_target_count": independent_targets,
                               "shared_target_count": len(choices) - 1 - independent_targets,
                               "target_fallback_count": independent_targets if method in {"V", "V2", "P", "O-P"} else None,
                               **{f"selected_{candidate}_scene_count": sum(value == candidate for value in choices.values())
                                  for candidate in ("i8", "r0", "r1", "r2", "r4")},
                               "choices_json": json.dumps(choices, sort_keys=True),
                               **{key: entity[key] for key in ("payload_bytes", "package_bytes", "payload_savings", "package_savings",
                                                               "reference_payload_bytes", "reference_package_bytes")}})
    return scenes, strategies


def scene_storage_rows(summary, scene_rows, campaign):
    """Join already selected inventory totals; never open packages or apportion global costs."""
    campaign = Path(campaign).resolve()
    dataset = summary["dataset"]
    if dataset not in {"crossner", "fewnerd"}:
        raise ValueError("Unknown storage inventory dataset")
    local, global_rows = {}, []
    for seed in map(str, summary["expected_seeds"]):
        if not seed.isdigit():
            raise ValueError("Invalid inventory seed path component")
        seed_root = campaign / dataset / f"seed_{seed}"
        for method in POLICIES:
            result = summary["per_seed"][seed][method]
            cost = result["cost"]
            _cost(cost)
            if type(cost["dictionary_open"]) is not bool or not isinstance(cost.get("inventory"), dict):
                raise ValueError("Missing or invalid selected storage inventory")
            expected = {}
            for scene, selected in result["per_scene"].items():
                if not isinstance(scene, str) or scene in {"", ".", ".."} or "/" in scene or "\\" in scene:
                    raise ValueError("Invalid inventory scene path component")
                candidate = selected["candidate"]
                directory = seed_root / scene
                if candidate == "i8":
                    paths = [directory / "i8/deploy.pt"]
                elif candidate == "r0":
                    paths = [directory / "coefficients.pt"]
                elif candidate in {"r1", "r2", "r4"}:
                    paths = [directory / "coefficients.pt", directory / candidate / "deploy.pt"]
                else:
                    raise ValueError("Unknown selected storage candidate")
                expected[frozenset(map(str, paths))] = scene
            dictionary_paths = frozenset([str(seed_root / "dictionary.pt")])
            seen_scenes, seen_files = set(), set()
            dictionary = None
            for entry, byte_counts in cost["inventory"].items():
                if not isinstance(entry, str) or not isinstance(byte_counts, dict):
                    raise ValueError("Invalid inventory entry")
                parts = entry.split(" + ")
                paths = frozenset(parts)
                if len(parts) != len(paths) or seen_files.intersection(paths):
                    raise ValueError("Ambiguous or duplicate inventory paths")
                for field in ("payload_bytes", "package_bytes"):
                    if type(byte_counts.get(field)) is not int or byte_counts[field] < 0:
                        raise ValueError("Inventory bytes must be nonnegative integers")
                seen_files.update(paths)
                if paths == dictionary_paths:
                    dictionary = {**byte_counts, "entry": entry}
                    continue
                scene = expected.get(paths)
                if scene is None or scene in seen_scenes:
                    raise ValueError("Inventory paths do not uniquely match the selected scene/candidate")
                seen_scenes.add(scene)
                local[seed, method, scene] = {
                    "local_payload_bytes": byte_counts["payload_bytes"],
                    "local_package_bytes": byte_counts["package_bytes"],
                    "local_inventory_entry": entry,
                    "local_files_json": json.dumps(sorted(parts)),
                    "local_cost_scope": "scene_adapter_excludes_shared_dictionary_routing_and_base"}
            if seen_scenes != set(result["per_scene"]):
                raise ValueError("Inventory must contain exactly one entry per selected scene")
            shared = any(row["candidate"].startswith("r") for row in result["per_scene"].values())
            if (dictionary is not None) != cost["dictionary_open"] or shared != cost["dictionary_open"]:
                raise ValueError("Dictionary inventory/open state differs from selected candidates")
            manifest = f"{dataset}/deployments/seed_{seed}/{method}/manifest.json"
            routing = cost.get("routing_manifest_bytes")
            if type(routing) is not int or routing < 0 or cost.get("deployment_manifest") != manifest:
                raise ValueError("Invalid global routing manifest accounting")
            dictionary = dictionary or {"payload_bytes": 0, "package_bytes": 0, "entry": ""}
            sums = {kind: sum(local[seed, method, scene][f"local_{kind}_bytes"] for scene in seen_scenes)
                    for kind in ("payload", "package")}
            if (sums["payload"] + dictionary["payload_bytes"] != cost["payload_bytes"]
                    or sums["package"] + dictionary["package_bytes"] + routing != cost["package_bytes"]):
                raise ValueError("Local plus global inventory bytes do not equal strategy totals")
            global_rows.append({"dataset": dataset, "seed": seed, "method": method,
                                "dictionary_open": cost["dictionary_open"],
                                "dictionary_payload_bytes": dictionary["payload_bytes"],
                                "dictionary_package_bytes": dictionary["package_bytes"],
                                "dictionary_inventory_entry": dictionary["entry"],
                                "routing_manifest_bytes": routing, "deployment_manifest": manifest,
                                "scene_local_payload_bytes_total": sums["payload"],
                                "scene_local_package_bytes_total": sums["package"],
                                "strategy_payload_bytes": cost["payload_bytes"],
                                "strategy_package_bytes": cost["package_bytes"],
                                "cost_scope": "global_adapter_overhead_not_apportioned_to_scenes_excludes_base"})
    row_keys = [(str(row["seed"]), row["method"], row["scene"]) for row in scene_rows]
    if len(row_keys) != len(set(row_keys)) or set(row_keys) != set(local):
        raise ValueError("Table B scene coverage differs from selected storage inventory")
    return [{**row, **local[key]} for row, key in zip(scene_rows, row_keys)], global_rows


def paired_mechanism_rows(strategy_rows):
    """Differences of already frozen choices, not a new selector or experiment."""
    index = {(row["seed"], row["method"]): row for row in strategy_rows}
    rows = []
    pairs = (("F2-src0", "F2"), ("V", "F2-src0"), ("V2", "V"), ("P", "V2"), ("O-P", "P"))
    fields = ("entity_mean_f1", "span_mean_f1", "payload_savings", "package_savings",
              "entity_violation_count", "span_violation_count",
              "entity_undefined_reference_count", "span_undefined_reference_count")
    for seed in dict.fromkeys(row["seed"] for row in strategy_rows):
        for left, right in pairs:
            a, b = index[seed, left], index[seed, right]
            rows.append({"dataset": a["dataset"], "seed": seed, "comparison": f"{left} minus {right}",
                         "left": left, "right": right, "difference_direction": "left_minus_right",
                         **{field + "_delta": a[field] - b[field] for field in fields}})
    return rows


def grouped_risk_rows(scene_rows, strategy_rows):
    costs = {(row["seed"], row["method"]): row for row in strategy_rows}
    groups = {}
    for row in scene_rows:
        if row["is_source"]:
            continue
        scene = row["scene"]
        if len(scene) < 2 or scene[0] not in "HML" or not scene[1:].isdigit():
            raise ValueError("Unexpected Few-NERD target group; cannot silently omit it")
        groups.setdefault((row["seed"], row["method"], scene[0]), []).append(row)
    rows = []
    for (seed, method, group), entries in sorted(groups.items()):
        ratios = [entry["entity_recovery"] for entry in entries]
        defined = all(value is not None for value in ratios)
        rows.append({"dataset": "fewnerd", "seed": seed, "method": method, "group": group,
                     "metric": "entity_set", "scene_count": len(entries),
                     "risk": 1 - min(ratios) if defined else None,
                     "status": "defined" if defined else "undefined_reference",
                     "threshold": costs[seed, method]["entity_threshold"],
                     "savings": costs[seed, method]["payload_savings"],
                     "cost_scope": "whole_service_inventory_not_group_cost",
                     "dependence_note": "H/M/L scenes may share text; not independent domains"})
    return rows


def _csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plotting():
    if "MPLCONFIGDIR" not in os.environ:
        os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="supplement-plots-")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                         "legend.fontsize": 8, "savefig.bbox": "tight", "savefig.dpi": 300})
    return plt


def _save(fig, output, stem):
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(output / f"{stem}.{suffix}")


def _scatter_figure(plt, output, stem, rows, panel_key, panels):
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 3.15), squeeze=False)
    seeds = sorted({row["seed"] for row in rows}, key=int)
    methods = [method for method in RISK_METHODS if any(row["method"] == method for row in rows)]
    for ax, (panel, label) in zip(axes[0], panels):
        plotted = 0
        for row in rows:
            if row[panel_key] != panel or row["risk"] is None:
                continue
            ax.scatter(row["savings"] * 100, row["risk"] * 100, s=36,
                       marker=MARKERS[seeds.index(row["seed"]) % len(MARKERS)],
                       color=COLORS[RISK_METHODS.index(row["method"])], alpha=0.75, linewidths=0.7)
            plotted += 1
        if not plotted:
            ax.text(0.5, 0.5, "No defined full-scene\nreference ratios", ha="center", va="center", transform=ax.transAxes)
        thresholds = {row["threshold"] for row in rows if row[panel_key] == panel}
        if len(thresholds) != 1:
            raise ValueError("A risk panel needs one common frozen recovery threshold")
        ax.axhline(100 * (1 - thresholds.pop()), color="0.5", linestyle=":", linewidth=0.8)
        ax.set_ylabel(f"{label}\nWorst relative F1 loss (%)")
    method_handles = [Line2D([], [], color=COLORS[RISK_METHODS.index(method)], marker="o", linestyle="", label=method)
                      for method in methods]
    seed_handles = [Line2D([], [], color="0.25", marker=MARKERS[i % len(MARKERS)], linestyle="", label=f"seed {seed}")
                    for i, seed in enumerate(seeds)]
    fig.legend(handles=method_handles, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=len(methods), frameon=False)
    fig.legend(handles=seed_handles, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=5, frameon=False)
    fig.supxlabel("Adapter payload savings across all scenes (%)", y=0.005, fontsize=9)
    fig.tight_layout(w_pad=1.5, rect=(0, 0.08, 1, 1))
    _save(fig, output, stem)
    plt.close(fig)


def generate(campaign, output, max_n=24, explicit_b=None, explicit_c=None, basis_note=None):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    if type(max_n) is not int or max_n < 2:
        raise ValueError("max_n must be an integer >= 2")
    protocol = read(campaign / "protocol.json")
    basis = derive_cost_basis(campaign, explicit_b, explicit_c, basis_note)
    gap = Fraction(1, 8) - Fraction(basis["C"], basis["B"])
    crossover = {}
    for method, opening in (("F2-src0", Fraction(3, 4)), ("F2", Fraction(1))):
        threshold = opening / gap if gap > 0 else None
        crossover[method] = {"strict_N_greater_than_exact": str(threshold) if threshold is not None else None,
                             "first_integer_N": math.floor(threshold) + 1 if threshold is not None else None,
                             "comparison": "ideal payload strictly smaller than independent I3; no accuracy equivalence"}
    theory = theoretical_rows(basis["B"], basis["C"], range(2, max_n + 1))
    empirical, states = {}, {}
    for dataset in ("crossner", "fewnerd"):
        path = campaign / dataset / "summary.json"
        if not path.exists() or read(path).get("status") != "complete":
            states[dataset] = {"status": "no_complete_summary", "empirical_figures_generated": False}
            patterns = (f"risk_savings_{dataset}*", f"table_B_{dataset}*", f"table_C_{dataset}*")
            if output.exists() and any(any(output.glob(pattern)) for pattern in patterns):
                raise ValueError("Existing empirical plot lacks a current complete summary; use a fresh output directory")
            continue
        summary = read(path)
        if summary["dataset"] != dataset:
            raise ValueError("Summary dataset identity mismatch")
        risks = collect_risk_rows(summary, protocol[f"{dataset}_seeds"], protocol["plan_version"])
        scene_rows, strategy_rows = summary_tables(summary, risks)
        scene_rows, global_storage = scene_storage_rows(summary, scene_rows, campaign)
        empirical[dataset] = (risks, scene_rows, strategy_rows, global_storage)
        states[dataset] = {"status": "complete", "empirical_figures_generated": True,
                           "summary": str(path), "summary_sha256": sha256(path),
                           "seed_count": len(protocol[f"{dataset}_seeds"]),
                           "risk_methods": [method for method in RISK_METHODS if any(row["method"] == method for row in risks)],
                           "undefined_risk_rows": sum(row["risk"] is None for row in risks)}
    output.mkdir(parents=True, exist_ok=True)
    _csv(output / "cost_theoretical.csv", theory)
    plt = _plotting()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for method, color, style in (("I8", COLORS[0], "--"), ("I3", COLORS[4], ":"),
                                 ("F2", COLORS[1], "-"), ("F2-src0", COLORS[3], "-")):
        rows = [row for row in theory if row["method"] == method]
        ax.plot([row["n"] for row in rows], [row["payload_per_scene_over_B"] for row in rows],
                color=color, linestyle=style, label=method, linewidth=1.4,
                marker="o" if max_n == 2 else None, markersize=3)
    for n in (5, 11):
        if n <= max_n:
            ax.axvline(n, color="0.8", linewidth=0.6)
    ax.set_xlabel("Number of served scenes N (including source)")
    ax.set_ylabel("Ideal adapter payload per scene / B\n(theoretical)")
    if max_n == 2:
        ax.set_xlim(1.8, 2.2)
        ax.set_xticks([2])
    else:
        ax.set_xlim(2, max_n)
        ticks = {2, max_n, *range(5, max_n + 1, 5)}
        if max_n >= 11:
            ticks.discard(10)
            ticks.add(11)
        ax.set_xticks(sorted(ticks))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4)
    fig.tight_layout()
    _save(fig, output, "cost_theoretical")
    plt.close(fig)
    notes = ["# 补实验图表说明", "", "## 理论成本曲线", "",
             f"`cost_theoretical` 使用 B={basis['B']:,} B、C={basis['C']:,} B；依据：{basis['basis_note']}",
             "适用范围为N≥2，即至少一个源和一个共享目标；图和CSV均不包含N=1。N包含源，目标固定r2，F2保留源r2，F2-src0源r0，I3按独立秩3线性载荷计算。曲线仅为增量适配器的理想张量载荷，不含共同共享的冻结基座、文件头、路由元数据、回退、精度或GPU内存。",
             "公式：I8=NB；I3=3NB/8；F2=B+N(B/4+C)；F2-src0=B+(N−1)B/4+NC。无目标共享时字典关闭，不属于此全共享开字典曲线的适用范围。",
             "N=5与N=11的竖线只是场景数参照，不是CrossNER与Few-NERD构成的经验规模交叉曲线；这些数据集不作为可比规模点。", "",
             "## 经验风险图与表B/C", "",
             "风险图与CSV使用相应完整summary.json顶层per_seed中的七策略；若全部登记种子都有实测I3，另纳入独立秩三对照。I3缺失时不补点，也不从理论载荷曲线推造精度；部分种子或场景缺失则拒绝生成。历史前400条视图不进入这些图表，也不进行候选重选。每点为一个方法/种子，双指标分面，无置信区间或等价结论。",
             "风险定义为1−最小逐场景(F1/I8 F1)，包含源；参考F1为0时该点风险未定义，CSV保留为空并标记，图中不画成零。负风险及负节省均保留，不截断。横轴为全部在服场景的增量适配器载荷节省，实际适配器包字节及其节省另存CSV；两者均不计共同共享的冻结基座，不表示含基座的总模型磁盘或运行显存节省。虚线为5%恢复率损失阈值。相同坐标可能重叠，未添加数值抖动。",
             "表B/C及机制差量仍限于原七策略，不把I3误当作共享机制策略。表B为逐域候选、实体集合/精确跨度F1、恢复率、违约与原始TP/FP/FN。表C为逐seed策略、全域可行性、双F1、payload/实际包与冻结选择。target_fallback_count仅对V/V2/P/O-P定义，计选为独立i8的目标数；其中O-P可包含schema筛出，summary不区分隔离原因。固定策略和I8留空。", ""]
    notes.insert(-1, "CrossNER中P与O-P因所有目标通过既定模式门槛而结构等价，两套点在图中重叠；图例保留两者，不加抖动、也不将重叠视为独立筛查收益。")
    notes.insert(-1, "机制差量CSV逐seed报告F2-src0−F2、V−F2-src0、V2−V、P−V2、O-P−P的宏双F1、双节省、违约数与未定义数差量，全部为左减右；没有新增训练、预测或选择。")
    notes.insert(-1, "CSV中的F1、恢复率、风险、节省及其差量均保留比例原值；图中风险/节省乘100显示，差量0.01对应1个百分点。字节与TP/FP/FN为原始整数。")
    notes.insert(-1, "表B追加local_payload_bytes/local_package_bytes及原inventory条目，按已选场景精确映射：独立i8包，或系数加已选残差；源r0仅计系数。共享字典不摊入每域，路由文件也不摊入；二者在table_B_<dataset>_storage_global.csv逐策略单列。逐域local载荷之和加一次字典等于策略payload；逐域local包之和加一次字典包及routing_manifest_bytes等于策略package。只用已审summary中的inventory，不重读未选候选；所有分项仍排除共同冻结基座。")
    notes.insert(8, f"相对I3的严格载荷交叉：F2-src0从整数N={crossover['F2-src0']['first_integer_N']}起更省，F2从N={crossover['F2']['first_integer_N']}起更省（None表示不存在有限交叉）。精确有理数阈值见manifest；不意味着F1相等。")
    for dataset, state in states.items():
        if state["status"] != "complete":
            notes.append(f"- {dataset}：尚无完整summary，未生成任何经验风险图或表B/C数据。")
            continue
        risks, scenes, strategies, global_storage = empirical[dataset]
        _csv(output / f"risk_savings_{dataset}.csv", risks)
        _csv(output / f"table_B_{dataset}_scenes.csv", scenes)
        _csv(output / f"table_B_{dataset}_storage_global.csv", global_storage)
        _csv(output / f"table_C_{dataset}_strategies.csv", strategies)
        _csv(output / f"table_C_{dataset}_mechanism_deltas.csv", paired_mechanism_rows(strategies))
        _scatter_figure(plt, output, f"risk_savings_{dataset}", risks, "metric",
                        [("entity_set", "Entity-set recovery"), ("span_multiset", "Exact-span recovery")])
        notes.append(f"- {dataset}：{state['seed_count']}个种子，{state['undefined_risk_rows']}行风险未定义；未定义行保留在CSV、排除出散点。")
        if dataset == "fewnerd":
            grouped = grouped_risk_rows(scenes, strategies)
            _csv(output / "risk_savings_fewnerd_groups.csv", grouped)
            _scatter_figure(plt, output, "risk_savings_fewnerd_groups", grouped, "group",
                            [(group, f"{group} targets: entity-set recovery") for group in "HML"])
            notes.extend(["", "B4的H/M/L图使用组内最差实体集合恢复率，横轴仍是相同的全部在服场景增量适配器总账，不是组成本。分组不含源，主图和总账仍含源；共同共享的冻结基座不计入。场景可能共享文本，不能视为独立领域或独立重复实验。"])
    manifest = {"plan_version": protocol["plan_version"], "protocol_sha256": sha256(campaign / "protocol.json"),
                "script_sha256": sha256(__file__), "basis": basis, "ideal_payload_crossovers": crossover, "datasets": states,
                "theoretical_n_range": [2, max_n],
                "theoretical_only": not empirical, "risk_definition": "1-min(scene F1/I8 F1); any zero reference makes risk undefined",
                "figure_review": "Not assessed by this script; inspect rendered figures and source CSVs before publication",
                "outputs": []}
    (output / "README.md").write_text("\n".join(notes) + "\n")
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            manifest["outputs"].append({"path": path.name, "sha256": sha256(path)})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-n", type=int, default=24)
    parser.add_argument("--B", type=int, dest="explicit_b")
    parser.add_argument("--C", type=int, dest="explicit_c")
    parser.add_argument("--basis-note")
    args = parser.parse_args()
    result = generate(args.campaign, args.output or args.campaign / "figures", args.max_n,
                      args.explicit_b, args.explicit_c, args.basis_note)
    print(json.dumps({"theoretical_only": result["theoretical_only"], "datasets": result["datasets"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
