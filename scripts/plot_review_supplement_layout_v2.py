"""R240 figures from complete, hash-bound review reports; never select a policy.

Usage: python scripts/plot_review_supplement.py --campaign NEW [--include-dare]
Use --validate-only to check inputs without producing any figure or result file.
The output directory is new-only; all figures use seed-level observations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
import tempfile
import textwrap


DATASETS = ("crossner", "fewnerd")
METRICS = ("entity_set", "span_multiset")
DATASET_LABELS = {"crossner": "CrossNER", "fewnerd": "Few-NERD"}
METRIC_LABELS = {"entity_set": "Entity-set F1", "span_multiset": "Exact-span F1"}
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
MARKERS = ("o", "s", "^", "D", "v")
REPORT_PATHS = {"rank": "tables/rank_sweep.json", "dare": "tables/dare.json",
                "counterfactual": "statistics/counterfactuals.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def number(value, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"Missing/nonfinite numeric value: {label}")
    return float(value)


def complete(value, label):
    require(value.get("status") == "complete", f"Incomplete evidence: {label}")


def population(record, metric, scene_count, *, reporting=True):
    row = record["metrics"][metric]["all_services"]
    if reporting:
        complete(row, f"{metric}/all_services")
        require(row["observed_count"] == scene_count, "Unobserved scene in population")
    require(row["denominator"] == scene_count, "Population denominator differs from registered scenes")
    require(row["undefined_count"] == 0, "Undefined recovery: refusing to silently drop a scene")
    count = number(row["violation_count"], "violation_count")
    require(count.is_integer() and 0 <= count <= scene_count, "Invalid violation count")
    recovery = number(row["minimum_recovery"], "minimum_recovery")
    f1 = number(row["macro_f1"], "macro_f1")
    require(recovery >= 0 and 0 <= f1 <= 1, "Invalid recovery/F1")
    return {"minimum_recovery": recovery, "macro_f1": f1, "violations": int(count),
            "denominator": scene_count, "violation_rate": count / scene_count}


def cost(record, *, reporting=True):
    row = record["cost" if reporting else "storage"]
    if reporting:
        complete(row, "deployment cost")
    out = {}
    for label in ("payload", "package"):
        actual = number(row[f"{label}_bytes"], f"{label}_bytes")
        reference = number(row[f"reference_{label}_bytes"], f"reference_{label}_bytes")
        savings = number(row[f"{label}_savings"], f"{label}_savings")
        require(actual > 0 and reference > 0 and actual.is_integer() and reference.is_integer(),
                "Deployment byte counts must be positive integers")
        require(math.isclose(savings, 1 - actual / reference, rel_tol=0, abs_tol=1e-12),
                "Savings must match measured bytes")
        out.update({f"{label}_bytes": int(actual), f"reference_{label}_bytes": int(reference),
                    f"{label}_savings": savings})
    require(bool(row.get("manifest_path")), "Actual package cost requires a routing manifest")
    out["manifest_path"] = row["manifest_path"]
    return out


def seed_inventory(block, cfg, dataset):
    expected = [str(seed) for seed in cfg[f"{dataset}_seeds"]]
    require(len(expected) == len(set(expected)) and bool(expected), "Invalid protocol seeds")
    require(block["expected_seeds"] == expected and set(block["per_seed"]) == set(expected),
            f"Incomplete or different seed inventory: {dataset}")
    return expected


def build_figure_data(rank, dare, counterfactual, cfg):
    """Validate the frozen reporter schemas and extract only observed values.

    Kept independent of plotting/filesystem code for small structural fixtures.
    No synthetic values, imputation, confidence intervals or rank selection occur.
    """
    kinds = ((rank, "postreview_rank_sweep_raw_report"),
             (dare, "postreview_dare_frozen_test_raw_report"),
             (counterfactual, "postreview_counterfactual_results"))
    for report, kind in kinds:
        require(report.get("kind") == kind, f"Unexpected report kind: {kind}")
        complete(report, kind)
    require(set(rank["datasets"]) == set(DATASETS)
            and set(counterfactual["datasets"]) == set(DATASETS), "Both datasets are required")
    require(rank["threshold"] == dare["threshold"] == 0.95, "Unexpected test recovery threshold")
    require(rank["split"] == dare["split"] == "test", "Figures require frozen test results")
    output = {"schema_version": 1, "threshold": 0.95, "sampling_unit": "seed",
              "population": "all registered services, including source",
              "rank": {}, "risk": {}, "dare": {},
              "scope": "Post-review descriptive visualizations; no new tuning or confirmatory claims"}
    for dataset in DATASETS:
        block = rank["datasets"][dataset]
        complete(block, dataset)
        seeds = seed_inventory(block, cfg, dataset)
        scenes = block["scenes"]
        require(len(scenes) == len(set(scenes)) and len(scenes) > 1, "Invalid scene inventory")
        ranks = sorted([3, 8, *cfg["rank_sweep"][dataset]])
        require(len(ranks) == len(set(ranks)) and block["registered_new_ranks"] == cfg["rank_sweep"][dataset],
                "Rank inventory differs from protocol")
        rows = []
        for seed in seeds:
            for value in ranks:
                record = block["per_seed"][seed][f"I{value}"]
                complete(record, f"{dataset}/{seed}/I{value}")
                require(record["rank_protocol"]["rank"] == value, "Rank metadata mismatch")
                rows.append({"seed": seed, "rank": value, "cost": cost(record),
                             "metrics": {metric: population(record, metric, len(scenes)) for metric in METRICS}})
        output["rank"][dataset] = {"seeds": seeds, "scenes": scenes, "ranks": ranks, "rows": rows}
        cf = counterfactual["datasets"][dataset]
        require(seed_inventory(cf, cfg, dataset) == seeds, "Counterfactual seed mismatch")
        policies = [*(f"tau_{value:.2f}" for value in cfg["tau_grid"]),
                    *(f"delta_{value:.2f}" for value in cfg["delta_grid"]), "J"]
        require(len(policies) == len(set(policies)), "Duplicate sensitivity policies")
        rows = []
        for seed in seeds:
            require(set(cf["per_seed"][seed]) == set(policies), "Incomplete sensitivity policy inventory")
            for policy in policies:
                record = cf["per_seed"][seed][policy]
                require(set(record["choices"]) == set(scenes), "Counterfactual omits a registered scene")
                require(record["storage"]["choices"] == record["choices"], "Cost/decision choices differ")
                family, value = ("J", None) if policy == "J" else (policy.split("_")[0], float(policy.split("_")[1]))
                rows.append({"seed": seed, "policy": policy, "family": family, "parameter": value,
                             "cost": cost(record, reporting=False),
                             "metrics": {metric: population(record, metric, len(scenes), reporting=False)
                                         for metric in METRICS}})
        output["risk"][dataset] = {"seeds": seeds, "scenes": scenes, "policies": policies, "rows": rows}
    seeds = seed_inventory(dare, cfg, "crossner")
    require(dare["scenes"] == rank["datasets"]["crossner"]["scenes"], "DARE scene inventory differs")
    require(sorted(dare["output_ranks"]) == [8, 16, 18], "Incomplete DARE output ranks")
    pairs = (("F2-src0", "DARE-r16"), ("F2", "DARE-r18"))
    rows = []
    for seed in seeds:
        for method in ("I8", "F2-src0", "F2", "DARE-r8", "DARE-r16", "DARE-r18"):
            record = dare["per_seed"][seed][method]
            complete(record, f"DARE/{seed}/{method}")
            rows.append({"seed": seed, "method": method, "cost": cost(record),
                         "metrics": {metric: population(record, metric, len(dare["scenes"])) for metric in METRICS}})
    output["dare"] = {"seeds": seeds, "scenes": dare["scenes"], "pairs": pairs, "rows": rows}
    return output


def load_data(campaign):
    cfg = read(campaign / "protocol.json")
    require(cfg.get("status") == "m0_frozen", "Formal protocol is not frozen")
    frozen = read(campaign / "m0_frozen.json")
    protocol_hash = sha256(campaign / "protocol.json")
    require(frozen["ready_for_formal_runs"] is True and frozen["protocol_sha256"] == protocol_hash,
            "M0/protocol identity differs")
    manifest_path = campaign / "tables/reporting_manifest.json"
    manifest = read(manifest_path)
    complete(manifest, "reporting manifest")
    require(manifest["protocol_sha256"] == protocol_hash, "Reports belong to another protocol")
    freeze_hash = sha256(campaign / "m0_frozen.json")
    require(manifest["m0_frozen_sha256"] == freeze_hash, "Reports belong to another M0 freeze")
    expected = {str(Path(path).resolve()): digest for path, digest in manifest["outputs_sha256"].items()}
    reports, hashes = {}, {}
    for name, filename in REPORT_PATHS.items():
        path = (campaign / filename).resolve()
        digest = sha256(path)
        require(expected.get(str(path)) == digest, f"Report not bound to completed manifest: {path}")
        reports[name] = read(path)
        require(reports[name]["reporting_provenance"]["protocol_sha256"] == protocol_hash,
                "Report protocol provenance mismatch")
        require(reports[name]["reporting_provenance"]["m0_frozen_sha256"] == freeze_hash,
                "Report M0 provenance mismatch")
        hashes[str(path)] = digest
    data = build_figure_data(reports["rank"], reports["dare"], reports["counterfactual"], cfg)
    data["provenance"] = {"protocol_sha256": protocol_hash, "m0_frozen_sha256": freeze_hash,
                          "reports_sha256": hashes, "reporting_manifest_sha256": sha256(manifest_path),
                          "layout_revision": "v2: external seed legends and non-overlapping parameter callouts",
                          "script_path": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
                          "created_at_utc": datetime.now(timezone.utc).isoformat()}
    return data


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "text.usetex": False,
                         "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none"})
    return plt


def rank_figure(plt, data):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), layout="constrained")
    for di, dataset in enumerate(DATASETS):
        block = data["rank"][dataset]
        for mi, metric in enumerate(METRICS):
            ax = axes[di, mi]
            for index, seed in enumerate(block["seeds"]):
                rows = [row for row in block["rows"] if row["seed"] == seed]
                ax.plot([row["rank"] for row in rows], [row["metrics"][metric]["minimum_recovery"] for row in rows],
                        marker=MARKERS[index], color=COLORS[index], linewidth=.8, markersize=4, label=f"Seed {seed}")
            ax.axhline(.95, color="0.25", linestyle="--", linewidth=1)
            ax.set_xticks(block["ranks"])
            ax.set_xlabel("Independent LoRA rank (tested values)")
            ax.set_ylabel(f"{DATASET_LABELS[dataset]}: minimum recovery\n{METRIC_LABELS[metric]} / I8 F1")
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01),
                      ncol=3, fontsize=7, handlelength=1.4)
    return fig


def risk_figure(plt, data):
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 7.0), layout="constrained")
    for di, dataset in enumerate(DATASETS):
        block = data["risk"][dataset]
        for fi, family in enumerate(("tau", "delta", "J")):
            ax = axes[di, fi]
            policies = [p for p in block["policies"] if p == family or p.startswith(family + "_")]
            key = []
            for mi, metric in enumerate(METRICS):
                xx, yy = [], []
                labels = {}
                for policy in policies:
                    rows = [r for r in block["rows"] if r["policy"] == policy]
                    x = [100 * r["cost"]["package_savings"] for r in rows]
                    y = [100 * r["metrics"][metric]["violation_rate"] for r in rows]
                    ax.scatter(x, y, s=12, marker=MARKERS[mi], color=COLORS[mi], alpha=.25)
                    xx.append(mean(x))
                    yy.append(mean(y))
                    parameter = rows[0]["parameter"]
                    label = "J" if parameter is None else f"{parameter:g}"
                    labels.setdefault((round(mean(x), 9), round(mean(y), 9)), []).append(label)
                ax.plot(xx, yy, color=COLORS[mi], marker=MARKERS[mi], linewidth=1,
                        markersize=5, label=METRIC_LABELS[metric])
                # Identical operating points share a label instead of obscuring one another.
                if mi == 0:
                    for index, ((x, y), labels_here) in enumerate(sorted(labels.items())):
                        letter = chr(65 + index)
                        key.append(f"{letter}: {', '.join(labels_here)}")
                        ax.annotate(letter, (x, y),
                                    xytext=(.15 + .7 * index / max(1, len(labels) - 1), .035),
                                    textcoords="axes fraction", fontsize=7, color=COLORS[mi],
                                    ha="center", va="bottom",
                                    arrowprops={"arrowstyle": "-", "linewidth": .45,
                                                "color": COLORS[mi], "alpha": .7})
            ax.axhline(0, color="0.65", linewidth=.6)
            family_label = {"tau": r"$\tau$ sensitivity", "delta": r"$\delta$ sensitivity", "J": "Joint gate J"}[family]
            key_text = "\n".join(textwrap.wrap("; ".join(key), width=43))
            ax.set_xlabel(f"Actual package savings (%)\n{family_label}\n{key_text}")
            ax.set_ylabel(f"{DATASET_LABELS[dataset]}: violation rate (%)")
            ax.margins(x=.22, y=.25)
            low, high = ax.get_ylim()
            ax.set_ylim(min(low, -2), max(high, 8))
            ax.legend(frameon=False, loc="best", fontsize=7)
    return fig


def dare_figure(plt, data):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), layout="constrained")
    block = data["dare"]
    for pi, pair in enumerate(block["pairs"]):
        for mi, metric in enumerate(METRICS):
            ax = axes[pi, mi]
            for index, seed in enumerate(block["seeds"]):
                rows = {r["method"]: r for r in block["rows"] if r["seed"] == seed}
                shift = (index - (len(block["seeds"]) - 1) / 2) * .055
                ax.plot([shift, 1 + shift], [rows[m]["metrics"][metric]["macro_f1"] for m in pair],
                        color=COLORS[index], marker=MARKERS[index], linewidth=.8, markersize=4, label=f"Seed {seed}")
            labels = []
            for method in pair:
                rows = [r for r in block["rows"] if r["method"] == method]
                payload = mean(r["cost"]["payload_bytes"] for r in rows) / 1e6
                package = mean(r["cost"]["package_bytes"] for r in rows) / 1e6
                labels.append(f"{method}\n{payload:.3f} MB payload\n{package:.3f} MB package")
            ax.set_xticks([0, 1], labels)
            ax.set_xlim(-.3, 1.3)
            ax.set_ylabel(f"CrossNER: macro {METRIC_LABELS[metric]}")
            ax.legend(frameon=False, loc="best", fontsize=7)
    return fig


CAPTIONS = {
    "rank_recovery": "Minimum scene recovery relative to I8, separately for each registered seed and both metrics. "
                     "All services include the source. "
                     "The dashed line is 0.95. Connecting segments only guide the eye between tested discrete ranks; "
                     "they do not assume monotonicity or identify an optimal rank. No scene-level error bars are used.",
    "sensitivity_risk_package": "Post-review sensitivity analyses, not newly selected main policies. Faint points are "
                     "individual seeds; connected large markers are arithmetic means across seeds. Risk is the fraction "
                     "of registered services with test recovery below 0.95; source is included. The x-axis uses actual "
                     "serialized packages plus routing manifest, relative to the matching I8 deployment. Letter callouts and the parameter key "
                     "belong to entity-set points. Coincident parameters share labels. No confidence "
                     "intervals or scene-independent sampling assumptions are introduced.",
    "dare_near_payload": "Paired CrossNER seed trajectories for entity-set and exact-span macro F1. F2-src0 is compared "
                     "with DARE-r16, and historical F2 with DARE-r18. Labels show observed mean tensor payload and "
                     "actual serialized package size, using decimal MB. Near tensor payload does not imply equal "
                     "representation or training/calibration budget. Three seed pairs are shown without significance "
                     "claims; the tests and Holm family remain in the source report.",
}


def render(data, output, include_dare=False):
    require(not output.exists(), f"Output already exists; choose a new directory: {output}")
    plt = plotting()
    output.parent.mkdir(parents=True, exist_ok=True)
    generators = {"rank_recovery": rank_figure, "sensitivity_risk_package": risk_figure}
    if include_dare:
        generators["dare_near_payload"] = dare_figure
    with tempfile.TemporaryDirectory(prefix=".r240-", dir=output.parent) as temporary:
        stage = Path(temporary) / "figures"
        stage.mkdir()
        files = {}
        for name, generator in generators.items():
            fig = generator(plt, data)
            try:
                for suffix in ("pdf", "svg", "png"):
                    path = stage / f"{name}.{suffix}"
                    fig.savefig(path, bbox_inches="tight", pad_inches=.06)
                    require(path.stat().st_size > 0, f"Empty rendered figure: {path}")
                    files[path.name] = sha256(path)
            finally:
                plt.close(fig)
        counts = "; ".join(f"{DATASET_LABELS[dataset]}: {len(data['rank'][dataset]['scenes'])} scenes, "
                           f"n={len(data['rank'][dataset]['seeds'])} seeds" for dataset in DATASETS) + "."
        captions = {name: CAPTIONS[name] + (" " + counts if name != "dare_near_payload" else "")
                    for name in generators}
        record = dict(data, figures_sha256=files, captions=captions,
                      output_formats=["pdf", "svg", "png"], scene_error_bars=False)
        (stage / "plot_review_supplement.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
        (stage / "figure_data.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "captions.md").write_text("\n\n".join(f"## {name}\n\n{captions[name]}" for name in generators) + "\n",
                                          encoding="utf-8")
        stage.rename(output)
    return {"status": "complete", "output": str(output), "figures": list(generators)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New-only output directory; default: NEW/figures/r240")
    parser.add_argument("--include-dare", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    try:
        data = load_data(campaign)
    except (FileNotFoundError, KeyError, ValueError) as error:
        parser.error(f"Complete, compatible reports are required before plotting: {error}")
    if args.validate_only:
        print(json.dumps({"status": "validated", "datasets": list(data["rank"]),
                          "report_hashes": data["provenance"]["reports_sha256"]}, indent=2))
        return
    result = render(data, args.output.resolve() if args.output else campaign / "figures/r240", args.include_dare)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
