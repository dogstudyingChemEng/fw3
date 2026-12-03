"""Plot completed follow-up summaries without selecting methods or changing results.

Usage: python scripts/plot_review_followup.py --campaign artifacts/followup_20261203_v1
Use --validate-only to check the two summary schemas without creating outputs.
Figures, plot data, provenance and captions are written to CAMPAIGN/figures.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile


METRICS = ("entity_set", "span_multiset")
METRIC_LABELS = {"entity_set": "Entity-set", "span_multiset": "Exact-span"}
SEEDS = ("13", "42", "123")
SCENES = ("ai", "literature", "music", "politics", "science")
METHODS = ("I2-alpha16", "I2-alpha2r", "I4-alpha16", "I4-alpha2r")
SEED_COLORS = ("#0072B2", "#D55E00", "#009E73")
SEED_MARKERS = ("o", "s", "^")
STEMS = ("alpha_minimum_recovery", "dense_dev_comparison")
FORMATS = ("pdf", "svg", "png")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"Missing or nonfinite number: {label}")
    return float(value)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(report, kind, split):
    require(report.get("status") == "complete", f"Incomplete report: {kind}")
    require(report.get("kind") == kind and report.get("split") == split,
            f"Unexpected report kind/split: {kind}")
    require(tuple(str(seed) for seed in report["seeds"]) == SEEDS
            and set(report["per_seed"]) == set(SEEDS), "Expected all three registered seeds")
    require(tuple(report["scenes"]) == SCENES, "Expected all five CrossNER domains")


def build_figure_data(alpha, dense):
    """Validate reporter schemas and extract observations; no imputation or inference.

    An undefined recovery is rejected explicitly instead of dropping its domain.
    This structural check complements the reporting CLI's raw-evidence audit;
    it does not independently repeat that audit or verify every raw artifact.
    """
    _inventory(alpha, "followup_fixed_scaling_control", "test")
    _inventory(dense, "postreview_dense_merge_diagnostic", "val")
    require(alpha["threshold"] == .95, "Unexpected recovery threshold")
    require(set(alpha["methods"]) == {"I8", *METHODS}, "Incomplete alpha method inventory")
    alpha_rows = []
    for seed in SEEDS:
        for method in METHODS:
            row = alpha["per_seed"][seed][method]
            require(row["status"] == "complete", f"Incomplete alpha record: {seed}/{method}")
            rank = int(method[1])
            expected_alpha = 16 if method.endswith("alpha16") else 2 * rank
            protocol = row["training_protocol"]
            require(protocol["rank"] == rank and protocol["alpha"] == expected_alpha
                    and protocol["alpha_over_rank"] == expected_alpha / rank,
                    f"Scaling identity differs: {seed}/{method}")
            metrics = {}
            for metric in METRICS:
                scores = row["metrics"][metric]
                scenes, population = scores["per_scene"], scores["all_services"]
                require(set(scenes) == set(SCENES), f"Missing alpha domains: {seed}/{method}/{metric}")
                require(population["status"] == "complete" and population["denominator"] == 5
                        and population["observed_count"] == 5 and population["undefined_count"] == 0,
                        f"Incomplete or undefined recovery: {seed}/{method}/{metric}")
                recovery = {scene: number(value["recovery"], f"{seed}/{method}/{metric}/{scene}")
                            for scene, value in scenes.items()}
                require(all(value >= 0 for value in recovery.values()), "Negative recovery")
                minimum = min(recovery.values())
                require(math.isclose(minimum, population["minimum_recovery"], rel_tol=0, abs_tol=1e-12),
                        "Reported minimum differs from per-domain recoveries")
                require(population["all_feasible"] == (minimum >= alpha["threshold"]),
                        "All-domain feasibility disagrees with recovery threshold")
                metrics[metric] = {"minimum_recovery": minimum, "per_scene": recovery}
            alpha_rows.append({"seed": seed, "method": method, "rank": rank,
                               "alpha": expected_alpha, "metrics": metrics})
    dense_rows = []
    for seed in SEEDS:
        candidates = dense["per_seed"][seed]["candidates"]
        require(bool(candidates), f"No dense candidates for seed {seed}")
        ordered = sorted(candidates.items(), key=lambda item: (
            item[1]["config"]["drop_rate"], item[1]["config"]["lambda_value"], item[0]))
        for name, candidate in ordered:
            cfg = candidate["config"]
            drop, value = number(cfg["drop_rate"], "drop rate"), number(cfg["lambda_value"], "lambda")
            require(0 <= drop < 1 and value > 0 and cfg["name"] == name, "Invalid dense candidate identity")
            require(set(candidate["low_rank_comparisons"]) == {"16", "18"},
                    f"Missing matched p/lambda comparisons: {seed}/{name}")
            paths = {"dense": candidate, **{f"r{rank}": record for rank, record
                     in candidate["low_rank_comparisons"].items()}}
            metrics = {}
            for metric in METRICS:
                values = {}
                for label, record in paths.items():
                    require(set(record["per_scene"]) == set(SCENES), f"Incomplete dev macro: {seed}/{name}")
                    observed = [number(record["per_scene"][scene]["metrics"][metric]["f1"],
                                       f"{seed}/{name}/{label}/{metric}/{scene}") for scene in SCENES]
                    score = number(record["macro_f1"][metric], "macro F1")
                    require(all(0 <= f1 <= 1 for f1 in observed)
                            and math.isclose(score, sum(observed) / 5, rel_tol=0, abs_tol=1e-12),
                            "Dev macro F1 disagrees with the five domain scores")
                    values[label] = score
                metrics[metric] = values
            dense_rows.append({"seed": seed, "candidate": name, "drop_rate": drop,
                               "lambda_value": value, "metrics": metrics})
    require(len(dense_rows) == dense["dense_candidate_seed_units"] == 7,
            "Expected the seven registered dense candidate-by-seed units")
    return {"schema_version": 1, "seeds": list(SEEDS), "scenes": list(SCENES),
            "threshold": alpha["threshold"], "alpha": alpha_rows, "dense": dense_rows,
            "alpha_sampling_unit": "seed; minimum over five domains; three paired seeds",
            "dense_sampling_unit": "separate candidate-by-seed diagnostic; five-domain dev macro F1",
            "scope": "Post-review descriptive figures; no hypothesis test, new tuning or rank selection"}


def load_data(campaign):
    paths = {name: campaign / "summary" / f"{name}.json"
             for name in ("alpha_control", "dense_diagnostics")}
    reports = {}
    for name, path in paths.items():
        require(path.is_file(), f"Completed summary is missing: {path}; run the reporting CLI first")
        reports[name] = json.loads(path.read_text(encoding="utf-8"))
    data = build_figure_data(reports["alpha_control"], reports["dense_diagnostics"])
    data["provenance"] = {"summary_sha256": {str(path.resolve()): sha256(path) for path in paths.values()},
                          "script_path": str(Path(__file__).resolve()), "script_sha256": sha256(__file__),
                          "created_at_utc": datetime.now(timezone.utc).isoformat()}
    return data


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
                         "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .7, "text.usetex": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
                         "svg.hashsalt": "review-followup-v1"})
    return plt


def alpha_figure(plt, data):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), sharey=True)
    indexed = {(row["seed"], row["method"]): row for row in data["alpha"]}
    positions = (0, 1, 2.7, 3.7)
    values = [row["metrics"][metric]["minimum_recovery"]
              for row in data["alpha"] for metric in METRICS]
    low, high = min(min(values), .95), max(max(values), 1.0)
    padding = max(.035, .12 * (high - low))
    for panel, (ax, metric) in enumerate(zip(axes, METRICS)):
        ax.axhline(1.0, color=".8", linewidth=.7, zorder=1)
        ax.axhline(data["threshold"], color=".35", linestyle="--", linewidth=1, zorder=1)
        for index, seed in enumerate(SEEDS):
            offset = (index - 1) * .075
            xs = [x + offset for x in positions]
            ys = [indexed[seed, method]["metrics"][metric]["minimum_recovery"] for method in METHODS]
            for start in (0, 2):
                ax.plot(xs[start:start + 2], ys[start:start + 2], color=SEED_COLORS[index],
                        linewidth=.9, alpha=.6, zorder=2)
            ax.scatter(xs, ys, color=SEED_COLORS[index], marker=SEED_MARKERS[index], s=32,
                       edgecolor="white", linewidth=.45, zorder=3, label=f"Seed {seed}")
        ax.set_xticks(positions, [r"I2, $\alpha=16$", r"I2, $\alpha=2r$",
                                 r"I4, $\alpha=16$", r"I4, $\alpha=2r$"])
        ax.set_xlim(-.3, 4.0)
        ax.set_ylim(max(0, low - padding), high + padding)
        ax.set_title(f"({'ab'[panel]}) {METRIC_LABELS[metric]} recovery", loc="left")
        ax.grid(axis="y", color=".92", linewidth=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Minimum recovery across five domains")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.54, 1.0), ncol=3, frameon=False)
    fig.text(.5, .025, "Each point: one seed's five-domain minimum. Paired seeds: n = 3. Dashed line: 0.95.",
             ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(left=.085, right=.985, bottom=.17, top=.83, wspace=.15)
    return fig


def dense_figure(plt, data):
    rows = data["dense"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.0), sharey=True)
    styles = (("r16", "#0072B2", "o", "Rank 16 (BF16 factors)"),
              ("r18", "#009E73", "s", "Rank 18 (BF16 factors)"),
              ("dense", "#D55E00", "D", "Dense (FP32 increment)"))
    labels = [f"Seed {row['seed']} | {'TA' if row['drop_rate'] == 0 else 'DARE'}\n"
              + f"p={row['drop_rate']:g}, " + rf"$\lambda={row['lambda_value']:g}$" for row in rows]
    for panel, (ax, metric) in enumerate(zip(axes, METRICS)):
        maximum = 0.0
        for position, row in enumerate(rows):
            values = row["metrics"][metric]
            maximum = max(maximum, *values.values())
            ax.plot([min(values.values()), max(values.values())], [position, position],
                    color=".72", linewidth=1, zorder=1)
            if position > 0 and row["seed"] != rows[position - 1]["seed"]:
                ax.axhline(position - .5, color=".85", linewidth=.7, linestyle=":")
        for name, color, marker, label in styles:
            ax.scatter([row["metrics"][metric][name] for row in rows], list(range(len(rows))),
                       color=color, marker=marker, s=35 if name == "dense" else 31,
                       edgecolor="white", linewidth=.45, zorder=3 if name == "dense" else 2, label=label)
        ax.set_yticks(range(len(rows)), labels)
        ax.set_ylim(len(rows) - .5, -.5)
        ax.set_xlim(0, min(1.0, max(.05, maximum * 1.1)))
        ax.set_title(f"({'ab'[panel]}) {METRIC_LABELS[metric]} macro F1", loc="left")
        ax.set_xlabel("Five-domain development macro F1")
        ax.grid(axis="x", color=".92", linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.58, .99), ncol=3,
               frameon=False, columnspacing=1.1, handletextpad=.35)
    fig.text(.5, .035, "Development set only; same p and lambda within each row. Different precision paths and storage budgets.",
             ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(left=.205, right=.985, bottom=.15, top=.86, wspace=.14)
    return fig


CAPTIONS = """# Follow-up figure captions

## Figure 1 — Fixed-scaling control

CrossNER test recovery under independent ranks 2 and 4, comparing fixed alpha = 16 with alpha = 2r. Each point is the minimum F1 recovery across all five domains relative to the same-seed, same-domain I8 reference. Colours and markers identify three seeds; lines connect paired runs at the same rank. Entity-set and exact-span metrics are reported separately. The dashed line marks recovery 0.95; a seed passes only when all five domains meet this threshold. The sampling unit is a seed (n = 3), not one of the 15 domain–seed pairs. This is a post-review control on historically exposed test data, with no new rank selection or equivalence claim.

## Figure 2 — Dense development-set diagnostic

Five-domain CrossNER development macro F1 for the seven registered candidate–seed units. Each row compares an untruncated dense increment with historical rank-16 and rank-18 results using the same drop probability p and merge scale lambda; p = 0 denotes TA. Historical development-selected settings are reused. Rows are separate diagnostics, not independent replicates of a common method, and no confidence intervals are implied. Dense evaluation uses an FP32 increment and a single linear operation; historical BF16-stored factors are loaded as FP32 and use two linear operations. These comparisons do not match storage budgets, and differences cannot be attributed solely to rank truncation. Neither figure replaces the frozen main results.
"""


def write_figures(campaign, data, *, overwrite=False):
    output = campaign / "figures"
    names = [f"{stem}.{extension}" for stem in STEMS for extension in FORMATS]
    names += ["followup_plot_data.json", "followup_captions.md", "followup_figures_manifest.json"]
    conflicts = [str(output / name) for name in names if (output / name).exists()]
    require(overwrite or not conflicts, "Refusing to overwrite figures; use --overwrite: " + ", ".join(conflicts))
    plt = plotting()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".followup-stage-", dir=output) as temporary:
        stage = Path(temporary)
        for stem, render in zip(STEMS, (alpha_figure, dense_figure)):
            fig = render(plt, data)
            try:
                for extension in FORMATS:
                    fig.savefig(stage / f"{stem}.{extension}", bbox_inches="tight", facecolor="white")
            finally:
                plt.close(fig)
        (stage / "followup_plot_data.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
        (stage / "followup_captions.md").write_text(CAPTIONS, encoding="utf-8")
        manifest = {"status": "complete", "provenance": data["provenance"],
                    "outputs_sha256": {name: sha256(stage / name) for name in names[:-1]},
                    "figures": list(STEMS), "formats": list(FORMATS)}
        (stage / names[-1]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in names:
            (stage / name).replace(output / name)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path, help="Completed follow-up campaign directory")
    parser.add_argument("--validate-only", action="store_true", help="Validate summaries without writing figures")
    parser.add_argument("--overwrite", action="store_true", help="Replace this script's existing figure outputs")
    args = parser.parse_args()
    try:
        campaign = args.campaign.resolve()
        data = load_data(campaign)
        result = {"status": "validated", "alpha_seed_method_units": len(data["alpha"]),
                  "dense_candidate_seed_units": len(data["dense"])}
        if not args.validate_only:
            result.update(status="complete", output=str(write_figures(campaign, data, overwrite=args.overwrite)))
        print(json.dumps(result))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(2, f"Follow-up figures: {error}\n")


if __name__ == "__main__":
    main()
