"""CPU-only block freezes and reports for the supplemental experiment campaign.

Selection reads complete validation metrics only. Test reports require every
frozen seed/candidate, recheck persisted predictions against manifest gold, and
never replace a missing or unselected prediction with zero.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from scfc_lora.span_data import gold_entities
from scfc_lora.span_metrics import compute_span_metrics

from .data import load_scene_manifest
from .decisions import (POLICIES, account_deployment, evaluate_strategy,
                        freeze_decisions, i3_branch, m3_gate, paired_summary,
                        select_b1_config)
from .packages import load_package, payload_bytes
from .runtime import REPO_ROOT, atomic_json, examples_hash, file_hash, require_frozen

MERGE_RANKS = (8, 16, 18)
TA_LAMBDAS = (0.5, 1, 2, 3, 5)
SSR_COUNTS = (8, 32)


def ta_candidate(value: float, rank: int) -> str:
    return f"ta_l{value:g}_r{rank}".replace(".", "p")


def ssr_candidate(count: int, rank: int) -> str:
    return f"ssr_n{count}_r{rank}"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_once(path: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Refusing to replace frozen record: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def _context(campaign: Path, dataset: str):
    if dataset not in ("crossner", "fewnerd"):
        raise ValueError("Dataset must be crossner or fewnerd")
    config = _read(campaign / "protocol.json")
    require_frozen(campaign)
    manifest = campaign / "m0_data" / f"{dataset}_manifest.json"
    scenes = load_scene_manifest(manifest)
    seeds = [int(seed) for seed in config[f"{dataset}_seeds"]]
    source = "ai" if dataset == "crossner" else "source"
    if source not in scenes or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Invalid source/seed configuration")
    return config, scenes, seeds, source, manifest


def _paths(seed_dir: Path, scene: str, candidate: str) -> list[Path]:
    if candidate in ("i8", "i3"):
        return [seed_dir / scene / candidate / "deploy.pt"]
    if candidate in ("r0", "r1", "r2", "r4"):
        paths = [seed_dir / "dictionary.pt", seed_dir / scene / "coefficients.pt"]
        return paths if candidate == "r0" else paths + [seed_dir / scene / candidate / "deploy.pt"]
    return [seed_dir / "merges" / candidate / "deploy.pt"]


def _test_started(campaign: Path, dataset: str) -> bool:
    return any((campaign / dataset).glob("seed_*/*/*/test/predictions.jsonl"))


def _metric(seed_dir: Path, scene: str, candidate: str, split: str, scenes: dict,
            hashes: dict[str, str], protocol: dict) -> dict:
    directory = seed_dir / scene / candidate / split
    metrics, config = _read(directory / "metrics.json"), _read(directory / "eval_config.json")
    examples = scenes[scene][split]
    if metrics.get("samples") != len(examples):
        raise ValueError(f"Incomplete full-{split} metrics: {directory}")
    if config.get("example_ids") != [ex.example_id for ex in examples]:
        raise ValueError(f"Evaluation sample order differs from frozen manifest: {directory}")
    if config.get("schema_types") != scenes[scene]["types"]:
        raise ValueError(f"Evaluation schema differs from frozen manifest: {directory}")
    expected_identity = {
        "examples_sha256": examples_hash(examples),
        "prompt_parser_sha256": file_hash(REPO_ROOT / "scfc_lora/span_prompt.py"),
        "metric_sha256": file_hash(REPO_ROOT / "scfc_lora/span_metrics.py"),
        "batch_size": protocol["eval_batch"],
        "max_length": protocol["max_length"],
        "max_new_tokens": protocol["max_new_tokens"],
    }
    for field, expected in expected_identity.items():
        if config.get(field) != expected:
            raise ValueError(f"Evaluation content/generation identity differs: {directory}/{field}")
    identity = config.get("identity", {})
    for key, expected in (("scene", scene), ("candidate", candidate), ("split", split)):
        if identity.get(key) != expected:
            raise ValueError(f"Evaluation identity differs: {directory}/{key}")
    files = {}
    for path in _paths(seed_dir, scene, candidate):
        key = str(path.resolve())
        if key not in hashes:
            hashes[key] = file_hash(path)
        files[key] = hashes[key]
    if identity.get("files") != files:
        raise ValueError(f"Evaluation does not correspond to current deployment files: {directory}")
    for name in ("entity_set", "span_multiset"):
        score = float(metrics[name]["f1"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid {name} F1 in {directory}")
    return metrics


def write_i3_branch(campaign: str | Path) -> dict:
    """Register the seed13 CrossNER development branch before any formal test."""
    campaign = Path(campaign).resolve()
    config, scenes, seeds, _, manifest = _context(campaign, "crossner")
    if 13 not in seeds:
        raise ValueError("Registered I3 branch needs CrossNER seed13")
    path = campaign / "i3_branch.json"
    if not path.exists() and (_test_started(campaign, "crossner") or _test_started(campaign, "fewnerd")):
        raise ValueError("I3 branch must be registered before the first formal test")
    hashes: dict[str, str] = {}
    seed_dir = campaign / "crossner" / "seed_13"
    values = {scene: {candidate: _metric(seed_dir, scene, candidate, "val", scenes, hashes, config)["entity_set"]["f1"]
                      for candidate in ("i8", "i3")} for scene in scenes}
    result = i3_branch(values)
    result.update({"plan_version": config["plan_version"], "seed": 13,
                   "manifest_sha256": file_hash(manifest), "frozen_before_test": True,
                   "b4_i3_eval_split": "test_only", "b4_i3_checkpoint": "fixed_final_step"})
    _write_once(path, result)
    return result


def _b1_selection(seed_dir: Path, scenes: dict, mode: str, hashes: dict, config: dict) -> tuple[dict, dict]:
    if mode not in ("full", "matched_only"):
        raise ValueError("Unrecognized B1 budget mode")
    selections, baselines = {}, {"I3": {"choices": {scene: "i3" for scene in scenes}}}
    for rank in MERGE_RANKS:
        calibrated = mode == "full" or rank != 8
        for method, default, candidates in (
            ("TA", ta_candidate(1, rank), [ta_candidate(value, rank) for value in (TA_LAMBDAS if calibrated else (1,))]),
            ("SSR", ssr_candidate(8, rank), [ssr_candidate(value, rank) for value in (SSR_COUNTS if calibrated else (8,))]),
        ):
            scores = {candidate: mean(_metric(seed_dir, scene, candidate, "val", scenes, hashes, config)["entity_set"]["f1"]
                                      for scene in scenes) for candidate in candidates}
            selection = select_b1_config(scores, default, candidates)
            selection["calibrated"] = calibrated
            selections[f"{method}-r{rank}"] = selection
            baselines[f"{method}-r{rank}-default"] = {"choices": {scene: default for scene in scenes}}
            if calibrated:
                baselines[f"{method}-r{rank}-calibrated"] = {
                    "choices": {scene: selection["selected"] for scene in scenes}}
        baselines[f"TIES-r{rank}"] = {"choices": {scene: f"ties_r{rank}" for scene in scenes}}
    return selections, baselines


def freeze_block(campaign: str | Path, dataset: str) -> dict:
    """Freeze all seed decisions and the complete baseline test union together."""
    campaign = Path(campaign).resolve()
    config, scenes, seeds, source, manifest = _context(campaign, dataset)
    output = campaign / dataset / "test_freeze.json"
    if not output.exists() and _test_started(campaign, dataset):
        raise ValueError("Cannot construct a new decision freeze after formal test starts")
    if dataset == "crossner":
        branch = write_i3_branch(campaign)
    else:
        branch = _read(campaign / "i3_branch.json")
        if not branch.get("frozen_before_test"):
            raise ValueError("B4 I3 branch was not predeclared")
        if not _read(campaign / "m3_go.json").get("run_b4"):
            raise ValueError("B4 requires a positive M3 compute-allocation gate")
    all_val, extras, baselines, selections = {}, {}, {}, {}
    hashes: dict[str, str] = {}
    for seed in seeds:
        key = str(seed)
        seed_dir = campaign / dataset / f"seed_{seed}"
        gate = _read(seed_dir / "source_gate.json")
        if not gate.get("passed"):
            raise ValueError(f"Source r0 gate has not passed for seed {seed}")
        values = {}
        for scene in scenes:
            candidates = ("i8", "r0", "r2") if scene == source else ("i8", "r1", "r2", "r4")
            values[scene] = {candidate: _metric(seed_dir, scene, candidate, "val", scenes, hashes, config)["entity_set"]["f1"]
                             for candidate in candidates}
            if dataset == "crossner":
                values[scene]["i3"] = _metric(seed_dir, scene, "i3", "val", scenes, hashes, config)["entity_set"]["f1"]
        all_val[key] = values
        if dataset == "crossner":
            selections[key], baselines[key] = _b1_selection(seed_dir, scenes, config["b1_mode"], hashes, config)
        else:
            baselines[key] = {"I3": {"choices": {scene: "i3" for scene in scenes}}} if branch["enabled"] else {}
        extras[key] = {scene: sorted({item["choices"][scene] for item in baselines[key].values()}) for scene in scenes}
    record = freeze_decisions(all_val, seeds, source, {scene: value["types"] for scene, value in scenes.items()},
                              extra_test_candidates=extras)
    for seed, union in record["test_union"].items():
        seed_dir = campaign / dataset / f"seed_{seed}"
        for scene, names in union.items():
            for candidate in names:
                for path in _paths(seed_dir, scene, candidate):
                    key = str(path.resolve())
                    if path.exists():
                        if key not in hashes:
                            hashes[key] = file_hash(path)
                    else:
                        raise FileNotFoundError(f"Selected deployment package missing at freeze: {path}")
    record.update({"dataset": dataset, "plan_version": config["plan_version"],
                   "manifest_sha256": file_hash(manifest), "protocol": config,
                   "baselines": baselines, "b1_selection": selections,
                   "i3_branch": branch, "deployment_file_sha256": hashes})
    _write_once(output, record)
    return record


def _verified_prediction_metrics(seed_dir: Path, scene: str, candidate: str, scenes: dict,
                                 metrics: dict) -> tuple[dict, dict]:
    path = seed_dir / scene / candidate / "test" / "predictions.jsonl"
    examples = scenes[scene]["test"]
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            index = len(rows)
            if index >= len(examples):
                raise ValueError(f"Extra prediction rows in {path}")
            example = examples[index]
            if row["example_id"] != example.example_id or row["gold_entities"] != gold_entities(example):
                raise ValueError(f"Prediction/gold manifest mismatch at {path}:{index + 1}")
            if row["text"] != example.text or row["token_count"] != len(example.tokens):
                raise ValueError(f"Prediction text/token mismatch at {path}:{index + 1}")
            rows.append(row)
    if len(rows) != len(examples):
        raise ValueError(f"Incomplete prediction file: {path}")
    full = compute_span_metrics(rows, scenes[scene]["types"])
    for name in ("entity_set", "span_multiset"):
        for key in ("tp", "fp", "fn", "f1"):
            if not math.isclose(full[name][key], metrics[name][key], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Persisted metric differs from predictions: {path}/{name}/{key}")
    return full, compute_span_metrics(rows[:400], scenes[scene]["types"])


def _candidate_costs(seed_dir: Path, union: dict) -> tuple[dict, dict]:
    cache = {}
    def entry(paths: list[Path]) -> dict:
        absolute = [str(path.resolve()) for path in paths]
        for path, key in zip(paths, absolute):
            if key not in cache:
                cache[key] = {"payload_bytes": payload_bytes(load_package(path)), "package_bytes": path.stat().st_size}
        return {"payload_bytes": sum(cache[key]["payload_bytes"] for key in absolute),
                "package_bytes": sum(cache[key]["package_bytes"] for key in absolute),
                "storage_id": " + ".join(absolute)}
    dictionary = entry([seed_dir / "dictionary.pt"])
    candidates = {}
    for scene, names in union.items():
        candidates[scene] = {}
        for candidate in names:
            paths = _paths(seed_dir, scene, candidate)
            if candidate in ("r0", "r1", "r2", "r4"):
                paths = paths[1:]
            candidates[scene][candidate] = entry(paths)
    return candidates, dictionary


def _deployment_cost(campaign: Path, dataset: str, seed: str, method: str, choices: dict,
                     candidates: dict, dictionary: dict, reference_manifest_bytes: int) -> dict:
    seed_dir = campaign / dataset / f"seed_{seed}"
    files = sorted({str(path.relative_to(campaign)) for scene, candidate in choices.items()
                    for path in _paths(seed_dir, scene, candidate)})
    deployment = {"version": 1, "choices": choices, "files": files}
    path = campaign / dataset / "deployments" / f"seed_{seed}" / method / "manifest.json"
    _write_once(path, deployment)
    cost = account_deployment(choices, candidates, dictionary)
    manifest_bytes = path.stat().st_size
    cost["package_bytes"] += manifest_bytes
    cost["reference_package_bytes"] += reference_manifest_bytes
    cost["package_savings"] = 1 - cost["package_bytes"] / cost["reference_package_bytes"]
    cost["routing_manifest_bytes"] = manifest_bytes
    cost["reference_routing_manifest_bytes"] = reference_manifest_bytes
    cost["deployment_manifest"] = str(path.relative_to(campaign))
    cost["files"] = files
    return cost


def _basic_summary(values: list[float]) -> dict:
    return {"n": len(values), "mean": mean(values), "std_ddof1": stdev(values) if len(values) > 1 else None}


def _aggregate_methods(per_seed: dict) -> dict:
    names = set(next(iter(per_seed.values())))
    if any(set(methods) != names for methods in per_seed.values()):
        raise ValueError("Report methods differ between seeds")
    result = {}
    for method in sorted(names):
        rows = [methods[method] for methods in per_seed.values()]
        result[method] = {"mean_f1": _basic_summary([row["mean_f1"] for row in rows]),
                          "mean_span_f1": _basic_summary([row["mean_span_f1"] for row in rows]),
                          "payload_savings": _basic_summary([row["cost"]["payload_savings"] for row in rows]),
                          "package_savings": _basic_summary([row["cost"]["package_savings"] for row in rows]),
                          "payload_bytes": _basic_summary([row["cost"]["payload_bytes"] for row in rows]),
                          "package_bytes": _basic_summary([row["cost"]["package_bytes"] for row in rows]),
                          "feasible_seeds": sum(row["all_feasible"] for row in rows),
                          "total_seeds": len(rows),
                          "undefined_reference_count": sum(row["undefined_reference_count"] for row in rows),
                          "violation_count": sum(row["violation_count"] for row in rows)}
    return result


def _comparisons(per_seed: dict, dataset: str) -> dict:
    pairs = [("F2-src0", "F2"), ("V", "F2-src0"), ("V2", "V"), ("P", "V2"), ("O-P", "P")]
    if "I3" in next(iter(per_seed.values())):
        pairs.append(("P", "I3"))
    if dataset == "crossner":
        for left, rank in (("F2-src0", 16), ("F2", 18)):
            pairs.extend((left, f"{method}-r{rank}-calibrated") for method in ("TA", "SSR"))
            pairs.append((left, f"TIES-r{rank}"))
    return {f"{left} minus {right}": paired_summary(
        {seed: rows[left]["mean_f1"] for seed, rows in per_seed.items()},
        {seed: rows[right]["mean_f1"] for seed, rows in per_seed.items()}) for left, right in pairs}


def _training_ledger(campaign: Path, dataset: str, seeds: list[int], scenes: dict,
                     source: str, config: dict, include_i3: bool) -> dict:
    """Account for the full trained candidate pool, including unselected ranks."""
    rows = []
    for seed in seeds:
        for scene in scenes:
            names = ["i8", "r2"] if scene == source else ["i8", "r1", "r2", "r4"]
            if include_i3:
                names.append("i3")
            for candidate in names:
                path = campaign / dataset / f"seed_{seed}" / scene / candidate / "train_metrics.json"
                metrics = _read(path)
                expected_steps = config.get("residual_steps", 150) if candidate.startswith("r") else config.get(
                    f"{dataset}_steps", 200 if dataset == "crossner" else 300)
                if metrics["steps"] != expected_steps:
                    raise ValueError(f"Training steps differ from frozen protocol: {path}")
                elapsed = float(metrics["elapsed_seconds"])
                if not math.isfinite(elapsed) or elapsed < 0:
                    raise ValueError(f"Invalid training timing: {path}")
                rows.append({"seed": seed, "scene": scene, "candidate": candidate,
                             "steps": metrics["steps"], "elapsed_seconds": elapsed,
                             "record": str(path.relative_to(campaign))})
    return {"unique_training_runs": len(rows), "steps": sum(row["steps"] for row in rows),
            "summed_training_wall_seconds": sum(row["elapsed_seconds"] for row in rows),
            "per_run": rows,
            "scope": "Shared candidate pool counted once; excludes generation, merge, loading, and scheduling."}


def summarize_block(campaign: str | Path, dataset: str) -> dict:
    """Report the entire frozen test block, with gold-based metric verification."""
    campaign = Path(campaign).resolve()
    config, scenes, seeds, source, manifest = _context(campaign, dataset)
    freeze = _read(campaign / dataset / "test_freeze.json")
    if freeze["expected_seeds"] != [str(seed) for seed in seeds] or freeze["dataset"] != dataset:
        raise ValueError("Freeze seed/dataset does not match the protocol")
    if freeze["manifest_sha256"] != file_hash(manifest) or freeze["protocol"] != config:
        raise ValueError("Protocol/manifest changed after decision freeze")
    for filename, expected_hash in freeze["deployment_file_sha256"].items():
        if file_hash(Path(filename)) != expected_hash:
            raise ValueError(f"Validation deployment file changed after decision freeze: {filename}")
    training = _training_ledger(campaign, dataset, seeds, scenes, source, config,
                                include_i3=dataset == "crossner" or freeze["i3_branch"]["enabled"])
    per_seed, old400 = {}, {}
    hashes: dict[str, str] = {}
    for seed in map(str, seeds):
        seed_dir = campaign / dataset / f"seed_{seed}"
        full, subset = {}, {}
        for scene, names in freeze["test_union"][seed].items():
            full[scene], subset[scene] = {}, {}
            for candidate in names:
                metrics = _metric(seed_dir, scene, candidate, "test", scenes, hashes, config)
                full[scene][candidate], subset[scene][candidate] = _verified_prediction_metrics(
                    seed_dir, scene, candidate, scenes, metrics)
        candidates, dictionary = _candidate_costs(seed_dir, freeze["test_union"][seed])
        policies = freeze["seeds"][seed]["policies"]
        methods = {**policies, **freeze["baselines"][seed]}
        reference_choices = policies["I8"]["choices"]
        # Write the exact same routing representation for the independent
        # reference before pricing all other methods against it.
        reference = _deployment_cost(campaign, dataset, seed, "I8", reference_choices,
                                     candidates, dictionary, 0)
        reference_manifest_bytes = reference["routing_manifest_bytes"]
        per_seed[seed], old400[seed] = {}, {}
        for method, decision in methods.items():
            cost = _deployment_cost(campaign, dataset, seed, method, decision["choices"],
                                    candidates, dictionary, reference_manifest_bytes)
            for target, metric_cache in ((per_seed[seed], full), (old400[seed], subset)):
                entity = {scene: {candidate: row["entity_set"]["f1"] for candidate, row in rows.items()}
                          for scene, rows in metric_cache.items()}
                span = {scene: {candidate: row["span_multiset"]["f1"] for candidate, row in rows.items()}
                        for scene, rows in metric_cache.items()}
                result = evaluate_strategy(decision, entity, cost)
                span_result = evaluate_strategy(decision, span, cost)
                result["mean_span_f1"] = span_result["mean_f1"]
                result["span_evaluation"] = span_result
                result["mean_target_f1"] = mean(row["f1"] for scene, row in result["per_scene"].items() if scene != source)
                for scene, candidate in decision["choices"].items():
                    result["per_scene"][scene]["metric_counts"] = {
                        name: metric_cache[scene][candidate][name] for name in ("entity_set", "span_multiset")}
                target[method] = result
    report = {"dataset": dataset, "status": "complete", "plan_version": config["plan_version"],
              "expected_seeds": seeds, "source": source, "test_freeze": str((campaign / dataset / "test_freeze.json").relative_to(campaign)),
              "per_seed": per_seed, "aggregate": _aggregate_methods(per_seed),
              "paired_comparisons": _comparisons(per_seed, dataset),
              "training_cost": training,
              "note": "Empirical seed counts; not an equivalence or future deployment guarantee."}
    if dataset == "crossner":
        report["historical_first400_view"] = {"source": "same complete-test prediction files, first 400 rows per domain",
                                               "per_seed": old400, "aggregate": _aggregate_methods(old400),
                                               "paired_comparisons": _comparisons(old400, dataset)}
        gate = m3_gate({seed: rows["P"] for seed, rows in per_seed.items()}, seeds)
        gate.update({"source": "CrossNER complete official test", "test_freeze": report["test_freeze"],
                     "per_seed": {seed: {"all_feasible": rows["P"]["all_feasible"],
                                         "payload_savings": rows["P"]["cost"]["payload_savings"],
                                         "violation_scenes": rows["P"]["violation_scenes"],
                                         "undefined_reference_scenes": rows["P"]["undefined_reference_scenes"]}
                                  for seed, rows in per_seed.items()}})
        atomic_json(campaign / "m3_go.json", gate)
        report["m3_gate"] = gate
    atomic_json(campaign / dataset / "summary.json", report)
    (campaign / dataset / "summary.md").write_text(_block_markdown(report), encoding="utf-8")
    return report


def _table(aggregate: dict, names: list[str]) -> list[str]:
    lines = ["| 方法 | 宏实体F1均值±样本SD | 宏跨度F1 | 载荷B | 实际包B | 载荷节省 | 全域可行种子 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        row = aggregate[name]
        score = row["mean_f1"]
        sd = "NA" if score["std_ddof1"] is None else f"{score['std_ddof1']:.4f}"
        lines.append(f"| {name} | {score['mean']:.4f} ± {sd} | {row['mean_span_f1']['mean']:.4f} | "
                     f"{row['payload_bytes']['mean']:.0f} | {row['package_bytes']['mean']:.0f} | "
                     f"{100 * row['payload_savings']['mean']:.2f}% | {row['feasible_seeds']}/{row['total_seeds']} |")
    return lines


def _block_markdown(report: dict) -> str:
    dataset, aggregate = report["dataset"], report["aggregate"]
    lines = [f"# {dataset} 补实验结果", "", f"计划版本：{report['plan_version']}；状态：完整冻结测试块已完成。", "",
             "实体集合F1为主要精度指标，跨度F1为辅助指标；标准差使用ddof=1。实际包包含部署文件和路由清单。", ""]
    training = report["training_cost"]
    lines += [f"共享候选库共训练{training['unique_training_runs']}次、{training['steps']}步；"
              f"训练墙钟逐运行求和为{training['summed_training_wall_seconds'] / 3600:.2f}单卡小时，"
              "不含生成/合并/加载，也不等于多卡日历工期。", ""]
    if dataset == "crossner":
        lines += ["## 表A：同预算与低秩对照（完整test）", ""]
        lines += _table(aggregate, [name for name in aggregate if name not in ("V", "V2", "P", "O-P")])
        lines += ["", "## 表B/C：验证驱动机制与消融（完整test）", ""]
        lines += _table(aggregate, list(POLICIES))
        lines += ["", "CrossNER的O-P=P是预定schema/阈值产生的结构等价，不是新的筛查效果发现。", "",
                  "## 附录：历史前400条/域视图", ""]
        lines += _table(report["historical_first400_view"]["aggregate"], list(aggregate))
    else:
        lines += ["## 表D：新增类型组合外推", ""]
        lines += _table(aggregate, list(POLICIES) + (["I3"] if "I3" in aggregate else []))
        lines += ["", "源场景计入全域验收与存储；十目标宏F1、逐场景指标及违约记录见JSON。", "",
                  "Few-NERD官方test存在历史暴露，本结果不是完全未用样本上的确认。"]
    lines += ["", "## 配对种子差值（左减右）", "",
              "| 对比 | 均值差 | 95% t区间 |", "|---|---:|---:|"]
    for name, row in report["paired_comparisons"].items():
        interval = row["ci95"]
        label = "NA" if interval is None else f"[{interval[0]:.4f}, {interval[1]:.4f}]"
        lines.append(f"| {name} | {row['mean']:.4f} | {label} |")
    lines += ["", "仅3/5种子时区间不稳定；不把区间跨零或差异小于标准差称为等价。"]
    return "\n".join(lines) + "\n"


def write_campaign_report(campaign: str | Path) -> dict:
    """Summarize only completed blocks, explicitly identifying absent tables."""
    campaign = Path(campaign).resolve()
    datasets = {}
    lines = ["# 补实验执行汇总", ""]
    for dataset in ("crossner", "fewnerd"):
        path = campaign / dataset / "summary.json"
        if not path.exists():
            datasets[dataset] = {"status": "not_completed"}
            lines += [f"- {dataset}：未完成，{'表A/B/C' if dataset == 'crossner' else '表D'}无可报告结果。"]
        else:
            report = _read(path)
            datasets[dataset] = {"status": report["status"], "summary": str(path.relative_to(campaign)),
                                 "expected_seeds": report["expected_seeds"]}
            lines += [f"- {dataset}：{report['status']}，结果见 `{dataset}/summary.md`。"]
    gate_path = campaign / "m3_go.json"
    gate = _read(gate_path) if gate_path.exists() else None
    if gate is not None:
        lines += ["", f"M3：P在{gate['eligible_count']}/3种子同时全域可行且正节省；B4计算门槛{'通过' if gate['run_b4'] else '未通过'}。"]
        if not gate["run_b4"]:
            lines += ["B4按预定门槛不投入，不能补写外推结论。"]
    result = {"datasets": datasets, "m3_gate": gate,
              "status": "results_available" if all(x["status"] == "complete" for x in datasets.values()) else "incomplete"}
    atomic_json(campaign / "summary.json", result)
    (campaign / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--stage", choices=("i3-branch", "freeze", "summarize", "report"), required=True)
    parser.add_argument("--dataset", choices=("crossner", "fewnerd"), default="crossner")
    args = parser.parse_args()
    if args.stage == "i3-branch":
        result = write_i3_branch(args.campaign)
    elif args.stage == "freeze":
        result = freeze_block(args.campaign, args.dataset)
    elif args.stage == "summarize":
        result = summarize_block(args.campaign, args.dataset)
    else:
        result = write_campaign_report(args.campaign)
    print(json.dumps({"stage": args.stage, "dataset": args.dataset, "status": result.get("status", "complete")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
