"""Export an explicit, data-free review bundle from local experiment artifacts.

Run from any directory: python scripts/export_review_records.py [--output records]
This does not train, infer, access the network, or modify source artifacts.
JSON exports are documented summary views, not copies of the raw audit archive.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
OLD = Path("artifacts/supplement_20261201_v1")
NEW = Path("artifacts/review_supplement_20261202_v1")
PLAN = Path("refine-logs/peer_review_20261202")
DATA_KEYS = {
    "tokens",
    "input_ids",
    "generated_token_ids",
    "gold",
    "entities",
    "raw_prediction",
    "parsed_predictions",
    "example_id",
    "raw_text",
}
HEAVY_KEYS = {
    "input_sha256",
    "audited_input_hashes",
    "artifact_sha256",
    "original_root_files_sha256",
    "prediction_evidence",
    "authoritative_input_manifest",
    "trace_path",
    "verifier_evidence_sha256",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def select(value, keys):
    return {key: value[key] for key in keys if key in value}


def assert_no_examples(value, trail=""):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in DATA_KEYS:
                raise ValueError(f"Dataset/sample field in export: {trail}/{key}")
            assert_no_examples(item, f"{trail}/{key}")
    elif isinstance(value, list):
        for item in value:
            assert_no_examples(item, trail)


def scrub(value):
    if isinstance(value, dict):
        return {
            key: scrub(item) for key, item in value.items() if key not in HEAVY_KEYS
        }
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, str):
        value = value.replace(str(ROOT) + "/", "")
        value = value.replace(str(ROOT), "<REPOSITORY_ROOT>")
        value = value.replace("/home/kanghouyu/models/", "<LOCAL_MODEL_DIR>/")
        value = value.replace("/home/kanghouyu/miniconda3/bin/python", "python")
        value = value.replace(
            "/home/kanghouyu/.codex/attachments/", "<LOCAL_ATTACHMENTS>/"
        )
        value = value.replace("/home/kanghouyu/.codex/skills/", "<LOCAL_SKILLS>/")
        return value
    return value


def summary_view(kind, value):
    if kind == "rank":
        result = select(value, ("kind", "status", "threshold", "split", "limitations"))
        result["datasets"] = {
            name: select(
                block,
                (
                    "expected_seeds",
                    "source",
                    "scenes",
                    "registered_new_ranks",
                    "methods",
                    "aggregate",
                    "paired_descriptive_comparisons",
                    "status",
                ),
            )
            for name, block in value["datasets"].items()
        }
        return result
    if kind == "counterfactual":
        result = select(value, ("kind", "status", "threshold", "scope"))
        result["datasets"] = {
            name: select(block, ("source", "expected_seeds", "aggregate"))
            for name, block in value["datasets"].items()
        }
        return result
    if kind == "dare":
        return select(
            value,
            (
                "kind",
                "threshold",
                "split",
                "status",
                "expected_seeds",
                "scenes",
                "source",
                "output_ranks",
                "mode",
                "aggregate",
                "primary_comparisons",
                "holm",
                "limitations",
            ),
        )
    if kind == "cost":
        result = select(
            value,
            (
                "status",
                "recorded_at_utc",
                "protocol_sha256",
                "expected_formal_rows",
                "count_checks",
                "worker_costs_by_stage",
                "worker_costs_by_purpose",
                "receipt_status_counts",
                "per_gpu_worker_presence_seconds",
                "any_gpu_worker_presence_seconds",
                "first_to_last_worker_wall_seconds",
                "limits",
            ),
        )
        result["formal_training"] = select(
            value["formal_training"], ("models", "steps", "train_loop_seconds")
        )
        result["failed_training"] = select(
            value["failed_training"], ("known_completed_updates",)
        )
        result["generation_counts"] = {
            key: select(block, ("completed_units", "completed_rows", "partial_rows"))
            for key, block in value["predictions"].items()
        }
        result["formal_svd_calls"] = sum(
            row["svd_calls"] for row in value["dare_construction"]
        )
        result["engineering_svd"] = select(
            value["engineering_svd"], ("calls", "svd_seconds")
        )
        result["engineering_train_steps"] = sum(
            row["steps"] for row in value["engineering_training"]
        )
        result["classification_correction"] = select(
            value["classification_correction"],
            (
                "recorded_at_utc",
                "reason",
                "changed_fields",
                "scientific_counts_and_predictions_unchanged",
            ),
        )
        return result
    if kind == "completion":
        return select(
            value,
            (
                "status",
                "completed_at_utc",
                "plan_version",
                "scope",
                "completed_registered_jobs",
                "formal_models",
                "formal_steps",
                "formal_svd_calls",
                "formal_generated_rows",
                "engineering_generated_rows",
                "archived_failed_prediction_rows",
                "known_failed_completed_updates",
                "blocks",
                "extensions",
                "author_deterministic_audit",
                "semantic_audit",
                "not_claimed",
            ),
        )
    if kind == "figure":
        return select(
            value,
            (
                "schema_version",
                "threshold",
                "sampling_unit",
                "population",
                "rank",
                "risk",
                "dare",
                "scope",
                "captions",
                "output_formats",
                "scene_error_bars",
            ),
        )
    return value


def sources():
    files = {}

    def add(source, destination, kind):
        files[Path(source)] = (Path(destination), kind)

    for name in (
        "FINAL_EXPERIMENT_REPORT.md",
        "claim_evidence.md",
        "METHOD_COST_NOTES.md",
        "DATA_DEFINITION_ADDENDUM.md",
        "EXPERIMENT_AUDIT.md",
        "ENVIRONMENT.md",
    ):
        add(OLD / name, Path("20261201") / name, "markdown")
    for name in (
        "FINAL_REPORT.md",
        "claim_evidence.md",
        "review_response_map.md",
        "ENVIRONMENT.md",
    ):
        add(NEW / name, Path("20261202") / name, "markdown")
    for name in (
        "PAPER_DRAFT_completed.md",
        "TEXT_REVISION_FINAL_APPLICATION.md",
        "FINAL_ACCEPTANCE.md",
        "LITERATURE_SCOPE_MEMO.md",
    ):
        add(NEW / "writing" / name, Path("20261202/writing") / name, "markdown")
    add(
        NEW / "audit/terminal/EXPERIMENT_AUDIT.md",
        "20261202/audit/EXPERIMENT_AUDIT.md",
        "markdown",
    )
    add(
        NEW / "audit/terminal/EXPERIMENT_AUDIT.json",
        "20261202/audit/EXPERIMENT_AUDIT.json",
        "json",
    )
    add(
        NEW / "EXPERIMENT_TRACKER_completed.md",
        "20261202/EXPERIMENT_TRACKER.md",
        "markdown",
    )
    add(
        PLAN / "EXPERIMENT_PLAN_20261202_184912.md",
        "20261202/EXPERIMENT_PLAN.md",
        "markdown",
    )
    for family in ("rank_sweep", "counterfactuals", "dare"):
        for level in ("scenes", "populations"):
            name = f"{family}_{level}.csv"
            add(NEW / "tables" / name, Path("20261202/tables") / name, "csv")
    add(NEW / "tables/rank_sweep.json", "20261202/tables/rank_sweep.json", "rank")
    add(NEW / "tables/dare.json", "20261202/tables/dare.json", "dare")
    add(
        NEW / "statistics/counterfactuals.json",
        "20261202/statistics/counterfactuals.json",
        "counterfactual",
    )
    for name in (
        "cluster_bootstrap_test.json",
        "validation_noise_crossner.json",
        "validation_noise_fewnerd.json",
        "threshold_timeline.json",
    ):
        add(NEW / "statistics" / name, Path("20261202/statistics") / name, "json")
    add(NEW / "cost_ledger_corrected.json", "20261202/cost_summary.json", "cost")
    add(
        NEW / "execution_completion.json",
        "20261202/completion_summary.json",
        "completion",
    )
    add(NEW / "environment_spec.json", "20261202/environment_spec.json", "json")
    add(NEW / "protocol.json", "20261202/protocol.json", "json")
    figure = NEW / "figures/r240_layout_v2"
    for name in ("rank_recovery", "sensitivity_risk_package", "dare_near_payload"):
        for ext in ("pdf", "svg", "png"):
            add(
                figure / f"{name}.{ext}",
                Path("20261202/figures") / f"{name}.{ext}",
                "binary",
            )
    add(figure / "captions.md", "20261202/figures/captions.md", "markdown")
    add(figure / "figure_data.json", "20261202/figures/figure_data.json", "figure")
    add(
        NEW / "figures/VISUAL_REVIEW.md",
        "20261202/figures/VISUAL_REVIEW.md",
        "markdown",
    )
    return files


def build(output):
    if output == ROOT or any(
        output.is_relative_to(ROOT / name)
        for name in ("artifacts", "data", "data_repaired", ".git")
    ):
        raise ValueError(
            "Export destination must not overwrite source artifacts or datasets"
        )
    if output.exists() and any(output.iterdir()):
        # Refuse to clobber a user directory or an edited export. Existing verified
        # bundles can be regenerated in place; new locations must be empty.
        if not (output / "PROVENANCE.json").is_file():
            raise ValueError("Nonempty destination is not a review-record bundle")
        verify(output)
    entries = sources()
    mapping = {
        (ROOT / source).resolve(): output / destination
        for source, (destination, _) in entries.items()
    }
    # Documents link aliases of the same historical source; point to the exported review view.
    mapping[(ROOT / NEW / "EXPERIMENT_TRACKER.md").resolve()] = (
        output / "20261202/EXPERIMENT_TRACKER.md"
    )
    mapping[(ROOT / NEW / "cost_ledger.json").resolve()] = (
        output / "20261202/cost_summary.json"
    )
    omitted = {}

    def rewrite_markdown(text, source, dest):
        def replace(match):
            label, target = match.groups()
            target = unquote(target.strip("<>"))
            if target.startswith(("https://", "http://", "mailto:", "#")):
                return match.group(0)
            suffix = ""
            if "#" in target:
                target, fragment = target.split("#", 1)
                suffix = "#" + fragment
            line = re.search(r":(\d+)$", target)
            if line:
                suffix = "#L" + line.group(1)
                target = target[: line.start()]
            candidate = Path(target)
            full = (
                candidate if candidate.is_absolute() else source.parent / candidate
            ).resolve()
            if full in mapping:
                link = os.path.relpath(mapping[full], dest.parent)
                return f"[{label}]({link}{suffix})"
            if (
                full.is_relative_to(ROOT)
                and full.exists()
                and not any(
                    part
                    in (
                        "artifacts",
                        "data",
                        "data_repaired",
                        "logs",
                        "profile_output",
                        ".aris",
                    )
                    for part in full.relative_to(ROOT).parts
                )
            ):
                return f"[{label}]({os.path.relpath(full, dest.parent)}{suffix})"
            logical = scrub(str(full))
            tag = "local-" + sha(logical.encode())[:12]
            omitted[tag] = logical
            index = os.path.relpath(output / "LOCAL_EVIDENCE.md", dest.parent)
            return f"[{label}（原始证据未打包）]({index}#{tag})"

        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", replace, text)
        text = scrub(text)
        note = (
            "> 仓库阅读副本：内容来自已完成的本地实验；路径已转换。JSON为精选统计视图，"
            "逐句数据、预测、权重与完整审计输入未提交，详见 "
            + f"[记录说明]({os.path.relpath(output / 'README.md', dest.parent)})。\n\n"
        )
        return note + text

    output.mkdir(parents=True, exist_ok=True)
    provenance = []
    for relative, (destination, kind) in entries.items():
        source = ROOT / relative
        dest = output / destination
        raw = source.read_bytes()
        if kind == "markdown":
            blob = rewrite_markdown(raw.decode(), source, dest).encode()
        elif kind == "csv":
            reader = csv.DictReader(io.StringIO(raw.decode()))
            assert_no_examples({key: None for key in reader.fieldnames or []})
            if any("/home/" in str(row) for row in reader):
                raise ValueError(f"Absolute path in numerical CSV: {relative}")
            blob = raw
        elif kind == "binary":
            blob = raw
        else:
            value = scrub(summary_view(kind, json.loads(raw)))
            assert_no_examples(value)
            value["_record_export"] = {
                "source": relative.as_posix(),
                "source_sha256": sha(raw),
                "view": "selected aggregate/statistical fields; raw inputs and bulk hash/path inventories omitted",
                "not_a_raw_reproducibility_archive": True,
            }
            blob = (
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            ).encode()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        provenance.append(
            {
                "source": relative.as_posix(),
                "source_sha256": sha(raw),
                "export": destination.as_posix(),
                "export_sha256": sha(blob),
                "bytes": len(blob),
                "transform": kind,
            }
        )
    excluded = [
        "# 未打包的本地证据索引",
        "",
        "以下仅保留仓库相对标识或脱敏路径，文件内容没有进入本仓库。需要原始重算时，"
        "在获准的数据/模型环境重新生成，或向作者获取相应本地证据；不能把此索引当作文件存在证明。",
        "",
    ]
    for tag, path in sorted(omitted.items()):
        excluded += [f'<a id="{tag}"></a>', f"- `{path}`", ""]
    (output / "LOCAL_EVIDENCE.md").write_text("\n".join(excluded))
    intro = """# 导师检查用实验记录

这里是已完成实验的精选阅读与数值记录，**不含数据集、逐句文本/gold/预测、模型权重或完整输入清单**。CSV只含场景/种子/配置级计数与统计，PNG/PDF/SVG是结果图。20261201保留前一轮历史身份，20261202是当前补充实验；阴性结果和WARN范围限制保留。

## 建议阅读顺序

1. [最新完成报告](20261202/FINAL_REPORT.md)与[主张边界](20261202/claim_evidence.md)。
2. [论文修订稿](20261202/writing/PAPER_DRAFT_completed.md)，新增结果在五点十一；[审稿逐项映射](20261202/review_response_map.md)。
3. [冻结计划](20261202/EXPERIMENT_PLAN.md)、[最终跟踪表](20261202/EXPERIMENT_TRACKER.md)、[协议配置](20261202/protocol.json)。
4. [数值表目录](20261202/tables)、[统计目录](20261202/statistics)、[图注](20261202/figures/captions.md)。
5. [终态审计](20261202/audit/EXPERIMENT_AUDIT.md)、[成本摘要](20261202/cost_summary.json)及[前一轮报告](20261201/FINAL_EXPERIMENT_REPORT.md)。

## 包内与包外

- 包内JSON是白名单导出的聚合/统计视图，保留指标与检验结果，删除逐句输入与庞大源文件清单。相关段落所称“完整原始JSON”指本地实验原件；仓库中的同名JSON不是逐字节原件。完整逐种子/逐场景汇总见六份CSV。
- `PROVENANCE.json`逐文件记录原件的仓库相对路径、原SHA、导出SHA及转换类型。CSV与图二进制原样保存；Markdown只加阅读说明、重写路径，JSON有明确字段投影。源SHA用于与作者本地原件核对，不能单靠它重建未提交文件。
- 无法随仓库提供的证据链接改到[本地证据索引](LOCAL_EVIDENCE.md)，不伪装成可下载文件。本机路径替换为仓库相对路径或占位符。论文与审计中的旧SHA仍指原始本地副本，导出身份看PROVENANCE。
- 审计记录了原环境的已完成检查；下载仓库本身并不等于重新审计成功。恢复逐句统计、重新训练或验证冻结文件清单需要另外准备合法取得的数据集、模型与完整工件。
- 成本摘要来自分类勘误版：正式155模型、42,000步、384次SVD、256,320条生成；工程1,700条和失败预测768条单列。GPU共卡worker时长不代表独占卡时。
- Few-NERD独立I2实体5/5、载荷省75%，但跨度失败；J未获得Few-NERD正节省且跨度全域通过。科学结论与任务范围限制不能因打包或审计完成而升级。

## 重新导出与验证

在保留完整本地artifacts的作者环境，从仓库根目录执行：

```bash
python scripts/export_review_records.py --output /tmp/scfc-review-records
python scripts/export_review_records.py --verify records
```

`--verify`只核对已导出包的SHA、禁止扩展名/样本字段及Markdown本地链接，不需要数据集，也不证明原实验重新运行。导出采用显式白名单，不遍历复制artifacts。数据下载和实验运行方法见仓库主README与docs/USAGE.md。
"""
    (output / "README.md").write_text(intro)
    generated = {
        name: sha((output / name).read_bytes())
        for name in ("README.md", "LOCAL_EVIDENCE.md")
    }
    manifest = {
        "schema_version": 1,
        "purpose": "advisor review; no datasets, model weights or per-example outputs",
        "sources_are_local_and_not_redistributed": True,
        "exporter": "scripts/export_review_records.py",
        "exporter_sha256": sha(Path(__file__).read_bytes()),
        "files": provenance,
        "generated_files_sha256": generated,
    }
    (output / "PROVENANCE.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return verify(output)


def verify(output):
    manifest = read(output / "PROVENANCE.json")
    expected = {row["export"]: row["export_sha256"] for row in manifest["files"]}
    expected.update(manifest["generated_files_sha256"])
    actual = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()}
    if actual != set(expected) | {"PROVENANCE.json"}:
        raise ValueError(
            f"Unregistered/missing files: {actual ^ (set(expected) | {'PROVENANCE.json'})}"
        )
    for name, digest in expected.items():
        path = output / name
        if sha(path.read_bytes()) != digest:
            raise ValueError(f"Export hash mismatch: {name}")
        if path.suffix in {
            ".jsonl",
            ".pt",
            ".pth",
            ".bin",
            ".safetensors",
            ".parquet",
            ".arrow",
            ".npy",
            ".npz",
        }:
            raise ValueError(f"Forbidden artifact type: {name}")
        if path.suffix == ".json":
            assert_no_examples(read(path))
        if path.suffix == ".md":
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if target.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                target = unquote(target.split("#", 1)[0])
                if target and not (path.parent / target).exists():
                    raise ValueError(f"Missing local link in {name}: {target}")
    return {
        "status": "verified",
        "files": len(actual),
        "bytes": sum((output / p).stat().st_size for p in actual),
        "dataset_examples_or_weights_included": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "records")
    parser.add_argument(
        "--verify", type=Path, help="Verify an existing exported bundle only"
    )
    args = parser.parse_args()
    output = (args.verify or args.output).resolve()
    result = verify(output) if args.verify else build(output)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
