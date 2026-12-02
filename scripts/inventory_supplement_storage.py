"""Inventory campaign files without loading tensors, predictions, or GPU code.

Sizes are apparent serialized file bytes per directory entry, not filesystem
blocks or per-policy deployment costs. Symlinks are recorded and never followed.
The scan is deliberately bounded to one campaign; reviewed source hashes use a
fixed five-file allowlist, not a repository-wide scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


REPORT_NAMES = {"storage_inventory.json", "storage_inventory.md"}
SELF_NAMES = REPORT_NAMES | {f".{name}.tmp" for name in REPORT_NAMES}
DATASETS = {"crossner", "fewnerd"}
LABELS = {
    "formal_deployment_candidate_pool": "正式候选部署包池（不是某策略部署）",
    "formal_training_fp32_snapshots": "正式 I8 训练 FP32 低秩快照",
    "formal_optimizer_state_files": "显式命名的优化器/调度器/RNG 状态文件",
    "formal_merge_activation_cache": "正式合并基座激活校准缓存及清单",
    "formal_prediction_evaluation_cache": "正式预测/评估缓存",
    "formal_training_candidate_metadata": "正式训练日志、候选元数据及阶段记录",
    "formal_transient_io_files": "正式临时写入文件",
    "strategy_routing_manifests": "策略路由/部署清单（不重复权重）",
    "scientific_summaries_selection_records": "科学汇总及冻结选择记录",
    "engineering_probe_clone": "工程预检、探针及克隆工件",
    "job_control_logs": "作业日志、调度状态及恢复记录",
    "frozen_data_manifests": "冻结数据清单",
    "audit_documentation_figures": "审计、文档及图表",
    "protocol_environment_records": "协议、环境及执行索引",
    "unclassified": "未分类（显式保留）",
}
REVIEWED_SOURCES = {
    "scfc_lora/supplement/runtime.py": "b787a127f691317957339d4ace33086432882fbb08ab2523da2f5bcdda0fdd99",
    "scfc_lora/supplement/run.py": "e5f59f1372796552ae816d5815a7ed7db500f922a80d397b3a6e9a432869165c",
    "scfc_lora/supplement/packages.py": "235c35505b4b4b711502d5a3117ad1c00941592d493e022e44a8fb47f8df7ee3",
    "scfc_lora/supplement/merge_worker.py": "a08a34e03dc514673480c738326a660190ba333827fa54ddbe5a0cf26a29d8ba",
    "scfc_lora/supplement/merges.py": "b4c6009e7c3c9eb6ff58151707bfc42bc8db65a18db6605e1bbdacc5994cc8ec",
}
REVIEW_NOTES = [
    "runtime.py:237–294: AdamW 仅在内存构造、step、释放；未保存 optimizer.state_dict。"
    "已有训练 peak_allocated/peak_reserved 含运行状态，不是独立优化器显存实测。",
    "run.py:75–133 与 packages.py:74–88: 仅 I8 另存 train_fp32.pt；内容为 LoRA "
    "A/B/scale 与元数据，不是全基座、优化器、调度器或 RNG 续训 checkpoint。"
    "完成候选可复用；残缺训练日志归档后重训，不恢复优化器状态。",
    "merge_worker.py:112–136 与 merges.py:176–188: base_calibration.pt 保存 "
    "base-only 输入激活、identity、counts，使用每域前 32 条 train 输入、max_length=128；"
    "它是合并校准缓存，不能计为部署权重或优化器。",
    "runtime.py:114–123,249,301–332: 训练 features 仅在内存；predictions.jsonl、"
    "eval_config.json、metrics.json 是可复用磁盘评估缓存。",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def engineering(name):
    return name.startswith(("benchmark", "capacity_probe", "inference_capacity", "engineering_",
                            "merge_build_memory_probe", "sanity", "ties_dev_smoke"))


def classify(relative):
    """Classify by provenance first, then file role; unknowns remain visible."""
    parts = PurePosixPath(relative).parts
    first, name = parts[0], parts[-1]
    if engineering(first) or first == "__pycache__":
        return "engineering_probe_clone"
    if first == "jobs":
        if len(parts) > 1 and (engineering(parts[1]) or "dev_smoke" in parts[1]):
            return "engineering_probe_clone"
        return "job_control_logs"
    if first == "dispatch":
        return "job_control_logs"
    if first == "m0_data":
        return "frozen_data_manifests"
    if first in {"integrity_audit", "documentation_history", "figures"}:
        return "audit_documentation_figures"
    if first in DATASETS:
        if len(parts) > 1 and parts[1] == "deployments":
            return "strategy_routing_manifests"
        if len(parts) >= 3 and re.fullmatch(r"seed_\d+", parts[1]):
            if name.endswith(".tmp"):
                return "formal_transient_io_files"
            if name in {"deploy.pt", "dictionary.pt", "coefficients.pt"}:
                return "formal_deployment_candidate_pool"
            if name == "train_fp32.pt":
                return "formal_training_fp32_snapshots"
            if any(word in name.lower() for word in ("optimizer", "scheduler", "rng_state")):
                return "formal_optimizer_state_files"
            if name in {"base_calibration.pt", "base_calibration_manifest.json"}:
                return "formal_merge_activation_cache"
            if any(split in parts[2:-1] for split in ("val", "test")):
                return "formal_prediction_evaluation_cache"
            if name.endswith((".json", ".jsonl", ".log")):
                return "formal_training_candidate_metadata"
            return "unclassified"
        if len(parts) == 2 and name.endswith((".json", ".md")):
            return "scientific_summaries_selection_records"
        return "unclassified"
    if len(parts) == 1:
        if name in {"protocol.json", "m0_frozen.json", "environment_spec.json", "execution_state.json",
                    "execution_completion.json", "execution_version.txt", "i3_branch.json", "m3_go.json"}:
            return "protocol_environment_records"
        if name.endswith((".md", ".json")):
            return "audit_documentation_figures"
    return "unclassified"


def signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def hash_regular(directory_fd, name):
    """Read at most the opening size; never chase a concurrently growing log."""
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise OSError("entry is no longer a regular file")
        digest, remaining, read_bytes = hashlib.sha256(), before.st_size, 0
        while remaining:
            chunk = os.read(fd, min(4 * 1024 * 1024, remaining))
            if not chunk:
                break
            digest.update(chunk)
            remaining -= len(chunk)
            read_bytes += len(chunk)
        after = os.fstat(fd)
        path_after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        stable = signature(before) == signature(after) == signature(path_after) and read_bytes == before.st_size
        return before, {
            "hash_status": "stable_during_read" if stable else "changed_during_read",
            "sha256": digest.hexdigest() if stable else None,
            "observed_prefix_sha256": None if stable else digest.hexdigest(),
            "bytes_hashed": read_bytes,
        }
    finally:
        os.close(fd)


def inventory(campaign):
    root = Path(campaign).resolve(strict=True)
    started = utc_now()
    files, excluded, symlinks, specials, issues = [], [], [], [], []
    directories = 0

    def walk(fd, prefix):
        nonlocal directories
        directories += 1
        try:
            with os.scandir(fd) as entries:
                names = sorted(entry.name for entry in entries)
        except OSError as error:
            issues.append({"path": prefix or ".", "operation": "list_directory", "error": str(error)})
            return
        for name in names:
            relative = f"{prefix}/{name}" if prefix else name
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if not prefix and name in SELF_NAMES:
                    excluded.append({"path": relative, "apparent_bytes": info.st_size, "reason": "inventory output"})
                elif stat.S_ISLNK(info.st_mode):
                    symlinks.append({"path": relative, "target_text": os.readlink(name, dir_fd=fd),
                                     "link_apparent_bytes": info.st_size, "followed": False})
                elif stat.S_ISDIR(info.st_mode):
                    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    try:
                        walk(child, relative)
                    finally:
                        os.close(child)
                elif stat.S_ISREG(info.st_mode):
                    try:
                        info, hashed = hash_regular(fd, name)
                    except OSError as error:
                        hashed = {"hash_status": "unreadable_or_replaced", "sha256": None,
                                  "observed_prefix_sha256": None, "bytes_hashed": 0, "error": str(error)}
                        issues.append({"path": relative, "operation": "hash_file", "error": str(error)})
                    files.append({"path": relative, "category": classify(relative),
                                  "apparent_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                                  "device": info.st_dev, "inode": info.st_ino, **hashed})
                else:
                    specials.append({"path": relative, "mode": info.st_mode, "apparent_bytes": info.st_size})
            except OSError as error:
                issues.append({"path": relative, "operation": "stat_or_open", "error": str(error)})

    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        walk(root_fd, "")
    finally:
        os.close(root_fd)
    counts, sizes, by_top_level = Counter(), Counter(), {}
    unique = {}
    for item in files:
        category = item["category"]
        counts[category] += 1
        sizes[category] += item["apparent_bytes"]
        top = item["path"].split("/")[0] if "/" in item["path"] else "(campaign root files)"
        row = by_top_level.setdefault(top, {"file_count": 0, "apparent_bytes": 0})
        row["file_count"] += 1
        row["apparent_bytes"] += item["apparent_bytes"]
        unique.setdefault((item["device"], item["inode"]), item["apparent_bytes"])
    totals = {"regular_file_count": len(files), "apparent_file_bytes": sum(sizes.values()),
              "unique_observed_inode_bytes": sum(unique.values()), "directory_count": directories,
              "symlink_count": len(symlinks), "special_entry_count": len(specials),
              "excluded_output_count": len(excluded), "unstable_or_unreadable_file_count": sum(
                  item["hash_status"] != "stable_during_read" for item in files)}
    references = [item for item in files if item["path"] in {
        "protocol.json", "m0_frozen.json", "CROSSNER_AUDIT.md", "cost_ledger.json",
        "crossner/summary.json", "fewnerd/summary.json"}]
    return {"schema_version": 1, "campaign": str(root), "started_at_utc": started,
            "finished_at_utc": utc_now(), "status": "partial_non_atomic_running_snapshot",
            "size_unit": "apparent serialized file bytes per directory entry; not allocated filesystem blocks",
            "totals": totals,
            "categories": {key: {"label": label, "file_count": counts[key], "apparent_bytes": sizes[key]}
                           for key, label in LABELS.items()},
            "by_top_level": by_top_level, "files": files, "excluded_outputs": excluded,
            "unfollowed_symlinks": symlinks, "special_entries": specials, "issues": issues,
            "references": [{key: item[key] for key in ("path", "sha256", "hash_status")} for item in references],
            "shared_base_dependency": {"path_source": "protocol.json:model_path", "included_in_totals": False,
                                       "measured_bytes": None, "reason": "external shared base not scanned"},
            "limitations": [
                "按时间戳顺序扫描，不是原子快照；实验结束后新增或变更的文档、审计文件也可改变目录总量。",
                "每个已观察普通文件恰好归入一类；未读/变更文件保留尺寸但不提供稳定内容 SHA。"
                "目录无法列出等错误可能隐藏条目，见 issues。",
                "候选池包括未选候选，不能替代策略部署成本。策略参数 payload 与实际包/路由费用"
                "引用已审 summary 和 deployments/*/manifest.json，不能与整池相加。",
                "软链接从不跟随；目标不计入。硬链接按路径重复计 apparent bytes，另列 observed inode 去重值；"
                "不测 sparse/compression/reflink/文件系统分配块。",
                "外部共享基座、原始数据、临时内存 features、CUDA 上下文和独立优化器显存未在此测量；"
                "仅清单文件在 campaign 内计入。优化器文件分类为文件名检查，源实现另有固定版本核对。",
                "源码证据只读取五个白名单文件的 SHA，不扫描 campaign 外的其他目录；"
                "工程探针/克隆按出处单列，不能算正式训练模型。",
            ]}


def source_evidence(repository):
    records = []
    for relative, reviewed in REVIEWED_SOURCES.items():
        path = Path(repository) / relative
        try:
            current = hashlib.sha256(path.read_bytes()).hexdigest()
            records.append({"path": relative, "reviewed_sha256": reviewed, "current_sha256": current,
                            "matches_reviewed_source": current == reviewed})
        except OSError as error:
            records.append({"path": relative, "reviewed_sha256": reviewed,
                            "matches_reviewed_source": False, "error": str(error)})
    matches = all(row["matches_reviewed_source"] for row in records)
    return {"status": "reviewed_source_matches" if matches else "requires_source_review_refresh",
            "optimizer_persistence": "not_saved_by_reviewed_training_implementation" if matches else "not_asserted",
            "isolated_optimizer_vram_bytes": None, "files": records,
            "reviewed_version_notes": REVIEW_NOTES}


def markdown(report):
    totals = report["totals"]
    lines = ["# 补实验磁盘存储分账（非原子快照）", "",
             f"观察区间：{report['started_at_utc']} — {report['finished_at_utc']}。",
             "状态：**partial；非原子顺序扫描**。仅统计本 campaign 已观察到的普通文件，"
             "只读取文件字节用于哈希，不反序列化模型或解析预测，不执行训练/推理。", "",
             f"总计 **{totals['regular_file_count']:,} 个文件 / {totals['apparent_file_bytes']:,} B** "
             f"（{totals['apparent_file_bytes'] / 2**30:.3f} GiB）。"
             "这里的 B 是 apparent serialized file bytes，非文件系统占用块。", "",
             "| 类别 | 文件数 | apparent bytes | GiB |", "|---|---:|---:|---:|"]
    for row in report["categories"].values():
        lines.append(f"| {row['label']} | {row['file_count']:,} | {row['apparent_bytes']:,} | "
                     f"{row['apparent_bytes'] / 2**30:.6f} |")
    lines.extend(["", "## 与冻结计划 4.3 的对应", "",
                  "第 3 项和第 4 项的**各策略参数载荷与实际部署包**仍以 "
                  "[CrossNER 已审汇总](crossner/summary.json)、"
                  "[独立审计](CROSSNER_AUDIT.md) 和各数据集 `deployments/seed_*/策略/manifest.json` 为准。"
                  "本清单的候选部署包池包括全部候选的 `deploy.pt`、共享 `dictionary.pt`、"
                  "`coefficients.pt`；不是某策略的最终在服清单，不能把整池计作部署成本。"
                  "部署元数据/路由也分别列出，不能从池总字节推断策略节省。", "",
                  "第 4 项要求的训练临时独立模型由 I8 `train_fp32.pt` 快照单列；"
                  "它是 FP32 LoRA 因子包，不是整基座或可恢复优化器的训练 checkpoint。"
                  "I3/残差的 BF16 输出已归候选池，没有凭空另计一份 FP32 快照。"
                  "训练日志/配置、合并激活缓存与预测/评估缓存分别计量。", "",
                  "## 优化器、共享基座与未测成本", "",
                  f"源码核对：`{report['source_evidence']['status']}`。", ""])
    lines.extend(f"- {note}" for note in report["source_evidence"]["reviewed_version_notes"])
    if report["source_evidence"]["status"] != "reviewed_source_matches":
        lines.extend(["", "**当前源码未全部匹配已审 SHA；以上是已审版本说明，不能据此断言当前实现不保存状态。**"])
    lines.extend(["", "优化器磁盘文件行只表示本次命名检查的观察值；不将其解释为优化器不占显存。"
                  "独立优化器 VRAM 未测，已有训练峰值包含基座、激活、参数、优化器及缓存等运行状态，"
                  "不能拆出独立实测分项。[成本账本](cost_ledger.md) 保留墙钟、训练和峰值的已观察部分，"
                  "与本清单互补；两者均为已观察成本记录，不表示精确GPU核时或不可变的目录总量。", "",
                  "共享基座位置由 `protocol.json:model_path` 指定，位于 campaign 外，"
                  "本次未扫描也未计入；原始数据同理。数据清单本身计入。", "",
                  "## 可核对性与范围", "",
                  f"分类尺寸之和 = {sum(row['apparent_bytes'] for row in report['categories'].values()):,} B；"
                  f"已观察 inode 去重尺寸 = {totals['unique_observed_inode_bytes']:,} B。",
                  f"排除自身报告/临时报告 {totals['excluded_output_count']} 项；不跟随软链接 "
                  f"{totals['symlink_count']} 项；其他特殊条目 {totals['special_entry_count']} 项；"
                  f"扫描期间变更/不可读文件 {totals['unstable_or_unreadable_file_count']} 项；"
                  f"读取/遍历问题 {len(report['issues'])} 项。", "",
                  "[JSON 明细](storage_inventory.json) 保存每个路径、唯一类别、字节、mtime、inode、"
                  "稳定读取的 SHA-256、变动/排除/未知项；不保留预测文本或张量内容。", ""])
    lines.extend(f"- {note}" for note in report["limitations"])
    unknown = [item["path"] for item in report["files"] if item["category"] == "unclassified"]
    if unknown:
        lines.extend(["", "未分类路径（尺寸已计入总和）：", ""])
        lines.extend(f"- `{path}`" for path in unknown)
    return "\n".join(lines) + "\n"


def write_reports(campaign, report):
    root = Path(campaign)
    for name, content in (("storage_inventory.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
                          ("storage_inventory.md", markdown(report))):
        temporary = root / f".{name}.tmp"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.replace(temporary, root / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    report = inventory(args.campaign)
    repository = Path(__file__).resolve().parents[1]
    report["source_evidence"] = source_evidence(repository)
    report["generator"] = {"path": "scripts/inventory_supplement_storage.py",
                           "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_reports(args.campaign, report)
    print(json.dumps({"status": report["status"], **report["totals"], "issues": len(report["issues"])}, indent=2))


if __name__ == "__main__":
    main()
