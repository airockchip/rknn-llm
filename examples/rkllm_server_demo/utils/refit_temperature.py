# -*- coding: utf-8 -*-
# Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
# Use and redistribution are subject to the LICENSE file in the repository root.

"""用已保存的逐题 logits 离线拟合 System One 温度。

温度只缩放 PointerHead 得分：

    p_i(T) = softmax(z / T)_i

温度是单调变换，不改变最大概率选项，只影响 NLL、Brier、ECE、置信度和
错误预算覆盖率。脚本在有标签开发集上按最小平均 NLL 搜索温度。

用法：
  python3 utils/refit_temperature.py \
  --dev /path/to/labeled_questions.jsonl \
  --logits custom=/path/to/board_logits.jsonl \
  --out /path/to/temperature_refit.log \
  --emit-temps /path/to/temperatures
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

T_ORIG = 2.3510958125672174
T_DEFAULT_FALLBACK = 2.094588245641254
GRID = np.array([
    0.25 * (4.0 / 0.25) ** (index / 120.0)
    for index in range(121)
])


def delivery_temperature(fallback=T_DEFAULT_FALLBACK):
    """优先读取项目根目录 model/temperature.json，否则使用内置值。"""
    path = Path(__file__).resolve().parent.parent / "model" / "temperature.json"
    try:
        value = json.loads(
            path.read_text(encoding="utf-8")).get("fitted_temperature")
        if isinstance(value, (int, float)) and value > 0:
            return float(value), str(path)
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return float(fallback), "内置默认"


def label_index(question, option_count):
    label = question.get("label")
    if label is None:
        return None
    question_type = question["type"]
    if question_type == "choice":
        keys = list((question.get("criteria") or {}).keys())
        return keys.index(label) if label in keys else None
    if question_type == "noul":
        return 1 if label is True else (0 if label is False else None)
    if question_type == "score":
        try:
            index = int(label)
        except (TypeError, ValueError):
            return None
        return index if 0 <= index < option_count else None
    return None


def load_logits(path):
    result = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                data = json.loads(line)
                key = data["i"], data["qid"]
                values = np.asarray(data["z"], dtype=np.float64)
                if key in result or values.ndim != 1 or not values.size or not np.isfinite(values).all():
                    raise SystemExit(f"{path} 题目 {key} 重复或 logits 无效")
                result[key] = values
    return result


def probs_at(logits, temperatures):
    """logits: (n_g, k) -> probabilities: (n_T, n_g, k)."""
    logits = np.atleast_2d(logits)
    temperatures = np.asarray(temperatures, dtype=np.float64)
    scaled = logits[None, :, :] / temperatures[:, None, None]
    scaled -= scaled.max(axis=2, keepdims=True)
    exponentials = np.exp(scaled)
    return exponentials / exponentials.sum(axis=2, keepdims=True)


def collect(groups, temperatures):
    label_probabilities = []
    probability_squares = []
    correct = []
    confidence = []
    for logits, labels in groups:
        probabilities = probs_at(logits, temperatures)
        indices = np.arange(len(labels))
        label_probabilities.append(probabilities[:, indices, labels])
        probability_squares.append((probabilities ** 2).sum(axis=2))
        correct.append(probabilities.argmax(axis=2) == labels[None, :])
        confidence.append(probabilities.max(axis=2))
    return (
        np.concatenate(label_probabilities, axis=1),
        np.concatenate(probability_squares, axis=1),
        np.concatenate(correct, axis=1),
        np.concatenate(confidence, axis=1),
    )


def metrics(label_probabilities, probability_squares, correct, confidence,
            temperatures):
    del temperatures
    label_probabilities = np.clip(label_probabilities, 1e-12, 1.0)
    nll = -np.log(label_probabilities).mean(axis=1)
    brier = (
        probability_squares - 2.0 * label_probabilities + 1.0).mean(axis=1)
    accuracy = correct.mean(axis=1)
    temperature_count, question_count = label_probabilities.shape
    ece = np.empty(temperature_count)
    coverage = np.empty(temperature_count)
    for temperature_index in range(temperature_count):
        confidences = confidence[temperature_index]
        hits = correct[temperature_index].astype(float)
        error = 0.0
        for bucket in range(10):
            low, high = bucket / 10.0, (bucket + 1) / 10.0
            selected = (
                (confidences >= low) &
                ((confidences <= high) if bucket == 9
                 else (confidences < high)))
            if selected.any():
                error += selected.mean() * abs(
                    hits[selected].mean() - confidences[selected].mean())
        ece[temperature_index] = error

        order = np.argsort(-confidences)
        successful = best = 0
        for rank, question_index in enumerate(order, start=1):
            successful += hits[question_index]
            if (rank - successful) / rank <= 0.05:
                best = rank
            else:
                break
        coverage[temperature_index] = best / question_count
    return nll, brier, ece, accuracy, coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True, help="带 label 的 dev.jsonl")
    parser.add_argument(
        "--logits", action="append", required=True,
        help="配置名=JSONL，可重复传入多份 logits")
    parser.add_argument("--out", required=True, help="拟合日志输出路径")
    parser.add_argument(
        "--emit-temps", default="",
        help="将各配置拟合温度写入指定目录")
    parser.add_argument(
        "--delivery-temp", type=float, default=None,
        help="固定温度对照中的默认值")
    args = parser.parse_args()

    delivery_t, delivery_source = (
        (args.delivery_temp, "(命令行指定)")
        if args.delivery_temp is not None
        else delivery_temperature())
    if not np.isfinite(delivery_t) or delivery_t <= 0:
        parser.error("--delivery-temp 必须是正的有限数")

    with open(args.dev, encoding="utf-8") as stream:
        development = [
            json.loads(line) for line in stream if line.strip()
        ]

    logits_sets = {}
    for specification in args.logits:
        name, _, path = specification.partition("=")
        if not name or Path(name).name != name or not path or name in logits_sets:
            parser.error("--logits 应为 配置名=路径，配置名不可重复或包含目录")
        logits_sets[name] = load_logits(path)
    keys = sorted(set.intersection(
        *[set(values) for values in logits_sets.values()]))
    if not keys:
        parser.error("各组 logits 没有共同题目")

    rows_all = []
    rows_by_type = {}
    holdout_materials = {}
    output_lines = []

    for name, logits_by_key in logits_sets.items():
        logits = []
        labels = []
        types = []
        for record_index, qid in keys:
            if not 0 <= record_index < len(development) or qid not in development[record_index]["questions"]:
                parser.error(f"{name} 题号与开发集不匹配 ({record_index}, {qid})")
            question = development[record_index]["questions"][qid]
            current_logits = logits_by_key[(record_index, qid)]
            expected = 2 if question["type"] == "noul" else len(question["criteria"])
            if len(current_logits) != expected:
                parser.error(f"{name} 选项数与 logits 不匹配 ({record_index}, {qid})")
            label = label_index(question, len(current_logits))
            if label is None:
                continue
            logits.append(current_logits)
            labels.append(label)
            types.append(question["type"])

        if not labels:
            parser.error(f"{name} 没有可用于拟合的有效标签")
        option_counts = [len(value) for value in logits]
        types = np.asarray(types)
        grouped_logits = {}
        grouped_labels = {}
        for current_logits, label, option_count in zip(
                logits, labels, option_counts):
            grouped_logits.setdefault(option_count, []).append(current_logits)
            grouped_labels.setdefault(option_count, []).append(label)
        groups = [
            (np.stack(grouped_logits[count]),
             np.asarray(grouped_labels[count]))
            for count in sorted(grouped_logits)
        ]

        nll, brier, ece, accuracy, coverage = metrics(
            *collect(groups, GRID), GRID)
        holdout_materials[name] = (groups, labels)
        best_index = int(np.argmin(nll))
        rows_all.append((
            name,
            len(labels),
            GRID[best_index],
            nll[best_index],
            brier[best_index],
            ece[best_index],
            accuracy[best_index],
            coverage[best_index],
            nll,
            brier,
            ece,
            accuracy,
            coverage,
        ))

        for question_type in ("choice", "score", "noul"):
            selected = np.where(types == question_type)[0]
            if selected.size == 0:
                continue
            by_count = {}
            for index in selected:
                count = len(logits[index])
                by_count.setdefault(count, ([], []))
                by_count[count][0].append(logits[index])
                by_count[count][1].append(labels[index])
            type_groups = [
                (np.stack(values[0]), np.asarray(values[1]))
                for values in by_count.values()
            ]
            type_nll, type_brier, type_ece, type_accuracy, type_coverage = (
                metrics(*collect(type_groups, GRID), GRID))
            best = int(np.argmin(type_nll))
            rows_by_type.setdefault(question_type, []).append((
                name,
                int(selected.size),
                GRID[best],
                type_nll[best],
                type_ece[best],
                type_coverage[best],
                type_accuracy[best],
            ))

    output_lines.append("System One temperature refit")
    output_lines.append(
        f"samples={len(keys)} grid={GRID[0]:.3f}..{GRID[-1]:.3f} "
        f"points={len(GRID)}")
    output_lines.append(
        f"delivery_temperature={delivery_t:.6f} source={delivery_source}")
    output_lines.append("")
    output_lines.append("all_questions")
    output_lines.append(
        "config\tquestions\tT_star\tNLL\tBrier\tECE\taccuracy\tcoverage@5%")
    for row in rows_all:
        name, count, temperature, nll, brier, ece, accuracy, coverage = row[:8]
        output_lines.append(
            f"{name}\t{count}\t{temperature:.6f}\t{nll:.6f}\t"
            f"{brier:.6f}\t{ece:.6f}\t{accuracy:.6f}\t{coverage:.6f}")

    output_lines.append("")
    output_lines.append("by_question_type")
    output_lines.append(
        "type\tconfig\tquestions\tT_star\tNLL\tECE\tcoverage@5%\taccuracy")
    for question_type, rows in rows_by_type.items():
        for row in rows:
            name, count, temperature, nll, ece, coverage, accuracy = row
            output_lines.append(
                f"{question_type}\t{name}\t{count}\t"
                f"{temperature:.6f}\t{nll:.6f}\t{ece:.6f}\t"
                f"{coverage:.6f}\t{accuracy:.6f}")

    output_lines.append("")
    output_lines.append("holdout")
    for name, (groups, labels) in holdout_materials.items():
        matrices = collect(groups, GRID)
        question_count = matrices[0].shape[1]
        train = np.arange(0, question_count, 2)
        test = np.arange(1, question_count, 2)
        train_nll = -np.log(
            np.clip(matrices[0][:, train], 1e-12, 1.0)).mean(axis=1)
        half_temperature = GRID[int(np.argmin(train_nll))]
        full_temperature = next(
            row[2] for row in rows_all if row[0] == name)
        output_lines.append(
            f"{name}\thalf_fit={half_temperature:.6f}\t"
            f"full_fit={full_temperature:.6f}\ttrain={len(train)} "
            f"test={len(test)}")

    output_text = "\n".join(output_lines) + "\n"
    Path(args.out).write_text(output_text, encoding="utf-8")
    print(output_text)

    if args.emit_temps:
        output_dir = Path(args.emit_temps)
        output_dir.mkdir(parents=True, exist_ok=True)
        for row in rows_all:
            name, count, temperature, nll, brier, ece, accuracy = row[:7]
            path = output_dir / f"{name}.json"
            path.write_text(
                json.dumps({
                    "model": name,
                    "base_temperature": T_ORIG,
                    "fitted_temperature": float(temperature),
                    "n": int(count),
                    "fitted_on": (
                        f"开发集 {int(count)} 题（离线重拟合）"),
                    "note": (
                        "使用原始 PointerHead logits，在 121 点对数温度网格上"
                        "最小化平均 NLL；温度不改变 argmax"),
                    "metrics": {
                        "nll": float(nll),
                        "brier": float(brier),
                        "ece": float(ece),
                        "accuracy": float(accuracy),
                    },
                }, ensure_ascii=False, indent=2),
                encoding="utf-8")
            print(f"  写出 {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
