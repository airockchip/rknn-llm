# -*- coding: utf-8 -*-
# Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
# Use and redistribution are subject to the LICENSE file in the repository root.

"""在板端采集 System One 的逐题原始 logits。

输出 JSONL 每题一行：

    {"i": 记录号, "qid": ..., "type": choice|noul|score,
     "z": [原始 PointerHead 得分（未除温度）], "temperature": 板端温度}

用法：
  python3 utils/collect_board_logits.py <dev.jsonl> <out.jsonl> [port]

采集时设置 debug=true，优先保存 trace.raw_logits。若响应仅包含缩放后的 logits，
则乘以温度得到近似分数。断点续采按记录号和题号去重，请保留原开发集的顺序。
"""

import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

PORT = 8080
URL = ""


def main():
    if len(sys.argv) < 3:
        raise SystemExit(
            "用法：python3 utils/collect_board_logits.py "
            "<dev.jsonl> <out.jsonl> [port]")

    input_path, output_path = sys.argv[1], sys.argv[2]
    global URL
    port = int(sys.argv[3]) if len(sys.argv) > 3 else PORT
    URL = f"http://127.0.0.1:{port}/v1/systemone/auto"
    print(f"目标 {URL}", flush=True)

    completed = set()
    needs_newline = False
    if os.path.exists(output_path):
        with open(output_path, encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                needs_newline = not line.endswith("\n")
                if line.strip():
                    try:
                        row = json.loads(line)
                        completed.add((row["i"], row["qid"]))
                    except (KeyError, TypeError, ValueError) as exc:
                        raise SystemExit(f"{output_path}:{lineno} 断点记录损坏，请先修复：{exc}")

    with open(input_path, encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    print(
        f"共 {len(records)} 条记录，已完成 {len(completed)} 题",
        flush=True)

    started = time.time()
    question_count = 0
    failed = 0
    with open(output_path, "a", encoding="utf-8") as stream:
        if needs_newline:
            stream.write("\n")
        for index, record in enumerate(records):
            pending = {qid: question for qid, question in record["questions"].items()
                       if (index, qid) not in completed}
            if not pending:
                continue
            body = json.dumps(
                {
                    "state": record["state"],
                    "questions": pending,
                    "debug": True,
                },
                ensure_ascii=False).encode("utf-8")
            request = urllib.request.Request(
                URL,
                data=body,
                method="POST",
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    result = json.loads(response.read().decode("utf-8"))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                print(f"  !! 记录 {index} 失败：{exc!r}", flush=True)
                failed += len(pending)
                continue

            temperature = result.get("temperature") or 1.0
            logits = {}
            for trace in result.get("trace", []):
                scores = trace.get("raw_logits")
                if scores is None:
                    scores = [value * temperature for value in trace.get("logits", [])]
                logits[trace["qid"]] = scores
            for qid, question in pending.items():
                if not logits.get(qid) or not all(math.isfinite(v) for v in logits[qid]):
                    print(f"  !! 记录 {index} 题号 {qid} 无有效 logits", flush=True)
                    failed += 1
                    continue
                stream.write(
                    json.dumps(
                        {
                            "i": index,
                            "qid": qid,
                            "type": question["type"],
                            "z": logits[qid],
                            "temperature": temperature,
                        },
                        ensure_ascii=False) + "\n")
                question_count += 1
            stream.flush()
            if (index + 1) % 50 == 0:
                elapsed = time.time() - started
                print(
                    f"  {index + 1}/{len(records)}  题数 "
                    f"{question_count}  {elapsed:.0f}s",
                    flush=True)
    print(
        f"完成：{question_count} 题，耗时 {time.time() - started:.0f}s",
        flush=True)
    if failed:
        raise SystemExit(f"{failed} 题采集失败，请检查服务后重试")


if __name__ == "__main__":
    main()
