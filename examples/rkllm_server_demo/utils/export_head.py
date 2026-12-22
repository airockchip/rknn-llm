#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Rockchip Electronics Co., Ltd. All rights reserved.
# Use and redistribution are subject to the LICENSE file in the repository root.

"""把 PointerHead（head.pt）导出成板端可直接读取的裸格式。

板端没有 torch / numpy，因此导出为“float32 裸二进制 + JSON 描述”：

    kev_head.bin   所有张量按 JSON 中的顺序首尾相接
    kev_head.json  {temperature, tensors:[{name, shape, offset, n}]}

用法：
  python3 utils/export_head.py --head ./head.pt --out-dir ./models
  python3 utils/export_head.py --head head.pt --out-dir ./models --no-meta

head.pt 必须包含 q.weight、q.bias、k.weight 和 k.bias。q.weight 的形状为
(dp, d)，q.bias 为 (dp,)，k.* 同理；d 必须等于基座 LLM 的 hidden size。
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REQUIRED = ("q.weight", "q.bias", "k.weight", "k.bias")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="导出 PointerHead 为板端裸格式")
    parser.add_argument("--head", required=True, help="head.pt 路径")
    parser.add_argument("--out-dir", default="./model", help="输出目录")
    parser.add_argument("--stem", default="kev_head", help="输出文件名前缀")
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="覆盖 head.pt 自带的初始温度")
    parser.add_argument(
        "--hidden-size", type=int, default=None,
        help="断言 PointerHead 输入维度等于基座 hidden_size")
    parser.add_argument(
        "--no-meta", action="store_true",
        help="JSON 不写可选来源信息，只保留 temperature 和 tensors")
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        sys.exit("[export_head] 需要 torch：pip install torch")

    head_path = Path(args.head)
    if not head_path.is_file():
        sys.exit(f"[export_head] 找不到 {head_path}")

    data = torch.load(str(head_path), map_location="cpu", weights_only=True)
    head = data.get("head")
    if head is None:
        sys.exit(
            f"[export_head] {head_path} 里没有 'head' 字段"
            f"（顶层键：{list(data.keys())}）")

    missing = [name for name in REQUIRED if name not in head]
    if missing:
        sys.exit(
            f"[export_head] head 缺少张量 {missing}"
            f"（实际有：{list(head.keys())}）")

    temperature = (
        args.temperature
        if args.temperature is not None
        else data.get("temperature"))
    if (not isinstance(temperature, (int, float)) or
            not math.isfinite(temperature) or temperature <= 0):
        sys.exit(
            f"[export_head] 温度无效：{temperature!r}；"
            "可用 --temperature 指定")
    temperature = float(temperature)

    qw = head["q.weight"]
    qb = head["q.bias"]
    kw = head["k.weight"]
    kb = head["k.bias"]
    if qw.ndim != 2:
        sys.exit(
            f"[export_head] q.weight 应为 2 维，实际 {tuple(qw.shape)}")
    dp, dim = int(qw.shape[0]), int(qw.shape[1])
    if not dp or not dim:
        sys.exit("[export_head] q.weight 维度必须大于零")
    for name, tensor, shape in (
            ("q.bias", qb, (dp,)),
            ("k.weight", kw, (dp, dim)),
            ("k.bias", kb, (dp,))):
        if tuple(tensor.shape) != shape:
            sys.exit(
                f"[export_head] {name} 形状应为 {shape}，"
                f"实际 {tuple(tensor.shape)}")
    if args.hidden_size is not None and dim != args.hidden_size:
        sys.exit(
            f"[export_head] d={dim} 与 "
            f"--hidden-size={args.hidden_size} 不一致")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blob = bytearray()
    meta = {"temperature": temperature, "tensors": []}
    offset = 0
    for name, tensor in head.items():
        tensor = tensor.detach().to("cpu", torch.float32).contiguous()
        if not torch.isfinite(tensor).all():
            sys.exit(f"[export_head] {name} 含非有限的 FP32 权重")
        raw = tensor.numpy().tobytes()
        meta["tensors"].append({
            "name": name,
            "shape": list(tensor.shape),
            "offset": offset,
            "n": int(tensor.numel()),
        })
        blob += raw
        offset += int(tensor.numel())
        print(f"  {name:<10} shape={tuple(tensor.shape)}  n={int(tensor.numel())}")

    if not args.no_meta:
        meta["meta"] = {
            "source": head_path.name,
            "source_sha256": sha256_file(head_path),
            "base": data.get("base"),
            "base_revision": data.get("base_revision"),
            "head_dim": int(data.get("head_dim")) if data.get("head_dim") else dp,
            "lora": data.get("lora"),
            "temperature_fit_n": (data.get("temperature_fit") or {}).get("n"),
            "hidden_size": dim,
        }

    bin_path = out_dir / f"{args.stem}.bin"
    json_path = out_dir / f"{args.stem}.json"
    bin_path.write_bytes(bytes(blob))
    json_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8")

    print(f"\n  dp={dp}  d={dim}  temperature={temperature:.6f}")
    print(f"  {bin_path}  ({len(blob) / 1e6:.2f} MB)")
    print(f"  {json_path}")
    if not args.no_meta:
        print("  （元信息已写入 JSON；不需要时使用 --no-meta）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
