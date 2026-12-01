from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

_NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)")
_SCALE = {"a": 1e-18, "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6,
          "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9, "t": 1e12}


def _read_row(line: str, number: int) -> list[float]:
    fields = line.split()
    values = []
    index = 0
    while index < len(fields):
        match = _NUMBER.fullmatch(fields[index])
        if match is None:
            raise ValueError(f"Nano print 第 {number} 行含无效数值或后缀: {fields[index]!r}")
        numeric, suffix = match.groups()
        index += 1
        # Nano 默认格式把 SI 后缀放在独立字段，后缀不计入输出列数。
        if not suffix and index < len(fields) and fields[index] in _SCALE:
            suffix = fields[index]
            index += 1
        if suffix and suffix not in _SCALE:
            raise ValueError(f"Nano print 第 {number} 行含未知后缀: {suffix!r}")
        value = float(numeric) * _SCALE.get(suffix, 1.0)
        if not math.isfinite(value):
            raise ValueError(f"Nano print 第 {number} 行含非有限数值")
        values.append(value)
    return values


def parse_nano_print(
    text: str, *, expected_columns: Sequence[str] | None = None,
) -> tuple[list[str], list[list[float]]]:
    lines = [(number, line.strip()) for number, line in enumerate(text.splitlines(), 1)
             if line.strip()]
    markers = [(index, line) for index, (_, line) in enumerate(lines) if line in {"x", "y"}]
    if len(markers) != 2 or markers[0][1] != "x" or markers[1][1] != "y":
        raise ValueError("Nano print 必须只有一个完整的 x/y 数据块，不能合并多块输出")
    start, end = markers[0][0], markers[1][0]
    if start != 2 or end != len(lines) - 1:
        raise ValueError("Nano print 须有两行说明，且数据块结束后不能包含其他内容")
    if (lines[0][1] != "****** NanoSpice/NanoYield .print output ******"
            or "Transient Analysis" not in lines[1][1]):
        raise ValueError("文件不是 NanoSpice/NanoYield 瞬态 print 输出")
    if end <= start + 2:
        raise ValueError("Nano print 数据块缺少列名或数值行")
    header = lines[start + 1][1].split()
    if len(header) < 2 or header[0] != "time" or len(set(header)) != len(header):
        raise ValueError("Nano print 列名必须以 time 开头且不得重复")
    if expected_columns is not None and header != list(expected_columns):
        raise ValueError(f"Nano print 列名或顺序不匹配: {header!r}")
    rows = []
    for number, line in lines[start + 2:end]:
        values = _read_row(line, number)
        if len(values) != len(header):
            raise ValueError(f"Nano print 第 {number} 行应有 {len(header)} 列，实际 {len(values)} 列")
        rows.append(values)
    return header, rows


def read_nano_print(
    path: Path, *, expected_columns: Sequence[str] | None = None,
) -> tuple[list[str], list[list[float]]]:
    return parse_nano_print(path.read_text(encoding="utf-8"), expected_columns=expected_columns)


def read_print(folder: Path, analysis: str, columns: list[str]) -> np.ndarray:
    suffix = {"dc": "sw", "ac": "ac", "tran": "tr", "noise": "ns"}[analysis]
    paths = list((folder / "output.output").glob(f"native.print{suffix}0"))
    if len(paths) != 1:
        raise ValueError(f"missing native {analysis} print output: {folder}")
    lines = [line.strip() for line in paths[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    if (len(lines) < 6 or lines[0] != "****** NanoSpice/NanoYield .print output ******"
            or lines[2] != "x" or lines[-1] != "y"
            or sum(line in {"x", "y"} for line in lines) != 2):
        raise ValueError("native print framing is invalid")
    label = {"dc": "DC", "ac": "AC", "tran": "Transient", "noise": "Noise"}[analysis]
    if f"{label} Analysis" not in lines[1]:
        raise ValueError("native print analysis type differs from contract")
    header = lines[3].lower().split()
    # Nano 将内部量写成 qgi(x1)，并按量类型重排列，按唯一列名回读。
    expected = [name.lower() if ":" not in name else
                "{}({})".format(*name.lower().split(":")[::-1]) for name in columns]
    if len(set(header)) != len(header) or set(header[1:]) != set(expected):
        raise ValueError(f"native {analysis} columns mismatch: {header}")
    values = np.asarray([_read_row(line, index + 5) for index, line in enumerate(lines[4:-1])])
    if values.ndim != 2 or values.shape[1] != len(columns) + 1 or not np.isfinite(values).all():
        raise ValueError("native print contains incomplete or nonfinite data")
    return values[:, [0, *(header.index(name) for name in expected)]]
