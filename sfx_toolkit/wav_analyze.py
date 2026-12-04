# -*- coding: utf-8 -*-
"""WAV 技术分析：格式、峰值、削波、响度。只读，不播放。

支持命令行入口和多文件输出。支持 PCM 16/24/32 位 WAV；不支持的格式会返回错误信息而不是崩溃。
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import sys
import wave


def analyze(path, label=None):
    """分析一个 WAV 文件，返回字典。参数与返回值含义见 README。"""
    label = label or os.path.basename(path)
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)

    if sw == 2:
        a = array.array("h")
        a.frombytes(raw)
        if sys.byteorder == "big":
            a.byteswap()
        full = 32768.0
        samples = a
    elif sw == 3:
        samples = []
        for i in range(0, len(raw), 3):
            v = raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16)
            if v >= 1 << 23:
                v -= 1 << 24
            samples.append(v)
        full = 8388608.0
    elif sw == 4:
        a = array.array("i")
        a.frombytes(raw)
        if sys.byteorder == "big":
            a.byteswap()
        full = 2147483648.0
        samples = a
    else:
        return {"label": label, "error": f"不支持的位深（sampwidth={sw}）"}

    total = len(samples)
    peak = 0
    sumsq = 0.0
    sumdc = 0
    clip = 0            # 触及满幅的样本数
    near = 0            # 超过 -0.3 dBFS 的样本数
    maxrun = 0          # 最长连续满幅段
    run = 0
    thr = full * 0.966  # -0.3 dBFS
    for v in samples:
        av = abs(v)
        if av > peak:
            peak = av
        sumsq += v * v
        sumdc += v
        if av >= full - 1:
            clip += 1
            run += 1
            if run > maxrun:
                maxrun = run
        else:
            run = 0
        if av >= thr:
            near += 1

    rms = math.sqrt(sumsq / total) if total else 0.0

    def dbfs(x):
        return 20 * math.log10(x / full) if x > 0 else float("-inf")

    peak_db = round(dbfs(peak), 2)
    rms_db = round(dbfs(rms), 2)
    # 满幅正弦的数学峰值是 -0.0003 dBFS，四舍五入会得到 -0.0；显示成 0.0 更直观。
    peak_db = 0.0 if peak_db == 0 else peak_db
    rms_db = 0.0 if rms_db == 0 else rms_db

    return {
        "label": label,
        "channels": ch,
        "bit_depth": sw * 8,
        "sample_rate": sr,
        "duration_s": round(n / sr, 3),
        "peak_dBFS": peak_db,
        "rms_dBFS": rms_db,
        "crest_dB": round(dbfs(peak) - dbfs(rms), 2),
        "clip_samples": clip,
        "clip_pct": round(clip / total * 100, 4) if total else 0.0,
        "clip_max_run": maxrun,
        "near_full_samples(-0.3dB)": near,
        "dc_offset": round(sumdc / total, 1) if total else 0,
    }


def format_table(results):
    """把分析结果排成便于阅读的制表符分隔表。"""
    if not results:
        return "（没有可显示的结果）"
    header = [
        "文件", "声道", "位深", "采样率", "时长秒", "峰值dBFS", "RMSdBFS",
        "波峰因数dB", "削波样本", "削波占比%", "最长连续削波",
        "近满幅(-0.3dB)", "直流偏移",
    ]
    rows = ["\t".join(header)]
    for r in results:
        if "error" in r:
            rows.append(f"{r['label']}\t读取失败：{r['error']}")
            continue
        rows.append(
            "\t".join(
                str(x)
                for x in (
                    r["label"], r["channels"], r["bit_depth"], r["sample_rate"],
                    r["duration_s"], r["peak_dBFS"], r["rms_dBFS"], r["crest_dB"],
                    r["clip_samples"], r["clip_pct"], r["clip_max_run"],
                    r["near_full_samples(-0.3dB)"], r["dc_offset"],
                )
            )
        )
    return "\n".join(rows)


def run(args):
    results = []
    failed = 0
    for path in args.files:
        if not os.path.isfile(path):
            print(f"错误：找不到文件 {path}", file=sys.stderr)
            results.append({"label": os.path.basename(path), "error": "文件不存在"})
            failed += 1
            continue
        try:
            result = analyze(path)
        except Exception as exc:  # 损坏文件、非 PCM WAV 等
            print(f"错误：{path}：{exc}", file=sys.stderr)
            results.append({"label": os.path.basename(path), "error": str(exc)})
            failed += 1
            continue
        if "error" in result:
            print(f"错误：{path}：{result['error']}", file=sys.stderr)
            failed += 1
        results.append(result)

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print(format_table(results))
    return 1 if failed else 0


def add_arguments(parser):
    parser.add_argument("files", nargs="+", metavar="FILE", help="一个或多个 WAV 文件")
    parser.add_argument("--json", action="store_true", help="输出 JSON，便于脚本处理")


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "wav",
        help="WAV 格式、峰值、RMS、削波与直流偏移检查",
        description="WAV 技术分析：格式、峰值、削波、响度。只读，不播放。",
    )
    add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sfx wav",
        description="WAV 技术分析：格式、峰值、削波、响度。只读，不播放。",
    )
    add_arguments(parser)
    return parser


if __name__ == "__main__":
    from sfx_toolkit import console

    console.setup()
    sys.exit(run(build_parser().parse_args()))
