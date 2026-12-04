# -*- coding: utf-8 -*-
"""音效客观对比：把候选音效和参考音效放在同一套声学指标下比较。

支持命令行入口、可选的 ffmpeg 检查和单文件读取失败时的容错。

指标（都是行业常用的客观量，不代表好听与否）：
- 时长、响度（RMS dBFS）、峰值
- 起音时间：包络从峰值 10% 升到 90% 的时间，越短越“脆”
- 衰减时间：从峰值降到 -30 dB 的时间，近似混响尾巴长短
- 频谱质心：越高越亮、越低越闷；频带能量占比：<150 Hz 低频、150–1k、1k–4k、>4k Hz
- 频谱平坦度：越接近 1 越像噪声（风声、爆裂），越低越有音高（金属叮声）
- 音色相似度：两段声音平均 MFCC 向量的余弦相似度（0–1，越高越像），以及频带分布的差异
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

BANDS = [(0, 150), (150, 1000), (1000, 4000), (4000, 24000)]


def analyze(path):
    """计算一个音频文件的声学指标。返回 numpy 标量组成的字典。"""
    import librosa
    import numpy as np

    y, sr = librosa.load(path, sr=44100, mono=True)
    peak = float(np.max(np.abs(y)) + 1e-12)
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    env = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
    t = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=128)
    ip = int(np.argmax(env))
    ep = env[ip] + 1e-12
    i10 = next((i for i in range(ip + 1) if env[i] >= 0.1 * ep), 0)
    i90 = next((i for i in range(ip + 1) if env[i] >= 0.9 * ep), ip)
    tail = np.where(20 * np.log10(env[ip:] / ep + 1e-12) <= -30)[0]
    decay = float(t[ip + tail[0]] - t[ip]) if len(tail) else float(t[-1] - t[ip])
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    tot = S.sum() + 1e-12
    bands = [float(S[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in BANDS]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    return {
        "时长": len(y) / sr,
        "响度": 20 * np.log10(rms),
        "峰值": 20 * np.log10(peak),
        "起音": float(t[i90] - t[i10]) * 1000,
        "衰减": decay,
        "质心": float(np.mean(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr))),
        "平坦度": float(np.mean(librosa.feature.spectral_flatness(S=np.sqrt(S)))),
        "bands": bands,
        "mfcc": mfcc[1:].mean(axis=1),
    }


def cos(a, b):
    """余弦相似度。"""
    import numpy as np

    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def spec_png(path, png):
    """用 ffmpeg 画频谱图；成功返回 True。"""
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", path, "-lavfi",
                "showspectrumpic=s=640x320:legend=1:scale=log", png,
            ],
            check=False,
        )
    except OSError:
        return False
    return result.returncode == 0


def _cell(value):
    """把可能包含竖线或换行的错误信息压成表格里的一格。"""
    return str(value).replace("|", "/").replace("\n", " ")


def compare(pairs_path, out, spectrograms=True):
    """执行对比，写出 report.md，返回报告路径。"""
    os.makedirs(out, exist_ok=True)
    base = os.path.dirname(os.path.abspath(pairs_path))
    with open(pairs_path, encoding="utf-8") as f:
        pairs = json.load(f)

    ffmpeg = shutil.which("ffmpeg") if spectrograms else None
    if spectrograms and not ffmpeg:
        print("提示：未找到 ffmpeg，本次跳过频谱图。", file=sys.stderr)

    lines = [
        "# 音效客观对比",
        "",
        "列说明：起音毫秒越小越脆；衰减秒越大尾巴越长；质心越高越亮；"
        "频带为能量占比（低频<150 / 150–1k / 1k–4k / >4k Hz）；"
        "音色相似度和频带差异都是和本组参考比。",
        "",
    ]
    n = 0
    for pair in pairs:
        files = [("参考", pair["ref"])] + [("候选", c) for c in pair["cand"]]
        ref = None
        ref_failed = False
        lines += [
            f"## {pair['name']}",
            "",
            "| 类别 | 文件 | 时长秒 | 响度dB | 峰值dB | 起音ms | 衰减秒 | 质心Hz "
            "| 平坦度 | 频带% | 音色相似度 | 频带差异 | 频谱图 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for kind, fp in files:
            full = fp if os.path.isabs(fp) else os.path.join(base, fp)
            n += 1
            try:
                a = analyze(full)
            except Exception as exc:
                if kind == "参考":
                    ref_failed = True
                lines.append(
                    f"| {kind} | {_cell(os.path.basename(fp))} | "
                    f"读取失败：{_cell(exc)} |  |  |  |  |  |  |  |  |  |  |"
                )
                continue

            png = f"spec_{n:02d}.png"
            if ffmpeg and spec_png(full, os.path.join(out, png)):
                png_cell = png
            else:
                png_cell = "—"

            if kind == "参考":
                ref = a
                sim = diff = "—"
            elif ref is None:
                sim = diff = "—"
            else:
                sim = f"{cos(a['mfcc'], ref['mfcc']):.2f}"
                diff = (
                    f"{sum(abs(x - y) for x, y in zip(a['bands'], ref['bands'])) / 2 * 100:.0f}%"
                )
            b = "/".join(f"{x * 100:.0f}" for x in a["bands"])
            lines.append(
                f"| {kind} | {os.path.basename(fp)} | {a['时长']:.2f} | {a['响度']:.1f} "
                f"| {a['峰值']:.1f} | {a['起音']:.0f} | {a['衰减']:.2f} "
                f"| {a['质心']:.0f} | {a['平坦度']:.3f} | {b} | {sim} | {diff} | {png_cell} |"
            )
        if ref_failed:
            lines.append("")
            lines.append("> 参考音读取失败，本组没有计算相似度。")
        lines.append("")

    if spectrograms and not ffmpeg:
        lines.append("> 未找到 ffmpeg，本次没有生成频谱图。")
        lines.append("")
    elif not spectrograms:
        lines.append("> 按要求跳过频谱图（--no-spectrograms）。")
        lines.append("")

    report = os.path.join(out, "report.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    return report


def run(args):
    try:
        compare(args.pairs, args.out, spectrograms=not args.no_spectrograms)
    except FileNotFoundError as exc:
        print(f"错误：找不到文件 {exc.filename or ''}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"错误：配对 JSON 格式不正确：{exc}", file=sys.stderr)
        return 1
    return 0


def add_arguments(parser):
    parser.add_argument("pairs", metavar="PAIRS_JSON", help="配对清单 JSON")
    parser.add_argument("out", metavar="OUT_DIR", help="输出目录（report.md 和频谱图）")
    parser.add_argument(
        "--no-spectrograms", action="store_true", help="不生成频谱图，也不要求 ffmpeg"
    )


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "compare",
        help="参考音与候选音的客观声学指标对比",
        description="音效客观对比：时长、响度、峰值、起音、衰减、质心、平坦度、频带、音色相似度。",
    )
    add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sfx compare",
        description="音效客观对比：时长、响度、峰值、起音、衰减、质心、平坦度、频带、音色相似度。",
    )
    add_arguments(parser)
    return parser


if __name__ == "__main__":
    from sfx_toolkit import console

    console.setup()
    sys.exit(run(build_parser().parse_args()))
