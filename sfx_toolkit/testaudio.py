# -*- coding: utf-8 -*-
"""测试音频生成：正弦、扫频、带削波段的噪声。

只使用标准库，方便在没有 numpy 的环境里跑通最小示例。
写入的是 48 kHz、16 位、单声道 PCM WAV。
"""

from __future__ import annotations

import array
import math
import random
import sys
import wave
from pathlib import Path


def _apply_fade(samples, sr, ms=10):
    """首尾各做一小段淡入淡出，避免起止处的点击声干扰频谱指标。"""
    n = int(sr * ms / 1000)
    if n <= 0:
        return samples
    n = min(n, len(samples) // 4)
    if n <= 0:
        return samples
    for i in range(n):
        gain = i / n
        samples[i] *= gain
        samples[-1 - i] *= gain
    return samples


def write_wav(path, samples, sr=48000):
    """把 [-1, 1] 的浮点样本写成 16 位单声道 WAV，返回 Path。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = array.array(
        "h",
        (max(-32768, min(32767, int(round(s * 32767)))) for s in samples),
    )
    if sys.byteorder == "big":
        data.byteswap()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return path


def write_sine(path, seconds=1.0, freq=440.0, dbfs=-6.0, sr=48000):
    """生成一段带 10 ms 淡入淡出的正弦波。"""
    amp = 10 ** (dbfs / 20)
    total = int(seconds * sr)
    samples = [
        amp * math.sin(2 * math.pi * freq * i / sr) for i in range(total)
    ]
    _apply_fade(samples, sr)
    return write_wav(path, samples, sr)


def write_sweep(path, seconds=1.0, f_start=100.0, f_end=8000.0, dbfs=-9.0, sr=48000):
    """生成一段线性扫频，适合检查频谱图。"""
    amp = 10 ** (dbfs / 20)
    total = int(seconds * sr)
    phase = 0.0
    samples = []
    for i in range(total):
        f = f_start + (f_end - f_start) * i / max(total - 1, 1)
        phase += 2 * math.pi * f / sr
        samples.append(amp * math.sin(phase))
    _apply_fade(samples, sr)
    return write_wav(path, samples, sr)


def write_noise_clipped(
    path,
    seconds=1.0,
    sr=48000,
    noise_dbfs=-18.0,
    seed=20261205,
    burst_start=0.4,
    burst_samples=50,
):
    """生成低电平白噪声，并在中间插入一小段满幅样本，用来演示削波检测。

    满幅段长度固定为 burst_samples 个样本，方便在测试里断言。
    """
    amp = 10 ** (noise_dbfs / 20)
    rng = random.Random(seed)
    total = int(seconds * sr)
    samples = [amp * rng.uniform(-1.0, 1.0) for _ in range(total)]
    start = min(int(burst_start * sr), max(total - burst_samples, 0))
    for i in range(start, min(start + burst_samples, total)):
        samples[i] = 1.0
    _apply_fade(samples, sr)
    # 满幅段在中间，不受首尾淡入淡出影响。
    return write_wav(path, samples, sr)
