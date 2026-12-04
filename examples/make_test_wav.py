#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成最小示例音频到 examples/out/，不提交到仓库。

用法：
    python examples/make_test_wav.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sfx_toolkit import testaudio, console  # noqa: E402


def main():
    console.setup()
    out = Path(__file__).resolve().parent / "out"
    out.mkdir(parents=True, exist_ok=True)

    sine = testaudio.write_sine(out / "sine_440.wav")
    sweep = testaudio.write_sweep(out / "sweep_100_8000.wav")
    clipped = testaudio.write_noise_clipped(out / "noise_clipped.wav")

    print("已生成：")
    for path in (sine, sweep, clipped):
        print(f"  {path}")
    print("")
    print("接着可以试：")
    print(f'  python sfx.py wav "{sine}" "{clipped}"')
    print(f'  python sfx.py compare examples/pairs.example.json examples/out/compare')
    return 0


if __name__ == "__main__":
    sys.exit(main())
