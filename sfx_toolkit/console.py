# -*- coding: utf-8 -*-
"""控制台输出设置。"""

import sys


def setup():
    """尽量把标准输出和标准错误切成 UTF-8，避免 Windows 控制台打印中文或
    非 ASCII 文件名时报 UnicodeEncodeError。失败时保持原样。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
