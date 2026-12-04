# -*- coding: utf-8 -*-
"""统一命令行入口。"""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys

from sfx_toolkit import __version__, config, console


def cmd_doctor(args):
    """打印环境、依赖、模型和 ffmpeg 状态，方便排查“为什么跑不起来”。"""
    print(f"Python：{sys.version.split()[0]}（{sys.executable}）")
    for name in ("numpy", "librosa", "soundfile", "torch", "transformers"):
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "已安装")
            print(f"  {name:<12} {version}")
        except Exception:
            print(f"  {name:<12} 未安装")

    ffmpeg = shutil.which("ffmpeg")
    print(f"ffmpeg：{ffmpeg or '未找到（只影响 compare 的频谱图）'}")

    path = config.config_path()
    state = "存在" if path.is_file() else "不存在，使用默认值"
    print(f"配置文件：{path}（{state}）")

    ast, clap, base = config.resolve_models(
        args.models, args.ast_model, args.clap_model
    )
    print(f"模型根目录：{base or '未设置'}")
    print(f"AST 模型：{config.describe_model(ast)}")
    print(f"CLAP 模型：{config.describe_model(clap)}")

    try:
        import torch

        if torch.cuda.is_available():
            print(f"CUDA：可用（{torch.cuda.get_device_name(0)}）")
        else:
            print("CUDA：不可用，将用 CPU")
    except Exception:
        print("CUDA：未检测（torch 未安装）")
    print(f"设备：{config.resolve_device(args.device)}")

    print("")
    print("提示：")
    print("- wav 只需要标准库。")
    print("- compare 需要 numpy、librosa，频谱图还需要 ffmpeg。")
    print("- index / score 需要 torch、transformers、librosa。")
    print("- 模型权重不随仓库分发；首次从 Hugging Face 下载约 1.1 GB。")
    return 0


def add_doctor_parser(subparsers):
    parser = subparsers.add_parser(
        "doctor",
        help="检查依赖、模型与 ffmpeg 状态",
        description="检查 Python 依赖、模型来源、CUDA 与 ffmpeg 状态。",
    )
    parser.add_argument("--models", help="模型根目录")
    parser.add_argument("--ast-model", help="AST 模型目录或 Hugging Face 仓库名")
    parser.add_argument("--clap-model", help="CLAP 模型目录或 Hugging Face 仓库名")
    parser.add_argument("--device", help="auto、cpu、cuda、cuda:0 或 mps")
    parser.set_defaults(func=cmd_doctor)
    return parser


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sfx",
        description="本地音效工具箱：WAV 检查、客观对比、CLAP 检索、机器评分。",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="命令")

    from sfx_toolkit import sfx_index, sfx_score, sound_compare, wav_analyze

    wav_analyze.add_parser(subparsers)
    sound_compare.add_parser(subparsers)
    sfx_index.add_parser(subparsers)
    sfx_score.add_parser(subparsers)
    add_doctor_parser(subparsers)
    return parser


def main(argv=None):
    console.setup()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
