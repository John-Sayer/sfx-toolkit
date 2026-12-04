# -*- coding: utf-8 -*-
"""模型目录与运行配置。

优先级从高到低：命令行参数、环境变量、配置文件、内置默认值。

配置文件默认位置：
    Windows  %APPDATA%\\sfx-toolkit\\config.json
    其他     ~/.config/sfx-toolkit/config.json

可以用环境变量 SFX_CONFIG 指定其他位置。文件内容是一个 JSON 对象，例如：

    {
      "models_dir": "D:/models/sfx",
      "device": "cuda"
    }

models_dir 下的目录约定是 ast-audioset/ 和 clap-general/；也可以用
ast_model / clap_model 直接指向具体目录，或者填 Hugging Face 仓库名。
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

DEFAULT_AST = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_CLAP = "laion/larger_clap_general"

ENV_MODELS = "SFX_MODELS"
ENV_AST = "SFX_AST_MODEL"
ENV_CLAP = "SFX_CLAP_MODEL"
ENV_DEVICE = "SFX_DEVICE"
ENV_CONFIG = "SFX_CONFIG"

_WIN_ABS = re.compile(r"^[A-Za-z]:[\\/]")
_VALID_DEVICES = {"auto", "cpu", "cuda", "mps"}


def config_path() -> Path:
    """返回配置文件路径（不一定存在）。"""
    override = os.environ.get(ENV_CONFIG)
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Roaming"
        return root / "sfx-toolkit" / "config.json"
    return Path.home() / ".config" / "sfx-toolkit" / "config.json"


def load_config() -> dict:
    """读取配置文件；不存在时返回空字典，格式错误时警告后继续。"""
    path = config_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"警告：配置文件读取失败（{path}）：{exc}", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        print(f"警告：配置文件顶层必须是 JSON 对象（{path}），已忽略。", file=sys.stderr)
        return {}
    return data


def looks_like_path(value: str) -> bool:
    """判断一个模型参数是否明显是本地路径，而不是 Hugging Face 仓库名。"""
    return bool(
        _WIN_ABS.match(value)
        or value.startswith(("/", "./", "../", "~", "\\\\"))
    )


def normalize(value: str) -> str:
    """本地路径展开 ~；Hugging Face 仓库名原样返回。"""
    if looks_like_path(value):
        return os.path.expanduser(value)
    return value


def _first(*values):
    for value in values:
        if value:
            return value
    return None


def resolve_models(models=None, ast=None, clap=None):
    """解析 AST 与 CLAP 模型来源。

    返回 (ast, clap, base)。base 是 models_dir，可能为 None。
    ast / clap 可能是本地目录，也可能是 Hugging Face 仓库名。
    """
    cfg = load_config()
    base = _first(models, os.environ.get(ENV_MODELS), cfg.get("models_dir"))
    base = normalize(base) if base else None

    ast_spec = _first(ast, os.environ.get(ENV_AST), cfg.get("ast_model"))
    clap_spec = _first(clap, os.environ.get(ENV_CLAP), cfg.get("clap_model"))

    if not ast_spec:
        ast_spec = os.path.join(base, "ast-audioset") if base else DEFAULT_AST
    if not clap_spec:
        clap_spec = os.path.join(base, "clap-general") if base else DEFAULT_CLAP

    return normalize(ast_spec), normalize(clap_spec), base


def check_model_spec(spec: str, label: str) -> str:
    """本地路径必须存在；不存在时给出比 transformers 更清楚的错误。"""
    if looks_like_path(spec) and not Path(spec).is_dir():
        raise SystemExit(
            f"错误：{label} 模型目录不存在：{spec}\n"
            "请用 --models 指定模型根目录，或设置环境变量 SFX_MODELS；"
            "也可以用 --ast-model / --clap-model 直接指定目录或 Hugging Face 仓库名。"
        )
    return spec


def resolve_device(cli=None) -> str:
    """解析计算设备。auto 表示有 CUDA 就用 CUDA，否则用 CPU。"""
    cfg = load_config()
    value = _first(cli, os.environ.get(ENV_DEVICE), cfg.get("device"), "auto")
    value = str(value).strip().lower()
    if value == "auto":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if value not in _VALID_DEVICES and not value.startswith("cuda:"):
        raise SystemExit(
            f"错误：无法识别的设备 {value!r}。可用值：auto、cpu、cuda、cuda:0、mps。"
        )
    return value


def describe_model(spec: str) -> str:
    """给 doctor 命令用的可读描述。"""
    if looks_like_path(spec):
        return f"本地目录 {spec}（{'存在' if Path(spec).is_dir() else '不存在'}）"
    return f"Hugging Face 仓库 {spec}（首次使用会下载）"
