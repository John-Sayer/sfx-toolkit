# -*- coding: utf-8 -*-
"""音效“机器耳朵”评分：AudioSet 分类（AST）+ 声音-文字 / 声音-声音相似度（CLAP）。

模型权重不随仓库分发：默认从 Hugging Face 下载，也可以用 --models 指向本地目录。

清单格式：
[
  {"name": "枪声",
   "files": ["候选1.mp3", "候选2.wav"],
   "texts": ["a single pistol gunshot echoing in a large underground subway station"],
   "labels": ["Gunshot", "gunfire"],
   "refs": ["参考1.wav"],
   "score_refs": false}
]

输出：<输出目录>/score.md 表格 + score.json 明细。
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys

from sfx_toolkit import config


class Models:
    """一次性加载 AST 与 CLAP，并提供三种推理方法。"""

    def __init__(self, models=None, ast_model=None, clap_model=None, device=None):
        self.ast_spec, self.clap_spec, _ = config.resolve_models(
            models, ast_model, clap_model
        )
        config.check_model_spec(self.ast_spec, "AST")
        config.check_model_spec(self.clap_spec, "CLAP")
        self.device = config.resolve_device(device)

        try:
            import torch
            from transformers import (
                ASTFeatureExtractor,
                ASTForAudioClassification,
                ClapModel,
                ClapProcessor,
            )
        except ImportError as exc:
            raise SystemExit(
                "错误：缺少 torch 或 transformers。\n"
                "请先安装：pip install -r requirements-clap.txt"
            ) from exc

        self.torch = torch
        try:
            self.ast_fe = ASTFeatureExtractor.from_pretrained(self.ast_spec)
            self.ast = (
                ASTForAudioClassification.from_pretrained(self.ast_spec)
                .to(self.device)
                .eval()
            )
            self.clap_processor = ClapProcessor.from_pretrained(self.clap_spec)
            self.clap = ClapModel.from_pretrained(self.clap_spec).to(self.device).eval()
        except Exception as exc:
            raise SystemExit(
                f"错误：模型加载失败：{exc}\n"
                "如果使用本地模型，请检查 --models 目录结构；"
                "如果第一次从 Hugging Face 下载，请检查网络，或参考 README 的离线用法。"
            ) from exc

        # transformers 4.59 起参数名从 audios 改为 audio，这里兼容两个版本。
        params = inspect.signature(self.clap_processor.__call__).parameters
        self._audio_kw = "audio" if "audio" in params else "audios"

    def ast_probs(self, path):
        """返回 AudioSet 527 类的 sigmoid 概率和 id2label。"""
        import librosa

        y, _ = librosa.load(path, sr=16000, mono=True)
        x = self.ast_fe(y, sampling_rate=16000, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            p = self.torch.sigmoid(self.ast(**x).logits[0]).cpu().numpy()
        return p, self.ast.config.id2label

    def clap_audio(self, path):
        """返回一条音频的归一化 CLAP 向量。"""
        import librosa
        import numpy as np

        y, _ = librosa.load(path, sr=48000, mono=True)
        x = self.clap_processor(
            **{self._audio_kw: [y]}, sampling_rate=48000, return_tensors="pt"
        ).to(self.device)
        with self.torch.no_grad():
            e = self.clap.get_audio_features(**x)[0]
        return (e / e.norm()).cpu().numpy()

    def clap_text(self, texts):
        """返回多条文字描述的归一化 CLAP 向量。"""
        x = self.clap_processor(text=texts, return_tensors="pt", padding=True).to(
            self.device
        )
        with self.torch.no_grad():
            e = self.clap.get_text_features(**x)
        return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()


def _cell(value):
    return str(value).replace("|", "/").replace("\n", " ")


def score(spec_path, out, models=None, ast_model=None, clap_model=None, device=None):
    """执行评分，写出 score.md 与 score.json，返回输出目录。"""
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    if not isinstance(spec, list):
        raise SystemExit("错误：清单 JSON 顶层必须是数组。")

    os.makedirs(out, exist_ok=True)
    base = os.path.dirname(os.path.abspath(spec_path))

    def full(path):
        return path if os.path.isabs(path) else os.path.join(base, path)

    engine = Models(models, ast_model, clap_model, device)
    print(
        f"AST 模型：{engine.ast_spec}\n"
        f"CLAP 模型：{engine.clap_spec}\n"
        f"设备：{engine.device}",
        file=sys.stderr,
    )

    lines = [
        "# 音效机器评分",
        "",
        "列说明：AST 前 3 = AudioSet 分类最像的三类及把握；"
        "目标类把握 = 关心的类别里最高的把握（0–1）；"
        "CLAP 文字 = 和描述的相似度（余弦，约 0.1 以下基本无关，0.3 以上很贴切，"
        "仅同组内比较有意义）；CLAP 参考 = 和参考音的平均 / 最高相似度。",
        "",
    ]
    detail = []

    for group in spec:
        if "name" not in group or "files" not in group:
            raise SystemExit("错误：清单里每一项都需要 name 和 files 字段。")

        texts = group.get("texts") or []
        refs = group.get("refs") or []
        T = engine.clap_text(texts) if texts else None
        R = []
        for ref in refs:
            try:
                R.append(engine.clap_audio(full(ref)))
            except Exception as exc:
                print(f"提示：参考音读取失败，已跳过 {ref}：{exc}", file=sys.stderr)

        lines += [
            f"## {group['name']}",
            "",
            "| 文件 | AST 前 3 | 目标类把握 | CLAP 文字 | CLAP 参考（平均/最高） |",
            "|---|---|---|---|---|",
        ]

        files = list(group["files"])
        if group.get("score_refs"):
            files += refs

        for item in files:
            path = full(item)
            name = os.path.basename(item)
            try:
                p, id2 = engine.ast_probs(path)
                top = p.argsort()[-3:][::-1]
                top_s = "；".join(f"{id2[i]} {p[i]:.2f}" for i in top)
                keywords = [k.lower() for k in group.get("labels", [])]
                target = [
                    (id2[i], p[i])
                    for i in range(len(p))
                    if any(k in id2[i].lower() for k in keywords)
                ]
                best = max(target, key=lambda t: t[1]) if target else ("—", 0.0)
                a = engine.clap_audio(path)
                text_score = (
                    f"{float((T @ a).max()):.2f}" if T is not None else "—"
                )
                ref_score = "—"
                if R:
                    sims = [float(r @ a) for r in R]
                    ref_score = f"{sum(sims) / len(sims):.2f} / {max(sims):.2f}"
            except Exception as exc:
                message = _cell(exc)
                lines.append(f"| {name} | 读取失败：{message} | — | — | — |")
                detail.append({"group": group["name"], "file": item, "error": str(exc)})
                continue

            lines.append(
                f"| {name} | {top_s} | {best[0]} {best[1]:.2f} | {text_score} | {ref_score} |"
            )
            detail.append(
                {
                    "group": group["name"],
                    "file": item,
                    "ast_top": [(id2[i], float(p[i])) for i in top],
                    "target": [best[0], float(best[1])],
                    "clap_text": text_score,
                    "clap_ref": ref_score,
                }
            )
        lines.append("")

    with open(os.path.join(out, "score.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(out, "score.json"), "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=1)
    print("\n".join(lines))
    return out


def run(args):
    try:
        score(
            args.spec,
            args.out,
            models=args.models,
            ast_model=args.ast_model,
            clap_model=args.clap_model,
            device=args.device,
        )
    except FileNotFoundError as exc:
        print(f"错误：找不到文件 {exc.filename or ''}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"错误：清单 JSON 格式不正确：{exc}", file=sys.stderr)
        return 1
    return 0


def add_arguments(parser):
    parser.add_argument("spec", metavar="SPEC_JSON", help="评分清单 JSON")
    parser.add_argument("out", metavar="OUT_DIR", help="输出目录（score.md、score.json）")
    parser.add_argument("--models", help="模型根目录（含 ast-audioset/、clap-general/）")
    parser.add_argument("--ast-model", help="AST 模型目录或 Hugging Face 仓库名")
    parser.add_argument("--clap-model", help="CLAP 模型目录或 Hugging Face 仓库名")
    parser.add_argument("--device", help="auto、cpu、cuda、cuda:0 或 mps")


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "score",
        help="AST 分类 + CLAP 文字/参考音相似度打分",
        description="音效机器评分：AudioSet 分类（AST）与 CLAP 相似度。",
    )
    add_arguments(parser)
    parser.set_defaults(func=run)
    return parser


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sfx score",
        description="音效机器评分：AudioSet 分类（AST）与 CLAP 相似度。",
    )
    add_arguments(parser)
    return parser


if __name__ == "__main__":
    from sfx_toolkit import console

    console.setup()
    sys.exit(run(build_parser().parse_args()))
