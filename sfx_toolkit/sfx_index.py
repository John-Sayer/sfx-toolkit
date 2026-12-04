# -*- coding: utf-8 -*-
"""音效库 CLAP 检索：给一个文件夹里的音频建向量索引，再用文字描述或参考音
检索最像的素材。

长音频取开头、中间、结尾最多 3 段、每段 10 秒，向量取平均。索引是本地 .npz
文件，不会上传。

用法：
    sfx index build <音频文件夹> <索引.npz>
    sfx index query <索引.npz> "英文描述" --top 10
    sfx index like  <索引.npz> <参考音频> --top 10
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys

from sfx_toolkit import config

EXT = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg")
SEGMENT = 480000  # 48 kHz 下的 10 秒


class Encoder:
    """封装 CLAP 模型，提供音频与文字向量。"""

    def __init__(self, models=None, clap_model=None, device=None):
        _, self.spec, _ = config.resolve_models(models=models, clap=clap_model)
        config.check_model_spec(self.spec, "CLAP")
        self.device = config.resolve_device(device)

        try:
            import torch
            from transformers import ClapModel, ClapProcessor
        except ImportError as exc:
            raise SystemExit(
                "错误：缺少 torch 或 transformers。\n"
                "请先安装：pip install -r requirements-clap.txt"
            ) from exc

        self.torch = torch
        try:
            self.processor = ClapProcessor.from_pretrained(self.spec)
            self.model = ClapModel.from_pretrained(self.spec).to(self.device).eval()
        except Exception as exc:
            raise SystemExit(
                f"错误：CLAP 模型加载失败：{exc}\n"
                "如果使用本地模型，请检查路径；如果第一次从 Hugging Face 下载，"
                "请检查网络，或参考 README 的离线用法。"
            ) from exc

        # transformers 4.59 起参数名从 audios 改为 audio，这里兼容两个版本。
        params = inspect.signature(self.processor.__call__).parameters
        self._audio_kw = "audio" if "audio" in params else "audios"

    def audio(self, path):
        """返回 (归一化向量 float32, 时长秒)。"""
        import librosa
        import numpy as np

        y, _ = librosa.load(path, sr=48000, mono=True)
        if len(y) <= SEGMENT:
            chunks = [y]
        else:
            starts = sorted({0, (len(y) - SEGMENT) // 2, len(y) - SEGMENT})
            chunks = [y[s:s + SEGMENT] for s in starts]
        x = self.processor(
            **{self._audio_kw: chunks}, sampling_rate=48000, return_tensors="pt"
        ).to(self.device)
        with self.torch.no_grad():
            e = self.model.get_audio_features(**x).mean(0)
        vec = (e / e.norm()).cpu().numpy().astype(np.float32)
        return vec, len(y) / 48000

    def text(self, text):
        """返回一条文字描述的归一化向量 float32。"""
        import numpy as np

        x = self.processor(text=[text], return_tensors="pt", padding=True).to(
            self.device
        )
        with self.torch.no_grad():
            e = self.model.get_text_features(**x)[0]
        return (e / e.norm()).cpu().numpy().astype(np.float32)


def index_path(path):
    """np.savez 会自动补 .npz；这里统一处理，避免检查路径时对不上。"""
    if path.lower().endswith(".npz"):
        return path[:-4] + ".npz"
    return path + ".npz"


def collect(folder):
    """递归收集支持的音频文件。"""
    return sorted(
        os.path.join(root, name)
        for root, _, files in os.walk(folder)
        for name in files
        if name.lower().endswith(EXT)
    )


def _save(path, names, vecs, durs, root):
    import numpy as np

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        names=np.array(names, dtype=object),
        vecs=np.stack(vecs),
        durs=np.array(durs, dtype=np.float32),
        root=os.path.abspath(root),
    )


def build(folder, out, encoder):
    """建索引；已算过的文件按相对路径跳过，可断点续跑。返回是否成功。"""
    import numpy as np

    out = index_path(out)
    files = collect(folder)
    if not files:
        print(f"错误：{folder} 里没有找到支持的音频（{', '.join(EXT)}）。", file=sys.stderr)
        return False

    names = []
    vecs = []
    durs = []
    if os.path.exists(out):
        with np.load(out, allow_pickle=True) as old:
            if "names" in old.files:
                names = list(old["names"])
                vecs = list(old["vecs"])
                durs = list(old["durs"])

    done = {str(name) for name in names}
    todo = [f for f in files if os.path.relpath(f, folder) not in done]
    print(f"共 {len(files)} 个文件，已有 {len(done)}，待算 {len(todo)}", flush=True)

    for i, path in enumerate(todo, 1):
        try:
            vec, duration = encoder.audio(path)
        except Exception as exc:
            print(f"  跳过 {path}：{exc}", flush=True)
            continue
        names.append(os.path.relpath(path, folder))
        vecs.append(vec)
        durs.append(duration)
        if i % 50 == 0 or i == len(todo):
            _save(out, names, vecs, durs, folder)
            print(f"  {i}/{len(todo)}", flush=True)

    if not vecs:
        print("错误：没有成功索引任何文件。", file=sys.stderr)
        return False

    _save(out, names, vecs, durs, folder)
    print(f"[完成] 索引 {out}", flush=True)
    return True


def show(index, query, top):
    """打印相似度最高的 top 条。"""
    import numpy as np

    sims = index["vecs"] @ query
    if "root" in index.files:
        print(f"索引根目录：{index['root']}")
    for i in np.argsort(-sims)[:top]:
        print(f"{sims[i]:.3f}  {index['durs'][i]:6.1f}s  {index['names'][i]}")


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须大于 0")
    return number


def _add_model_args(parser):
    parser.add_argument("--models", help="模型根目录（含 clap-general/）")
    parser.add_argument("--clap-model", help="CLAP 模型目录或 Hugging Face 仓库名")
    parser.add_argument("--device", help="auto、cpu、cuda、cuda:0 或 mps")


def _add_commands(subparsers):
    parser_build = subparsers.add_parser("build", help="给音频文件夹建索引")
    parser_build.add_argument("folder", metavar="FOLDER", help="音频文件夹（递归）")
    parser_build.add_argument("index", metavar="INDEX", help="索引文件，建议以 .npz 结尾")
    _add_model_args(parser_build)

    parser_query = subparsers.add_parser("query", help="用文字描述检索")
    parser_query.add_argument("index", metavar="INDEX", help="索引文件")
    parser_query.add_argument("text", metavar="TEXT", help="英文描述，例如 glass shatter")
    parser_query.add_argument("--top", type=_positive, default=10, help="返回条数，默认 10")
    _add_model_args(parser_query)

    parser_like = subparsers.add_parser("like", help="用参考音检索")
    parser_like.add_argument("index", metavar="INDEX", help="索引文件")
    parser_like.add_argument("audio", metavar="AUDIO", help="参考音频")
    parser_like.add_argument("--top", type=_positive, default=10, help="返回条数，默认 10")
    _add_model_args(parser_like)


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "index",
        help="CLAP 音效检索（build / query / like）",
        description="CLAP 音效检索：建索引、文字搜音、以声搜音。",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    _add_commands(actions)
    parser.set_defaults(func=run)
    return parser


def build_parser():
    parser = argparse.ArgumentParser(
        prog="sfx index",
        description="CLAP 音效检索：建索引、文字搜音、以声搜音。",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    _add_commands(actions)
    return parser


def run(args):
    import numpy as np

    if args.action == "build":
        if not os.path.isdir(args.folder):
            print(f"错误：文件夹不存在：{args.folder}", file=sys.stderr)
            return 1
        if not collect(args.folder):
            print(
                f"错误：{args.folder} 里没有找到支持的音频（{', '.join(EXT)}）。",
                file=sys.stderr,
            )
            return 1
        encoder = Encoder(args.models, args.clap_model, args.device)
        return 0 if build(args.folder, args.index, encoder) else 1

    path = index_path(args.index)
    if not os.path.isfile(path):
        print(
            f"错误：索引不存在：{path}\n请先运行：sfx index build <音频文件夹> <索引.npz>",
            file=sys.stderr,
        )
        return 1

    if args.action == "like" and not os.path.isfile(args.audio):
        print(f"错误：找不到参考音频：{args.audio}", file=sys.stderr)
        return 1

    encoder = Encoder(args.models, args.clap_model, args.device)
    if args.action == "query":
        query = encoder.text(args.text)
    else:
        query, _ = encoder.audio(args.audio)

    with np.load(path, allow_pickle=True) as index:
        show(index, query, args.top)
    return 0


if __name__ == "__main__":
    from sfx_toolkit import console

    console.setup()
    sys.exit(run(build_parser().parse_args()))
