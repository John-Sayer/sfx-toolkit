# -*- coding: utf-8 -*-
"""冒烟测试：不依赖模型，默认只跑 wav 和 compare。

运行：
    python -m unittest discover -s tests -v

compare 部分需要 numpy、librosa；缺失时自动跳过。
CLAP/AST 的完整测试请按 README 的命令手工跑，避免测试时下载 1.1 GB 模型。
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sfx_toolkit import cli, sound_compare, testaudio, wav_analyze  # noqa: E402


def has_module(name):
    return importlib.util.find_spec(name) is not None


class WavAnalyzeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = Path(cls.tmp.name)
        cls.sine = testaudio.write_sine(out / "sine_440.wav", seconds=0.5)
        cls.clipped = testaudio.write_noise_clipped(
            out / "noise_clipped.wav", seconds=0.5
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sine(self):
        result = wav_analyze.analyze(str(self.sine))
        self.assertEqual(result["channels"], 1)
        self.assertEqual(result["bit_depth"], 16)
        self.assertEqual(result["sample_rate"], 48000)
        self.assertAlmostEqual(result["duration_s"], 0.5, places=2)
        self.assertAlmostEqual(result["peak_dBFS"], -6.0, delta=0.2)
        self.assertEqual(result["clip_samples"], 0)

    def test_clipped_burst(self):
        result = wav_analyze.analyze(str(self.clipped))
        self.assertEqual(result["clip_samples"], 50)
        self.assertEqual(result["clip_max_run"], 50)
        self.assertAlmostEqual(result["peak_dBFS"], 0.0, delta=0.1)
        self.assertGreater(result["clip_pct"], 0)

    def test_cli_json(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli.main(["wav", str(self.sine), "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buffer.getvalue())
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["sample_rate"], 48000)

    def test_cli_missing_file(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                code = cli.main(["wav", str(Path(self.tmp.name) / "nope.wav")])
        self.assertEqual(code, 1)


@unittest.skipUnless(
    has_module("numpy") and has_module("librosa"), "需要 numpy 和 librosa"
)
class CompareTest(unittest.TestCase):
    def test_compare_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = testaudio.write_sine(root / "sine_440.wav", seconds=0.5)
            cand = testaudio.write_noise_clipped(root / "noise_clipped.wav", seconds=0.5)
            pairs = root / "pairs.json"
            pairs.write_text(
                json.dumps(
                    [{"name": "示例", "ref": ref.name, "cand": [cand.name]}],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                report = sound_compare.compare(pairs, root / "out", spectrograms=False)
            text = Path(report).read_text(encoding="utf-8")
            self.assertIn("音色相似度", text)
            self.assertIn("sine_440.wav", text)
            self.assertIn("noise_clipped.wav", text)


if __name__ == "__main__":
    unittest.main()
