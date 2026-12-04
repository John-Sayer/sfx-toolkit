# sfx-toolkit

简体中文 | [English](README.en.md)

给独立游戏开发者的本地音效工具箱。检查 WAV 的响度和削波，把候选音效和参考音放在同一套客观指标下比较，用 CLAP 按文字或参考音检索素材，再用 AST + CLAP 给候选音效打一个“机器听感”分。

全部在本地运行，不上传音频，不训练模型。分数只用于缩小范围，最终仍以人耳 A/B 为准。

## 四个工具

| 命令 | 做什么 | 依赖 |
|---|---|---|
| `sfx wav` | WAV 格式、声道、位深、采样率、时长、峰值、RMS、波峰因数、削波样本、最长连续削波、近满幅样本、直流偏移 | Python 标准库 |
| `sfx compare` | 参考音与候选音的时长、响度、峰值、起音、衰减、频谱质心、平坦度、频带能量、MFCC 音色相似度；可画频谱图 | numpy、librosa、ffmpeg（仅频谱图） |
| `sfx index` | 给音效文件夹建 CLAP 向量索引，用英文描述或参考音检索 | torch、transformers、librosa |
| `sfx score` | AST 给出 AudioSet 前 3 类与目标类把握，CLAP 给出文字相似度和参考音相似度 | torch、transformers、librosa |
| `sfx doctor` | 检查依赖、模型来源、CUDA 和 ffmpeg 状态 | 无 |

## 安装

要求 Python 3.10 或更高版本。ffmpeg 是可选的，只有 `compare` 画频谱图时用到。

```bash
git clone <仓库地址> sfx-toolkit
cd sfx-toolkit

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

python -m pip install -U pip
pip install -r requirements.txt        # wav + compare
pip install -r requirements-clap.txt   # index + score
```

也可以作为包安装：

```bash
pip install -e ".[compare,clap]"
sfx doctor
```

如果要用 GPU，先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 的说明安装与显卡驱动匹配的 torch，再安装 `requirements-clap.txt`。例如：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-clap.txt
```

安装后先跑：

```bash
python sfx.py doctor
```

## 模型

`index` 和 `score` 需要两个模型。模型权重不随仓库分发，默认在第一次运行时从 Hugging Face 下载到本机缓存。

| 用途 | 默认模型 | 大小（约） | 许可 |
|---|---|---|---|
| AudioSet 分类（AST） | `MIT/ast-finetuned-audioset-10-10-0.4593` | 346 MB | BSD-3-Clause，以模型主页为准 |
| 声音-文字 / 声音-声音（CLAP） | `laion/larger_clap_general` | 780 MB | Apache-2.0，以模型主页为准 |

两者合计约 1.1 GB。首次运行需要网络；之后的运行只读本地缓存。

### 放到本地目录

推荐把模型放在仓库外的固定位置，目录结构如下：

```text
models/
  ast-audioset/
    config.json
    preprocessor_config.json
    pytorch_model.bin（或 model.safetensors）
    ...
  clap-general/
    config.json
    preprocessor_config.json
    pytorch_model.bin
    tokenizer.json
    ...
```

手动下载：

```bash
pip install huggingface_hub

huggingface-cli download MIT/ast-finetuned-audioset-10-10-0.4593 \
  --local-dir models/ast-audioset

huggingface-cli download laion/larger_clap_general \
  --local-dir models/clap-general
```

新版 `huggingface_hub` 也提供等价的 `hf download` 命令。

然后任选一种方式告诉工具：

```bash
python sfx.py score spec.json out --models models
python sfx.py index build 素材库 素材库.npz --models models
```

```powershell
$env:SFX_MODELS = "D:/models/sfx"
```

或写进配置文件（见下文）。也可以直接用 `--ast-model` / `--clap-model` 指向具体目录，或填其他兼容的 Hugging Face 仓库名。

### 离线

模型已经下载到本地后，设置：

```powershell
$env:HF_HUB_OFFLINE = "1"
```

并确保命令行或配置中的模型路径指向真实存在的目录。工具本身不联网，唯一可能的网络访问来自 transformers 的模型下载。

如果访问 Hugging Face 困难，可以自行配置 `HF_ENDPOINT` 镜像；镜像由第三方提供，请自行确认可靠性。

## 五分钟上手

示例音频由脚本生成，不会提交到仓库。

```bash
python examples/make_test_wav.py
```

会生成三个 48 kHz、16 位、单声道 WAV：

- `examples/out/sine_440.wav`：440 Hz 正弦，峰值约 -6 dBFS
- `examples/out/sweep_100_8000.wav`：100 Hz 到 8 kHz 扫频
- `examples/out/noise_clipped.wav`：低电平白噪声，中间有 50 个满幅样本

### 1. 检查 WAV

```bash
python sfx.py wav examples/out/sine_440.wav examples/out/noise_clipped.wav
```

应当看到正弦的峰值约 -6 dBFS、削波样本为 0；噪声文件的削波样本为 50、最长连续削波为 50、峰值 0 dBFS。加 `--json` 输出结构化结果。

### 2. 客观对比

```bash
python sfx.py compare examples/pairs.example.json examples/out/compare
```

输出 `examples/out/compare/report.md`；装了 ffmpeg 时还会为每个文件生成一张频谱图。

### 3. 建索引、搜音

```bash
python sfx.py index build examples/out examples/out/demo.npz

python sfx.py index query examples/out/demo.npz "a clean sine tone"
python sfx.py index query examples/out/demo.npz "white noise" --top 3

python sfx.py index like examples/out/demo.npz examples/out/sine_440.wav
```

### 4. 机器评分

```bash
python sfx.py score examples/score.example.json examples/out/score
```

输出 `examples/out/score/score.md` 和 `score.json`。第一次运行会下载模型。

## 命令详解

### `sfx wav`

```text
python sfx.py wav FILE [FILE ...] [--json]
```

输出列：

| 列 | 含义 |
|---|---|
| 峰值 dBFS | 样本峰值的绝对值，0 为满幅 |
| RMS dBFS | 整段的均方根电平 |
| 波峰因数 dB | 峰值减 RMS，越大瞬态越强 |
| 削波样本 | 达到满幅（±32767 等）的样本数 |
| 削波占比 % | 削波样本占全部样本的比例 |
| 最长连续削波 | 最长一段连续满幅样本的长度 |
| 近满幅 (-0.3dB) | 超过 -0.3 dBFS 的样本数，用来发现“快削了”的素材 |
| 直流偏移 | 样本均值，明显不为 0 说明有直流偏置 |

只支持 PCM 16/24/32 位 WAV。8 位、浮点 WAV、RF64/WAVE64 会返回错误。任一文件读取失败时退出码为 1。

### `sfx compare`

```text
python sfx.py compare PAIRS_JSON OUT_DIR [--no-spectrograms]
```

`PAIRS_JSON` 是数组，路径相对于 JSON 所在目录：

```json
[
  {
    "name": "枪声",
    "ref": "参考.wav",
    "cand": ["候选1.wav", "候选2.mp3"]
  }
]
```

输出 `OUT_DIR/report.md`，以及 `spec_01.png`、`spec_02.png`……频谱图。

指标含义：

| 指标 | 说明 |
|---|---|
| 起音 ms | RMS 包络从峰值 10% 升到 90% 的时间，越短越“脆” |
| 衰减 秒 | 从峰值降到 -30 dB 的时间，近似混响尾巴长短 |
| 质心 Hz | 频谱质心，越高越亮、越低越闷 |
| 平坦度 | 0–1，越接近 1 越像噪声，越低越有音高 |
| 频带 % | <150 / 150–1k / 1k–4k / >4k Hz 的能量占比 |
| 音色相似度 | 平均 MFCC 向量的余弦相似度，越高越像 |
| 频带差异 | 与参考音频带分布的总差异 |

没有 ffmpeg 时，加 `--no-spectrograms` 可以跳过画图；不加也会自动跳过并提示，不会中断。

### `sfx index`

```text
python sfx.py index build FOLDER INDEX [--models DIR] [--clap-model SPEC] [--device DEV]
python sfx.py index query INDEX TEXT [--top N] [--models DIR]
python sfx.py index like  INDEX AUDIO [--top N] [--models DIR]
```

- `build` 递归收集 `.wav .aif .aiff .flac .mp3 .ogg`，每 50 个文件保存一次，可断点续跑。索引已经存在的文件按相对路径跳过，新增文件只算新增部分。
- 长音频取开头、中间、结尾最多 3 段、每段 10 秒，向量取平均。
- 索引是 `.npz` 文件，只存文件名、时长和向量，不复制音频。
- `query` 的提示词用英文效果更好，例如 `glass shatter on concrete`、`distant thunder`。
- 相似度是余弦值，只在同一批结果内部比较有意义。

### `sfx score`

```text
python sfx.py score SPEC_JSON OUT_DIR [--models DIR] [--ast-model SPEC] [--clap-model SPEC] [--device DEV]
```

清单格式：

```json
[
  {
    "name": "枪声",
    "files": ["候选1.mp3", "候选2.wav"],
    "texts": ["a single pistol gunshot echoing in a large underground subway station"],
    "labels": ["Gunshot", "gunfire"],
    "refs": ["参考1.wav"],
    "score_refs": false
  }
]
```

字段：

- `name`：组名，必填。
- `files`：要评分的文件，必填。
- `texts`：英文文字描述，可多条，取最高相似度。
- `labels`：关心的 AudioSet 类别关键词，英文子串匹配。
- `refs`：参考音，用来算 CLAP 声音相似度。
- `score_refs`：为 `true` 时，参考音本身也出现在表格里被打分。

输出：

- `score.md`：人看的表格。
- `score.json`：程序读的明细，包含每组的 AST 前 3 类、目标类把握、CLAP 文字与参考音分数。

`CLAP 文字` 是余弦相似度。经验上约 0.1 以下基本无关，0.3 以上很贴切，但只在同一组内比较才有意义。

### `sfx doctor`

```text
python sfx.py doctor [--models DIR] [--ast-model SPEC] [--clap-model SPEC] [--device DEV]
```

打印 Python、numpy、librosa、soundfile、torch、transformers、ffmpeg、配置文件、模型来源和 CUDA 状态。装完环境先跑这个。

## 配置

优先级从高到低：

1. 命令行参数
2. 环境变量
3. 配置文件
4. 内置默认值

配置文件默认位置：

- Windows：`%APPDATA%\sfx-toolkit\config.json`
- Linux / macOS：`~/.config/sfx-toolkit/config.json`

可以用 `SFX_CONFIG` 指向其他文件。内容示例：

```json
{
  "models_dir": "D:/models/sfx",
  "device": "cuda"
}
```

环境变量：

| 变量 | 含义 |
|---|---|
| `SFX_MODELS` | 模型根目录，下面放 `ast-audioset/`、`clap-general/` |
| `SFX_AST_MODEL` | AST 模型目录或 Hugging Face 仓库名 |
| `SFX_CLAP_MODEL` | CLAP 模型目录或 Hugging Face 仓库名 |
| `SFX_DEVICE` | `auto`、`cpu`、`cuda`、`cuda:0`、`mps` |
| `SFX_CONFIG` | 配置文件路径 |
| `HF_HUB_OFFLINE` | 设为 `1` 时禁止联网下载模型（transformers 读取） |

## 依赖与许可

本仓库代码以 Apache License 2.0 授权，见 `LICENSE`。第三方依赖和模型许可见 `NOTICE`。

| 组件 | 用途 | 许可 |
|---|---|---|
| numpy | 数值计算 | BSD-3-Clause |
| librosa | 音频读取与声学特征 | ISC |
| python-soundfile | 音频解码 | BSD-3-Clause |
| torch | 模型推理 | BSD-3-Clause（另附条款） |
| transformers | AST / CLAP 加载 | Apache-2.0 |
| ffmpeg | 频谱图（可选） | LGPL-2.1-or-later 或 GPL，视构建而定 |
| AST 权重 | AudioSet 分类 | BSD-3-Clause，以模型主页为准 |
| CLAP 权重 | 音频/文字向量 | Apache-2.0，以模型主页为准 |

模型权重、参考音频和商业音效素材都不进仓库。

## 已知限制

- `wav` 只支持 PCM 16/24/32 位 WAV；不支持 8 位、浮点 WAV、RF64、WAVE64、AIFF、FLAC。
- 峰值是样本峰值，不是真峰值（true peak）；没有做 oversampling，也没有 LUFS / EBU R128 响度。
- 削波只统计达到满幅的样本，检测不到样本之间的重建削波。
- `compare` 的起音基于 512 点帧长、128 点 hop 的 RMS 包络，很短或很软的瞬态可能不准；频谱质心和平坦度按整段音频平均。
- `compare` 为了统一指标会把音频重采样到 44.1 kHz，峰值可能比原始文件略高（例如满幅噪声从 0.0 变成 0.3 dB），不能当作真峰值。
- MFCC 相似度和频带差异是粗糙的音色指标，不能代替人耳判断。
- `index` 的 CLAP 模型更擅长通用声音，对游戏专用的合成音效不一定准；英文提示词效果更好。
- `index` 建好后如果文件被移动或改名，需要重建对应条目；索引本身不做去重。
- `index` 生成的 `.npz` 记录了建索引时的根目录绝对路径；分享索引前请确认路径是否敏感。
- `score` 的 AST 只能输出 AudioSet 的 527 个类别，游戏里的魔法、UI 提示音等常常只能落到相近类。
- CLAP 分数是相对值，不同批次、不同模型之间不要直接比较。
- 同时加载 AST 和 CLAP 约需 2–3 GB 内存（CPU）或相近显存；显存不足时用 `--device cpu`。
- 首次运行需要下载约 1.1 GB 模型；离线环境请先手动下载。

## 开发与测试

```bash
# 语法检查
python -m py_compile sfx.py sfx_toolkit/*.py examples/make_test_wav.py tools/check_repo.py tests/test_smoke.py

# 冒烟测试（不下载模型）
python -m unittest discover -s tests -v

# 发布前检查：密钥、本机路径、二进制文件
python tools/check_repo.py
```

完整模型测试可以手工运行：

```bash
python examples/make_test_wav.py
python sfx.py index build examples/out examples/out/demo.npz
python sfx.py index query examples/out/demo.npz "a clean sine tone"
python sfx.py score examples/score.example.json examples/out/score
```

## 目录结构

```text
sfx-toolkit/
  sfx.py                 统一入口
  sfx_toolkit/
    cli.py               子命令组装与 doctor
    config.py            模型路径、设备、配置文件
    wav_analyze.py       WAV 检查
    sound_compare.py     客观对比
    sfx_index.py         CLAP 索引与检索
    sfx_score.py         AST + CLAP 评分
    testaudio.py         测试音频生成
    console.py           控制台编码
  examples/
    make_test_wav.py     生成示例音频
    pairs.example.json   对比清单示例
    score.example.json   评分清单示例
  tests/
    test_smoke.py        冒烟测试
  tools/
    check_repo.py        发布前检查
  requirements.txt       compare 依赖
  requirements-clap.txt  index / score 依赖
  LICENSE                Apache-2.0
  NOTICE                 第三方依赖与模型许可
```
