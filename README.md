# Dynaria

## 简介

本项目是**面向三面下落音游 Dynamix / Dynamite 的 AI 辅助写谱框架**，同时可作为统一的训练方法论迁移到移动端下落式音游上。

> *Dynaria = Dynamix + Aria（咏叹调）*——将 Dynamix 独有的正面 + 左/右三面下落视作「双手协同演奏的统一乐器」，提供从音频特征提取、数据去重质检、两阶段三面联合训练、DPO 手感偏好对齐到端到端 XML 谱面生成的完整开源管线。

**谱面实机预览**：[恶果-consequences- GIGA（Bilibili）](https://www.bilibili.com/video/BV1bb2FzjE5x/)

> [!TIP]
> **推荐配套制谱器（内置命令直调 AI 写谱）**：推荐搭配 [Jerry-1031/DyNode](https://github.com/Jerry-1031/DyNode) 分支使用（基于原版 [NordLandeW/DyNode](https://github.com/NordLandeW/DyNode) 扩展）。该分支已正式支持在制谱器内按 `.` / `/` 呼出命令栏，直接通过 `.dynaria <起始小节> <结束小节> <定数>` 等内部命令调用 Dynaria 选段生成三面谱面（支持 `Ctrl+Z` 一键撤回、跨边界长条保护与 MCP 接入 Agent），详见 [DyNode + Dynaria 环境设置](https://github.com/Jerry-1031/DyNode/blob/main/docs/dynaria.md) 与 [Releases 下载页](https://github.com/Jerry-1031/DyNode/releases)。

## 系统架构

```mermaid
flowchart LR
    A["输入音频 (MP3/WAV/OGG)"] --> B["Demucs 4-Stems (81维/轨)<br/>+ MERT-v1-95M + 28维宏特征<br/>+ Basic Pitch MIDI"]
    B --> C["阶段一：UnifiedOnsetV11<br/>(TCN + BiGRU + 真实CFG + MeterHead)"]
    C --> D["三面联合骨架解码<br/>正面骨架 + 左右 PAD/MIXER 防放置滑轨"]
    D -->|"8维实时侧板占手 side_cond"| E["阶段二：FrontLayoutTransformer V1.1<br/>(事件级自回归 + DPO 手感对齐)"]
    E --> F["CHAIN 机制精修 & 尾杀蓝起红滑<br/>+ 三面物理体检"]
    F --> G["导出标准 Dynamix CMap XML"]
```

## 核心特性

1. **三面统一联合建模（`UnifiedOnsetV11`，14.06M 参数）**
   - 一次前向同步预测正面（蓝/红/黄、同拍 Tap+Hold 混押、长条体、多押、`+1/32` 红滑键头）与左/右双侧（`PAD` / `MIXER` / `MULTI` 键型、长条体、5 槽位、5 档动态键宽），辅以并集采音头（`F∪L∪R`）彻底解决「侧面独奏被当正面空拍误罚」问题。
   - **独立 `null_scalar_emb` 真实 CFG**：修复零向量外推陷阱，实现定数、密度、并发指力的单调可控。
   - **虚拟 `1.5x BPM` 三连音双通道 + 拍级 `MeterHead` 门控**：在 `1/48` 网格上与 ONNX Basic Pitch MIDI 协同，精准接管真实 `1/12` 三连音乐句而不破坏直拍段。
2. **感知侧板无轨自回归排键 + DPO 手感对齐（`FrontLayoutTransformer V1.1`，5.00M 参数）**
   - 将左右侧板实时占手状态编码为 8 维条件向量（`side_cond`）直接注入阶段二自回归 Transformer，使正面每一颗音符的左右手分配与横坐标从生成之初就与左右侧板原生避让协调（盲测原生避让率 `90.1%`，DPO 偏好胜率 `88.1%`）。
3. **声学特征与零偏移漂移管线（81 维四轨 + MERT + 28 维宏特征）**
   - Demucs 四轨分离（Drums / Bass / Vocals / Other），每轨提取 81 维特征（64 维 log-mel、半步池化瞬态、RMS、双分辨率 Chroma、真实混音响度占比、相对分贝与起音微偏移）。
   - 叠加 `MERT-v1-95M` 线性插值表征与 28 维乐句自相似（1/2/4 小节）及 Build-Up 宏特征。
   - **特征对齐与 XML Offset 解耦**：推理时自动将 Demucs 特征采样锚定到真实瞬态峰（消除 MP3 编码填充偏移），导出 XML 时严格保留用户设定的 `m_timeOffset`。
4. **Dynamix 专属玩法机制优化**
   - **MIXER 音高/频谱质心驱动「防放置大滑轨」**：打破离散槽位居中塌缩，将左/右 MIXER 展开至全轨 `[0.45, 4.55]` 顺滑大斜扫/V 形折返/蛇形波浪，实测单指原地不动（AFK）命中率从 `91.5%` 降至 `38.5%`。
   - **正面 CHAIN「按住不抬手顺滑」与尾杀 Tap 减负**：保留高密尾杀中的强拍双押与前序蓝键楼梯，将过密高速单蓝流顺同一斜率无缝转化为 `Tap → Chain` 蓝起红滑，兼顾采音完整性与手感爽度。
5. **跨音游社区可迁移方法论**
   - 完整技术设计、踩坑复盘与向 Phigros / Arcaea / 4K / CHUNITHM / Malody 等音游迁移的指南详见 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)。

## 环境安装

推荐使用 Python `3.10+` 与支持 CUDA 的 PyTorch 环境：

```bash
git clone https://github.com/PurpleDuck810/Dynaria.git
cd Dynaria

# 0. （可选）创建虚拟环境
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 1. 按本机 CUDA 版本安装 PyTorch（示例为 CUDA 12.8）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2. 安装项目依赖
pip install -r requirements.txt
```

## 预训练权重

预训练权重已托管至 Hugging Face：[https://huggingface.co/PurpleDuck810/Dynaria](https://huggingface.co/PurpleDuck810/Dynaria)

- **自动拉取（推荐）**：直接运行 `scripts/generate_v11.py` 或 `python app.py`，若 `models/` 目录缺少对应权重，将自动从 `PurpleDuck810/Dynaria` 下载（国内用户可先设置 `HF_ENDPOINT=https://hf-mirror.com` 加速）。
- **零配置整合包**：不熟悉 Python 环境的谱师可直接前往 [GitHub Releases](https://github.com/PurpleDuck810/Dynaria/releases) 下载 `Dynaria-v1.2.0-Portable.zip` 双击运行（包内附带 `AGENTS.md`，可直接交给本地 Agent 工具自动无头调用出谱）。
- **手动下载**：也可从 Hugging Face 手动下载 `v11_unified_best.pt`、`v11_unified_giga1415.pt`、`v11_layout_best.pt`、`v11_hitsound_critic.pt`、`reb_diff_estimator.pt` 放入 `models/` 目录。

## 快速推理：端到端生成 Dynamix XML

```bash
python scripts/generate_v11.py \
  --input path/to/song.mp3 \
  --output outputs/MySong_GIGA145.xml \
  --title "My Song" \
  --bpm 190 \
  --difficulty 14.5 \
  --left-region MIXER \
  --right-region PAD \
  --enable-midi \
  --max-fingers 4 \
  --max-chord 3
```

常用参数说明：
- `--difficulty`：目标定数（`>= 13.5` 自动路由至 GIGA 14–15 专精权重）。
- `--left-region` / `--right-region`：侧板类型，支持 `PAD` / `MIXER` / `MULTI` / `NONE`。
- `--offset`：手动指定 XML 偏移（秒）；省略时自动检测，且内部自动将 Demucs 特征与真实瞬态对齐。
- `--enable-midi`：启用 ONNX Basic Pitch 旋律/贝斯引导与虚拟 `1.5x` 三连音通道。
- `--max-fingers` / `--max-chord`：总并发手指上限与正面最大多押数。

生成后可运行物理与手感体检脚本：

```bash
python scripts/validate_xml.py outputs/MySong_GIGA145.xml
```

## Python 推理 API

在仓库根目录运行以下示例。传入本地音频即可在内存中获取三面音符。无需启动 WebUI，写出 XML 是可选步骤。请按实际音频调整文件路径、BPM 和首拍偏移。

```python
from pathlib import Path
from src.inference import GenerationConfig, generate_chart

audio = Path("song.mp3")
config = GenerationConfig(
    bpm=182, offset_sec=1.298, difficulty=14.5,
    start_bar=16, end_bar=24, left_region="MIXER", right_region="PAD",
    side_density=1.0, chord_bias=-0.05, triple_bias=-0.10,
    enable_midi=True, max_fingers=4, max_chord=3,
)
result = generate_chart(audio, config, progress=lambda value, msg: print(f"{value:.0%} {msg}"))
for face, notes in result.events.items():
    print(face, len(notes))
result.write_xml(Path("outputs/section.xml"), title=audio.stem)
```

- `bpm <= 0` 自动估算 BPM。`offset_sec=None` 自动对齐，显式传入 `0` 会保留零偏移。导出使用 `result.offset_sec`，声学特征单独使用 `result.feature_offset_sec`。
- `start_bar` 和 `end_bar` 使用当前 Dynaria 的 **0 基、左闭右开** 全曲小节坐标。上例 `[16, 24)` 对应从 1 开始计数的第 17 至 24 小节。省略两个参数生成整曲。选段仍基于全曲提取特征。
- `result.events` 按 `front`、`left`、`right` 分组。`time` 和长条的 `end_time` 保留全曲小节坐标，`pos` 是 CMap 左边缘，`wid` 是完整宽度。恒定 4/4 拍时，音频秒数为 `result.offset_sec + time * 240 / result.bpm`。
- `style="AUTO"` 根据侧板自动匹配原型，`"DEFAULT"` 选通用原型。命令行原有的 `--style DEFAULT` 仍采用自动匹配。WebUI 保留原有参数默认值和等效 BPM 换算。

对接 DyNode 时可直接传入 **1 基、左闭右开** 的小节范围和毫秒偏移。`from_dynode` 会将输入换算为内部坐标，`to_dynode` 返回与 `--dynode-compat --output-json` 相同的字典，无需手动调整小节编号、中心位置或侧面显示宽度。字段说明见 [DyNode 接口文档](docs/DYNODE_INTEGRATION.md)。

```python
editor_config = GenerationConfig.from_dynode(
    bpm=182, offset_ms=1298, start_bar=17, end_bar=25, difficulty=14.5,
    left_region="MIXER", right_region="PAD", side_density=1.0,
    chord_bias=-0.05, triple_bias=-0.10, enable_midi=True,
)
payload = generate_chart(audio, editor_config).to_dynode(audio.stem)
print(payload["meta"]["total_notes"])
```

同一首歌反复调参时，可以保留模型和音频缓存。每首歌应使用独立目录，替换音频后请更换缓存路径。以下代码沿用首个示例的 `audio` 和 `config`。

```python
from dataclasses import replace
from src.inference import AudioCache, load_models, prepare_audio

folder = Path("workspace_cache/my_song_v1")
cache = AudioCache(folder / "stems", folder / "mert.npz", folder / "midi.npz")
prepare_audio(audio, cache)  # 可选预热。启用 MIDI 时会在生成阶段补齐 MIDI 缓存。
models = load_models(config.difficulty)
for temperature in (0.70, 0.85):
    options = replace(config, temperature=temperature)
    result = generate_chart(audio, options, models=models, cache=cache)
    print(temperature, len(result.events["front"]))
```

未传 `models` 时按定数自动选择通用或 GIGA 模型。显式传入后会复用这套权重，跨越 13.5 的分界时可重新调用 `load_models`。未传 `cache` 时使用临时文件。生成调用是同步的，建议同一进程串行推理。使用自定义权重时请仅加载可信来源的检查点。

运行 `python -m unittest discover -s tests -v` 可检查选段、偏移和缓存逻辑。设置环境变量 `DYNARIA_TEST_AUDIO` 指向一段本地测试音频（建议至少 12 秒）后，同一命令还会执行包含分轨、MERT、MIDI、模型推理和 XML 校验的集成测试。

## 目录结构

```text
Dynaria/
├── src/
│   ├── inference.py             # CLI、WebUI 和 Python 调用共用的推理入口
│   ├── decode_v11.py            # 三面滑窗预测与正面骨架解码
│   ├── dynode.py                # CMap 事件转 DyNode JSON 结构
│   ├── model_v11_unified.py     # 阶段一：三面统一联合架构 (TCN + BiGRU + 真实CFG)
│   ├── model_v04_layout.py      # 阶段二：感知侧板事件级自回归 Transformer
│   ├── front_features.py        # MERT 线性插值对齐 + 28维乐句自相似与宏观特征
│   ├── midi_side.py             # ONNX Basic Pitch 旋律/人声/贝斯引导与真三连音校验
│   ├── hitsound_critic.py       # 虚拟打击音效听审模型（去鬼键 / 错格吸附 / 双证补漏）
│   ├── side_decode.py           # 三面联合物理约束解码 + MIXER 防放置动态滑轨引擎
│   ├── onset_refine.py          # 采音精修、乐句双押防复读、正面 CHAIN 与黄条防碰撞终审
│   ├── pattern_grammar.py       # 乐句织体语法规划与 Build-Up 蓄力识别
│   ├── difficulty_estimator.py  # Reb / Explode 小数定数预测体检模型
│   └── chart_parser.py          # Dynamix CMap XML 解析器
├── scripts/
│   ├── preprocess_v11.py        # V1.1 数据预处理、倍速 BPM 折叠与偏移精确对齐
│   ├── train_v11_unified.py     # 阶段一三面统一底模训练（含 MERT 去重与黄金盲测）
│   ├── finetune_v11_giga1415.py # GIGA 14–15 专精微调（含 +1/32 红滑键头）
│   ├── finetune_v12_unified.py  # V1.2 统一精修（Vocal / Growl / MIXER+PAD 侧板平衡）
│   ├── train_hitsound_critic.py # 虚拟打击音效听审模型训练脚本
│   ├── train_v11_layout.py      # 阶段二感知侧板排键 + 侧板碰撞惩罚 DPO 训练
│   ├── generate_v11.py          # 端到端 V1.2 统一推理生成器
│   └── validate_xml.py          # 生成谱面并发指力/黄条碰撞/超高速蓝/三明治质检脚本
├── configs/                     # 规则配置、排除清单与脱敏 DPO 示例模板
├── docs/
│   ├── METHODOLOGY.md           # 面向全音游社区的架构设计与训练方法论白皮书
│   └── DYNODE_INTEGRATION.md    # DyNode 工具化原生兼容接口规范（1-based/ms/中心坐标/JSON）
├── CREDITS.md                   # 协助者与社区致谢
├── requirements.txt
└── LICENSE
```

## 开发说明：盲测基准

使用 v1.2.0 版本测试（全部验证集按 MERT 音频指纹严格去重留出）。

| 模型阶段 | 验证集规模（纯盲测） | 核心指标 |
| :--- | :--- | :--- |
| **阶段一 通用底模 V1.2**（`v11_unified_best.pt`） | 159 谱（`±22ms` 严格容差） | 正面 F1 **`77.91%`**（P `73.2%` / R `83.3%`），`+1/32` 红滑 F1 **`19.08%`**，MIX+PAD 专属 PAD F1 **`40.45%`** |
| **阶段一 GIGA 专精 V1.2**（`v11_unified_giga1415.pt`） | 76 谱（Lv.13–16，`±22ms`） | 正面 F1 **`78.47%`**（P **`75.2%`** / R `82.0%`），`+1/32` 红滑 F1 **`18.95%`**，MIX+PAD 专属 PAD 召回 **`63.3%`** |
| **虚拟打击音效听审**（`v11_hitsound_critic.pt`） | 40 张黄金盲测谱 | 总体准确率 **`95.2%`**，安全去鬼键 P `96.1%`，安全 `±1/48` 错格吸附 P `94.2%` |
| **阶段二 感知侧板排键**（`v11_layout_best.pt`） | 173 谱 | 左右手准确率 `82.9%`，Chain F1 `99.2%`，DPO 胜率 **`88.1%`**，原生避让率 **`90.1%`** |
| **实测写谱**（《恶果-consequences-》 / 曲师：Particulate，210 BPM，已获授权） | 对照谱师精修版（`±22ms`） | 精准率 **`85.98%`**（F1 `81.12%`），右 PAD **`68` 颗**（与人工谱 `68` 颗持平），黄条体碰撞 `0`、超高速蓝 `0` |

## 复现与自主训练

如果你希望使用自有/已授权谱面数据集复现或适配其他定数/风格：

```bash
# 1. 准备数据：将谱面压缩包放入 data/raw/，按需配置 configs/exclude_charts.json 与 dpo_negative_charts.json（参考 .example.json）

# 2. 提取 V1.1 81维四轨声学特征与标签（自动折半倍速卷轴 BPM、精确校正 m_timeOffset）
python scripts/preprocess_v11.py

# 3. 提取 MERT-v1-95M 音乐表征（写入 data/mert/）
python scripts/extract_mert.py

# 4. 训练阶段一：三面统一底模（自动执行 MERT 跨曲去重切分与 ons_lift 质量门控）
python scripts/train_v11_unified.py

# 5. （可选）微调阶段一 GIGA 14–15 专精权重（启用 +1/32 红滑键预测头）
python scripts/finetune_v11_giga1415.py

# 6. 训练阶段二：感知侧板无轨自回归排键 + DPO 偏好对齐
python scripts/train_v11_layout.py
```

## 当前局限性

本项目定位为**高质量 AI 打底与社区研究框架**，而非完全替代人类谱师。

当前 V1.2.0 存在以下明确局限：

1. **定数区间偏向高难（`Lv.14–15` 为主）**：高质量训练样本高度集中在 `MEGA 13–GIGA 15`，目前仅对 `Lv.14–15` 做了专精微调；`Lv.11–12` 及更低难度因优质样本稀疏，配键克制感与定数稳定度弱于高难区间。
2. **仅原生支持恒定 BPM 与常规 `4/4` 拍**：预处理与推理网格默认恒定 BPM，暂不支持中途变速（BPM Change）、复杂变拍号（如 `5/4`、`7/8`）及强演出类谱面。
3. **极端混音与极细微切分仍有误差**：
   - 基础 `1/48` 网格原生对齐 `1/16` 与 `1/12`（`+1/32` 目前仅对高难连续红滑键头开放），对慢 BPM 曲目中的 `1/32` 蓝键碎切片及缺乏明显瞬态起音的连奏 Lead 仍可能漏采（当前策略优先控制误采）；
   - 采音上限受限于 Demucs 四轨分离质量，在极端失真 Rawstyle / 厚重失真电子 Bass 与鼓组严重粘连的段落容易出现串音干扰。
4. **宏观演出与部分手感仍依赖后处理协同**：模型擅长单乐句内的采音与顺手走位，但缺乏资深谱师的「全曲主题呼应、视觉对称演出与刻意留白」意识；MIXER 防放置动态滑轨、高密尾杀蓝起红滑减负及双押防复读目前由模型与后处理规则协同完成，尚未完全端到端涌现。
5. **定数体检与硬件门槛**：内置定数预测模型主要反映密度与并发负载，未充分刻画单手耐力、纵连读谱与极端协调难度，结果仅供参考；端到端推理（Demucs + MERT + Basic Pitch）推荐使用 `>= 8GB` 显存的 NVIDIA GPU，纯 CPU 推理耗时较长。

## 后续路线图与生态接入

- **DyNode 编辑器集成与工具化（已上线）**：由 [Jerry1031](https://github.com/Jerry-1031) 基于原 [DyNode](https://github.com/NordLandeW/DyNode) 维护的分支 [Jerry-1031/DyNode](https://github.com/Jerry-1031/DyNode)（`v0.2.9+`）已正式支持在制谱器内通过 `.dynaria` 命令直接调用 Dynaria 选段写谱，并支持 `.mcp start` 接入 AI Agent；Dynaria 侧同时保留 `--dynode-compat` / `--offset-ms` / `--output-json` 原生适配接口，详见 [docs/DYNODE_INTEGRATION.md](docs/DYNODE_INTEGRATION.md)。
- **架构演进**：探索非均匀变速网格、低中难度蒸馏、端到端连续滑轨轨迹头及面向更多音游社区的通用适配层。

## 人工反馈与精修投稿（Human Feedback）

Dynaria 的采音校准与 DPO 手感对齐高度依赖真实谱师与玩家的反馈。如果你在使用过程中遇到漏采、误采、手感瑕疵，或者基于 Dynaria 生成的初稿完成了人工精修，非常欢迎通过以下入口提交反馈：

- **邮箱投稿（推荐，适合附带对照 `.xml` 与截图）**：`2760833917@qq.com`
  - 建议邮件标题注明：`[Dynaria Feedback] 曲风/BPM/定数`（例如 `[Dynaria Feedback] Complextro 128BPM Lv14.1`）
  - 欢迎附带：**AI 初稿 `.xml` + 人工精修 `.xml` 对照**、问题小节编号与简要修改说明（请勿附带未获授权的版权音频文件）
  - 所有被采纳用于后续训练或评估的精修对照，均会严格征询署名意愿并写入 [CREDITS.md](CREDITS.md)
- **GitHub Issues（适合公开讨论与 Bug 报告）**：[提交 Human Feedback Issue](https://github.com/PurpleDuck810/Dynaria/issues/new?template=human_feedback.md)

## 致谢

- **核心协助者**：
  - **[Xenokega](https://github.com/Xenokega)**：项目早期核心训练谱面数据集提供者与多轮精修对照反馈
  - **[Jerry1031](https://github.com/Jerry-1031)**：社区代表谱参考与资料整理，并将负责后续 DyNode 接入与工具化集成工作
- **特别鸣谢**：感谢曲师 **Particulate** 授权提供测试曲目《恶果-consequences-》！
- **社区支持**：感谢 **Dynamite 社区玩家与谱师** 提供的定数参考、反馈与帮助！
- 详细署名与第三方开源组件致谢请见 [CREDITS.md](CREDITS.md)。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源，欢迎任意音游社区参考、Fork 与二次开发。
