"""Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手（中文 WebUI）。

核心能力：
- 阶段一 UnifiedOnsetV11 三面统一联合模型（Lv.13.5+ 自动路由 GIGA 14–15 专精权重与 +1/32 红滑键头）
- 阶段二感知侧板 FrontLayoutV11 无轨自回归排键 + DPO 手感偏好对齐
- 自动解耦 Demucs 特征瞬态对齐与 XML Offset，消除 MP3 编码偏移导致的漏采
- 支持 ONNX Basic Pitch MIDI 引导与虚拟 1.5x BPM 三连音双通道
- 内置 MIXER 音高驱动防放置动态滑轨与高密尾杀「蓝起红滑（Tap→Chain）」减负
- 自动运行 Reb 定数体检、DynaChartView 实时渲染预览，支持一键下载 .xml 与试玩 .zip
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# 1. 优先挂载自带 tools 目录（ffmpeg.exe / DynaChartView.exe）
TOOLS_DIR = ROOT_DIR / "tools"
if TOOLS_DIR.exists():
    os.environ["PATH"] = str(TOOLS_DIR) + os.pathsep + os.environ.get("PATH", "")

# 2. 默认把 HuggingFace 缓存收敛在便携目录内的 hf_cache/；仅当离线模型齐全时才强制离线模式
LOCAL_HF_CACHE = ROOT_DIR / "hf_cache"
os.environ.setdefault("HF_HOME", str(LOCAL_HF_CACHE))
if (LOCAL_HF_CACHE / "hub" / "models--m-a-p--MERT-v1-95M").exists() and (LOCAL_HF_CACHE / "hub" / "models--adefossez--HTDemucs").exists():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import gradio as gr
import librosa
import numpy as np
import soundfile as sf
import torch

from scripts.chart_parser_safe import try_read_zip_bpm
from scripts.generate import estimate_inference_offset_sec
from scripts.render_compare import clip_xml_bytes
from src.hf_weights import ensure_dynaria_weight
from src.hitsound_critic import HitsoundCritic
from src.inference import (
    AudioCache,
    GenerationConfig,
    InferenceModels,
    generate_chart,
    load_models,
    prepare_audio,
)
from src.model_v04_layout import FrontLayoutTransformer
from src.model_v11_unified import UnifiedOnsetV11
from src.onset_refine import estimate_accurate_bpm

CACHE_DIR = ROOT_DIR / "workspace_cache"
OUT_DIR = ROOT_DIR / "outputs" / "webui"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNI_BASE_CKPT = ROOT_DIR / "models" / "v11_unified_best.pt"
UNI_GIGA_CKPT = ROOT_DIR / "models" / "v11_unified_giga1415.pt"
LAYOUT_CKPT = ROOT_DIR / "models" / "v11_layout_best.pt"
CRITIC_CKPT = ROOT_DIR / "models" / "v11_hitsound_critic.pt"
REB_EST_CKPT = ROOT_DIR / "models" / "reb_diff_estimator.pt"
RENDERER_EXE = TOOLS_DIR / "DynaChartView.exe"

TIME_SIG_BEATS = {
    "4/4（常规四拍）": 4.0,
    "3/4（三拍/华尔兹）": 3.0,
    "6/8（复二拍/三拍感）": 3.0,
    "5/4（五拍）": 5.0,
}

# 全局常驻核心模型（合计 ~135MB，CPU 与 4GB+ N卡均可流畅常驻）
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_UNI_BASE: Optional[UnifiedOnsetV11] = None
_UNI_GIGA: Optional[UnifiedOnsetV11] = None
_LAYOUT_MODEL: Optional[FrontLayoutTransformer] = None
_CRITIC_MODEL: Optional[HitsoundCritic] = None
_BASE_MODELS: Optional[InferenceModels] = None
_GIGA_MODELS: Optional[InferenceModels] = None
_STYLE_MAP: Dict[str, int] = {"DEFAULT": 0}


def init_core_models() -> None:
    global _BASE_MODELS, _GIGA_MODELS, _STYLE_MAP
    global _UNI_BASE, _UNI_GIGA, _LAYOUT_MODEL, _CRITIC_MODEL
    if _BASE_MODELS is not None or _GIGA_MODELS is not None:
        return

    models_dir = ROOT_DIR / "models"
    base = ensure_dynaria_weight("v11_unified_best.pt", models_dir, required=False)
    giga = ensure_dynaria_weight("v11_unified_giga1415.pt", models_dir, required=False)
    ensure_dynaria_weight("reb_diff_estimator.pt", models_dir, required=False)
    if not base.exists() and not giga.exists():
        raise FileNotFoundError(
            "未在 models/ 目录找到 v11_unified_best.pt 或 v11_unified_giga1415.pt，且自动下载失败。"
        )

    # WebUI 预热两种模型，命令行和单次 API 调用只加载选定的一种。
    first = load_models(10.0 if base.exists() else 14.5, device=_DEVICE,
                        unified_ckpt=base if base.exists() else giga)
    second = first.with_onset(giga) if base.exists() and giga.exists() else None
    _BASE_MODELS = first if base.exists() else None
    _GIGA_MODELS = second if base.exists() else first
    _STYLE_MAP = second.style_map if second and len(first.style_map) <= 1 else first.style_map

    # 保留便携包自检所使用的模型引用。
    _UNI_BASE = _BASE_MODELS.onset if _BASE_MODELS else None
    _UNI_GIGA = _GIGA_MODELS.onset if _GIGA_MODELS else None
    _LAYOUT_MODEL = first.layout
    _CRITIC_MODEL = first.critic


def _safe_stem(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", name).strip() or "song"


def _file_md5_short(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def prepare_audio_from_upload(file_path: str) -> Tuple[Path, str, float, Optional[float]]:
    """处理上传的音频或 .zip，返回（本地音频路径、曲目名、时长秒、若zip内含xml则返回原BPM）。"""
    p = Path(file_path)
    orig_name = _safe_stem(p.stem)
    zip_bpm: Optional[float] = None

    if p.suffix.lower() == ".zip":
        zip_bpm = try_read_zip_bpm(p)
        key = _file_md5_short(p)
        dst_dir = CACHE_DIR / f"upload_{key}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            auds = [
                n for n in zf.namelist()
                if n.lower().endswith((".mp3", ".ogg", ".wav", ".flac")) and "preview" not in Path(n).name.lower()
            ]
            if not auds:
                raise gr.Error("该压缩包中未找到有效音频文件（支持.mp3/.ogg/.wav/.flac）。")
            aud_name = Path(auds[0]).name
            out_audio = dst_dir / aud_name
            if not out_audio.exists():
                out_audio.write_bytes(zf.read(auds[0]))
        dur = float(librosa.get_duration(path=str(out_audio)))
        return out_audio, orig_name, dur, zip_bpm

    dur = float(librosa.get_duration(path=str(p)))
    return p, orig_name, dur, None


def _song_cache(audio_path: Path) -> AudioCache:
    folder = CACHE_DIR / f"song_{_file_md5_short(audio_path)}"
    return AudioCache(folder / "stems", folder / "mert_v2.npz", folder / "midi.npz")


def ensure_song_cache(audio_path: Path, progress=None) -> Tuple[Dict[str, Path], Path, Path, bool]:
    cache = _song_cache(audio_path)
    hit = cache.ready
    prepare_audio(audio_path, cache, device=_DEVICE, progress=progress)
    return cache.stems, cache.mert_path, cache.midi_path, hit


def on_file_uploaded(file_path: Optional[str], time_sig_label: str):
    if not file_path:
        return gr.update(), gr.update(), "请先上传一首音频（.mp3/.ogg/.wav/.flac）或Dynamix谱面.zip。"
    try:
        audio_path, song_name, dur, zip_bpm = prepare_audio_from_upload(file_path)
    except Exception as exc:
        return gr.update(), gr.update(), f"读取文件失败：{exc}"

    bpm_val = zip_bpm
    src_hint = "已从压缩包谱面读取原始BPM"
    if not bpm_val or bpm_val <= 0:
        bpm_val = round(estimate_accurate_bpm(str(audio_path)), 2)
        src_hint = "高精度自动估算BPM（已过滤常见4/3倍与1.5倍谐波误差，若需半速/倍速可点下方×2或×0.5）"

    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    total_bars = int(np.ceil(dur / (60.0 / (bpm_val / beats_per_bar))))
    info = (
        f"已载入曲目：**{song_name}**｜时长`{dur:.1f}`秒｜约`{total_bars}`小节\n\n"
        f"{src_hint}：`{bpm_val}` BPM。建议先点「一键自动对齐鼓点Offset」或试听4–8小节核对节拍。"
    )
    return bpm_val, min(max(8, total_bars // 3), max(8, total_bars - 8)), info


def auto_detect_offset_action(file_path: Optional[str], bpm: float, progress=gr.Progress()):
    if not file_path:
        raise gr.Error("请先上传音频或.zip文件。")
    if bpm <= 10:
        raise gr.Error("请先填写有效的BPM（大于10）。")
    audio_path, _, _, _ = prepare_audio_from_upload(file_path)
    stem_paths, _, _, hit = ensure_song_cache(audio_path, progress=progress)
    progress(0.85, desc="正在分析鼓点起音包络以对齐首拍 Offset…")
    off_sec = estimate_inference_offset_sec(stem_paths, float(bpm))
    off_ms = round(off_sec * 1000.0, 1)
    cache_msg = "（命中缓存）" if hit else "（已完成分轨与特征缓存，后续生成将大幅提速）"
    return off_ms, f"自动鼓点对齐完成：建议Offset = **`{off_ms:+.1f} ms`**{cache_msg}"


def preview_bar_audio(
    file_path: Optional[str],
    bpm: float,
    time_sig_label: str,
    offset_ms: float,
    start_bar: float,
    end_bar: float,
    with_metronome: bool,
):
    if not file_path:
        raise gr.Error("请先上传音频文件。")
    if bpm <= 10:
        raise gr.Error("请填写有效的BPM。")
    if end_bar <= start_bar:
        raise gr.Error("结束小节必须大于起始小节。")
    if (end_bar - start_bar) > 32:
        raise gr.Error("单次试听区间建议不超过32小节。")

    audio_path, song_name, dur, _ = prepare_audio_from_upload(file_path)
    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    bar_per_min = float(bpm) / beats_per_bar
    sec_per_bar = 60.0 / bar_per_min
    off_sec = float(offset_ms) / 1000.0

    t_start = max(0.0, start_bar * sec_per_bar + off_sec)
    t_end = min(dur, end_bar * sec_per_bar + off_sec)
    if t_end <= t_start + 0.1:
        raise gr.Error(f"选定区间[{start_bar}, {end_bar}]超出了歌曲总时长（{dur:.1f}秒）。")

    sr = 22050
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True, offset=t_start, duration=(t_end - t_start))

    if with_metronome:
        beat_sec = 60.0 / float(bpm)
        click_len = int(0.032 * sr)
        t_c = np.arange(click_len, dtype=np.float32) / sr
        env = np.exp(-t_c * 95.0)
        hi_click = 0.45 * np.sin(2 * np.pi * 1200.0 * t_c) * env
        lo_click = 0.28 * np.sin(2 * np.pi * 800.0 * t_c) * env

        n_beats = int(np.ceil((end_bar - start_bar) * beats_per_bar))
        first_beat_idx = int(round(start_bar * beats_per_bar))
        y = y.copy()
        for b in range(n_beats):
            abs_beat = first_beat_idx + b
            b_time = (abs_beat * beat_sec + off_sec) - t_start
            s_idx = int(round(b_time * sr))
            if 0 <= s_idx < len(y):
                clk = hi_click if (abs_beat % int(round(beats_per_bar)) == 0) else lo_click
                end_idx = min(len(y), s_idx + len(clk))
                y[s_idx:end_idx] = np.clip(y[s_idx:end_idx] + clk[: end_idx - s_idx], -1.0, 1.0)

    out_wav = OUT_DIR / f"preview_{_safe_stem(song_name)}_{int(start_bar)}_{int(end_bar)}.wav"
    sf.write(str(out_wav), y, sr, subtype="PCM_16")
    status = f"正在试听：**第{start_bar:g}~{end_bar:g}小节**（{t_start:.2f}s~{t_end:.2f}s，节拍器：{'开' if with_metronome else '关'}）"
    return str(out_wav), status


def render_preview_png(xml_path: Path, start_bar: float, end_bar: float) -> Optional[str]:
    if not RENDERER_EXE.exists():
        return None
    span = max(2.0, min(16.0, end_bar - start_bar))
    e_bar = start_bar + span
    out_png = xml_path.with_suffix(".png")
    with tempfile.TemporaryDirectory() as td:
        tmp_xml = Path(td) / "clip.xml"
        tmp_xml.write_bytes(clip_xml_bytes(xml_path.read_bytes(), start_bar, e_bar))
        cmd = [
            str(RENDERER_EXE),
            str(tmp_xml),
            str(out_png),
            "--scale", "0.30",
            "--speed", "0.42",
            "--page-limit", str(int(np.ceil(span)) + 1),
            "--bar-span", "1",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", check=False)
        if res.returncode == 0 and out_png.exists():
            return str(out_png)
    return None


def generate_chart_action(
    file_path: Optional[str],
    bpm: float,
    time_sig_label: str,
    offset_ms: float,
    difficulty: float,
    style_choice: str,
    threshold_override: float,
    chord_bias: float,
    temperature: float,
    max_fingers_in: int,
    max_chord_in: int,
    drums_gain: float,
    bass_gain: float,
    vocals_gain: float,
    other_gain: float,
    start_bar: float,
    end_bar: float,
    enable_midi: bool = True,
    enable_chain_relief: bool = True,
    enable_critic: bool = True,
    side_mode: str = "三面统一模型（V1.1.5 推荐）",
    left_region: str = "MIXER",
    right_region: str = "PAD",
    side_density: float = 1.0,
    range_only: bool = False,
    progress=gr.Progress(),
):
    if not file_path:
        raise gr.Error("请先上传音频文件或谱面.zip。")
    if bpm <= 10:
        raise gr.Error("请填写有效的BPM。")
    if range_only and end_bar <= start_bar:
        raise gr.Error("选区生成模式下，结束小节必须大于起始小节。")

    t0 = time.perf_counter()

    def _prog(val: float, desc: str = "") -> None:
        if progress is not None:
            progress(val, desc=desc)

    init_core_models()
    audio_path, song_name, _, _ = prepare_audio_from_upload(file_path)

    cache = _song_cache(audio_path)
    cache_hit = cache.ready
    beats_per_bar = TIME_SIG_BEATS.get(time_sig_label, 4.0)
    equiv_bpm = float(bpm) / beats_per_bar * 4.0
    use_giga = _GIGA_MODELS is not None and (float(difficulty) >= 13.5 or _BASE_MODELS is None)
    models = _GIGA_MODELS if use_giga else _BASE_MODELS
    routed_name = "v11_unified_giga1415（GIGA 14–15 专精）" if use_giga else "v11_unified_best（通用底模）"
    l_reg_str = "NONE" if "关闭" in str(side_mode) else str(left_region)
    r_reg_str = "NONE" if "关闭" in str(side_mode) else str(right_region)
    config = GenerationConfig(
        bpm=equiv_bpm, offset_sec=None if offset_ms is None else float(offset_ms) / 1000.0,
        difficulty=float(difficulty), style=style_choice.split("（")[0].strip(),
        threshold=float(threshold_override) if float(threshold_override) > 0.05 else 0.0,
        chord_bias=float(chord_bias), triple_bias=-0.10, temperature=float(temperature),
        max_fingers=int(max_fingers_in), max_chord=int(max_chord_in), max_bars=1000,
        stem_gains=(float(drums_gain), float(bass_gain), float(vocals_gain), float(other_gain)),
        start_bar=float(start_bar) if range_only else None, end_bar=float(end_bar) if range_only else None,
        enable_midi=enable_midi, allow_midi_fallback=True, enable_critic=enable_critic,
        enable_chain_relief=enable_chain_relief, crash_only="Crash" in str(side_mode),
        left_region=l_reg_str, right_region=r_reg_str, side_density=float(side_density),
    )
    result = generate_chart(
        audio_path, config, models=models, cache=cache,
        progress=lambda value, desc: _prog(min(value, 0.95), desc),
    )
    front_events, left_events, right_events = (result.events[s] for s in ("front", "left", "right"))
    xml_off_sec, feat_off_sec = result.offset_sec, result.feature_offset_sec
    th_f = result.threshold
    eff_style = result.style + ("（自动）" if config.style == "AUTO" else "")
    patched_trip_beats = result.triplet_beats
    hs_stats = result.handshake_stats
    midi_note = "已关闭"
    if result.midi_error is not None:
        midi_note = f"跳过（{result.midi_error}）"
    elif result.midi_counts is not None:
        midi_note = f"已启用（Other={result.midi_counts['other']}，真三连音小节={result.midi_counts['triplet_bars']}）"
    critic_txt = ""
    cr_stats = result.critic_stats
    if cr_stats is not None:
        critic_txt = (
            f"｜听审去鬼`{int(cr_stats['deleted_ghosts'])}`·吸附`{int(cr_stats['snapped_left']+cr_stats['snapped_right'])}`·"
            f"补漏`{int(cr_stats['rescued_misses'])}`（对齐度`{cr_stats['mean_keep_prob']*100:.1f}%`）"
        )
    mix_stats_txt = f"（MIXER防放置滑轨塑形`{result.mixer_runs}`段）" if result.mixer_runs else ""
    ch_stats_txt = ""
    ch_stats = result.chain_stats
    if ch_stats and (ch_stats["climax_runs_converted"] > 0 or ch_stats["front_afk_chains_expanded"] > 0):
        ch_stats_txt = f"｜尾杀蓝起红滑`{ch_stats['climax_runs_converted']}`段（转红`{ch_stats['climax_taps_to_chains']}`颗）"

    # 9. 导出 XML 与可试玩 ZIP
    tag = f"bar{int(start_bar)}_{int(end_bar)}" if range_only else "full"
    ts_str = time.strftime("%H%M%S")
    out_xml = OUT_DIR / f"{_safe_stem(song_name)}_Dynaria_Lv{float(difficulty):g}_{tag}_{ts_str}.xml"
    total_assets = result.write_xml(out_xml, song_name)

    out_zip = out_xml.with_suffix(".zip")
    diff_name = "GIGA" if difficulty >= 14 else ("MEGA" if difficulty >= 11 else ("HARD" if difficulty >= 7 else "NORMAL"))
    info_json = {
        "musicName": f"{song_name} (Dynaria草稿)",
        "musicComposer": "Unknown",
        "noterName": "Dynaria V1.1.6",
        "musicFile": f"music{audio_path.suffix.lower()}",
        "difficulties": {diff_name: str(int(round(difficulty)))},
    }
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("info.json", json.dumps(info_json, ensure_ascii=False, indent=2))
        zf.write(out_xml, arcname=f"{diff_name}.xml")
        zf.write(audio_path, arcname=f"music{audio_path.suffix.lower()}")

    # 10. Reb 定数体检与 DynaChartView 预览图渲染
    reb_line = ""
    if REB_EST_CKPT.exists() and not range_only:
        try:
            from src.difficulty_estimator import predict_xml_constant
            est = predict_xml_constant(out_xml, model_path=REB_EST_CKPT)
            top_b = " / ".join(f"{h['bar_range']}({h['nps']}NPS)" for h in est["hardest_bars"][:2])
            reb_line = (
                f"\n- **Reb定数体检**：预测定数**`{est['predicted_constant']:.2f}`**（相对目标`{est['predicted_constant']-float(difficulty):+.2f}`）"
                f"｜均密`{est['mean_nps']} NPS`｜高潮P90`{est['peak_nps_p90']} NPS`｜最难段`{top_b}`"
            )
        except Exception:
            pass

    _prog(0.96, desc="正在调用 DynaChartView 渲染高清谱面预览图…")
    p_start = float(start_bar)
    p_end = float(end_bar) if end_bar > start_bar else (p_start + 8.0)
    if not range_only and front_events:
        max_ev_bar = max(e["time"] for e in front_events)
        if p_start >= max_ev_bar:
            p_start = max(0.0, float(int(max_ev_bar // 3)))
            p_end = p_start + 8.0
    preview_png = render_preview_png(out_xml, p_start, p_end)

    n_tap = sum(1 for e in front_events if e["type"] == "NORMAL")
    n_chain = sum(1 for e in front_events if e["type"] == "CHAIN")
    n_hold = sum(1 for e in front_events if e["type"] == "HOLD")
    elapsed = time.perf_counter() - t0
    mode_txt = f"选区生成（第{start_bar:g}~{end_bar:g}小节）" if range_only else "整曲三面生成"
    device_txt = f"GPU（{torch.cuda.get_device_name(0)}）" if _DEVICE.type == "cuda" else "CPU通用模式"
    cache_txt = "命中本地缓存" if cache_hit else "首次提取已缓存"
    trip_txt = f"｜三连音通道接管`{patched_trip_beats}`拍" if patched_trip_beats > 0 else ""

    summary = (
        f"### 生成完成（耗时`{elapsed:.1f}`秒｜{device_txt}｜{cache_txt}）\n"
        f"- **引擎路由**：`{routed_name}`｜感知侧板排键：`{'V1.1' if models.side_aware else '基础'}`\n"
        f"- **模式与参数**：{mode_txt}｜目标定数`Lv.{difficulty:g}`｜原型`{eff_style}`｜正面阈值`{th_f:.3f}`\n"
        f"- **节拍与相位**：`{bpm:g} BPM`（{time_sig_label.split('（')[0]}）｜XML Offset`{xml_off_sec*1000:+.1f}ms`｜特征锁峰`{feat_off_sec*1000:+.1f}ms`\n"
        f"- **三面音符统计**：正面**`{len(front_events)}`**（蓝`{n_tap}`/红`{n_chain}`/黄`{n_hold}`）｜"
        f"左（{l_reg_str}）**`{len(left_events)}`**｜右（{r_reg_str}）**`{len(right_events)}`**｜总XML节点`{total_assets}`{mix_stats_txt}{ch_stats_txt}\n"
        f"- **MIDI与避让**：{midi_note}{trip_txt}{critic_txt}｜后处理正侧微调仅`{hs_stats['front_nudged_away']}`处{reb_line}\n"
        f"- **预览区间**：第`{p_start:g}~{min(p_end, p_start+16):g}`小节"
    )
    return preview_png, str(out_xml), str(out_zip), summary


def generate_full_action(*args, progress=gr.Progress()):
    return generate_chart_action(*args, range_only=False, progress=progress)


def generate_range_action(*args, progress=gr.Progress()):
    return generate_chart_action(*args, range_only=True, progress=progress)


def build_ui() -> gr.Blocks:
    init_core_models()
    style_choices = ["AUTO（按板型自动匹配）", "DEFAULT（通用Ranked风）"] + [
        k for k in _STYLE_MAP.keys() if k != "DEFAULT"
    ]
    device_badge = (
        f"当前推理设备：**GPU加速（{torch.cuda.get_device_name(0)}）**"
        if _DEVICE.type == "cuda"
        else "当前推理设备：**CPU通用模式**（首次导入新歌需1–2分钟分轨，之后同曲调参秒出；装有N卡可双击「可选_开启N卡GPU加速.bat」）"
    )

    with gr.Blocks(title="Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手") as demo:
        gr.Markdown(
            f"# Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手\n"
            f"基于`HTDemucs`四轨81维特征 + `MERT-v1-95M` + `UnifiedOnsetV11`（V1.2全能/GIGA专精）+ 虚拟打击音效听审`HitsoundCritic` + 感知侧板`FrontLayoutV11`（DPO对齐）。{device_badge}"
        )

        with gr.Row():
            with gr.Column(scale=5):
                file_in = gr.File(
                    label="1. 上传音频或Dynamix谱面压缩包（支持.mp3/.ogg/.wav/.flac/.zip）",
                    file_types=[".mp3", ".ogg", ".wav", ".flac", ".zip"],
                    type="filepath",
                )
                song_status = gr.Markdown("请先拖入一首音频文件。")

                with gr.Group():
                    gr.Markdown("#### 2. 节拍与小节试听对拍")
                    with gr.Row():
                        bpm_in = gr.Number(label="BPM", value=190.0, precision=2)
                        time_sig_in = gr.Dropdown(
                            label="拍号",
                            choices=list(TIME_SIG_BEATS.keys()),
                            value="4/4（常规四拍）",
                        )
                        offset_in = gr.Number(label="首拍偏移Offset（毫秒）", value=0.0, precision=1)
                    with gr.Row():
                        btn_half = gr.Button("BPM ×0.5（半速）", size="sm")
                        btn_double = gr.Button("BPM ×2（倍速）", size="sm")
                        btn_auto_off = gr.Button("一键自动对齐鼓点Offset", variant="secondary", size="sm")

                    with gr.Row():
                        start_bar_in = gr.Number(label="起始小节", value=16, precision=0)
                        end_bar_in = gr.Number(label="结束小节", value=24, precision=0)
                        metro_chk = gr.Checkbox(label="叠加节拍器提示音", value=True)
                    btn_preview_audio = gr.Button("试听选中区间音频（核对BPM与Offset）")
                    preview_audio_out = gr.Audio(label="选中区间试听播放器", type="filepath")

                with gr.Group():
                    gr.Markdown("#### 3. 定数、板型与核心玩法控制")
                    with gr.Row():
                        diff_in = gr.Slider(
                            label="目标定数（>=13.5自动启用GIGA 14–15专精模型）",
                            minimum=8.0, maximum=16.0, step=0.1, value=14.5,
                        )
                        style_in = gr.Dropdown(label="采音原型", choices=style_choices, value=style_choices[0])

                    with gr.Row():
                        side_mode_in = gr.Dropdown(
                            label="三面联动模式",
                            choices=["三面统一模型（V1.1.6 推荐）", "仅采Crash重音（纯键盘谱）", "关闭侧面（仅正面）"],
                            value="三面统一模型（V1.1.6 推荐）",
                        )
                        left_reg_in = gr.Dropdown(label="左侧板型", choices=["MIXER", "PAD", "MULTI", "NONE"], value="MIXER")
                        right_reg_in = gr.Dropdown(label="右侧板型", choices=["PAD", "MIXER", "MULTI", "NONE"], value="PAD")

                    with gr.Row():
                        max_fingers_in = gr.Dropdown(label="最大并发手指数", choices=[2, 3, 4], value=4)
                        max_chord_in = gr.Dropdown(label="正面最大多押", choices=[2, 3], value=3)
                        side_dens_in = gr.Slider(label="侧面密度倍率", minimum=0.5, maximum=1.5, step=0.1, value=1.0)

                    with gr.Row():
                        midi_chk = gr.Checkbox(label="启用MIDI旋律引导与1.5x三连音通道（推荐）", value=True)
                        chain_relief_chk = gr.Checkbox(label="启用高密尾杀「蓝起红滑」减负", value=True)
                        critic_chk = gr.Checkbox(label="启用虚拟打击音效听审（去鬼键/消错格重影）", value=True)

                    with gr.Accordion("进阶微调（阈值 / 双押 / 走位 / 四轨推子）", open=False):
                        with gr.Row():
                            th_in = gr.Slider(
                                label="手动正面阈值（0=按定数自动校准，推荐保持0）",
                                minimum=0.0, maximum=0.65, step=0.01, value=0.0,
                            )
                            chord_in = gr.Slider(label="双押倾向（负=偏交互，正=偏重拍双押）", minimum=-0.30, maximum=0.25, step=0.02, value=-0.05)
                            temp_in = gr.Slider(label="无轨走位灵动度", minimum=0.55, maximum=1.15, step=0.02, value=0.82)
                        with gr.Row():
                            g_drums = gr.Slider(label="鼓组 Drums", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                            g_bass = gr.Slider(label="贝斯 Bass", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                        with gr.Row():
                            g_vocals = gr.Slider(label="人声 Vocals", minimum=0.0, maximum=2.0, step=0.1, value=1.0)
                            g_other = gr.Slider(label="主旋律/Lead Other", minimum=0.0, maximum=2.0, step=0.1, value=1.0)

                with gr.Row():
                    btn_gen_full = gr.Button("生成整曲三面谱面", variant="primary")
                    btn_gen_range = gr.Button("仅生成选中区间草稿", variant="secondary")

            with gr.Column(scale=5):
                result_md = gr.Markdown("生成后的三面统计、Reb定数体检、渲染预览图与下载链接将显示在这里。")
                preview_img = gr.Image(label="DynaChartView 谱面渲染预览（选中区间，下→上阅读）", type="filepath", height=640)
                with gr.Row():
                    xml_out = gr.File(label="下载谱面文件（.xml，可导入DyNode精修）")
                    zip_out = gr.File(label="下载试玩压缩包（.zip，含原曲与配置）")

        gr.Markdown(
            "---\n"
            "**定位与致谢**：Dynaria定位为Dynamix/Dynamite三面AI辅助打底与研究工具（高难Lv.14–15表现最佳，建议导入DyNode二次精修）。"
            "特别鸣谢核心协助者**Xenokega**、**Jerry1031**与**Dynamite社区玩家与谱师**，以及开源组件`Demucs`、`MERT-v1-95M`、`Basic Pitch`、`DynaChartView`。\n\n"
            "**人工反馈与精修投稿（Human Feedback）**：遇到漏采/手感问题或愿分享「AI初稿.xml + 人工精修.xml」对照，欢迎发送至邮箱`2760833917@qq.com`或提交[GitHub Issue](https://github.com/PurpleDuck810/Dynaria/issues)。"
        )

        file_in.change(on_file_uploaded, inputs=[file_in, time_sig_in], outputs=[bpm_in, start_bar_in, song_status])
        btn_half.click(lambda b: round(float(b) * 0.5, 2) if b else 90.0, inputs=[bpm_in], outputs=[bpm_in])
        btn_double.click(lambda b: round(float(b) * 2.0, 2) if b else 180.0, inputs=[bpm_in], outputs=[bpm_in])
        btn_auto_off.click(auto_detect_offset_action, inputs=[file_in, bpm_in], outputs=[offset_in, song_status])
        btn_preview_audio.click(
            preview_bar_audio,
            inputs=[file_in, bpm_in, time_sig_in, offset_in, start_bar_in, end_bar_in, metro_chk],
            outputs=[preview_audio_out, song_status],
        )

        gen_inputs = [
            file_in, bpm_in, time_sig_in, offset_in, diff_in, style_in,
            th_in, chord_in, temp_in, max_fingers_in, max_chord_in,
            g_drums, g_bass, g_vocals, g_other,
            start_bar_in, end_bar_in, midi_chk, chain_relief_chk, critic_chk,
            side_mode_in, left_reg_in, right_reg_in, side_dens_in,
        ]
        btn_gen_full.click(
            generate_full_action,
            inputs=gen_inputs,
            outputs=[preview_img, xml_out, zip_out, result_md],
        )
        btn_gen_range.click(
            generate_range_action,
            inputs=gen_inputs,
            outputs=[preview_img, xml_out, zip_out, result_md],
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
