"""Dynaria 两阶段推理 API。输入本地音频，返回三面事件，导出由调用方决定。"""

from __future__ import annotations

import gc
import logging
import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, List, Optional

import librosa
import numpy as np
import torch
from transformers import AutoModel

from scripts.extract_mert import extract_mert_sequence, load_mix_from_stems
from scripts.generate import estimate_inference_offset_sec, write_cmap_xml
from scripts.generate_v04 import run_stage2_layout
from scripts.preprocess import STEMS, extract_4stems_v11_from_paths, separate_stems
from scripts.preprocess_v11 import extract_mert_overlap
from scripts.train_v11_layout import build_side_cond_for_skeleton
from src.decode_v11 import decode_v11_front_skeleton, run_stage1_unified_v11
from src.dynode import build_dynode_payload
from src.front_features import align_mert_to_grid, compute_macro_features
from src.hf_weights import ensure_dynaria_weight
from src.hitsound_critic import HitsoundCritic, apply_hitsound_critic_to_skeleton
from src.midi_side import (
    apply_midi_skeleton_refinement,
    build_midi_grid_context,
    build_vocal_aware_pitch_curve,
    extract_song_midi_bundle,
)
from src.model_v04_layout import FrontLayoutTransformer
from src.model_v07_side import parse_region_id
from src.model_v11_unified import UnifiedOnsetV11
from src.onset_refine import (
    apply_dynamic_stem_gains,
    apply_human_charting_polish,
    apply_physical_stem_gains,
    build_dynamic_gain_curve,
    cleanup_chain_sandwiches,
    compute_extreme_bpm_fold,
    compute_waveform_onset_curve,
    diversify_phrase_chords,
    enforce_two_finger_solvability,
    enhance_chain_mechanics_and_climax_relief,
    estimate_accurate_bpm,
    estimate_calibrated_nps,
    guard_hold_tail_clearance,
    polish_front_holds,
    refine_v05_skeleton,
    scale_face_events_bars,
)
from src.pattern_grammar import detect_buildup_bars, plan_inference_grammar_sequence
from src.side_decode import (
    apply_dual_mixer_front_relief,
    apply_front_side_handshake,
    apply_single_mixer_hand_relief,
    decode_crash_side_events,
    decode_v07_sides,
    shape_dual_mixer_choreography,
    shape_mixer_anti_afk_trajectories,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
Progress = Callable[[float, str], None]
Log = Callable[[str], None]
_logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class GenerationConfig:
    """小节坐标沿用 Dynaria 的零基全曲网格，区间左闭右开，偏移单位为秒。"""

    bpm: float = 0.0  # <= 0 自动估计
    offset_sec: Optional[float] = None
    start_bar: Optional[float] = None
    end_bar: Optional[float] = None
    difficulty: float = 14.5
    density: float = 0.0
    style: str = "AUTO"
    pattern: str = "DEFAULT"
    left_region: str = "PAD"
    right_region: str = "PAD"
    crash_only: bool = False
    side_density: float = 0.88
    max_chord: int = 3
    max_fingers: int = 4
    threshold: float = 0.0
    chord_bias: float = -0.15
    triple_bias: float = -0.08
    hold_boost: float = 1.12
    chain_scale: float = 1.0
    temperature: float = 0.82
    cfg_scale: float = 1.25
    enable_midi: bool = False
    allow_midi_fallback: bool = False
    enable_critic: bool = True
    enable_chain_relief: bool = True
    dynamic_weights: str = "none"
    gain_schedule: str = ""
    stem_gains: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    max_bars: Optional[int] = None
    auto_fold_extreme_bpm: bool = True

    @classmethod
    def from_dynode(
        cls, *, start_bar: Optional[float] = None, end_bar: Optional[float] = None,
        offset_ms: Optional[float] = None, **options,
    ) -> GenerationConfig:
        """从 DyNode 的 1 基小节和毫秒偏移构造标准配置，只在入口处换算。"""
        if offset_ms is not None:
            options["offset_sec"] = offset_ms / 1000.0
        return cls(
            start_bar=None if start_bar is None else start_bar - 1,
            end_bar=None if end_bar is None else end_bar - 1,
            **options,
        )

    def __post_init__(self):
        for bar in (self.start_bar, self.end_bar):
            if bar is not None and (not math.isfinite(bar) or bar < 0):
                raise ValueError("小节坐标必须为非负有限数")
        if self.end_bar is not None and self.end_bar <= (self.start_bar or 0):
            raise ValueError("结束小节必须大于起始小节")
        if not math.isfinite(self.bpm) or (self.offset_sec is not None and not math.isfinite(self.offset_sec)):
            raise ValueError("BPM 与 Offset 必须为有限数")
        if self.max_bars is not None and self.max_bars < 1:
            raise ValueError("max_bars 必须为正整数")
        if any(r not in ("PAD", "MULTI", "MIXER", "NONE") for r in (self.left_region, self.right_region)):
            raise ValueError("未知的侧板类型")
        if len(self.stem_gains) != 4:
            raise ValueError("需要 drums、bass、vocals、other 四个增益值")
        if self.custom_mix and (self.dynamic_weights != "none" or self.gain_schedule.strip()):
            raise ValueError("不能同时使用四轨重混和动态权重")

    @property
    def custom_mix(self) -> bool:
        return any(abs(g - 1.0) > 0.05 for g in self.stem_gains)

    @property
    def chord_limit(self) -> int:
        return 2 if self.difficulty < 11.0 else self.max_chord

    @property
    def finger_limit(self) -> int:
        return 2 if self.difficulty < 11.0 else max(self.chord_limit, self.max_fingers)


@dataclass
class InferenceModels:
    """可由调用方常驻复用的一套权重。显式传入时不再按定数切换模型。"""

    device: torch.device
    onset: UnifiedOnsetV11
    layout: FrontLayoutTransformer
    grid_div: int
    style_map: dict
    pattern_map: dict
    best_threshold: float
    grammar_enabled: bool
    side_aware: bool
    critic: Optional[HitsoundCritic] = None
    critic_delete_threshold: float = 0.80
    critic_snap_threshold: float = 0.72

    def with_onset(self, checkpoint: Path) -> InferenceModels:
        """切换阶段一权重，复用同一设备上的排键模型和听审模型。"""
        model, ck = _load_onset(checkpoint, self.device)
        return replace(
            self, onset=model, grid_div=int(ck["model_cfg"]["grid_div"]),
            style_map=ck.get("style_map", {"DEFAULT": 0}),
            best_threshold=float(ck.get("best_th_front", 0.50)),
        )


@dataclass(frozen=True)
class AudioCache:
    """同一首歌的四轨、MERT 和可选 MIDI 缓存位置。"""

    stem_dir: Path
    mert_path: Path
    midi_path: Optional[Path] = None

    @property
    def stems(self) -> dict[str, Path]:
        return {s: self.stem_dir / f"{s}.wav" for s in STEMS}

    @property
    def ready(self) -> bool:
        return self.mert_path.is_file() and all(p.is_file() for p in self.stems.values())


@dataclass
class GenerationResult:
    """生成结果保留 CMap 的全曲小节时间、左边缘位置和完整键宽。"""

    events: dict[str, list[dict]]
    bpm: float
    offset_sec: float
    feature_offset_sec: float
    config: GenerationConfig
    style: str
    threshold: float
    midi_counts: Optional[dict[str, int]]
    midi_error: Optional[str]
    triplet_beats: int
    critic_stats: Optional[dict]
    mixer_runs: int
    chain_stats: Optional[dict]
    handshake_stats: dict

    def to_dynode(self, title: str, *, bar_index_base: int = 1) -> dict:
        """返回与 --output-json 相同的结构，默认采用 DyNode 的 1 基小节。"""
        return build_dynode_payload(
            title=title, bpm=self.bpm, offset_sec=self.offset_sec,
            left_region=self.config.left_region, right_region=self.config.right_region,
            difficulty=self.config.difficulty, face_events=self.events, bar_index_base=bar_index_base,
            start_bar_0=self.config.start_bar, end_bar_0=self.config.end_bar,
        )

    def write_xml(self, path: Path, title: str) -> int:
        return write_cmap_xml(
            out_path=Path(path), title=title, bpm=self.bpm, time_offset=self.offset_sec,
            left_region=self.config.left_region, right_region=self.config.right_region, face_events=self.events,
        )


def _load_onset(path: Path, device: torch.device) -> tuple[UnifiedOnsetV11, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = UnifiedOnsetV11(**ck["model_cfg"]).to(device).eval()
    model.load_state_dict(ck["model_state"])
    return model, ck


def load_models(
    difficulty: float, *, device: Optional[torch.device] = None,
    unified_ckpt: Optional[Path] = None, layout_ckpt: Optional[Path] = None,
    critic_ckpt: Optional[Path] = None, enable_critic: bool = True, log: Log = _logger.info,
) -> InferenceModels:
    """加载一套通用或 GIGA 模型，也可传入本地可信权重路径。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if unified_ckpt is None:
        name = "v11_unified_giga1415.pt" if difficulty >= 13.5 else "v11_unified_best.pt"
        unified_ckpt = ensure_dynaria_weight(name, MODELS_DIR)
    log(f"[V1.1 权重路由] 阶段一={unified_ckpt.name}")
    uni_model, uni_ckpt = _load_onset(unified_ckpt, device)
    if layout_ckpt is None or not layout_ckpt.exists():
        layout_ckpt = ensure_dynaria_weight("v11_layout_best.pt", MODELS_DIR)
    lay_ckpt = torch.load(layout_ckpt, map_location="cpu", weights_only=False)

    lay_model = FrontLayoutTransformer(**lay_ckpt["model_cfg"]).to(device).eval()
    lay_model.load_state_dict(lay_ckpt["model_state"])

    critic_model = None
    critic_del_th, critic_snap_th = 0.80, 0.72
    if enable_critic:
        c_path = critic_ckpt
        if c_path is None or not c_path.exists():
            c_path = ensure_dynaria_weight("v11_hitsound_critic.pt", MODELS_DIR, required=False)
        if c_path.exists():
            c_ck = torch.load(c_path, map_location="cpu", weights_only=False)
            critic_model = HitsoundCritic(**c_ck["model_cfg"]).to(device).eval()
            critic_model.load_state_dict(c_ck["model_state"])
            critic_del_th = float(c_ck.get("default_delete_th", 0.80))
            critic_snap_th = float(c_ck.get("default_snap_th", 0.72))
            log(f"[虚拟打击音效听审] 已加载 {c_path.name} (去鬼阈值={critic_del_th:.2f} | 吸附阈值={critic_snap_th:.2f})")

    return InferenceModels(
        device=device, onset=uni_model, layout=lay_model, grid_div=int(uni_ckpt["model_cfg"]["grid_div"]),
        style_map=uni_ckpt.get("style_map", {"DEFAULT": 0}),
        pattern_map=lay_ckpt.get("pattern_map", {"DEFAULT": 0}),
        best_threshold=float(uni_ckpt.get("best_th_front", 0.50)),
        grammar_enabled=bool(lay_ckpt.get("grammar_enabled", False)),
        side_aware=bool(lay_ckpt.get("side_aware", False)),
        critic=critic_model, critic_delete_threshold=critic_del_th, critic_snap_threshold=critic_snap_th,
    )


def _report(progress: Optional[Progress], fraction: float, message: str) -> None:
    if progress is not None:
        progress(fraction, message)


def _extract_mert(audio_path: Path, target: Path, device: torch.device, mix=None) -> None:
    model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
    if mix is None:
        seq, duration = extract_mert_overlap(audio_path, model, device)
    else:
        seq = extract_mert_sequence(model, mix, device)
        duration = float(librosa.get_duration(path=str(audio_path)))
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, mert=seq, duration_sec=np.float32(duration),
                        fps=np.float32(len(seq) / max(duration, 1e-4)))


def prepare_audio(
    audio_path: Path, cache: AudioCache, *, device: Optional[torch.device] = None,
    progress: Optional[Progress] = None,
) -> None:
    """仅在缺失时提取分轨和 MERT。调用方负责为不同音频使用独立缓存。"""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not all(p.is_file() for p in cache.stems.values()):
        _report(progress, 0.15, "正在执行 HTDemucs 四轨分离…")
        from demucs.api import Separator
        sep = Separator(model="htdemucs", device=str(device), progress=False)
        separate_stems(audio_path, cache.stem_dir, sep)
        del sep
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not cache.mert_path.is_file():
        _report(progress, 0.55, "正在提取 MERT 音乐语义表征…")
        _extract_mert(audio_path, cache.mert_path, device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _align_offset(stems: dict[str, Path], bpm: float, offset: Optional[float]) -> tuple[float, float]:
    detected = estimate_inference_offset_sec(stems, bpm)
    if offset is None:
        return detected, detected
    # 仅校准特征相位，导出仍使用调用方指定的首拍。
    beat_sec = 60.0 / bpm
    delta = ((detected - offset + 0.5 * beat_sec) % beat_sec) - 0.5 * beat_sec
    return offset, offset + delta if abs(delta) <= 0.038 else offset


def generate_chart(
    audio_path: Path, config: GenerationConfig, *, models: Optional[InferenceModels] = None,
    cache: Optional[AudioCache] = None, progress: Optional[Progress] = None, log: Log = _logger.info,
) -> GenerationResult:
    """从单个音频文件生成整曲或选段。可复用模型与音频缓存，不要求 Gradio 和输出文件。"""
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    if models is None:
        models = load_models(config.difficulty, enable_critic=config.enable_critic, log=log)
    bpm = config.bpm
    if bpm <= 0:
        bpm = estimate_accurate_bpm(str(audio_path))
        log(f"[高精度自动检测] BPM = {bpm:.2f}")

    # V1.2.1 极端 BPM 推理保护层（仅拦截 >280 或 <70 的极端 BPM；常规 70~280 完全原样透传）
    export_bpm = float(bpm)
    infer_bpm, bpm_export_scale = (compute_extreme_bpm_fold(export_bpm) if config.auto_fold_extreme_bpm else (export_bpm, 1.0))
    infer_cfg = config
    if abs(bpm_export_scale - 1.0) > 1e-6:
        op_txt = f"÷{int(round(bpm_export_scale))}" if bpm_export_scale > 1.0 else f"×{int(round(1.0 / bpm_export_scale))}"
        log(
            f"[极端BPM推理保护] 输入 BPM={export_bpm:.2f} 超出常规区 -> 按 {op_txt} 折算至 {infer_bpm:.2f} BPM 推理，"
            f"导出时无损还原至 {export_bpm:.2f} BPM"
        )
        infer_cfg = replace(
            config,
            start_bar=(None if config.start_bar is None else config.start_bar / bpm_export_scale),
            end_bar=(None if config.end_bar is None else config.end_bar / bpm_export_scale),
            max_bars=(None if config.max_bars is None else max(1, int(math.ceil(config.max_bars / bpm_export_scale)))),
        )

    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        if cache is None:
            cache = AudioCache(temp / "stems", temp / "mert.npz")
        prepare_audio(audio_path, cache, device=models.device, progress=progress)
        result = _generate(audio_path, infer_cfg, models, cache, infer_bpm, temp, progress, log)
    if abs(bpm_export_scale - 1.0) > 1e-6:
        result = replace(
            result,
            events=scale_face_events_bars(result.events, bpm_export_scale),
            bpm=export_bpm,
            config=config,
        )
    _report(progress, 1.0, "生成完成")
    return result


def _generate(
    audio_path: Path, config: GenerationConfig, models: InferenceModels, cache: AudioCache,
    bpm: float, temp: Path, progress: Optional[Progress], log: Log,
) -> GenerationResult:
    device, grid_div = models.device, models.grid_div
    stem_paths = cache.stems
    duration = float(librosa.get_duration(path=str(audio_path)))
    sec_per_bar = 240.0 / bpm
    _report(progress, 0.64, "正在对齐首拍 Offset…")
    offset_sec, feat_offset_sec = _align_offset(stem_paths, bpm, config.offset_sec)
    log(f"[V1.1 相位对齐] BPM={bpm:.2f} | XML Offset={offset_sec*1000:+.1f}ms | "
        f"Demucs特征对齐={feat_offset_sec*1000:+.1f}ms (Δ={(feat_offset_sec-offset_sec)*1000:+.1f}ms)")
    _report(progress, 0.70, "正在提取 V1.1 四轨81维声学特征与乐句宏特征…")
    max_bar = max(1, int(np.ceil((duration - feat_offset_sec) / sec_per_bar)))
    if config.max_bars is not None:
        max_bar = min(max_bar, config.max_bars)
    num_steps = max_bar * grid_div
    grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + feat_offset_sec
    grid_times = np.clip(grid_times, 0.0, max(0.0, duration - 0.02))

    stem_feats_raw = extract_4stems_v11_from_paths(stem_paths, grid_times)  # [T, 4, 81]
    use_dynamic = (config.dynamic_weights != "none") or bool(config.gain_schedule.strip())
    if use_dynamic:
        gain_curve, _ = build_dynamic_gain_curve(
            stem_feats_raw[:, :, :78], grid_div=grid_div, base_gains=[1.0, 1.0, 1.0, 1.0],
            mode=config.dynamic_weights, schedule_spec=config.gain_schedule,
        )
        stem_feats = apply_dynamic_stem_gains(stem_feats_raw[:, :, :78], gain_curve)
        stem_feats = np.concatenate([stem_feats, stem_feats_raw[:, :, 78:81]], axis=-1)
    elif config.custom_mix:
        _report(progress, 0.74, "正在按四轨推子重混声部并刷新 MERT 特征…")
        sf78 = apply_physical_stem_gains(stem_feats_raw[:, :, :78], list(config.stem_gains))
        stem_feats = np.concatenate([sf78, stem_feats_raw[:, :, 78:81]], axis=-1)
    else:
        stem_feats = stem_feats_raw
    gains = list(config.stem_gains) if config.custom_mix else [1.0] * 4
    stem_mix_wav = load_mix_from_stems(cache.stem_dir, stem_gains=gains)
    mert_path = cache.mert_path
    if config.custom_mix:
        mert_path = temp / "mert_custom.npz"
        _extract_mert(audio_path, mert_path, device, stem_mix_wav)
    mert_feats = align_mert_to_grid(mert_path, grid_times)
    macro_feats = compute_macro_features(stem_feats, grid_div=grid_div, macro_dim=28, stem_focus=None)
    onset_curve = compute_waveform_onset_curve(stem_mix_wav, sr=24000)

    midi_ctx = midi_counts = midi_error = None
    if config.enable_midi:
        _report(progress, 0.78, "正在提取 ONNX Basic Pitch MIDI 音高与三连音校验…")
        try:
            bundle = extract_song_midi_bundle(stem_paths, cache_npz_path=cache.midi_path, bpm=bpm)
            midi_ctx = build_midi_grid_context(
                bundle, num_steps=num_steps, bpm=bpm, offset_sec=feat_offset_sec, grid_div=grid_div,
            )
        except Exception as exc:
            if not config.allow_midi_fallback:
                raise
            midi_error = str(exc)
        if midi_ctx is not None:
            midi_counts = {k: int(midi_ctx.get(k + "_count", 0)) for k in ("other", "bass", "vocals")}
            midi_counts["triplet_bars"] = len(midi_ctx.get("triplet_bars", []))
            log(f"[MIDI 侧] Other={midi_counts['other']} | Bass={midi_counts['bass']} | "
                f"Vocals={midi_counts['vocals']} | 真三连音小节={midi_counts['triplet_bars']}")

    style = config.style
    if style == "AUTO":
        mixer = "MIXER" in (config.left_region, config.right_region)
        style = "ARCH_BASS_MIXER" if mixer and "ARCH_BASS_MIXER" in models.style_map else "DEFAULT"
    style_id = models.style_map.get(style, 0)
    pattern_id = models.pattern_map.get(config.pattern, 0)
    _report(progress, 0.83, "阶段一：运行三面联合推理…")
    preds, pure_trip_step_mask, patched_beats, target_frame_nps, diff_norm = _predict_onsets(
        config, models, style_id, bpm, feat_offset_sec, duration, stem_paths, cache.mert_path,
        stem_feats_raw, stem_feats, mert_feats, macro_feats, midi_ctx, log,
    )
    two_finger_mode = config.finger_limit <= 2
    skeleton, buildup_bars, th_f, active_dur, cr_stats = _decode_front(
        config, models, preds, stem_feats_raw, stem_feats, macro_feats, midi_ctx, onset_curve,
        bpm, feat_offset_sec, pure_trip_step_mask,
        target_frame_nps, progress, log,
    )

    _report(progress, 0.88, "正在解码左右侧板并生成防放置动态滑轨…")
    midi_pc = build_vocal_aware_pitch_curve(midi_ctx, stem_feats_raw)
    left_events, right_events, mix_shaped = _decode_sides(
        config, preds, skeleton, stem_paths, stem_feats_raw, grid_div, bpm, feat_offset_sec,
        midi_pc, active_dur, log,
    )

    _report(progress, 0.92, "阶段二：运行感知侧板无轨排键与红键顺滑优化…")
    # 3. 阶段二感知侧板无轨排键：把精确左右侧板占手条件 side_cond 喂给 FrontLayoutV11！
    side_cond = build_side_cond_for_skeleton(
        skeleton, left_events, right_events, config.left_region, config.right_region, bpm, feat_offset_sec
    )
    is_grammar = models.grammar_enabled
    pattern_seq = plan_inference_grammar_sequence(
        skeleton, buildup_bars=buildup_bars, difficulty=config.difficulty, bpm=bpm,
        explicit_pattern_id=(pattern_id if config.pattern != "DEFAULT" else 0),
    ) if is_grammar else None

    front_events = run_stage2_layout(
        models.layout, skeleton, stem_feats[:, :, :78], grid_div, diff_norm, device,
        temperature=config.temperature, two_finger_mode=two_finger_mode,
        pattern_id=pattern_id,
        midi_pitch_curve=midi_pc,
        pattern_seq=pattern_seq,
        side_cond=side_cond,
    )
    ch_stats = None
    if config.enable_chain_relief:
        # 释放正面 CHAIN「无需点击、按住即触发」特性 + 高密尾杀/单手占手期 Tap->蓝起红滑减负
        side_mix_bars = (
            ([float(e["time"]) for e in left_events] if config.left_region == "MIXER" else [])
            + ([float(e["time"]) for e in right_events] if config.right_region == "MIXER" else [])
        )
        front_events, ch_stats = enhance_chain_mechanics_and_climax_relief(
            front_events, bpm=bpm, stem_feats_raw=stem_feats_raw, grid_div=grid_div,
            difficulty=config.difficulty, side_busy_bars=side_mix_bars,
        )
        if ch_stats["climax_runs_converted"] > 0 or ch_stats["front_afk_chains_expanded"] > 0:
            log(
                f"[正面 CHAIN 机制优化] 尾杀/高密蓝起红滑={ch_stats['climax_runs_converted']}段"
                f"(转红{ch_stats['climax_taps_to_chains']}颗) | 起点顺滑衔接={ch_stats['tap_hold_chain_linked']} | "
                f"反放置展开={ch_stats['front_afk_chains_expanded']}"
            )
    front_events, _ = cleanup_chain_sandwiches(front_events, bpm, min_chain_run=3)
    if config.left_region == "MIXER" and config.right_region == "MIXER":
        front_events, dm_relief = apply_dual_mixer_front_relief(
            front_events, left_events, right_events,
            front_type_probs=preds["front_type"], grid_div=grid_div, bpm=bpm,
        )
        if any(dm_relief.values()):
            log(
                f"[双MIXER双手协同终审] 齐扫窗={dm_relief['dual_sweep_windows']}段 | "
                f"释放正面冲突={dm_relief['front_notes_relieved']}颗 | "
                f"剪除孤立突袭/锁手滑键={dm_relief['isolated_sim_pruned'] + dm_relief['mixer_handlock_pruned']}颗 | "
                f"正面领地避让={dm_relief['front_territory_clamped']}颗"
            )
    elif (config.left_region == "MIXER") ^ (config.right_region == "MIXER"):
        front_events, sm_relief = apply_single_mixer_hand_relief(
            front_events, left_events, right_events,
            left_region=config.left_region, right_region=config.right_region, bpm=bpm,
        )
        if any(sm_relief.values()):
            log(
                f"[单侧MIXER单手减压] 锁手滑键剪除={sm_relief['mixer_handlock_pruned']} | "
                f"双押释压={sm_relief['front_chord_relieved']} | "
                f"空手领地避让={sm_relief['front_territory_clamped']} | "
                f"超负荷蓝流转红滑={sm_relief['single_hand_streams_slid']}段"
            )
    front_events, hs_stats = apply_front_side_handshake(
        front_events, left_events, right_events,
        front_type_probs=preds["front_type"], grid_div=grid_div,
    )
    front_events, craft_stats = apply_human_charting_polish(
        front_events, left_events, right_events,
        stem_feats_raw=stem_feats_raw, mert_feats=mert_feats, grid_div=grid_div,
        left_region=config.left_region, right_region=config.right_region,
    )
    if any(craft_stats.values()):
        log(
            f"[人工手法精修] 跨段主题复现={craft_stats['global_motif_echoes']}段 | "
            f"相邻镜像={craft_stats['mirrored_phrases']}段({craft_stats['mirrored_notes']}颗) | "
            f"正侧双押宽键={craft_stats['accent_wide_side']} | 强拍大小键={craft_stats['accent_wide_downbeat']} | "
            f"尾奏收束清理={craft_stats['ending_strays_pruned']}"
        )
    front_events, hold_polish_stats = polish_front_holds(front_events, bpm=bpm)
    if any(hold_polish_stats.values()):
        log(
            f"[正面 HOLD 人类化精修] 双黄条镜像={hold_polish_stats['double_holds_symmetrized']} | "
            f"过载陪打释放={hold_polish_stats['overloaded_holds_relieved']} | "
            f"陪打纵连破除={hold_polish_stats['hold_accomp_jacks_broken']} | "
            f"连环长押节制={hold_polish_stats['relay_holds_broken']}"
        )
    front_events, hold_guard_stats = guard_hold_tail_clearance(front_events, bpm=bpm)
    if hold_guard_stats.get("hold_body_overlaps_fixed", 0) > 0:
        log(f"[黄条体防碰撞终审] 自动修正黄条体碰撞={hold_guard_stats['hold_body_overlaps_fixed']}处")

    return GenerationResult(
        events={"front": front_events, "left": left_events, "right": right_events},
        bpm=bpm, offset_sec=offset_sec, feature_offset_sec=feat_offset_sec,
        config=config, style=style,
        threshold=th_f, midi_counts=midi_counts, midi_error=midi_error, triplet_beats=patched_beats,
        critic_stats=cr_stats, mixer_runs=mix_shaped, chain_stats=ch_stats, handshake_stats=hs_stats,
    )


def _predict_onsets(
    config, models, style_id, bpm, feat_offset_sec, duration, stem_paths, mert_path,
    stem_feats_raw, stem_feats, mert_feats, macro_feats, midi_ctx, log,
):
    grid_div, device = models.grid_div, models.device
    num_steps = len(stem_feats)
    max_bar = num_steps // grid_div
    sec_per_bar = 240.0 / bpm
    # 准备虚拟 1.5x BPM 三连音双通道（当 MIDI 检出真三连音小节时）
    virtual_trip_pack = None
    if midi_ctx is not None and len(midi_ctx.get("triplet_bars", [])) >= 2:
        raw_tbars = sorted(int(b) for b in midi_ctx["triplet_bars"])
        d_rms_bar = np.array([float(stem_feats_raw[b * grid_div : min(num_steps, (b + 1) * grid_div), 0, 65].mean()) for b in range(max_bar)])
        o_rms_bar = np.array([float(stem_feats_raw[b * grid_div : min(num_steps, (b + 1) * grid_div), 3, 65].mean()) for b in range(max_bar)])
        d_p90 = max(float(np.percentile(d_rms_bar, 90)), 1e-4)
        pure_tbars = [b for b in raw_tbars if 0 <= b < max_bar and not (d_rms_bar[b] >= 0.62 * d_p90 and d_rms_bar[b] > 0.70 * o_rms_bar[b])]
        # V1.2.4 三连音乐句断档补桥：若前后小节均为三连音，但中间 1~3 小节因 Bells/背景音混叠漏检，
        # 检测中间小节 other 瞬态在 1/12 格点能量是否优于 1/16 格点，若是则无缝桥接纳入 1.5x 通道
        if len(pure_tbars) >= 2:
            bridged = set(pure_tbars)
            o_ons_all = stem_feats_raw[:, 3, 64].astype(np.float32)
            for idx_b in range(len(pure_tbars) - 1):
                b_l, b_r = pure_tbars[idx_b], pure_tbars[idx_b + 1]
                if 1 < (b_r - b_l) <= 4:
                    for bm in range(b_l + 1, b_r):
                        if d_rms_bar[bm] >= 0.68 * d_p90 and d_rms_bar[bm] > 0.78 * o_rms_bar[bm]:
                            continue
                        st_m = bm * grid_div
                        ed_m = min(num_steps, st_m + grid_div)
                        if ed_m - st_m < grid_div:
                            continue
                        seg_o = o_ons_all[st_m:ed_m]
                        e12 = float(seg_o[[k for k in range(0, grid_div, 4) if k % 12 != 0]].mean())
                        e16 = float(seg_o[[k for k in range(0, grid_div, 3) if k % 12 != 0]].mean())
                        if e12 >= e16 * 0.90:
                            bridged.add(bm)
            pure_tbars = sorted(bridged)
        if len(pure_tbars) >= 2:
            v_sec_per_bar = sec_per_bar * (2.0 / 3.0)
            v_b1 = min(int(np.ceil(max_bar * 1.5)), int(np.ceil((pure_tbars[-1] + 1) * 1.5)) + 6)
            v_nsteps = max(grid_div, v_b1 * grid_div)
            v_times = np.clip((np.arange(v_nsteps, dtype=np.float32) / float(grid_div)) * v_sec_per_bar + feat_offset_sec, 0.0, max(0.0, duration - 0.02))
            v_stems = extract_4stems_v11_from_paths(stem_paths, v_times)
            v_mert = align_mert_to_grid(mert_path, v_times)
            v_macro = compute_macro_features(v_stems, grid_div=grid_div, macro_dim=28)
            v_macro[:, 0] = np.clip(v_times / max(duration, 1.0), 0.0, 1.0).astype(np.float32)
            virtual_trip_pack = {"pure_tbars": pure_tbars, "v_stems": v_stems, "v_mert": v_mert, "v_macro": v_macro}

    # 计算 5 维标量条件（严格对齐训练口径）
    diff_norm = min(max(config.difficulty / 15.0, 0.1), 1.3)
    est_nps = config.density if config.density > 0 else estimate_calibrated_nps(config.difficulty)
    chord_expand = float(np.clip(1.03 + max(0.0, config.difficulty - 10.0) * 0.03, 1.03, 1.20))
    target_frame_nps = est_nps / chord_expand
    front_dens_norm = min(target_frame_nps / 12.0, 1.5)
    base_side_nps = np.clip((config.difficulty - 5.0) * 0.30, 0.4, 3.6) * float(config.side_density)
    side_dens_norm = min(float(base_side_nps) / 6.0, 1.5)
    log_bpm_norm = float(np.clip(math.log(max(bpm, 60.0) / 160.0), -1.2, 1.2))
    max_fingers_norm = (min(4, max(2, config.finger_limit)) - 2.0) / 2.0
    scalars_5 = [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm, max_fingers_norm]

    l_reg = parse_region_id(config.left_region)
    r_reg = parse_region_id(config.right_region)

    preds = run_stage1_unified_v11(
        models.onset, stem_feats, mert_feats, macro_feats, grid_div,
        scalars_5, l_reg, r_reg, style_id, device,
        cfg_scale=config.cfg_scale,
    )

    # 虚拟 1.5x BPM 三连音通道（由 MIDI + MeterHead 联合单拍级门控）
    pure_trip_step_mask = None
    patched_beats = 0
    if virtual_trip_pack is not None:
        v_scal = list(scalars_5)
        v_scal[3] = float(np.clip(math.log(max(bpm * 1.5, 60.0) / 160.0), -1.2, 1.2))
        v_preds = run_stage1_unified_v11(
            models.onset, virtual_trip_pack["v_stems"], virtual_trip_pack["v_mert"], virtual_trip_pack["v_macro"],
            grid_div, v_scal, l_reg, r_reg, style_id, device, cfg_scale=config.cfg_scale, triplet_prior_corr=0.0,
        )
        v_ft = v_preds["front_type"]
        v_fh = v_preds["front_hold"]
        v_fc = v_preds["front_chord"]
        v_len = v_ft.shape[0]
        o_midi_set_v = set(midi_ctx.get("other_onset_steps", ())) if midi_ctx is not None else set()
        pure_trip_step_mask = np.zeros(num_steps, dtype=bool)
        for tb in virtual_trip_pack["pure_tbars"]:
            s0 = tb * grid_div
            s1 = min(num_steps, (tb + 1) * grid_div)
            if s1 - s0 < grid_div:
                continue
            # 拍级（12格）门控：只要 MeterHead 不强烈判纯直拍（P_ternary >= 0.25）即精准切换三连音
            for q in range(4):
                qs = s0 + q * 12
                qe = qs + 12
                # 拍级（12格）门控：仅在主通道 MeterHead 极强烈判直拍（<0.10）且正面已排满 4 颗直拍时跳过，其余精准接管 1/12 三连音
                if float(preds["meter_prob"][qs:qe, 1].mean()) < 0.10 and float(preds["front_type"][qs:qe, 1:].sum()) > 2.4:
                    continue
                pure_trip_step_mask[qs:qe] = True
                preds["front_type"][qs:qe] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                for k3 in range(3):
                    k12 = q * 3 + k3
                    st_orig = s0 + k12 * 4
                    st_v = (tb * 12 + k12) * 6
                    if 0 <= st_v < v_len:
                        lo_v, hi_v = max(0, st_v - 1), min(v_len, st_v + 2)
                        best_i = lo_v + int(np.argmax(1.0 - v_ft[lo_v:hi_v, 0]))
                        tp_sel = v_ft[best_i].copy()
                        p_sel = 1.0 - float(tp_sel[0])
                        # 若 MIDI other 轨独立印证该 1/12 拍点有真实羽管键琴/旋律起音，即使被 Bells 长音部分掩蔽也放宽至 0.12 抬升
                        has_midi_12 = any((st_orig + d) in o_midi_set_v for d in (-1, 0, 1))
                        floor_p = 0.12 if has_midi_12 else 0.24
                        if config.difficulty >= 13.5 and floor_p <= p_sel < 0.44:
                            scale_up = 0.44 / max(p_sel, 1e-4)
                            tp_sel[1:] *= scale_up
                            tp_sel[0] = max(0.0, 1.0 - float(tp_sel[1:].sum()))
                            tp_sel /= max(float(tp_sel.sum()), 1e-6)
                        preds["front_type"][st_orig] = tp_sel
                        preds["front_hold"][st_orig] = v_fh[best_i]
                        preds["front_chord"][st_orig] = v_fc[best_i]
                patched_beats += 1
        log(f"[虚拟1.5x三连音通道] 拍级联合门控接管 {patched_beats} 拍")

    return preds, pure_trip_step_mask, patched_beats, target_frame_nps, diff_norm


def _decode_front(
    config, models, preds, stem_feats_raw, stem_feats, macro_feats, midi_ctx, onset_curve,
    bpm, feat_offset_sec, pure_trip_step_mask,
    target_frame_nps, progress, log,
):
    grid_div, device = models.grid_div, models.device
    sec_per_bar = 240.0 / bpm
    num_steps = len(stem_feats)
    # 1. 全定数自适应正面阈值（用户未手动传 --threshold 时，用 10 步二分搜索对齐目标出键帧密）
    p_any_cal = 1.0 - preds["front_type"][:, 0]
    rms_all = stem_feats_raw[:len(p_any_cal), :, 65].mean(axis=1)
    rms_p90 = max(float(np.percentile(rms_all, 90)), 1e-4)
    active_dur = max(4.0, (int((rms_all >= 0.12 * rms_p90).sum()) / float(grid_div)) * sec_per_bar)

    if config.threshold > 0:
        th_f = float(config.threshold)
    elif config.difficulty >= 14.2:
        # GIGA 14.2+ 保持高召回采音（避免被均值 NPS 表过度掐断 210+ BPM 高能 Drop 旋律）
        th_f = round(max(0.32, models.best_threshold - 0.14), 3)
        log(f"[GIGA 正面阈值] Lv.{config.difficulty:g} -> 阈值={th_f:.3f}")
    else:
        is_pk = np.zeros_like(p_any_cal, dtype=bool)
        if len(p_any_cal) >= 3:
            is_pk[1:-1] = (p_any_cal[1:-1] >= p_any_cal[:-2] - 1e-6) & (p_any_cal[1:-1] >= p_any_cal[2:] - 1e-6)
        goal_frames = target_frame_nps * active_dur * 1.06
        pk_vals = p_any_cal[is_pk]
        lo_t, hi_t = 0.34, 0.76
        for _ in range(10):
            mid = 0.5 * (lo_t + hi_t)
            if int((pk_vals >= mid).sum()) > goal_frames:
                lo_t = mid
            else:
                hi_t = mid
        th_f = round(0.5 * (lo_t + hi_t), 3)
        log(f"[自适应正面阈值] Lv.{config.difficulty:g} 目标帧密={target_frame_nps:.2f}/s (有声={active_dur:.1f}s) -> 阈值={th_f:.3f}")

    eff_chain_scale = config.chain_scale if config.chain_scale != 1.0 else (0.58 if config.difficulty < 13.5 else 0.78)

    # 1. 解码正面骨架（全程与 Demucs 同源 feat_offset_sec 对齐，导出 XML 时用 offset_sec）
    # 折衷防误采策略：仅对「模型已过线 + p_union>=0.45 + MIDI 旋律印证」的连奏 Lead 拍点免于振幅弱门控误杀；
    # 对奇 1/16 临界 Lead（0.24 <= p_front < th_f），须满足四重严苛锁（p_union>=0.36 + MIDI + nov2>=0.50 + mixOn>=0.85）才补回
    front_type_use = preds["front_type"].copy()
    # 正侧概率夹缝兜底（Union-Onset 保护）：防止 1/8 强拍在正/侧分流时两头均差一点过线而导致整小节发空
    rescued_crack = 0
    if config.left_region != "NONE" or config.right_region != "NONE":
        p_fr_c = 1.0 - front_type_use[:, 0]
        p_un_c = preds["union_onset"]
        p_l_c = 1.0 - preds["left_type"][:, 0]
        p_r_c = 1.0 - preds["right_type"][:, 0]
        u_gate = max(0.54, th_f + 0.16)
        f_floor = max(0.24, th_f - 0.10)
        for t in range(0, num_steps, 6):
            if p_fr_c[t] >= th_f or p_fr_c[t] < f_floor:
                continue
            if float(p_un_c[t]) < u_gate:
                continue
            lo_s, hi_s = max(0, t - 1), min(num_steps, t + 2)
            if float(p_l_c[lo_s:hi_s].max()) >= 0.45 or float(p_r_c[lo_s:hi_s].max()) >= 0.45:
                continue
            target_p = min(0.88, th_f + 0.025)
            sub = front_type_use[t, 1:4].copy()
            ss = float(sub.sum())
            if ss <= 1e-6:
                sub = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                ss = 1.0
            front_type_use[t, 0] = 1.0 - target_p
            front_type_use[t, 1:4] = sub * (target_p / ss)
            rescued_crack += 1
        if rescued_crack > 0:
            log(f"[正侧夹缝并集兜底] 抢救两头落空 1/8 强拍 {rescued_crack} 拍")

    rescued_odd16 = 0
    if config.difficulty >= 13.5 and midi_ctx is not None:
        o_midi_set = set(midi_ctx["other_onset_steps"])
        p_fr_raw = 1.0 - front_type_use[:, 0]
        p_un_raw = preds["union_onset"]
        nov2_arr = macro_feats[:, 19]
        ot_on_arr = stem_feats_raw[:, 3, 64]
        for t in range(3, num_steps - 3, 6):
            # 仅奇 1/16 (step % 6 == 3)
            if p_fr_raw[t] >= th_f or p_fr_raw[t] < max(0.24, th_f - 0.08):
                continue
            if float(p_un_raw[t]) < max(0.36, th_f + 0.03):
                continue
            if float(nov2_arr[t]) < 0.50 or float(ot_on_arr[t]) < 0.40:
                continue
            if not any((t + d) in o_midi_set for d in (-1, 0, 1)):
                continue
            # 局部极大值且不与紧邻格冲突
            if p_fr_raw[t] < max(p_fr_raw[t - 1], p_fr_raw[t + 1]) - 1e-5:
                continue
            target_p = min(0.90, th_f + 0.03)
            sub = front_type_use[t, 1:4].copy()
            sub[2] *= 0.4
            ss = float(sub.sum())
            if ss <= 1e-6:
                sub = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                ss = 1.0
            front_type_use[t, 0] = 1.0 - target_p
            front_type_use[t, 1:4] = sub * (target_p / ss)
            rescued_odd16 += 1
        if rescued_odd16 > 0:
            log(f"[四重锁奇1/16 Lead补回] 仅严格四证合一补回 {rescued_odd16} 拍")

    skeleton = decode_v11_front_skeleton(
        front_type_use, preds["front_twh"], preds["front_hold"], preds["front_chord"],
        bpm, feat_offset_sec, grid_div,
        threshold=th_f, chord_bias=config.chord_bias, triple_bias=config.triple_bias,
        hold_boost=config.hold_boost, chain_scale=eff_chain_scale,
        max_chord=config.chord_limit,
        front_mid32=(preds["front_mid32"] if models.onset.enable_mid32_head else None),
        start_bar_filter=config.start_bar, end_bar_filter=config.end_bar,
    )
    midi_protected_steps: set[int] = set()
    if midi_ctx is not None:
        skeleton, _ = apply_midi_skeleton_refinement(
            skeleton, front_type_use, stem_feats_raw, midi_ctx, bpm, feat_offset_sec,
            grid_div=grid_div, recover_triplets=False,
            start_bar_filter=config.start_bar, end_bar_filter=config.end_bar,
        )
        if pure_trip_step_mask is not None:
            trip_idx = np.where(pure_trip_step_mask & ((np.arange(num_steps) % 4) == 0))[0]
            midi_protected_steps |= {int(x) for x in trip_idx}
        # 保护「模型已过线 + p_union>=0.45 + 真实音高切换(nov2>=0.30) + MIDI 旋律印证」的连奏 Lead 音符，
        # 既防止纯振幅弱门控误杀连奏 Lead，又过滤掉无音高变化的混响尾音（防误采）
        o_midi_set = set(midi_ctx["other_onset_steps"])
        v_midi_set = set(midi_ctx.get("vocals_onset_steps", set()))
        p_un_raw = preds["union_onset"]
        nov2_arr = macro_feats[:, 19]
        v_share_arr = stem_feats_raw[:, 2, 78] if stem_feats_raw.shape[-1] >= 79 else np.zeros(num_steps, dtype=np.float32)
        for ev in skeleton:
            st = int(ev["step"])
            if 0 <= st < num_steps and float(p_un_raw[st]) >= 0.45:
                is_other_lead = float(nov2_arr[st]) >= 0.30 and any((st + d) in o_midi_set for d in (-1, 0, 1))
                is_vocal_syll = float(v_share_arr[st]) >= 0.22 and any((st + d) in v_midi_set for d in (-1, 0, 1))
                if is_other_lead or is_vocal_syll:
                    midi_protected_steps.add(st)

    skeleton, _ = refine_v05_skeleton(
        skeleton, front_type_use, stem_feats[:, :, :78], bpm, feat_offset_sec, grid_div,
        onset_curve=onset_curve, interp_chain=(config.difficulty >= 13.5),
        midi_protected_steps=(midi_protected_steps if midi_protected_steps else None),
        start_bar_filter=config.start_bar, end_bar_filter=config.end_bar,
    )
    buildup_bars = detect_buildup_bars(stem_feats_raw, grid_div=grid_div)
    skeleton, _ = diversify_phrase_chords(skeleton, bpm, feat_offset_sec, buildup_bars=buildup_bars)
    cr_stats = None
    if config.enable_critic and models.critic is not None:
        _report(progress, 0.86, "虚拟打击音效听审：正在双证自检去鬼键、错格吸附与显眼补漏…")
        skeleton, cr_stats = apply_hitsound_critic_to_skeleton(
            skeleton,
            models.critic,
            stem_feats_raw,
            front_type_use,
            bpm=bpm,
            offset_sec=feat_offset_sec,
            difficulty=config.difficulty,
            grid_div=grid_div,
            device=device,
            delete_th=max(models.critic_delete_threshold, 0.84),
            snap_th=max(models.critic_snap_threshold, 0.78),
            miss_th=0.86,
            stage1_th=th_f,
            midi_protected_steps=(midi_protected_steps if midi_protected_steps else None),
            skip_miss_mask=pure_trip_step_mask,
            start_bar_filter=config.start_bar,
            end_bar_filter=config.end_bar,
        )
        log(
            f"[虚拟打击音效听审] 审校={int(cr_stats['evaluated_beats'])}拍 | 剪除鬼键={int(cr_stats['deleted_ghosts'])} | "
            f"错格吸附(左-1/右+1)={int(cr_stats['snapped_left'])}/{int(cr_stats['snapped_right'])} | "
            f"双证补漏={int(cr_stats['rescued_misses'])} | 平均对齐度={cr_stats['mean_keep_prob']*100:.1f}%"
        )
    skeleton, _ = enforce_two_finger_solvability(
        skeleton,
        bpm,
        feat_offset_sec,
        max_fingers=config.finger_limit,
        max_front_fingers_during_hold=(2 if config.difficulty < 14.0 else 3),
    )

    return skeleton, buildup_bars, th_f, active_dur, cr_stats


def _calibrate_side_th(
    prob_list: List[np.ndarray], goal_cnt: float, is_mixer_side: bool, lo_b: float, hi_b: float
) -> float:
    vals_all = []
    for pa in prob_list:
        if is_mixer_side:
            vals_all.append(pa[::3])
        else:
            pk = np.zeros_like(pa, dtype=bool)
            if len(pa) >= 3:
                pk[1:-1] = (pa[1:-1] >= pa[:-2] - 1e-6) & (pa[1:-1] >= pa[2:] - 1e-6)
            vals_all.append(pa[pk])
    if not vals_all:
        return 0.45
    arr = np.concatenate(vals_all)
    lo_s, hi_s = lo_b, hi_b
    for _ in range(10):
        mid = 0.5 * (lo_s + hi_s)
        if int((arr >= mid).sum()) > goal_cnt:
            lo_s = mid
        else:
            hi_s = mid
    return round(0.5 * (lo_s + hi_s), 3)


def _decode_sides(
    config, preds, skeleton, stem_paths, stem_feats_raw, grid_div, bpm, feat_offset_sec,
    midi_pc, active_dur, log,
):
    if config.left_region == config.right_region == "NONE":
        return [], [], 0
    two_finger_mode = config.finger_limit <= 2
    pseudo_front = [
        {"type": e["type"], "time": e["start_bar"], "end_time": e["end_bar"], "pos": 2.0, "wid": 1.0}
        for e in skeleton
    ]
    if config.crash_only:
        left, right, _ = decode_crash_side_events(
            str(stem_paths["drums"]), pseudo_front, bpm, feat_offset_sec, config.left_region, config.right_region,
            side_density_scale=config.side_density, two_finger_mode=two_finger_mode,
            start_bar_filter=config.start_bar, end_bar_filter=config.end_bar,
        )
        return left, right, 0

    # 2. 自适应校准左右侧板阈值（避免端到端 th=0.30 过度召回导致侧面塞爆）
    #    目标总侧板密度: PAD/PAD 约 0.5~1.6 NPS（按定数平滑递增），含 MIXER 约 1.0~2.6 NPS
    p_l_any = 1.0 - preds["left_type"][:, 0]
    p_r_any = 1.0 - preds["right_type"][:, 0]
    pad_probs = ([p_l_any] if config.left_region in ("PAD", "MULTI") else []) + ([p_r_any] if config.right_region in ("PAD", "MULTI") else [])
    mix_probs = ([p_l_any] if config.left_region == "MIXER" else []) + ([p_r_any] if config.right_region == "MIXER" else [])

    # 单侧 PAD 目标密度（V1.2 对齐真实人工统计口径，根治 MIXER+PAD 下 PAD 发空）：
    # - MIXER+PAD 中真实单侧 PAD 中位数 0.79~1.15 NPS（Lv.13≈0.76, Lv.14.5≈0.98）
    # - PAD+PAD 中单侧 PAD 保持均衡舒适区间（Lv.13≈0.62, Lv.14.5≈0.78）
    is_mix_plus_pad = (len(pad_probs) == 1) and (len(mix_probs) == 1)
    is_dual_mixer = (config.left_region == "MIXER") and (config.right_region == "MIXER")
    if is_mix_plus_pad:
        per_pad_nps = float(np.clip(0.48 + max(0.0, config.difficulty - 10.0) * 0.11, 0.45, 1.15)) * float(config.side_density)
    else:
        per_pad_nps = float(np.clip(0.36 + max(0.0, config.difficulty - 10.0) * 0.095, 0.32, 0.92)) * float(config.side_density)
    th_pad = _calibrate_side_th(pad_probs, per_pad_nps * len(pad_probs) * active_dur * 1.18, False, 0.28, 0.84) if pad_probs else 0.45

    if is_dual_mixer:
        # V1.2.2 双 MIXER 专精阈值校准：用联合抗对冲信号对齐人工双滑板总密度（中位 2.65~3.83 NPS）
        p_mix_joint = np.clip(np.maximum(p_l_any, p_r_any) + 0.30 * np.minimum(p_l_any, p_r_any), 0.0, 1.0)
        total_dual_mix_nps = float(np.clip(1.95 + max(0.0, config.difficulty - 10.0) * 0.28, 1.75, 3.65)) * float(config.side_density)
        th_mix = _calibrate_side_th([p_mix_joint], total_dual_mix_nps * active_dur * 0.56, True, 0.24, 0.90)
        log(f"[自适应侧面阈值·双MIXER专精] th_mix={th_mix:.3f} | 目标总滑轨密度≈{total_dual_mix_nps:.2f} NPS")
    else:
        per_mix_nps = float(np.clip(0.38 + max(0.0, config.difficulty - 10.0) * 0.12, 0.35, 1.15)) * float(config.side_density)
        mix_lo = 0.36 if config.difficulty < 13.5 else 0.46
        th_mix = _calibrate_side_th(mix_probs, per_mix_nps * len(mix_probs) * active_dur * 0.95, True, mix_lo, 0.90) if mix_probs else 0.50
        log(f"[自适应侧面阈值] th_pad={th_pad:.3f} | th_mix={th_mix:.3f}")

    side_preds_compat = {
        "l_tp": preds["left_type"], "r_tp": preds["right_type"],
        "l_hb": preds["left_hold"], "r_hb": preds["right_hold"],
        "l_sl": preds["left_slot"], "r_sl": preds["right_slot"],
        "l_wd": preds["left_width"], "r_wd": preds["right_width"],
    }
    left_events, right_events, _ = decode_v07_sides(
        side_preds_compat, pseudo_front, config.left_region, config.right_region,
        grid_div=grid_div, th_pad=th_pad, th_mixer=th_mix,
        side_density_scale=1.0,
        two_finger_mode=two_finger_mode,
        max_total_fingers=config.finger_limit,
        start_bar_filter=config.start_bar, end_bar_filter=config.end_bar,
        stem_feats_raw=stem_feats_raw,
    )
    # MIXER 音高/频谱质心驱动动态大滑轨 + V1.2 人声自适应主旋律音高曲线（人声段跟唱排键）
    left_events, l_mix_stats = shape_mixer_anti_afk_trajectories(
        left_events, config.left_region, stem_feats_raw, grid_div=grid_div, midi_pitch_curve=midi_pc,
    )
    right_events, r_mix_stats = shape_mixer_anti_afk_trajectories(
        right_events, config.right_region, stem_feats_raw, grid_div=grid_div, midi_pitch_curve=midi_pc,
    )
    if is_dual_mixer:
        left_events, right_events, dm_choreo = shape_dual_mixer_choreography(left_events, right_events)
        log(
            f"[双MIXER对称编排] 同向齐扫={dm_choreo['parallel_sweeps']}段 | 镜像波={dm_choreo['mirror_sweeps']}段 | "
            f"宽红落点={dm_choreo['wide_landings']}处 | 大跳宽锚点={dm_choreo['wide_jump_accents']}处"
        )
    mix_broken = l_mix_stats["mixer_afk_runs_broken"] + r_mix_stats["mixer_afk_runs_broken"]
    mix_shaped = l_mix_stats["mixer_runs_shaped"] + r_mix_stats["mixer_runs_shaped"]
    if mix_shaped > 0:
        log(f"[MIXER 防放置动态滑轨] 塑形 {mix_shaped} 段（打破静止放置 {mix_broken} 段）")
    return left_events, right_events, mix_shaped
