"""V0.5 采音骨架声学精修模块（免重训解码期采音优化）。

解决社区谱师实测反馈的三大采音毛病（同时通过「局部2小节自适应归一化 + 四轨联合校验」
确保轻柔钢琴/副歌弱拍与真实三连音乐句不被误伤）：
1. 弱细分拍空拍「虚踩 / 幽灵键」：对非 1/4、非 1/8 的弱拍（奇 1/16、1/12、1/24）执行
   局部相对起音门控，仅当混音与四轨在局部 2 小节窗口内均处于无起音低谷、且模型置信度不高时剪除。
2. 1/48 网格导致的「伪三连音 / 32分歪拍」：识别非真正三连音段落中孤立或 Chain 扫键里歪到 1/12、1/24 的拍点，
   按音频起音峰值将其吸附修正到正确的 1/16 或 1/32 网格。
3. 连续 Chain 扫键漏中间拍：在连续 Chain 滑键区间内，若 1/16 或 1/32 中点存在真实强起音，自动补齐连滑节点。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np


# 全库 915 张 Reb(15.0+) + Explode(1.0~14.9) 精确小数定数真谱实测正面中位 NPS 曲线
CALIBRATED_NPS_TABLE: Dict[int, float] = {
    1: 1.00, 2: 1.15, 3: 1.45, 4: 1.85, 5: 2.25,
    6: 2.65, 7: 3.10, 8: 3.60, 9: 4.15, 10: 4.85,
    11: 5.05, 12: 5.55, 13: 5.92, 14: 6.75, 15: 7.45, 16: 8.35,
}


def estimate_calibrated_nps(difficulty: float) -> float:
    """按全库 915 张 Reb/Explode 精确小数定数真谱实测正面 NPS 曲线插值估算正面 NPS。"""
    d = float(np.clip(difficulty, 1.0, 16.0))
    lo = int(np.floor(d))
    hi = min(16, lo + 1)
    alpha = d - lo
    return CALIBRATED_NPS_TABLE[lo] * (1.0 - alpha) + CALIBRATED_NPS_TABLE[hi] * alpha


def compute_audio_onset_curve(
    audio_path: Path,
    sr: int = 22050,
    hop_length: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """提取归一化到 P95=1.0 的全频音频起音强度包络 (times_sec, env)。"""
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    return compute_waveform_onset_curve(y, sr=sr, hop_length=hop_length)


def compute_waveform_onset_curve(
    y: np.ndarray,
    sr: int = 22050,
    hop_length: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """从内存单声道波形提取归一化到 P95=1.0 的起音强度包络。"""
    env = librosa.onset.onset_strength(y=y.astype(np.float32), sr=sr, hop_length=hop_length).astype(np.float32)
    scale = float(np.percentile(env, 95)) + 1e-6
    env = env / scale
    times = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=hop_length).astype(np.float32)
    return times, env


def apply_physical_stem_gains(
    stem_feats: np.ndarray,
    stem_gains: List[float],
) -> np.ndarray:
    """按声学物理规则对四轨特征施加增益/真静音（修正直接乘0把-1.0静音抬高成0.0的Bug）。

    - 静音轨 (gain <= 0.01): log_mel 置回 -1.0 静音底噪，onset/rms/chroma 归零；
    - 衰减/增强轨: log_mel 按真实 dB 偏移 (+20*log10(g)/40)，onset/rms 按线性增益缩放。
    """
    out = stem_feats.astype(np.float32, copy=True)
    for idx, g_raw in enumerate(stem_gains[: out.shape[1]]):
        g = max(0.0, float(g_raw))
        if abs(g - 1.0) <= 1e-3:
            continue
        if g <= 0.01:
            out[:, idx, :64] = -1.0
            out[:, idx, 64:] = 0.0
        else:
            db_shift = float(20.0 * np.log10(g) / 40.0)
            out[:, idx, :64] = np.clip(out[:, idx, :64] + db_shift, -1.0, 1.0)
            out[:, idx, 64:66] = np.clip(out[:, idx, 64:66] * g, 0.0, 2.0)
            if g < 1.0:
                out[:, idx, 66:78] *= g
    return out


def parse_gain_schedule(spec: str) -> List[Tuple[float, float, List[float]]]:
    """解析 DAW 式分段动态分轨权重字符串。

    语法: "bar0-bar1:D,B,V,O;bar2-bar3:D,B,V,O"
    例:   "32-48:0.60,0.78,0.6,1.85;96-112:0.55,0.72,0.5,1.95"
    """
    rules: List[Tuple[float, float, List[float]]] = []
    if not spec or not spec.strip():
        return rules
    for item in spec.split(";"):
        item = item.strip()
        if not item or ":" not in item:
            continue
        rng, vals = item.split(":", 1)
        if "-" not in rng:
            continue
        b0_s, b1_s = rng.split("-", 1)
        b0, b1 = float(b0_s.strip()), float(b1_s.strip())
        gains = [float(x.strip()) for x in vals.split(",") if x.strip()]
        if len(gains) != 4 or b1 <= b0:
            continue
        rules.append((b0, b1, gains))
    return rules


def build_dynamic_gain_curve(
    stem_feats: np.ndarray,
    grid_div: int,
    base_gains: List[float],
    mode: str = "none",
    schedule_spec: str = "",
    fade_bars: float = 0.5,
    buildup_bars: Optional[set[int]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """构建逐帧平滑动态分轨增益曲线 [T, 4]（顺序: drums, bass, vocals, other）。

    支持两种模式（可叠加）：
    - mode="auto-lead": 自动按 2 小节窗口识别「鼓组过强掩蔽 Lead」的高能 Drop 段，
      平滑衰减 drums/bass 并提升 other(Lead)，而轻柔 Intro/Break 以及 Build-Up 滚鼓蓄力段保留鼓组冲击力。
    - schedule_spec: 手动指定各小节区间的精准 4 轨增益，带余弦平滑淡入淡出避免边界突变。
    """
    num_steps = stem_feats.shape[0]
    curve = np.tile(np.asarray(base_gains, dtype=np.float32)[None, :], (num_steps, 1))
    bu_set = buildup_bars or set()
    info: Dict[str, object] = {"mode": mode, "active_drop_bars": 0, "schedule_rules": 0, "protected_buildup_bars": len(bu_set)}

    if mode == "auto-lead":
        # 从原始 4 轨特征的 rms (通道 65) 与 onset (通道 64) 估算每小节能量分布
        num_bars = max(1, int(np.ceil(num_steps / float(grid_div))))
        d_bar = np.zeros(num_bars, dtype=np.float32)
        b_bar = np.zeros(num_bars, dtype=np.float32)
        o_bar = np.zeros(num_bars, dtype=np.float32)
        o_ons = np.zeros(num_bars, dtype=np.float32)
        for bi in range(num_bars):
            s0 = bi * grid_div
            s1 = min(num_steps, (bi + 1) * grid_div)
            if s1 <= s0:
                continue
            d_bar[bi] = float(stem_feats[s0:s1, 0, 65].mean())
            b_bar[bi] = float(stem_feats[s0:s1, 1, 65].mean())
            o_bar[bi] = float(stem_feats[s0:s1, 3, 65].mean())
            o_ons[bi] = float(stem_feats[s0:s1, 3, 64].mean())

        d_hi = max(float(np.percentile(d_bar, 70)), 1e-4)
        o_med = max(float(np.percentile(o_bar, 40)), 1e-4)
        o_ons_med = max(float(np.percentile(o_ons, 45)), 1e-4)

        # 用 3 小节滑动均值稳定识别高能 Drop，避免单小节鼓点空隙抖动
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        d_sm = np.convolve(d_bar, kernel, mode="same")
        b_sm = np.convolve(b_bar, kernel, mode="same")
        o_sm = np.convolve(o_bar, kernel, mode="same")
        o_ons_sm = np.convolve(o_ons, kernel, mode="same")

        bar_gains = np.tile(np.asarray(base_gains, dtype=np.float32)[None, :], (num_bars, 1))
        active_bars = 0
        for bi in range(num_bars):
            # Build-Up 滚鼓蓄力段绝不压鼓（否则会杀掉蓄力滚军鼓与红键/对拍起飞张力！）
            if bi in bu_set:
                bar_gains[bi, 0] = max(bar_gains[bi, 0], 1.05)
                continue
            # 判定是否处于「高鼓组/高贝斯」Drop 乐段
            drum_drive = float(np.clip((d_sm[bi] - 0.72 * d_hi) / (0.35 * d_hi + 1e-5), 0.0, 1.0))
            if drum_drive <= 0.05:
                continue
            # 判断当前 Drop 是否有实质 Lead/旋律（或被鼓组掩蔽的 Lead）
            lead_presence = float(np.clip(
                0.5 * (o_sm[bi] / (o_med + 1e-5)) + 0.5 * (o_ons_sm[bi] / (o_ons_med + 1e-5)),
                0.35, 1.4,
            ))
            mask_ratio = float(np.clip(d_sm[bi] / (o_sm[bi] + 0.08 * d_hi), 0.7, 2.4))
            # 强度越大：压鼓（最低 ~0.52）、微压贝斯（~0.72）、强提 Other Lead（最高 ~2.05）
            strength = drum_drive * float(np.clip(lead_presence, 0.45, 1.0))
            g_d = 1.0 - 0.45 * strength
            g_b = 1.0 - 0.26 * strength
            g_v = 1.0 - 0.25 * strength
            g_o = 1.0 + (0.65 + 0.25 * min(mask_ratio - 0.7, 1.4)) * strength
            bar_gains[bi, 0] *= float(np.clip(g_d, 0.48, 1.0))
            bar_gains[bi, 1] *= float(np.clip(g_b, 0.65, 1.0))
            bar_gains[bi, 2] *= float(np.clip(g_v, 0.50, 1.0))
            bar_gains[bi, 3] *= float(np.clip(g_o, 1.0, 2.15))
            if strength >= 0.35:
                active_bars += 1

        # 线性插值到逐帧并做 0.5 小节余弦平滑
        bar_centers = (np.arange(num_bars, dtype=np.float32) + 0.5) * grid_div
        frame_idx = np.arange(num_steps, dtype=np.float32)
        for c in range(4):
            curve[:, c] = np.interp(frame_idx, bar_centers, bar_gains[:, c]).astype(np.float32)
        info["active_drop_bars"] = active_bars

    # 叠加手动小节包络（优先级高于 auto-lead，支持精确 DAW 自动化微调）
    rules = parse_gain_schedule(schedule_spec)
    if rules:
        bars = np.arange(num_steps, dtype=np.float32) / float(grid_div)
        fw = max(float(fade_bars), 0.05)
        for b0, b1, target_g in rules:
            # 梯形余弦包络：区间内为 1，边界 ±fw/2 平滑过渡
            w = np.zeros(num_steps, dtype=np.float32)
            in_core = (bars >= b0 + fw * 0.5) & (bars <= b1 - fw * 0.5)
            w[in_core] = 1.0
            in_rise = (bars >= b0 - fw * 0.5) & (bars < b0 + fw * 0.5)
            if in_rise.any():
                u = (bars[in_rise] - (b0 - fw * 0.5)) / fw
                w[in_rise] = 0.5 * (1.0 - np.cos(np.pi * np.clip(u, 0.0, 1.0)))
            in_fall = (bars > b1 - fw * 0.5) & (bars <= b1 + fw * 0.5)
            if in_fall.any():
                u = (bars[in_fall] - (b1 - fw * 0.5)) / fw
                w[in_fall] = 0.5 * (1.0 + np.cos(np.pi * np.clip(u, 0.0, 1.0)))
            # 若区间短于 fw，直接平滑覆盖
            if b1 - b0 < fw:
                in_short = (bars >= b0) & (bars <= b1)
                w[in_short] = 1.0
            tg = np.asarray(target_g, dtype=np.float32)[None, :]
            curve = curve * (1.0 - w[:, None]) + tg * w[:, None]
        info["schedule_rules"] = len(rules)

    return curve, info


def apply_dynamic_stem_gains(
    stem_feats: np.ndarray,
    gain_curve: np.ndarray,
) -> np.ndarray:
    """按逐帧动态增益曲线 [T, 4] 对四轨特征施加精确声学物理缩放。"""
    out = stem_feats.astype(np.float32, copy=True)
    t_len = min(out.shape[0], gain_curve.shape[0])
    for idx in range(min(out.shape[1], gain_curve.shape[1])):
        g = np.maximum(0.0, gain_curve[:t_len, idx].astype(np.float32))
        if float(np.max(np.abs(g - 1.0))) <= 1e-3:
            continue
        mute = g <= 0.01
        active = ~mute
        if mute.any():
            out[:t_len][mute, idx, :64] = -1.0
            out[:t_len][mute, idx, 64:] = 0.0
        if active.any():
            g_act = g[active]
            db_shift = (20.0 * np.log10(g_act) / 40.0).astype(np.float32)[:, None]
            out[:t_len][active, idx, :64] = np.clip(out[:t_len][active, idx, :64] + db_shift, -1.0, 1.0)
            out[:t_len][active, idx, 64:66] = np.clip(out[:t_len][active, idx, 64:66] * g_act[:, None], 0.0, 2.0)
            att = active & (g < 1.0)
            if att.any():
                out[:t_len][att, idx, 66:78] *= g[att, None]
    return out


def sample_onset_peak(
    times: np.ndarray,
    env: np.ndarray,
    sec: float,
    win_sec: float = 0.024,
) -> float:
    """读取时间点 sec 附近 ±win_sec 窗口内的最高起音强度。"""
    if len(times) == 0:
        return 1.0
    lo = int(np.searchsorted(times, sec - win_sec, side="left"))
    hi = int(np.searchsorted(times, sec + win_sec, side="right"))
    lo = max(0, min(lo, len(env) - 1))
    hi = max(lo + 1, min(hi, len(env)))
    return float(env[lo:hi].max())


def sample_local_scale(
    times: np.ndarray,
    env: np.ndarray,
    sec: float,
    local_half_sec: float = 2.0,
    min_floor: float = 0.22,
) -> float:
    """计算 sec 前后 local_half_sec（约2小节）内的局部 P90 起音基准，避免整曲动态范围差异误杀轻柔段。"""
    if len(times) == 0:
        return 1.0
    lo = int(np.searchsorted(times, sec - local_half_sec, side="left"))
    hi = int(np.searchsorted(times, sec + local_half_sec, side="right"))
    lo = max(0, min(lo, len(env) - 1))
    hi = max(lo + 4, min(hi, len(env)))
    seg = env[lo:hi]
    if len(seg) == 0:
        return 1.0
    return max(float(np.percentile(seg, 90)), min_floor)


def _is_on_div(bar: float, div: int, tol: float = 0.035) -> bool:
    frac = bar - np.floor(bar)
    return abs(frac * div - round(frac * div)) < tol


def _make_chain_event(
    bar: float,
    sec_per_bar: float,
    offset_sec: float,
    grid_div: int,
    t_len: int,
) -> Dict:
    bar_r = round(float(bar), 6)
    sec = bar_r * sec_per_bar + offset_sec
    step = int(np.clip(round(bar_r * grid_div), 0, t_len - 1))
    return {
        "step": step,
        "type_id": 1,
        "type": "CHAIN",
        "start_bar": bar_r,
        "end_bar": bar_r,
        "start_sec": sec,
        "end_sec": sec,
        "chord_size": 1,
        "chord_idx": 0,
    }


def refine_v05_skeleton(
    skeleton: List[Dict],
    type_probs: np.ndarray,           # [T, 4] -> (BLANK, NORMAL, CHAIN, HOLD)
    stem_feats: np.ndarray,           # [T, 4, 78]
    bpm: float,
    offset_sec: float,
    grid_div: int = 48,
    onset_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    weak_gate_th: float = 0.42,
    high_conf_bypass: float = 0.68,
    purify_triplets: bool = True,
    interp_chain: bool = True,
    promote_sustain_holds: bool = True,
    midi_protected_steps: Optional[set] = None,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """对 V0.5 阶段一解码骨架执行局部自适应声学门控、伪三连音净化、Chain 补间与抗Sidechain长音Hold识别。"""
    stats = {
        "pruned_weak_fp": 0,
        "snapped_pseudo_triplet": 0,
        "dropped_dup_triplet": 0,
        "added_chain_16": 0,
        "added_chain_32": 0,
        "promoted_sustain_hold": 0,
    }
    if not skeleton:
        return skeleton, stats

    t_len = type_probs.shape[0]
    p_any_all = 1.0 - type_probs[:, 0]
    sec_per_bar = 60.0 / (bpm / 4.0)
    local_half_sec = max(1.2, min(3.0, sec_per_bar * 1.5))

    # 构建四轨各自局部归一化后的起音包络，防止轻柔钢琴/人声弱拍在混音里被底鼓掩蔽而误杀
    stem_onsets = stem_feats[:, :, 64].astype(np.float32)  # [T, 4]
    win_steps = max(24, int(round(grid_div * 1.5)))

    def stem_local_onset_at(bar: float) -> float:
        st = int(np.clip(round(bar * grid_div), 0, len(stem_onsets) - 1))
        lo = max(0, st - 1)
        hi = min(len(stem_onsets), st + 2)
        w_lo = max(0, st - win_steps)
        w_hi = min(len(stem_onsets), st + win_steps)
        best_ratio = 0.0
        for s_idx in range(4):
            local_seg = stem_onsets[w_lo:w_hi, s_idx]
            local_p90 = max(float(np.percentile(local_seg, 90)), 0.12)
            peak = float(stem_onsets[lo:hi, s_idx].max())
            # 只有该轨在局部本身有真实活动能量（非静音底噪）才计入有效起音
            if peak >= 0.08:
                best_ratio = max(best_ratio, peak / local_p90)
        return best_ratio

    def local_mix_onset_at(bar: float) -> float:
        sec = bar * sec_per_bar + offset_sec
        if onset_curve is not None:
            raw = sample_onset_peak(onset_curve[0], onset_curve[1], sec, win_sec=0.024)
            loc = sample_local_scale(onset_curve[0], onset_curve[1], sec, local_half_sec=local_half_sec)
            return raw / loc
        return stem_local_onset_at(bar)

    def raw_onset_at(bar: float) -> float:
        sec = bar * sec_per_bar + offset_sec
        if onset_curve is not None:
            return sample_onset_peak(onset_curve[0], onset_curve[1], sec, win_sec=0.024)
        return stem_local_onset_at(bar)

    def in_bar_range(bar: float) -> bool:
        if start_bar_filter is not None and bar < start_bar_filter - 1e-6:
            return False
        if end_bar_filter is not None and bar >= end_bar_filter - 1e-6:
            return False
        return True

    # 按拍点聚类
    groups_map: Dict[float, List[Dict]] = {}
    for ev in skeleton:
        k = round(float(ev["start_bar"]), 5)
        groups_map.setdefault(k, []).append(ev)
    beat_bars = sorted(groups_map.keys())

    # ------------------------------------------------------------------
    # 1. 弱细分拍局部自适应起音门控（只筛非 1/4、非 1/8 弱拍，四轨+混音双重校验）
    # ------------------------------------------------------------------
    kept_map: Dict[float, List[Dict]] = {}
    for idx, bar in enumerate(beat_bars):
        evs = groups_map[bar]
        has_hold = any(e["type_id"] == 2 for e in evs)
        is_strong_8th = _is_on_div(bar, 8)
        is_midi_prot = any(e.get("_midi_protected", False) for e in evs) or (
            midi_protected_steps is not None
            and any((int(round(bar * grid_div)) + d) in midi_protected_steps for d in (-1, 0, 1))
        )
        if is_strong_8th or has_hold or is_midi_prot:
            kept_map[bar] = evs
            continue

        step = int(np.clip(evs[0]["step"], 0, t_len - 1))
        conf = float(p_any_all[step])
        mix_e = local_mix_onset_at(bar)
        stem_e = stem_local_onset_at(bar)

        # 若前后紧邻都是 1/16 连打或 Chain 滑键，适当保护真实连流
        is_chain_only = all(e["type_id"] == 1 for e in evs)
        in_chain_run = False
        if is_chain_only:
            prev_c = (
                idx > 0
                and (bar - beat_bars[idx - 1]) <= 0.135
                and any(e["type_id"] == 1 for e in groups_map[beat_bars[idx - 1]])
            )
            next_c = (
                idx + 1 < len(beat_bars)
                and (beat_bars[idx + 1] - bar) <= 0.135
                and any(e["type_id"] == 1 for e in groups_map[beat_bars[idx + 1]])
            )
            in_chain_run = prev_c and next_c

        eff_th = weak_gate_th * 0.65 if in_chain_run else weak_gate_th
        # 采用「局部2小节自适应混音起音」判定空拍低谷（既不因整曲响度差误伤轻柔段，也不被Demucs分轨底噪绕过）
        if mix_e < eff_th and conf < high_conf_bypass:
            stats["pruned_weak_fp"] += 1
            continue
        kept_map[bar] = evs

    # ------------------------------------------------------------------
    # 2. 伪三连音净化 + 1/32 精准吸附（仅针对 1/48 网格里的非 1/16 拍点）
    # ------------------------------------------------------------------
    if purify_triplets and kept_map:
        bars_now = sorted(kept_map.keys())
        non16_bars = [b for b in bars_now if not _is_on_div(b, 16)]

        # 判定真实三连音/六连音乐句：1小节内有 >=3 个等距 1/12 或 1/24 普通拍点，或由 MIDI 离散音高起音确证
        genuine_triplet = set()
        for b in non16_bars:
            evs_b = kept_map[b]
            st_b = int(round(b * grid_div))
            if any(e.get("_midi_protected", False) for e in evs_b) or (
                midi_protected_steps is not None
                and any((st_b + d) in midi_protected_steps for d in (-1, 0, 1))
            ):
                genuine_triplet.add(b)
                continue
            near_non16 = [x for x in non16_bars if abs(x - b) <= 0.50]
            if len(near_non16) >= 2:
                evs_near = [kept_map[x] for x in near_non16]
                all_chain = all(all(e["type_id"] == 1 for e in es) for es in evs_near)
                # 包含 1/4 正拍一起测距，避免 0/12 -> 1/12 -> 2/12 -> 3/12 被拆成 2/12 间隔误判为伪三连音
                near_all = sorted(x for x in bars_now if abs(x - b) <= 0.50)
                diffs_all = np.diff(near_all)
                on_triplet_step = sum(
                    1
                    for d in diffs_all
                    if abs(d - 1.0 / 12.0) < 0.012 or abs(d - 1.0 / 24.0) < 0.008
                )
                if not all_chain and on_triplet_step >= 2:
                    genuine_triplet.add(b)

        snapped_map: Dict[float, List[Dict]] = {}
        for b in bars_now:
            if _is_on_div(b, 16) or b in genuine_triplet:
                snapped_map[b] = kept_map[b]

        for b in non16_bars:
            if b in genuine_triplet:
                continue
            evs = kept_map[b]
            is_chain = all(e["type_id"] == 1 for e in evs)

            b16 = round(b * 16.0) / 16.0
            k32_floor = int(np.floor(b * 32.0))
            cands_32 = [k / 32.0 for k in (k32_floor - 1, k32_floor, k32_floor + 1, k32_floor + 2) if k % 2 == 1]
            cands_32 = [c for c in cands_32 if abs(c - b) <= 0.032 and in_bar_range(c)]

            if is_chain:
                cands = []
                if abs(b16 - b) <= 0.032 and in_bar_range(b16):
                    cands.append(b16)
                cands.extend(cands_32)
                cands = [round(c, 5) for c in cands if all(abs(c - ex) > 0.012 for ex in snapped_map.keys())]
                if cands:
                    best_c = max(cands, key=lambda c: raw_onset_at(c) - 2.0 * abs(c - b))
                    sec = best_c * sec_per_bar + offset_sec
                    st = int(np.clip(round(best_c * grid_div), 0, t_len - 1))
                    new_evs = []
                    for e in evs:
                        ne = dict(e)
                        ne["step"] = st
                        ne["start_bar"] = round(best_c, 6)
                        ne["end_bar"] = round(best_c, 6)
                        ne["start_sec"] = sec
                        ne["end_sec"] = sec
                        new_evs.append(ne)
                    snapped_map[best_c] = new_evs
                    stats["snapped_pseudo_triplet"] += 1
                else:
                    stats["dropped_dup_triplet"] += 1
            else:
                b16_r = round(b16, 5)
                if (
                    abs(b16_r - b) <= 0.032
                    and in_bar_range(b16_r)
                    and all(abs(b16_r - ex) > 0.015 for ex in snapped_map.keys())
                    and (local_mix_onset_at(b16_r) >= weak_gate_th or stem_local_onset_at(b16_r) >= weak_gate_th)
                ):
                    sec = b16_r * sec_per_bar + offset_sec
                    st = int(np.clip(round(b16_r * grid_div), 0, t_len - 1))
                    new_evs = []
                    for e in evs:
                        ne = dict(e)
                        ne["step"] = st
                        dur_bar = max(0.0, e["end_bar"] - e["start_bar"])
                        ne["start_bar"] = round(b16_r, 6)
                        ne["end_bar"] = round(b16_r + dur_bar, 6)
                        ne["start_sec"] = sec
                        ne["end_sec"] = ne["end_bar"] * sec_per_bar + offset_sec
                        new_evs.append(ne)
                    snapped_map[b16_r] = new_evs
                    stats["snapped_pseudo_triplet"] += 1
                else:
                    stats["dropped_dup_triplet"] += 1
        kept_map = snapped_map

        # 2.5 同 1/4 拍「真三连音(1/12) vs 偶发直拍(1/8, 1/16)」互斥清场：
        # 若某一 1/4 拍内同时存在三连音双子拍（+1/12 与 +2/12），严禁在中间夹杂 +1/16 / +1/8 / +3/16
        # （否则会形成 1/24 = 47ms 贴脸塞爆并打断三连音红滑链）
        by_q: Dict[int, List[float]] = {}
        for b in kept_map.keys():
            by_q.setdefault(int(np.floor(b * 4.0 + 1e-5)), []).append(b)
        for q_idx, q_bs in by_q.items():
            q_start = q_idx * 0.25
            has_t1 = any(abs((b - q_start) - (1.0 / 12.0)) <= 0.008 for b in q_bs)
            has_t2 = any(abs((b - q_start) - (2.0 / 12.0)) <= 0.008 for b in q_bs)
            if has_t1 and has_t2:
                for b in q_bs:
                    off_q = b - q_start
                    # 仅保留拍头 (0) 与三连音双子拍 (1/12, 2/12)，清掉夹在中间的 1/16 / 1/8 / 3/16 插队点
                    if any(abs(off_q - bad) <= 0.008 for bad in (0.0625, 0.125, 0.1875)):
                        if not any(e["type_id"] == 2 for e in kept_map[b]):
                            del kept_map[b]
                            stats["dropped_dup_triplet"] += 1

    # ------------------------------------------------------------------
    # 3. 连续 Chain 扫键补间（修补 1/16 连滑漏拍与 1/32 高速滑键缺口）
    # ------------------------------------------------------------------
    if interp_chain and kept_map:
        chain_bars = sorted(
            b for b, evs in kept_map.items() if any(e["type_id"] == 1 for e in evs)
        )
        add_16: List[float] = []
        add_32: List[float] = []

        for i in range(len(chain_bars) - 1):
            b1, b2 = chain_bars[i], chain_bars[i + 1]
            if abs((b2 - b1) - 0.125) <= 0.006:
                mid = round(((b1 + b2) * 0.5) * 16.0) / 16.0
                if in_bar_range(mid) and all(abs(mid - ex) > 0.015 for ex in kept_map.keys()):
                    st = int(np.clip(round(mid * grid_div), 0, t_len - 1))
                    if local_mix_onset_at(mid) >= 0.72 and float(p_any_all[st]) >= 0.16:
                        add_16.append(mid)

        chain_bars_ext = sorted(set(chain_bars) | set(add_16))
        for idx, b in enumerate(chain_bars_ext):
            has_right = idx + 1 < len(chain_bars_ext) and (chain_bars_ext[idx + 1] - b) <= 0.070
            has_left = idx > 0 and (b - chain_bars_ext[idx - 1]) <= 0.070
            if has_right and not has_left:
                prev16 = round((b - 0.0625) * 16.0) / 16.0
                if prev16 >= 0.0 and in_bar_range(prev16) and all(abs(prev16 - ex) > 0.015 for ex in kept_map.keys()) and all(abs(prev16 - ex) > 0.015 for ex in add_16):
                    st = int(np.clip(round(prev16 * grid_div), 0, t_len - 1))
                    if local_mix_onset_at(prev16) >= 0.95 and float(p_any_all[st]) >= 0.18:
                        add_16.append(prev16)
            if has_left and not has_right:
                next16 = round((b + 0.0625) * 16.0) / 16.0
                if in_bar_range(next16) and all(abs(next16 - ex) > 0.015 for ex in kept_map.keys()) and all(abs(next16 - ex) > 0.015 for ex in add_16):
                    st = int(np.clip(round(next16 * grid_div), 0, t_len - 1))
                    if local_mix_onset_at(next16) >= 0.95 and float(p_any_all[st]) >= 0.18:
                        add_16.append(next16)

        for mb in add_16:
            kept_map[round(mb, 5)] = [_make_chain_event(mb, sec_per_bar, offset_sec, grid_div, t_len)]
            stats["added_chain_16"] += 1

        chain_bars_2 = sorted(
            b for b, evs in kept_map.items() if any(e["type_id"] == 1 for e in evs)
        )
        has_32_neighborhood = {
            b for b in chain_bars_2 if not _is_on_div(b, 16) and _is_on_div(b, 32)
        }
        for i in range(len(chain_bars_2) - 1):
            b1, b2 = chain_bars_2[i], chain_bars_2[i + 1]
            if abs((b2 - b1) - 0.0625) <= 0.005:
                near_32 = any(abs(x - b1) <= 0.35 for x in has_32_neighborhood)
                if not near_32:
                    continue
                mid32 = round(((b1 + b2) * 0.5) * 32.0) / 32.0
                if (
                    in_bar_range(mid32)
                    and all(abs(mid32 - ex) > 0.012 for ex in kept_map.keys())
                    and local_mix_onset_at(mid32) >= 0.58
                ):
                    add_32.append(mid32)

        for mb in add_32:
            kept_map[round(mb, 5)] = [_make_chain_event(mb, sec_per_bar, offset_sec, grid_div, t_len)]
            stats["added_chain_32"] += 1

    # ------------------------------------------------------------------
    # 4. 抗 Sidechain 长音稳态 Hold 识别 + Tap/Hold 混押升级
    #    原理：当 other/vocals 在 1/4 或 1/2 重拍后连续 >=1/8 小节保持高度稳定的 L2 归一化 Chroma 音高
    #    且后续 RMS 维持高位（允许第 0 帧被 Kick 侧链压低），同时模型已有明显 Hold 倾向 (P(HLD)>=0.14)，
    #    自动将该拍的 1 颗键升级为黄 Hold（双押时保留另一颗蓝 Tap 踩底鼓），尾点精准贴合换音点。
    # ------------------------------------------------------------------
    if promote_sustain_holds and kept_map and stem_feats.shape[0] >= grid_div // 4:
        o_ch = stem_feats[:, 3, 66:78].astype(np.float32)
        v_ch = stem_feats[:, 2, 66:78].astype(np.float32)
        o_chn = o_ch / (np.linalg.norm(o_ch, axis=-1, keepdims=True) + 1e-6)
        v_chn = v_ch / (np.linalg.norm(v_ch, axis=-1, keepdims=True) + 1e-6)
        o_rms = stem_feats[:, 3, 65].astype(np.float32)
        v_rms = stem_feats[:, 2, 65].astype(np.float32)

        sustain_ranges: List[Tuple[float, float]] = []
        last_hold_end_bar = -1.0
        all_bars_sorted = sorted(kept_map.keys())
        for b in all_bars_sorted:
            # V1.2.3 克制机械连环长押：仅在 1/2 强拍或高置信 1/4 拍检测长音，且相邻提拔长音至少间隔 0.50 小节
            if not _is_on_div(b, 4) or b < last_hold_end_bar + 0.50 - 1e-4:
                continue
            evs = kept_map[b]
            if any(e["type_id"] == 2 for e in evs) or all(e["type_id"] == 1 for e in evs):
                continue
            st = int(np.clip(round(b * grid_div), 0, t_len - 1))
            if st + 12 >= len(o_rms):
                continue
            p_hld = float(type_probs[st, 3])
            # 常规乐器提高提拔门槛至 0.28（防止背景 Pad/混响误提过载长条）；
            # 若为人声主导清唱长音（ALiCE 技法：用短 Hold 标注 Vocal 延音），适度放宽至 0.18
            v_dom_here = (
                float(v_rms[st + 1 : st + 7].mean()) >= 0.48
                and float(v_rms[st + 1 : st + 7].mean()) >= float(o_rms[st + 1 : st + 7].mean()) * 1.15
            )
            min_p_hld = 0.18 if v_dom_here else 0.28
            lo_p = max(0, st - 6)
            hi_p = min(t_len, st + 7)
            if p_hld < min_p_hld or p_hld < float(type_probs[lo_p:hi_p, 3].max()) - 1e-5:
                continue

            # 用 st+1..st+6（侧链松开后的 1/8 小节）做高纯度音高稳态校验（>=0.955），
            # 同时要求中段 [st+4..st+9] 没有新的强旋律起音打断，防止把底噪 Pad 误判成 1 小节长条
            best_len_steps = 0
            for chn, rms_arr, ons_arr in (
                (o_chn, o_rms, stem_feats[:, 3, 64].astype(np.float32)),
                (v_chn, v_rms, stem_feats[:, 2, 64].astype(np.float32)),
            ):
                post_rms = float(rms_arr[st + 1 : st + 7].max())
                if post_rms < 0.55:
                    continue
                ref_vec = chn[st + 1 : st + 4].mean(axis=0)
                ref_vec = ref_vec / (float(np.linalg.norm(ref_vec)) + 1e-6)
                sim_6 = float((chn[st + 1 : st + 7] * ref_vec[None, :]).sum(axis=-1).mean())
                if sim_6 < 0.955:
                    continue
                # 按 1/16 小节 (3格) 向前延伸，严格要求保持 >=0.945 音高稳态且无新强起音（上限 0.5 小节）
                end_t = st + 6
                max_t = min(len(rms_arr) - 1, st + grid_div // 2)
                while end_t + 3 <= max_t:
                    seg_sim = float((chn[end_t : end_t + 3] * ref_vec[None, :]).sum(axis=-1).mean())
                    seg_rms = float(rms_arr[end_t : end_t + 3].max())
                    seg_ons = float(ons_arr[end_t : end_t + 3].max())
                    if seg_sim >= 0.945 and seg_rms >= 0.35 and seg_ons < 0.65:
                        end_t += 3
                    else:
                        break
                best_len_steps = max(best_len_steps, end_t - st)

            if best_len_steps >= 6:
                q_steps = max(6, int(round(best_len_steps / 3.0)) * 3)
                end_bar = round((st + q_steps) / float(grid_div), 6)
                if end_bar_filter is not None:
                    end_bar = min(end_bar, end_bar_filter)
                # V1.2.3 拒绝在高密键盘段硬插长条迫使单手陪打：若期间存在 >=3 颗高速音符则放弃提拔
                interior_cnt = sum(1 for mb in all_bars_sorted if b + 0.02 < mb < end_bar - 0.02)
                if end_bar >= b + 0.18 and interior_cnt <= 2:
                    for e in evs:
                        if e["type_id"] == 0:
                            e["type_id"] = 2
                            e["type"] = "HOLD"
                            e["end_bar"] = end_bar
                            e["end_sec"] = end_bar * sec_per_bar + offset_sec
                            stats["promoted_sustain_hold"] += 1
                            sustain_ranges.append((b, end_bar))
                            last_hold_end_bar = end_bar
                            break

        # 清理长条延伸期间误采的低起音单点（保留伴奏强拍、多押与 1/12 三连音颗粒）
        if sustain_ranges:
            for hb_s, hb_e in sustain_ranges:
                for mb in list(kept_map.keys()):
                    if hb_s + 0.02 < mb < hb_e - 0.02:
                        is_pure_12 = abs(mb * 12.0 - round(mb * 12.0)) < 0.04 and abs(mb * 4.0 - round(mb * 4.0)) > 0.08
                        if is_pure_12:
                            continue
                        mevs = kept_map[mb]
                        if len(mevs) == 1 and mevs[0]["type_id"] == 0 and local_mix_onset_at(mb) < 0.72:
                            del kept_map[mb]

    refined: List[Dict] = []
    for b in sorted(kept_map.keys()):
        evs = kept_map[b]
        for idx, e in enumerate(evs):
            e["chord_size"] = len(evs)
            e["chord_idx"] = idx
            refined.append(e)
    return refined, stats


def compute_extreme_bpm_fold(
    bpm: float,
    lo_normal: float = 70.0,
    hi_normal: float = 280.0,
) -> Tuple[float, float]:
    """仅对极端 BPM（>280 如 2024/20000，或 <70 如 30）按严格 2^k 折算回正常推理区间 [130, 260] / [110, 220]。

    - 常规 [70, 280] BPM 原样返回 (bpm, 1.0)，保留用户常规 ×2 提速创作自由度；
    - 极端 BPM 在推理期折算，导出 XML/JSON 时将小节号无损乘回 bar_export_scale，物理落点 0.0ms 偏差。
    """
    b = float(bpm)
    if b <= 0.0:
        return b, 1.0
    scale = 1.0
    if b > hi_normal:
        while b > 260.0 and scale < 65536.0:
            b *= 0.5
            scale *= 2.0
    elif b < lo_normal:
        while b < 110.0 and scale > (1.0 / 1024.0):
            b *= 2.0
            scale *= 0.5
    return b, scale


def scale_face_events_bars(
    face_events: Dict[str, List[Dict]],
    bar_scale: float,
) -> Dict[str, List[Dict]]:
    """将三面事件的小节起止时间按 bar_scale 无损缩放还原至用户原始 BPM 坐标系。"""
    if abs(float(bar_scale) - 1.0) <= 1e-9:
        return face_events
    s = float(bar_scale)
    out: Dict[str, List[Dict]] = {}
    for face, evs in face_events.items():
        scaled = []
        for ev in evs:
            ne = dict(ev)
            ne["time"] = round(float(ev["time"]) * s, 6)
            if "end_time" in ev:
                ne["end_time"] = round(float(ev["end_time"]) * s, 6)
            scaled.append(ne)
        out[face] = scaled
    return out


def estimate_accurate_bpm(audio_path: str) -> float:
    """高精度全曲 BPM 估算器（解决 librosa 默认 beat_track 4/3x、1.5x 谐波误判与离散 tempogram 量化偏差）。

    算法：
    1. 提取全曲 22.05kHz 起音包络与 tempogram 局部峰，展开 0.5/0.75/1.0/1.333/1.5/2.0 倍谐波候选；
    2. 在候选邻域执行粗搜（±3 BPM, 0.5 步长）与精搜（±0.6 BPM, 0.05 步长），用「整拍起音峰 − 1/4 弱拍基线」打分；
    3. 对 [100, 215] 音游常见区间与精确整数 BPM 施以温和先验，返回精准 BPM。
    """
    import librosa

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    dur = len(y) / float(sr)
    if dur < 4.0:
        return 120.0
    hop = 256
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    oenv = oenv / (float(np.percentile(oenv, 95)) + 1e-6)
    fps = sr / float(hop)

    tg = librosa.feature.tempogram(onset_envelope=oenv, sr=sr, hop_length=hop)
    freqs = librosa.tempo_frequencies(tg.shape[0], sr=sr, hop_length=hop)
    mean_tg = tg.mean(axis=1)
    valid = (freqs >= 65.0) & (freqs <= 240.0)
    v_freqs = freqs[valid]
    v_tg = mean_tg[valid]

    cands = set()
    for i in range(1, len(v_tg) - 1):
        if v_tg[i] >= v_tg[i - 1] and v_tg[i] >= v_tg[i + 1]:
            cands.add(float(v_freqs[i]))
    top_i = np.argsort(v_tg)[::-1][:6]
    for i in top_i:
        f = float(v_freqs[i])
        for mult in (0.5, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0):
            fm = f * mult
            if 75.0 <= fm <= 235.0:
                cands.add(fm)

    sorted_c = sorted(cands)
    merged: List[float] = []
    for c in sorted_c:
        if not merged or c - merged[-1] > 2.5:
            merged.append(c)

    n_oenv = len(oenv)

    def _score_bpm(bpm_val: float, n_phases: int = 20) -> float:
        spb = 60.0 / bpm_val
        best_s = -1e9
        for ph in np.linspace(0.0, spb, n_phases, endpoint=False):
            g0 = np.arange(ph, dur - 0.05, spb)
            if len(g0) < 4:
                continue
            i0 = np.clip(np.round(g0 * fps).astype(int), 0, n_oenv - 1)
            p0 = float(np.maximum.reduce([
                oenv[i0],
                oenv[np.clip(i0 - 1, 0, n_oenv - 1)],
                oenv[np.clip(i0 + 1, 0, n_oenv - 1)],
            ]).mean())
            g_off = np.arange(ph + spb * 0.25, dur - 0.05, spb)
            ioff = np.clip(np.round(g_off * fps).astype(int), 0, n_oenv - 1)
            p_off = float(oenv[ioff].mean()) if len(ioff) > 0 else 0.0
            sc = p0 - 0.35 * p_off
            if sc > best_s:
                best_s = sc
        return best_s

    refined: List[Tuple[float, float]] = []
    for c in merged:
        lo, hi = max(75.0, c - 3.0), min(235.0, c + 3.0)
        best_b, best_s = c, -1e9
        for b in np.arange(round(lo * 2.0) / 2.0, hi + 0.01, 0.5):
            s = _score_bpm(float(b), n_phases=20)
            if s > best_s:
                best_s, best_b = s, float(b)
        refined.append((best_s, best_b))

    refined.sort(reverse=True)
    top_unique: List[Tuple[float, float]] = []
    for s, b in refined:
        if all(abs(b - ub) > 2.0 for _, ub in top_unique):
            top_unique.append((s, b))
        if len(top_unique) >= 6:
            break

    if not top_unique:
        return 120.0

    final_cands: List[Tuple[float, float]] = []
    for _, b0 in top_unique:
        best_b, best_s = b0, -1e9
        for b in np.arange(b0 - 0.6, b0 + 0.601, 0.05):
            s = _score_bpm(float(b), n_phases=32)
            if abs(b - round(b)) < 0.03:
                s += 0.008
            if s > best_s:
                best_s, best_b = s, float(b)
        octave_prior = 1.02 if (100.0 <= best_b <= 215.0) else 1.0
        final_cands.append((best_s * octave_prior, round(best_b, 2)))

    final_cands.sort(reverse=True)
    win = final_cands[0][1]
    if abs(win - round(win)) <= 0.08:
        win = float(round(win))
    return float(win)


def enforce_two_finger_solvability(
    skeleton: List[Dict],
    bpm: float,
    offset_sec: float,
    min_release_bar: float = 0.0625,
    max_fingers: int = 2,
    max_front_fingers_during_hold: Optional[int] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """指力可解硬约束（社区铁规矩：C/N/H 强制 max_fingers=2，MEGA/GIGA 多指模式可设 max_fingers=3 防长条叠爆）。

    数学保证任意时刻：当前在按 HOLD 数 + 当前拍新增并发音符数 <= max_fingers。
    同时在正面存在活跃 HOLD 时，按 `max_front_fingers_during_hold`（默认 Lv<14 强制=2）限制并发单手多押，
    彻底根治「长条按住中 58ms 内突塞单手双押（3指挤爆）」的诡异配置。
    """
    stats = {"chord_clamped": 0, "hold_trimmed": 0, "triple_dropped": 0}
    if not skeleton:
        return skeleton, stats

    max_f = max(1, int(max_fingers))
    hold_cap = max(2, int(max_front_fingers_during_hold)) if max_front_fingers_during_hold is not None else max_f
    sec_per_bar = 60.0 / (bpm / 4.0)
    groups: Dict[float, List[Dict]] = {}
    for ev in skeleton:
        groups.setdefault(round(float(ev["start_bar"]), 5), []).append(ev)

    active_holds: List[Dict] = []  # 存放已输出的 HOLD 事件字典引用（便于提前截断）
    out: List[Dict] = []

    for b in sorted(groups.keys()):
        evs = groups[b]
        t_sec = evs[0]["start_sec"]

        # 清理已经自然结束的 HOLD（留 20ms 换手容差）
        active_holds = [h for h in active_holds if h["end_sec"] > t_sec + 0.020]

        # 若 HOLD 已占满可用手指数，提前释放最早的 HOLD 以腾出至少 1 根手指
        while len(active_holds) >= max_f:
            active_holds.sort(key=lambda h: h["start_bar"])
            h_old = active_holds.pop(0)
            new_end_bar = max(h_old["start_bar"] + 0.0625, b - min_release_bar)
            if new_end_bar < h_old["end_bar"]:
                h_old["end_bar"] = round(new_end_bar, 6)
                h_old["end_sec"] = h_old["end_bar"] * sec_per_bar + offset_sec
                stats["hold_trimmed"] += 1

        eff_cap = max_f
        if active_holds:
            eff_cap = min(eff_cap, hold_cap)
            # 即使在高定数多指模式，也严禁在黄条刚起手 <=110ms 内突塞双押（极度诡异且反人类）
            if any((t_sec - h["start_sec"]) <= 0.115 for h in active_holds):
                eff_cap = min(eff_cap, 2)
        free_fingers = max(1, eff_cap - len(active_holds))

        # 截断超出可用手指数的并发音符（优先保留 HOLD 或首颗主音符）
        if len(evs) > free_fingers:
            if len(evs) >= 3:
                stats["triple_dropped"] += len(evs) - free_fingers
            else:
                stats["chord_clamped"] += len(evs) - free_fingers
            evs = sorted(evs, key=lambda e: (0 if e["type_id"] == 2 else 1, e["chord_idx"]))[:free_fingers]

        for idx, e in enumerate(evs):
            e["chord_size"] = len(evs)
            e["chord_idx"] = idx
            out.append(e)
            if e["type_id"] == 2 and e["end_sec"] > e["start_sec"] + 0.020:
                active_holds.append(e)

    return out, stats


def diversify_phrase_chords(
    skeleton: List[Dict],
    bpm: float,
    offset_sec: float,
    max_alt_streak: int = 6,
    max_chord_run: int = 5,
    buildup_bars: Optional[set[int]] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """乐句配置防复读控制器（根治四四拍 UK Hardcore「狂暴 21212 / 外双中单复读」与「无脑连拍砖」）。

    双层防复读机制（自动保护 Build-Up 蓄力段的连续双押对拍/加速，绝不误杀 Build-Up 张力）：
    1. 2小节宏观织体轮换：若连续两个非 Build-Up 的 2 小节窗口都是高频四四拍双押段（每2小节>=4处多押），
       自动将后一个 2 小节切换为「纯流畅单键键盘流」（仅保留乐句首重拍，其余非Hold双押降为单键）；
    2. 微观连段守护：若非 Build-Up 段仍出现 >=6 拍严格 2-1-2-1 交替或 >=5 拍连续 2-2-2-2 拍砖，切入单键变奏。
    """
    stats = {"broken_2121_chords": 0, "broken_2222_chords": 0, "buildup_protected": 0}
    if not skeleton:
        return skeleton, stats
    bu_set = buildup_bars or set()

    groups: Dict[float, List[Dict]] = {}
    for ev in skeleton:
        groups.setdefault(round(float(ev["start_bar"]), 5), []).append(ev)

    bars = sorted(groups.keys())

    # ------------------------------------------------------------------
    # Pass 1: 2 小节宏观织体轮换（专治 UK Hardcore 连续十几小节四四拍「外双-中单」洗脑循环）
    # ------------------------------------------------------------------
    phrase_bars: Dict[int, List[float]] = {}
    for b in bars:
        phrase_bars.setdefault(int(b // 2.0), []).append(b)

    prev_phrase_heavy_chord = False
    for p_idx in sorted(phrase_bars.keys()):
        p_bs = phrase_bars[p_idx]
        b_start_int = p_idx * 2
        in_buildup_phrase = (b_start_int in bu_set) or ((b_start_int + 1) in bu_set)
        if in_buildup_phrase:
            stats["buildup_protected"] += sum(1 for b in p_bs if len(groups[b]) >= 2)
            prev_phrase_heavy_chord = False
            continue
        chord_cnt = sum(1 for b in p_bs if len(groups[b]) >= 2)
        chord_ratio = chord_cnt / max(1, len(p_bs))
        # 保守触发：仅当连续两个 2 小节都是高频复读双押（>=8处且占比>=45%，典型2-1-2-1洗脑循环）才降级，
        # 避免误砍含 1/16 旋律交互的 Drop 正常强拍双押
        is_heavy = (chord_cnt >= 8 and chord_ratio >= 0.45)
        if is_heavy and prev_phrase_heavy_chord:
            # 连续第 2 个高双押 2 小节：切换为纯粹单键流畅键盘流（只留该 2 小节开头第 1 拍重音或 Hold/3押）
            first_b = p_bs[0]
            for b in p_bs:
                evs = groups[b]
                has_hold = any(e["type_id"] == 2 for e in evs)
                if len(evs) == 2 and not has_hold and b > first_b + 0.05:
                    groups[b] = evs[:1]
                    stats["broken_2121_chords"] += 1
            prev_phrase_heavy_chord = False
        else:
            prev_phrase_heavy_chord = is_heavy

    # ------------------------------------------------------------------
    # Pass 2: 微观严格 2-1-2-1 / 2-2-2-2 兜底清扫
    # ------------------------------------------------------------------
    alt_streak = 0
    chord_run = 0
    prev_sz = 0
    prev_b = -9.0
    relief_until_bar = -1.0

    for b in bars:
        evs = groups[b]
        sz = len(evs)
        dt = b - prev_b
        has_hold = any(e["type_id"] == 2 for e in evs)

        # Build-Up 蓄力小节严格保护连续双押对拍/加速，不触发微观拆双押
        if int(b) in bu_set:
            prev_sz = sz
            prev_b = b
            alt_streak = 0
            chord_run = 0
            continue

        # 处于变奏窗口内：只保留小节首 0.0 重音双押，其余双押降为流畅单键（不再保留 0.5 防止变相2121）
        if b < relief_until_bar - 1e-4:
            if sz == 2 and not has_hold:
                frac = b - int(b)
                if abs(frac) >= 0.02:
                    groups[b] = evs[:1]
                    sz = 1
                    stats["broken_2121_chords"] += 1
            prev_sz = sz
            prev_b = b
            alt_streak = 0
            chord_run = 0
            continue

        if dt <= 0.30 and sz in (1, 2) and prev_sz in (1, 2) and sz != prev_sz:
            alt_streak += 1
        elif dt <= 0.30 and sz in (1, 2):
            alt_streak = 1
        else:
            alt_streak = 0

        if dt <= 0.30 and sz >= 2:
            chord_run += 1
        else:
            chord_run = 0

        if alt_streak >= max_alt_streak:
            relief_until_bar = b + 2.0
            alt_streak = 0
            if sz == 2 and not has_hold:
                groups[b] = evs[:1]
                sz = 1
                stats["broken_2121_chords"] += 1
        elif chord_run >= max_chord_run and sz == 2 and not has_hold:
            groups[b] = evs[:1]
            sz = 1
            stats["broken_2222_chords"] += 1
            relief_until_bar = b + 1.5
            chord_run = 0

        prev_sz = sz
        prev_b = b

    out: List[Dict] = []
    for b in bars:
        evs = groups[b]
        for idx, e in enumerate(evs):
            e["chord_size"] = len(evs)
            e["chord_idx"] = idx
            out.append(e)
    return out, stats


def apply_human_charting_polish(
    front_events: List[Dict],
    left_events: List[Dict],
    right_events: List[Dict],
    stem_feats_raw: Optional[np.ndarray] = None,
    mert_feats: Optional[np.ndarray] = None,
    grid_div: int = 48,
    left_region: str = "PAD",
    right_region: str = "PAD",
) -> Tuple[List[Dict], Dict[str, int]]:
    """V1.2.4 人工谱师手感与宏观结构精修（零重训）：

    1. 全曲跨大段落主题记忆复现（Global Motif Memory）：
       用 2 小节 MERT+Chroma 指纹矩阵检索跨段落重复副歌（相距 >=8 小节，声学相似度 >=0.91，节奏 Jaccard >=0.72），
       将前半曲标志性布局迁移至后半曲并交替做左右镜像变奏，赋予整张谱宏观主题呼应；
    2. 相邻 2 小节重复乐句镜像呼应（Adjacent Mirror Phrase Echo）：
       [b, b+2) 与 [b+2, b+4) 高度一致时做左右镜像；
    3. 大小键重音层次与正侧双押视觉暗示（Dynamic Front Accent Widths）：
       正侧同刻与整/半小节高能重拍温和加宽（1.25 / 1.35 / 1.40），高速流保持 1.0；
    4. 尾奏干净收束（Ending Finale）：
       清理尾奏混响淡出期的零星孤立弱蓝键，避免拖泥带水。
    """
    stats = {
        "global_motif_echoes": 0,
        "mirrored_phrases": 0,
        "mirrored_notes": 0,
        "accent_wide_side": 0,
        "accent_wide_downbeat": 0,
        "ending_strays_pruned": 0,
    }
    if not front_events:
        return front_events, stats

    evs = [dict(e) for e in front_events]
    evs.sort(key=lambda e: (round(float(e["time"]), 5), float(e["pos"])))

    l_times = np.array([float(e["time"]) for e in left_events], dtype=np.float64) if left_events else np.zeros((0,), dtype=np.float64)
    r_times = np.array([float(e["time"]) for e in right_events], dtype=np.float64) if right_events else np.zeros((0,), dtype=np.float64)

    def _side_near(arr: np.ndarray, tb: float, tol: float = 0.03) -> bool:
        if len(arr) == 0:
            return False
        idx = int(np.searchsorted(arr, tb))
        for c in (idx - 1, idx):
            if 0 <= c < len(arr) and abs(float(arr[c]) - tb) <= tol:
                return True
        return False

    def _rel_map(idxs: List[int], base_b: float) -> Dict[float, List[int]]:
        mp: Dict[float, List[int]] = {}
        for idx in idxs:
            rel = round((float(evs[idx]["time"]) - base_b) * 48.0) / 48.0
            mp.setdefault(rel, []).append(idx)
        return mp

    def _try_transfer_phrase(p_src: List[int], b_src: float, p_dst: List[int], b_dst: float, mirror: bool) -> int:
        m1 = _rel_map(p_src, b_src)
        m2 = _rel_map(p_dst, b_dst)
        k1, k2 = set(m1.keys()), set(m2.keys())
        inter = k1 & k2
        union = k1 | k2
        if not union or (len(inter) / len(union)) < 0.72:
            return 0
        proposals: List[Tuple[int, float]] = []
        for rel in sorted(inter):
            g1, g2 = m1[rel], m2[rel]
            if len(g1) != len(g2):
                continue
            g1_s = sorted(g1, key=lambda idx: float(evs[idx]["pos"]))
            g2_s = sorted(g2, key=lambda idx: float(evs[idx]["pos"]), reverse=mirror)
            for i1, i2 in zip(g1_s, g2_s):
                if str(evs[i1]["type"]).upper() != str(evs[i2]["type"]).upper():
                    continue
                w1 = float(evs[i1].get("wid", 1.0))
                w2 = float(evs[i2].get("wid", 1.0))
                c1 = float(evs[i1]["pos"]) + 0.5 * w1
                c_new = (5.0 - c1) if mirror else c1
                c_new = float(np.clip(c_new, 0.5 * w2, 5.0 - 0.5 * w2))
                t2 = float(evs[i2]["time"])
                hl = (left_region == "MIXER") and _side_near(l_times, t2, 0.075)
                hr = (right_region == "MIXER") and _side_near(r_times, t2, 0.075)
                if (hl and not hr and c_new < 1.65) or (hr and not hl and c_new > 3.35):
                    return 0
                proposals.append((i2, round(c_new - 0.5 * w2, 4)))
        if len(proposals) < 5:
            return 0
        for i2, new_p in proposals:
            evs[i2]["pos"] = new_p
        return len(proposals)

    # ------------------------------------------------------------------
    # 1A. 全曲跨大段落主题记忆复现（Global Motif Memory: 相距 >=8 小节）
    # ------------------------------------------------------------------
    if stem_feats_raw is not None and len(stem_feats_raw) >= grid_div * 4:
        t_len = stem_feats_raw.shape[0]
        ch = 0.65 * stem_feats_raw[:, 3, 66:78].astype(np.float32) + 0.35 * stem_feats_raw[:, 2, 66:78].astype(np.float32)
        max_bar = int(math.ceil(max(float(e["time"]) for e in evs)))
        has_mert = mert_feats is not None and len(mert_feats) >= grid_div * 4

        phrase_starts = list(range(0, max(0, max_bar - 1), 2))
        p_idxs_map: Dict[int, List[int]] = {}
        p_fp_map: Dict[int, np.ndarray] = {}
        for pb in phrase_starts:
            st_p, ed_p = pb * grid_div, min(t_len, (pb + 2) * grid_div)
            if (ed_p - st_p) < grid_div * 2:
                continue
            idxs = [i for i, e in enumerate(evs) if pb - 1e-4 <= float(e["time"]) < pb + 2.0 - 1e-4]
            if not (6 <= len(idxs) <= 36):
                continue
            p_idxs_map[pb] = idxs
            # 构造 2 小节拼接指纹（降采样 8 拍 Chroma + 可选 4 段 MERT 均值）
            ch_blk = ch[st_p:ed_p].reshape(8, -1, 12).mean(axis=1).reshape(-1)
            ch_blk = ch_blk / (float(np.linalg.norm(ch_blk)) + 1e-6)
            if has_mert and ed_p <= len(mert_feats):
                m_blk = mert_feats[st_p:ed_p].reshape(4, -1, mert_feats.shape[-1]).mean(axis=1).reshape(-1).astype(np.float32)
                m_blk = m_blk / (float(np.linalg.norm(m_blk)) + 1e-6)
                fp = np.concatenate([0.55 * ch_blk, 0.45 * m_blk], axis=0)
            else:
                fp = ch_blk
            p_fp_map[pb] = fp / (float(np.linalg.norm(fp)) + 1e-6)

        global_transferred = set()
        echo_toggle = 0
        for pb2 in sorted(p_fp_map.keys()):
            if pb2 < 8:
                continue
            best_src = None
            best_sim = 0.91
            v2 = p_fp_map[pb2]
            for pb1 in sorted(p_fp_map.keys()):
                if pb2 - pb1 < 8:
                    break
                sim = float(np.dot(p_fp_map[pb1], v2))
                if sim > best_sim:
                    best_sim = sim
                    best_src = pb1
            if best_src is not None:
                # 偶数次做左右镜像变奏，奇数次忠实复现（增强跨段落记忆点）
                use_mirror = (echo_toggle % 2 == 0)
                moved = _try_transfer_phrase(p_idxs_map[best_src], float(best_src), p_idxs_map[pb2], float(pb2), mirror=use_mirror)
                if moved > 0:
                    stats["global_motif_echoes"] += 1
                    stats["mirrored_notes"] += moved
                    global_transferred.add(pb2)
                    echo_toggle += 1

        # ------------------------------------------------------------------
        # 1B. 相邻 2 小节重复乐句镜像呼应（[b, b+2) -> [b+2, b+4)）
        # ------------------------------------------------------------------
        b = 0
        while b + 4 <= max_bar:
            if (b + 2) in global_transferred:
                b += 2
                continue
            st1, ed1 = b * grid_div, min(t_len, (b + 2) * grid_div)
            st2, ed2 = (b + 2) * grid_div, min(t_len, (b + 4) * grid_div)
            if (ed1 - st1) < grid_div * 2 or (ed2 - st2) < grid_div * 2:
                b += 2
                continue
            v1 = ch[st1:ed1].reshape(-1)
            v2 = ch[st2:ed2].reshape(-1)
            sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
            if sim < 0.84:
                b += 2
                continue
            p1_idxs = [i for i, e in enumerate(evs) if b - 1e-4 <= float(e["time"]) < b + 2.0 - 1e-4]
            p2_idxs = [i for i, e in enumerate(evs) if b + 2.0 - 1e-4 <= float(e["time"]) < b + 4.0 - 1e-4]
            if not (6 <= len(p1_idxs) <= 32 and 6 <= len(p2_idxs) <= 32):
                b += 2
                continue
            moved = _try_transfer_phrase(p1_idxs, float(b), p2_idxs, float(b + 2), mirror=True)
            if moved > 0:
                stats["mirrored_phrases"] += 1
                stats["mirrored_notes"] += moved
                b += 4
                continue
            b += 2

    # ------------------------------------------------------------------
    # 1C. 尾奏干净收束（Ending Finale：剔除混响淡出期的零星孤立弱蓝键）
    # ------------------------------------------------------------------
    if stem_feats_raw is not None and len(stem_feats_raw) >= grid_div * 8 and len(evs) >= 16:
        rms_all_e = stem_feats_raw[:, :, 65].mean(axis=1).astype(np.float32)
        p90_e = max(float(np.percentile(rms_all_e, 90)), 1e-4)
        last_bar_f = float(evs[-1]["time"])
        while len(evs) >= 8:
            tail_ev = evs[-1]
            tb_tail = float(tail_ev["time"])
            if (last_bar_f - tb_tail) > 1.5 or str(tail_ev["type"]).upper() != "NORMAL":
                break
            dt_prev = tb_tail - float(evs[-2]["time"])
            st_tail = int(np.clip(round(tb_tail * grid_div), 0, len(rms_all_e) - 1))
            if dt_prev >= 0.35 and float(rms_all_e[st_tail]) < 0.22 * p90_e:
                evs.pop()
                stats["ending_strays_pruned"] += 1
            else:
                break

    # ------------------------------------------------------------------
    # 2. 大小键重音层次与正侧双押视觉暗示（目标全谱宽蓝键 ~8~13%）
    # ------------------------------------------------------------------
    tap_idxs = [i for i, e in enumerate(evs) if str(e["type"]).upper() == "NORMAL"]
    if not tap_idxs:
        return evs, stats

    # 估算全曲能量分位，识别真正的重音整拍/半拍
    rms_all = None
    rms_p70 = 0.0
    if stem_feats_raw is not None and len(stem_feats_raw) > 0:
        rms_all = stem_feats_raw[:, :, 65].mean(axis=1).astype(np.float32)
        rms_p70 = float(np.percentile(rms_all, 70))

    # 建同拍索引防加宽后撞兄弟键或撞活跃黄条
    by_t: Dict[float, List[int]] = {}
    for idx, e in enumerate(evs):
        by_t.setdefault(round(float(e["time"]), 4), []).append(idx)

    def _can_widen(idx_self: int, new_w: float) -> Optional[float]:
        ev = evs[idx_self]
        tb = float(ev["time"])
        old_w = float(ev.get("wid", 1.0))
        c = float(ev["pos"]) + 0.5 * old_w
        cand_p = round(float(np.clip(c - 0.5 * new_w, 0.0, 5.0 - new_w)), 4)
        for j, o in enumerate(evs):
            if j == idx_self:
                continue
            ot = float(o["time"])
            oe = float(o.get("end_time", ot))
            is_h = str(o["type"]).upper() == "HOLD"
            if abs(ot - tb) <= 0.015 or (is_h and (ot - 0.015) <= tb <= (oe + 0.045)):
                op = float(o["pos"])
                ow = float(o.get("wid", 1.0))
                if max(cand_p, op - 0.06) < min(cand_p + new_w, op + ow + 0.06):
                    return None
        return cand_p

    # 统计每个蓝键是否处于高速 1/16 连打流中（高速流保持 wid=1.0 清爽读谱）
    tap_times = np.array([float(evs[i]["time"]) for i in tap_idxs], dtype=np.float64)
    in_fast_stream = set()
    for ti, idx in enumerate(tap_idxs):
        dt_prev = (tap_times[ti] - tap_times[ti - 1]) if ti > 0 else 9.9
        dt_next = (tap_times[ti + 1] - tap_times[ti]) if ti + 1 < len(tap_idxs) else 9.9
        if dt_prev <= 0.075 and dt_next <= 0.075:
            in_fast_stream.add(idx)

    max_wide = max(4, int(round(len(tap_idxs) * 0.13)))
    widened = 0
    for idx in tap_idxs:
        if widened >= max_wide:
            break
        if idx in in_fast_stream:
            continue
        ev = evs[idx]
        if float(ev.get("wid", 1.0)) > 1.10:
            continue
        tb = float(ev["time"])
        same_t = by_t.get(round(tb, 4), [idx])
        if len(same_t) > 1:
            continue  # 多押保持标准宽度，专注单蓝键重音与正侧双押暗示

        on_bar = abs(tb - round(tb)) < 0.025
        on_half = abs(tb * 2.0 - round(tb * 2.0)) < 0.025
        on_q = abs(tb * 4.0 - round(tb * 4.0)) < 0.025
        has_side_pad = ((left_region == "PAD") and _side_near(l_times, tb, 0.028)) or (
            (right_region == "PAD") and _side_near(r_times, tb, 0.028)
        )
        has_side_any = _side_near(l_times, tb, 0.028) or _side_near(r_times, tb, 0.028)

        target_w = None
        kind = None
        if has_side_pad and on_q:
            # 正面单键 + 侧面 PAD 同刻：用 1.35 宽蓝键做「正侧双押」视觉暗示
            target_w = 1.35
            kind = "side"
        elif on_bar and (has_side_any or (rms_all is not None and float(rms_all[int(np.clip(round(tb * grid_div), 0, len(rms_all) - 1))]) >= rms_p70)):
            # 整小节头强重音：1.40 宽键建立清晰乐句边界
            target_w = 1.40
            kind = "downbeat"
        elif on_half and rms_all is not None and float(rms_all[int(np.clip(round(tb * grid_div), 0, len(rms_all) - 1))]) >= rms_p70 * 1.08:
            # 高能半小节重拍：1.25 轻重音层次
            target_w = 1.25
            kind = "downbeat"

        if target_w is not None:
            cand_p = _can_widen(idx, target_w)
            if cand_p is not None:
                ev["wid"] = target_w
                ev["pos"] = cand_p
                widened += 1
                if kind == "side":
                    stats["accent_wide_side"] += 1
                else:
                    stats["accent_wide_downbeat"] += 1

    return evs, stats


def polish_front_holds(
    face_events: List[Dict],
    bpm: float = 160.0,
) -> Tuple[List[Dict], Dict[str, int]]:
    """V1.2.3 正面 HOLD 人类化精修（对齐 199 张人工高口碑谱习惯，零重训）：

    1. 对称双黄条镜像排版与视觉加宽：同起同落的双黄条自动校准为严格左右镜像对称（如 0.75/4.25 或 1.15/3.85），
       并适度加宽至 wid=1.2~1.3 增强爆发感，彻底告别 0.50+2.70 歪斜双黄条；
    2. 破除过载单手陪打与长押同位纵连：
       - 若一根单手黄条期间另一只手被迫打 >=4 颗高速 1/16 蓝键流（高速曲极度别扭），自动提前收尾或转蓝释放双手；
       - 若长条期间异手出现连续同位复读蓝键（如连续 3~4 颗全砸在 c=1.9），在空闲半屏内平滑错开落点消除单手硬纵连；
    3. 长押连环接力节制：连续 >=3 根紧邻单手陪打长押接力时，将中段偏短的一根优雅转回蓝键制造呼吸感；
    4. 长条外侧舒适锚定：带陪打的长黄条若挤在屏幕正中挤压另一只手，向所属外侧安全微调留足陪打空间。
    """
    stats = {
        "double_holds_symmetrized": 0,
        "overloaded_holds_relieved": 0,
        "hold_accomp_jacks_broken": 0,
        "relay_holds_broken": 0,
        "hold_anchors_tidied": 0,
    }
    if not face_events:
        return face_events, stats

    evs = [dict(e) for e in face_events]
    evs.sort(key=lambda e: (round(float(e["time"]), 5), float(e["pos"])))
    sec_per_bar = 240.0 / max(float(bpm), 60.0)
    min_phys_bar = max(0.125, round(np.ceil((0.145 / sec_per_bar) * 16.0) / 16.0, 6))

    # 1. 对称双黄条镜像排版（同起 <=0.015 小节的两根 HOLD）
    hold_idxs = [i for i, e in enumerate(evs) if str(e["type"]).upper() == "HOLD"]
    paired_hold = set()
    for ii in range(len(hold_idxs)):
        i1 = hold_idxs[ii]
        if i1 in paired_hold:
            continue
        t1 = float(evs[i1]["time"])
        same_t = [i1]
        for jj in range(ii + 1, len(hold_idxs)):
            i2 = hold_idxs[jj]
            if abs(float(evs[i2]["time"]) - t1) <= 0.015:
                same_t.append(i2)
            else:
                break
        if len(same_t) == 2:
            a, b = same_t
            paired_hold.add(a)
            paired_hold.add(b)
            # 统一尾端（取两者中位/偏短防过长）
            et_sync = round(min(float(evs[a].get("end_time", t1)), float(evs[b].get("end_time", t1))), 6)
            if et_sync <= t1 + 0.06:
                et_sync = round(max(float(evs[a].get("end_time", t1)), float(evs[b].get("end_time", t1))), 6)
            evs[a]["end_time"] = et_sync
            evs[b]["end_time"] = et_sync

            ca = float(evs[a]["pos"]) + 0.5 * float(evs[a].get("wid", 1.0))
            cb = float(evs[b]["pos"]) + 0.5 * float(evs[b].get("wid", 1.0))
            lo_idx, hi_idx = (a, b) if ca <= cb else (b, a)
            span = abs(cb - ca)
            is_downbeat = abs((t1 * 2.0) - round(t1 * 2.0)) < 0.03
            wid_dh = 1.3 if is_downbeat else 1.2
            if span >= 2.55 or is_downbeat:
                cl, cr = 0.75, 4.25
            elif span >= 1.55:
                cl, cr = 1.15, 3.85
            else:
                cl, cr = 1.55, 3.45
            evs[lo_idx]["wid"] = wid_dh
            evs[hi_idx]["wid"] = wid_dh
            evs[lo_idx]["pos"] = round(float(np.clip(cl - 0.5 * wid_dh, 0.0, 5.0 - wid_dh)), 4)
            evs[hi_idx]["pos"] = round(float(np.clip(cr - 0.5 * wid_dh, 0.0, 5.0 - wid_dh)), 4)
            stats["double_holds_symmetrized"] += 1

    # 2. 破除过载单手陪打 + 消除长条期间异手同位硬纵连
    for i in hold_idxs:
        if i in paired_hold or str(evs[i]["type"]).upper() != "HOLD":
            continue
        h = evs[i]
        hs = float(h["time"])
        he = float(h.get("end_time", hs))
        if he <= hs + 1e-4:
            continue
        hw = float(h.get("wid", 1.0))
        hc = float(h["pos"]) + 0.5 * hw

        # 收集严格落在黄条持续体内的所有陪打音符
        mid_idxs = [
            j for j, o in enumerate(evs)
            if j != i and (hs + 0.020) < float(o["time"]) < (he - 0.015)
        ]
        if not mid_idxs:
            continue

        # 2A. 若陪打中出现高速 1/16+ 蓝键流（>=3 颗且相邻间隔 <=0.09 小节，或高速曲 >=4 颗陪打），释放长条让双手去打！
        fast_mid = [
            k for k in range(1, len(mid_idxs))
            if (float(evs[mid_idxs[k]]["time"]) - float(evs[mid_idxs[k - 1]]["time"])) <= 0.095
            and str(evs[mid_idxs[k]]["type"]).upper() == "NORMAL"
        ]
        is_overloaded = (len(fast_mid) >= 3) or (bpm >= 170.0 and len(mid_idxs) >= 5)
        if is_overloaded:
            # 找到高速流开始位置，尝试在高速流之前优雅收尾，否则直接转干净蓝键
            first_fast_t = float(evs[mid_idxs[fast_mid[0] - 1]]["time"]) if fast_mid else float(evs[mid_idxs[2]]["time"])
            new_ed = round(np.floor((first_fast_t - 0.0625) * 16.0 + 1e-4) / 16.0, 6)
            if (new_ed - hs) >= min_phys_bar - 1e-4:
                h["end_time"] = new_ed
            else:
                h["type"] = "NORMAL"
                h["end_time"] = hs
            stats["overloaded_holds_relieved"] += 1
            continue

        # 2B. 若长条本身挤在偏中位置（1.65 <= hc <= 3.35）且有陪打，向远离陪打平均重心的一侧外移留足空间
        mid_cs = [float(evs[j]["pos"]) + 0.5 * float(evs[j].get("wid", 1.0)) for j in mid_idxs]
        mean_mc = float(np.mean(mid_cs))
        if 1.55 <= hc <= 3.45 and (he - hs) >= 0.30:
            target_c = 0.85 if mean_mc >= hc else 4.15
            cand_p = round(float(np.clip(target_c - 0.5 * hw, 0.0, 5.0 - hw)), 4)
            # 确认不撞同拍兄弟键或陪打键
            clash = any(
                (abs(float(o["time"]) - hs) <= 0.015 or (hs < float(o["time"]) < he + 0.04))
                and max(cand_p, float(o["pos"]) - 0.12) < min(cand_p + hw, float(o["pos"]) + float(o.get("wid", 1.0)) + 0.12)
                for k, o in enumerate(evs) if k != i
            )
            if not clash:
                h["pos"] = cand_p
                hc = cand_p + 0.5 * hw
                stats["hold_anchors_tidied"] += 1

        # 2C. 消除长条期间异手连续同位纵连（如 @1.9, @1.9, @1.9 连续 >=2 次同位打桩）
        mid_taps = [j for j in mid_idxs if str(evs[j]["type"]).upper() == "NORMAL"]
        free_lo = (hc + 0.5 * hw + 0.65) if hc < 2.5 else 0.55
        free_hi = 4.45 if hc < 2.5 else (hc - 0.5 * hw - 0.65)
        if len(mid_taps) >= 2 and (free_hi - free_lo) >= 0.85:
            prev_c = float(evs[mid_taps[0]]["pos"]) + 0.5 * float(evs[mid_taps[0]].get("wid", 1.0))
            for k in range(1, len(mid_taps)):
                j = mid_taps[k]
                ow = float(evs[j].get("wid", 1.0))
                oc = float(evs[j]["pos"]) + 0.5 * ow
                if abs(oc - prev_c) < 0.35:
                    # 推向空闲半屏另一端，形成顺手单手小摆动
                    alt_c = (free_lo + 0.25 * (free_hi - free_lo)) if prev_c > 0.5 * (free_lo + free_hi) else (free_lo + 0.78 * (free_hi - free_lo))
                    alt_p = round(float(np.clip(alt_c - 0.5 * ow, 0.0, 5.0 - ow)), 4)
                    # 不撞同拍兄弟
                    sib_hit = any(
                        m != j and abs(float(evs[m]["time"]) - float(evs[j]["time"])) <= 0.015
                        and max(alt_p, float(evs[m]["pos"]) - 0.08) < min(alt_p + ow, float(evs[m]["pos"]) + float(evs[m].get("wid", 1.0)) + 0.08)
                        for m in range(len(evs))
                    )
                    if not sib_hit:
                        evs[j]["pos"] = alt_p
                        oc = alt_p + 0.5 * ow
                        stats["hold_accomp_jacks_broken"] += 1
                prev_c = oc

    # 3. 节制连续单手长押接力（>=3 根间隔 <=0.14 小节的单黄条连环接力时，释放第 3 根转干净蓝键）
    single_holds = [i for i in hold_idxs if i not in paired_hold and str(evs[i]["type"]).upper() == "HOLD"]
    streak = 1
    for k in range(1, len(single_holds)):
        prev_h = evs[single_holds[k - 1]]
        cur_h = evs[single_holds[k]]
        gap = float(cur_h["time"]) - float(prev_h.get("end_time", prev_h["time"]))
        if -0.02 <= gap <= 0.145:
            streak += 1
            if streak >= 3:
                cur_h["type"] = "NORMAL"
                cur_h["end_time"] = float(cur_h["time"])
                streak = 0
                stats["relay_holds_broken"] += 1
        else:
            streak = 1

    # 4. V1.2.4 全谱终审防高速微纵连（<108ms 2连微纵如 210BPM 71ms/95ms）与 >=3 连快速短纵（<=175ms）：
    #    同时覆盖阶段二、跨段镜像迁移与领地避让后可能偶发的同位粘手纵连，保障实际游玩丝滑不卡手
    norm_idxs = [i for i, e in enumerate(evs) if str(e["type"]).upper() == "NORMAL"]
    if len(norm_idxs) >= 2:
        max_2fast_bar = 0.108 / sec_per_bar
        max_3jack_bar = 0.175 / sec_per_bar
        j_streak = [norm_idxs[0]]
        for k_i in range(1, len(norm_idxs)):
            idx_cur = norm_idxs[k_i]
            idx_prev = j_streak[-1]
            dt_b = float(evs[idx_cur]["time"]) - float(evs[idx_prev]["time"])
            c_cur = float(evs[idx_cur]["pos"]) + 0.5 * float(evs[idx_cur].get("wid", 1.0))
            c_prev = float(evs[idx_prev]["pos"]) + 0.5 * float(evs[idx_prev].get("wid", 1.0))
            is_fast_2jack = (0.012 < dt_b <= max_2fast_bar) and (abs(c_cur - c_prev) <= 0.50)
            is_close_cont = (0.012 < dt_b <= max_3jack_bar) and (abs(c_cur - c_prev) <= 0.42)
            if is_close_cont:
                j_streak.append(idx_cur)
            else:
                j_streak = [idx_cur]

            if is_fast_2jack or len(j_streak) >= 3:
                ev_j = evs[idx_cur]
                wj = float(ev_j.get("wid", 1.0))
                tj = float(ev_j["time"])
                shifts = (-1.1, 1.1, -1.5, 1.5, -0.8, 0.8) if c_cur >= 2.5 else (1.1, -1.1, 1.5, -1.5, 0.8, -0.8)
                for dx in shifts:
                    cand_c = float(np.clip(c_cur + dx, 0.5 * wj, 5.0 - 0.5 * wj))
                    if abs(cand_c - c_prev) < 0.65:
                        continue
                    cand_p = round(round((cand_c - 0.5 * wj) * 10.0) / 10.0, 4)
                    clash = any(
                        m != idx_cur
                        and (
                            abs(float(evs[m]["time"]) - tj) <= 0.015
                            or (str(evs[m]["type"]).upper() == "HOLD" and float(evs[m]["time"]) - 0.015 <= tj <= float(evs[m].get("end_time", evs[m]["time"])) + 0.045)
                        )
                        and max(cand_p, float(evs[m]["pos"]) - 0.06) < min(cand_p + wj, float(evs[m]["pos"]) + float(evs[m].get("wid", 1.0)) + 0.06)
                        for m in range(len(evs))
                    )
                    if not clash:
                        ev_j["pos"] = cand_p
                        j_streak = [idx_cur]
                        stats["hold_accomp_jacks_broken"] += 1
                        break

    return evs, stats


def guard_hold_tail_clearance(
    face_events: List[Dict],
    min_clearance_bar: float = 0.0625,
    min_hold_bar: float = 0.125,
    bpm: float = 160.0,
) -> Tuple[List[Dict], Dict[str, int]]:
    """长条防嵌套 + 分手型尾判清场 + 蚊子腿无条件清扫 + 黄条体横向防碰撞四重守护。

    阶段 1（反嵌套黄条）：允许同起同落的对称双长条，严禁交错嵌套长条；
    阶段 2（V1.2.3 尊重无尾判的分手型清场）：
      - Dynamix 没有尾判，仅当后续音符在同手/同轨（|Δcenter| < 1.65）、或多押重拍、或本条为双黄条时，
        才要求尾后留足 1/16 抬手间隙；异手在屏幕另一侧接拍时允许黄条完整拉满整拍（0.25/0.5/1.0）！
      - 无条件清理残余 < min_hold_bar（按 BPM 保证 >=145ms，慢曲弱拍短切分除外）的蚊子腿短黄条；
    阶段 3（黄条体横向防碰撞兜底）：数学保证全谱零黄条体横向重叠。
    """
    stats = {
        "nested_holds_fixed": 0,
        "hold_tails_trimmed": 0,
        "short_holds_to_tap": 0,
        "hold_body_overlaps_fixed": 0,
    }
    if not face_events:
        return face_events, stats

    evs = [dict(e) for e in face_events]
    sec_per_bar = 240.0 / max(float(bpm), 60.0)
    eff_min_hold = max(min_hold_bar, round(np.ceil((0.145 / sec_per_bar) * 16.0) / 16.0, 6))

    # 阶段 1：按起始时间顺序严查并消除所有交错嵌套长条（黄条里塞黄条）
    hold_indices = sorted(
        [i for i, e in enumerate(evs) if str(e["type"]).upper() == "HOLD" and float(e.get("end_time", e["time"])) > float(e["time"]) + 1e-4],
        key=lambda idx: (float(evs[idx]["time"]), float(evs[idx].get("end_time", evs[idx]["time"]))),
    )
    active_holds: List[int] = []
    for idx in hold_indices:
        cur = evs[idx]
        cur_st = float(cur["time"])
        active_holds = [
            ai for ai in active_holds
            if str(evs[ai]["type"]).upper() == "HOLD"
            and float(evs[ai].get("end_time", evs[ai]["time"])) + min_clearance_bar - 1e-4 > cur_st
        ]
        staggered = [ai for ai in active_holds if abs(cur_st - float(evs[ai]["time"])) > 0.015]
        if staggered:
            can_trim_all = all(
                (round(np.floor((cur_st - min_clearance_bar) * 16.0 + 1e-4) / 16.0, 6) - float(evs[ai]["time"])) >= eff_min_hold - 1e-4
                for ai in staggered
            )
            if can_trim_all:
                new_prev_ed = round(np.floor((cur_st - min_clearance_bar) * 16.0 + 1e-4) / 16.0, 6)
                for ai in staggered:
                    evs[ai]["end_time"] = new_prev_ed
                    stats["nested_holds_fixed"] += 1
                active_holds = [ai for ai in active_holds if ai not in staggered]
                active_holds.append(idx)
            else:
                cur["type"] = "NORMAL"
                cur["end_time"] = cur_st
                stats["nested_holds_fixed"] += 1
                stats["short_holds_to_tap"] += 1
        else:
            active_holds.append(idx)

    # 预统计各拍点的多押数与双黄条集合，用于阶段 2 分手型尾判清场
    chord_cnt_by_t: Dict[float, int] = {}
    double_hold_set = set()
    for i, e in enumerate(evs):
        k_t = round(float(e["time"]), 4)
        chord_cnt_by_t[k_t] = chord_cnt_by_t.get(k_t, 0) + 1
    for i, h in enumerate(evs):
        if str(h["type"]).upper() == "HOLD":
            if any(j != i and str(evs[j]["type"]).upper() == "HOLD" and abs(float(evs[j]["time"]) - float(h["time"])) <= 0.015 for j in range(len(evs))):
                double_hold_set.add(i)

    # 阶段 2：分手型尾判清场 + 无条件蚊子腿短黄条清扫
    for i, h in enumerate(evs):
        if str(h["type"]).upper() != "HOLD":
            continue
        st = float(h["time"])
        ed = float(h.get("end_time", st))
        hc = float(h["pos"]) + 0.5 * float(h.get("wid", 1.0))
        is_dbl_h = i in double_hold_set

        # 允许慢曲弱拍反拍短切分黄条短至 1/16（仅当紧接下一拍有音符），其余严格要求 >= eff_min_hold
        is_valid_pickup = (
            bpm <= 145.0
            and abs((st * 8.0) - round(st * 8.0)) < 0.04
            and abs((st * 4.0) - round(st * 4.0)) > 0.10
            and any(j != i and 0.01 <= (float(o["time"]) - ed) <= 0.10 for j, o in enumerate(evs))
        )
        req_min = 0.0625 if is_valid_pickup else eff_min_hold
        if ed - st < req_min - 1e-4:
            h["type"] = "NORMAL"
            h["end_time"] = st
            stats["short_holds_to_tap"] += 1
            continue

        trimmed = False
        while ed > st + 1e-4:
            conflict_ts = []
            for j, o in enumerate(evs):
                if j == i:
                    continue
                ot = float(o["time"])
                if not ((ed - 0.030) <= ot <= (ed + min_clearance_bar - 1e-4)):
                    continue
                oc = float(o["pos"]) + 0.5 * float(o.get("wid", 1.0))
                o_chord = chord_cnt_by_t.get(round(ot, 4), 1)
                # 仅同手/近轨（|Δc| < 1.65）、多押、或双黄条收尾需要提前 1/16 抬手清场；
                # 异手在另一半屏落键且非同刻撞尾（ot > ed - 0.005）时允许黄条拉满整拍！
                if is_dbl_h or o_chord >= 2 or abs(oc - hc) < 1.65:
                    conflict_ts.append(ot)
            if not conflict_ts:
                break
            earliest_conflict = min(conflict_ts)
            new_ed = earliest_conflict - min_clearance_bar
            new_ed = round(np.floor(new_ed * 16.0 + 1e-4) / 16.0, 6)
            if new_ed >= ed - 1e-4:
                new_ed = round(ed - min_clearance_bar, 6)
            ed = new_ed
            trimmed = True
            if ed - st < req_min - 1e-4:
                h["type"] = "NORMAL"
                h["end_time"] = st
                stats["short_holds_to_tap"] += 1
                trimmed = False
                break
        if trimmed:
            h["end_time"] = ed
            stats["hold_tails_trimmed"] += 1

    # 阶段 3：黄条体横向防碰撞终审（绝不允许任何音符在活跃黄条期间横向插穿黄条体）
    def _boxes_overlap(p1: float, w1: float, p2: float, w2: float, pad: float = 0.0) -> bool:
        return max(p1 - pad, p2) < min(p1 + w1 + pad, p2 + w2) - 1e-5

    for i, e in enumerate(evs):
        et = float(e["time"])
        ee = float(e.get("end_time", et))
        ep = float(e["pos"])
        ew = float(e.get("wid", 1.0))

        # 找出所有在时刻 et（或音符持续期间）处于活跃状态的其他黄条
        blocking_holds = []
        for j, h in enumerate(evs):
            if j == i or str(h["type"]).upper() != "HOLD":
                continue
            hs = float(h["time"])
            he = float(h.get("end_time", hs))
            if he <= hs + 1e-4:
                continue
            if hs - 0.015 <= et <= he + 0.045 or (str(e["type"]).upper() == "HOLD" and max(et, hs) <= min(ee, he) + 0.015):
                blocking_holds.append((j, h))

        if not blocking_holds:
            continue

        # 判断当前横坐标是否与任一活跃黄条存在横向重叠（含 0.06 安全余量防贴边）
        colliding = [
            (j, h) for j, h in blocking_holds
            if _boxes_overlap(float(h["pos"]), float(h.get("wid", 1.0)), ep, ew, pad=0.06)
        ]
        if not colliding:
            continue

        # 收集同拍兄弟音符，确保平移后不撞同拍音符
        siblings = [
            o for k, o in enumerate(evs)
            if k != i and abs(float(o["time"]) - et) <= 0.015
        ]

        # 在 [0.0, 5.0 - ew] 按 0.2 步长搜索距离原位最近、且与全部活跃黄条和同拍兄弟均无碰撞的合法坐标
        max_p = max(0.0, 5.0 - ew)
        grid_cands = [round(x * 0.2, 2) for x in range(int(round(max_p / 0.2)) + 1)]
        best_p = None
        best_dist = 1e9
        for pad_try in (0.18, 0.02):
            for cp in grid_cands:
                if any(_boxes_overlap(float(h["pos"]), float(h.get("wid", 1.0)), cp, ew, pad=pad_try) for _, h in blocking_holds):
                    continue
                if any(_boxes_overlap(float(s["pos"]), float(s.get("wid", 1.0)), cp, ew, pad=0.05) for s in siblings):
                    continue
                d = abs(cp - ep)
                if d < best_dist:
                    best_dist = d
                    best_p = cp
            if best_p is not None:
                break

        if best_p is not None:
            e["pos"] = best_p
            stats["hold_body_overlaps_fixed"] += 1
        else:
            # 极端情形（多押把全屏夹满）：提前安全收尾撞上的旧黄条
            for j, h in colliding:
                hs = float(h["time"])
                new_ed = round(np.floor((et - min_clearance_bar) * 16.0 + 1e-4) / 16.0, 6)
                if new_ed - hs >= min_hold_bar - 1e-4:
                    h["end_time"] = new_ed
                    stats["hold_tails_trimmed"] += 1
                else:
                    h["type"] = "NORMAL"
                    h["end_time"] = hs
                    stats["short_holds_to_tap"] += 1
                stats["hold_body_overlaps_fixed"] += 1

    return evs, stats


def cleanup_chain_sandwiches(
    face_events: List[Dict],
    bpm: float,
    min_chain_run: int = 3,
    max_chain_gap_bar: float = 0.14,
) -> Tuple[List[Dict], Dict[str, int]]:
    """清理「蓝夹红 / 蓝红交替三明治」与孤立散红键，确保红键只以连贯滑键流出现。

    1. 顺滑连贯修复：若单颗蓝键夹在高速连续红滑键正中间（同手滑轨路径内），同化为红键使滑键完整；
    2. 孤立散红转蓝：长度 < min_chain_run（默认3颗）或相邻时间间隔 > max_chain_gap_bar / 跨度过大的散红，
       统一转回干净蓝 Tap（NORMAL），彻底根治 蓝→红→蓝→红 交替难绷手感。
    """
    stats = {"stray_red_to_blue": 0, "sandwich_blue_to_red": 0}
    if not face_events:
        return face_events, stats

    # 按时间排序（同拍一起看）
    evs = [dict(e) for e in face_events]
    n = len(evs)

    # 先按同拍聚类，标记每拍是不是纯单颗 CHAIN
    groups: List[List[int]] = []
    for i, e in enumerate(evs):
        if not groups or abs(e["time"] - evs[groups[-1][0]]["time"]) > 0.008:
            groups.append([i])
        else:
            groups[-1].append(i)

    # 1. 修复「红→蓝→红」单颗夹心蓝（仅当该蓝键是单键、与前后红键紧贴且坐标在滑轨顺滑路径内）
    for gi in range(1, len(groups) - 1):
        idxs = groups[gi]
        if len(idxs) != 1:
            continue
        cur = evs[idxs[0]]
        if cur["type"] != "NORMAL":
            continue
        prev_g = [evs[k] for k in groups[gi - 1]]
        next_g = [evs[k] for k in groups[gi + 1]]
        prev_reds = [x for x in prev_g if x["type"] == "CHAIN"]
        next_reds = [x for x in next_g if x["type"] == "CHAIN"]
        if not prev_reds or not next_reds:
            continue
        dt1 = cur["time"] - prev_reds[0]["time"]
        dt2 = next_reds[0]["time"] - cur["time"]
        if dt1 <= max_chain_gap_bar and dt2 <= max_chain_gap_bar:
            # 找最接近当前位置的左右红键，若在顺滑滑动路径内（间距 <= 1.6）则同化为 CHAIN
            p_near = min(prev_reds, key=lambda x: abs(x["pos"] - cur["pos"]))
            n_near = min(next_reds, key=lambda x: abs(x["pos"] - cur["pos"]))
            if abs(cur["pos"] - p_near["pos"]) <= 1.6 and abs(n_near["pos"] - cur["pos"]) <= 1.6:
                cur["type"] = "CHAIN"
                stats["sandwich_blue_to_red"] += 1

    # 2. 按「相邻拍点 + 空间滑轨连续性」追踪真正连贯无打断的红滑键链：
    #    - 绝不跨越中间的蓝键强行连链；
    #    - 若为极高速 1/32 滑轨（dt_sec < 0.055s，如 210 BPM 下 35.7ms），绝不因某一步排键横跳就把
    #      35ms 红滑键强行降级成反人类 35ms 蓝 Tap，而是整段保持 CHAIN 并顺滑校正横坐标轨迹！
    #    - 普通速度下若两颗红键横向瞬间跨屏跳变（|dx| > 1.8）则断开重计；
    #    - 凡是连续连贯红拍数 < min_chain_run（默认3颗）的普通速度散红原地转回蓝 NORMAL。
    sec_per_bar = 60.0 / (max(bpm, 60.0) / 4.0)
    gi = 0
    num_g = len(groups)
    while gi < num_g:
        g_idxs = groups[gi]
        cur_reds = [evs[k] for k in g_idxs if evs[k]["type"] == "CHAIN"]
        if not cur_reds:
            gi += 1
            continue
        run_groups = [gi]
        prev_reds = cur_reds
        gj = gi + 1
        has_fast_32 = False
        while gj < num_g:
            prev_t = evs[groups[gj - 1][0]]["time"]
            cur_t = evs[groups[gj][0]]["time"]
            dt_bar = cur_t - prev_t
            dt_sec = dt_bar * sec_per_bar
            next_reds = [evs[k] for k in groups[gj] if evs[k]["type"] == "CHAIN"]
            if dt_bar <= max_chain_gap_bar and next_reds:
                min_dx = min(abs(a["pos"] - b["pos"]) for a in prev_reds for b in next_reds)
                if dt_sec < 0.055:
                    has_fast_32 = True
                    run_groups.append(gj)
                    prev_reds = next_reds
                    gj += 1
                    continue
                if min_dx <= 1.8:
                    run_groups.append(gj)
                    prev_reds = next_reds
                    gj += 1
                    continue
            break
        if len(run_groups) < min_chain_run:
            for g_id in run_groups:
                for k in groups[g_id]:
                    if evs[k]["type"] == "CHAIN":
                        evs[k]["type"] = "NORMAL"
                        stats["stray_red_to_blue"] += 1
        elif has_fast_32:
            # 极高速 1/32 红滑键链：平滑修复中间任何横跳（保证相邻红键 |dx| <= 0.65，一划到底）
            flat_reds = [k for g_id in run_groups for k in groups[g_id] if evs[k]["type"] == "CHAIN"]
            if len(flat_reds) >= 3:
                x0 = float(evs[flat_reds[0]]["pos"])
                dir_s = -1.0 if x0 >= 2.2 else 1.0
                cur_x = x0
                for k_i in range(1, len(flat_reds)):
                    nxt = cur_x + dir_s * 0.50
                    if nxt > 4.0:
                        dir_s = -1.0
                        nxt = cur_x + dir_s * 0.50
                    elif nxt < 0.1:
                        dir_s = 1.0
                        nxt = cur_x + dir_s * 0.50
                    cur_x = float(np.clip(nxt, 0.0, 4.0))
                    evs[flat_reds[k_i]]["pos"] = round(cur_x, 2)
        gi = gj

    # 3. 专项清扫「贴脸静止蓝顶红」：
    #    - 若蓝键后紧贴的 3 颗短红链几乎原地不动（横向跨度 < 0.60），手感是难绷的「点完蓝同位顶红」，转回顺手蓝键；
    #    - 若红链顺势斜向滑开（横向跨度 >= 0.60），则是 Dynamix 经典「蓝起红滑（Tap->Chain 不抬手顺滑带出）」，予以保护！
    for gi in range(1, num_g):
        cur_reds = [k for k in groups[gi] if evs[k]["type"] == "CHAIN"]
        prev_blues = [evs[k] for k in groups[gi - 1] if evs[k]["type"] == "NORMAL"]
        if not cur_reds or not prev_blues:
            continue
        dt = evs[cur_reds[0]]["time"] - prev_blues[0]["time"]
        if 0.005 <= dt <= 0.075:
            # 计算从 gi 开始的连续红链长度与横向跨度
            rlen = 1
            gk = gi + 1
            red_xs = [evs[k]["pos"] for k in cur_reds]
            while gk < num_g and (evs[groups[gk][0]]["time"] - evs[groups[gk - 1][0]]["time"]) <= max_chain_gap_bar:
                g_reds = [k for k in groups[gk] if evs[k]["type"] == "CHAIN"]
                if g_reds:
                    rlen += 1
                    red_xs.extend(evs[k]["pos"] for k in g_reds)
                    gk += 1
                else:
                    break
            chain_span = (max(red_xs) - min(red_xs)) if red_xs else 0.0
            for k in cur_reds:
                if any(abs(evs[k]["pos"] - b["pos"]) <= 0.40 for b in prev_blues) and rlen <= min_chain_run and chain_span < 0.60:
                    for g_id in range(gi, gi + rlen):
                        for m in groups[g_id]:
                            if evs[m]["type"] == "CHAIN":
                                evs[m]["type"] = "NORMAL"
                                stats["stray_red_to_blue"] += 1
                    break

    # 4. 终审收口：
    # 4a) 绝不允许反人类 <52ms（如 210 BPM 1/32 = 35.7ms）连续蓝键 Tap：
    #     - 连续 >=3 颗极速单拍蓝键：保留首颗蓝锚点，其余转为丝滑红滑键 CHAIN 并理顺横坐标；
    #     - 仅 2 颗孤立 <52ms 贴脸蓝键（且后一颗为野 1/32 奇拍）：直接剪除该 1/32 鬼蓝。
    drop_fast_idx = set()
    gi = 0
    while gi < num_g:
        if len(groups[gi]) != 1 or evs[groups[gi][0]]["type"] != "NORMAL":
            gi += 1
            continue
        gj = gi + 1
        while gj < num_g:
            if len(groups[gj]) != 1 or evs[groups[gj][0]]["type"] != "NORMAL":
                break
            dt_sec = (evs[groups[gj][0]]["time"] - evs[groups[gj - 1][0]]["time"]) * sec_per_bar
            if dt_sec < 0.052:
                gj += 1
            else:
                break
        f_len = gj - gi
        if f_len >= 4:
            # 保留首颗蓝键起手，后续 >=3 颗全部转为顺滑红滑链（蓝起红滑，绝不留 35ms 蓝键）
            x0 = float(evs[groups[gi][0]]["pos"])
            dir_s = -1.0 if x0 >= 2.2 else 1.0
            cur_x = x0
            for gk in range(gi + 1, gj):
                ev_r = evs[groups[gk][0]]
                ev_r["type"] = "CHAIN"
                ev_r["wid"] = max(1.0, float(ev_r.get("wid", 1.0)))
                nxt = cur_x + dir_s * 0.55
                if nxt > 4.0:
                    dir_s = -1.0
                    nxt = cur_x + dir_s * 0.55
                elif nxt < 0.1:
                    dir_s = 1.0
                    nxt = cur_x + dir_s * 0.55
                cur_x = float(np.clip(nxt, 0.0, 4.0))
                ev_r["pos"] = round(cur_x, 2)
        elif f_len in (2, 3):
            # 2~3 颗 <52ms 超高速蓝键（不足以成红链）：删掉其中非 1/16 正格的野 1/32 奇拍，恢复人手可打的 1/16！
            for gk in range(gi + 1, gj):
                idx_k = groups[gk][0]
                b_val = float(evs[idx_k]["time"])
                is_on_16 = abs(b_val * 16.0 - round(b_val * 16.0)) < 0.05
                if not is_on_16:
                    drop_fast_idx.add(idx_k)
        gi = gj

    if drop_fast_idx:
        evs = [e for i_e, e in enumerate(evs) if i_e not in drop_fast_idx]
        n = len(evs)

    # 4b) 按单颗音符时间顺序再扫一遍，确保没有任何同拍混杂/截断残留的 1~2 颗短散红漏网
    i = 0
    while i < n:
        if evs[i]["type"] != "CHAIN":
            i += 1
            continue
        j = i + 1
        while j < n and evs[j]["type"] == "CHAIN" and (evs[j]["time"] - evs[j - 1]["time"]) <= max_chain_gap_bar:
            j += 1
        if (j - i) < min_chain_run:
            for k in range(i, j):
                evs[k]["type"] = "NORMAL"
                stats["stray_red_to_blue"] += 1
        i = j

    return evs, stats


def rescue_drop_lead_16ths(
    type_probs: np.ndarray,
    stem_feats_raw: np.ndarray,
    threshold: float,
    difficulty: float,
    grid_div: int = 48,
    midi_other_onset_steps: Optional[set] = None,
) -> Tuple[np.ndarray, set, Dict[str, int]]:
    """高能 Drop 段 Lead/Bass 双证 1/16 奇拍补采（解决 Drop 段被 1/8 鼓组锁死、漏采 Lead 切分问题）。

    仅在目标定数 >= 13.5 且处于高能段落（小节响度排名 >= 50%）的 1/16 奇拍（如 0.0625/0.1875/0.5625/0.9375）触发：
    当 Stage 1 自身已给出明确局部峰（th*0.52 <= p_any < th），且被以下任一独立声学/乐理证据交叉印证时抬过阈值：
    1. ONNX Basic Pitch MIDI `other` 轨在该拍 ±1 格内存在真实旋律音符起音（捕获连奏/滑音 Lead）
    2. Demucs `bass` 轨归一化瞬态 >= 0.65 或 `other` 轨归一化瞬态 >= 0.78（捕获失真电子 Bass 与尖锐 Synth 切分）
    """
    stats = {"drop_lead_16th_rescued": 0, "by_midi_lead": 0, "by_stem_transient": 0}
    rescued_steps: set = set()
    if difficulty < 13.5 or grid_div % 16 != 0:
        return type_probs, rescued_steps, stats

    t_len = min(len(type_probs), len(stem_feats_raw))
    if t_len < grid_div * 4:
        return type_probs, rescued_steps, stats

    x = stem_feats_raw[:t_len].astype(np.float32)
    rms_all = x[:, :, 65].mean(axis=1)
    n_bars = max(1, (t_len + grid_div - 1) // grid_div)
    bar_rms = np.array(
        [float(rms_all[b * grid_div : min(t_len, (b + 1) * grid_div)].mean()) for b in range(n_bars)],
        dtype=np.float32,
    )
    order = np.argsort(np.argsort(bar_rms)).astype(np.float32)
    bar_rank = (order / max(n_bars - 1, 1))[np.clip(np.arange(t_len) // grid_div, 0, n_bars - 1)]

    def _norm_on(arr: np.ndarray) -> np.ndarray:
        sc = max(float(np.percentile(arr, 92)), 0.08)
        return np.clip(arr / sc, 0.0, 2.5)

    bass_on = _norm_on(x[:, 1, 64])
    other_on = _norm_on(x[:, 3, 64])

    out = type_probs.copy()
    p_any = 1.0 - type_probs[:, 0]
    step_16 = grid_div // 16
    step_8 = grid_div // 8
    # 定数越高，允许补采的局部峰下限略微放宽（14.0 -> 0.56*th, 15.0+ -> 0.50*th）
    rel_floor = float(np.clip(0.58 - (difficulty - 13.5) * 0.04, 0.48, 0.58))
    p_floor = threshold * rel_floor
    target_p = min(0.92, threshold + 0.06)
    midi_set = midi_other_onset_steps or set()

    for t in range(step_16, t_len - step_16):
        if (t % step_8) != step_16:
            continue
        if bar_rank[t] < 0.50:
            continue
        pa = float(p_any[t])
        if pa >= threshold or pa < p_floor:
            continue
        # 必须是局部极大值，避免在主拍拖尾上误触发
        if pa < max(float(p_any[t - 1]), float(p_any[t + 1])) - 1e-5:
            continue

        has_midi = any((t + d) in midi_set for d in (-1, 0, 1))
        has_stem = (float(bass_on[t]) >= 0.65) or (float(other_on[t]) >= 0.78)
        if not (has_midi or has_stem):
            continue

        # 保持模型自身的 NORMAL/CHAIN 比例（奇16拍快速切分适度克制 HOLD 避免短碎黄条）
        sub = out[t, 1:4].copy()
        sub[2] *= 0.45
        sub_sum = float(sub.sum())
        if sub_sum <= 1e-6:
            sub = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            sub_sum = 1.0
        out[t, 0] = 1.0 - target_p
        out[t, 1:4] = sub * (target_p / sub_sum)
        rescued_steps.add(t)
        stats["drop_lead_16th_rescued"] += 1
        if has_midi:
            stats["by_midi_lead"] += 1
        else:
            stats["by_stem_transient"] += 1

    return out, rescued_steps, stats


def enhance_chain_mechanics_and_climax_relief(
    front_events: List[Dict],
    bpm: float,
    stem_feats_raw: Optional[np.ndarray] = None,
    grid_div: int = 48,
    difficulty: float = 14.5,
    side_busy_bars: Optional[List[float]] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """释放 Dynamix 正面红键 CHAIN「无需点击、按住顺滑即触发」核心机制 + 高密尾杀 Tap 减负。

    三大协同优化（零删音、零破双押重拍、绝不产生孤红）：
    1. 高密尾杀「蓝起红滑（Tap -> Chain）」减负：
       - 在高密单键段（局部 2 小节正面蓝键密度 >=10.0 NPS，或后半段/尾杀 >=8.2 NPS）扫描连续高速单键流（1/16 或 1/32，len>=4）；
       - 保留第 1 颗为蓝键 NORMAL（精准落指锚点），将后续 3~6 颗单键顺滑转换为红键 CHAIN，并拉出流畅斜向/弧线滑轨，
         让玩家点下蓝键后不用抬手疯狂敲击，一气呵成顺滑扫完，把过载的纯 Tap 尾杀转化为极具爽感的 Dynamix 招牌配置！
    2. Tap->Chain / Hold->Chain 不抬手起点无缝衔接：
       - 若连续红链前紧贴一颗蓝键或黄条尾点，将首颗红键对齐到其顺手侧旁（偏移 0.35~0.55），消除断手横跳；
    3. 正面红链反放置展开：
       - 凡连续 >=3 颗正面红链横向跨度 <0.65（原地白给放置红），按旋律频谱走势或屏内余量顺滑展开为斜扫（跨度 1.5~2.6）。
    """
    stats = {
        "climax_runs_converted": 0,
        "climax_taps_to_chains": 0,
        "tap_hold_chain_linked": 0,
        "front_afk_chains_expanded": 0,
    }
    if not front_events or len(front_events) < 6:
        return front_events, stats

    evs = sorted(front_events, key=lambda e: (round(float(e["time"]), 5), float(e["pos"])))
    sec_per_bar = 60.0 / (max(bpm, 60.0) / 4.0)
    max_bar = max(float(e["time"]) for e in evs)
    if max_bar < 4.0:
        return evs, stats

    # 按时刻聚合（识别严格单键拍点 vs 双押/多押拍点）
    groups: List[List[int]] = []
    for idx, e in enumerate(evs):
        if groups and abs(float(e["time"]) - float(evs[groups[-1][0]]["time"])) <= 0.008:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    # 计算每个拍点附近 ±1 小节（2小节窗口）内的纯蓝键 NORMAL 密度（Tap NPS）
    g_times = np.array([float(evs[g[0]]["time"]) for g in groups], dtype=np.float64)
    g_blue_cnt = np.array([sum(1 for k in g if evs[k]["type"] == "NORMAL") for g in groups], dtype=np.float64)
    win_sec = 2.0 * sec_per_bar
    local_tap_nps = np.zeros(len(groups), dtype=np.float64)
    for gi in range(len(groups)):
        t_c = g_times[gi]
        mask = np.abs(g_times - t_c) <= 1.0
        local_tap_nps[gi] = float(g_blue_cnt[mask].sum()) / max(win_sec, 0.5)

    # 音频 Other 频谱质心（用于决定滑扫自然方向）
    o_cent = None
    if stem_feats_raw is not None and stem_feats_raw.shape[0] > 0:
        mel_bins = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        o_mel = np.maximum(stem_feats_raw[:, 3, :64] + 8.0, 0.05)
        o_cent = (o_mel * mel_bins[None, :]).sum(axis=1) / (o_mel.sum(axis=1) + 1e-6)

    # ------------------------------------------------------------------
    # 1. 高密/尾杀段 + 侧板占手单手过载段「蓝起红滑（Tap -> Chain）」减负
    # ------------------------------------------------------------------
    side_ts = np.sort(np.asarray(side_busy_bars, dtype=np.float64)) if side_busy_bars else np.zeros((0,), dtype=np.float64)

    def _side_busy_count(t0_b: float, t1_b: float) -> int:
        if len(side_ts) == 0:
            return 0
        lo_i = int(np.searchsorted(side_ts, t0_b - 0.12))
        hi_i = int(np.searchsorted(side_ts, t1_b + 0.12))
        return max(0, hi_i - lo_i)

    if difficulty >= 13.0:
        # 收集高密区或侧板占手单手区的连续高速单蓝流（含 1/16 与 1/12 三连音，间隔 <= 0.090 小节，len >= 4）
        fast_dt = 0.090
        candidates: List[Tuple[float, int, int]] = []  # (priority_score, g_start, g_end_excl)
        gi = 0
        num_g = len(groups)
        while gi < num_g:
            if len(groups[gi]) != 1 or evs[groups[gi][0]]["type"] != "NORMAL":
                gi += 1
                continue
            gj = gi + 1
            while gj < num_g:
                if len(groups[gj]) != 1 or evs[groups[gj][0]]["type"] != "NORMAL":
                    break
                if (g_times[gj] - g_times[gj - 1]) > fast_dt:
                    break
                gj += 1
            run_len = gj - gi
            # 支持三类减负流转红滑：
            # 1) 独立高速单蓝流 len >= 4（高潮高密区）；
            # 2) 尾杀段内被双押夹住的 3 连高速单蓝（len == 3 且紧贴前一颗双押蓝键 <= 0.078）；
            # 3) 侧板 MIXER 正占住一只手时，正面出现 >=5 颗单手连续快打（如 Intro 左手拉 MIXER、右手 1/12 硬敲），
            #    自动转成优雅蓝起红滑，彻底消除 Intro/前奏单手 Tap 塞爆！
            has_chord_anchor = (
                run_len == 3
                and gi > 0
                and (g_times[gi] - g_times[gi - 1]) <= 0.078
                and any(evs[k]["type"] == "NORMAL" for k in groups[gi - 1])
            )
            if run_len >= 5 or has_chord_anchor:
                mid_g = (gi + gj) // 2
                prog = float(g_times[mid_g] / max(max_bar, 1.0))
                tap_nps = float(local_tap_nps[gi:gj].mean())
                side_overload = (run_len >= 5) and (_side_busy_count(float(g_times[gi]), float(g_times[gj - 1])) >= 3)
                is_climax_dense = (prog >= 0.62 and tap_nps >= 8.0) or (tap_nps >= 10.2) or side_overload
                if has_chord_anchor:
                    is_climax_dense = (prog >= 0.65 and tap_nps >= 8.8)
                if is_climax_dense:
                    near_reds = sum(
                        1 for k_g in range(max(0, gi - 14), min(num_g, gj + 14))
                        for k in groups[k_g] if evs[k]["type"] == "CHAIN"
                    )
                    if near_reds < 10:
                        score = tap_nps + (2.5 if prog >= 0.68 else 0.0) + (3.2 if side_overload else 0.0) + min(run_len, 10) * 0.25
                        candidates.append((score, gi, gj))
            gi = gj

        # 按优先级挑出最需要 Tap 减负的流，同时保持段落间距（至少隔 1.00 小节，打破固定模板重复感）
        candidates.sort(key=lambda x: x[0], reverse=True)
        converted_bars: List[float] = []
        max_converts = max(3, min(12, int(math.ceil(len(candidates) * 0.50))))
        for _, g0, g1 in candidates:
            if stats["climax_runs_converted"] >= max_converts:
                break
            t_start = float(g_times[g0])
            if any(abs(t_start - cb) < 1.00 for cb in converted_bars):
                continue
            run_len = g1 - g0
            # V1.2.4 打破「1蓝+4~5红」死板模板：
            # 短流留给纯蓝交互，长流允许顺乐句自然展开 6~14 颗长弧线红链，键宽规整为 1.0 / 1.2
            if run_len == 3:
                prev_blues = [evs[k] for k in groups[g0 - 1] if evs[k]["type"] == "NORMAL"]
                first_x = float(evs[groups[g0][0]]["pos"])
                anchor_ev = min(prev_blues, key=lambda b: abs(float(b["pos"]) - first_x))
                anchor_x = float(anchor_ev["pos"])
                anchor_g = g0 - 1
                prefix_blues = 0
                n_red = 3
            else:
                is_side_ov = (run_len >= 5) and (_side_busy_count(float(g_times[g0]), float(g_times[g1 - 1])) >= 3)
                if is_side_ov:
                    prefix_blues = 1
                    n_red = min(14, run_len - prefix_blues)
                elif run_len >= 10:
                    prefix_blues = 2
                    n_red = min(12, run_len - prefix_blues)
                elif run_len >= 7:
                    prefix_blues = 2
                    n_red = min(8, run_len - prefix_blues)
                else:
                    prefix_blues = 1
                    n_red = min(6, run_len - prefix_blues)
                if n_red < 3:
                    continue
                anchor_g = g0 + prefix_blues - 1
                anchor_ev = evs[groups[anchor_g][0]]
                anchor_x = float(anchor_ev["pos"])

            # 优先继承前序蓝楼梯的自然斜率方向，让「点蓝不抬手直接顺滑进红」完全顺手！
            dir_sign = 1.0 if anchor_x <= 2.3 else -1.0
            if prefix_blues >= 2:
                prev_x = float(evs[groups[anchor_g - 1][0]]["pos"])
                dx_in = anchor_x - prev_x
                if abs(dx_in) >= 0.25:
                    cand_dir = 1.0 if dx_in > 0 else -1.0
                    if (cand_dir > 0 and anchor_x <= 3.4) or (cand_dir < 0 and anchor_x >= 1.6):
                        dir_sign = cand_dir
            elif o_cent is not None:
                st0 = int(np.clip(round(float(g_times[anchor_g]) * grid_div), 0, len(o_cent) - 1))
                st1 = int(np.clip(round(float(g_times[min(len(g_times) - 1, anchor_g + n_red)]) * grid_div), 0, len(o_cent) - 1))
                dc = float(o_cent[st1] - o_cent[st0])
                if abs(dc) >= 0.04:
                    cand_dir = 1.0 if dc > 0 else -1.0
                    if (cand_dir > 0 and anchor_x <= 3.3) or (cand_dir < 0 and anchor_x >= 1.7):
                        dir_sign = cand_dir

            # 顺着同一条直线斜率滑出（长链自然折返，键宽统一规整至 1.0 / 1.2，告别固定 wid=1.1 印章）
            avail_room = (4.40 - anchor_x) if dir_sign > 0 else (anchor_x - 0.60)
            step_dx = min(0.60, max(0.40, avail_room / max(min(n_red, 6), 1)))
            chain_w = 1.2 if n_red >= 8 else 1.0
            cur_x = anchor_x
            cur_dir = dir_sign
            for k in range(1, n_red + 1):
                ev_r = evs[groups[anchor_g + k][0]]
                ev_r["type"] = "CHAIN"
                ev_r["wid"] = chain_w
                nxt_x = cur_x + cur_dir * step_dx
                if nxt_x > 4.40:
                    cur_dir = -1.0
                    nxt_x = cur_x + cur_dir * step_dx
                elif nxt_x < 0.60:
                    cur_dir = 1.0
                    nxt_x = cur_x + cur_dir * step_dx
                cur_x = float(np.clip(nxt_x, 0.50, 4.50 - chain_w))
                ev_r["pos"] = round(round(cur_x * 10.0) / 10.0, 2)
                stats["climax_taps_to_chains"] += 1

            converted_bars.append(t_start)
            stats["climax_runs_converted"] += 1

    # ------------------------------------------------------------------
    # 2. 全部正面红链：Tap/Hold 不抬手无缝衔接 + 反放置展开
    # ------------------------------------------------------------------
    chain_idxs = [i for i, e in enumerate(evs) if e["type"] == "CHAIN"]
    if len(chain_idxs) >= 3:
        cruns: List[List[int]] = []
        cur_r = [chain_idxs[0]]
        for idx in chain_idxs[1:]:
            if float(evs[idx]["time"]) - float(evs[cur_r[-1]]["time"]) <= 0.14:
                cur_r.append(idx)
            else:
                if len(cur_r) >= 3:
                    cruns.append(cur_r)
                cur_r = [idx]
        if len(cur_r) >= 3:
            cruns.append(cur_r)

        for r_i, cr in enumerate(cruns):
            t0 = float(evs[cr[0]]["time"])
            xs = [float(evs[k]["pos"]) for k in cr]
            span = max(xs) - min(xs)

            # 检查紧邻前一颗是否有蓝键或黄条尾点，做顺滑不抬手起点对齐
            anchor_x = None
            for e in evs:
                if e["type"] == "NORMAL":
                    dt = t0 - float(e["time"])
                    if 0.01 <= dt <= 0.095 and abs(float(e["pos"]) - xs[0]) <= 1.25:
                        anchor_x = float(e["pos"])
                elif e["type"] == "HOLD":
                    dt = t0 - float(e.get("end_time", e["time"]))
                    if -0.03 <= dt <= 0.095 and abs(float(e["pos"]) - xs[0]) <= 1.25:
                        anchor_x = float(e["pos"])

            if span < 0.65 or (
                len(cr) >= 6
                and (
                    (float(np.percentile(xs, 90) - np.percentile(xs, 10)) < 0.55)
                    or (float(np.mean(np.abs(np.diff(xs)) < 0.08)) >= 0.72)
                )
            ):
                # 反放置展开：拒绝原地直落放置红（含「前20颗笔直红柱+末尾微跳」伪跨度柱子）
                stats["front_afk_chains_expanded"] += 1
                start_x = anchor_x if anchor_x is not None else xs[0]
                dir_sign = 1.0 if start_x <= 2.4 else -1.0
                if o_cent is not None:
                    st0 = int(np.clip(round(float(evs[cr[0]]["time"]) * grid_div), 0, len(o_cent) - 1))
                    st1 = int(np.clip(round(float(evs[cr[-1]]["time"]) * grid_div), 0, len(o_cent) - 1))
                    if abs(float(o_cent[st1] - o_cent[st0])) >= 0.04:
                        cd = 1.0 if float(o_cent[st1] - o_cent[st0]) > 0 else -1.0
                        if (cd > 0 and start_x <= 3.3) or (cd < 0 and start_x >= 1.7):
                            dir_sign = cd
                if len(cr) >= 10:
                    # 长红链（如蓄力长人声/爬升）展开为顺滑大跨度蛇形波浪，拒绝单调直柱
                    u = np.linspace(0.0, 1.0, len(cr))
                    cycles = max(1.0, len(cr) / 10.0)
                    phase = 0.0 if dir_sign > 0 else math.pi
                    wave = 0.5 - 0.5 * np.cos(2.0 * math.pi * cycles * u + phase)
                    new_xs = 0.55 + 3.40 * wave
                else:
                    target_span = min(2.6, max(1.4, 0.42 * len(cr)))
                    end_x = float(np.clip(start_x + dir_sign * target_span, 0.45, 4.55))
                    if abs(end_x - start_x) < 1.1:
                        end_x = float(np.clip(start_x - dir_sign * target_span, 0.45, 4.55))
                    new_xs = np.linspace(start_x + (0.35 * dir_sign if anchor_x is not None else 0.0), end_x, len(cr))
                for k_i, idx in enumerate(cr):
                    evs[idx]["pos"] = round(float(np.clip(new_xs[k_i], 0.40, 4.60)), 2)
                if anchor_x is not None:
                    stats["tap_hold_chain_linked"] += 1
            elif anchor_x is not None:
                # 已有跨度的红链：微调起点贴近前一颗蓝键/黄条尾端，让「按住不抬手顺滑」更丝滑
                dx_first = xs[0] - anchor_x
                if abs(dx_first) > 0.65:
                    step_dir = 1.0 if (xs[-1] >= xs[0]) else -1.0
                    evs[cr[0]]["pos"] = round(float(np.clip(anchor_x + step_dir * 0.48, 0.40, 4.60)), 2)
                    stats["tap_hold_chain_linked"] += 1

    return evs, stats
