"""Dynamix V0.7 阶段三：正面条件化双侧推理与三面联合手序物理求解器。

职责：
1. 将阶段二输出的正面事件精确编码为 [T, 15] 条件张量（4 键型状态 + 10 横坐标槽位 + 同帧出键数）
2. 运行 SideArrangerV07 滑窗 BF16 推理，输出左/右双侧键型概率、长条延伸与 5 槽位分布
3. 联合解码左/右 PAD 与 MIXER：
   - PAD：严格只出 NORMAL / HOLD，标准宽 2.0，不自叠长条
   - MIXER：严格只出 CHAIN，标准宽 1.5，带 5 槽位平滑轨道连续性约束（避免 1/16 瞬间横跳）
   - 三面联合指力硬守护：C/N/H（及双指模式）严格保证 正面占用 + 左侧 + 右侧 <= 2 指，
     并按人体工学优先保留「与正面出键异侧」的空手侧拍（左正面→右板、右正面→左板）
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.model_v07_side import REGION_TO_ID, SideArrangerV07, bucket_to_side_width, parse_region_id


def build_front_cond_from_events(
    front_events: List[Dict],
    num_steps: int,
    grid_div: int = 48,
) -> np.ndarray:
    """将阶段二输出的正面事件列表编码为与训练期一致的 [T, 15] 正面条件矩阵。"""
    fl = np.zeros((num_steps, 4), dtype=np.float32)
    fslots = np.zeros((num_steps, 10), dtype=np.float32)
    fcount = np.zeros(num_steps, dtype=np.float32)

    for ev in front_events:
        s_idx = int(round(float(ev["time"]) * grid_div))
        if s_idx < 0 or s_idx >= num_steps:
            continue
        ntype = str(ev["type"]).upper()
        if ntype == "NORMAL":
            fl[s_idx, 0] = 1.0
        elif ntype == "CHAIN":
            fl[s_idx, 1] = 1.0
        elif ntype == "HOLD":
            e_idx = min(num_steps - 1, max(s_idx, int(round(float(ev.get("end_time", ev["time"])) * grid_div))))
            if e_idx - s_idx < 2:
                fl[s_idx, 0] = 1.0
            else:
                fl[s_idx, 2] = 1.0
                fl[s_idx + 1 : e_idx + 1, 3] = 1.0

        wid = float(ev.get("wid", 1.0))
        pos = float(np.clip(float(ev.get("pos", 2.0)) + 0.5 * wid, 0.0, 4.999))
        slot = min(9, int(pos / 5.0 * 10.0))
        fslots[s_idx, slot] = 1.0
        fcount[s_idx] = min(3.0, fcount[s_idx] + 1.0)

    return np.concatenate([fl, fslots, (fcount / 3.0)[:, None]], axis=-1)


@torch.no_grad()
def run_stage3_side(
    model: SideArrangerV07,
    stem_feats: np.ndarray,
    mert_feats: np.ndarray,
    macro_feats: np.ndarray,
    front_cond: np.ndarray,
    grid_div: int,
    diff_norm: float,
    front_dens_norm: float,
    side_dens_norm: float,
    left_region_id: int,
    right_region_id: int,
    style_id: int,
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> Dict[str, np.ndarray]:
    total_t = stem_feats.shape[0]
    has_width = bool(getattr(model, "enable_width_head", False))
    out_sums = {
        "l_tp": np.zeros((total_t, 4), dtype=np.float32),
        "r_tp": np.zeros((total_t, 4), dtype=np.float32),
        "l_hb": np.zeros(total_t, dtype=np.float32),
        "r_hb": np.zeros(total_t, dtype=np.float32),
        "l_sl": np.zeros((total_t, 5), dtype=np.float32),
        "r_sl": np.zeros((total_t, 5), dtype=np.float32),
    }
    if has_width:
        out_sums["l_wd"] = np.zeros((total_t, 5), dtype=np.float32)
        out_sums["r_wd"] = np.zeros((total_t, 5), dtype=np.float32)
    w_cnt = np.zeros(total_t, dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[diff_norm, front_dens_norm, side_dens_norm]], dtype=torch.float32, device=device)
    reg_t = torch.tensor([[left_region_id, right_region_id]], dtype=torch.long, device=device)
    style_t = torch.tensor([style_id], dtype=torch.long, device=device)

    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg_len = ed - st
        xs = stem_feats[st:ed].astype(np.float32)
        xm = mert_feats[st:ed].astype(np.float32)
        xg = macro_feats[st:ed].astype(np.float32)
        xf = front_cond[st:ed].astype(np.float32)
        if seg_len < window_steps:
            pad = window_steps - seg_len
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))
            xf = np.pad(xf, ((0, pad), (0, 0)))

        beat_t = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            res = model(
                torch.from_numpy(xs).unsqueeze(0).to(device),
                torch.from_numpy(xm).unsqueeze(0).to(device),
                torch.from_numpy(xg).unsqueeze(0).to(device),
                torch.from_numpy(xf).unsqueeze(0).to(device),
                beat_t,
                scal_t,
                reg_t,
                style_t,
            )
            out_sums["l_tp"][st:ed] += torch.softmax(res["left_type_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            out_sums["r_tp"][st:ed] += torch.softmax(res["right_type_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            out_sums["l_hb"][st:ed] += torch.sigmoid(res["left_hold_logits"])[0, :seg_len].float().cpu().numpy()
            out_sums["r_hb"][st:ed] += torch.sigmoid(res["right_hold_logits"])[0, :seg_len].float().cpu().numpy()
            out_sums["l_sl"][st:ed] += torch.softmax(res["left_slot_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            out_sums["r_sl"][st:ed] += torch.softmax(res["right_slot_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
            if has_width and "left_width_logits" in res:
                out_sums["l_wd"][st:ed] += torch.softmax(res["left_width_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
                out_sums["r_wd"][st:ed] += torch.softmax(res["right_width_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    for k in ("l_tp", "r_tp", "l_sl", "r_sl"):
        out_sums[k] /= w[:, None]
    if has_width:
        out_sums["l_wd"] /= w[:, None]
        out_sums["r_wd"] /= w[:, None]
    for k in ("l_hb", "r_hb"):
        out_sums[k] /= w
    return out_sums


def _slot5_to_side_pos(slot: int, wid: float = 2.0, is_mixer: bool = False) -> float:
    """将 5 槽位索引 (0..4) 映射到 Dynamix XML 侧板下边缘坐标 m_position（= 中心坐标 - wid/2）。

    - PAD(is_mixer=False): 视觉中心温和收敛在人体工学舒适居中区 [1.15, 3.80]（中位 2.50），避免顶天；
    - MIXER(is_mixer=True): 实测 61 张真 MEGA/GIGA MIXER 全曲纵轴跨度中位 4.60，单段滑行跨度 3.20，
      必须展开到完整滑轨区 [0.55, 4.45] 才能配合音高驱动轨迹彻底根治「单指放置不动全接」惨案。
    """
    if is_mixer:
        centers = (0.55, 1.50, 2.50, 3.50, 4.45)
    else:
        centers = (1.15, 1.85, 2.50, 3.15, 3.80)
    center = float(centers[int(np.clip(slot, 0, 4))])
    return round(center - float(wid) * 0.5, 4)


def _choose_smooth_slot(
    slot_probs: np.ndarray,
    prev_slot: Optional[int],
    dt_steps: int,
    is_mixer: bool,
) -> int:
    """在 5 槽位概率上施加槽位先验与连续性：PAD 保居中舒适区，MIXER 拒绝居中粘死。"""
    p = slot_probs.astype(np.float64).copy()
    if is_mixer:
        # MIXER 反居中塌缩：适度鼓励上下两端滑行，仅保留极轻动量防瞬移
        anti_center = np.array([1.14, 1.05, 0.84, 1.05, 1.14], dtype=np.float64)
        p = p * anti_center
        if prev_slot is not None and dt_steps <= 12:
            dist = np.abs(np.arange(5) - prev_slot)
            bias = np.exp(-0.5 * (dist / 1.45) ** 2)
            p = p * (0.78 + 0.22 * bias)
        return int(np.argmax(p))
    # PAD：居中偏中下舒适区先验，温和克制最顶格 (slot=4)
    ergo_prior = np.array([0.88, 1.08, 1.22, 0.94, 0.68], dtype=np.float64)
    p = p * ergo_prior
    if prev_slot is not None and dt_steps <= 12:
        dist = np.abs(np.arange(5) - prev_slot)
        bias = np.exp(-0.5 * (dist / 1.45) ** 2)
        p = p * (0.70 + 0.30 * bias)
    return int(np.argmax(p))


def _slot5_probs_to_continuous_pad_pos(
    slot_probs: np.ndarray,
    wid: float,
    prev_center: Optional[float],
    dt_steps: int,
    audio_y_norm: Optional[float] = None,
) -> Tuple[float, float]:
    """V1.2.4 侧面 PAD 连续音高期望高度映射（告别 3 格打地鼠，自然覆盖 20~35 种 DyNode 0.1 栅格高度）。"""
    p = np.maximum(slot_probs.astype(np.float64), 0.0)
    # 轻度软锐化并微压最极顶格，保持舒适人体工学分布的同时释放完整连续纵轴
    p = (p ** 1.15) * np.array([1.05, 1.05, 0.92, 1.05, 0.95], dtype=np.float64)
    ps = float(p.sum())
    if ps <= 1e-8:
        c_prob = 2.50
    else:
        p /= ps
        centers = np.array([0.70, 1.55, 2.50, 3.45, 4.30], dtype=np.float64)
        c_prob = float(np.dot(p, centers))

    if audio_y_norm is not None:
        c_audio = 0.85 + float(np.clip(audio_y_norm, 0.0, 1.0)) * 3.30  # [0.85, 4.15]
        c = 0.68 * c_prob + 0.32 * c_audio
    else:
        c = c_prob

    # 紧邻 1/4 小节内适度做手速平滑，防相邻两拍瞬间对穿
    if prev_center is not None and 0 < dt_steps <= 12:
        max_jump = 1.65 if dt_steps <= 6 else 2.40
        dc = c - prev_center
        if abs(dc) > max_jump:
            c = prev_center + math.copysign(max_jump, dc)

    half = 0.5 * float(wid)
    lo_c = max(0.50, half)
    hi_c = min(4.50, 5.0 - half)
    c = float(np.clip(c, lo_c, hi_c))
    # 量化到 DyNode 0.1 整齐栅格（保证 pos = c - wid/2 落在干净 0.05/0.1 栅格上）
    c_q = round(round(c * 10.0) / 10.0, 2)
    pos_q = round(round((c_q - half) * 20.0) / 20.0, 4)
    return pos_q, c_q


def decode_v07_sides(
    side_preds: Dict[str, np.ndarray],
    front_events: List[Dict],
    left_region: str,
    right_region: str,
    grid_div: int = 48,
    th_pad: float = 0.35,
    th_mixer: float = 0.35,
    side_density_scale: float = 1.0,
    two_finger_mode: bool = True,
    max_total_fingers: Optional[int] = None,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
    stem_feats_raw: Optional[np.ndarray] = None,
) -> Tuple[List[Dict], List[Dict], Dict[str, int]]:
    """三面联合物理约束解码左/右侧面事件。"""
    l_tp, r_tp = side_preds["l_tp"], side_preds["r_tp"]
    l_hb, r_hb = side_preds["l_hb"], side_preds["r_hb"]
    l_sl, r_sl = side_preds["l_sl"], side_preds["r_sl"]
    l_wd = side_preds.get("l_wd")
    r_wd = side_preds.get("r_wd")
    t_len = l_tp.shape[0]

    l_reg = parse_region_id(left_region)
    r_reg = parse_region_id(right_region)

    # 依据侧面密度倍率温和缩放阈值（>1.0 降低阈值更饱满，<1.0 提高阈值更克制）
    scale = float(np.clip(side_density_scale, 0.35, 1.80))
    # MIXER+PAD 混搭板型中，PAD 主要承担乐句重音/Crash（略提高门限防碎点），MIXER 承担 Bass/滑条连扫（启用迟滞续扫）
    is_hybrid_mp = (l_reg != r_reg) and (REGION_TO_ID["MIXER"] in (l_reg, r_reg)) and (REGION_TO_ID["PAD"] in (l_reg, r_reg))
    pad_mult = 1.18 if is_hybrid_mp else 1.0
    eff_th_pad = float(np.clip(th_pad * pad_mult / (scale ** 0.55), 0.16, 0.78))
    eff_th_mix = float(np.clip(th_mixer * 0.85 / (scale ** 0.55), 0.16, 0.72))
    eff_th_mix_sustain = float(np.clip(eff_th_mix * 0.65, 0.14, 0.55))

    # 1. 预计算每一帧正面的瞬时手指占用与平均横坐标（用于三面联合双指/三指求解与异侧人体工学）
    front_hits = np.zeros(t_len, dtype=np.int32)
    front_holds = np.zeros(t_len, dtype=np.int32)
    front_pos_sum = np.zeros(t_len, dtype=np.float32)
    front_pos_cnt = np.zeros(t_len, dtype=np.int32)
    front_tap_steps: List[int] = []

    for ev in front_events:
        s_idx = int(round(float(ev["time"]) * grid_div))
        if s_idx < 0 or s_idx >= t_len:
            continue
        wid = float(ev.get("wid", 1.0))
        pos = float(np.clip(float(ev.get("pos", 2.0)) + 0.5 * wid, 0.0, 5.0))
        front_hits[s_idx] += 1
        front_pos_sum[s_idx] += pos
        front_pos_cnt[s_idx] += 1
        etype = str(ev["type"]).upper()
        if etype == "NORMAL":
            front_tap_steps.append(s_idx)
        if etype == "HOLD":
            e_idx = min(t_len - 1, max(s_idx, int(round(float(ev.get("end_time", ev["time"])) * grid_div))))
            if e_idx > s_idx:
                front_holds[s_idx + 1 : e_idx + 1] += 1
                front_pos_sum[s_idx + 1 : e_idx + 1] += pos
                front_pos_cnt[s_idx + 1 : e_idx + 1] += 1

    # 预计算正面双手锁死掩码：仅锁「双/三押和弦、Hold+Tap、以及连续 >=5 颗高速 1/16+ 蓝键交互流」；
    # 单手可滑的正面 CHAIN 不锁死双手，允许异侧单滑板正常配合（由领地保护分左右手防拧麻花）
    front_two_hands_locked = np.zeros(t_len, dtype=bool)
    chord_steps = np.where((front_hits + front_holds) >= 2)[0]
    for cs in chord_steps:
        front_two_hands_locked[max(0, cs - 2) : min(t_len, cs + 3)] = True
    if len(front_tap_steps) >= 5:
        uniq_f = sorted(set(front_tap_steps))
        run_s = 0
        for i in range(1, len(uniq_f) + 1):
            if i == len(uniq_f) or (uniq_f[i] - uniq_f[i - 1]) > 3:
                if (i - run_s) >= 5:
                    front_two_hands_locked[max(0, uniq_f[run_s] - 1) : min(t_len, uniq_f[i - 1] + 2)] = True
                run_s = i

    if two_finger_mode:
        max_fingers = 2
    elif max_total_fingers is not None:
        max_fingers = max(2, int(max_total_fingers))
    else:
        max_fingers = 3
    p_any_l = 1.0 - l_tp[:, 0]
    p_any_r = 1.0 - r_tp[:, 0]

    # 双 PAD 对称性均衡检测：
    # 训练集里 MIXER(左)+PAD(右) 远多于 PAD+PAD，导致双 PAD 推理时左 PAD 概率头天然偏冷（如 L=2 vs R=129）。
    # 当左右均为 PAD 且一侧候选显著偏少（< 另一侧 60%）时，自动启用双侧对称均衡与异侧人体工学分配。
    is_dual_pad = (l_reg == REGION_TO_ID["PAD"]) and (r_reg == REGION_TO_ID["PAD"])
    use_dual_pad_balance = False
    p_pad_joint = np.maximum(p_any_l, p_any_r)
    if is_dual_pad:
        raw_l = int((p_any_l >= eff_th_pad).sum())
        raw_r = int((p_any_r >= eff_th_pad).sum())
        if max(raw_l, raw_r) >= 12 and min(raw_l, raw_r) < 0.60 * max(raw_l, raw_r):
            use_dual_pad_balance = True

    # V1.2.2 双 MIXER（MIXER/MIXER）专精解码：
    # 复刻人工高口碑双滑板谱核心范式（如 Xenokega《A Philosophical Wanderer》及 84 张真谱统计）：
    # 1. 抗 50/50 概率对冲（Joint Anti-Hedge）：两侧对冲拆分置信度时，用联合信号保留真实滑轨节奏；
    # 2. 2 小节乐句重心制（Primary Anchor vs Opposite Pivot）：每 2 小节指定一侧为重心侧承接 1/16 连扫，
    #    对侧作支点侧在正拍/强拍落干脆点缀，段间平滑交接以保左右对称度 0.80~0.95；
    # 3. 高潮双侧齐扫窗（Climax Dual-Sweep）：在全曲能量最强的 ~15–20% 小节开放双侧同步齐扫（避开正面黄条），
    #    后续由 apply_dual_mixer_front_relief 腾出正面呼吸感（对齐人工 97.3% 双扫空正准则）。
    is_dual_mixer = (l_reg == REGION_TO_ID["MIXER"]) and (r_reg == REGION_TO_ID["MIXER"])
    if is_dual_mixer:
        # 双 MIXER 下联合抗对冲与齐扫会放大召回，适度收紧迟滞门槛以精准落在 3.0~4.2 NPS 人类黄金区间
        eff_th_mix = float(np.clip(th_mixer * 0.96 / (scale ** 0.55), 0.20, 0.80))
        eff_th_mix_sustain = float(np.clip(eff_th_mix * 0.76, 0.16, 0.64))
    p_mix_joint = np.clip(np.maximum(p_any_l, p_any_r) + 0.30 * np.minimum(p_any_l, p_any_r), 0.0, 1.0)
    num_bars_total = max(1, (t_len + grid_div - 1) // grid_div)
    is_climax_bar = np.zeros(num_bars_total, dtype=bool)
    if is_dual_mixer:
        bar_q80 = np.zeros(num_bars_total, dtype=np.float32)
        bar_both = np.zeros(num_bars_total, dtype=np.float32)
        for b_i in range(num_bars_total):
            st_b = b_i * grid_div
            ed_b = min(t_len, st_b + grid_div)
            seg_j = p_mix_joint[st_b:ed_b:3]
            if len(seg_j) > 0:
                bar_q80[b_i] = float(np.percentile(seg_j, 80))
                bar_both[b_i] = float(np.minimum(p_any_l[st_b:ed_b:3], p_any_r[st_b:ed_b:3]).mean())
        active_bars = bar_q80[bar_q80 >= eff_th_mix * 0.85]
        if len(active_bars) >= 4:
            climax_th = max(eff_th_mix * 1.02, float(np.percentile(active_bars, 84)))
            raw_climax = (bar_q80 >= climax_th) | (
                (bar_both >= eff_th_mix * 0.58) & (bar_q80 >= eff_th_mix * 0.94)
            )
            # 仅当本小节正面长条占比 >= 45% 时才整小节禁用齐扫；零星短长条交由逐帧 has_front_hold 与后处理精准避让
            for b_i in range(num_bars_total):
                st_b = b_i * grid_div
                ed_b = min(t_len, st_b + grid_div)
                if raw_climax[b_i] and int((front_holds[st_b:ed_b] > 0).sum()) >= int(grid_div * 0.45):
                    raw_climax[b_i] = False
            # 控制节奏呼吸：连续齐扫最多 2 小节，其后至少留 3 小节常规重心/支点段落（目标 simLR ≈ 14~22%）
            consec = 0
            cooldown = 0
            for b_i in range(num_bars_total):
                if cooldown > 0:
                    cooldown -= 1
                    continue
                if raw_climax[b_i]:
                    is_climax_bar[b_i] = True
                    consec += 1
                    if consec >= 2:
                        consec = 0
                        cooldown = 3
                else:
                    if consec > 0:
                        cooldown = 2
                    consec = 0

    def _is_candidate(p_any: np.ndarray, reg_id: int, t: int, prev_t: int = -999) -> Tuple[bool, float]:
        if reg_id == REGION_TO_ID["NONE"]:
            return False, 0.0
        sc = float(p_any[t])
        if reg_id == REGION_TO_ID["MIXER"]:
            # V0.9 MIXER 迟滞连扫平台解码：
            # 若刚在 1/8 小节（<=6格）内处于连扫态，降低维持门槛至 eff_th_mix_sustain，还原流畅 Bass/终盘长墙！
            in_run = (t - prev_t) <= 6
            th_use = eff_th_mix_sustain if in_run else eff_th_mix
            if sc < th_use:
                return False, sc
            # 1/16 正格（t%3==0）或高置信 1/32（t%2==0）允许连续释放，不再用 ±1 NMS 误杀平台
            if (t % 3 == 0) or (t % 2 == 0 and sc >= min(0.82, eff_th_mix + 0.10)):
                return True, sc
            lo = max(0, t - 1)
            hi = min(t_len, t + 2)
            return (sc >= float(p_any[lo:hi].max()) - 1e-6), sc
        # PAD：局部极大值 NMS（±1 格，即 ±1/48 小节）
        if sc < eff_th_pad:
            return False, sc
        lo = max(0, t - 1)
        hi = min(t_len, t + 2)
        if sc < float(p_any[lo:hi].max()) - 1e-6:
            return False, sc
        return True, sc

    left_events: List[Dict] = []
    right_events: List[Dict] = []
    l_busy_until = -1
    r_busy_until = -1
    l_hold_cnt = 0
    r_hold_cnt = 0
    l_prev_t, r_prev_t = -999, -999
    l_prev_slot: Optional[int] = None
    r_prev_slot: Optional[int] = None
    l_prev_pad_c: Optional[float] = None
    r_prev_pad_c: Optional[float] = None
    last_pad_side = "right"
    cur_phrase_idx = -1
    anchor_side = "left"
    l_pivot_prev_t, r_pivot_prev_t = -999, -999

    # V1.2.4 预计算侧面音频频谱质心（用于连续 PAD 高度微调）与前奏舞台留白门限（Intro Curtain）
    pad_audio_y: Optional[np.ndarray] = None
    intro_curtain_bar = 0.0
    if stem_feats_raw is not None and len(stem_feats_raw) >= grid_div:
        st_n = min(t_len, len(stem_feats_raw))
        mel_bins = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        d_mel = np.maximum(stem_feats_raw[:st_n, 0, :64] + 8.0, 0.05)
        o_mel = np.maximum(stem_feats_raw[:st_n, 3, :64] + 8.0, 0.05)
        d_cent = (d_mel * mel_bins[None, :]).sum(axis=1) / (d_mel.sum(axis=1) + 1e-6)
        o_cent = (o_mel * mel_bins[None, :]).sum(axis=1) / (o_mel.sum(axis=1) + 1e-6)
        sig = 0.45 * d_cent + 0.55 * o_cent
        p10, p90 = float(np.percentile(sig, 10)), float(np.percentile(sig, 90))
        pad_audio_y = np.clip((sig - p10) / max(p90 - p10, 1e-4), 0.0, 1.0)

        # 前奏舞台留白：仅对整曲生成（未指定选段）且曲长 >= 16 小节生效；
        # 若前 4 小节处于低能静谧前奏（均响度 < 45% P90 且鼓组微弱），推迟侧板至第一个有能量乐句头登场
        if start_bar_filter is None and end_bar_filter is None and st_n >= grid_div * 16:
            rms_mix = stem_feats_raw[:st_n, :, 65].mean(axis=1)
            rms_d = stem_feats_raw[:st_n, 0, 65]
            p90_mix = max(float(np.percentile(rms_mix, 90)), 1e-4)
            p90_d = max(float(np.percentile(rms_d, 90)), 1e-4)
            for b_i in range(min(8, st_n // grid_div)):
                seg_m = float(rms_mix[b_i * grid_div : (b_i + 1) * grid_div].mean())
                seg_d = float(rms_d[b_i * grid_div : (b_i + 1) * grid_div].mean())
                if seg_m < 0.46 * p90_mix and seg_d < 0.35 * p90_d:
                    intro_curtain_bar = float(b_i + 1)
                else:
                    break

    stats = {
        "suppressed_finger_limit": 0,
        "ergonomic_tiebreak": 0,
        "mixer_isolated_pruned": 0,
        "dual_pad_balanced": 0,
        "dual_mixer_climax_steps": 0,
        "dual_mixer_anchor_rescued": 0,
    }

    for t in range(t_len):
        bar = round(t / float(grid_div), 6)
        if intro_curtain_bar > 0.0 and bar < intro_curtain_bar - 1e-6:
            continue
        if start_bar_filter is not None and bar < start_bar_filter - 1e-6:
            continue
        if end_bar_filter is not None and bar >= end_bar_filter - 1e-6:
            continue

        # 本帧前后 ±1 格内的正面手指占用（防紧邻 1/48 格换手冲突）
        lo_f = max(0, t - 1)
        hi_f = min(t_len, t + 2)
        f_load = int((front_hits[lo_f:hi_f] + front_holds[lo_f:hi_f]).max())
        l_held = 1 if t <= l_busy_until else 0
        r_held = 1 if t <= r_busy_until else 0

        min_gap_l = 2 if l_reg == REGION_TO_ID["MIXER"] else 6
        min_gap_r = 2 if r_reg == REGION_TO_ID["MIXER"] else 6
        l_avail = not (t <= l_busy_until + 3 or (t - l_prev_t) < min_gap_l)
        r_avail = not (t <= r_busy_until + 3 or (t - r_prev_t) < min_gap_r)
        is_dual_sweep_step = False

        if use_dual_pad_balance:
            cand_j, sc_j = _is_candidate(p_pad_joint, REGION_TO_ID["PAD"], t)
            cand_l, cand_r = False, False
            sc_l, sc_r = float(p_any_l[t]), float(p_any_r[t])
            if cand_j and (l_avail or r_avail):
                free_f_now = max_fingers - (f_load + l_held + r_held)
                if free_f_now <= 0:
                    stats["suppressed_finger_limit"] += 1
                    continue
                # 极强小节重音且双手空闲时允许左右双侧对称拍
                is_big_downbeat = (t % grid_div == 0) and (sc_j >= min(0.86, eff_th_pad + 0.28))
                both_strong = (sc_l >= eff_th_pad) and (sc_r >= eff_th_pad)
                if (is_big_downbeat or both_strong) and l_avail and r_avail and free_f_now >= 2 and f_load == 0:
                    cand_l, cand_r = True, True
                    sc_l = max(sc_l, sc_j)
                    sc_r = max(sc_r, sc_j)
                else:
                    # 异侧人体工学优先 + 左右均衡交替
                    prefer_left = 0.0
                    if front_pos_cnt[t] > 0:
                        mean_fpos = float(front_pos_sum[t] / front_pos_cnt[t])
                        if mean_fpos > 2.75:
                            prefer_left += 1.0   # 正面偏右 → 左手空，拍左板
                        elif mean_fpos < 2.25:
                            prefer_left -= 1.0   # 正面偏左 → 右手空，拍右板
                    # 累计数量均衡与相邻交替
                    bal_diff = len(right_events) - len(left_events)
                    prefer_left += float(np.clip(bal_diff * 0.18, -0.8, 0.8))
                    prefer_left += 0.35 if last_pad_side == "right" else -0.35

                    if l_avail and r_avail:
                        if prefer_left >= 0.0:
                            cand_l, sc_l = True, sc_j
                            last_pad_side = "left"
                        else:
                            cand_r, sc_r = True, sc_j
                            last_pad_side = "right"
                    elif l_avail:
                        cand_l, sc_l = True, sc_j
                        last_pad_side = "left"
                    else:
                        cand_r, sc_r = True, sc_j
                        last_pad_side = "right"
                stats["dual_pad_balanced"] += 1
        elif is_dual_mixer:
            # 每 2 小节更新一次重心侧（Primary Anchor），自然交接左右手并保持整体对称
            phrase_idx = t // (grid_div * 2)
            if phrase_idx != cur_phrase_idx:
                cur_phrase_idx = phrase_idx
                p_st = phrase_idx * grid_div * 2
                p_ed = min(t_len, p_st + grid_div * 2)
                ml = float(p_any_l[p_st:p_ed].mean()) if p_ed > p_st else 0.0
                mr = float(p_any_r[p_st:p_ed].mean()) if p_ed > p_st else 0.0
                bal = float(np.clip((len(right_events) - len(left_events)) * 0.032, -0.52, 0.52))
                parity = 0.22 if (phrase_idx % 2 == 0) else -0.22
                anchor_side = "left" if ((ml - mr) * 1.15 + parity + bal) >= 0.0 else "right"

            cand_l, cand_r = False, False
            sc_l, sc_r = float(p_any_l[t]), float(p_any_r[t])
            cur_bar_idx = min(num_bars_total - 1, t // grid_div)
            has_front_hold = int(front_holds[lo_f:hi_f].max()) > 0
            in_climax = bool(is_climax_bar[cur_bar_idx]) and (not has_front_hold)

            if in_climax:
                cand_j, sc_j = _is_candidate(p_mix_joint, REGION_TO_ID["MIXER"], t, max(l_prev_t, r_prev_t))
                if cand_j:
                    if l_avail and r_avail:
                        cand_l, cand_r = True, True
                        sc_l, sc_r = max(sc_l, sc_j), max(sc_r, sc_j)
                        is_dual_sweep_step = True
                        stats["dual_mixer_climax_steps"] += 1
                    elif anchor_side == "left" and l_avail:
                        cand_l, sc_l = True, max(sc_l, sc_j)
                    elif r_avail:
                        cand_r, sc_r = True, max(sc_r, sc_j)
            else:
                # 常规段：若正面已双手锁死（双/三押或高速1/16+流），本帧让位给正面，绝不强插侧面滑板卡手
                if bool(front_two_hands_locked[t]):
                    stats["suppressed_finger_limit"] += 1
                    continue
                # 重心侧跑联合抗对冲 1/16 滑轨，对侧支点仅在 1/4 正拍且正面空闲时点缀（严禁常规段双侧+正面三手齐发）
                if anchor_side == "left":
                    cand_a, sc_a = _is_candidate(p_mix_joint, REGION_TO_ID["MIXER"], t, l_prev_t)
                    if cand_a and l_avail:
                        cand_l = True
                        if sc_l < eff_th_mix:
                            stats["dual_mixer_anchor_rescued"] += 1
                        sc_l = max(sc_l, sc_a)
                    # 右侧作支点侧（Pivot）：仅在正面无键时点缀，避免常规段出现 L+R+Front 三面卡手
                    is_pivot_grid = (t % (grid_div // 4) == 0)
                    if r_avail and is_pivot_grid and f_load == 0 and (not cand_l) and (t - r_pivot_prev_t) >= (grid_div // 4):
                        if sc_r >= eff_th_mix * 0.92 or (
                            t % (grid_div // 2) == 0 and float(p_mix_joint[t]) >= eff_th_mix * 1.18
                        ):
                            cand_r = True
                            sc_r = max(sc_r, float(p_mix_joint[t]) * 0.92)
                            r_pivot_prev_t = t
                else:
                    cand_a, sc_a = _is_candidate(p_mix_joint, REGION_TO_ID["MIXER"], t, r_prev_t)
                    if cand_a and r_avail:
                        cand_r = True
                        if sc_r < eff_th_mix:
                            stats["dual_mixer_anchor_rescued"] += 1
                        sc_r = max(sc_r, sc_a)
                    # 左侧作支点侧（Pivot）：仅在正面无键时点缀，避免常规段出现 L+R+Front 三面卡手
                    is_pivot_grid = (t % (grid_div // 4) == 0)
                    if l_avail and is_pivot_grid and f_load == 0 and (not cand_r) and (t - l_pivot_prev_t) >= (grid_div // 4):
                        if sc_l >= eff_th_mix * 0.92 or (
                            t % (grid_div // 2) == 0 and float(p_mix_joint[t]) >= eff_th_mix * 1.18
                        ):
                            cand_l = True
                            sc_l = max(sc_l, float(p_mix_joint[t]) * 0.92)
                            l_pivot_prev_t = t
        else:
            cand_l, sc_l = _is_candidate(p_any_l, l_reg, t, l_prev_t)
            cand_r, sc_r = _is_candidate(p_any_r, r_reg, t, r_prev_t)
            if cand_l and not l_avail:
                cand_l = False
            if cand_r and not r_avail:
                cand_r = False
            # V1.2.4 单侧 MIXER 正面锁手避让：正面出现双/三押或 >=5 颗高速 1/16 蓝流时，
            # 滑板侧主动让位，杜绝左手被 MIXER 锁死、右手在正面单手硬扛 10+ NPS 压力暴大！
            if bool(front_two_hands_locked[t]):
                if cand_l and l_reg == REGION_TO_ID["MIXER"]:
                    cand_l = False
                    stats["suppressed_finger_limit"] += 1
                if cand_r and r_reg == REGION_TO_ID["MIXER"]:
                    cand_r = False
                    stats["suppressed_finger_limit"] += 1

        if not cand_l and not cand_r:
            continue

        # 三面联合指力硬预算检查（双 MIXER 高潮齐扫步由后续正面让位保障 2 手可玩，放行双侧齐扫）
        free_fingers = max_fingers - (f_load + l_held + r_held)
        if not is_dual_sweep_step and free_fingers <= 0:
            stats["suppressed_finger_limit"] += int(cand_l) + int(cand_r)
            continue
        # V1.2.1 三面同刻齐发（F+L+R）限流：非大段落整拍头严禁三面乱糊多指，大幅提升目测可读性与可玩性
        is_triface_attempt = (f_load >= 1) and cand_l and cand_r and (not is_dual_sweep_step)
        allow_triface = False
        if is_triface_attempt:
            if (t % (grid_div * 2) == 0) and sc_l >= 0.62 and sc_r >= 0.62:
                allow_triface = True
            elif l_reg == REGION_TO_ID["PAD"] and r_reg == REGION_TO_ID["PAD"] and (t % grid_div == 0) and sc_l >= 0.58 and sc_r >= 0.58:
                allow_triface = True

        if cand_l and cand_r and (not is_dual_sweep_step) and (free_fingers == 1 or (is_triface_attempt and not allow_triface)):
            # 仅剩 1 根空闲手指：按正面出键位置的人体工学偏向异侧空手；
            # V1.2 新增强拍 PAD 保护：在 1/4 正拍（底鼓/军鼓）上若一侧为 MIXER 另一侧为 PAD，
            # 避免低优先级 MIXER 连扫尾音把高价值 PAD 重击挤掉！
            adj_l, adj_r = sc_l, sc_r
            if is_dual_mixer:
                if anchor_side == "left":
                    adj_l += 0.16
                else:
                    adj_r += 0.16
            if (t % (grid_div // 4) == 0):
                if l_reg == REGION_TO_ID["PAD"] and r_reg == REGION_TO_ID["MIXER"] and sc_l >= eff_th_pad + 0.05:
                    adj_l += 0.16
                elif r_reg == REGION_TO_ID["PAD"] and l_reg == REGION_TO_ID["MIXER"] and sc_r >= eff_th_pad + 0.05:
                    adj_r += 0.16
            if front_pos_cnt[t] > 0:
                mean_fpos = float(front_pos_sum[t] / front_pos_cnt[t])
                if mean_fpos < 2.1:
                    adj_r += 0.12  # 左手在正面左侧 → 优先右手拍右板
                elif mean_fpos > 2.9:
                    adj_l += 0.12  # 右手在正面右侧 → 优先左手拍左板
            if adj_l >= adj_r:
                cand_r = False
            else:
                cand_l = False
            stats["ergonomic_tiebreak"] += 1

        # 分别落地左/右事件
        for side_key, active, reg_id, tp_arr, hb_arr, sl_arr, wd_arr in (
            ("left", cand_l, l_reg, l_tp, l_hb, l_sl, l_wd),
            ("right", cand_r, r_reg, r_tp, r_hb, r_sl, r_wd),
        ):
            if not active:
                continue
            # 双 PAD / 双 MIXER 均衡模式下，若本侧原始概率头偏冷，借用更活跃一侧的槽位/键宽分布保证乐感
            if use_dual_pad_balance or is_dual_mixer:
                own_p = float(p_any_l[t] if side_key == "left" else p_any_r[t])
                opp_p = float(p_any_r[t] if side_key == "left" else p_any_l[t])
                ref_th = eff_th_pad if use_dual_pad_balance else eff_th_mix
                if own_p < ref_th and opp_p >= ref_th:
                    tp_arr = r_tp if side_key == "left" else l_tp
                    hb_arr = r_hb if side_key == "left" else l_hb
                    sl_arr = r_sl if side_key == "left" else l_sl
                    wd_arr = r_wd if side_key == "left" else l_wd
            is_mix = (reg_id == REGION_TO_ID["MIXER"])

            def _pick_dynamic_width(is_m: bool, cur_sc: float) -> float:
                if wd_arr is not None:
                    wp = wd_arr[t].astype(np.float64).copy()
                    # 对罕见重音宽板/巨墙（bucket 3,4）给温和校准，避免被多数类标准宽完全吞没
                    if is_m:
                        wp *= np.array([1.05, 0.95, 1.15, 1.35, 1.55], dtype=np.float64)
                    else:
                        wp *= np.array([0.90, 1.00, 0.92, 1.35, 1.55], dtype=np.float64)
                    return bucket_to_side_width(int(np.argmax(wp)), is_mixer=is_m)
                if is_m:
                    return 1.5
                return 2.5 if (cur_sc >= 0.72 and f_load >= 1) else 2.0

            cur_sc = sc_l if side_key == "left" else sc_r
            if is_mix:
                ntype = "CHAIN"
                wid = _pick_dynamic_width(True, cur_sc)
            elif reg_id == REGION_TO_ID["PAD"]:
                # V1.2.3 侧面 PAD 黄条克制护栏：
                # 防止在合成器/厚重曲风下 85%+ 侧面 PAD 全部塌缩成长黄条墙；
                # 仅当黄条头明显胜出（>=1.25x NORMAL 且 >=0.34）、延音体有持续支撑、距上根侧黄条留够 1/4 小节呼吸间隙，
                # 且该侧黄条占比未超 35%（超 35% 需 >=1.9x 压倒性置信）时才落侧黄条。
                p_h_s = float(tp_arr[t, 3])
                p_n_s = float(tp_arr[t, 1])
                side_evs_cur = left_events if side_key == "left" else right_events
                side_h_cur = l_hold_cnt if side_key == "left" else r_hold_cnt
                side_busy_cur = l_busy_until if side_key == "left" else r_busy_until
                h_ratio_cur = side_h_cur / max(1, len(side_evs_cur))
                need_mult = 1.90 if (side_h_cur >= 3 and h_ratio_cur >= 0.34) else 1.25
                has_sustain_body = (t + 6 < t_len) and (float(hb_arr[t + 1 : min(t_len, t + 7)].mean()) >= 0.44)
                cool_ok = (t - side_busy_cur) >= max(6, grid_div // 4)
                if p_h_s >= max(p_n_s * need_mult, 0.34) and has_sustain_body and cool_ok:
                    ntype = "HOLD"
                else:
                    ntype = "NORMAL"
                wid = _pick_dynamic_width(False, cur_sc) if ntype == "NORMAL" else 2.0
            else:
                tid = int(np.argmax(tp_arr[t, 1:4]))
                ntype = ("NORMAL", "CHAIN", "HOLD")[tid]
                wid = _pick_dynamic_width(ntype == "CHAIN", cur_sc)

            end_bar = bar
            end_t = t
            if ntype == "HOLD":
                min_side_h = max(6, grid_div // 8)
                end_t = t + 1
                while end_t < t_len - 1 and float(hb_arr[end_t]) >= 0.44 and (end_t - t) < grid_div * 2:
                    # 若后续帧正面出键叠加本侧长条会突破总指力上限，提前安全释放侧面长条防违章
                    if (front_hits[end_t] + front_holds[end_t] + 1) > max_fingers:
                        break
                    end_t += 1
                end_t = int(round(end_t / 3.0)) * 3
                end_t = min(end_t, t_len - 1)
                if end_t - t < min_side_h:
                    ntype = "NORMAL"
                    end_t = t
                else:
                    end_bar = round(end_t / float(grid_div), 6)
                    if end_bar_filter is not None:
                        end_bar = min(end_bar, end_bar_filter)

            ay_now = float(pad_audio_y[t]) if (pad_audio_y is not None and t < len(pad_audio_y)) else None
            if side_key == "left":
                dt_l = t - l_prev_t
                slot = _choose_smooth_slot(sl_arr[t], l_prev_slot, dt_l, is_mix)
                l_prev_slot = slot
                l_prev_t = t
                if ntype == "HOLD":
                    l_busy_until = end_t
                    l_hold_cnt += 1
                if is_mix:
                    pos_val = round(2.5 - wid * 0.5, 4) if wid >= 5.0 else _slot5_to_side_pos(slot, wid, is_mixer=True)
                else:
                    pos_val, l_prev_pad_c = _slot5_probs_to_continuous_pad_pos(sl_arr[t], wid, l_prev_pad_c, dt_l, ay_now)
                left_events.append({"type": ntype, "time": bar, "end_time": end_bar, "pos": pos_val, "wid": wid, "_score": sc_l})
            else:
                dt_r = t - r_prev_t
                slot = _choose_smooth_slot(sl_arr[t], r_prev_slot, dt_r, is_mix)
                r_prev_slot = slot
                r_prev_t = t
                if ntype == "HOLD":
                    r_busy_until = end_t
                    r_hold_cnt += 1
                if is_mix:
                    pos_val = round(2.5 - wid * 0.5, 4) if wid >= 5.0 else _slot5_to_side_pos(slot, wid, is_mixer=True)
                else:
                    pos_val, r_prev_pad_c = _slot5_probs_to_continuous_pad_pos(sl_arr[t], wid, r_prev_pad_c, dt_r, ay_now)
                right_events.append({"type": ntype, "time": bar, "end_time": end_bar, "pos": pos_val, "wid": wid, "_score": sc_r})

    # MIXER 轨净化：清除孤独的弱窄单点红滑键（保留故意设计的 wid>=3.0 宽重击与高置信单拍）
    def _prune_isolated_mixer(evs: List[Dict], reg_id: int) -> List[Dict]:
        if reg_id != REGION_TO_ID["MIXER"] or len(evs) <= 1:
            return evs
        kept = []
        for i, e in enumerate(evs):
            prev_dt = (e["time"] - evs[i - 1]["time"]) if i > 0 else 9.9
            next_dt = (evs[i + 1]["time"] - e["time"]) if i + 1 < len(evs) else 9.9
            sc = float(e.get("_score", 1.0))
            if min(prev_dt, next_dt) > 0.26 and sc < eff_th_mix + 0.14 and float(e.get("wid", 1.5)) < 3.0:
                stats["mixer_isolated_pruned"] += 1
                continue
            kept.append(e)
        return kept

    left_events = _prune_isolated_mixer(left_events, l_reg)
    right_events = _prune_isolated_mixer(right_events, r_reg)
    return left_events, right_events, stats


def shape_mixer_anti_afk_trajectories(
    events: List[Dict],
    region_str: str,
    stem_feats_raw: Optional[np.ndarray],
    grid_div: int = 48,
    midi_pitch_curve: Optional[np.ndarray] = None,
) -> Tuple[List[Dict], Dict[str, int]]:
    """MIXER 音高/频谱质心驱动动态滑轨 + 反放置（Anti-AFK）轨迹控制器。

    利用 MIXER CHAIN「按住滑动即可触控、无需抬手点击」的核心机制，根治离散 slot 取 argmax 塌缩到中间槽位
    导致玩家「单指放置不动接住 90%+」的问题：
    1. 结合 Bass/Other 频谱质心（64 维 log-mel 重心）与 MIDI 音高曲线构造连续声学纵轴目标 y_audio ∈ [0.45, 4.55]；
    2. 对每段连续 MIXER 滑轨（gap <= 0.18 小节，跳过 wid>=4.0 故意巨墙），将模型槽位与声学轨迹融合；
    3. 反放置底线：若连续段（len>=3）纵轴移动跨度不足（len>=4 时 <1.80，len==3 时 <1.20），按当前声学趋势
       与段落序号注入大跨度斜扫 / V形折返 / 蛇形波浪（单段跨度 2.2~3.8），同时施加物理手速平滑约束防瞬移；
    4. 非巨墙 MIXER 宽度收敛至 <=1.5，避免过宽键块让静态手指白嫖相邻音轨。
    """
    stats = {"mixer_runs_shaped": 0, "mixer_afk_runs_broken": 0}
    if str(region_str).upper() != "MIXER" or len(events) < 3:
        return events, stats

    t_len = int(stem_feats_raw.shape[0]) if stem_feats_raw is not None else 0
    y_audio = None
    if stem_feats_raw is not None and t_len > 0:
        # 计算 Bass(ch1) 与 Other(ch3) 的 64 维梅尔频谱重心，捕捉 Wobble Bass 滤波开合与 Lead 音高起伏
        mel_bins = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        b_mel = np.maximum(stem_feats_raw[:, 1, :64] + 8.0, 0.05)
        o_mel = np.maximum(stem_feats_raw[:, 3, :64] + 8.0, 0.05)
        b_rms = stem_feats_raw[:, 1, 65].astype(np.float32)
        o_rms = stem_feats_raw[:, 3, 65].astype(np.float32)
        b_cent = (b_mel * mel_bins[None, :]).sum(axis=1) / (b_mel.sum(axis=1) + 1e-6)
        o_cent = (o_mel * mel_bins[None, :]).sum(axis=1) / (o_mel.sum(axis=1) + 1e-6)
        # Bass 与 Other 按瞬时能量动态混合，兼顾低音滤波扫频与高音旋律走向
        w_b = b_rms / (b_rms + o_rms + 1e-5)
        raw_sig = w_b * b_cent + (1.0 - w_b) * o_cent
        if midi_pitch_curve is not None and len(midi_pitch_curve) >= t_len:
            mp = midi_pitch_curve[:t_len].astype(np.float32)
            has_mp = mp > 0.01
            raw_sig = np.where(has_mp, 0.45 * raw_sig + 0.55 * np.clip(mp, 0.0, 1.0), raw_sig)
        # 轻度 3 帧平滑防高频毛刺
        if t_len >= 3:
            raw_sig = np.convolve(raw_sig, np.array([0.25, 0.50, 0.25], dtype=np.float32), mode="same")
        p10, p90 = float(np.percentile(raw_sig, 10)), float(np.percentile(raw_sig, 90))
        norm_sig = np.clip((raw_sig - p10) / max(p90 - p10, 1e-4), 0.0, 1.0)
        y_audio = 0.50 + norm_sig * 4.00  # [0.50, 4.50]

    # 按时间分组连续 MIXER 滑轨（排除 wid>=4.0 的全轨巨墙）
    runs: List[List[int]] = []
    cur: List[int] = []
    for idx, ev in enumerate(events):
        if float(ev.get("wid", 1.5)) >= 4.0:
            if len(cur) >= 3:
                runs.append(cur)
            cur = []
            continue
        if not cur:
            cur = [idx]
        else:
            prev_t = float(events[cur[-1]]["time"])
            if float(ev["time"]) - prev_t <= 0.19:
                cur.append(idx)
            else:
                if len(cur) >= 3:
                    runs.append(cur)
                cur = [idx]
    if len(cur) >= 3:
        runs.append(cur)

    # 非巨墙单点也确保宽不过度膨胀，且段间自然错开位置避免全曲静止
    prev_run_end_y = 2.50
    for r_i, idxs in enumerate(runs):
        n = len(idxs)
        stats["mixer_runs_shaped"] += 1
        # 收紧非巨墙 MIXER 键宽至 [1.0, 1.5]，防止宽条白嫖放置
        wids = []
        model_cs = []
        audio_cs = []
        times = []
        for idx in idxs:
            ev = events[idx]
            w = min(1.5, float(ev.get("wid", 1.5)))
            ev["wid"] = round(w, 2)
            wids.append(w)
            model_cs.append(float(ev["pos"]) + 0.5 * w)
            tb = float(ev["time"])
            times.append(tb)
            if y_audio is not None:
                st = int(np.clip(round(tb * grid_div), 0, t_len - 1))
                audio_cs.append(float(y_audio[st]))
            else:
                audio_cs.append(model_cs[-1])

        model_arr = np.asarray(model_cs, dtype=np.float64)
        audio_arr = np.asarray(audio_cs, dtype=np.float64)
        blended = 0.42 * model_arr + 0.58 * audio_arr
        # 先做两遍轻量 3 点平滑，去除离散槽位与帧级频谱毛刺，保留顺滑大趋势
        if n >= 3:
            for _ in range(2):
                sm = blended.copy()
                sm[1:-1] = 0.25 * blended[:-2] + 0.50 * blended[1:-1] + 0.25 * blended[2:]
                blended = sm

        min_req_span = 1.25 if n == 3 else (2.10 if n <= 6 else 2.80)
        cur_span = float(blended.max() - blended.min())

        if cur_span < min_req_span:
            stats["mixer_afk_runs_broken"] += 1
            u = np.linspace(0.0, 1.0, n)
            # 由音频净趋势或与上一段终点反向决定扫轨方向，让相邻滑轨充满视觉张力
            audio_trend = float(audio_arr[-1] - audio_arr[0])
            if abs(audio_trend) >= 0.35:
                going_up = audio_trend > 0.0
            else:
                going_up = (prev_run_end_y < 2.50) if (r_i % 2 == 0) else (prev_run_end_y <= 2.20)

            lo_y = 0.55 + 0.25 * ((r_i % 3) == 1)
            hi_y = 4.45 - 0.25 * ((r_i % 3) == 2)

            if n <= 6:
                # 干脆单向大斜扫（底→顶 或 顶→底）
                target_y = (lo_y + (hi_y - lo_y) * u) if going_up else (hi_y - (hi_y - lo_y) * u)
            elif n <= 11:
                # V 形或倒 V 形全轨折返滑扫（复刻 Xenokega Bar 62.5 经典谷底回扫！）
                peak_u = 0.52
                tri = np.where(u <= peak_u, u / peak_u, (1.0 - u) / max(1.0 - peak_u, 1e-4))
                target_y = (lo_y + (hi_y - lo_y) * tri) if going_up else (hi_y - (hi_y - lo_y) * tri)
            else:
                # 长段（>=12 颗）大振幅蛇形波浪往返（每 ~9 颗一个完整往复，专治长墙放置）
                cycles = max(1.0, n / 9.0)
                phase = 0.0 if going_up else math.pi
                wave = 0.5 - 0.5 * np.cos(2.0 * math.pi * cycles * u + phase)
                target_y = lo_y + (hi_y - lo_y) * wave

            # V1.2.4 去除逐帧 ±0.16 高频毛刺噪声，保留干净关键帧弧线（后续统一吸附 0.05 栅格，方便 DyNode 精修）
            blended = np.clip(target_y, 0.45, 4.55)
        else:
            blended = np.clip(blended, 0.45, 4.55)

        # 物理滑行速度平滑限幅（单拍最多滑动 <=1.25 单位，丝滑跟手不抽搐）
        final_y = blended.copy()
        for k in range(1, n):
            dt_bar = max(0.015, times[k] - times[k - 1])
            max_step = max(0.75, min(1.25, dt_bar * 11.5))
            dy = final_y[k] - final_y[k - 1]
            if abs(dy) > max_step:
                final_y[k] = final_y[k - 1] + math.copysign(max_step, dy)
            final_y[k] = float(np.clip(final_y[k], 0.45, 4.55))

        prev_run_end_y = float(final_y[-1])
        for k, idx in enumerate(idxs):
            w = wids[k]
            c_q = round(round(float(final_y[k]) * 20.0) / 20.0, 2)
            events[idx]["pos"] = round(round((c_q - 0.5 * w) * 20.0) / 20.0, 4)

    # 全轨 MIXER 统一量化至 0.05 干净栅格（含未成段的单点/2连滑键）
    for ev in events:
        ev["pos"] = round(round(float(ev["pos"]) * 20.0) / 20.0, 4)

    return events, stats


def shape_dual_mixer_choreography(
    left_events: List[Dict],
    right_events: List[Dict],
) -> Tuple[List[Dict], List[Dict], Dict[str, int]]:
    """V1.2.2 双 MIXER（MIXER/MIXER）对称编排与大红键点睛塑形。

    仅在左右板型均为 MIXER 时调用，对已通过防放置塑形的左右滑轨执行三项双滑板专属编排：
    1. 双侧同向齐扫 / 镜像波浪交替（Parallel vs Mirror Dual-Sweep）：
       检出所有连续同步双侧齐扫段落（len>=3, gap<=0.19 小节），偶段落做同向齐扫、奇段落做上下镜像对称波；
    2. 齐扫落点宽红重音（Wide Landing Accent）：
       在 >=4 颗连续双侧齐扫的收尾落点，将双侧末键同步加宽至 wid=3.5（整小节头 4.0）增强爆发观赏性；
    3. 大跨度位移过渡宽键（Wide Jump Accent）：
       在单侧稀疏支点拍遇到 >=2.1 单位纵轴大跳前，适度放置 wid=3.0 宽红锚点柔化位移手感（每侧上限 <=8%）。
    """
    stats = {
        "parallel_sweeps": 0,
        "mirror_sweeps": 0,
        "wide_landings": 0,
        "wide_jump_accents": 0,
    }
    if not left_events or not right_events:
        return left_events, right_events, stats

    def _safe_pos(center: float, wid: float) -> float:
        half = 0.5 * wid
        if wid >= 4.9:
            return round(round((2.5 - half) * 20.0) / 20.0, 4)
        c = float(np.clip(center, half + 0.05, 5.0 - half - 0.05))
        return round(round((c - half) * 20.0) / 20.0, 4)

    # 1. 配对同时刻 L+R 音符（容差 <=0.025 小节）
    r_times = np.array([float(e["time"]) for e in right_events], dtype=np.float64)
    sim_pairs: List[Tuple[int, int, float]] = []
    used_r = set()
    for li, le in enumerate(left_events):
        lt = float(le["time"])
        ri_cand = int(np.searchsorted(r_times, lt))
        best_ri = None
        best_d = 0.026
        for cand in (ri_cand - 1, ri_cand):
            if 0 <= cand < len(right_events) and cand not in used_r:
                d = abs(float(r_times[cand]) - lt)
                if d < best_d:
                    best_d = d
                    best_ri = cand
        if best_ri is not None:
            used_r.add(best_ri)
            sim_pairs.append((li, best_ri, lt))

    # 2. 按时间连续性聚类双侧齐扫段落（gap <= 0.19 小节）
    spans: List[List[Tuple[int, int, float]]] = []
    cur_span: List[Tuple[int, int, float]] = []
    for item in sim_pairs:
        if not cur_span:
            cur_span = [item]
        elif (item[2] - cur_span[-1][2]) <= 0.19:
            cur_span.append(item)
        else:
            if len(cur_span) >= 3:
                spans.append(cur_span)
            cur_span = [item]
    if len(cur_span) >= 3:
        spans.append(cur_span)

    in_dual_span_l = set()
    in_dual_span_r = set()
    for s_i, sp in enumerate(spans):
        n = len(sp)
        l_centers = np.array([float(left_events[li]["pos"]) + 0.5 * float(left_events[li].get("wid", 1.5)) for li, _, _ in sp], dtype=np.float64)
        r_centers = np.array([float(right_events[ri]["pos"]) + 0.5 * float(right_events[ri].get("wid", 1.5)) for _, ri, _ in sp], dtype=np.float64)
        l_span_rng = float(l_centers.max() - l_centers.min())
        r_span_rng = float(r_centers.max() - r_centers.min())
        base_curve = l_centers if l_span_rng >= r_span_rng else r_centers
        if max(l_span_rng, r_span_rng) < 1.80:
            u = np.linspace(0.0, 1.0, n)
            going_up = (s_i % 2 == 0)
            if n <= 6:
                base_curve = (0.65 + 3.70 * u) if going_up else (4.35 - 3.70 * u)
            else:
                tri = np.where(u <= 0.5, u / 0.5, (1.0 - u) / 0.5)
                base_curve = (0.65 + 3.70 * tri) if going_up else (4.35 - 3.70 * tri)
        base_curve = np.clip(base_curve, 0.55, 4.45)

        is_parallel = (s_i % 2 == 0)
        if is_parallel:
            stats["parallel_sweeps"] += 1
            l_target = base_curve
            r_target = base_curve
        else:
            stats["mirror_sweeps"] += 1
            l_target = base_curve
            r_target = np.clip(5.0 - base_curve, 0.55, 4.45)

        for k, (li, ri, tb) in enumerate(sp):
            in_dual_span_l.add(li)
            in_dual_span_r.add(ri)
            is_landing = (k == n - 1) and (n >= 4)
            if is_landing:
                is_whole_bar = abs(tb - round(tb)) <= 0.02
                w_land = 4.0 if is_whole_bar else 3.5
                left_events[li]["wid"] = w_land
                right_events[ri]["wid"] = w_land
                # 宽落点居中微偏当前滑轨终点，既大气又不突兀跳变
                lc_land = 0.45 * float(l_target[k]) + 0.55 * 2.50
                rc_land = 0.45 * float(r_target[k]) + 0.55 * 2.50
                left_events[li]["pos"] = _safe_pos(lc_land, w_land)
                right_events[ri]["pos"] = _safe_pos(rc_land, w_land)
                stats["wide_landings"] += 1
            else:
                wl = min(1.5, float(left_events[li].get("wid", 1.5)))
                wr = min(1.5, float(right_events[ri].get("wid", 1.5)))
                left_events[li]["wid"] = round(wl, 2)
                right_events[ri]["wid"] = round(wr, 2)
                left_events[li]["pos"] = _safe_pos(float(l_target[k]), wl)
                right_events[ri]["pos"] = _safe_pos(float(r_target[k]), wr)

    # 3. 单侧大跳位移前的宽红缓冲锚点（复刻 Xenokega 大键处理位移）
    for evs, span_set in ((left_events, in_dual_span_l), (right_events, in_dual_span_r)):
        cap = max(2, int(len(evs) * 0.08))
        added = 0
        for i in range(len(evs) - 1):
            if added >= cap:
                break
            if i in span_set:
                continue
            cur = evs[i]
            nxt = evs[i + 1]
            if float(cur.get("wid", 1.5)) >= 2.8:
                continue
            dt_next = float(nxt["time"]) - float(cur["time"])
            dt_prev = (float(cur["time"]) - float(evs[i - 1]["time"])) if i > 0 else 9.9
            if not (0.08 <= dt_next <= 0.30):
                continue
            # 仅在支点/段落起点或稀疏过渡拍加宽，绝不打断密集 1/16 连扫滑轨
            if dt_prev < 0.12 and dt_next < 0.12:
                continue
            c_cur = float(cur["pos"]) + 0.5 * float(cur.get("wid", 1.5))
            c_nxt = float(nxt["pos"]) + 0.5 * float(nxt.get("wid", 1.5))
            if abs(c_nxt - c_cur) >= 2.10:
                w_acc = 3.0
                cur["wid"] = w_acc
                cur["pos"] = _safe_pos(0.5 * (c_cur + 2.50), w_acc)
                added += 1
                stats["wide_jump_accents"] += 1

    # 4. 统一安全边界收口：确保所有侧板宽键完整落在 [0.0, 5.0] 可视轨内，不裁切出界
    for evs in (left_events, right_events):
        for ev in evs:
            w = float(ev.get("wid", 1.5))
            c = float(ev["pos"]) + 0.5 * w
            ev["pos"] = _safe_pos(c, w)

    return left_events, right_events, stats


def apply_dual_mixer_front_relief(
    front_events: List[Dict],
    left_events: List[Dict],
    right_events: List[Dict],
    front_type_probs: Optional[np.ndarray] = None,
    grid_div: int = 48,
    bpm: float = 160.0,
) -> Tuple[List[Dict], Dict[str, int]]:
    """V1.2.2 双 MIXER 三面双手协同与防卡手终审（就地修剪 left/right 冲突键并返回新 front_events）。

    四重物理可玩性铁律：
    1. 清除孤立 1~2 颗偶发双侧突袭（仅保留 >=3 拍的成段高潮双扫），防止单侧滑轨途中对侧突然蹦出卡手；
    2. 双侧齐扫前后留足 ~135ms 物理换手缓冲窗（且绝不与正面 HOLD 撞车），窗口内干净释放正面非黄条键；
    3. 正面双手锁死避让：当正面出现 2/3 押和弦或高速 2 手交互流（<115ms 且跨度 >=1.4）时，
       - 若侧面为孤立/边缘单滑键，直接清除侧面冲突键保正面流畅；
       - 若侧面正处于连续滑轨中而正面是双押，优先剔除与侧面同侧的那颗正面键，形成「单手滑板+异手单点」绝佳协同；
    4. 单侧滑板领地保护（零跨屏拧麻花）：
       - 左侧滑板活跃时，左手占左轨 → 正面键必须收敛在右手舒适区 center >= 1.75；
       - 右侧滑板活跃时，右手占右轨 → 正面键必须收敛在左手舒适区 center <= 3.25。
    """
    stats = {
        "dual_sweep_windows": 0,
        "front_notes_relieved": 0,
        "isolated_sim_pruned": 0,
        "mixer_handlock_pruned": 0,
        "front_territory_clamped": 0,
    }
    if not front_events or (not left_events and not right_events):
        return front_events, stats

    sec_per_bar = 240.0 / max(float(bpm), 30.0)
    # 物理换手缓冲（约 135ms，至少 1/16 小节，最多 0.14 小节）
    hand_pad = float(np.clip(0.135 / sec_per_bar, 0.0625, 0.14))
    single_pad = float(np.clip(0.105 / sec_per_bar, 0.068, 0.095))

    # --- 步骤 1：聚类所有同时刻 L+R 配对，剔除偶发 1~2 拍孤立双侧突袭，并避让正面 HOLD ---
    front_holds = [
        (float(e["time"]), float(e.get("end_time", e["time"])))
        for e in front_events
        if str(e["type"]).upper() == "HOLD"
    ]

    def _hits_front_hold(tb: float, pad: float) -> bool:
        for hs, he in front_holds:
            if (hs - pad) <= tb <= (he + pad):
                return True
        return False

    def _find_sim_spans(l_evs: List[Dict], r_evs: List[Dict]) -> List[List[Tuple[int, int, float]]]:
        if not l_evs or not r_evs:
            return []
        rt = np.array([float(e["time"]) for e in r_evs], dtype=np.float64)
        pairs: List[Tuple[int, int, float]] = []
        used_r = set()
        for li, le in enumerate(l_evs):
            lt = float(le["time"])
            ri_c = int(np.searchsorted(rt, lt))
            best_ri, best_d = None, 0.026
            for c in (ri_c - 1, ri_c):
                if 0 <= c < len(r_evs) and c not in used_r:
                    d = abs(float(rt[c]) - lt)
                    if d < best_d:
                        best_d = d
                        best_ri = c
            if best_ri is not None:
                used_r.add(best_ri)
                pairs.append((li, best_ri, 0.5 * (lt + float(rt[best_ri]))))
        spans: List[List[Tuple[int, int, float]]] = []
        cur: List[Tuple[int, int, float]] = []
        for p in pairs:
            if not cur:
                cur = [p]
            elif (p[2] - cur[-1][2]) <= 0.19:
                cur.append(p)
            else:
                spans.append(cur)
                cur = [p]
        if cur:
            spans.append(cur)
        return spans

    raw_spans = _find_sim_spans(left_events, right_events)
    drop_l = set()
    drop_r = set()
    valid_windows: List[Tuple[float, float]] = []

    def _local_run_support(evs: List[Dict], idx: int) -> int:
        tb = float(evs[idx]["time"])
        return sum(1 for e in evs if 0.01 < abs(float(e["time"]) - tb) <= 0.25)

    for sp in raw_spans:
        # 剔除与正面 HOLD 距离 < hand_pad 的齐扫边缘点
        clean_sp = []
        for li, ri, tb in sp:
            if _hits_front_hold(tb, hand_pad):
                # 退回单侧：保留局部连贯性更低被删掉的一侧，让 HOLD 自由呼吸
                if _local_run_support(left_events, li) >= _local_run_support(right_events, ri):
                    drop_r.add(ri)
                else:
                    drop_l.add(li)
                stats["isolated_sim_pruned"] += 1
            else:
                clean_sp.append((li, ri, tb))

        if len(clean_sp) < 3:
            # 1~2 拍孤立同时 L+R（如 Bar 79.9375 突袭）：只保留更有滑轨连贯性的一侧
            for li, ri, _ in clean_sp:
                sup_l = _local_run_support(left_events, li)
                sup_r = _local_run_support(right_events, ri)
                if sup_l >= sup_r:
                    drop_r.add(ri)
                else:
                    drop_l.add(li)
                stats["isolated_sim_pruned"] += 1
        else:
            valid_windows.append((clean_sp[0][2] - hand_pad, clean_sp[-1][2] + hand_pad))

    if drop_l:
        left_events[:] = [e for i, e in enumerate(left_events) if i not in drop_l]
    if drop_r:
        right_events[:] = [e for i, e in enumerate(right_events) if i not in drop_r]
    stats["dual_sweep_windows"] = len(valid_windows)

    # --- 步骤 2：双侧齐扫窗 + 135ms 换手缓冲内，干净释放所有冲突正面非 HOLD 键 ---
    kept_front: List[Dict] = []
    valid_windows.sort()
    for ev in front_events:
        if str(ev["type"]).upper() == "HOLD":
            kept_front.append(dict(ev))
            continue
        tb = float(ev["time"])
        if any(ws <= tb <= we for ws, we in valid_windows):
            stats["front_notes_relieved"] += 1
            continue
        kept_front.append(dict(ev))

    # --- 步骤 3：正面双手锁死（多押/高速双手交互）与单侧 MIXER 协同消解 ---
    def _build_times(evs: List[Dict]) -> np.ndarray:
        return np.array([float(e["time"]) for e in evs], dtype=np.float64) if evs else np.zeros((0,), dtype=np.float64)

    def _side_run_len_near(evs: List[Dict], t_arr: np.ndarray, tb: float, tol: float) -> Tuple[int, List[int]]:
        if len(t_arr) == 0:
            return 0, []
        near_idxs = [i for i in range(len(t_arr)) if abs(float(t_arr[i]) - tb) <= tol]
        if not near_idxs:
            return 0, []
        # 检查所在连续滑轨长度
        i0 = near_idxs[0]
        lo, hi = i0, i0
        while lo > 0 and (float(t_arr[lo]) - float(t_arr[lo - 1])) <= 0.19:
            lo -= 1
        while hi + 1 < len(t_arr) and (float(t_arr[hi + 1]) - float(t_arr[hi])) <= 0.19:
            hi += 1
        return (hi - lo + 1), near_idxs

    # 3A. 找出正面多押（含 Hold+Tap 同时占 2+ 手）与高速双手交替流
    f_by_t: Dict[float, List[int]] = {}
    for idx, ev in enumerate(kept_front):
        f_by_t.setdefault(round(float(ev["time"]), 4), []).append(idx)

    drop_front_idx = set()
    drop_l2 = set()
    drop_r2 = set()
    l_t = _build_times(left_events)
    r_t = _build_times(right_events)

    for tb, idxs in sorted(f_by_t.items()):
        # 计算本时刻正面活跃 HOLD 数（不含本拍刚起头的）
        active_holds_here = sum(
            1 for ev in kept_front
            if str(ev["type"]).upper() == "HOLD" and float(ev["time"]) < tb - 0.015 and float(ev.get("end_time", ev["time"])) > tb + 0.015
        )
        total_f_hands = len(idxs) + active_holds_here
        if total_f_hands < 2:
            continue

        l_rlen, l_near = _side_run_len_near(left_events, l_t, tb, single_pad)
        r_rlen, r_near = _side_run_len_near(right_events, r_t, tb, single_pad)
        if not l_near and not r_near:
            continue

        # 正面三押或含活跃 HOLD 的多押：绝不叠加侧面滑板，清除侧面冲突键
        if total_f_hands >= 3 or active_holds_here >= 1 or (l_near and r_near):
            drop_l2.update(l_near)
            drop_r2.update(r_near)
            stats["mixer_handlock_pruned"] += len(l_near) + len(r_near)
            continue

        # 正面普通双押 + 单侧 MIXER：
        # 若侧面只是孤立/短滑（<4 颗），清侧面保正面双押；若侧面是长滑轨（>=4 颗），把正面同侧那颗蓝键让给滑板！
        non_hold_idxs = [i for i in idxs if str(kept_front[i]["type"]).upper() != "HOLD"]
        if l_near:
            if l_rlen >= 4 and len(non_hold_idxs) >= 1:
                leftmost = min(non_hold_idxs, key=lambda i: float(kept_front[i]["pos"]) + 0.5 * float(kept_front[i].get("wid", 1.0)))
                drop_front_idx.add(leftmost)
                stats["front_notes_relieved"] += 1
            else:
                drop_l2.update(l_near)
                stats["mixer_handlock_pruned"] += len(l_near)
        elif r_near:
            if r_rlen >= 4 and len(non_hold_idxs) >= 1:
                rightmost = max(non_hold_idxs, key=lambda i: float(kept_front[i]["pos"]) + 0.5 * float(kept_front[i].get("wid", 1.0)))
                drop_front_idx.add(rightmost)
                stats["front_notes_relieved"] += 1
            else:
                drop_r2.update(r_near)
                stats["mixer_handlock_pruned"] += len(r_near)

    if drop_front_idx:
        kept_front = [e for i, e in enumerate(kept_front) if i not in drop_front_idx]
    if drop_l2:
        left_events[:] = [e for i, e in enumerate(left_events) if i not in drop_l2]
    if drop_r2:
        right_events[:] = [e for i, e in enumerate(right_events) if i not in drop_r2]

    # 3B. 高速 2 手正面交互流（dt < 115ms 且 |dc| >= 1.4）期间若撞上孤立/短滑板，清理侧面防三手卡死
    l_t = _build_times(left_events)
    r_t = _build_times(right_events)
    drop_l3 = set()
    drop_r3 = set()
    kept_front.sort(key=lambda e: (float(e["time"]), float(e["pos"])))
    for i in range(1, len(kept_front)):
        a, b = kept_front[i - 1], kept_front[i]
        if str(a["type"]).upper() != "NORMAL" or str(b["type"]).upper() != "NORMAL":
            continue
        dt_ms = (float(b["time"]) - float(a["time"])) * sec_per_bar * 1000.0
        ca = float(a["pos"]) + 0.5 * float(a.get("wid", 1.0))
        cb = float(b["pos"]) + 0.5 * float(b.get("wid", 1.0))
        if 10.0 < dt_ms < 115.0 and abs(cb - ca) >= 1.40:
            tb = float(b["time"])
            _, ln = _side_run_len_near(left_events, l_t, tb, single_pad)
            _, rn = _side_run_len_near(right_events, r_t, tb, single_pad)
            drop_l3.update(ln)
            drop_r3.update(rn)
    if drop_l3:
        left_events[:] = [e for i, e in enumerate(left_events) if i not in drop_l3]
        stats["mixer_handlock_pruned"] += len(drop_l3)
    if drop_r3:
        right_events[:] = [e for i, e in enumerate(right_events) if i not in drop_r3]
        stats["mixer_handlock_pruned"] += len(drop_r3)

    # --- 步骤 4：单侧 MIXER 领地保护（左手滑左板时正面不闯入最左沿；右手滑右板时正面不闯入最右沿）---
    l_t = _build_times(left_events)
    r_t = _build_times(right_events)

    def _side_active(t_arr: np.ndarray, tb: float, tol: float) -> bool:
        if len(t_arr) == 0:
            return False
        idx = int(np.searchsorted(t_arr, tb))
        for c in (idx - 1, idx):
            if 0 <= c < len(t_arr) and abs(float(t_arr[c]) - tb) <= tol:
                return True
        return False

    def _overlaps_other_front(idx_self: int, cand_pos: float, wid: float, tb: float) -> bool:
        for j, o in enumerate(kept_front):
            if j == idx_self:
                continue
            ot = float(o["time"])
            oe = float(o.get("end_time", ot))
            ow = float(o.get("wid", 1.0))
            op = float(o["pos"])
            is_hold = str(o["type"]).upper() == "HOLD"
            time_hit = (abs(ot - tb) <= 0.015) or (is_hold and (ot - 0.015) <= tb <= (oe + 0.045))
            if time_hit and max(cand_pos, op - 0.08) < min(cand_pos + wid, op + ow + 0.08):
                return True
        return False

    # 对连续进入单侧禁区的正面 CHAIN 段做整体线性压缩（保留斜率不压扁堆叠）
    n_f = len(kept_front)
    visited = set()
    for i in range(n_f):
        if i in visited:
            continue
        ev = kept_front[i]
        tb = float(ev["time"])
        has_l = _side_active(l_t, tb, single_pad)
        has_r = _side_active(r_t, tb, single_pad)
        if has_l == has_r:
            continue
        # 检测连续正面 CHAIN 段（同属一侧滑板活跃期）
        if str(ev["type"]).upper() == "CHAIN":
            run = [i]
            j = i + 1
            while j < n_f and str(kept_front[j]["type"]).upper() == "CHAIN":
                if (float(kept_front[j]["time"]) - float(kept_front[run[-1]]["time"])) > 0.085:
                    break
                tj = float(kept_front[j]["time"])
                if _side_active(l_t, tj, single_pad) != has_l or _side_active(r_t, tj, single_pad) != has_r:
                    break
                run.append(j)
                j += 1
            if len(run) >= 2:
                cs = [float(kept_front[k]["pos"]) + 0.5 * float(kept_front[k].get("wid", 1.0)) for k in run]
                if has_l and min(cs) < 1.75:
                    lo_c, hi_c = min(cs), max(cs)
                    for k, c_old in zip(run, cs):
                        visited.add(k)
                        w = float(kept_front[k].get("wid", 1.0))
                        c_new = 1.90 + (c_old - lo_c) / max(hi_c - lo_c, 0.5) * min(2.45, max(1.0, hi_c - lo_c))
                        c_new = float(np.clip(c_new, 1.85, 5.0 - 0.5 * w))
                        cand_p = round(c_new - 0.5 * w, 4)
                        if not _overlaps_other_front(k, cand_p, w, float(kept_front[k]["time"])):
                            kept_front[k]["pos"] = cand_p
                            stats["front_territory_clamped"] += 1
                    continue
                if has_r and max(cs) > 3.25:
                    lo_c, hi_c = min(cs), max(cs)
                    for k, c_old in zip(run, cs):
                        visited.add(k)
                        w = float(kept_front[k].get("wid", 1.0))
                        c_new = 0.65 + (c_old - lo_c) / max(hi_c - lo_c, 0.5) * min(2.45, max(1.0, hi_c - lo_c))
                        c_new = float(np.clip(c_new, 0.5 * w, 3.15))
                        cand_p = round(c_new - 0.5 * w, 4)
                        if not _overlaps_other_front(k, cand_p, w, float(kept_front[k]["time"])):
                            kept_front[k]["pos"] = cand_p
                            stats["front_territory_clamped"] += 1
                    continue

        # 单个普通键/长条安全右移或左移
        w = float(ev.get("wid", 1.0))
        c = float(ev["pos"]) + 0.5 * w
        cand_c = None
        if has_l and c < 1.75:
            cand_c = float(np.clip(1.85 + 0.55 * c, 1.85, 5.0 - 0.5 * w))
        elif has_r and c > 3.25:
            cand_c = float(np.clip(3.15 - 0.55 * (5.0 - c), 0.5 * w, 3.15))
        if cand_c is not None:
            cand_p = round(cand_c - 0.5 * w, 4)
            if not _overlaps_other_front(i, cand_p, w, tb):
                ev["pos"] = cand_p
                stats["front_territory_clamped"] += 1

    return kept_front, stats


def apply_single_mixer_hand_relief(
    front_events: List[Dict],
    left_events: List[Dict],
    right_events: List[Dict],
    left_region: str,
    right_region: str,
    bpm: float = 160.0,
) -> Tuple[List[Dict], Dict[str, int]]:
    """V1.2.4 单侧 MIXER（MIXER/PAD 或 PAD/MIXER）单手减压与领地保护。

    响应社区 HF「单手压力暴大」反馈，将双滑板的物理双手协同能力扩展到最常用的 MIXER+PAD 板型：
    1. 正面双/三押锁手消解：滑板侧活跃期间若正面撞上多押，三押/长条混押清滑板，双押配长滑轨则卸掉滑板同侧正面键；
    2. 空手领地保护：左 MIXER 活跃时正面收敛至右手舒适区（center >= 1.65），右 MIXER 活跃时收敛至左手区（center <= 3.35），
       杜绝空手跨屏大拉扯；
    3. 单手超负荷蓝流减负：单手被滑板锁住期间，若正面出现 >=4 颗连续高速蓝键（<125ms，单手 >8 NPS），
       保留首颗蓝锚点并将后续顺滑转为单手「蓝起红滑（Tap -> Chain）」，彻底解放单手耐力。
    """
    stats = {
        "mixer_handlock_pruned": 0,
        "front_chord_relieved": 0,
        "front_territory_clamped": 0,
        "single_hand_streams_slid": 0,
    }
    l_is_mix = str(left_region).upper() == "MIXER"
    r_is_mix = str(right_region).upper() == "MIXER"
    if l_is_mix == r_is_mix or not front_events:
        return front_events, stats

    mix_evs = left_events if l_is_mix else right_events
    if not mix_evs:
        return front_events, stats

    sec_per_bar = 240.0 / max(float(bpm), 30.0)
    single_pad = float(np.clip(0.095 / sec_per_bar, 0.055, 0.090))

    kept_front = [dict(e) for e in front_events]
    kept_front.sort(key=lambda e: (round(float(e["time"]), 5), float(e["pos"])))

    def _mix_times() -> np.ndarray:
        return np.array([float(e["time"]) for e in mix_evs], dtype=np.float64) if mix_evs else np.zeros((0,), dtype=np.float64)

    def _mix_run_near(t_arr: np.ndarray, tb: float, tol: float) -> Tuple[int, List[int]]:
        if len(t_arr) == 0:
            return 0, []
        near = [i for i in range(len(t_arr)) if abs(float(t_arr[i]) - tb) <= tol]
        if not near:
            return 0, []
        i0 = near[0]
        lo, hi = i0, i0
        while lo > 0 and (float(t_arr[lo]) - float(t_arr[lo - 1])) <= 0.19:
            lo -= 1
        while hi + 1 < len(t_arr) and (float(t_arr[hi + 1]) - float(t_arr[hi])) <= 0.19:
            hi += 1
        return (hi - lo + 1), near

    # 1. 正面多押 vs 单侧 MIXER 锁手消解
    mt = _mix_times()
    f_by_t: Dict[float, List[int]] = {}
    for idx, ev in enumerate(kept_front):
        f_by_t.setdefault(round(float(ev["time"]), 4), []).append(idx)

    drop_f = set()
    drop_m = set()
    for tb, idxs in sorted(f_by_t.items()):
        active_holds = sum(
            1 for ev in kept_front
            if str(ev["type"]).upper() == "HOLD" and float(ev["time"]) < tb - 0.015 and float(ev.get("end_time", ev["time"])) > tb + 0.015
        )
        total_hands = len(idxs) + active_holds
        if total_hands < 2:
            continue
        rlen, near = _mix_run_near(mt, tb, single_pad)
        if not near:
            continue
        if total_hands >= 3 or active_holds >= 1:
            drop_m.update(near)
            stats["mixer_handlock_pruned"] += len(near)
        else:
            non_h = [i for i in idxs if str(kept_front[i]["type"]).upper() != "HOLD"]
            if rlen >= 4 and len(non_h) >= 1:
                pick = (
                    min(non_h, key=lambda i: float(kept_front[i]["pos"]) + 0.5 * float(kept_front[i].get("wid", 1.0)))
                    if l_is_mix
                    else max(non_h, key=lambda i: float(kept_front[i]["pos"]) + 0.5 * float(kept_front[i].get("wid", 1.0)))
                )
                drop_f.add(pick)
                stats["front_chord_relieved"] += 1
            else:
                drop_m.update(near)
                stats["mixer_handlock_pruned"] += len(near)

    if drop_f:
        kept_front = [e for i, e in enumerate(kept_front) if i not in drop_f]
    if drop_m:
        mix_evs[:] = [e for i, e in enumerate(mix_evs) if i not in drop_m]

    # 2. 空手舒适领地保护（左 MIXER 活跃期正面不闯最左沿 <1.65；右 MIXER 活跃期不闯最右沿 >3.35）
    mt = _mix_times()
    if len(mt) == 0:
        return kept_front, stats

    def _mix_active(tb: float) -> bool:
        idx = int(np.searchsorted(mt, tb))
        for c in (idx - 1, idx):
            if 0 <= c < len(mt) and abs(float(mt[c]) - tb) <= single_pad:
                return True
        return False

    def _overlaps_other(idx_self: int, cand_p: float, wid: float, tb: float) -> bool:
        for j, o in enumerate(kept_front):
            if j == idx_self:
                continue
            ot = float(o["time"])
            oe = float(o.get("end_time", ot))
            is_h = str(o["type"]).upper() == "HOLD"
            if abs(ot - tb) <= 0.015 or (is_h and (ot - 0.015) <= tb <= (oe + 0.045)):
                op = float(o["pos"])
                ow = float(o.get("wid", 1.0))
                if max(cand_p, op - 0.06) < min(cand_p + wid, op + ow + 0.06):
                    return True
        return False

    for i, ev in enumerate(kept_front):
        tb = float(ev["time"])
        if not _mix_active(tb):
            continue
        w = float(ev.get("wid", 1.0))
        c = float(ev["pos"]) + 0.5 * w
        cand_c = None
        if l_is_mix and c < 1.65:
            cand_c = float(np.clip(1.75 + 0.55 * c, 1.75, 5.0 - 0.5 * w))
        elif r_is_mix and c > 3.35:
            cand_c = float(np.clip(3.25 - 0.55 * (5.0 - c), 0.5 * w, 3.25))
        if cand_c is not None:
            cand_p = round(round((cand_c - 0.5 * w) * 10.0) / 10.0, 4)
            if not _overlaps_other(i, cand_p, w, tb):
                ev["pos"] = cand_p
                stats["front_territory_clamped"] += 1

    # 3. 单手超负荷蓝流减负（滑板连续占手期间，正面 >=4 连 <125ms 单蓝流转为蓝起红滑）
    max_dt_b = 0.125 / sec_per_bar
    i = 0
    n_f = len(kept_front)
    while i < n_f:
        if str(kept_front[i]["type"]).upper() != "NORMAL" or not _mix_active(float(kept_front[i]["time"])):
            i += 1
            continue
        j = i + 1
        while j < n_f:
            if str(kept_front[j]["type"]).upper() != "NORMAL":
                break
            dt_b = float(kept_front[j]["time"]) - float(kept_front[j - 1]["time"])
            if not (0.012 < dt_b <= max_dt_b) or not _mix_active(float(kept_front[j]["time"])):
                break
            j += 1
        if (j - i) >= 4:
            # 确认这一段滑板确实是连续运行（>=3 颗）
            rlen_s, _ = _mix_run_near(mt, float(kept_front[i]["time"]), 0.18)
            if rlen_s >= 3:
                lo_x = 1.75 if l_is_mix else 0.55
                hi_x = 4.40 if l_is_mix else 3.25
                x0 = float(kept_front[i]["pos"]) + 0.5 * float(kept_front[i].get("wid", 1.0))
                dir_s = 1.0 if x0 < 0.5 * (lo_x + hi_x) else -1.0
                cur_c = float(np.clip(x0, lo_x, hi_x))
                for k in range(i + 1, j):
                    ek = kept_front[k]
                    ek["type"] = "CHAIN"
                    ek["wid"] = 1.0
                    nxt_c = cur_c + dir_s * 0.48
                    if nxt_c > hi_x:
                        dir_s = -1.0
                        nxt_c = cur_c + dir_s * 0.48
                    elif nxt_c < lo_x:
                        dir_s = 1.0
                        nxt_c = cur_c + dir_s * 0.48
                    cur_c = float(np.clip(nxt_c, lo_x, hi_x))
                    ek["pos"] = round(round((cur_c - 0.5) * 10.0) / 10.0, 4)
                stats["single_hand_streams_slid"] += 1
        i = j

    return kept_front, stats


def apply_front_side_handshake(
    front_events: List[Dict],
    left_events: List[Dict],
    right_events: List[Dict],
    front_type_probs: Optional[np.ndarray] = None,
    grid_div: int = 48,
    enable_spotlight_handoff: bool = True,
) -> Tuple[List[Dict], Dict[str, int]]:
    """V0.9 正侧双向握手（免重训 Stage 2）：
    1. 同刻空间避让微调：左侧重拍时，正面同刻挤在左沿（pos<1.65）的单键温和右移，右侧同理左移；
    2. 高置信侧面独奏接管（F=0 聚光灯）：当侧面高置信爆发（_score>=0.85）撞上正面弱单键（p_front<0.45）时，
       把该拍干净让位给侧面独奏，复现 [PRAW] / Xenokega 的正侧呼应呼吸感。
    """
    stats = {"front_nudged_away": 0, "side_spotlight_handoff": 0}
    if not front_events or (not left_events and not right_events):
        for e in left_events:
            e.pop("_score", None)
        for e in right_events:
            e.pop("_score", None)
        return front_events, stats

    # 按时间建立快速索引
    f_by_time: Dict[float, List[int]] = {}
    for idx, ev in enumerate(front_events):
        k = round(float(ev["time"]), 4)
        f_by_time.setdefault(k, []).append(idx)

    # 收集强侧面时刻表
    l_times = [(float(e["time"]), float(e.get("_score", 0.5)), float(e.get("wid", 2.0))) for e in left_events]
    r_times = [(float(e["time"]), float(e.get("_score", 0.5)), float(e.get("wid", 2.0))) for e in right_events]
    for e in left_events:
        e.pop("_score", None)
    for e in right_events:
        e.pop("_score", None)

    l_t_arr = np.array([x[0] for x in l_times], dtype=np.float64) if l_times else np.zeros((0,), dtype=np.float64)
    r_t_arr = np.array([x[0] for x in r_times], dtype=np.float64) if r_times else np.zeros((0,), dtype=np.float64)

    def _nearest_side(t_bar: float, arr: np.ndarray, meta: List[Tuple[float, float, float]], tol: float = 0.036):
        if len(arr) == 0:
            return None
        pos_i = int(np.searchsorted(arr, t_bar))
        best = None
        best_d = tol + 1e-6
        for cand in (pos_i - 1, pos_i):
            if 0 <= cand < len(arr):
                d = abs(float(arr[cand]) - t_bar)
                if d < best_d:
                    best_d = d
                    best = meta[cand]
        return best

    drop_indices = set()
    new_front = [dict(e) for e in front_events]
    p_front_any = (1.0 - front_type_probs[:, 0]) if front_type_probs is not None else None

    for k_bar, idxs in f_by_time.items():
        # 仅微调单键 Tap/Chain（不动双/三押和弦与 Hold，防止破坏已解好的手序）
        if len(idxs) != 1:
            continue
        i = idxs[0]
        ev = new_front[i]
        ntype = str(ev["type"]).upper()
        if ntype == "HOLD":
            continue

        hit_l = _nearest_side(k_bar, l_t_arr, l_times)
        hit_r = _nearest_side(k_bar, r_t_arr, r_times)
        if hit_l is not None and hit_r is not None:
            continue  # 双侧同时拍，居中保持即可

        side_hit = hit_l if hit_l is not None else hit_r
        if side_hit is None:
            continue

        _, s_sc, _ = side_hit
        # 2. 高置信侧面独奏接管（仅针对低置信孤立蓝键 Tap）
        if enable_spotlight_handoff and ntype == "NORMAL" and p_front_any is not None and s_sc >= 0.85:
            st = int(np.clip(round(k_bar * grid_div), 0, len(p_front_any) - 1))
            if float(p_front_any[st]) < 0.45:
                drop_indices.add(i)
                stats["side_spotlight_handoff"] += 1
                continue

        # 1. 异侧空间避让微调（统一按中心坐标 center = left_edge + 0.5 * wid 计算，且严禁把音符推进活跃黄条体）
        wid = float(ev.get("wid", 1.0))
        center = float(ev["pos"]) + 0.5 * wid
        cand_pos = None
        if hit_l is not None and center < 1.65:
            new_center = min(5.0 - 0.5 * wid, center + 0.90)
            cand_pos = round(new_center - 0.5 * wid, 4)
        elif hit_r is not None and center > 3.35:
            new_center = max(0.5 * wid, center - 0.90)
            cand_pos = round(new_center - 0.5 * wid, 4)

        if cand_pos is not None:
            hits_active_hold = any(
                str(o["type"]).upper() == "HOLD"
                and (float(o["time"]) - 0.015) <= k_bar <= (float(o.get("end_time", o["time"])) + 0.045)
                and max(cand_pos, float(o["pos"]) - 0.08) < min(cand_pos + wid, float(o["pos"]) + float(o.get("wid", 1.0)) + 0.08)
                for o in new_front
            )
            if not hits_active_hold:
                ev["pos"] = cand_pos
                stats["front_nudged_away"] += 1

    if drop_indices:
        new_front = [e for idx, e in enumerate(new_front) if idx not in drop_indices]
    return new_front, stats


def decode_crash_side_events(
    drums_wav_path: str,
    front_events: List[Dict],
    bpm: float,
    offset_sec: float,
    left_region: str,
    right_region: str,
    side_density_scale: float = 1.0,
    two_finger_mode: bool = False,
    max_total_fingers: Optional[int] = None,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
) -> Tuple[List[Dict], List[Dict], Dict[str, int]]:
    """「仅采 Crash 镲片与乐句重音」侧面模式（专为 average键盘 等高密正面键盘谱设计）。

    直接分析 Demucs 分离出的 drums 轨高频镲片频段（5.5~11kHz 瞬态突跃 + 260ms 金属长余振），
    过滤掉短促底鼓/军鼓/闭镲，只在真正的 Crash 镲片与大乐句爆发点落干脆的 PAD 点缀：
    - MIXER+PAD / PAD+MIXER：仅在 PAD 侧落 Crash 蓝键，绝不在 MIXER 侧乱掉零碎红键
    - PAD+PAD：超大乐句头/破静 Crash 给双侧对称拍（指力允许时），其余按正面空手侧交替落单侧 PAD
    """
    import librosa

    l_reg = parse_region_id(left_region)
    r_reg = parse_region_id(right_region)
    stats = {"crashes_detected": 0, "left_notes": 0, "right_notes": 0, "suppressed_finger_limit": 0}
    if l_reg == REGION_TO_ID["NONE"] and r_reg == REGION_TO_ID["NONE"]:
        return [], [], stats

    y, sr = librosa.load(str(drums_wav_path), sr=22050, mono=True)
    if len(y) < sr // 2:
        return [], [], stats

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    hi_band = S[(freqs >= 5500.0) & (freqs <= 11000.0)].mean(axis=0)
    hi_db = librosa.power_to_db(hi_band + 1e-10, ref=np.max)
    times = librosa.frames_to_time(np.arange(len(hi_band)), sr=sr, hop_length=256)

    sec_per_bar = 60.0 / (bpm / 4.0)
    dur_sec = float(times[-1])
    max_half_bars = int(np.floor((dur_sec - offset_sec - 0.15) / (sec_per_bar * 0.5)))
    if max_half_bars <= 0:
        return [], [], stats

    # 1. 扫描所有半小节强拍（0.0, 0.5, 1.0, ...）计算高频突跃与 260ms 金属延音
    cand_rows = []
    for hb in range(0, max_half_bars + 1):
        bar = hb * 0.5
        if start_bar_filter is not None and bar < start_bar_filter - 1e-6:
            continue
        if end_bar_filter is not None and bar >= end_bar_filter - 1e-6:
            continue
        t = bar * sec_per_bar + offset_sec
        if t < 0.02 or t + 0.28 >= dur_sec:
            continue
        m_pre = (times >= t - 0.10) & (times < t - 0.015)
        m_atk = (times >= t - 0.015) & (times <= t + 0.055)
        m_sus = (times > t + 0.055) & (times <= t + 0.32)
        if not (m_atk.any() and m_sus.any()):
            continue
        pre_e = float(hi_db[m_pre].mean()) if m_pre.any() else -70.0
        atk_e = float(hi_db[m_atk].max())
        sus_e = float(hi_db[m_sus].mean())
        jump = atk_e - pre_e
        cand_rows.append((bar, pre_e, atk_e, sus_e, jump))

    if not cand_rows:
        return [], [], stats

    active_sus = [r[3] for r in cand_rows if r[2] > -22.0]
    med_sus = float(np.median(active_sus)) if active_sus else -14.0

    # 依据 side_density_scale 动态微调灵敏度（默认 1.0 精准抓真 Crash；<0.8 只留超大乐句头 Crash）
    scale = float(np.clip(side_density_scale, 0.4, 1.6))
    sus_margin = 2.6 - (scale - 1.0) * 2.0
    jump_min = max(2.5, 4.5 - (scale - 1.0) * 1.5)
    min_gap_bar = 1.0 if scale < 0.8 else 0.5

    crashes = []
    for bar, pre_e, atk_e, sus_e, jump in cand_rows:
        is_shimmer_crash = (atk_e > -9.0) and (jump >= jump_min) and (sus_e >= max(med_sus + sus_margin, -11.5))
        is_break_crash = (atk_e > -8.5) and (jump >= 12.0) and (sus_e >= -14.5)
        if is_shimmer_crash or is_break_crash:
            is_big = (jump >= 12.0) or (sus_e >= max(med_sus + sus_margin + 2.5, -6.0)) or (abs(bar % 4.0) < 1e-4)
            crashes.append((bar, jump, sus_e, is_big))

    # 最小间距去重（若连续半小节都响且密度调低时，保留更强的那拍）
    filtered_crashes = []
    for item in crashes:
        if filtered_crashes and (item[0] - filtered_crashes[-1][0]) < min_gap_bar - 1e-4:
            if item[2] > filtered_crashes[-1][2]:
                filtered_crashes[-1] = item
        else:
            filtered_crashes.append(item)
    stats["crashes_detected"] = len(filtered_crashes)

    # 2. 统计各 Crash 时刻的正面手指占用与平均位置
    def _front_state_at(bar_t: float) -> Tuple[int, float]:
        cnt = 0
        pos_s = 0.0
        for ev in front_events:
            eb = float(ev["time"])
            ee = float(ev.get("end_time", eb))
            if abs(eb - bar_t) <= 0.025 or (str(ev["type"]).upper() == "HOLD" and eb < bar_t - 0.025 and ee > bar_t + 0.02):
                cnt += 1
                pos_s += float(ev.get("pos", 2.0)) + 0.5 * float(ev.get("wid", 1.0))
        return cnt, (pos_s / cnt if cnt > 0 else 2.5)

    if two_finger_mode:
        max_fingers = 2
    elif max_total_fingers is not None:
        max_fingers = max(2, int(max_total_fingers))
    else:
        max_fingers = 3
    left_events: List[Dict] = []
    right_events: List[Dict] = []
    last_side = "right"

    has_l_pad = l_reg in (REGION_TO_ID["PAD"], REGION_TO_ID["MULTI"])
    has_r_pad = r_reg in (REGION_TO_ID["PAD"], REGION_TO_ID["MULTI"])

    for bar, jump, sus_e, is_big in filtered_crashes:
        f_cnt, f_pos = _front_state_at(bar)
        free_f = max_fingers - f_cnt
        if free_f <= 0:
            # 若正面在 Crash 重拍已经占满指力（如三押），优先把正面最外侧的 1 颗普通键「移交」到侧面 PAD 接 Crash，
            # 既不破坏总指力上限，又绝不漏掉核心 Crash 镲片
            same_t_taps = [
                (idx, ev) for idx, ev in enumerate(front_events)
                if abs(float(ev["time"]) - bar) <= 0.025 and str(ev["type"]).upper() == "NORMAL"
            ]
            if len(same_t_taps) >= 2:
                # 弹出最靠近边缘（左或右）的一颗正面蓝键移交给侧面（按中心坐标判定）
                pop_idx, pop_ev = max(
                    same_t_taps,
                    key=lambda pair: abs((float(pair[1].get("pos", 2.0)) + 0.5 * float(pair[1].get("wid", 1.0))) - 2.5),
                )
                front_events.pop(pop_idx)
                f_cnt, f_pos = _front_state_at(bar)
                free_f = max_fingers - f_cnt
            if free_f <= 0:
                stats["suppressed_finger_limit"] += 1
                continue

        # 决定放哪一侧：优先 PAD 侧，绝不在 MIXER 侧乱掉零碎红键
        targets: List[str] = []
        if has_l_pad and has_r_pad:
            if is_big and free_f >= 2:
                targets = ["left", "right"]
            else:
                # 按正面出键位置选空手侧，正面居中则左右交替
                if f_pos < 2.1:
                    pick = "right"
                elif f_pos > 2.9:
                    pick = "left"
                else:
                    pick = "left" if last_side == "right" else "right"
                targets = [pick]
                last_side = pick
        elif has_r_pad:
            targets = ["right"]
        elif has_l_pad:
            targets = ["left"]
        else:
            # 两侧都是 MIXER 时，在单侧给干脆的两连短滑键表达 Crash
            pick = "left" if last_side == "right" else "right"
            targets = [pick]
            last_side = pick

        for side_key in targets:
            reg_id = l_reg if side_key == "left" else r_reg
            wid_val = 1.5 if reg_id == REGION_TO_ID["MIXER"] else 2.0
            center_val = 2.50 if is_big else (2.85 if side_key == "right" else 2.15)
            pos_val = round(center_val - wid_val * 0.5, 4)
            if reg_id == REGION_TO_ID["MIXER"]:
                evs_to_add = [
                    {"type": "CHAIN", "time": round(bar, 6), "end_time": round(bar, 6), "pos": pos_val, "wid": wid_val},
                ]
                f_cnt_next, _ = _front_state_at(bar + 0.0625)
                if max_fingers - f_cnt_next >= 1:
                    evs_to_add.append(
                        {"type": "CHAIN", "time": round(bar + 0.0625, 6), "end_time": round(bar + 0.0625, 6), "pos": round(2.50 - wid_val * 0.5, 4), "wid": wid_val}
                    )
            else:
                evs_to_add = [
                    {"type": "NORMAL", "time": round(bar, 6), "end_time": round(bar, 6), "pos": pos_val, "wid": wid_val}
                ]
            if side_key == "left":
                left_events.extend(evs_to_add)
                stats["left_notes"] += len(evs_to_add)
            else:
                right_events.extend(evs_to_add)
                stats["right_notes"] += len(evs_to_add)

    return left_events, right_events, stats
