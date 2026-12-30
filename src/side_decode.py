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

    for ev in front_events:
        s_idx = int(round(float(ev["time"]) * grid_div))
        if s_idx < 0 or s_idx >= t_len:
            continue
        wid = float(ev.get("wid", 1.0))
        pos = float(np.clip(float(ev.get("pos", 2.0)) + 0.5 * wid, 0.0, 5.0))
        front_hits[s_idx] += 1
        front_pos_sum[s_idx] += pos
        front_pos_cnt[s_idx] += 1
        if str(ev["type"]).upper() == "HOLD":
            e_idx = min(t_len - 1, max(s_idx, int(round(float(ev.get("end_time", ev["time"])) * grid_div))))
            if e_idx > s_idx:
                front_holds[s_idx + 1 : e_idx + 1] += 1
                front_pos_sum[s_idx + 1 : e_idx + 1] += pos
                front_pos_cnt[s_idx + 1 : e_idx + 1] += 1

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
    l_prev_t, r_prev_t = -999, -999
    l_prev_slot: Optional[int] = None
    r_prev_slot: Optional[int] = None
    last_pad_side = "right"
    stats = {
        "suppressed_finger_limit": 0,
        "ergonomic_tiebreak": 0,
        "mixer_isolated_pruned": 0,
        "dual_pad_balanced": 0,
    }

    for t in range(t_len):
        bar = round(t / float(grid_div), 6)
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
        else:
            cand_l, sc_l = _is_candidate(p_any_l, l_reg, t, l_prev_t)
            cand_r, sc_r = _is_candidate(p_any_r, r_reg, t, r_prev_t)
            if cand_l and not l_avail:
                cand_l = False
            if cand_r and not r_avail:
                cand_r = False

        if not cand_l and not cand_r:
            continue

        # 三面联合指力硬预算检查
        free_fingers = max_fingers - (f_load + l_held + r_held)
        if free_fingers <= 0:
            stats["suppressed_finger_limit"] += int(cand_l) + int(cand_r)
            continue
        # V1.2.1 三面同刻齐发（F+L+R）限流：非大段落整拍头严禁三面乱糊多指，大幅提升目测可读性与可玩性
        is_triface_attempt = (f_load >= 1) and cand_l and cand_r
        allow_triface = False
        if is_triface_attempt:
            if (t % (grid_div * 2) == 0) and sc_l >= 0.62 and sc_r >= 0.62:
                allow_triface = True
            elif l_reg == REGION_TO_ID["PAD"] and r_reg == REGION_TO_ID["PAD"] and (t % grid_div == 0) and sc_l >= 0.58 and sc_r >= 0.58:
                allow_triface = True

        if cand_l and cand_r and (free_fingers == 1 or (is_triface_attempt and not allow_triface)):
            # 仅剩 1 根空闲手指：按正面出键位置的人体工学偏向异侧空手；
            # V1.2 新增强拍 PAD 保护：在 1/4 正拍（底鼓/军鼓）上若一侧为 MIXER 另一侧为 PAD，
            # 避免低优先级 MIXER 连扫尾音把高价值 PAD 重击挤掉！
            adj_l, adj_r = sc_l, sc_r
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
            # 双 PAD 均衡模式下，若本侧原始概率头偏冷，借用更活跃一侧的键型/长条/槽位/键宽分布保证乐感
            if use_dual_pad_balance:
                own_p = float(p_any_l[t] if side_key == "left" else p_any_r[t])
                opp_p = float(p_any_r[t] if side_key == "left" else p_any_l[t])
                if own_p < eff_th_pad and opp_p >= eff_th_pad:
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
                ntype = "HOLD" if float(tp_arr[t, 3]) > float(tp_arr[t, 1]) else "NORMAL"
                wid = _pick_dynamic_width(False, cur_sc) if ntype == "NORMAL" else 2.0
            else:
                tid = int(np.argmax(tp_arr[t, 1:4]))
                ntype = ("NORMAL", "CHAIN", "HOLD")[tid]
                wid = _pick_dynamic_width(ntype == "CHAIN", cur_sc)

            end_bar = bar
            end_t = t
            if ntype == "HOLD":
                end_t = t + max(6, grid_div // 8)
                while end_t < t_len - 1 and float(hb_arr[end_t]) >= 0.42 and (end_t - t) < grid_div * 2:
                    # 若后续帧正面出键叠加本侧长条会突破总指力上限，提前安全释放侧面长条防违章
                    if (front_hits[end_t] + front_holds[end_t] + 1) > max_fingers:
                        break
                    end_t += 1
                end_t = int(round(end_t / 3.0)) * 3
                end_t = min(end_t, t_len - 1)
                if end_t - t < 6:
                    ntype = "NORMAL"
                    end_t = t
                else:
                    end_bar = round(end_t / float(grid_div), 6)
                    if end_bar_filter is not None:
                        end_bar = min(end_bar, end_bar_filter)

            if side_key == "left":
                slot = _choose_smooth_slot(sl_arr[t], l_prev_slot, t - l_prev_t, is_mix)
                l_prev_slot = slot
                l_prev_t = t
                if ntype == "HOLD":
                    l_busy_until = end_t
                pos_val = round(2.5 - wid * 0.5, 4) if (is_mix and wid >= 5.0) else _slot5_to_side_pos(slot, wid, is_mixer=is_mix)
                left_events.append({"type": ntype, "time": bar, "end_time": end_bar, "pos": pos_val, "wid": wid, "_score": sc_l})
            else:
                slot = _choose_smooth_slot(sl_arr[t], r_prev_slot, t - r_prev_t, is_mix)
                r_prev_slot = slot
                r_prev_t = t
                if ntype == "HOLD":
                    r_busy_until = end_t
                pos_val = round(2.5 - wid * 0.5, 4) if (is_mix and wid >= 5.0) else _slot5_to_side_pos(slot, wid, is_mixer=is_mix)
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

            # 叠加极轻声学平滑纹理（±0.16），既贴合声音细节又绝不锯齿抖动
            a_dev = audio_arr - float(audio_arr.mean())
            if float(np.abs(a_dev).max()) > 1e-4:
                a_dev = np.clip(a_dev / float(np.abs(a_dev).max()) * 0.16, -0.16, 0.16)
            blended = np.clip(target_y + a_dev, 0.45, 4.55)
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
            events[idx]["pos"] = round(float(final_y[k]) - 0.5 * w, 4)

    return events, stats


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
