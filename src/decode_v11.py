"""三面联合滑窗推理和正面骨架解码。"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from src.model_v11_unified import UnifiedOnsetV11


@torch.no_grad()
def run_stage1_unified_v11(
    model: UnifiedOnsetV11,
    stem_feats: np.ndarray,   # [T, 4, 81]
    mert_feats: np.ndarray,   # [T, 768]
    macro_feats: np.ndarray,  # [T, 28]
    grid_div: int,
    scalars_5: List[float],   # [diff_norm, front_dens_norm, side_dens_norm, log_bpm_norm, max_fingers_norm]
    left_region_id: int,
    right_region_id: int,
    style_id: int,
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
    cfg_scale: float = 1.25,
    triplet_prior_corr: float = 0.65,
) -> Dict[str, np.ndarray]:
    """滑窗运行 UnifiedOnsetV11，使用独立 null_scalar_emb 做无畸变 CFG 推理，返回全三面概率字典。"""
    total_t = stem_feats.shape[0]
    acc = {
        "front_type": np.zeros((total_t, 4), dtype=np.float32),
        "front_twh": np.zeros(total_t, dtype=np.float32),
        "front_hold": np.zeros(total_t, dtype=np.float32),
        "front_chord": np.zeros((total_t, 3), dtype=np.float32),
        "front_mid32": np.zeros(total_t, dtype=np.float32),
        "union_onset": np.zeros(total_t, dtype=np.float32),
        "left_type": np.zeros((total_t, 4), dtype=np.float32),
        "right_type": np.zeros((total_t, 4), dtype=np.float32),
        "left_hold": np.zeros(total_t, dtype=np.float32),
        "right_hold": np.zeros(total_t, dtype=np.float32),
        "left_slot": np.zeros((total_t, 5), dtype=np.float32),
        "right_slot": np.zeros((total_t, 5), dtype=np.float32),
        "left_width": np.zeros((total_t, 5), dtype=np.float32),
        "right_width": np.zeros((total_t, 5), dtype=np.float32),
        "meter_prob": np.zeros((total_t, 2), dtype=np.float32),
        "focus_prob": np.zeros((total_t, 4), dtype=np.float32),
    }
    w_cnt = np.zeros(total_t, dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([scalars_5], dtype=torch.float32, device=device)
    reg_t = torch.tensor([[left_region_id, right_region_id]], dtype=torch.long, device=device)
    sty_t = torch.tensor([style_id], dtype=torch.long, device=device)
    use_cfg = abs(float(cfg_scale) - 1.0) > 1e-3
    drop_false = torch.tensor([False], dtype=torch.bool, device=device)
    drop_true = torch.tensor([True], dtype=torch.bool, device=device)

    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg = ed - st
        xs = stem_feats[st:ed].astype(np.float32)
        xm = mert_feats[st:ed].astype(np.float32)
        xg = macro_feats[st:ed].astype(np.float32)
        if seg < window_steps:
            pad = window_steps - seg
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))

        beat_t = (torch.arange(st, st + window_steps, dtype=torch.long, device=device) % grid_div).unsqueeze(0)
        xs_t = torch.from_numpy(xs).unsqueeze(0).to(device)
        xm_t = torch.from_numpy(xm).unsqueeze(0).to(device)
        xg_t = torch.from_numpy(xg).unsqueeze(0).to(device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(xs_t, xm_t, xg_t, beat_t, scal_t, reg_t, sty_t, cfg_drop_mask=drop_false)
            ft = out["front_type_logits"].float()
            fh = out["front_hold_body_logits"].float()
            fc = out["front_chord_logits"].float()
            lt = out["left_type_logits"].float()
            rt = out["right_type_logits"].float()
            if use_cfg:
                out_u = model(xs_t, xm_t, xg_t, beat_t, scal_t, reg_t, sty_t, cfg_drop_mask=drop_true)
                ft = out_u["front_type_logits"].float() + cfg_scale * (ft - out_u["front_type_logits"].float())
                fh = out_u["front_hold_body_logits"].float() + cfg_scale * (fh - out_u["front_hold_body_logits"].float())
                fc = out_u["front_chord_logits"].float() + cfg_scale * (fc - out_u["front_chord_logits"].float())
                lt = out_u["left_type_logits"].float() + min(cfg_scale, 1.20) * (lt - out_u["left_type_logits"].float())
                rt = out_u["right_type_logits"].float() + min(cfg_scale, 1.20) * (rt - out_u["right_type_logits"].float())

            # 结合模型自身 MeterHead 软门控抑制直拍格上的伪三连音先验（三元拍不抑制）
            meter_p = torch.softmax(out["meter_logits"].float(), dim=-1)  # [1, W, 2]
            if triplet_prior_corr > 1e-4:
                is_trip = ((beat_t % 4) == 0) & ((beat_t % 12) != 0)
                is_sext = ((beat_t % 2) == 0) & ((beat_t % 4) != 0) & ((beat_t % 3) != 0)
                straight_w = (1.0 - meter_p[:, :, 1]).clamp(0.0, 1.0)
                ft[:, :, 0] = ft[:, :, 0] + straight_w * (
                    is_trip.float() * float(triplet_prior_corr) + is_sext.float() * (0.75 * float(triplet_prior_corr))
                )

            acc["front_type"][st:ed] += torch.softmax(ft, dim=-1)[0, :seg].cpu().numpy()
            acc["front_twh"][st:ed] += torch.sigmoid(out["front_tap_with_hold_logits"].float())[0, :seg].cpu().numpy()
            acc["front_hold"][st:ed] += torch.sigmoid(fh)[0, :seg].cpu().numpy()
            acc["front_chord"][st:ed] += torch.softmax(fc, dim=-1)[0, :seg].cpu().numpy()
            if "front_mid32_chain_logits" in out:
                acc["front_mid32"][st:ed] += torch.sigmoid(out["front_mid32_chain_logits"].float())[0, :seg].cpu().numpy()
            acc["union_onset"][st:ed] += torch.sigmoid(out["union_onset_logits"].float())[0, :seg].cpu().numpy()
            acc["left_type"][st:ed] += torch.softmax(lt, dim=-1)[0, :seg].cpu().numpy()
            acc["right_type"][st:ed] += torch.softmax(rt, dim=-1)[0, :seg].cpu().numpy()
            acc["left_hold"][st:ed] += torch.sigmoid(out["left_hold_logits"].float())[0, :seg].cpu().numpy()
            acc["right_hold"][st:ed] += torch.sigmoid(out["right_hold_logits"].float())[0, :seg].cpu().numpy()
            acc["left_slot"][st:ed] += torch.softmax(out["left_slot_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["right_slot"][st:ed] += torch.softmax(out["right_slot_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["left_width"][st:ed] += torch.softmax(out["left_width_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["right_width"][st:ed] += torch.softmax(out["right_width_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            acc["meter_prob"][st:ed] += meter_p[0, :seg].cpu().numpy()
            acc["focus_prob"][st:ed] += torch.softmax(out["focus_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            w_cnt[st:ed] += 1.0

    inv_w = 1.0 / np.maximum(w_cnt, 1.0)
    for k, v in acc.items():
        acc[k] = v * (inv_w[:, None] if v.ndim == 2 else inv_w)
    return acc


def decode_v11_front_skeleton(
    front_type: np.ndarray,
    front_twh: np.ndarray,
    front_hold: np.ndarray,
    front_chord: np.ndarray,
    bpm: float,
    offset_sec: float,
    grid_div: int,
    threshold: float = 0.44,
    chord_bias: float = -0.15,
    triple_bias: float = -0.08,
    hold_boost: float = 1.35,
    chain_scale: float = 0.78,
    max_chord: int = 2,
    nms_radius: int = 1,
    front_mid32: Optional[np.ndarray] = None,
    mid32_th: float = 0.52,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
) -> List[Dict]:
    """V1.1.5 正面骨架解码（同拍 Hold+Tap 混押 + 克制连续3押 + 原生 +1/32 半格红键扫频爆发）。"""
    t_len = front_type.shape[0]
    p_any = 1.0 - front_type[:, 0]
    sec_per_bar = 60.0 / (bpm / 4.0)
    skeleton: List[Dict] = []
    last_triple_t = -999
    active_steps: set[int] = set()

    for t in range(t_len):
        score = float(p_any[t])
        if score < threshold:
            continue
        lo = max(0, t - nms_radius)
        hi = min(t_len, t + nms_radius + 1)
        if score < float(p_any[lo:hi].max()) - 1e-6:
            continue

        start_bar = round(t / float(grid_div), 6)
        if start_bar_filter is not None and start_bar < start_bar_filter - 1e-6:
            continue
        if end_bar_filter is not None and start_bar >= end_bar_filter - 1e-6:
            continue

        sub = front_type[t, 1:4].copy()
        sub[1] *= chain_scale
        sub[2] *= hold_boost
        type_id = int(np.argmax(sub))
        type_name = ("NORMAL", "CHAIN", "HOLD")[type_id]

        p1 = float(front_chord[t, 0])
        p2 = float(front_chord[t, 1]) + chord_bias
        p3 = float(front_chord[t, 2]) + chord_bias * 0.6 + triple_bias
        # 严格禁止连续3押塞爆：3押仅在强拍（1/8或1/4）且距上次3押 >= 1/4小节（12格）时允许释放
        can_triple = (max_chord >= 3) and ((t % 6) == 0) and ((t - last_triple_t) >= 12)
        if can_triple and p3 > max(p1, p2) and type_id in (0, 2):
            n_notes = 3
            last_triple_t = t
        elif max_chord >= 2 and (p2 + p3) > p1 and type_id in (0, 2):
            n_notes = 2
        else:
            n_notes = 1
        active_steps.add(t)

        # 同拍 Tap+Hold 混押头激活：即使 chord_head 判单键，只要模型高置信认为本拍是 Hold+Tap 混押且允许双押即补一颗蓝键
        is_twh = (type_id == 2) and (float(front_twh[t]) >= 0.50) and (max_chord >= 2)
        if is_twh and n_notes == 1:
            n_notes = 2

        start_sec = start_bar * sec_per_bar + offset_sec
        end_bar = start_bar
        end_sec = start_sec

        if type_id == 2:
            # V1.2.3 人类化 HOLD 长度解码：
            # 1. 常规黄条按物理时长设底线 >= 145ms（至少 1/8 小节 = 6 格），彻底根除高速曲 70ms 蚊子腿短黄条；
            # 2. 仅允许慢速曲（<=145 BPM）弱拍反拍（1/8 奇拍）上的高置信短切分黄条短至 1/16 小节（3 格）；
            # 3. 若模型预测的延音体不足最小长度，直接优雅降级为干净蓝键 NORMAL，绝不硬凑短碎黄条。
            min_phys_steps = max(6, int(np.ceil((0.145 / max(sec_per_bar, 0.25)) * grid_div / 3.0)) * 3)
            is_low_bpm_pickup = (
                bpm <= 145.0
                and (t % 6 == 0)
                and (t % 12 != 0)
                and float(front_type[t, 3]) >= 0.58
            )
            min_h = 3 if is_low_bpm_pickup else min_phys_steps
            # 扫描真实延音体长度（不再硬塞 min_h 兜底，让不足延音的拍自然回退为 NORMAL）
            raw_end_t = t + 1
            while raw_end_t < t_len - 1 and front_hold[raw_end_t] >= 0.42 and (raw_end_t - t) < grid_div * 3:
                raw_end_t += 1
            sustain_steps = raw_end_t - t
            if sustain_steps < max(3, min_h - 1):
                # 延音体太短：实为重音蓝键而非真长条，降级回 NORMAL
                type_id = 0
                type_name = "NORMAL"
                is_twh = False
                end_bar = start_bar
                end_sec = start_sec
            else:
                end_t = max(t + min_h, int(round(raw_end_t / 3.0)) * 3)
                end_t = min(end_t, t_len - 1)
                end_bar = round(end_t / float(grid_div), 6)
                if end_bar_filter is not None:
                    end_bar = min(end_bar, end_bar_filter)
                end_sec = end_bar * sec_per_bar + offset_sec

        # V1.2.3 释放人类招牌「对称双黄条」：
        # 当双押拍本身高置信为 HOLD、时长 >= 3/16 小节，且长条期间正面基本留空（双手合按无需单手陪打）时，
        # 优先释放对称双黄条而非千篇一律的 Hold+Tap 混押！
        has_open_interior = False
        if type_id == 2 and n_notes == 2:
            e_step = int(min(t_len - 1, round(end_bar * grid_div)))
            if e_step > t + 3:
                has_open_interior = float(p_any[t + 2 : max(t + 3, e_step - 1)].max()) < (threshold + 0.04)
            else:
                has_open_interior = True
        allow_double_hold = (
            type_id == 2
            and n_notes == 2
            and (end_bar - start_bar) >= 0.18 - 1e-4
            and (
                (not is_twh and float(front_type[t, 3]) >= 0.48)
                or (has_open_interior and float(front_type[t, 3]) >= 0.42 and float(front_twh[t]) < 0.62)
            )
        )
        for k in range(n_notes):
            if type_id == 2 and k > 0 and not allow_double_hold:
                ev_tid, ev_tname = 0, "NORMAL"
                ev_eb, ev_es = start_bar, start_sec
            else:
                ev_tid, ev_tname = type_id, type_name
                ev_eb, ev_es = end_bar, end_sec
            skeleton.append({
                "step": t,
                "type_id": ev_tid,
                "type": ev_tname,
                "start_bar": start_bar,
                "end_bar": ev_eb,
                "start_sec": start_sec,
                "end_sec": ev_es,
                "chord_size": n_notes,
                "chord_idx": k,
            })

    # V1.1.5 原生半格 +1/32 红键爆发补入（仅在 1/16 正格且两端存在音符或连续 1/32 爆发时生效，杜绝孤立散红）
    if front_mid32 is not None and len(front_mid32) == t_len:
        mid_hits = [
            t for t in range(0, t_len - 3, 3)
            if float(front_mid32[t]) >= mid32_th
            and ((t in active_steps) or ((t + 3) in active_steps) or (t + 3 < t_len and float(front_mid32[t + 3]) >= mid32_th))
        ]
        # 过滤仅 1 颗且两边都没红键的孤立点
        mid_set = set(mid_hits)
        added_32 = 0
        for t in mid_hits:
            has_adj_mid = ((t - 3) in mid_set) or ((t + 3) in mid_set)
            if not has_adj_mid and float(front_mid32[t]) < min(0.75, mid32_th + 0.16):
                continue
            b32 = round((t + 1.5) / float(grid_div), 6)
            if start_bar_filter is not None and b32 < start_bar_filter - 1e-6:
                continue
            if end_bar_filter is not None and b32 >= end_bar_filter - 1e-6:
                continue
            s32 = b32 * sec_per_bar + offset_sec
            skeleton.append({
                "step": t + 1,
                "type_id": 1,
                "type": "CHAIN",
                "start_bar": b32,
                "end_bar": b32,
                "start_sec": s32,
                "end_sec": s32,
                "chord_size": 1,
                "chord_idx": 0,
            })
            added_32 += 1
        if added_32 > 0:
            skeleton.sort(key=lambda e: (e["start_bar"], e["chord_idx"]))

    return skeleton
