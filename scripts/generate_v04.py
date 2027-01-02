"""Dynamix V0.4 端到端两阶段纯正面草稿生成器。

流程：
1. 音频 -> Demucs 4轨 + 冻结 MERT-v1-95M + 宏观相对能量 + 自动 Offset 相位对齐
2. 阶段一 (v04_onset_best.pt): 预测精准踩点、多难度舍音、键型 (NORMAL/CHAIN/HOLD) 与同帧多押计数
3. 阶段二 (v04_layout_best.pt + HandStateMachine): 逐颗自回归生成无轨流畅手序与 0.2 精度连续坐标
4. 导出干净、统一 1.0 标准键宽的正面打底草稿 .xml（供谱师直接导入 DyNode 精修、调大小键与写侧面）
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List

import librosa
import numpy as np
import torch
from transformers import AutoModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.extract_mert import extract_mert_sequence, load_mix_from_stems
from scripts.generate import estimate_inference_offset_sec, write_cmap_xml
from scripts.preprocess import STEMS, extract_stem_grid_features, separate_stems
from src.front_features import align_mert_to_grid, compute_macro_features
from src.hand_dp import HandStateMachine, NUM_POS_BINS, bin_to_pos
from src.model_v04_layout import FrontLayoutTransformer
from src.model_v04_onset import FrontOnsetMaster


@torch.no_grad()
def run_stage1_onset(
    model: FrontOnsetMaster,
    stem_feats: np.ndarray,
    mert_feats: np.ndarray,
    macro_feats: np.ndarray,
    grid_div: int,
    diff_norm: float,
    density_norm: float,
    style_id: int,
    stem_gains: List[float],
    device: torch.device,
    window_steps: int = 768,
    stride_steps: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    total_t = stem_feats.shape[0]
    prob_sum = np.zeros((total_t, 4), dtype=np.float32)
    cnt_sum = np.zeros((total_t, 4), dtype=np.float32)
    w_cnt = np.zeros((total_t, 1), dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    scal_t = torch.tensor([[diff_norm, density_norm]], dtype=torch.float32, device=device)
    style_t = torch.tensor([style_id], dtype=torch.long, device=device)
    scale_t = torch.tensor(stem_gains, dtype=torch.float32, device=device).view(1, 1, 4, 1)

    model.eval()
    for st in starts:
        ed = min(total_t, st + window_steps)
        seg_len = ed - st
        xs = stem_feats[st:ed].astype(np.float32)
        xm = mert_feats[st:ed].astype(np.float32)
        xg = macro_feats[st:ed].astype(np.float32)
        if seg_len < window_steps:
            pad = window_steps - seg_len
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xm = np.pad(xm, ((0, pad), (0, 0)))
            xg = np.pad(xg, ((0, pad), (0, 0)))

        beat_t = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                torch.from_numpy(xs).unsqueeze(0).to(device),
                torch.from_numpy(xm).unsqueeze(0).to(device),
                torch.from_numpy(xg).unsqueeze(0).to(device),
                beat_t,
                scal_t,
                style_t,
                stem_scale=scale_t,
            )
            p = torch.sigmoid(out["note_logits"])[0, :seg_len].float().cpu().numpy()
            cp = torch.softmax(out["count_logits"], dim=-1)[0, :seg_len].float().cpu().numpy()

        prob_sum[st:ed] += p
        cnt_sum[st:ed] += cp
        w_cnt[st:ed] += 1.0

    w = np.maximum(w_cnt, 1.0)
    return prob_sum / w, cnt_sum / w


def decode_onset_skeleton(
    probs: np.ndarray,       # [T, 4]
    cnt_probs: np.ndarray,   # [T, 4]
    bpm: float,
    offset_sec: float,
    grid_div: int,
    threshold: float = 0.45,
    chord_bias: float = 0.0,
    max_chord: int = 2,
    nms_radius: int = 1,
) -> List[Dict]:
    """从阶段一概率解码出「时间 + 键型 + 同帧键数」事件骨架（尚未分配坐标）。"""
    t_len = probs.shape[0]
    sec_per_bar = 60.0 / (bpm / 4.0)
    skeleton: List[Dict] = []

    for t in range(t_len):
        c_scores = probs[t, :3]
        best_c = int(np.argmax(c_scores))
        score = float(c_scores[best_c])
        if score < threshold:
            continue
        lo = max(0, t - nms_radius)
        hi = min(t_len, t + nms_radius + 1)
        if score < float(probs[lo:hi, best_c].max()) - 1e-6:
            continue

        # 判断同帧多押数量（1 / 2 / 3）
        p1 = float(cnt_probs[t, 1])
        p2 = float(cnt_probs[t, 2]) + chord_bias
        p3 = float(cnt_probs[t, 3]) + chord_bias * 0.5
        if max_chord >= 3 and p3 > max(p1, p2) and best_c == 0:
            n_notes = 3
        elif max_chord >= 2 and (p2 + p3) > p1 and best_c in (0, 2):
            n_notes = 2
        else:
            n_notes = 1

        start_bar = round(t / float(grid_div), 6)
        start_sec = start_bar * sec_per_bar + offset_sec
        end_bar = start_bar
        end_sec = start_sec

        if best_c == 2:  # HOLD
            end_t = t + max(6, grid_div // 8)
            while end_t < t_len - 1 and probs[end_t, 3] >= 0.40 and (end_t - t) < grid_div * 3:
                end_t += 1
            end_bar = round(end_t / float(grid_div), 6)
            end_sec = end_bar * sec_per_bar + offset_sec

        for k in range(n_notes):
            skeleton.append(
                {
                    "step": t,
                    "type_id": best_c,
                    "type": ("NORMAL", "CHAIN", "HOLD")[best_c],
                    "start_bar": start_bar,
                    "end_bar": end_bar,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "chord_size": n_notes,
                    "chord_idx": k,
                }
            )
    return skeleton


@torch.no_grad()
def run_stage2_layout(
    layout_model: FrontLayoutTransformer,
    skeleton: List[Dict],
    stem_feats: np.ndarray,
    grid_div: int,
    diff_norm: float,
    device: torch.device,
    temperature: float = 0.85,
    two_finger_mode: bool = True,
    pattern_id: int = 0,
    refine_chain_th: float = 0.52,
    midi_pitch_curve: Optional[np.ndarray] = None,
    pattern_seq: Optional[List[int]] = None,
    side_cond: Optional[np.ndarray] = None,
) -> List[Dict]:
    """逐颗自回归生成无轨横坐标与左右手，并受 HandStateMachine 物理护栏保护。"""
    if not skeleton:
        return []

    chroma = 0.4 * stem_feats[:, 2, 66:78] + 0.6 * stem_feats[:, 3, 66:78]
    bins = np.arange(12, dtype=np.float32)[None, :]
    chroma_pitch = (chroma * bins).sum(axis=1) / (chroma.sum(axis=1) + 1e-6) / 11.0
    if midi_pitch_curve is not None and len(midi_pitch_curve) >= len(chroma_pitch):
        pitch_curve = (0.85 * midi_pitch_curve[: len(chroma_pitch)] + 0.15 * chroma_pitch).astype(np.float32)
    else:
        pitch_curve = chroma_pitch
    energy_curve = stem_feats[:, :, 65].mean(axis=1)

    sm = HandStateMachine(two_finger_mode=two_finger_mode)
    ctx_limit = min(layout_model.max_seq_len, 128)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    hist_nt: List[int] = []
    hist_bp: List[int] = []
    hist_cc: List[int] = []
    hist_pp: List[int] = []
    hist_ph: List[int] = []
    hist_ll: List[int] = []
    hist_lr: List[int] = []
    hist_ct: List[List[float]] = []
    hist_pid: List[int] = []
    hist_sc: List[List[float]] = []
    use_side_cond = (getattr(layout_model, "side_cond_dim", 0) > 0) and (side_cond is not None)

    prev_pos = NUM_POS_BINS
    prev_hand = 2
    prev_sec = skeleton[0]["start_sec"] - 0.5
    prev_pitch = 0.5
    # 记录每只手最近落点 + 跨手全局最近落点（专治 A-B-A-B 交互锁死与同双押克隆）
    recent_hand_bins: List[List[int]] = [[], []]
    recent_global_bins: List[int] = []
    recent_chord_bins: List[int] = []
    mono_dir = 0
    mono_streak = 0
    jumptrill_side = 0  # 0=左半双押, 1=右半双押（仅用于 JUMPTRILL 连续双押对拍温和引导，绝不锁死4K轨道）
    last_jt_bar = -9.0
    out_events: List[Dict] = []

    # V1.2.4 定轴陪打（左锚右旋 / 右锚左旋）段落预检测：
    # 仅在「1/4 恒定主拍 + 中速非1/16过载旋律（相邻非正拍间隔 >=115ms）」的 2 小节乐句中挑选最多 3 处，
    # 绝不在 210 BPM 高速 1/16 Drop 流里硬锁单手导致 3 连短纵！
    anchor_phrase_hand: Dict[int, int] = {}  # phrase_2bar_idx -> 0(左锚) or 1(右锚)
    phrase_buckets: Dict[int, List[Dict]] = {}
    for ev_s in skeleton:
        p2 = int(float(ev_s["start_bar"]) // 2.0)
        phrase_buckets.setdefault(p2, []).append(ev_s)
    last_anchor_p2 = -99
    anchor_toggle = 0
    for p2 in sorted(phrase_buckets.keys()):
        if len(anchor_phrase_hand) >= 3 or (p2 - last_anchor_p2) < 4:
            continue
        pevs = phrase_buckets[p2]
        singles = [e for e in pevs if e["chord_size"] == 1 and e["type"] == "NORMAL"]
        if len(singles) < 10 or len(pevs) > 26:
            continue
        q_ev = [e for e in singles if abs(float(e["start_bar"]) * 4.0 - round(float(e["start_bar"]) * 4.0)) < 0.04]
        off_ev = [e for e in singles if abs(float(e["start_bar"]) * 4.0 - round(float(e["start_bar"]) * 4.0)) >= 0.04]
        chord_cnt = sum(1 for e in pevs if e["chord_size"] >= 2)
        # 严格检查：非正拍旋律之间不能有 <115ms 连续快打，确保另一只手单手弹旋律完全顺手不卡手
        has_fast_off = any(
            (off_ev[k]["start_sec"] - off_ev[k - 1]["start_sec"]) < 0.115
            for k in range(1, len(off_ev))
        )
        if len(q_ev) >= 6 and len(off_ev) >= 5 and chord_cnt <= 3 and not has_fast_off:
            anchor_phrase_hand[p2] = anchor_toggle % 2
            anchor_toggle += 1
            last_anchor_p2 = p2

    layout_model.eval()
    for ev_idx, ev in enumerate(skeleton):
        cur_pid = int(pattern_seq[ev_idx]) if (pattern_seq is not None and ev_idx < len(pattern_seq)) else int(pattern_id)
        t_step = int(np.clip(ev["step"], 0, len(pitch_curve) - 1))
        t_sec = ev["start_sec"]
        dt_ms = max(0.0, (t_sec - prev_sec) * 1000.0)
        is_same = 1.0 if (len(hist_nt) > 0 and dt_ms <= 15.0) else 0.0
        hold_dur = min(max(ev["end_sec"] - t_sec, 0.0), 4.0) / 4.0
        pitch = float(pitch_curve[t_step])
        dpitch = pitch - prev_pitch
        energy = float(np.clip(energy_curve[t_step], 0.0, 1.5))
        l_hold = 1.0 if t_sec < sm.hold_until[0] else 0.0
        r_hold = 1.0 if t_sec < sm.hold_until[1] else 0.0

        hist_nt.append(ev["type_id"])
        hist_bp.append(ev["step"] % grid_div)
        hist_cc.append((min(ev["chord_size"], 3) - 1) * 3 + min(ev["chord_idx"], 2))
        hist_pp.append(prev_pos)
        hist_ph.append(prev_hand)
        hist_ll.append(sm.pos_bin[0])
        hist_lr.append(sm.pos_bin[1])
        hist_ct.append([float(np.log1p(dt_ms / 100.0)), is_same, hold_dur, pitch, dpitch, energy, diff_norm, l_hold, r_hold])
        hist_pid.append(cur_pid)
        if use_side_cond:
            sc_row = side_cond[ev_idx].tolist() if ev_idx < len(side_cond) else [0.0] * layout_model.side_cond_dim
            hist_sc.append(sc_row)

        # 截取最近 ctx_limit 颗事件送入因果 Transformer
        sl = slice(-ctx_limit, None)
        nt_t = torch.tensor([hist_nt[sl]], dtype=torch.long, device=device)
        bp_t = torch.tensor([hist_bp[sl]], dtype=torch.long, device=device)
        cc_t = torch.tensor([hist_cc[sl]], dtype=torch.long, device=device)
        pp_t = torch.tensor([hist_pp[sl]], dtype=torch.long, device=device)
        ph_t = torch.tensor([hist_ph[sl]], dtype=torch.long, device=device)
        ll_t = torch.tensor([hist_ll[sl]], dtype=torch.long, device=device)
        lr_t = torch.tensor([hist_lr[sl]], dtype=torch.long, device=device)
        ct_t = torch.tensor([hist_ct[sl]], dtype=torch.float32, device=device)
        sc_t = torch.tensor([hist_sc[sl]], dtype=torch.float32, device=device) if use_side_cond else None

        pid_t = torch.tensor([hist_pid[sl]], dtype=torch.long, device=device) if pattern_seq is not None else torch.tensor([cur_pid], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = layout_model(nt_t, bp_t, cc_t, pp_t, ph_t, ll_t, lr_t, ct_t, target_hand=None, pattern_id=pid_t, side_cond=sc_t)
            h_logits = out["hand_logits"][0, -1].float().cpu().numpy()

        # 1. 受物理状态机保护的手位决策
        cur_p2 = int(float(ev["start_bar"]) // 2.0)
        in_anchor_phrase = (cur_p2 in anchor_phrase_hand) and (ev["chord_size"] == 1) and (ev["type"] == "NORMAL")
        is_on_quarter = abs(float(ev["start_bar"]) * 4.0 - round(float(ev["start_bar"]) * 4.0)) < 0.04
        is_anchor_beat = in_anchor_phrase and is_on_quarter
        anchor_h = anchor_phrase_hand.get(cur_p2, -1)

        h_mask = sm.valid_hand_mask(t_sec)
        if ev["chord_size"] >= 2:
            # 多押按左→右顺序明确分配左手/右手
            chosen_hand = 0 if ev["chord_idx"] < ev["chord_size"] // 2 else 1
            if not h_mask[chosen_hand] and h_mask[1 - chosen_hand]:
                chosen_hand = 1 - chosen_hand
        elif is_anchor_beat and h_mask[anchor_h]:
            chosen_hand = anchor_h
        elif in_anchor_phrase and (not is_on_quarter) and h_mask[1 - anchor_h]:
            chosen_hand = 1 - anchor_h
        else:
            masked_h = np.where(h_mask, h_logits, -1e9)
            chosen_hand = int(np.argmax(masked_h))

        # 2. 条件化注入选定手位，预测 21 档精细无轨横坐标与可选流派键型润色
        chain_prob = 0.0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            h_last = out["hidden"][:, -1, :]
            ch_t = torch.tensor([chosen_hand], dtype=torch.long, device=device)
            h_cond = torch.cat([h_last, layout_model.cond_hand_emb(ch_t)], dim=-1)
            p_logits = layout_model.pos_head(h_cond)[0].float().cpu().numpy()
            if layout_model.type_refine_head is not None and cur_pid > 0:
                t_probs = torch.softmax(layout_model.type_refine_head(h_cond), dim=-1)[0].float().cpu().numpy()
                chain_prob = float(t_probs[1])

        # V0.9 键型感知开关：当处于明确的对拍/对切/叠键/滚指键型时，释放对应惩罚避免解码器与模型对着干
        is_jumptrill = (pattern_seq is not None and cur_pid == 1)
        is_splittrill = (pattern_seq is not None and cur_pid == 2)
        is_chordjack = (pattern_seq is not None and cur_pid == 3)
        is_roll = (pattern_seq is not None and cur_pid == 4)

        p_mask = sm.valid_pos_mask(
            chosen_hand,
            t_sec,
            is_chord_sibling=(ev["chord_idx"] > 0),
            note_type=ev["type"],
            allow_jack=is_chordjack,
        )
        adj_logits = p_logits.copy()
        coords = np.arange(NUM_POS_BINS, dtype=np.float32)

        # 1. 单手防纵连复读惩罚（叠键模式或定轴陪打的定轴拍豁免惩罚，保留清晰「左锚右旋/右锚左旋」）
        recent = recent_hand_bins[chosen_hand]
        if is_anchor_beat:
            target_anchor_bin = 3.0 if anchor_h == 0 else 17.0
            adj_logits += 2.8 * np.exp(-0.5 * ((coords - target_anchor_bin) / 1.4) ** 2)
        elif recent and not is_chordjack:
            rep_scale = 0.45 if (is_jumptrill or is_splittrill) else 1.0
            for back_i, rb in enumerate(reversed(recent[-4:])):
                decay = (0.72 ** back_i) * rep_scale
                adj_logits[rb] -= 1.45 * decay
                if rb - 1 >= 0:
                    adj_logits[rb - 1] -= 0.45 * decay
                if rb + 1 < NUM_POS_BINS:
                    adj_logits[rb + 1] -= 0.45 * decay

        # 2. 跨手反 121212 (A-B-A-B) 与中轴死锁惩罚（仅定轴拍本身豁免，旋律手仍受防重复保护）
        if ev["chord_size"] == 1 and len(recent_global_bins) >= 2 and not is_roll and not is_anchor_beat:
            for back_i, gb in enumerate(reversed(recent_global_bins[-3:])):
                decay = 0.70 ** back_i
                lo_g = max(0, gb - 1)
                hi_g = min(NUM_POS_BINS, gb + 2)
                adj_logits[lo_g:hi_g] -= 1.35 * decay
            if len(recent_global_bins) >= 4:
                g4, g3, g2, g1 = recent_global_bins[-4:]
                is_trill_abab = (abs(g1 - g3) <= 2) and (abs(g2 - g4) <= 2) and (abs(g1 - g2) >= 2)
                if is_trill_abab:
                    for trapped in (g1, g2):
                        lo_t = max(0, trapped - 2)
                        hi_t = min(NUM_POS_BINS, trapped + 3)
                        adj_logits[lo_t:hi_t] -= 3.4
                elif len(recent_global_bins) >= 6:
                    g6 = recent_global_bins[-6:]
                    if min(g6) >= 9:
                        adj_logits += 1.85 * np.exp(-0.5 * ((coords - 5.0) / 3.8) ** 2)
                    elif max(g6) <= 11:
                        adj_logits += 1.85 * np.exp(-0.5 * ((coords - 15.0) / 3.8) ** 2)

        # 3. 双押位置引导：对拍模式 (JUMPTRILL) 温和牵引左半区↔右半区交替（无轨软引导），常规模式防克隆
        if ev["chord_size"] == 2 and is_jumptrill:
            cur_b = float(ev["start_bar"])
            if ev["chord_idx"] == 0:
                if cur_b - last_jt_bar > 0.01:
                    jumptrill_side = 1 - jumptrill_side
                    last_jt_bar = cur_b
                target_b = 3.0 if jumptrill_side == 0 else 12.0
            else:
                target_b = 8.0 if jumptrill_side == 0 else 17.0
            adj_logits += 2.2 * np.exp(-0.5 * ((coords - target_b) / 2.2) ** 2)
        elif ev["chord_size"] >= 2 and recent_chord_bins and not (is_splittrill or is_chordjack):
            for back_i, cb in enumerate(reversed(recent_chord_bins[-6:])):
                decay = 0.75 ** back_i
                lo_c = max(0, cb - 1)
                hi_c = min(NUM_POS_BINS, cb + 2)
                adj_logits[lo_c:hi_c] -= 1.40 * decay

        # 4. 每 2 小节乐句空间配置轮换（V1.2.4：移除连续 4 小节机械左右雨刷爬梯，避免 Hypertrance 琶音曲全写楼梯水谱）
        bar_val = float(ev["start_bar"])
        phrase_idx = int(bar_val // 2.0) % 4
        phrase_prog = (bar_val % 2.0) / 2.0  # 0.0 -> 1.0
        is_stair_grammar = (pattern_seq is not None and cur_pid == 5)
        if ev["chord_size"] == 1:
            if phrase_idx == 0:
                anchor = 10.0 + 6.5 * np.sin(phrase_prog * 2.0 * np.pi)   # 中心发散波浪
            elif phrase_idx == 1:
                # 左右半屏宽跨度切分对比（而非反向机械爬梯）
                q_even = int(round(bar_val * 4.0)) % 2 == 0
                anchor = 5.0 if q_even else 15.0
            elif phrase_idx == 2:
                anchor = (3.5 + 13.0 * phrase_prog) if is_stair_grammar else (6.0 + 4.5 * np.cos(phrase_prog * 2.0 * np.pi))
            else:
                anchor = 14.0 - 5.5 * np.sin(phrase_prog * 2.0 * np.pi)   # 右偏不对称波浪
            wave_gain = (0.24 if cur_pid > 0 else 0.42) if pattern_seq is not None else 0.85
            adj_logits += wave_gain * np.exp(-0.5 * ((coords - anchor) / 4.2) ** 2)

        # 5. 旋律音高趋势引导（V1.2.4：单调同向推进 >=4 步且非楼梯语法时主动折返变奏，打破连续琶音无脑顺楼梯）
        pitch_th = 0.018 if midi_pitch_curve is not None else 0.03
        pitch_gain = 1.15 if midi_pitch_curve is not None else 0.50
        if abs(dpitch) > pitch_th and len(recent_global_bins) > 0:
            direction = 1.0 if dpitch > 0 else -1.0
            if mono_streak >= 4 and not is_stair_grammar and direction * mono_dir > 0:
                direction = -direction
                pitch_gain *= 0.65
            step_jump = np.clip(abs(dpitch) * 26.0, 2.0, 5.0)
            target_b = np.clip(recent_global_bins[-1] + direction * step_jump, 0, NUM_POS_BINS - 1)
            adj_logits += pitch_gain * np.exp(-0.5 * ((coords - target_b) / 3.0) ** 2)

        masked_p = np.where(p_mask, adj_logits / max(temperature, 0.1), -1e9)
        # Top-k(6) 温和采样：在合法物理空间内释放无轨几何流动性
        top_k = min(6, int(p_mask.sum()))
        top_idx = np.argpartition(masked_p, -top_k)[-top_k:]
        top_vals = masked_p[top_idx]
        top_vals -= top_vals.max()
        probs_k = np.exp(top_vals)
        probs_k /= probs_k.sum()
        chosen_bin = int(np.random.choice(top_idx, p=probs_k))

        sm.step(chosen_hand, chosen_bin, t_sec, ev["end_sec"], is_hold=(ev["type"] == "HOLD"), note_type=ev["type"])
        recent_hand_bins[chosen_hand].append(chosen_bin)
        if len(recent_hand_bins[chosen_hand]) > 8:
            recent_hand_bins[chosen_hand].pop(0)
        if ev["chord_size"] == 1:
            if recent_global_bins:
                step_d = chosen_bin - recent_global_bins[-1]
                cur_d = 1 if step_d > 0 else (-1 if step_d < 0 else 0)
                if cur_d != 0 and cur_d == mono_dir:
                    mono_streak += 1
                elif cur_d != 0:
                    mono_dir = cur_d
                    mono_streak = 1
                else:
                    mono_streak = 0
            recent_global_bins.append(chosen_bin)
            if len(recent_global_bins) > 12:
                recent_global_bins.pop(0)
        else:
            recent_chord_bins.append(chosen_bin)
            if len(recent_chord_bins) > 12:
                recent_chord_bins.pop(0)
        prev_pos = chosen_bin
        prev_hand = chosen_hand
        prev_sec = t_sec
        prev_pitch = pitch

        # 统一干净的 1.0 标准键宽草稿（留给人类谱师自由调大小键！）
        center_pos = bin_to_pos(chosen_bin)
        std_wid = 1.0
        left_edge = round(center_pos - std_wid / 2.0, 4)
        ev_type = ev["type"]
        # 严格禁止流派润色头在蓝键后凭空翻出「蓝顶红」散红：
        # 仅当上一颗本就是红键、时间紧贴（<=1/8小节）且横向滑轨连贯（<=1.2）时才顺滑续红
        if (
            ev_type == "NORMAL"
            and cur_pid > 0
            and chain_prob >= max(refine_chain_th, 0.68)
            and out_events
            and out_events[-1]["type"] == "CHAIN"
            and 0.0 < (ev["start_bar"] - out_events[-1]["time"]) <= 0.14
            and abs(left_edge - out_events[-1]["pos"]) <= 1.2
        ):
            ev_type = "CHAIN"
        if ev_type == "HOLD":
            out_events.append(
                {
                    "type": "HOLD",
                    "time": ev["start_bar"],
                    "end_time": ev["end_bar"],
                    "pos": left_edge,
                    "wid": std_wid,
                }
            )
        else:
            out_events.append(
                {
                    "type": ev_type,
                    "time": ev["start_bar"],
                    "pos": left_edge,
                    "wid": std_wid,
                }
            )

    return out_events


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V0.4 两阶段纯正面草稿生成器")
    parser.add_argument("--input", type=Path, required=True, help="音频文件或谱面 .zip")
    parser.add_argument("--onset-ckpt", type=Path, default=ROOT_DIR / "models" / "v04_onset_best.pt")
    parser.add_argument("--layout-ckpt", type=Path, default=ROOT_DIR / "models" / "v04_layout_best.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bpm", type=float, default=0.0)
    parser.add_argument("--offset", type=float, default=None)
    parser.add_argument("--difficulty", type=float, default=14.0, help="目标难度定数 (3~16，自动控制多难度舍音)")
    parser.add_argument("--density", type=float, default=0.0, help="目标每秒正面音符数（0为按难度自动推算）")
    parser.add_argument("--style", type=str, default="DEFAULT", help="谱师风格（默认 DEFAULT 通用 Ranked 风）")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--chord-bias", type=float, default=-0.22, help="多押偏好微调（正值更偏拍砖双押，负值更偏单键交互）")
    parser.add_argument("--max-chord", type=int, default=2, choices=[1, 2, 3], help="允许的最大同帧多押数")
    parser.add_argument("--temperature", type=float, default=0.95, help="无轨排键创造力温度 (0.5保守 ~ 1.1灵动)")
    parser.add_argument("--drums-gain", type=float, default=1.0)
    parser.add_argument("--bass-gain", type=float, default=1.0)
    parser.add_argument("--vocals-gain", type=float, default=1.0)
    parser.add_argument("--other-gain", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    onset_ckpt = torch.load(args.onset_ckpt, map_location="cpu", weights_only=False)
    layout_ckpt = torch.load(args.layout_ckpt, map_location="cpu", weights_only=False)
    style_map: Dict[str, int] = onset_ckpt.get("style_map", {"DEFAULT": 0})
    style_id = style_map.get(args.style, 0)
    th = args.threshold or float(onset_ckpt.get("best_th", 0.45))
    grid_div = int(onset_ckpt["model_cfg"]["grid_div"])

    onset_model = FrontOnsetMaster(**onset_ckpt["model_cfg"]).to(device)
    onset_model.load_state_dict(onset_ckpt["model_state"])
    layout_model = FrontLayoutTransformer(**layout_ckpt["model_cfg"]).to(device)
    layout_model.load_state_dict(layout_ckpt["model_state"])

    song_id = args.input.stem
    sep_dir = ROOT_DIR / "data" / "separated"
    mert_dir = ROOT_DIR / "data" / "mert"

    with tempfile.TemporaryDirectory() as td:
        if args.input.suffix.lower() == ".zip":
            with zipfile.ZipFile(args.input, "r") as zf:
                auds = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".mp3", ".ogg", ".wav", ".flac")) and "preview" not in n.lower()
                ]
                audio_path = Path(td) / Path(auds[0]).name
                audio_path.write_bytes(zf.read(auds[0]))
        else:
            audio_path = args.input

        duration = float(librosa.get_duration(path=str(audio_path)))
        bpm = args.bpm
        if bpm <= 0:
            y_tmp, sr_tmp = librosa.load(str(audio_path), sr=22050, mono=True)
            tempo, _ = librosa.beat.beat_track(y=y_tmp, sr=sr_tmp)
            bpm = float(np.atleast_1d(tempo)[0])
            print(f"[自动检测] 估算 BPM = {bpm:.2f}")

        stem_dir = sep_dir / song_id
        if all((stem_dir / f"{s}.wav").exists() for s in STEMS):
            stem_paths = {s: stem_dir / f"{s}.wav" for s in STEMS}
        else:
            from demucs.api import Separator
            sep = Separator(model="htdemucs", device=str(device), progress=False)
            stem_paths = separate_stems(audio_path, Path(td) / "stems", sep)

        mert_path = mert_dir / f"{song_id}.npz"
        if not mert_path.exists():
            mert_model = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).eval().to(device)
            wav_24k = load_mix_from_stems(Path(stem_paths["drums"]).parent)
            mert_seq = extract_mert_sequence(mert_model, wav_24k, device)
            tmp_mert = Path(td) / "mert.npz"
            np.savez_compressed(tmp_mert, mert=mert_seq, duration_sec=np.float32(duration), fps=np.float32(len(mert_seq) / max(duration, 1e-4)))
            mert_path = tmp_mert

        offset_sec = estimate_inference_offset_sec(stem_paths, bpm) if args.offset is None else float(args.offset)
        print(f"[相位对齐] Offset = {offset_sec*1000:+.1f} ms")

        sec_per_bar = 60.0 / (bpm / 4.0)
        max_bar = int(np.ceil((duration - offset_sec) / sec_per_bar))
        num_steps = max_bar * grid_div
        grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + offset_sec

        stem_feats = np.stack([extract_stem_grid_features(stem_paths[s], grid_times) for s in STEMS], axis=1)
        mert_feats = align_mert_to_grid(mert_path, grid_times)
        macro_feats = compute_macro_features(stem_feats, grid_div=grid_div)

    diff_norm = min(max(args.difficulty / 15.0, 0.1), 1.3)
    est_nps = args.density if args.density > 0 else max(1.5, (args.difficulty / 15.0) * 8.5)
    density_norm = min(est_nps / 12.0, 1.5)

    probs, cnt_probs = run_stage1_onset(
        onset_model, stem_feats, mert_feats, macro_feats, grid_div,
        diff_norm, density_norm, style_id,
        [args.drums_gain, args.bass_gain, args.vocals_gain, args.other_gain],
        device,
    )
    skeleton = decode_onset_skeleton(
        probs, cnt_probs, bpm, offset_sec, grid_div,
        threshold=th, chord_bias=args.chord_bias, max_chord=args.max_chord,
    )
    front_events = run_stage2_layout(
        layout_model, skeleton, stem_feats, grid_div, diff_norm, device,
        temperature=args.temperature, two_finger_mode=(args.max_chord <= 2),
    )

    total_assets = write_cmap_xml(
        out_path=args.output,
        title=song_id,
        bpm=bpm,
        time_offset=offset_sec,
        left_region="PAD",
        right_region="PAD",
        face_events={"front": front_events, "left": [], "right": []},
    )
    n_tap = sum(1 for e in front_events if e["type"] == "NORMAL")
    n_chain = sum(1 for e in front_events if e["type"] == "CHAIN")
    n_hold = sum(1 for e in front_events if e["type"] == "HOLD")
    print(
        f"[V0.4 正面草稿生成完成] {args.output}\n"
        f"  难度={args.difficulty} | 风格={args.style} | 统一标准键宽=1.0\n"
        f"  正面总音符={len(front_events)} (NORMAL={n_tap}, CHAIN={n_chain}, HOLD={n_hold} | XML节点={total_assets})"
    )


if __name__ == "__main__":
    main()
