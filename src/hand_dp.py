"""Dynamix 正面 DP 自动拆手求解器 + 推理期实时双手物理状态机。

- 坐标体系：21 个精细无轨槽位（中心坐标 0.5, 0.7, ..., 4.5，步长 0.2）
- assign_hands_front: 对真实谱面正面音符序列反推每颗音符最合理的左手(0)/右手(1)归属
- HandStateMachine: 推理期逐颗采样时的物理护栏，杜绝同帧重叠、Hold冲突、反手打结与超速瞬移
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

NUM_POS_BINS = 21
POS_MIN = 0.5
POS_MAX = 4.5
POS_STEP = (POS_MAX - POS_MIN) / (NUM_POS_BINS - 1)  # 0.2


def pos_to_bin(center_pos: float) -> int:
    clamped = float(np.clip(center_pos, POS_MIN, POS_MAX))
    return int(round((clamped - POS_MIN) / POS_STEP))


def bin_to_pos(bin_idx: int) -> float:
    b = int(np.clip(bin_idx, 0, NUM_POS_BINS - 1))
    return round(POS_MIN + b * POS_STEP, 2)


def mirror_pos_bin(bin_idx: int) -> int:
    if bin_idx >= NUM_POS_BINS:
        return bin_idx
    return (NUM_POS_BINS - 1) - bin_idx


@dataclass
class FrontNoteBrief:
    start_sec: float
    end_sec: float
    start_bar: float
    center_pos: float
    note_type: str  # NORMAL | CHAIN | HOLD


def assign_hands_front(notes: List[FrontNoteBrief]) -> List[int]:
    """用启发式+维特比思想快速为整张正面谱面的音符分配左右手 (0=左手L, 1=右手R)。"""
    n = len(notes)
    if n == 0:
        return []

    hands = [0] * n
    # 按同拍（时间差 <= 15ms）分组
    groups: List[List[int]] = []
    cur = [0]
    for i in range(1, n):
        if abs(notes[i].start_sec - notes[cur[0]].start_sec) <= 0.015:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    # 跟踪双手最后状态: [pos, last_time, hold_until]
    pos_h = [1.5, 3.5]
    time_h = [-10.0, -10.0]
    hold_h = [-10.0, -10.0]

    for g in groups:
        # 组内按横坐标从左到右排
        g_sorted = sorted(g, key=lambda idx: notes[idx].center_pos)
        t_now = notes[g_sorted[0]].start_sec

        if len(g_sorted) >= 2:
            # 双押/多押：左侧归左手，右侧归右手
            for k, idx in enumerate(g_sorted):
                h = 0 if k < len(g_sorted) // 2 else 1
                hands[idx] = h
                pos_h[h] = notes[idx].center_pos
                time_h[h] = t_now
                if notes[idx].note_type == "HOLD":
                    hold_h[h] = max(hold_h[h], notes[idx].end_sec - 0.02)
            continue

        idx = g_sorted[0]
        p = notes[idx].center_pos
        costs = [0.0, 0.0]

        for h in (0, 1):
            other = 1 - h
            dt = max(t_now - time_h[h], 0.01)
            dist = abs(p - pos_h[h])

            # 1. 若该手正被 Hold 锁定，施加极高代价
            if t_now < hold_h[h]:
                costs[h] += 100.0

            # 2. 单手移动速度代价（超速移位重罚）
            speed = dist / dt
            costs[h] += 0.35 * dist + (2.5 * (speed - 12.0) if speed > 12.0 else 0.0)

            # 3. 高速同手纵连惩罚（16分/12分间隔内强烈鼓励换手交互）
            if dt < 0.16:
                costs[h] += 3.5 * (0.16 - dt) / 0.16

            # 4. 防双手反手交叉（左手跑到右手右边或反之）
            if h == 0 and p > pos_h[1] + 0.25 and (t_now - time_h[1]) < 0.45:
                costs[h] += 6.0 * (p - pos_h[1])
            elif h == 1 and p < pos_h[0] - 0.25 and (t_now - time_h[0]) < 0.45:
                costs[h] += 6.0 * (pos_h[0] - p)

            # 5. 自然左右半球先验（左手偏左，右手偏右）
            if h == 0:
                costs[h] += max(0.0, p - 2.6) * 0.45
            else:
                costs[h] += max(0.0, 2.4 - p) * 0.45

        best_h = 0 if costs[0] <= costs[1] else 1
        hands[idx] = best_h
        pos_h[best_h] = p
        time_h[best_h] = t_now
        if notes[idx].note_type == "HOLD":
            hold_h[best_h] = max(hold_h[best_h], notes[idx].end_sec - 0.02)

    return hands


class HandStateMachine:
    """推理期实时双手物理护栏：采样前屏蔽反人类交叉、Hold冲突/黄条体碰撞、同帧重叠、超速瞬移与误触微纵连。"""

    def __init__(self, two_finger_mode: bool = True) -> None:
        self.two_finger_mode = two_finger_mode
        self.pos_bin = [5, 15]         # 初始左手 1.5 (bin 5), 右手 3.5 (bin 15)
        self.last_time = [-10.0, -10.0]
        self.hold_until = [-10.0, -10.0]
        self.hold_pos_bin = [-1, -1]
        self.last_note_type = ["", ""]
        self.last_any_bin = -1
        self.last_any_time = -10.0
        self.last_any_type = ""
        self.recent_taps: List[Tuple[float, int]] = []  # V1.2.1: 记录近 110ms 内全部蓝键（含多押每一颗）防高速微纵连
        self.chord_used_bins: List[int] = []
        self.chord_time = -10.0

    def valid_hand_mask(self, t_now: float) -> np.ndarray:
        """返回 [2] bool，指示左右手当前是否空闲可用。"""
        avail = np.array([t_now >= self.hold_until[0], t_now >= self.hold_until[1]], dtype=bool)
        if not avail.any():
            # 极端多指情形兜底放开
            avail[:] = True
        return avail

    def _active_hold_bins(self, t_now: float, margin_sec: float = 0.05) -> List[Tuple[int, int]]:
        """返回当前仍处于按住状态（含尾判余量）的 (hand, hold_bin) 列表。"""
        active: List[Tuple[int, int]] = []
        for h_i in (0, 1):
            if self.hold_pos_bin[h_i] >= 0 and t_now <= self.hold_until[h_i] + margin_sec:
                active.append((h_i, self.hold_pos_bin[h_i]))
        return active

    def valid_pos_mask(
        self,
        hand: int,
        t_now: float,
        is_chord_sibling: bool = False,
        note_type: str = "NORMAL",
        allow_jack: bool = False,
    ) -> np.ndarray:
        """返回 [21] bool 物理合法落点掩码。"""
        mask = np.ones(NUM_POS_BINS, dtype=bool)
        other = 1 - hand

        # 0. 硬约束：绝对禁止横向撞进任意正在按住的黄条体（wid=1.0 => 中心至少隔开 5 格=1.0；优先 6 格=1.2 留呼吸间隙）
        active_holds = self._active_hold_bins(t_now, margin_sec=0.05)
        hold_hard_mask = np.ones(NUM_POS_BINS, dtype=bool)
        for h_i, hb in active_holds:
            lo_h = max(0, hb - 5)
            hi_h = min(NUM_POS_BINS, hb + 6)
            hold_hard_mask[lo_h:hi_h] = False
        mask &= hold_hard_mask

        # 若空间充裕，给活跃黄条额外多留 0.2 视觉间隙（±6 格）
        if active_holds:
            hold_soft_mask = mask.copy()
            for _, hb in active_holds:
                hold_soft_mask[max(0, hb - 6) : min(NUM_POS_BINS, hb + 7)] = False
            if hold_soft_mask.any():
                mask = hold_soft_mask

        # 1. 同帧多押：禁止与已放置音符重叠（优先隔开 >=1.2 即 ±5 格，紧凑时至少 >=1.0 即 ±4 格）
        chord_hard_mask = np.ones(NUM_POS_BINS, dtype=bool)
        if abs(t_now - self.chord_time) <= 0.015:
            for ub in self.chord_used_bins:
                lo = max(0, ub - 4)
                hi = min(NUM_POS_BINS, ub + 5)
                chord_hard_mask[lo:hi] = False
            mask &= chord_hard_mask
            chord_wide_mask = mask.copy()
            for ub in self.chord_used_bins:
                chord_wide_mask[max(0, ub - 5) : min(NUM_POS_BINS, ub + 6)] = False
            if chord_wide_mask.any():
                mask = chord_wide_mask

        # 2. 防反手打结交叉（另一只手刚按过或正按着 Hold）
        other_holding = t_now <= self.hold_until[other] + 0.05
        other_active = other_holding or ((t_now - self.last_time[other]) < 0.35)
        if other_active:
            ob = self.hold_pos_bin[other] if (other_holding and self.hold_pos_bin[other] >= 0) else self.pos_bin[other]
            cross_mask = mask.copy()
            if hand == 0:
                # 另一只手在按黄条时，左手必须完整留在黄条左侧（至少留出 5 格=1.0 键宽）
                gap = 5 if other_holding else (4 if is_chord_sibling else 0)
                cut = max(1, ob - gap)
                cross_mask[cut:] = False
            else:
                gap = 6 if other_holding else (5 if is_chord_sibling else 1)
                cut = min(NUM_POS_BINS - 1, ob + gap)
                cross_mask[:cut] = False
            if cross_mask.any():
                mask = cross_mask

        # 3. 物理防误触高速微纵连 + 硬性封杀 >=3 连快速短纵（即使 CHORDJACK 也绝不出 3+ 连高速打桩！）
        no_3jack_mask = np.ones(NUM_POS_BINS, dtype=bool)
        if note_type == "NORMAL":
            # 检查最近 185ms 内是否已经出现连续 2 颗同位蓝键（|b1 - b2| <= 2），若是则强制禁止第 3 颗继续同位！
            recent_185 = [(rt, rb) for rt, rb in self.recent_taps if 0.015 < (t_now - rt) <= 0.185]
            if len(recent_185) >= 2:
                last_t1, last_b1 = recent_185[-1]
                last_t2, last_b2 = recent_185[-2]
                if abs(last_b1 - last_b2) <= 2 and (last_t1 - last_t2) <= 0.185:
                    lo_3 = max(0, min(last_b1, last_b2) - 3)
                    hi_3 = min(NUM_POS_BINS, max(last_b1, last_b2) + 4)
                    no_3jack_mask[lo_3:hi_3] = False
                    if (mask & no_3jack_mask).any():
                        mask &= no_3jack_mask

            # 常规防高速微纵连（V1.2.4：同手放宽至 155ms，跨手放宽至 125ms；CHORDJACK 也严禁 <100ms 粘手微纵）
            same_win = 0.100 if allow_jack else 0.155
            any_win = 0.095 if allow_jack else 0.125
            dt_same = t_now - self.last_time[hand]
            if 0.015 < dt_same < same_win and self.last_note_type[hand] == "NORMAL":
                pb = self.pos_bin[hand]
                jack_mask = mask.copy()
                jack_mask[max(0, pb - 3) : min(NUM_POS_BINS, pb + 4)] = False
                if jack_mask.any():
                    mask = jack_mask
            recent_close = [rb for rt, rb in self.recent_taps if 0.015 < (t_now - rt) < any_win]
            if recent_close:
                jack_any_mask = mask.copy()
                for ab in recent_close:
                    jack_any_mask[max(0, ab - 3) : min(NUM_POS_BINS, ab + 4)] = False
                if jack_any_mask.any():
                    mask = jack_any_mask

        # 4. 单手极限移速限制（避免 16 分高速段出现横跨全屏的单手瞬移）
        dt = max(t_now - self.last_time[hand], 0.02)
        if dt < 0.30:
            max_bins = max(3, int(round((dt * 18.0) / POS_STEP)))
            pb = self.pos_bin[hand]
            lo = max(0, pb - max_bins)
            hi = min(NUM_POS_BINS, pb + max_bins + 1)
            speed_mask = np.zeros(NUM_POS_BINS, dtype=bool)
            speed_mask[lo:hi] = True
            if (mask & speed_mask).any():
                mask &= speed_mask

        # 兜底：若约束过严导致全 False，优先保留「不撞活跃黄条 + 不撞同帧音符 + 禁 3+ 连高速纵连」硬底线
        if not mask.any():
            fallback = hold_hard_mask & chord_hard_mask & no_3jack_mask
            if fallback.any():
                return fallback
            fallback2 = hold_hard_mask & chord_hard_mask
            if fallback2.any():
                return fallback2
            if chord_hard_mask.any():
                return chord_hard_mask
            mask[:] = True
        return mask

    def step(
        self,
        hand: int,
        pos_bin: int,
        t_now: float,
        end_sec: float,
        is_hold: bool,
        note_type: str = "NORMAL",
    ) -> None:
        if abs(t_now - self.chord_time) > 0.015:
            self.chord_time = t_now
            self.chord_used_bins = [pos_bin]
        else:
            self.chord_used_bins.append(pos_bin)
        self.pos_bin[hand] = pos_bin
        self.last_time[hand] = t_now
        self.last_note_type[hand] = "HOLD" if is_hold else note_type
        self.last_any_bin = pos_bin
        self.last_any_time = t_now
        self.last_any_type = "HOLD" if is_hold else note_type
        if (not is_hold) and note_type == "NORMAL":
            self.recent_taps = [(rt, rb) for rt, rb in self.recent_taps if (t_now - rt) <= 0.220]
            self.recent_taps.append((t_now, pos_bin))
        if is_hold:
            self.hold_until[hand] = max(self.hold_until[hand], end_sec - 0.02)
            self.hold_pos_bin[hand] = pos_bin
        elif t_now > self.hold_until[hand] + 0.05:
            self.hold_pos_bin[hand] = -1
