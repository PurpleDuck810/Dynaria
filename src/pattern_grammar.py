"""Dynamix 无轨键型语法与 Build-Up 识别模块（吸收《下落式音游齐民要术》精髓，100% 保持无轨连续几何）。

职责：
1. 定义 12 类无轨 Dynamix 局部键型词表（0=DEFAULT 自由态 + 11 类核心键型/排列）：
   - 叠系: JUMPTRILL (12/34对拍), SPLITTRILL (13/24对切), CHORDJACK (叠键/拍砖/短纵)
   - 乱/切系: ROLL_INOUT (内滚/外滚/错位滚), STAIRCASE (楼梯/折返钩子), STREAM_SS (单乱/交互),
              JUMPSTREAM (双押切JS), HANDSTREAM (三押切HS)
   - 技/面/滑系: TECH_BROKEN (断切/多级乱), LN_TECH (压条密度/短Hold阶梯), CHAIN_WAVE (红键滑梯/蛇形)
2. 零人工标注：从任意真谱事件流 (bars, pos_centers, widths, note_types) 自动按 1~2 小节滑窗标注逐音符键型 ID；
3. 声学 Build-Up 蓄力段自动检测：定位 Drop 前的鼓组/能量渐强蓄力小节，保护 Build-Up 鼓组与连续双押不被误杀；
4. 推理期无轨键型规划：根据骨架节奏结构与 Build-Up 标志生成平滑的逐音符键型提示，绝不硬锁 4K 轨道！
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

GRAMMAR_NAMES: List[str] = [
    "DEFAULT",       # 0: 通用/无约束自由态
    "JUMPTRILL",     # 1: 对拍双押交互（左右半区交替双押，Build-Up 与重拍冲刺神键型）
    "SPLITTRILL",    # 2: 对切双押交互（跨区交错无重叠双押）
    "CHORDJACK",     # 3: 叠键/拍砖/纵叠（允许相邻行同位重叠的重击/纵连）
    "ROLL_INOUT",    # 4: 内滚/外滚（同向连续滚指及双手对向错位内滚）
    "STAIRCASE",     # 5: 楼梯/折返钩子（连续推进并折返拐角，无重叠旋律跑动）
    "STREAM_SS",     # 6: 单乱/交互（无重叠高速纯单键流与稳定双轨交互）
    "JUMPSTREAM",    # 7: 双押切 JS（无重叠双押+单键流动切换，重心移动不原地复读）
    "HANDSTREAM",    # 8: 三押切 HS（无重叠含三押高密多指流动切换）
    "TECH_BROKEN",   # 9: 技·断切/多级乱（带空拍呼吸碎切或 1/16×1/12×1/24 多级分度）
    "LN_TECH",       # 10: 技·压条密度/短Hold阶梯（非演出窄条期间穿插打点或交替短条）
    "CHAIN_WAVE",    # 11: Dynamix 红键滑梯/蛇形/交叉扫键
]

GRAMMAR_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(GRAMMAR_NAMES)}
NUM_GRAMMAR_TOKENS: int = len(GRAMMAR_NAMES)


def detect_buildup_bars(
    stem_feats_raw: np.ndarray,  # [T, 4, 78]
    grid_div: int = 48,
) -> set[int]:
    """从 Demucs 四轨特征自动检测 Build-Up 蓄力小节集合（Drop 前 2~4 小节的能量/鼓组起音抬升段）。

    判定依据（纯声学、零人工标注）：
    - 在第 b 小节附近，接下来 1~4 小节内存在明显的高能 Drop（bar_rank >= 0.72 且能量跃升）
    - 当前小节的鼓组起音密度/RMS 或整体 RMS 处于抬升趋势（非静默且高于前段）
    """
    t_len = stem_feats_raw.shape[0]
    n_bars = t_len // grid_div
    if n_bars < 10:
        return set()

    x = stem_feats_raw[: n_bars * grid_div].astype(np.float32)
    rms_all = x[:, :, 65].mean(axis=1).reshape(n_bars, grid_div).mean(axis=1)
    drums_on = x[:, 0, 64].reshape(n_bars, grid_div)
    drums_rms = x[:, 0, 65].reshape(n_bars, grid_div).mean(axis=1)
    # 每小节有效强鼓瞬态数（滚军鼓加速会显著推高此值）
    d_p80 = max(float(np.percentile(drums_on, 80)), 0.12)
    drums_hits = (drums_on >= d_p80).sum(axis=1).astype(np.float32)

    order = np.argsort(np.argsort(rms_all)).astype(np.float32)
    bar_rank = order / max(n_bars - 1, 1)

    buildup: set[int] = set()
    # 找出显著 Drop 起点：bar_rank >= 0.68 且相对前 2 小节能量明显抬升（或相对前 1 小节有静默破空冲击）
    drop_starts: List[int] = []
    for b in range(6, n_bars - 2):
        prev2 = float(rms_all[max(0, b - 2) : b].mean())
        next2 = float(rms_all[b : min(n_bars, b + 2)].mean())
        if bar_rank[b] >= 0.65 and next2 >= prev2 * 1.12:
            if not drop_starts or (b - drop_starts[-1]) >= 8:
                drop_starts.append(b)

    for ds in drop_starts:
        # 往回看 4 小节，凡是有鼓组滚奏或能量递升的小节均标为 Build-Up
        for b in range(max(2, ds - 4), ds):
            if rms_all[b] >= 0.15 * float(rms_all.max()):
                is_rising = (rms_all[b] >= rms_all[max(0, b - 2)] * 0.92) or (drums_hits[b] >= drums_hits[max(0, b - 2)])
                if is_rising or b >= ds - 2:
                    buildup.add(b)

    # 额外补充：局部鼓组起音密度骤增的 2 小节滚鼓蓄力（即使 Drop 响度与 Build-Up 接近，如 UK Hardcore！）
    med_hits = max(float(np.median(drums_hits)), 2.0)
    for b in range(4, n_bars - 2):
        if drums_hits[b] >= med_hits * 1.55 and drums_rms[b] >= float(np.median(drums_rms)) * 0.85:
            # 确认不是纯匀速 Drop（前 2 小节较稀疏，或后 1 小节进入更高响度）
            if drums_hits[b] >= drums_hits[b - 2] * 1.35 or (b + 1 < n_bars and rms_all[b + 1] > rms_all[b] * 1.08):
                buildup.add(b)
                if b + 1 < n_bars and bar_rank[b + 1] < 0.85:
                    buildup.add(b + 1)

    return buildup


def tag_chart_grammar_tokens(
    bars: np.ndarray,          # [N] float32 (start_bar)
    end_bars: np.ndarray,      # [N] float32 (end_bar)
    pos_centers: np.ndarray,   # [N] float32 (0..5)
    widths: np.ndarray,        # [N] float32
    note_types: np.ndarray,    # [N] int64 (0=NORMAL, 1=CHAIN, 2=HOLD)
    bpm: float,
) -> np.ndarray:
    """零人工标注：将真谱正面事件流按局部几何与节奏结构标注为 [N] int64 键型 ID（0..11）。

    严格尊重 Dynamix 无轨特性：仅依据相对坐标差、左右半区交替、邻行重叠度、方向单调性与Hold/Chain分布，
    不强行套用定轨 4K 列号。
    """
    n = len(bars)
    tokens = np.zeros(n, dtype=np.int64)
    if n < 8:
        return tokens

    bar_sec = 240.0 / max(float(bpm), 40.0)

    # 1. 按同拍聚类（±0.008 小节）
    groups: List[List[int]] = []
    for i in range(n):
        if not groups or abs(float(bars[i]) - float(bars[groups[-1][0]])) > 0.008:
            groups.append([i])
        else:
            groups[-1].append(i)

    # 2. 先精确捕捉微观强特征连续片段：对拍 (JUMPTRILL)、对切 (SPLITTRILL)、内/外滚 (ROLL_INOUT)、红键波浪 (CHAIN_WAVE)
    num_g = len(groups)
    g_bars = np.array([float(bars[g[0]]) for g in groups], dtype=np.float32)
    g_sizes = np.array([len(g) for g in groups], dtype=np.int32)
    g_centers = [sorted(float(pos_centers[i]) for i in g) for g in groups]
    g_has_chain = np.array([any(note_types[i] == 1 for i in g) for g in groups], dtype=bool)
    g_all_norm = np.array([all(note_types[i] == 0 for i in g) for g in groups], dtype=bool)

    # 2a. 连续红键滑梯/蛇形 (CHAIN_WAVE): >=4 拍连续红键
    gi = 0
    while gi < num_g:
        if not g_has_chain[gi]:
            gi += 1
            continue
        gj = gi + 1
        while gj < num_g and g_has_chain[gj] and (g_bars[gj] - g_bars[gj - 1]) <= 0.14:
            gj += 1
        if gj - gi >= 4:
            for k in range(gi, gj):
                for idx in groups[k]:
                    tokens[idx] = GRAMMAR_TO_ID["CHAIN_WAVE"]
        gi = gj

    # 2b. 对拍 (JUMPTRILL: 左右半区交替双押) 与 对切 (SPLITTRILL: 宽跨度交错无重叠双押)
    gi = 0
    while gi < num_g:
        if not (g_sizes[gi] == 2 and g_all_norm[gi]):
            gi += 1
            continue
        gj = gi + 1
        jt_pairs = 0
        st_pairs = 0
        while gj < num_g and g_sizes[gj] == 2 and g_all_norm[gj]:
            dt_b = float(g_bars[gj] - g_bars[gj - 1])
            if dt_b > 0.27 or dt_b < 0.04:
                break
            p1 = g_centers[gj - 1]
            p2 = g_centers[gj]
            overlap = any(abs(a - b) <= 0.38 for a in p1 for b in p2)
            if overlap:
                break
            m1, m2 = 0.5 * (p1[0] + p1[1]), 0.5 * (p2[0] + p2[1])
            span1, span2 = p1[1] - p1[0], p2[1] - p2[0]
            # 左右半区交替且同组较紧凑 -> 对拍 (12/34 Jumptrill)
            if ((m1 < 2.35 and m2 > 2.65) or (m1 > 2.65 and m2 < 2.35)) and max(span1, span2) <= 2.3:
                jt_pairs += 1
            else:
                st_pairs += 1
            gj += 1
        run_len = gj - gi
        if run_len >= 4:
            tok = GRAMMAR_TO_ID["JUMPTRILL"] if jt_pairs >= st_pairs else GRAMMAR_TO_ID["SPLITTRILL"]
            for k in range(gi, gj):
                for idx in groups[k]:
                    if tokens[idx] == 0:
                        tokens[idx] = tok
        gi = gj

    # 2c. 连续内滚 / 外滚 / 6轨错位内滚 (ROLL_INOUT)
    # 特征：高速单键或咬合双押流中，连续 >=4 拍出现稳定的外→内（或内→外）双向卷动（如 EmpErroR Bar122/124 或 4键 Roll）
    gi = 0
    while gi < num_g - 3:
        if g_all_norm[gi] and g_sizes[gi] <= 2:
            # 检测 4 步同向滚 (Roll) 或双手对向内滚 (如 R递减 + L递增交错)
            gj = gi + 1
            while gj < num_g and g_all_norm[gj] and g_sizes[gj] <= 2 and 0.04 <= (g_bars[gj] - g_bars[gj - 1]) <= 0.14:
                gj += 1
            if gj - gi >= 6:
                seg_cs = [g_centers[k] for k in range(gi, gj)]
                # 检查双手对向内滚：左半区中心(<2.4)单调递增、右半区中心(>2.6)单调递减，且轮换推进
                l_seq = [c for cs in seg_cs for c in cs if c < 2.45]
                r_seq = [c for cs in seg_cs for c in cs if c > 2.55]
                inward_ok = False
                if len(l_seq) >= 4 and len(r_seq) >= 4:
                    l_in = sum(1 for a, b in zip(l_seq[:-1], l_seq[1:]) if 0.35 <= (b - a) <= 1.8)
                    r_in = sum(1 for a, b in zip(r_seq[:-1], r_seq[1:]) if 0.35 <= (a - b) <= 1.8)
                    if (l_in / max(1, len(l_seq) - 1) >= 0.45) and (r_in / max(1, len(r_seq) - 1) >= 0.45):
                        inward_ok = True
                # 或者经典单向 4 键 Roll 重复（每 4 步同向递增或递减并重置）
                flat_single = [cs[0] for cs in seg_cs if len(cs) == 1]
                roll4_hits = 0
                if len(flat_single) >= 8:
                    for m in range(0, len(flat_single) - 3, 4):
                        q = flat_single[m : m + 4]
                        d = [q[1] - q[0], q[2] - q[1], q[3] - q[2]]
                        if all(v > 0.35 for v in d) or all(v < -0.35 for v in d):
                            roll4_hits += 1
                if inward_ok or roll4_hits >= 2:
                    for k in range(gi, gj):
                        for idx in groups[k]:
                            if tokens[idx] == 0:
                                tokens[idx] = GRAMMAR_TO_ID["ROLL_INOUT"]
            gi = gj
        else:
            gi += 1

    # 3. 按 2 小节窗口对剩余未标注事件归类宏观《齐民要术》× Dynamix 段落键型
    max_bar = int(np.ceil(float(bars.max()))) + 1
    # 预先识别窄 LN（非全屏演出底条：wid < 3.5 且 dur >= 0.16 bar）
    narrow_holds = [
        (float(bars[i]), float(end_bars[i]))
        for i in range(n)
        if note_types[i] == 2 and float(widths[i]) < 3.5 and (float(end_bars[i]) - float(bars[i])) >= 0.16
    ]

    for b0 in range(0, max_bar, 2):
        b1 = b0 + 2
        g_in = [k for k in range(num_g) if b0 <= g_bars[k] < b1]
        if len(g_in) < 6:
            continue
        idxs = [i for k in g_in for i in groups[k]]
        if sum(1 for i in idxs if tokens[i] == 0) < len(idxs) * 0.45:
            continue

        dur_sec = 2.0 * bar_sec
        nps = len(idxs) / dur_sec
        if nps < 4.0:
            continue

        # 统计核心物理量
        n_chain = sum(1 for i in idxs if note_types[i] == 1)
        n_hold = sum(1 for i in idxs if note_types[i] == 2 and float(widths[i]) < 3.5)
        if n_chain / len(idxs) >= 0.45:
            win_tok = GRAMMAR_TO_ID["CHAIN_WAVE"]
        else:
            # 统计 LN 压条单打（条内穿插 Tap）
            taps_under_ln = sum(
                1 for i in idxs
                if note_types[i] == 0 and any(hb + 0.01 < float(bars[i]) < he - 0.01 for hb, he in narrow_holds)
            )
            if (taps_under_ln >= 4 and n_hold >= 2) or (n_hold >= 4 and n_hold / len(idxs) >= 0.25):
                win_tok = GRAMMAR_TO_ID["LN_TECH"]
            else:
                # 统计重叠率（叠 vs 乱/切）、多押比（JS/HS）、折返阶梯、断切/多级分度
                overlaps = 0
                fast_pairs = 0
                dir_changes = 0
                mono_runs = 0
                cur_mono = 0
                prev_dir = 0
                dts = []
                for m in range(1, len(g_in)):
                    k1, k2 = g_in[m - 1], g_in[m]
                    dt_b = float(g_bars[k2] - g_bars[k1])
                    dts.append(dt_b)
                    dt_s = dt_b * bar_sec
                    c1, c2 = g_centers[k1], g_centers[k2]
                    if dt_s <= 0.185:
                        fast_pairs += 1
                        if any(abs(a - b) <= 0.36 for a in c1 for b in c2):
                            overlaps += 1
                    dx = float(np.mean(c2) - np.mean(c1))
                    d_sign = 1 if dx > 0.30 else (-1 if dx < -0.30 else 0)
                    if d_sign != 0:
                        if d_sign == prev_dir:
                            cur_mono += 1
                        else:
                            if cur_mono >= 2:
                                mono_runs += 1
                            if prev_dir != 0:
                                dir_changes += 1
                            cur_mono = 1
                        prev_dir = d_sign
                if cur_mono >= 2:
                    mono_runs += 1

                ov_rate = overlaps / max(1, fast_pairs)
                c2_rate = sum(1 for k in g_in if g_sizes[k] >= 2) / len(g_in)
                c3_rate = sum(1 for k in g_in if g_sizes[k] >= 3) / len(g_in)
                # 多级分度（同段同时含 1/16 与 1/12/1/24）或明显断切（间隙方差大）
                has_16 = any((int(round((g_bars[k] % 1.0) * 48)) % 12) in (3, 9) for k in g_in)
                has_12 = any((int(round((g_bars[k] % 1.0) * 48)) % 12) in (4, 8, 2, 10) for k in g_in)
                dt_cv = float(np.std(dts) / max(np.mean(dts), 1e-4)) if len(dts) >= 4 else 0.0

                if fast_pairs >= 6 and ov_rate >= 0.24:
                    win_tok = GRAMMAR_TO_ID["CHORDJACK"]
                elif (has_16 and has_12) or (dt_cv >= 0.72 and c2_rate >= 0.15):
                    win_tok = GRAMMAR_TO_ID["TECH_BROKEN"]
                elif c3_rate >= 0.08:
                    win_tok = GRAMMAR_TO_ID["HANDSTREAM"]
                elif c2_rate >= 0.22:
                    win_tok = GRAMMAR_TO_ID["JUMPSTREAM"]
                elif mono_runs >= 2 and dir_changes >= 2:
                    win_tok = GRAMMAR_TO_ID["STAIRCASE"]
                elif fast_pairs >= 10:
                    win_tok = GRAMMAR_TO_ID["STREAM_SS"]
                else:
                    win_tok = GRAMMAR_TO_ID["DEFAULT"]

        for i in idxs:
            if tokens[i] == 0:
                tokens[i] = win_tok

    return tokens


def plan_inference_grammar_sequence(
    skeleton: List[Dict],
    buildup_bars: set[int],
    difficulty: float,
    bpm: float,
    explicit_pattern_id: int = 0,
) -> List[int]:
    """推理期根据骨架节奏与 Build-Up 标志规划平滑的逐音符无轨键型提示（[N] int，绝不锁轨）。"""
    n = len(skeleton)
    if n == 0:
        return []
    if explicit_pattern_id > 0:
        return [explicit_pattern_id] * n

    bar_sec = 240.0 / max(float(bpm), 40.0)
    out = [0] * n

    groups: List[List[int]] = []
    for i, e in enumerate(skeleton):
        if not groups or abs(float(e["start_bar"]) - float(skeleton[groups[-1][0]]["start_bar"])) > 0.008:
            groups.append([i])
        else:
            groups[-1].append(i)

    g_bars = [float(skeleton[g[0]]["start_bar"]) for g in groups]
    g_sizes = [len(g) for g in groups]
    max_bar = int(max(g_bars)) + 2

    # 1. Build-Up 段：凡出现连续双押（>=3拍），优先赋予 JUMPTRILL（对拍）或 SPLITTRILL（对切）！
    gi = 0
    while gi < len(groups):
        b_int = int(g_bars[gi])
        if b_int in buildup_bars and g_sizes[gi] == 2:
            gj = gi + 1
            while gj < len(groups) and g_sizes[gj] == 2 and (g_bars[gj] - g_bars[gj - 1]) <= 0.27:
                gj += 1
            if gj - gi >= 3:
                tok = GRAMMAR_TO_ID["JUMPTRILL"] if (b_int % 4 < 2) else GRAMMAR_TO_ID["SPLITTRILL"]
                for k in range(gi, gj):
                    for idx in groups[k]:
                        out[idx] = tok
            gi = gj
        else:
            gi += 1

    # 2. 按每 2 小节窗口自然轮换无轨织体（V1.2.4：均衡轮换，STAIRCASE 占比从 50% 降至 20%，专治 Hypertrance 全写楼梯水谱）
    melody_cycle = [
        GRAMMAR_TO_ID["STREAM_SS"],
        GRAMMAR_TO_ID["TECH_BROKEN"],
        GRAMMAR_TO_ID["STAIRCASE"],
        GRAMMAR_TO_ID["JUMPSTREAM"],
        GRAMMAR_TO_ID["ROLL_INOUT"],
    ]
    mel_i = 0

    for b0 in range(0, max_bar, 2):
        b1 = b0 + 2
        g_in = [k for k in range(len(groups)) if b0 <= g_bars[k] < b1]
        if len(g_in) < 5:
            continue
        idxs = [i for k in g_in for i in groups[k]]
        if sum(1 for i in idxs if out[i] == 0) < len(idxs) * 0.5:
            continue

        n_chain = sum(1 for i in idxs if skeleton[i]["type_id"] == 1)
        n_hold = sum(1 for i in idxs if skeleton[i]["type_id"] == 2)
        c2_rate = sum(1 for k in g_in if g_sizes[k] >= 2) / len(g_in)
        c3_rate = sum(1 for k in g_in if g_sizes[k] >= 3) / len(g_in)
        consec_2 = sum(
            1 for a, b in zip(g_in[:-1], g_in[1:])
            if g_sizes[a] >= 2 and g_sizes[b] >= 2 and (g_bars[b] - g_bars[a]) <= 0.27
        )
        nps = len(idxs) / (2.0 * bar_sec)
        in_buildup = (b0 in buildup_bars) or ((b0 + 1) in buildup_bars)

        if n_chain / len(idxs) >= 0.35:
            tok = GRAMMAR_TO_ID["CHAIN_WAVE"]
        elif n_hold >= 3 and n_hold / len(idxs) >= 0.18:
            tok = GRAMMAR_TO_ID["LN_TECH"]
        elif in_buildup and consec_2 >= 3:
            tok = GRAMMAR_TO_ID["JUMPTRILL"]
        elif c3_rate >= 0.08 and difficulty >= 14.0:
            tok = GRAMMAR_TO_ID["HANDSTREAM"]
        elif consec_2 >= 5 and difficulty >= 13.5:
            tok = GRAMMAR_TO_ID["JUMPTRILL"] if (b0 % 4 == 0) else GRAMMAR_TO_ID["CHORDJACK"]
        elif c2_rate >= 0.22:
            tok = GRAMMAR_TO_ID["JUMPSTREAM"]
        elif nps >= 7.5:
            tok = melody_cycle[mel_i % len(melody_cycle)]
            mel_i += 1
        else:
            tok = GRAMMAR_TO_ID["DEFAULT"]

        for i in idxs:
            if out[i] == 0:
                out[i] = tok

    return out
