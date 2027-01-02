"""Dynaria 虚拟打击音效听审模型（HitsoundCritic）。

模拟人类谱师在 DyNode 开启「打击音效 + 慢放细听」的闭环自检过程：
- 输入：四轨 Demucs 声学特征（含模型内部实时计算的瞬态一阶差分与局部峰值突出度，
  无损实现等效 4–8 倍慢放级声学显微镜）+ 草稿谱面渲染的虚拟打击音效脉冲与衰减包络轨道；
- 输出：对草稿里的每一颗音符给出 4 类听审裁决：
    0 = KEEP（精准命中真实声学事件）
    1 = DELETE（空敲/混响尾音/双触发鬼键，建议剪除）
    2 = SHIFT_LEFT（敲晚 1/48 格，向左吸回 -1 格消重影，含 1/12 -> 1/16）
    3 = SHIFT_RIGHT（敲早 1/48 格，向右推到 +1 格消重影，含 1/16 -> 1/12）
  以及空白帧上的显眼漏音辅助概率（miss_logits）。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VERDICT_KEEP = 0
VERDICT_DELETE = 1
VERDICT_SHIFT_LEFT = 2
VERDICT_SHIFT_RIGHT = 3


def build_hitsound_track(
    num_steps: int,
    note_types: np.ndarray,
    chord_sizes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """将离散网格音符序列渲染为 8 维「虚拟打击音效轨道」[T, 8]。

    note_types: [T] int (0=无, 1=NORMAL, 2=CHAIN, 3=HOLD)
    """
    t_len = int(num_steps)
    track = np.zeros((t_len, 8), dtype=np.float32)
    if t_len == 0:
        return track

    nt = note_types[:t_len]
    has_hit = (nt > 0).astype(np.float32)
    track[:, 0] = has_hit
    track[:, 1] = (nt == 1).astype(np.float32)
    track[:, 2] = (nt == 2).astype(np.float32)
    track[:, 3] = (nt == 3).astype(np.float32)

    # ch 4: 虚拟打击音效因果指数衰减包络（模拟 DyNode 清脆打击音效的起音+短余振）
    env = np.zeros(t_len, dtype=np.float32)
    cur = 0.0
    for t in range(t_len):
        if has_hit[t] > 0.5:
            cur = 1.0
        else:
            cur *= 0.52
        env[t] = cur
    track[:, 4] = env

    # ch 5: 局部 ±12 格（±1/4 小节）打击音效密度
    csum = np.concatenate([[0.0], np.cumsum(has_hit, dtype=np.float64)])
    idx = np.arange(t_len)
    lo = np.maximum(0, idx - 12)
    hi = np.minimum(t_len, idx + 13)
    track[:, 5] = ((csum[hi] - csum[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)

    # ch 6 & 7: 距上一颗 / 下一颗打击音效的归一化步距（识别孤立鬼键 vs 均匀 1/16 连打流）
    hit_idx = np.flatnonzero(has_hit > 0.5)
    prev_gap = np.full(t_len, 1.0, dtype=np.float32)
    next_gap = np.full(t_len, 1.0, dtype=np.float32)
    if len(hit_idx) > 0:
        # 对所有位置计算最近前一颗与后一颗（对有音符位置排除自身）
        pos_r = np.searchsorted(hit_idx, idx, side="left")
        # 前一颗：pos_r - 1
        valid_p = pos_r > 0
        prev_d = np.where(valid_p, idx - hit_idx[np.maximum(pos_r - 1, 0)], 16)
        prev_gap = np.clip(prev_d / 12.0, 0.0, 1.0).astype(np.float32)

        pos_n = np.searchsorted(hit_idx, idx, side="right")
        valid_n = pos_n < len(hit_idx)
        next_d = np.where(valid_n, hit_idx[np.minimum(pos_n, len(hit_idx) - 1)] - idx, 16)
        next_gap = np.clip(next_d / 12.0, 0.0, 1.0).astype(np.float32)
    track[:, 6] = prev_gap
    track[:, 7] = next_gap

    # 若提供多押规模，强化主冲击通道幅度（1.0 / 1.2 / 1.4）
    if chord_sizes is not None:
        cs = np.clip(chord_sizes[:t_len].astype(np.float32), 0.0, 3.0)
        track[:, 0] = np.where(has_hit > 0.5, 0.8 + 0.2 * np.maximum(cs, 1.0), 0.0)
    return track


class DilatedGatedResBlock(nn.Module):
    """多尺度空洞门控残差卷积块（兼顾 ±1 格微秒级分辨率与跨拍节奏上下文）。"""

    def __init__(self, d_model: int, dilation: int, dropout: float = 0.12) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv_f = nn.Conv1d(d_model, d_model, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv_g = nn.Conv1d(d_model, d_model, kernel_size=3, padding=dilation, dilation=dilation)
        self.proj = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm(x).transpose(1, 2)  # [B, D, T]
        h = torch.tanh(self.conv_f(h)) * torch.sigmoid(self.conv_g(h))
        h = self.drop(self.proj(h)).transpose(1, 2)
        return x + h


class HitsoundCritic(nn.Module):
    """轻量级「原曲四轨 + 虚拟打击音效」神经网络听审模型（约 2M 参数 / ~8MB）。"""

    def __init__(
        self,
        stem_dim: int = 81,
        hitsound_dim: int = 8,
        grid_div: int = 48,
        d_model: int = 192,
        num_tcn_layers: int = 6,
        num_attn_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.stem_dim = stem_dim
        self.hitsound_dim = hitsound_dim
        self.grid_div = grid_div
        self.d_model = d_model

        # 每个分轨同时看：原始特征 (81) + 前向正向突跃 (81) + 局部峰突出度 (81) = 243 维
        # 共享分轨压缩 + 4 轨拼接融合，让模型对「真瞬态起音 / 音高切换 / 混响拖尾」极度敏感
        self.stem_proj = nn.Sequential(
            nn.Linear(stem_dim * 3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.audio_fuse = nn.Sequential(
            nn.Linear(64 * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.hitsound_proj = nn.Sequential(
            nn.Linear(hitsound_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.beat_emb = nn.Embedding(grid_div, 24)
        self.scalar_proj = nn.Sequential(
            nn.Linear(3, 24),
            nn.GELU(),
        )
        self.in_fuse = nn.Sequential(
            nn.Linear(d_model + 64 + 24 + 24, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        dilations = [1, 2, 4, 8, 1, 2][:num_tcn_layers]
        self.tcn = nn.ModuleList([DilatedGatedResBlock(d_model, dil, dropout) for dil in dilations])

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.attn = nn.TransformerEncoder(enc_layer, num_layers=num_attn_layers)
        self.out_norm = nn.LayerNorm(d_model)

        # 4 类打击音效听审裁决头：KEEP / DELETE / SHIFT_LEFT(-1) / SHIFT_RIGHT(+1)
        self.verdict_head = nn.Sequential(
            nn.Linear(d_model + hitsound_dim, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, 4),
        )
        # 辅助漏音头：识别空白帧上被明显漏掉的强声学事件
        self.miss_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def _enrich_stems(self, stem_feats: torch.Tensor) -> torch.Tensor:
        """[B, T, 4, C] -> [B, T, 4, 3C]（原值 + 前向正向突跃 + 局部尖峰突出度）。"""
        prev_f = F.pad(stem_feats[:, :-1], (0, 0, 0, 0, 1, 0))
        next_f = F.pad(stem_feats[:, 1:], (0, 0, 0, 0, 0, 1))
        d_pos = F.relu(stem_feats - prev_f)
        prom = stem_feats - 0.5 * (prev_f + next_f)
        return torch.cat([stem_feats, d_pos, prom], dim=-1)

    def forward(
        self,
        stem_feats: torch.Tensor,     # [B, T, 4, 81]
        hitsound_track: torch.Tensor, # [B, T, 8]
        beat_idx: torch.Tensor,       # [B, T]
        scalars: torch.Tensor,        # [B, 3] -> [diff_norm, dens_norm, log_bpm_norm]
    ) -> Dict[str, torch.Tensor]:
        bsz, t_len, _, _ = stem_feats.shape
        st_rich = self._enrich_stems(stem_feats)
        st_emb = self.stem_proj(st_rich).reshape(bsz, t_len, -1)
        a_feat = self.audio_fuse(st_emb)

        h_feat = self.hitsound_proj(hitsound_track)
        b_feat = self.beat_emb(beat_idx % self.grid_div)
        s_feat = self.scalar_proj(scalars).unsqueeze(1).expand(bsz, t_len, -1)

        x = self.in_fuse(torch.cat([a_feat, h_feat, b_feat, s_feat], dim=-1))
        for blk in self.tcn:
            x = blk(x)
        x = self.attn(x)
        x = self.out_norm(x)

        verdict_logits = self.verdict_head(torch.cat([x, hitsound_track], dim=-1))
        miss_logits = self.miss_head(x).squeeze(-1)
        return {
            "verdict_logits": verdict_logits,
            "miss_logits": miss_logits,
        }


@torch.no_grad()
def run_hitsound_critic_probs(
    critic: HitsoundCritic,
    stem_feats: np.ndarray,       # [T, 4, 81]
    hitsound_track: np.ndarray,   # [T, 8]
    grid_div: int,
    scalars_3: List[float],
    device: torch.device,
    window_steps: int = 512,
    stride_steps: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """滑动窗口重叠平均推理，返回 (verdict_probs [T, 4], miss_probs [T])。"""
    t_len = int(stem_feats.shape[0])
    v_sum = np.zeros((t_len, 4), dtype=np.float32)
    m_sum = np.zeros((t_len,), dtype=np.float32)
    w_sum = np.zeros((t_len,), dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, t_len - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < t_len:
        starts.append(max(0, t_len - window_steps))

    scal_t = torch.tensor([scalars_3], dtype=torch.float32, device=device)
    critic.eval()

    for st in starts:
        ed = min(t_len, st + window_steps)
        seg = ed - st
        xs = stem_feats[st:ed].astype(np.float32)
        xh = hitsound_track[st:ed].astype(np.float32)
        if seg < window_steps:
            pad = window_steps - seg
            xs = np.pad(xs, ((0, pad), (0, 0), (0, 0)))
            xh = np.pad(xh, ((0, pad), (0, 0)))
        bt = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = critic(
                torch.from_numpy(xs).unsqueeze(0).to(device),
                torch.from_numpy(xh).unsqueeze(0).to(device),
                bt,
                scal_t,
            )
            vp = torch.softmax(out["verdict_logits"].float(), dim=-1)[0, :seg].cpu().numpy()
            mp = torch.sigmoid(out["miss_logits"].float())[0, :seg].cpu().numpy()

        # 中心窗权重大、边缘窗权重小，平滑拼接边界
        win_w = np.ones(seg, dtype=np.float32)
        if seg >= 64:
            ramp = np.linspace(0.25, 1.0, 32, dtype=np.float32)
            if st > 0:
                win_w[:32] = ramp
            if ed < t_len:
                win_w[-32:] = ramp[::-1]

        v_sum[st:ed] += vp * win_w[:, None]
        m_sum[st:ed] += mp * win_w
        w_sum[st:ed] += win_w

    w = np.maximum(w_sum, 1e-6)
    return v_sum / w[:, None], m_sum / w


def _is_legal_musical_step(step: int, grid_div: int = 48) -> bool:
    """只允许把错格音符吸附到合法音游拍点（1/4, 1/8, 1/12, 1/16, 1/24），绝不吸到野 1/48 杂格。"""
    if grid_div == 48:
        m = step % 48
        return (m % 3 == 0) or (m % 4 == 0) or (m % 2 == 0)
    return True


def apply_hitsound_critic_to_skeleton(
    skeleton: List[Dict],
    critic: HitsoundCritic,
    stem_feats_raw: np.ndarray,
    front_type_probs: np.ndarray,
    bpm: float,
    offset_sec: float,
    difficulty: float,
    grid_div: int = 48,
    device: Optional[torch.device] = None,
    delete_th: float = 0.84,
    snap_th: float = 0.78,
    miss_th: float = 0.82,
    stage1_th: float = 0.45,
    midi_protected_steps: Optional[set] = None,
    skip_miss_mask: Optional[np.ndarray] = None,
    start_bar_filter: Optional[float] = None,
    end_bar_filter: Optional[float] = None,
) -> Tuple[List[Dict], Dict[str, float]]:
    """用训练好的 HitsoundCritic 对初稿正面骨架执行「双证听审：去鬼键 + 错格吸附 + 显眼漏音补回」。

    四大音乐安全护栏（确保只提纯、绝不毁流）：
    1. 绝不删改 HOLD、连续红滑键链（CHAIN）与 MIDI/三连音保护点；
    2. 绝不在整齐等距 1/16 连打流中间强行挖空（仅删孤立鬼键或 ±1~2 格双触发重影回声）；
    3. 去鬼键采用「双证联锁」：阶段一高置信点（p_stage1 >= 0.65）默认信任 MERT+主干判断，
       仅当主干本身置信度偏擦边（或明显为紧邻 ±1 格双触发重影）且听审高度确信为鬼键时剪除；
    4. 显眼漏音补回同样采用「双证联锁」：空白合法拍点须同时满足听审 miss_prob >= miss_th、
       阶段一自身已有次高局部峰（>= 0.58 * stage1_th）且 ±1 格无邻键（零重影）才补回单颗。
    """
    stats: Dict[str, float] = {
        "evaluated_beats": 0,
        "deleted_ghosts": 0,
        "snapped_left": 0,
        "snapped_right": 0,
        "rescued_misses": 0,
        "mean_keep_prob": 1.0,
    }
    if not skeleton or stem_feats_raw.shape[0] < 16:
        return skeleton, stats

    t_len = int(stem_feats_raw.shape[0])
    dev = device or next(critic.parameters()).device
    sec_per_bar = 60.0 / (max(bpm, 60.0) / 4.0)

    # 1. 按格点聚合骨架
    groups: Dict[int, List[Dict]] = {}
    for ev in skeleton:
        st = int(np.clip(ev.get("step", round(float(ev["start_bar"]) * grid_div)), 0, t_len - 1))
        groups.setdefault(st, []).append(dict(ev))

    # 2. 渲染虚拟打击音效轨道
    nt_arr = np.zeros(t_len, dtype=np.int64)
    cs_arr = np.zeros(t_len, dtype=np.float32)
    for st, evs in groups.items():
        if any(e["type_id"] == 2 for e in evs):
            nt_arr[st] = 3
        elif all(e["type_id"] == 1 for e in evs):
            nt_arr[st] = 2
        else:
            nt_arr[st] = 1
        cs_arr[st] = float(len(evs))

    h_track = build_hitsound_track(t_len, nt_arr, chord_sizes=cs_arr)
    dur_sec = max((t_len / float(grid_div)) * sec_per_bar, 1.0)
    dens_norm = min((len(groups) / dur_sec) / 12.0, 1.5)
    diff_norm = min(max(difficulty / 15.0, 0.1), 1.3)
    log_bpm_norm = float(np.clip(math.log(max(bpm, 60.0) / 160.0), -1.2, 1.2))

    v_probs, m_probs = run_hitsound_critic_probs(
        critic, stem_feats_raw, h_track, grid_div, [diff_norm, dens_norm, log_bpm_norm], dev
    )

    p_stage1 = 1.0 - front_type_probs[:t_len, 0] if front_type_probs is not None else np.full(t_len, 0.5, dtype=np.float32)
    midi_prot = midi_protected_steps or set()
    occupied = set(groups.keys())

    # 3. 逐拍听审决策（去鬼键 + 错格吸附）
    new_groups: Dict[int, List[Dict]] = {}
    keep_ps: List[float] = []

    for st in sorted(groups.keys()):
        evs = groups[st]
        stats["evaluated_beats"] += 1
        p_keep, p_del, p_sl, p_sr = [float(x) for x in v_probs[st]]
        keep_ps.append(p_keep)

        has_hold = any(e["type_id"] == 2 for e in evs)
        has_chain = any(e["type_id"] == 1 for e in evs)
        is_chord = len(evs) >= 2
        p_s1 = float(p_stage1[st]) if st < len(p_stage1) else 0.5
        is_midi_prot = st in midi_prot

        # HOLD、连续红滑键与 MIDI/三连音保护点原样保留
        if has_hold or has_chain or is_midi_prot:
            new_groups.setdefault(st, []).extend(evs)
            continue

        # 判断是否处于连续等距 1/16 或 1/12 连打流中间，或是否为紧邻 ±1 格双触发重影
        in_steady_16th = ((st - 3) in occupied) and ((st + 3) in occupied)
        in_steady_12th = ((st - 4) in occupied) and ((st + 4) in occupied)
        in_steady_run = in_steady_16th or in_steady_12th
        is_flam_neighbor = ((st - 1) in occupied) or ((st + 1) in occupied)

        # 决策 A：双证去空敲鬼键（DELETE）
        # - 绝不在均匀 1/16 或 1/12 三连音流中间挖空；
        # - 紧邻 ±1 格双触发重影可直接高置信剪除；
        # - 普通孤立拍须「阶段一本身偏擦边 (<0.62) + 听审高确信删鬼 (>=delete_th)」双证一致才剪除
        can_delete = False
        if not in_steady_run and not is_chord:
            if is_flam_neighbor and p_del >= max(0.80, delete_th - 0.04) and (p_del - p_keep) >= 0.25 and p_s1 < 0.78:
                can_delete = True
            elif p_del >= delete_th and (p_del - p_keep) >= 0.30 and p_s1 < 0.62:
                can_delete = True

        if can_delete:
            stats["deleted_ghosts"] += 1
            continue

        # 决策 B：消重影错格吸附（SHIFT_LEFT -1 / SHIFT_RIGHT +1）
        # 绝不拆散均匀 1/16 或 1/12 连打流，仅对孤立错拍执行合法格点吸附
        best_dir = 0
        best_sp = 0.0
        if not in_steady_run:
            if p_sl >= snap_th and p_sl >= p_sr and (p_sl - p_keep) >= 0.22:
                best_dir = -1
                best_sp = p_sl
            elif p_sr >= snap_th and p_sr > p_sl and (p_sr - p_keep) >= 0.22:
                best_dir = +1
                best_sp = p_sr

        if best_dir != 0:
            tgt = st + best_dir
            tgt_bar = round(tgt / float(grid_div), 6)
            in_range = (
                (start_bar_filter is None or tgt_bar >= start_bar_filter - 1e-6)
                and (end_bar_filter is None or tgt_bar < end_bar_filter - 1e-6)
            )
            if (
                0 <= tgt < t_len
                and in_range
                and _is_legal_musical_step(tgt, grid_div)
                and (tgt not in occupied)
                and (tgt not in new_groups)
            ):
                new_sec = tgt_bar * sec_per_bar + offset_sec
                moved = []
                for e in evs:
                    e2 = dict(e)
                    e2["step"] = tgt
                    e2["start_bar"] = tgt_bar
                    e2["end_bar"] = tgt_bar
                    e2["start_sec"] = new_sec
                    e2["end_sec"] = new_sec
                    moved.append(e2)
                new_groups[tgt] = moved
                if best_dir < 0:
                    stats["snapped_left"] += 1
                else:
                    stats["snapped_right"] += 1
                continue

        new_groups.setdefault(st, []).extend(evs)

    # 4. 决策 C：双证显眼漏音补回（HitsoundCritic 听出空白帧强烈漏敲 + 阶段一已有次高局部峰）
    # 严格防插队护栏：
    # - 禁止在 ±2 格（1/24 小节）内已有音符的位置补回（彻底杜绝 1/16 插进 1/12 三连音里造成 47ms 塞爆与打断红滑链）
    # - 禁止在同一 1/4 拍（12 格）内混插 1/16 与 1/12 异拍
    # - 禁止在活跃连续红滑键链（CHAIN）内部插塞蓝键
    if miss_th < 0.99 and front_type_probs is not None:
        final_occ = set(new_groups.keys())
        chain_steps = {k for k, evs in new_groups.items() if any(e["type_id"] == 1 for e in evs)}
        # V1.2.4 整小节三连音拍型互斥锁：防止在三连音乐句内把 Bells/背景直拍 1/8 混插进 1/12 羽管键琴流
        n_bars_tot = max(1, (t_len + grid_div - 1) // grid_div)
        bar_trip_cnt = np.zeros(n_bars_tot, dtype=np.int32)
        if grid_div == 48:
            for k in final_occ:
                if (k % 4 == 0) and (k % 12 != 0):
                    b_i = min(n_bars_tot - 1, k // grid_div)
                    bar_trip_cnt[b_i] += 1
        triplet_locked_bars = set()
        for b_i in range(n_bars_tot):
            if bar_trip_cnt[b_i] >= 3:
                triplet_locked_bars.add(b_i)
            elif b_i > 0 and b_i + 1 < n_bars_tot and bar_trip_cnt[b_i - 1] >= 4 and bar_trip_cnt[b_i + 1] >= 4:
                triplet_locked_bars.add(b_i)

        s1_floor = max(0.22, float(stage1_th) * 0.65)
        for st in range(2, t_len - 2):
            if skip_miss_mask is not None and st < len(skip_miss_mask) and bool(skip_miss_mask[st]):
                continue
            if any((st + d) in final_occ for d in (-2, -1, 0, 1, 2)):
                continue
            if not _is_legal_musical_step(st, grid_div):
                continue
            # 同拍（12格）+ 整小节防 1/16、1/8 与 1/12 冲突插队
            if grid_div == 48:
                q_base = (st // 12) * 12
                m12 = st % 12
                b_cur = min(n_bars_tot - 1, st // grid_div)
                if (m12 in (3, 6, 9)) and (b_cur in triplet_locked_bars):
                    continue
                q_has_trip = ((q_base + 4) in final_occ) or ((q_base + 8) in final_occ)
                q_has_16th = ((q_base + 3) in final_occ) or ((q_base + 9) in final_occ)
                if (m12 in (3, 6, 9)) and q_has_trip:
                    continue
                if (m12 in (4, 8)) and q_has_16th:
                    continue
            # 禁止在前后 <=4 格的红滑键链中间插蓝键
            if any((st + d) in chain_steps for d in (-4, -3, 3, 4)):
                continue
            mp_val = float(m_probs[st])
            if mp_val < miss_th or mp_val < max(float(m_probs[st - 1]), float(m_probs[st + 1])) - 1e-5:
                continue
            ps1 = float(p_stage1[st])
            if ps1 < s1_floor or ps1 < max(float(p_stage1[st - 1]), float(p_stage1[st + 1])) - 1e-5:
                continue
            bar_v = round(st / float(grid_div), 6)
            if start_bar_filter is not None and bar_v < start_bar_filter - 1e-6:
                continue
            if end_bar_filter is not None and bar_v >= end_bar_filter - 1e-6:
                continue
            t_sec = bar_v * sec_per_bar + offset_sec
            new_groups[st] = [{
                "step": st,
                "type_id": 0,
                "type": "NORMAL",
                "start_bar": bar_v,
                "end_bar": bar_v,
                "start_sec": t_sec,
                "end_sec": t_sec,
                "chord_size": 1,
                "chord_idx": 0,
            }]
            final_occ.add(st)
            stats["rescued_misses"] += 1

    if keep_ps:
        stats["mean_keep_prob"] = round(float(np.mean(keep_ps)), 4)

    out: List[Dict] = []
    for st in sorted(new_groups.keys()):
        evs = new_groups[st]
        for idx, e in enumerate(evs):
            e["chord_size"] = len(evs)
            e["chord_idx"] = idx
            out.append(e)
    return out, stats
