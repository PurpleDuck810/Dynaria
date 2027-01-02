"""Dynamix 谱面推理与标准 CMap XML 导出脚本（V0.2 多槽位排键 + 自动Offset对齐版）。

核心升级：
1. 推理期自动鼓点相位对齐（Auto Beat-Phase Snap），无需手动微调 MP3 开头静音延迟
2. 基于多槽位热力图解码（底面 10 槽 / 侧面 5 槽），天然支持左右走位与底面同帧双押
3. 内置双手交互手感约束：密集连打防止同位僵死，结合音高走向（Chroma质心）自然流动
4. 严格遵守 PAD / MIXER / MULTI 区域规则与防重叠校验，导出标准 Dynamix CMap XML
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.preprocess import REGION_TO_ID, STEMS, extract_stem_grid_features, separate_stems
from src.model import DynamixChartNet


def estimate_inference_offset_sec(
    stem_paths: Dict[str, Path],
    bpm: float,
    sr: int = 22050,
    hop_length: int = 256,
) -> float:
    """在 [0, 1拍) 内自动寻找使鼓组+主乐器起音包络最对齐 1/4 拍网格的音频起始偏移（秒）。"""
    y_d, _ = librosa.load(str(stem_paths["drums"]), sr=sr, mono=True)
    y_o, _ = librosa.load(str(stem_paths["other"]), sr=sr, mono=True)
    od = librosa.onset.onset_strength(y=y_d, sr=sr, hop_length=hop_length)
    oo = librosa.onset.onset_strength(y=y_o, sr=sr, hop_length=hop_length)
    t_min = min(len(od), len(oo))
    env = 0.7 * (od[:t_min] / (np.percentile(od[:t_min], 99) + 1e-6)) + \
          0.3 * (oo[:t_min] / (np.percentile(oo[:t_min], 99) + 1e-6))
    frame_times = librosa.frames_to_time(np.arange(t_min), sr=sr, hop_length=hop_length)
    duration = float(frame_times[-1]) if len(frame_times) > 0 else 0.0

    beat_sec = 60.0 / bpm
    # 在 [-beat_sec/2, +beat_sec/2] 内按 2ms 步长搜索鼓点对齐度最高的相位
    base_beats = np.arange(0.0, duration, beat_sec, dtype=np.float32)
    shifts = np.arange(-beat_sec / 2.0, beat_sec / 2.0, 0.002, dtype=np.float32)
    best_off = 0.0
    best_score = -1.0
    for sh in shifts:
        pts = base_beats + sh
        pts = pts[(pts >= 0.0) & (pts <= duration)]
        if len(pts) == 0:
            continue
        score = float(np.interp(pts, frame_times, env, left=0.0, right=0.0).mean())
        if score > best_score:
            best_score = score
            best_off = float(sh)
    return best_off


def sliding_window_infer(
    model: DynamixChartNet,
    features: np.ndarray,  # [T, 4, 78]
    grid_div: int,
    left_region_id: int,
    right_region_id: int,
    style_id: int,
    diff_norm: float,
    density_norm: float,
    device: torch.device,
    window_steps: int = 384,
    stride_steps: int = 192,
) -> Dict[str, np.ndarray]:
    total_t = features.shape[0]
    n_fslots = model.num_front_slots
    n_sslots = model.num_side_slots

    prob_sum = np.zeros((total_t, 3, 4), dtype=np.float32)
    fslot_sum = np.zeros((total_t, n_fslots), dtype=np.float32)
    sslot_sum = np.zeros((total_t, 2, n_sslots), dtype=np.float32)
    wid_sum = np.zeros((total_t, 3), dtype=np.float32)
    weight_sum = np.zeros((total_t, 1), dtype=np.float32)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    starts = list(range(0, max(1, total_t - window_steps + 1), stride_steps))
    if starts[-1] + window_steps < total_t:
        starts.append(max(0, total_t - window_steps))

    lreg_t = torch.tensor([left_region_id], dtype=torch.long, device=device)
    rreg_t = torch.tensor([right_region_id], dtype=torch.long, device=device)
    style_t = torch.tensor([style_id], dtype=torch.long, device=device)
    scal_t = torch.tensor([[diff_norm, density_norm]], dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        for st in starts:
            ed = min(total_t, st + window_steps)
            seg = features[st:ed].astype(np.float32)
            seg_len = seg.shape[0]
            if seg_len < window_steps:
                seg = np.pad(seg, ((0, window_steps - seg_len), (0, 0), (0, 0)))

            x_t = torch.from_numpy(seg).unsqueeze(0).to(device)
            beat_t = torch.arange(st, st + window_steps, dtype=torch.long, device=device).unsqueeze(0) % grid_div

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x_t, beat_t, lreg_t, rreg_t, style_t, scal_t)
                probs = torch.sigmoid(out["logits"])[0, :seg_len].float().cpu().numpy()
                fslots = torch.sigmoid(out["front_slot_logits"])[0, :seg_len].float().cpu().numpy()
                sslots = torch.sigmoid(out["side_slot_logits"])[0, :seg_len].float().cpu().numpy()
                wid = out["wid_pred"][0, :seg_len].float().cpu().numpy()

            prob_sum[st:ed] += probs
            fslot_sum[st:ed] += fslots
            sslot_sum[st:ed] += sslots
            wid_sum[st:ed] += wid
            weight_sum[st:ed] += 1.0

    w = np.maximum(weight_sum, 1.0)
    return {
        "probs": prob_sum / w[:, :, None],
        "front_slots": fslot_sum / w,
        "side_slots": sslot_sum / w[:, :, None],
        "wid_pred": wid_sum / w,
    }


def _slot_to_center(slot_idx: int, num_slots: int) -> float:
    """将离散槽位索引映射到 Dynamix 中心坐标 [0.5, 4.5] 区间内并按 0.1 分度量化。"""
    raw = (slot_idx + 0.5) / float(num_slots) * 4.4 + 0.3
    return round(raw * 10.0) / 10.0


def decode_front_notes(
    probs: np.ndarray,       # [T, 4]
    slot_probs: np.ndarray,  # [T, 10]
    wid_pred: np.ndarray,    # [T]
    melody_pitch: np.ndarray,# [T] 归一化旋律音高轮廓 [0, 1]
    grid_div: int,
    threshold: float = 0.45,
    chord_threshold: float = 0.38,
    nms_radius: int = 1,
) -> List[Dict]:
    """底面多槽位解码 + 双手交互与音高跟随排键。"""
    t_len, n_slots = slot_probs.shape
    events: List[Dict] = []

    # 跟踪各槽位长条占用结束帧，防止叠键
    slot_busy_until = np.full(n_slots, -1, dtype=np.int32)
    last_t = -999
    last_slot = n_slots // 2
    last_hand = 0  # 0=左手(偏左), 1=右手(偏右)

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

        # 构建当前帧槽位得分 = 模型空间预测 + 轻微旋律音高引导 + 交互防僵死排斥
        sp = slot_probs[t].copy()
        # 屏蔽正被 Hold 占用的槽位及其紧邻半槽
        for s in range(n_slots):
            if t <= slot_busy_until[s]:
                sp[s] = -1.0

        # 轻微融入旋律音高趋势（避免高潮段所有槽位概率接近时原地踏步）
        pitch_slot = float(melody_pitch[t]) * (n_slots - 1)
        slot_coords = np.arange(n_slots, dtype=np.float32)
        pitch_prior = 0.08 * np.exp(-0.5 * ((slot_coords - pitch_slot) / 2.2) ** 2)
        sp_adj = sp + pitch_prior

        dt = t - last_t
        if 0 < dt <= max(6, grid_div // 6):
            # 16分/8分密集交互时，对刚按过的同槽位施加交互排斥，鼓励左右手自然交替
            sp_adj[last_slot] -= 0.18
            if last_hand == 0:
                sp_adj[max(0, last_slot + 1) : min(n_slots, last_slot + 5)] += 0.09
            else:
                sp_adj[max(0, last_slot - 4) : last_slot] += 0.09
            # 防止单手瞬移过远（距离超过6槽轻度惩罚）
            too_far = np.abs(slot_coords - last_slot) > 6
            sp_adj[too_far] -= 0.06

        primary_slot = int(np.argmax(sp_adj))
        if sp[primary_slot] < 0:
            continue

        chosen_slots = [primary_slot]

        # 检查是否构成自然底面双押（仅限 NORMAL / HOLD，且两键间距至少 2 槽 = 1.0 键宽）
        if best_c in (0, 2):
            sp_second = sp.copy()
            lo_s = max(0, primary_slot - 2)
            hi_s = min(n_slots, primary_slot + 3)
            sp_second[lo_s:hi_s] = -1.0
            sec_slot = int(np.argmax(sp_second))
            if sp_second[sec_slot] >= chord_threshold:
                chosen_slots.append(sec_slot)

        vis_wid = round(float(np.clip(wid_pred[t], 0.7, 1.6)) * 20.0) / 20.0
        if len(chosen_slots) > 1:
            vis_wid = min(vis_wid, 1.0)
        start_bar = round(t / float(grid_div), 6)

        for sl in sorted(chosen_slots):
            center_pos = _slot_to_center(sl, n_slots)
            left_edge = round(center_pos - vis_wid / 2.0, 4)

            if best_c == 0:
                events.append({"type": "NORMAL", "time": start_bar, "pos": left_edge, "wid": vis_wid})
            elif best_c == 1:
                events.append({"type": "CHAIN", "time": start_bar, "pos": left_edge, "wid": vis_wid})
            else:
                end_t = t + max(6, grid_div // 8)
                while end_t < t_len - 1 and probs[end_t, 3] >= 0.40 and (end_t - t) < grid_div * 3:
                    end_t += 1
                end_bar = round(end_t / float(grid_div), 6)
                events.append(
                    {
                        "type": "HOLD",
                        "time": start_bar,
                        "end_time": end_bar,
                        "pos": left_edge,
                        "wid": vis_wid,
                    }
                )
                slot_busy_until[max(0, sl - 1) : min(n_slots, sl + 2)] = end_t

        last_t = t
        last_slot = primary_slot
        last_hand = 1 - last_hand if len(chosen_slots) == 1 else (0 if primary_slot < n_slots // 2 else 1)

    return events


def decode_side_notes(
    probs: np.ndarray,       # [T, 4]
    slot_probs: np.ndarray,  # [T, 5]
    wid_pred: np.ndarray,    # [T]
    region: str,
    grid_div: int,
    threshold: float = 0.50,
    nms_radius: int = 2,
) -> List[Dict]:
    """左/右侧面解码，强制遵守 PAD/MIXER/MULTI 合法性与防重叠。"""
    p = probs.copy()
    if region == "PAD":
        p[:, 1] = 0.0
    elif region == "MIXER":
        p[:, 0] = 0.0
        p[:, 2] = 0.0
        p[:, 3] = 0.0

    t_len, n_slots = slot_probs.shape
    events: List[Dict] = []
    hold_until = -1
    last_slot = n_slots // 2
    last_t = -999

    for t in range(t_len):
        if t <= hold_until:
            continue

        c_scores = p[t, :3]
        best_c = int(np.argmax(c_scores))
        score = float(c_scores[best_c])
        if score < threshold:
            continue

        lo = max(0, t - nms_radius)
        hi = min(t_len, t + nms_radius + 1)
        if score < float(p[lo:hi, best_c].max()) - 1e-6:
            continue

        sp = slot_probs[t].copy()
        if 0 < t - last_t <= grid_div // 4 and region == "PAD":
            sp[last_slot] -= 0.12
        sl = int(np.argmax(sp))

        center_pos = _slot_to_center(sl, n_slots)
        vis_wid = round(float(np.clip(wid_pred[t], 0.8, 1.6)) * 20.0) / 20.0
        native_wid = round(vis_wid * 2.0, 2)
        left_edge = round(center_pos - native_wid / 2.0, 4)
        start_bar = round(t / float(grid_div), 6)

        if best_c == 0:
            events.append({"type": "NORMAL", "time": start_bar, "pos": left_edge, "wid": native_wid})
        elif best_c == 1:
            events.append({"type": "CHAIN", "time": start_bar, "pos": left_edge, "wid": native_wid})
        else:
            end_t = t + max(6, grid_div // 8)
            while end_t < t_len - 1 and p[end_t, 3] >= 0.40 and (end_t - t) < grid_div * 3:
                end_t += 1
            end_bar = round(end_t / float(grid_div), 6)
            events.append(
                {
                    "type": "HOLD",
                    "time": start_bar,
                    "end_time": end_bar,
                    "pos": left_edge,
                    "wid": native_wid,
                }
            )
            hold_until = end_t

        last_slot = sl
        last_t = t

    return events


def write_cmap_xml(
    out_path: Path,
    title: str,
    bpm: float,
    time_offset: float,
    left_region: str,
    right_region: str,
    face_events: Dict[str, List[Dict]],
    diff_suffix: str = "G",
) -> int:
    root = ET.Element(
        "CMap",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xmlns:xsd": "http://www.w3.org/2001/XMLSchema",
        },
    )
    bar_per_min = bpm / 4.0
    # Dynamix CMap 规范: audio_sec = (m_time - m_timeOffset) * (60 / m_barPerMin)
    # 因此首拍在音频第 time_offset 秒时，m_timeOffset（单位：小节）= -time_offset * bar_per_min / 60
    xml_offset_bars = -float(time_offset) * (bar_per_min / 60.0)
    ET.SubElement(root, "m_path").text = title
    ET.SubElement(root, "m_barPerMin").text = f"{bar_per_min:.4f}"
    ET.SubElement(root, "m_timeOffset").text = f"{xml_offset_bars:.6f}"
    ET.SubElement(root, "m_leftRegion").text = left_region
    ET.SubElement(root, "m_rightRegion").text = right_region
    ET.SubElement(root, "m_mapID").text = f"_map_{title}_{diff_suffix}"

    tag_map = {"front": "m_notes", "left": "m_notesLeft", "right": "m_notesRight"}
    total_assets = 0

    for face in ("front", "left", "right"):
        outer = ET.SubElement(root, tag_map[face])
        inner = ET.SubElement(outer, "m_notes")
        next_id = 0  # 每面独立从 0 编号，对齐 DyNode 与 Dynamix 官方规范
        for ev in face_events.get(face, []):
            if ev["type"] == "HOLD":
                head_id = next_id
                sub_id = next_id + 1
                next_id += 2
                node = ET.SubElement(inner, "CMapNoteAsset")
                ET.SubElement(node, "m_id").text = str(head_id)
                ET.SubElement(node, "m_type").text = "HOLD"
                ET.SubElement(node, "m_time").text = f"{ev['time']:.6f}".rstrip("0").rstrip(".")
                ET.SubElement(node, "m_position").text = f"{ev['pos']:.4f}".rstrip("0").rstrip(".")
                ET.SubElement(node, "m_width").text = f"{ev['wid']:.4f}".rstrip("0").rstrip(".")
                ET.SubElement(node, "m_subId").text = str(sub_id)

                sub = ET.SubElement(inner, "CMapNoteAsset")
                ET.SubElement(sub, "m_id").text = str(sub_id)
                ET.SubElement(sub, "m_type").text = "SUB"
                ET.SubElement(sub, "m_time").text = f"{ev['end_time']:.6f}".rstrip("0").rstrip(".")
                ET.SubElement(sub, "m_position").text = f"{ev['pos']:.4f}".rstrip("0").rstrip(".")
                ET.SubElement(sub, "m_width").text = f"{ev['wid']:.4f}".rstrip("0").rstrip(".")
                ET.SubElement(sub, "m_subId").text = "-1"
                total_assets += 2
            else:
                nid = next_id
                next_id += 1
                node = ET.SubElement(inner, "CMapNoteAsset")
                ET.SubElement(node, "m_id").text = str(nid)
                ET.SubElement(node, "m_type").text = ev["type"]
                ET.SubElement(node, "m_time").text = f"{ev['time']:.6f}".rstrip("0").rstrip(".")
                ET.SubElement(node, "m_position").text = f"{ev['pos']:.4f}".rstrip("0").rstrip(".")
                ET.SubElement(node, "m_width").text = f"{ev['wid']:.4f}".rstrip("0").rstrip(".")
                ET.SubElement(node, "m_subId").text = "-1"
                total_assets += 1

    ET.indent(root, space="\t")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    return total_assets


def main() -> None:
    parser = argparse.ArgumentParser(description="从音频推理生成 Dynamix CMap XML 谱面 (V0.2)")
    parser.add_argument("--input", type=Path, required=True, help="音频文件路径或谱面 .zip")
    parser.add_argument("--checkpoint", type=Path, default=ROOT_DIR / "models" / "best.pt")
    parser.add_argument("--output", type=Path, required=True, help="导出的 .xml 路径")
    parser.add_argument("--bpm", type=float, default=0.0, help="歌曲BPM（为0时自动检测）")
    parser.add_argument("--offset", type=float, default=None, help="首拍偏移（秒，省略时自动相位对齐）")
    parser.add_argument("--left-region", type=str, default="MIXER", choices=["PAD", "MIXER", "MULTI"])
    parser.add_argument("--right-region", type=str, default="PAD", choices=["PAD", "MIXER", "MULTI"])
    parser.add_argument("--difficulty", type=float, default=14.5, help="目标难度定数")
    parser.add_argument("--density", type=float, default=10.0, help="目标物量密度（每秒音符数）")
    parser.add_argument("--style", type=str, default="DEFAULT", help="谱风名称（默认 DEFAULT）")
    parser.add_argument("--threshold", type=float, default=0.0, help="统一出键阈值（为0时自动使用最优分面阈值）")
    parser.add_argument("--front-th", type=float, default=0.0)
    parser.add_argument("--left-th", type=float, default=0.0)
    parser.add_argument("--right-th", type=float, default=0.0)
    parser.add_argument("--chord-th", type=float, default=0.38, help="底面同帧双押槽位阈值")
    parser.add_argument("--sep-dir", type=Path, default=ROOT_DIR / "data" / "separated")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_cfg"]
    style_map: Dict[str, int] = ckpt.get("style_map", {"DEFAULT": 0})
    saved_th: Dict[str, float] = ckpt.get("best_thresholds", {"front": 0.45, "left": 0.50, "right": 0.50})
    th_front = args.front_th or args.threshold or float(saved_th.get("front", 0.45))
    th_left = args.left_th or args.threshold or float(saved_th.get("left", 0.50))
    th_right = args.right_th or args.threshold or float(saved_th.get("right", 0.50))
    grid_div = int(model_cfg["grid_div"])
    style_id = style_map.get(args.style, 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DynamixChartNet(**model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    song_id = args.input.stem
    with tempfile.TemporaryDirectory() as td:
        if args.input.suffix.lower() == ".zip":
            with zipfile.ZipFile(args.input, "r") as zf:
                audio_members = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".mp3", ".ogg", ".wav", ".flac")) and "preview" not in n.lower()
                ]
                audio_path = Path(td) / Path(audio_members[0]).name
                audio_path.write_bytes(zf.read(audio_members[0]))
        else:
            audio_path = args.input

        duration = librosa.get_duration(path=str(audio_path))
        bpm = args.bpm
        if bpm <= 0:
            y_tmp, sr_tmp = librosa.load(str(audio_path), sr=22050, mono=True)
            tempo, _ = librosa.beat.beat_track(y=y_tmp, sr=sr_tmp)
            bpm = float(np.atleast_1d(tempo)[0])
            print(f"[自动检测] 估算 BPM = {bpm:.2f}")

        stem_dir = args.sep_dir / song_id
        if all((stem_dir / f"{s}.wav").exists() for s in STEMS):
            stem_paths = {s: stem_dir / f"{s}.wav" for s in STEMS}
        else:
            from demucs.api import Separator
            sep = Separator(model="htdemucs", device="cuda" if torch.cuda.is_available() else "cpu", progress=False)
            stem_paths = separate_stems(audio_path, stem_dir, sep)

        if args.offset is None:
            offset_sec = estimate_inference_offset_sec(stem_paths, bpm)
            print(f"[自动相位对齐] 估算最优 Offset = {offset_sec*1000:+.1f} ms")
        else:
            offset_sec = float(args.offset)

        sec_per_bar = 60.0 / (bpm / 4.0)
        max_bar = int(np.ceil((duration - offset_sec) / sec_per_bar))
        num_steps = max_bar * grid_div
        grid_times = (np.arange(num_steps, dtype=np.float32) / float(grid_div)) * sec_per_bar + offset_sec

        stem_feats = [extract_stem_grid_features(stem_paths[s], grid_times) for s in STEMS]
        features = np.stack(stem_feats, axis=1)

    res = sliding_window_infer(
        model=model,
        features=features,
        grid_div=grid_div,
        left_region_id=REGION_TO_ID[args.left_region],
        right_region_id=REGION_TO_ID[args.right_region],
        style_id=style_id,
        diff_norm=args.difficulty / 15.0,
        density_norm=min(args.density / 15.0, 1.5),
        device=device,
    )

    # 从 vocals(ch2) + other(ch3) 的 12 维 Chroma 提取旋律音高质心 [0, 1]，辅助自然走位
    chroma = 0.4 * features[:, 2, 66:78] + 0.6 * features[:, 3, 66:78]
    bins = np.arange(12, dtype=np.float32)[None, :]
    melody_pitch = (chroma * bins).sum(axis=1) / (chroma.sum(axis=1) + 1e-6) / 11.0

    probs = res["probs"]
    face_events = {
        "front": decode_front_notes(
            probs[:, 0], res["front_slots"], res["wid_pred"][:, 0], melody_pitch,
            grid_div, threshold=th_front, chord_threshold=args.chord_th,
        ),
        "left": decode_side_notes(
            probs[:, 1], res["side_slots"][:, 0], res["wid_pred"][:, 1],
            args.left_region, grid_div, threshold=th_left,
        ),
        "right": decode_side_notes(
            probs[:, 2], res["side_slots"][:, 1], res["wid_pred"][:, 2],
            args.right_region, grid_div, threshold=th_right,
        ),
    }

    total_assets = write_cmap_xml(
        out_path=args.output,
        title=song_id,
        bpm=bpm,
        time_offset=offset_sec,
        left_region=args.left_region,
        right_region=args.right_region,
        face_events=face_events,
    )

    print(
        f"[V0.2 生成完成] {args.output}\n"
        f"  阈值(F/L/R)=({th_front}/{th_left}/{th_right}) | "
        f"正面={len(face_events['front'])} | 左面({args.left_region})={len(face_events['left'])} | "
        f"右面({args.right_region})={len(face_events['right'])} | XML总节点(含SUB)={total_assets}"
    )


if __name__ == "__main__":
    main()
