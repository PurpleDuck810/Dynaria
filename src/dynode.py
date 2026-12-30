"""标准 CMap 事件转换为 dynaria-dynode-v1 结构。"""

from __future__ import annotations

from typing import Dict, List, Optional


def build_dynode_payload(
    title: str,
    bpm: float,
    offset_sec: float,
    left_region: str,
    right_region: str,
    difficulty: float,
    face_events: Dict[str, List[Dict]],
    bar_index_base: int = 1,
    start_bar_0: Optional[float] = None,
    end_bar_0: Optional[float] = None,
) -> dict:
    """导出 DyNode 原生数据结构 JSON（1-based/0-based 小节、毫秒偏移、中心点坐标、Hold 头部+时长）。"""
    if bar_index_base not in (0, 1):
        raise ValueError("bar_index_base 必须为 0 或 1")
    bar_per_min = float(bpm) / 4.0
    sec_per_bar = 60.0 / bar_per_min
    bar_shift = float(bar_index_base)

    faces_out: Dict[str, List[Dict]] = {"front": [], "left": [], "right": []}
    flat_notes: List[Dict] = []

    for face in ("front", "left", "right"):
        for ev in face_events.get(face, []):
            ntype = str(ev["type"]).upper()
            t0_bar = float(ev["time"])
            t1_bar = float(ev.get("end_time", t0_bar)) if ntype == "HOLD" else t0_bar
            dur_bar = max(0.0, t1_bar - t0_bar)
            left_pos = float(ev["pos"])
            wid = float(ev["wid"])
            center_pos = left_pos + 0.5 * wid
            vis_wid = wid if face == "front" else wid * 0.5

            time_ms = (t0_bar * sec_per_bar + float(offset_sec)) * 1000.0
            dur_ms = dur_bar * sec_per_bar * 1000.0

            rec = {
                "face": face,
                "type": ntype,
                "bar": round(t0_bar + bar_shift, 6),
                "end_bar": round(t1_bar + bar_shift, 6),
                "duration_bar": round(dur_bar, 6),
                "time_ms": round(time_ms, 2),
                "duration_ms": round(dur_ms, 2),
                "pos": round(center_pos, 4),
                "center_pos": round(center_pos, 4),
                "left_pos": round(left_pos, 4),
                "width": round(wid, 4),
                "visual_width": round(vis_wid, 4),
            }
            faces_out[face].append(rec)
            flat_notes.append(rec)

    face_order = {"front": 0, "left": 1, "right": 2}
    flat_notes.sort(key=lambda n: (n["bar"], face_order[n["face"]], n["center_pos"]))

    return {
        "schema_version": "dynaria-dynode-v1",
        "bar_index_base": int(bar_index_base),
        "position_mode": "center",
        "meta": {
            "title": title,
            "bpm": round(float(bpm), 4),
            "bar_per_min": round(bar_per_min, 4),
            "offset_ms": round(float(offset_sec) * 1000.0, 2),
            "offset_sec": round(float(offset_sec), 6),
            "left_region": left_region,
            "right_region": right_region,
            "difficulty": round(float(difficulty), 2),
            "start_bar": (round(start_bar_0 + bar_shift, 6) if start_bar_0 is not None else None),
            "end_bar": (round(end_bar_0 + bar_shift, 6) if end_bar_0 is not None else None),
            "total_notes": len(flat_notes),
            "front_notes": len(faces_out["front"]),
            "left_notes": len(faces_out["left"]),
            "right_notes": len(faces_out["right"]),
        },
        "notes": flat_notes,
        "faces": faces_out,
    }
