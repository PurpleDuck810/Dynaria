"""Dynamix V1.1 两阶段三面统一推理生成器（UnifiedOnsetV11 -> 感知侧板 FrontLayoutV11）。

相比 V1.0 三阶段割裂管线的核心跃升：
1. 阶段一 UnifiedOnsetV11 一次前向同时输出正面与左右双侧骨架（共享 81维声学 + MERT线性插值 + 28维乐句自相似特征），
   内置独立 null_scalar_emb 真实 CFG、log_bpm、chart_max_fingers 与 MeterHead/FocusHead 推理激活；
2. 先完成正侧联合骨架解码（含自适应定数二分阈值、同拍 Hold+Tap 混押、MIXER 迟滞平台与动态键宽），
   再把精确的 8 维左右侧板实时占手条件 side_cond 直接喂给阶段二 FrontLayoutV11，
   让正面每一颗音符的左右手与横坐标从诞生之初就与左右侧板天然协调避让；
3. 虚拟 1.5x BPM 三连音双通道由 MIDI 与模型原生 MeterHead 联合门控，支持单拍级精准接管而不误杀混拍小节。
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# 保留旧脚本的两个可导入函数。
from src.decode_v11 import decode_v11_front_skeleton, run_stage1_unified_v11
from src.dynode import build_dynode_payload
from src.hf_weights import ensure_dynaria_weight
from src.inference import AudioCache, GenerationConfig, generate_chart, load_models

__all__ = ["main", "write_dynode_json", "decode_v11_front_skeleton", "run_stage1_unified_v11"]


def write_dynode_json(
    out_path: Path,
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
) -> int:
    """保留原有文件导出函数的参数和返回值。"""
    payload = build_dynode_payload(
        title, bpm, offset_sec, left_region, right_region, difficulty, face_events,
        bar_index_base, start_bar_0, end_bar_0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(payload["notes"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamix V1.2 两阶段三面统一谱面生成器（支持 DyNode 工具化原生兼容接口）")
    parser.add_argument("--input", type=Path, required=True, help="输入音频 (.mp3/.wav/.ogg/.flac) 或 .zip")
    parser.add_argument("--output", type=Path, default=None, help="输出标准 Dynamix CMap .xml 路径（与 --output-json 至少提供一个）")
    parser.add_argument("--output-json", type=Path, default=None, help="可选：额外导出 DyNode 原生格式 JSON（中心坐标 / 毫秒偏移 / Hold 头部+时长 / 可选 1-based 小节）")
    parser.add_argument("--title", type=str, default="", help="XML 曲目名 m_path（默认取 stem-cache-id 或文件名）")
    parser.add_argument("--stem-cache-id", type=str, default="", help="复用 data/separated/<id> 缓存目录名")
    parser.add_argument("--bpm", type=float, default=0.0, help="曲目 BPM（<=0 自动检测）")
    parser.add_argument("--offset", type=float, default=None, help="首拍偏移秒数（默认自动对齐；若同时提供 --offset-ms 则以 --offset-ms 为准）")
    parser.add_argument("--offset-ms", type=float, default=None, help="首拍偏移毫秒数（DyNode 兼容单位，如 44 或 -135）")
    parser.add_argument("--bar-index-base", type=int, default=0, choices=[0, 1], help="小节编号基准：0=标准XML从0起（默认），1=DyNode从1起（第一小节=1）")
    parser.add_argument("--dynode-compat", action="store_true", help="一键开启 DyNode 兼容模式（等价于 --bar-index-base 1，JSON 输出采用 1-based 小节、中心坐标与 Hold 时长）")
    parser.add_argument("--difficulty", type=float, default=14.5, help="目标 Reb 定数（如 12.0 / 14.5 / 15.1）")
    parser.add_argument("--density", type=float, default=0.0, help="目标正面 NPS（<=0 自动查表）")
    parser.add_argument("--style", type=str, default="DEFAULT", help="流派原型（DEFAULT/ARCH_BASS_MIXER/ARCH_SHORT_HOLD_GROOVE/ARCH_TECH_COORD/ARCH_STREAM_KB/ARCH_MELODIC_PAD 或谱师名）")
    parser.add_argument("--pattern", type=str, default="DEFAULT", help="阶段二强制全局键型（默认 DEFAULT 自动逐乐句规划）")
    parser.add_argument("--left-region", type=str, default="PAD", choices=["PAD", "MIXER", "MULTI", "NONE"])
    parser.add_argument("--right-region", type=str, default="PAD", choices=["PAD", "MIXER", "MULTI", "NONE"])
    parser.add_argument("--side-density", type=float, default=0.88, help="侧面密度倍率")
    parser.add_argument("--max-chord", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--max-fingers", type=int, default=4, help="三面最大并发指力（Lv<11 强制 2）")
    parser.add_argument("--threshold", type=float, default=0.0, help="手动正面阈值（<=0 启用全定数自适应二分校准）")
    parser.add_argument("--chord-bias", type=float, default=-0.15)
    parser.add_argument("--triple-bias", type=float, default=-0.08)
    parser.add_argument("--hold-boost", type=float, default=1.12)
    parser.add_argument("--chain-scale", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.82)
    parser.add_argument("--cfg-scale", type=float, default=1.25)
    parser.add_argument("--enable-midi", action="store_true", help="启用 ONNX Basic Pitch MIDI 音高引导与三连音校验")
    parser.add_argument("--dynamic-weights", type=str, default="none", choices=["none", "auto-lead"])
    parser.add_argument("--gain-schedule", type=str, default="")
    parser.add_argument("--start-bar", type=float, default=None)
    parser.add_argument("--end-bar", type=float, default=None)
    parser.add_argument("--unified-ckpt", type=Path, default=None, help="阶段一权重（默认>=13.5自动路由GIGA14-15专精版，否则用通用V1.1）")
    parser.add_argument("--layout-ckpt", type=Path, default=ROOT_DIR / "models" / "v11_layout_best.pt")
    parser.add_argument("--critic-ckpt", type=Path, default=ROOT_DIR / "models" / "v11_hitsound_critic.pt", help="虚拟打击音效听审模型权重")
    parser.add_argument("--disable-critic", action="store_true", help="关闭虚拟打击音效听审后处理")
    parser.add_argument("--no-bpm-fold", action="store_true", help="禁用极端 BPM（>280 或 <70）的 2^k 自动折算保护层")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output is None and args.output_json is None:
        parser.error("必须至少指定 --output（.xml）或 --output-json（DyNode JSON）之一。")

    # DyNode 兼容参数归一化（不破坏标准 CMap XML 0-based 规范）
    bar_index_base = 1 if args.dynode_compat else int(args.bar_index_base)
    options = dict(
        bpm=args.bpm, start_bar=args.start_bar, end_bar=args.end_bar,
        difficulty=args.difficulty, density=args.density,
        style="AUTO" if args.style == "DEFAULT" else args.style, pattern=args.pattern,
        left_region=args.left_region, right_region=args.right_region, side_density=args.side_density,
        max_chord=args.max_chord, max_fingers=args.max_fingers, threshold=args.threshold,
        chord_bias=args.chord_bias, triple_bias=args.triple_bias, hold_boost=args.hold_boost,
        chain_scale=args.chain_scale, temperature=args.temperature, cfg_scale=args.cfg_scale,
        enable_midi=args.enable_midi, dynamic_weights=args.dynamic_weights, gain_schedule=args.gain_schedule,
        enable_critic=not args.disable_critic,
        auto_fold_extreme_bpm=not args.no_bpm_fold,
    )
    if bar_index_base == 1:
        config = GenerationConfig.from_dynode(offset_ms=args.offset_ms, offset_sec=args.offset, **options)
        if args.start_bar is not None or args.end_bar is not None:
            print(f"[DyNode 1-based 小节换算] 输入小节 [{args.start_bar}, {args.end_bar}) "
                  f"-> 内部 0-based [{config.start_bar}, {config.end_bar})")
    else:
        offset = args.offset if args.offset_ms is None else args.offset_ms / 1000.0
        config = GenerationConfig(offset_sec=offset, **options)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    models = load_models(
        args.difficulty, unified_ckpt=args.unified_ckpt, layout_ckpt=args.layout_ckpt,
        critic_ckpt=args.critic_ckpt, enable_critic=not args.disable_critic, log=print,
    )
    song_id = args.stem_cache_id.strip() if args.stem_cache_id.strip() else args.input.stem
    xml_title = args.title.strip() if args.title.strip() else song_id

    sep_dir = ROOT_DIR / "data" / "separated"
    mert_dir = ROOT_DIR / "data" / "mert"

    with tempfile.TemporaryDirectory() as td:
        if args.input.suffix.lower() == ".zip":
            with zipfile.ZipFile(args.input, "r") as zf:
                auds = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".mp3", ".ogg", ".wav", ".flac")) and "preview" not in n.lower()
                ]
                if not auds:
                    raise ValueError("压缩包中未找到有效音频")
                audio_path = Path(td) / Path(auds[0]).name
                audio_path.write_bytes(zf.read(auds[0]))
        else:
            audio_path = args.input

        # 沿用 CLI 的预处理目录。缓存缺失时只在本次调用的临时目录提取。
        stems = sep_dir / song_id
        mert = mert_dir / f"{song_id}.npz"
        midi = (ROOT_DIR / "data" / "midi" / f"{song_id}.npz") if args.stem_cache_id.strip() else None
        cache = AudioCache(stems, mert, midi)
        if not all(path.is_file() for path in cache.stems.values()):
            stems = Path(td) / "stems"
        if not mert.is_file():
            mert = Path(td) / "mert.npz"
        result = generate_chart(audio_path, config, models=models, cache=AudioCache(stems, mert, midi), log=print)

    total_assets = result.write_xml(args.output, xml_title) if args.output is not None else 0
    json_notes_cnt = 0
    if args.output_json is not None:
        json_notes_cnt = write_dynode_json(
            out_path=args.output_json, title=xml_title, bpm=result.bpm, offset_sec=result.offset_sec,
            left_region=config.left_region, right_region=config.right_region, difficulty=config.difficulty,
            face_events=result.events, bar_index_base=bar_index_base,
            start_bar_0=config.start_bar, end_bar_0=config.end_bar,
        )
    front_events, left_events, right_events = (result.events[s] for s in ("front", "left", "right"))
    hs_stats = result.handshake_stats
    eff_style_name = result.style + ("(auto)" if config.style == "AUTO" and result.style != "DEFAULT" else "")
    n_tap = sum(1 for e in front_events if e["type"] == "NORMAL")
    n_chain = sum(1 for e in front_events if e["type"] == "CHAIN")
    n_hold = sum(1 for e in front_events if e["type"] == "HOLD")
    out_desc = " + ".join(
        ([str(args.output)] if args.output is not None else [])
        + ([f"{args.output_json} (DyNode JSON, base={bar_index_base}, notes={json_notes_cnt})"] if args.output_json is not None else [])
    )
    print(
        f"[V1.2 三面统一生成完成] {out_desc}\n"
        f"  曲目={xml_title} | 定数={args.difficulty} | 原型={eff_style_name} | 阈值={result.threshold} | 侧板={args.left_region}/{args.right_region}\n"
        f"  正面={len(front_events)} (蓝={n_tap}, 红={n_chain}, 黄={n_hold}) | 左={len(left_events)} | 右={len(right_events)} | XML节点={total_assets}\n"
        f"  正侧避让={hs_stats['front_nudged_away']} | 侧面独奏接管={hs_stats['side_spotlight_handoff']} | 感知侧板模型={'V1.1' if models.side_aware else 'V0.9'}"
    )
    est_model = ensure_dynaria_weight("reb_diff_estimator.pt", ROOT_DIR / "models", required=False)
    if args.output is not None and est_model.exists():
        try:
            from src.difficulty_estimator import predict_xml_constant
            est = predict_xml_constant(args.output, model_path=est_model)
            top_b = " / ".join(f"{h['bar_range']}({h['nps']}NPS)" for h in est["hardest_bars"][:2])
            print(
                f"  [Reb 定数体检] 预测 Reb 定数={est['predicted_constant']:.2f} (相对目标 {est['predicted_constant']-args.difficulty:+.2f}) | "
                f"均密={est['mean_nps']} | 高潮P90={est['peak_nps_p90']} | 最难段: {top_b}"
            )
        except Exception:
            pass


if __name__ == "__main__":
    main()
