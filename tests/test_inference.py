"""Run with python -m unittest discover -s tests. Weights are optional."""

import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.validate_xml import validate_xml_file
from src import inference
from src.dynode import build_dynode_payload
from src.inference import AudioCache, GenerationConfig, generate_chart


class InferenceTests(unittest.TestCase):
    def test_range_validation(self):
        for start, end in [(4, 4), (2, 1), (None, 0), (-1, 1), (0, float("nan"))]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                GenerationConfig(start_bar=start, end_bar=end)

    def test_dynode_input(self):
        config = GenerationConfig.from_dynode(
            start_bar=17, end_bar=25, offset_ms=1298, offset_sec=0.2, bpm=182,
        )
        self.assertEqual((config.start_bar, config.end_bar, config.offset_sec), (16, 24, 1.298))
        self.assertEqual(GenerationConfig.from_dynode(offset_ms=0).offset_sec, 0)
        self.assertEqual(GenerationConfig.from_dynode(offset_ms=-135).offset_sec, -0.135)
        self.assertEqual(GenerationConfig.from_dynode(start_bar=1.25).start_bar, 0.25)
        self.assertIsNone(GenerationConfig.from_dynode().offset_sec)
        with self.assertRaises(ValueError):
            GenerationConfig.from_dynode(start_bar=0)

    def test_dynode_hold_coordinates(self):
        hold = dict(type="HOLD", time=2, end_time=2.5, pos=1.5, wid=2)
        for base in (0, 1):
            with self.subTest(base=base):
                data = build_dynode_payload(
                    "test", 150, 0.15, "MIXER", "PAD", 14.5, {"left": [hold]}, bar_index_base=base,
                )
                note, = data["notes"]
                self.assertEqual(data["faces"]["left"], [note])
                self.assertEqual((note["bar"], note["end_bar"]), (2 + base, 2.5 + base))
                self.assertEqual((note["time_ms"], note["duration_ms"]), (3350, 800))
                self.assertEqual((note["pos"], note["width"], note["visual_width"]), (2.5, 2, 1))

    def test_grid_uses_absolute_zero_based_bars(self):
        from scripts.generate_v11 import decode_v11_front_skeleton

        n = 3 * 48
        probabilities = np.zeros((n, 4))
        probabilities[:, 0] = 1
        probabilities[[0, 48, 72, 96]] = [0, 1, 0, 0]
        skeleton = decode_v11_front_skeleton(
            probabilities, np.zeros(n), np.zeros(n), np.tile([1, 0, 0], (n, 1)),
            bpm=150, offset_sec=0.15, grid_div=48, start_bar_filter=1, end_bar_filter=2,
        )
        self.assertEqual([note["start_bar"] for note in skeleton], [1.0, 1.5])

    def test_feature_alignment_keeps_export_offset(self):
        with patch.object(inference, "estimate_inference_offset_sec", return_value=0.168):
            self.assertEqual(inference._align_offset({}, 150, None), (0.168, 0.168))
            offset, feature = inference._align_offset({}, 150, 0.150)
            self.assertEqual(offset, 0.150)
            self.assertAlmostEqual(feature, 0.168)
            self.assertEqual(inference._align_offset({}, 150, 0), (0, 0))

    def test_limits(self):
        low = GenerationConfig(difficulty=10.9, max_fingers=4, max_chord=3)
        self.assertEqual((low.finger_limit, low.chord_limit), (2, 2))
        self.assertEqual(GenerationConfig(difficulty=14, max_fingers=2, max_chord=3).finger_limit, 3)

    def test_dual_mixer_choreography_and_relief(self):
        from src.side_decode import apply_dual_mixer_front_relief, shape_dual_mixer_choreography

        # 1. 干净 4 连双侧齐扫：编排同向齐扫 + 宽红落点，并清空窗口内及 135ms 缓冲内的正面冲突键
        left = [{"type": "CHAIN", "time": 1.0 + i * 0.0625, "end_time": 1.0 + i * 0.0625, "pos": 1.75, "wid": 1.5} for i in range(4)]
        right = [{"type": "CHAIN", "time": 1.0 + i * 0.0625, "end_time": 1.0 + i * 0.0625, "pos": 1.75, "wid": 1.5} for i in range(4)]
        left, right, st_c = shape_dual_mixer_choreography(left, right)
        self.assertEqual(st_c["parallel_sweeps"], 1)
        self.assertEqual(st_c["wide_landings"], 1)
        self.assertGreaterEqual(left[-1]["wid"], 3.5)
        self.assertGreaterEqual(right[-1]["wid"], 3.5)

        front = [
            {"type": "NORMAL", "time": 1.0625, "end_time": 1.0625, "pos": 2.0, "wid": 1.0},
            {"type": "NORMAL", "time": 1.22, "end_time": 1.22, "pos": 2.0, "wid": 1.0},
            {"type": "NORMAL", "time": 2.0, "end_time": 2.0, "pos": 2.0, "wid": 1.0},
        ]
        front_out, st_r = apply_dual_mixer_front_relief(front, left, right, bpm=160.0)
        self.assertEqual(st_r["front_notes_relieved"], 2)
        self.assertEqual([e["time"] for e in front_out], [2.0])

        # 2. 正面长条撞上双侧齐扫：自动将双侧齐扫退回单侧，100% 保护正面 HOLD 防三手卡死
        l2 = [{"type": "CHAIN", "time": 3.0 + i * 0.0625, "end_time": 3.0 + i * 0.0625, "pos": 1.75, "wid": 1.5} for i in range(4)]
        r2 = [{"type": "CHAIN", "time": 3.0 + i * 0.0625, "end_time": 3.0 + i * 0.0625, "pos": 1.75, "wid": 1.5} for i in range(4)]
        f2 = [{"type": "HOLD", "time": 3.0625, "end_time": 3.5, "pos": 2.5, "wid": 1.0}]
        f2_out, st_r2 = apply_dual_mixer_front_relief(f2, l2, r2, bpm=160.0)
        self.assertEqual(len(f2_out), 1)
        self.assertEqual(st_r2["dual_sweep_windows"], 0)
        self.assertGreater(st_r2["isolated_sim_pruned"], 0)

    def test_humanized_hold_polish_and_tail_clearance(self):
        from src.onset_refine import guard_hold_tail_clearance, polish_front_holds

        # 1. 歪斜双黄条镜像对称 + 异手同位陪打纵连破除
        evs = [
            {"type": "HOLD", "time": 1.0, "end_time": 1.25, "pos": 0.0, "wid": 1.0},
            {"type": "HOLD", "time": 1.0, "end_time": 1.25, "pos": 2.2, "wid": 1.0},
            {"type": "HOLD", "time": 2.0, "end_time": 2.5, "pos": 3.5, "wid": 1.0},
            {"type": "NORMAL", "time": 2.125, "end_time": 2.125, "pos": 1.4, "wid": 1.0},
            {"type": "NORMAL", "time": 2.25, "end_time": 2.25, "pos": 1.4, "wid": 1.0},
        ]
        polished, st_p = polish_front_holds(evs, bpm=160.0)
        self.assertEqual(st_p["double_holds_symmetrized"], 1)
        dh = [e for e in polished if e["type"] == "HOLD" and e["time"] == 1.0]
        self.assertEqual(len(dh), 2)
        c0 = dh[0]["pos"] + 0.5 * dh[0]["wid"]
        c1 = dh[1]["pos"] + 0.5 * dh[1]["wid"]
        self.assertAlmostEqual(c0 + c1, 5.0, places=2)
        self.assertGreaterEqual(st_p["hold_accomp_jacks_broken"], 1)

        # 2. 蚊子腿短黄条无条件转蓝 + 异手无尾判拉满整拍 vs 同手留1/16间隙
        evs2 = [
            {"type": "HOLD", "time": 1.0, "end_time": 1.0625, "pos": 0.5, "wid": 1.0},  # 210 BPM 下仅 71ms
            {"type": "HOLD", "time": 2.0, "end_time": 2.5, "pos": 0.2, "wid": 1.0},     # 左手长条，右手接 2.5
            {"type": "NORMAL", "time": 2.5, "end_time": 2.5, "pos": 3.6, "wid": 1.0},   # 异手远端 -> 不截断
            {"type": "HOLD", "time": 3.0, "end_time": 3.5, "pos": 0.2, "wid": 1.0},     # 左手长条，同手接 3.5
            {"type": "NORMAL", "time": 3.5, "end_time": 3.5, "pos": 0.4, "wid": 1.0},   # 同手近端 -> 退 1/16
        ]
        guarded, st_g = guard_hold_tail_clearance(evs2, bpm=210.0)
        self.assertEqual(guarded[0]["type"], "NORMAL")
        self.assertAlmostEqual(guarded[1]["end_time"], 2.5, places=4)
        self.assertAlmostEqual(guarded[3]["end_time"], 3.4375, places=4)
        self.assertGreaterEqual(st_g["short_holds_to_tap"], 1)

    def test_human_charting_polish_accent_and_mirror(self):
        from src.onset_refine import apply_human_charting_polish

        # 构造 4 小节相同 Chroma 旋律 + 相同节奏型（应触发 2 小节镜像）+ 正侧双押（应加宽至 1.35）
        stems = np.zeros((4 * 48, 4, 81), dtype=np.float32)
        stems[:, :, 65] = 0.8
        stems[:, 3, 66] = 1.0  # 稳定 Chroma 保证 2 小节相似度 = 1.0
        front = []
        for b in (0.0, 2.0):
            for k, rel in enumerate((0.0, 0.25, 0.5, 0.75, 1.0, 1.5)):
                front.append({"type": "NORMAL", "time": b + rel, "end_time": b + rel, "pos": 0.5 + 0.3 * k, "wid": 1.0})
        right = [{"type": "NORMAL", "time": 0.25, "end_time": 0.25, "pos": 1.5, "wid": 2.0}]
        out, st = apply_human_charting_polish(front, [], right, stem_feats_raw=stems, grid_div=48, left_region="MIXER", right_region="PAD")
        self.assertEqual(st["mirrored_phrases"], 1)
        self.assertGreaterEqual(st["accent_wide_side"], 1)
        # 验证 Bar 0.25 与右 PAD 同刻被加宽至 1.35
        n_025 = next(e for e in out if abs(e["time"] - 0.25) < 1e-4)
        self.assertAlmostEqual(n_025["wid"], 1.35, places=2)
        # 验证 Bar 2.5 与 Bar 0.5 互为左右镜像（c0 + c2 == 5.0）
        n_05 = next(e for e in out if abs(e["time"] - 0.5) < 1e-4)
        n_25 = next(e for e in out if abs(e["time"] - 2.5) < 1e-4)
        self.assertAlmostEqual((n_05["pos"] + 0.5 * n_05["wid"]) + (n_25["pos"] + 0.5 * n_25["wid"]), 5.0, places=2)

    def test_v124_pad_continuous_mixer_grid_and_xml_ids(self):
        from scripts.generate import write_cmap_xml
        from src.side_decode import _slot5_probs_to_continuous_pad_pos, shape_mixer_anti_afk_trajectories

        # 1. 侧面 PAD 连续期望高度产出多样且对齐 0.1/0.05 栅格的位置
        heights = set()
        for a in np.linspace(0.0, 1.0, 11):
            p = np.array([1.0 - a, 0.5, 0.3, 0.5, a], dtype=np.float32)
            pos_q, c_q = _slot5_probs_to_continuous_pad_pos(p, 2.0, None, 12, audio_y_norm=float(a))
            heights.add(c_q)
            self.assertAlmostEqual(pos_q * 20.0, round(pos_q * 20.0), places=3)
        self.assertGreaterEqual(len(heights), 6)

        # 2. MIXER 滑轨全部落在 0.05 栅格上
        mix_evs = [{"type": "CHAIN", "time": 1.0 + i * 0.0625, "end_time": 1.0 + i * 0.0625, "pos": 1.75, "wid": 1.5} for i in range(6)]
        shaped, _ = shape_mixer_anti_afk_trajectories(mix_evs, "MIXER", None)
        for ev in shaped:
            self.assertAlmostEqual(ev["pos"] * 20.0, round(ev["pos"] * 20.0), places=3)

        # 3. XML 每面 m_id 从 0 独立编号
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "ids.xml"
            write_cmap_xml(
                xp, "test", 180.0, 0.0, "MIXER", "PAD",
                {
                    "front": [{"type": "NORMAL", "time": 1.0, "pos": 1.5, "wid": 1.0}],
                    "left": [{"type": "CHAIN", "time": 1.0, "pos": 1.5, "wid": 1.5}],
                    "right": [{"type": "NORMAL", "time": 1.0, "pos": 1.5, "wid": 2.0}],
                },
            )
            root = ET.fromstring(xp.read_bytes())
            for tag in ("m_notes", "m_notesLeft", "m_notesRight"):
                first_id = int(root.find(f"{tag}/m_notes/CMapNoteAsset/m_id").text)
                self.assertEqual(first_id, 0)

    def test_v124_single_mixer_hand_relief(self):
        from src.side_decode import apply_single_mixer_hand_relief

        # 左 MIXER 连续占手期间，正面出现最左沿蓝键 + 4 连超负荷 1/16 单蓝流 -> 领地避让 + 自动转蓝起红滑
        left = [{"type": "CHAIN", "time": 2.0 + i * 0.0625, "end_time": 2.0 + i * 0.0625, "pos": 1.5, "wid": 1.5} for i in range(6)]
        front = [
            {"type": "NORMAL", "time": 2.0 + i * 0.0625, "end_time": 2.0 + i * 0.0625, "pos": 0.2, "wid": 1.0}
            for i in range(5)
        ]
        out, st = apply_single_mixer_hand_relief(front, left, [], "MIXER", "PAD", bpm=180.0)
        self.assertGreaterEqual(st["front_territory_clamped"], 1)
        self.assertEqual(st["single_hand_streams_slid"], 1)
        self.assertEqual(out[0]["type"], "NORMAL")
        self.assertTrue(all(e["type"] == "CHAIN" for e in out[1:]))
        self.assertTrue(all((e["pos"] + 0.5 * e["wid"]) >= 1.65 for e in out))

    def test_cache_hit_does_not_recompute(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = AudioCache(Path(folder), Path(folder) / "features.npz")
            for stem in cache.stems.values():
                stem.touch()
            self.assertFalse(cache.ready)
            cache.mert_path.touch()
            self.assertTrue(cache.ready)
            with patch.object(inference, "_extract_mert") as extract:
                inference.prepare_audio(Path("unused.wav"), cache)
                extract.assert_not_called()

    @unittest.skipUnless(os.getenv("DYNARIA_TEST_AUDIO"), "set DYNARIA_TEST_AUDIO for model inference")
    def test_end_to_end(self):
        audio = Path(os.environ["DYNARIA_TEST_AUDIO"])
        progress = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = AudioCache(root / "stems", root / "mert.npz", root / "midi.npz")
            config = GenerationConfig(bpm=150, offset_sec=0.15, start_bar=2, end_bar=6, enable_midi=True)
            result = generate_chart(
                audio, config, cache=cache, progress=lambda value, message: progress.append(value),
            )
            self.assertTrue(cache.ready)
            self.assertTrue(cache.midi_path.is_file())
            self.assertEqual(progress, sorted(progress))
            self.assertEqual(progress[-1], 1.0)
            self.assertEqual(result.offset_sec, config.offset_sec)
            self.assertEqual(set(result.events), {"front", "left", "right"})
            payload = result.to_dynode("test")
            meta = payload["meta"]
            self.assertEqual(payload["schema_version"], "dynaria-dynode-v1")
            self.assertEqual(payload["bar_index_base"], 1)
            self.assertEqual((meta["start_bar"], meta["end_bar"], meta["offset_ms"]), (3, 7, 150))
            self.assertEqual(len(payload["notes"]), sum(map(len, result.events.values())))
            self.assertFalse(list(root.glob("*.xml")))
            output = root / "chart.xml"
            count = result.write_xml(output, "test")
            chart = ET.parse(output)
            self.assertEqual(count, len(chart.findall(".//CMapNoteAsset")))
            self.assertAlmostEqual(float(chart.findtext("m_timeOffset")), -0.15 * 150 / 240)
            self.assertTrue(validate_xml_file(output)["ok"])


if __name__ == "__main__":
    unittest.main()
