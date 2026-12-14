"""Comprehensive verification suite for the end-to-end autonomous surgical needle VLM pipeline."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
import numpy as np

AUTO_DIR = Path(__file__).resolve().parent
SURGICAL_DIR = AUTO_DIR.parent
HALO_ROOT = SURGICAL_DIR.parent
PROJECT_ROOT = HALO_ROOT.parent

for p in (str(SURGICAL_DIR), str(HALO_ROOT), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from autonomous.codec import (
    ASSISTANT_TURN_PREFIX,
    ActionFormatError,
    CHUNK_HORIZON,
    EPISODE_STEPS,
    ROI_CROP_H,
    ROI_CROP_W,
    ROI_OUT_H,
    ROI_OUT_W,
    STEREO_HANDOFF_V3_SYSTEM_PROMPT,
    STEREO_HANDOFF_V3_TASK_ID,
    STEREO_SYSTEM_PROMPT,
    STEREO_V1_TASK_ID,
    STEREO_V2_SYSTEM_PROMPT,
    STEREO_V2_TASK_ID,
    SYSTEM_PROMPT,
    TASK_ID,
    build_observation_payload,
    build_observation_text,
    dequantize_tick_action,
    encode_assistant_target,
    parse_action_chunk,
    project_world_mm_to_roi_pixel,
    quantize_native_action,
    system_prompt_for_state,
)
from autonomous.teacher import (
    FRESH_UNSEEN_48_SEEDS,
    OFFICIAL_COHORT1_SEEDS,
    OPEN_VAL_32_LAYOUTS,
    PROSPECTIVE_COHORT2_SEEDS,
    PROSPECTIVE_COHORT3_SEEDS,
    RING_RESERVED_SEEDS,
    V12_APPROACH_PERTURB_SEED_START,
    V12_MISSED_BITE_SEED_START,
    V12_NOMINAL_SEED_START,
    V12_ONPOLICY_MINE_SEED_START,
    V12_SMPO_SEED_START,
    V12_VALIDATION_SEED_START,
    V8_APPROACH_RECOVERY_SEED_START,
    V8_EARLY_RECOVERY_SEED_START,
    V8_LATE_POKE_RECOVERY_SEED_START,
    V8_NOMINAL_SEED_START,
    V8_POKE_RECOVERY_SEED_START,
    V8_SMPO_SEED_START,
    V8_VALIDATION_SEED_START,
    V9_APPROACH_RECOVERY_SEED_START,
    V9_EARLY_RECOVERY_SEED_START,
    V9_LATE_POKE_RECOVERY_SEED_START,
    V9_NOMINAL_SEED_START,
    V9_POKE_RECOVERY_SEED_START,
    V9_SMPO_SEED_START,
    V9_TILTED_POKE_SEED_START,
    V9_VALIDATION_SEED_START,
    V10_APPROACH_RECOVERY_SEED_START,
    V10_LATE_POKE_RECOVERY_SEED_START,
    V10_MISSED_BITE_SEED_START,
    V10_NOMINAL_SEED_START,
    V10_ONPOLICY_MINE_SEED_START,
    V10_POKE3D_SEED_START,
    V10_POKE_RECOVERY_SEED_START,
    V10_REFINEMENT_SEED_START,
    V10_SMPO_SEED_START,
    V10_TILTED_POKE_SEED_START,
    V10_VALIDATION_SEED_START,
    reject_overlapping_seeds,
    resolve_protected_seeds,
)


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _ast_dataclass_fields(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    names.add(item.target.id)
    return names


class TestAutonomousCodec(unittest.TestCase):
    def test_quantize_dequantize_round_trip(self) -> None:
        raw = np.array([0.1234, -0.55, 0.0, 0.9999, -1.0, -0.3456, 0.7, -0.025, -0.4, 1.0])
        ticks = quantize_native_action(raw)
        self.assertEqual(ticks, [123, -550, 0, 1000, -1, -346, 700, -25, -400, 1])
        restored = dequantize_tick_action(ticks)
        self.assertTrue(np.allclose(raw, restored, atol=5.1e-4))
        self.assertEqual(float(restored[4]), -1.0)
        self.assertEqual(float(restored[9]), 1.0)

    def test_parse_canonical_fenced_and_invalid_chunks(self) -> None:
        vision = {
            "needle_tip_px": [310, 240],
            "bite_px": [295, 228],
            "ball_px": [342, 212],
            "tip_to_ball_tenth_mm": [45, -82, 63],
        }
        steps = [
            np.array([0.1, -0.2, 0.3, 0.0, -1.0, -0.4, 0.5, -0.1, 0.25, 1.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.2, -0.3, 0.4, -0.5, -1.0]),
        ]
        target = encode_assistant_target(vision, steps)
        parsed, meta = parse_action_chunk(target)
        self.assertFalse(meta["fenced_json"])
        self.assertEqual(len(parsed), 2)
        self.assertEqual(meta["vision"], vision)

        fenced = f"```json\n{target}\n```"
        parsed_fenced, meta_fenced = parse_action_chunk(fenced)
        self.assertTrue(meta_fenced["fenced_json"])
        self.assertEqual(len(parsed_fenced), 2)
        self.assertTrue(np.allclose(parsed[0], parsed_fenced[0]))

        # Single flat 10-element array fallback
        flat, _ = parse_action_chunk("[0,0,0,0,1,100,-200,50,0,-1]")
        self.assertEqual(len(flat), 1)
        self.assertAlmostEqual(float(flat[0][5]), 0.1)

        # Reject invalid completions strictly
        for bad in (
            "",
            "{}",
            '{"actions":[]}',
            '{"actions":[[0,0,0,0,0,0,0,0,0,1]]}',      # jaw1=0 invalid
            '{"actions":[[1001,0,0,0,1,0,0,0,0,-1]]}',  # dx1 > 1000
            '{"actions":[[true,0,0,0,1,0,0,0,0,-1]]}',  # boolean rejected
        ):
            with self.assertRaises(ActionFormatError):
                parse_action_chunk(bad)

    def test_stereo_v2_clock_free_payload_and_tangent_round_trip(self) -> None:
        mat = [[1.0, 0.0, 0.0, 320.0], [0.0, 1.0, 0.0, 240.0], [0.0, 0.0, 0.0, 1.0]]
        base_state = {
            "step": 49,
            "tools": {
                "psm1": {"eef_mm": [570.0, 32.0, 720.0], "tip_mm": [572.0, 31.0, 718.0], "euler_deg": [0.0, -30.0, 0.0], "jaw_deg": 35.0},
                "psm2": {"eef_mm": [568.0, -18.0, 715.0], "tip_mm": [570.0, -16.0, 714.0], "euler_deg": [0.0, 70.0, 0.0], "jaw_deg": 2.0},
            },
            "world_mm_to_pixel": mat,
            "world_mm_to_pixel_side": mat,
        }
        v1_payload = build_observation_payload(base_state)
        self.assertEqual(v1_payload["task"], STEREO_V1_TASK_ID)
        self.assertEqual(v1_payload["step"], 49)
        self.assertEqual(v1_payload["remaining_steps"], 2)
        self.assertEqual(system_prompt_for_state(base_state), STEREO_SYSTEM_PROMPT)

        v2_state = dict(base_state, task_version="stereo-v2")
        v2_payload = build_observation_payload(v2_state)
        self.assertEqual(v2_payload["task"], STEREO_V2_TASK_ID)
        self.assertNotIn("step", v2_payload)
        self.assertNotIn("remaining_steps", v2_payload)
        self.assertIn("tip_side_px", v2_payload["tools"]["psm2"])
        self.assertEqual(system_prompt_for_state(v2_state), STEREO_V2_SYSTEM_PROMPT)

        # Identical geometry at step 44 vs step 49 must produce byte-identical stereo-v2 prompt!
        v2_step44 = dict(v2_state, step=44)
        self.assertEqual(build_observation_text(v2_state), build_observation_text(v2_step44))

        vision_v2 = {
            "needle_tip_px": [310, 240],
            "bite_px": [295, 228],
            "ball_px": [342, 212],
            "needle_tip_side_px": [280, 250],
            "ball_side_px": [290, 215],
            "tip_to_ball_tenth_mm": [12, -24, 58],
            "tip_tangent_hundredths": [18, -32, 93],
        }
        steps = [np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.04, -0.06, 0.18, 0.0, -1.0])] * 5
        encoded = encode_assistant_target(vision_v2, steps)
        parsed, meta = parse_action_chunk(encoded)
        self.assertEqual(len(parsed), 5)
        self.assertEqual(meta["vision"], vision_v2)

        # Verify all v8 and v9 seed blocks are disjoint from protected seeds and from each other.
        protected = resolve_protected_seeds(PROJECT_ROOT)
        v8_starts = (
            V8_NOMINAL_SEED_START,
            V8_EARLY_RECOVERY_SEED_START,
            V8_APPROACH_RECOVERY_SEED_START,
            V8_POKE_RECOVERY_SEED_START,
            V8_LATE_POKE_RECOVERY_SEED_START,
            V8_VALIDATION_SEED_START,
            V8_SMPO_SEED_START,
        )
        v9_starts = (
            V9_NOMINAL_SEED_START,
            V9_EARLY_RECOVERY_SEED_START,
            V9_APPROACH_RECOVERY_SEED_START,
            V9_POKE_RECOVERY_SEED_START,
            V9_LATE_POKE_RECOVERY_SEED_START,
            V9_TILTED_POKE_SEED_START,
            V9_VALIDATION_SEED_START,
            V9_SMPO_SEED_START,
        )
        v8_all: set[int] = set()
        for start in v8_starts:
            block = set(range(start, start + 1000))
            self.assertEqual(len(block & protected), 0)
            v8_all.update(block)
        v9_all: set[int] = set()
        for start in v9_starts:
            block = set(range(start, start + 1000))
            self.assertEqual(len(block & protected), 0)
            self.assertEqual(len(block & v8_all), 0)
            self.assertEqual(len(block & v9_all), 0)
            v9_all.update(block)

        # Verify Cohort 1, Prospective Cohort 2, Open-Val N=32, and Ring seeds are all protected!
        self.assertTrue(set(OFFICIAL_COHORT1_SEEDS).issubset(protected))
        self.assertTrue(set(PROSPECTIVE_COHORT2_SEEDS).issubset(protected))
        self.assertTrue(set(OPEN_VAL_32_LAYOUTS).issubset(protected))
        self.assertTrue(set(RING_RESERVED_SEEDS).issubset(protected))

        # Verify all v10 seed blocks (7100001..7199999) are disjoint from protected, v8, v9, and each other.
        v10_starts = (
            V10_NOMINAL_SEED_START,
            V10_MISSED_BITE_SEED_START,
            V10_APPROACH_RECOVERY_SEED_START,
            V10_POKE_RECOVERY_SEED_START,
            V10_LATE_POKE_RECOVERY_SEED_START,
            V10_TILTED_POKE_SEED_START,
            V10_POKE3D_SEED_START,
            V10_VALIDATION_SEED_START,
            V10_SMPO_SEED_START,
            V10_ONPOLICY_MINE_SEED_START,
            V10_REFINEMENT_SEED_START,
        )
        v10_all: set[int] = set()
        for start in v10_starts:
            block = set(range(start, start + 2000))
            self.assertEqual(len(block & protected), 0)
            self.assertEqual(len(block & v8_all), 0)
            self.assertEqual(len(block & v9_all), 0)
            self.assertEqual(len(block & v10_all), 0)
            v10_all.update(block)

    def test_stereo_handoff_v3_roi_codec_window_and_protected_seeds(self) -> None:
        from io import BytesIO
        from PIL import Image
        from autonomous.evaluator import _active_replan_horizon, compare_paired_reports
        from autonomous.stereo_sensors import build_roi_dual_observation, compute_roi_origin

        # 1. Protected seeds include Cohort 3 (9814201..9814224) and Unseen-48 (8100001..8100048)
        protected = resolve_protected_seeds(PROJECT_ROOT)
        self.assertTrue(set(PROSPECTIVE_COHORT3_SEEDS).issubset(protected))
        self.assertTrue(set(FRESH_UNSEEN_48_SEEDS).issubset(protected))
        for bad_seed in (9814201, 9814224, 8100001, 8100048, 7814201, 7914201, 8846101, 8900024, 821001):
            with self.assertRaises(ValueError):
                reject_overlapping_seeds([bad_seed], PROJECT_ROOT)

        # All v12 blocks live strictly in 9100001..9199999 with 0 overlap against protected or each other.
        v12_blocks = [
            range(V12_NOMINAL_SEED_START, V12_NOMINAL_SEED_START + 5000),
            range(V12_APPROACH_PERTURB_SEED_START, V12_APPROACH_PERTURB_SEED_START + 5000),
            range(V12_MISSED_BITE_SEED_START, V12_MISSED_BITE_SEED_START + 3000),
            range(V12_ONPOLICY_MINE_SEED_START, V12_ONPOLICY_MINE_SEED_START + 3000),
            range(V12_VALIDATION_SEED_START, V12_VALIDATION_SEED_START + 1000),
            range(V12_SMPO_SEED_START, V12_SMPO_SEED_START + 1000),
        ]
        seen_v12: set[int] = set()
        for blk in v12_blocks:
            s = set(blk)
            self.assertEqual(len(s & protected), 0)
            self.assertEqual(len(s & seen_v12), 0)
            self.assertTrue(min(s) >= 9100001 and max(s) <= 9199999)
            seen_v12.update(s)

        # 2. Non-privileged 3.5x FK-ROI cropping & zero-oracle payload test
        mat = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        tools_donor = {
            "psm1": {"eef_mm": [300.0, 220.0, 710.0], "tip_mm": [310.0, 230.0, 710.0], "euler_deg": [0.0, -30.0, 0.0], "jaw_deg": 4.0},
            "psm2": {"eef_mm": [270.0, 240.0, 710.0], "tip_mm": [280.0, 240.0, 710.0], "euler_deg": [0.0, 62.0, 0.0], "jaw_deg": 35.0},
        }
        orig_donor = compute_roi_origin(tools_donor, mat, view="front")
        # 0.65*310+0.35*280=299.5; -36 -> 263.5; -96 -> 167.5 -> 168. 233.5 - 10 - 72 = 151.5 -> 152
        self.assertEqual(orig_donor, [168, 152])
        orig_donor_side = compute_roi_origin(tools_donor, mat, view="side")
        self.assertEqual(orig_donor_side, [204, 162])

        tools_carry = {
            "psm1": {"eef_mm": [500.0, 350.0, 710.0], "tip_mm": [500.0, 350.0, 710.0], "euler_deg": [0.0, -30.0, 0.0], "jaw_deg": 35.0},
            "psm2": {"eef_mm": [200.0, 180.0, 710.0], "tip_mm": [200.0, 180.0, 710.0], "euler_deg": [0.0, 62.0, 0.0], "jaw_deg": 2.0},
        }
        orig_carry = compute_roi_origin(tools_carry, mat, view="front")
        # jaw1_deg > 18 -> psm2 tip (200-24-96=80, 180-6-72=102)
        self.assertEqual(orig_carry, [80, 102])

        buf = BytesIO()
        Image.new("RGB", (640, 480), color=(40, 80, 120)).save(buf, format="PNG")
        blank_png = buf.getvalue()
        raw_state = {"step": 22, "tools": tools_donor, "world_mm_to_pixel": mat}
        roi_pngs, dual_state = build_roi_dual_observation(blank_png, blank_png, raw_state, mat)
        self.assertEqual(len(roi_pngs), 2)
        for pbytes in roi_pngs:
            with Image.open(BytesIO(pbytes)) as im:
                self.assertEqual(im.size, (ROI_OUT_W, ROI_OUT_H))

        payload = build_observation_payload(dual_state)
        self.assertEqual(payload["task"], STEREO_HANDOFF_V3_TASK_ID)
        self.assertNotIn("step", payload)
        self.assertNotIn("remaining_steps", payload)
        self.assertEqual(payload["roi"]["crop_size_px"], [ROI_CROP_W, ROI_CROP_H])
        self.assertEqual(payload["roi"]["front_origin_px"], orig_donor)
        self.assertNotIn("ball_px", json.dumps(payload))
        self.assertNotIn("goal", json.dumps(payload))
        self.assertEqual(system_prompt_for_state(dual_state), STEREO_HANDOFF_V3_SYSTEM_PROMPT)
        self.assertNotIn("ball_px", STEREO_HANDOFF_V3_SYSTEM_PROMPT)

        # Verify 8-key v3 vision target round-trip (with donor_ready + bilateral_clamp_ready)
        v3_vision = {
            "bite_front_px": project_world_mm_to_roi_pixel([300.0, 230.0, 710.0], mat, orig_donor),
            "bite_side_px": [320, 240],
            "tip_front_px": [360, 210],
            "tip_side_px": [350, 200],
            "psm2_to_insert_tenth_mm": [45, -12, 8],
            "ideal_pitch2_deg": 72,
            "donor_ready": 1,
            "bilateral_clamp_ready": 0,
        }
        encoded = encode_assistant_target(v3_vision, [np.array([0, 0, 0, 0, -1.0, 0.45, -0.12, 0.08, 0.0, 1.0])] * 5)
        parsed, meta = parse_action_chunk(encoded)
        self.assertEqual(len(parsed), 5)
        self.assertEqual(meta["vision"], v3_vision)
        self.assertNotIn("ball_px", meta["vision"])
        self.assertNotIn("tip_to_ball_tenth_mm", meta["vision"])

        # 3. Windowed replanning exact schedule checks (window 11..24: w=1 -> 22 queries; w=2 -> 15 queries)
        for w_every, expected_steps in (
            (1, [1, 6, *range(11, 25), 25, 30, 35, 40, 45, 50]),
            (2, [1, 6, 11, 13, 15, 17, 19, 21, 23, 25, 30, 35, 40, 45, 50]),
        ):
            queried = []
            t = 1
            while t <= EPISODE_STEPS:
                queried.append(t)
                h = _active_replan_horizon(
                    t, replan_every=5, window_replan_every=w_every, window_replan_start=11, window_replan_end=24
                )
                self.assertGreaterEqual(h, 1)
                self.assertLessEqual(h, CHUNK_HORIZON)
                t += h
            self.assertEqual(t, EPISODE_STEPS + 1)
            self.assertEqual(queried, expected_steps)

        # 4. compare_paired_reports honors primary="surgeon_predicted_keep" from protocol or explicit arg
        def _fake_report(keeps, handoffs):
            attempts = []
            for idx, (k, h) in enumerate(zip(keeps, handoffs, strict=True)):
                attempts.append({
                    "group_seed": 7814201,
                    "seed": 7814201 + idx,
                    "initial_layout_sha256": f"{idx:064d}",
                    "status": "completed",
                    "physical_handoff": h,
                    "tip_to_dot_without_regrasp": False,
                    "surgeon_predicted_keep": k,
                    "joint_usable_grip_and_poke": False,
                    "v3_reward": 0.55 if k else 0.0,
                })
            return {
                "protocol": {"primary": "surgeon_predicted_keep", "secondary": "physical_handoff"},
                "attempts": attempts,
                "results": {
                    "attempts": len(attempts),
                    "malformed": 0,
                    "physical_handoff": sum(handoffs) / len(attempts),
                    "tip_to_dot_without_regrasp": 0.0,
                    "surgeon_predicted_keep": sum(keeps) / len(attempts),
                    "joint_usable_grip_and_poke": 0.0,
                    "mean_v3_reward": round(sum(a["v3_reward"] for a in attempts) / len(attempts), 4),
                },
            }

        comp = compare_paired_reports(
            _fake_report([False, False, False, False], [False, False, False, False]),
            _fake_report([True, True, False, True], [True, True, True, True]),
        )
        self.assertEqual(comp["metric"], "surgeon_predicted_keep")
        self.assertEqual(comp["secondary_metric"], "physical_handoff")
        self.assertEqual(comp["trained"]["surgeon_predicted_keep"], 0.75)
        self.assertEqual(comp["trained"]["physical_handoff"], 1.0)
        self.assertEqual(comp["points"][0]["keep_wins"], 3)
        self.assertEqual(comp["points"][0]["handoff_wins"], 4)
        self.assertEqual(comp["points"][0]["primary_wins"], 3)


class TestDatasetAndConfigs(unittest.TestCase):
    def test_v1_dataset_integrity_and_seed_isolation(self) -> None:
        ds_dir = PROJECT_ROOT / "competition_prep/autonomous_needle_data/v1"
        self.assertTrue((ds_dir / "manifest.json").is_file(), "v1 dataset manifest missing")
        manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["reserved_resets"], 0)
        self.assertGreaterEqual(manifest["sft"]["train"]["episodes"], 80)
        self.assertGreaterEqual(manifest["sft"]["train"]["rows"], 3000)
        self.assertGreaterEqual(manifest["smpo"]["train"]["pairs"], 120)
        self.assertGreaterEqual(manifest["mean_train_v3_reward"], 0.92)

        protected = resolve_protected_seeds(PROJECT_ROOT)
        all_used: set[int] = set(manifest["validation_seeds"])
        for group in manifest["train_seeds"].values():
            all_used.update(group)
        self.assertEqual(len(all_used & protected), 0, "Training/val seeds overlapped protected seeds!")
        self.assertEqual(
            len(set(manifest["validation_seeds"]) & set().union(*manifest["train_seeds"].values())),
            0,
            "Validation seeds overlapped training seeds!",
        )

        # Verify sampled JSONL rows and PNG files exist on disk
        for rel_split, is_smpo in (
            ("raw_sft/train", False),
            ("raw_sft/validation", False),
            ("raw_smpo/train", True),
            ("raw_smpo/validation", True),
        ):
            split_dir = ds_dir / rel_split
            lines = (split_dir / "data.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreater(len(lines), 0)
            sample = json.loads(lines[0])
            for img_rel in sample["images"]:
                self.assertTrue((split_dir / img_rel).is_file())
            if is_smpo:
                c_acts, _ = parse_action_chunk(sample["chosen"][0]["content"])
                r_acts, _ = parse_action_chunk(sample["rejected"][0]["content"])
                self.assertEqual(len(c_acts), CHUNK_HORIZON)
                self.assertEqual(len(r_acts), CHUNK_HORIZON)
                self.assertNotEqual(sample["chosen"][0]["content"], sample["rejected"][0]["content"])
            else:
                acts, meta = parse_action_chunk(sample["prompt"][2]["content"])
                self.assertGreaterEqual(len(acts), 1)
                self.assertIsNotNone(meta["vision"])

    def test_halo_repo_hygiene_and_yaml_keys(self) -> None:
        # Enforce AGENTS.md / CLAUDE.md rules: <10 MB per file, no stray .md files in autonomous/
        for f in AUTO_DIR.rglob("*"):
            if f.is_file():
                self.assertLess(f.stat().st_size, 10 * 1024 * 1024, f"File exceeds 10 MB: {f}")
                self.assertNotEqual(f.suffix.lower(), ".md", f"Unexpected markdown file in halo code dir: {f}")

        halo_cfg_dir = HALO_ROOT / "halo/configs"
        halo_fields = set()
        for py in halo_cfg_dir.glob("*.py"):
            halo_fields |= _ast_dataclass_fields(py)
        # Standard HF TrainingArguments / TRL SFTConfig / ModelConfig keys used in our YAMLs
        trl_hf_fields = {
            "model_name_or_path", "model_revision", "attn_implementation",
            "packing", "padding_free", "max_length",
            "use_peft", "lora_r", "lora_alpha", "lora_dropout", "lora_target_modules",
            "bf16", "gradient_checkpointing", "per_device_train_batch_size", "per_device_eval_batch_size",
            "gradient_accumulation_steps", "num_train_epochs", "learning_rate", "lr_scheduler_type",
            "warmup_steps", "eval_strategy", "eval_steps", "save_strategy", "save_total_limit",
            "save_only_model", "logging_steps", "logging_first_step", "report_to",
            "remove_unused_columns", "dataloader_num_workers", "seed", "output_dir",
        }
        allowed = halo_fields | trl_hf_fields
        for yml_name in ("sft_gemma4_vlm.yaml", "smpo_gemma4_vlm.yaml"):
            yml_path = AUTO_DIR / "configs" / yml_name
            keys = {
                line.split(":", 1)[0].strip()
                for line in yml_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            }
            unknown = keys - allowed
            self.assertEqual(unknown, set(), f"Unknown YAML keys in {yml_name}: {unknown}")


class TestCounterfactualVisualProbe(unittest.TestCase):
    def test_probe_positive_blind_and_malformed_fixtures(self) -> None:
        from autonomous.evaluator import score_counterfactual_probe_with_query_fn

        packet = PROJECT_ROOT / "competition_prep/needle_transfer/encoder_control/target-pairs-linux"
        protocol = json.loads((packet / "protocol.json").read_bytes())
        by_png_sha: dict[str, int] = {}
        for case in protocol["cases"]:
            if case["usable"]:
                for side in case["sides"]:
                    by_png_sha[side["png_sha256"]] = int(side["direction"])

        def oracle_query(png_bytes: bytes, obs_text: str) -> dict:
            direction = by_png_sha[sha256(png_bytes).hexdigest()]
            dy_tick = 500 * direction
            vision = {
                "needle_tip_px": [320, 240],
                "bite_px": [300, 230],
                "ball_px": [320 + 20 * direction, 210],
                "tip_to_ball_tenth_mm": [80, 50 * direction, 0],
            }
            act = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, dy_tick / 1000.0, 0.0, 0.0, -1.0])
            return {"complete": True, "text": encode_assistant_target(vision, [act]), "token_count": 48}

        pos_rep = score_counterfactual_probe_with_query_fn(packet, oracle_query)
        self.assertEqual(pos_rep["eligible"], 6)
        self.assertEqual(pos_rep["malformed"], 0)
        self.assertEqual(pos_rep["pairs_both_directions"], 6)
        self.assertEqual(pos_rep["pairs_both_directions_with_jaws"], 6)
        self.assertEqual(pos_rep["pairs_vision_shift_detected"], 6)

        def blind_constant_query(png_bytes: bytes, obs_text: str) -> dict:
            vision = {"needle_tip_px": [0, 0], "bite_px": [0, 0], "ball_px": [0, 0], "tip_to_ball_tenth_mm": [0, 50, 0]}
            act = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, -1.0])
            return {"complete": True, "text": encode_assistant_target(vision, [act]), "token_count": 48}

        blind_rep = score_counterfactual_probe_with_query_fn(packet, blind_constant_query)
        self.assertEqual(blind_rep["pairs_both_directions"], 0)
        self.assertEqual(blind_rep["pairs_vision_shift_detected"], 0)

        mal_rep = score_counterfactual_probe_with_query_fn(
            packet, lambda png, txt: {"complete": True, "text": "not-json", "token_count": 3}
        )
        self.assertEqual(mal_rep["malformed"], 12)
        self.assertEqual(mal_rep["pairs_both_directions"], 0)


@unittest.skipUnless(_has_module("transformers") and _has_module("torch"), "Requires transformers + torch")
class TestGemma4TemplateAlignment(unittest.TestCase):
    def test_exact_train_serve_token_prefix_and_mask_boundary(self) -> None:
        from io import BytesIO
        import os
        import shutil
        from tempfile import TemporaryDirectory
        from PIL import Image
        from transformers import AutoProcessor
        import judge as base_judge
        from autonomous.evaluator import build_vlm_inputs

        os.environ["HF_HUB_OFFLINE"] = "1"
        with TemporaryDirectory() as tmp:
            model_dir = None
            try:
                model_dir = base_judge.resolve_model("base")
            except Exception:
                tok_dir = PROJECT_ROOT / "gpu_prep_s960/handoff/template_preflight/tokenizer"
                proc_matches = list(
                    (PROJECT_ROOT / "competition_prep/submission").rglob("processor_config.json")
                )
                if tok_dir.is_dir() and proc_matches:
                    staged = Path(tmp) / "gemma4_proc"
                    shutil.copytree(tok_dir, staged)
                    shutil.copyfile(proc_matches[0], staged / "processor_config.json")
                    model_dir = staged
            if model_dir is None:
                self.skipTest("Base Gemma processor snapshot not mounted in this environment")

            stock_proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
            aligned_proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
            template_str = (AUTO_DIR / "gemma4-vlm-nothink.jinja").read_text(encoding="utf-8")
            aligned_proc.chat_template = template_str
            aligned_proc.tokenizer.chat_template = template_str

            ds_dir = PROJECT_ROOT / "competition_prep/autonomous_needle_data/v1/raw_sft/train"
            row = json.loads((ds_dir / "data.jsonl").read_text(encoding="utf-8").splitlines()[0])
            png_bytes = (ds_dir / row["images"][0]).read_bytes()
            obs_text = row["prompt"][1]["content"]
            assistant_text = row["prompt"][2]["content"]

            # 1. Serving batch with aligned template vs stock Gemma 4 Hub template
            serve_aligned = build_vlm_inputs(aligned_proc, png_bytes, obs_text)
            serve_stock = build_vlm_inputs(stock_proc, png_bytes, obs_text)
            self.assertEqual(
                serve_aligned["input_ids"][0].tolist(),
                serve_stock["input_ids"][0].tolist(),
                "Aligned template altered stock Gemma 4 generation prompt!",
            )

            # 2. Training row rendered the exact way Halo's VLMDataCollator renders [system, user(image+text), assistant]
            with Image.open(BytesIO(png_bytes)) as im:
                rgb = im.convert("RGB")
            train_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": obs_text}]},
                {"role": "assistant", "content": assistant_text},
            ]
            rendered_full = aligned_proc.apply_chat_template(train_msgs, tokenize=False, add_generation_prompt=False)
            self.assertEqual(rendered_full.count(ASSISTANT_TURN_PREFIX), 1)
            train_batch = aligned_proc(
                text=[rendered_full], images=[[rgb]], add_special_tokens=False, return_tensors="pt"
            )
            train_ids = train_batch["input_ids"][0].tolist()
            serve_ids = serve_aligned["input_ids"][0].tolist()

            # Prefix before JSON completion must match serving prompt token-for-token!
            self.assertEqual(train_ids[: len(serve_ids)], serve_ids)
            self.assertLess(len(train_ids), 4096)
            self.assertLess(len(serve_ids), 3456)  # Fits SMPO max_prompt_length=3456!
            completion_decoded = aligned_proc.tokenizer.decode(train_ids[len(serve_ids) :], skip_special_tokens=False)
            self.assertTrue(completion_decoded.startswith('{"vision":'))
            self.assertTrue(completion_decoded.endswith("<turn|>\n"))


@unittest.skipUnless(_has_module("pybullet"), "Requires Linux PyBullet simulator")
class TestClosedLoopSimulatorReplay(unittest.TestCase):
    def test_receding_horizon_replay_5step_and_1step(self) -> None:
        import judge as base_judge
        from autonomous.evaluator import run_autonomous_episode

        surrol = PROJECT_ROOT.parent / "surgical_needle_regrasp/upstream"
        ds_jsonl = PROJECT_ROOT / "competition_prep/autonomous_needle_data/v1/raw_sft/train/data.jsonl"
        by_step: dict[int, str] = {}
        target_seed = None
        for line in ds_jsonl.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["mode"] == "nominal":
                if target_seed is None:
                    target_seed = int(rec["seed"])
                if int(rec["seed"]) == target_seed:
                    by_step[int(rec["step"])] = rec["prompt"][2]["content"]
            elif target_seed is not None:
                break
        self.assertEqual(len(by_step), 50)

        def recorded_policy(png_bytes: bytes, obs_text: str) -> dict:
            step = int(json.loads(obs_text)["step"])
            return {"complete": True, "text": by_step[step], "token_count": 156}

        with base_judge.simulator(surrol):
            out5 = run_autonomous_episode(target_seed, recorded_policy, replan_every=5)
            self.assertEqual(out5["status"], "completed")
            self.assertEqual(out5["vlm_queries"], 10)
            self.assertTrue(out5["physical_handoff"])
            self.assertTrue(out5["tip_to_dot_without_regrasp"])
            self.assertTrue(out5["surgeon_predicted_keep"])
            self.assertTrue(out5["joint_usable_grip_and_poke"])
            self.assertGreater(out5["v3_reward"], 0.90)

            out1 = run_autonomous_episode(target_seed, recorded_policy, replan_every=1)
            self.assertEqual(out1["vlm_queries"], 50)
            self.assertTrue(out1["physical_handoff"])
            self.assertTrue(out1["tip_to_dot_without_regrasp"])
            self.assertEqual(out5["v3_reward"], out1["v3_reward"])


if __name__ == "__main__":
    unittest.main()
