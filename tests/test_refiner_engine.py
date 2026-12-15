"""Comprehensive unit & integration test suite for T2I Self-Improving Refinement Studio (v2.0.0)."""

from __future__ import annotations

import asyncio
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from refiner_studio.app import create_app
from refiner_studio.catalog import (
    export_learned_to_my_lora_notes,
    load_lora_catalog_editor,
    normalize_comfy_path,
    parse_my_loras_markdown,
    parse_strength_spec,
    save_lora_catalog_edits,
)
from refiner_studio.comfy_client import (
    append_timeline_entry,
    create_campaign_run_dir,
    promote_iteration_to_winner,
    read_png_provenance,
    restamp_existing_png,
    save_iteration_artifacts,
)
from refiner_studio.config import (
    DEFAULT_PLANNER_GGUF,
    DEFAULT_SOURCE_WORKFLOW,
    DEFAULT_VLM_GGUF,
    DEFAULT_VLM_MMPROJ,
    TAG_TAXONOMY,
    validate_profile_dependencies,
)
from refiner_studio.db import RefinerDB
from refiner_studio.vram_orchestrator import VRAMOrchestrator, _extract_model_family, find_mmproj_for_model, scan_local_gguf_models
from refiner_studio.vlm_client import VLMClient, _sanitize_user_content
from refiner_studio.math_engine import (
    apply_vlm_calibrator,
    compute_critic_eval_loss,
    compute_effective_utility,
    compute_inner_lr,
    compute_lora_posteriors,
    compute_soft_veto_utility,
    compute_ucb_and_synergy_matrix,
    decide_seed_and_step_policy,
    fit_vlm_calibrator,
    recommend_calibrated_hyperparams,
    retrieve_exemplars_and_fixes,
)
from refiner_studio.workflow_patcher import (
    DISCONNECTED_LATENT_NODES,
    NODE_KSAMPLER,
    NODE_LORA_ACTION,
    NODE_LORA_SLIDERS,
    NODE_LORA_STYLE,
    UI_COMPARER_NODES,
    load_or_import_base_workflow,
    patch_and_validate_workflow,
    strip_ui_only_nodes,
)


def _make_comfy_png_bytes(width: int = 64, height: int = 64) -> bytes:
    img = Image.new("RGB", (width, height), color=(42, 84, 126))
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps({"2": {"class_type": "KSampler", "inputs": {"cfg": 1.0}}}))
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


class TestRefinerEngine(unittest.TestCase):
    # ------------------------------------------------------------------
    # Eq 1
    # ------------------------------------------------------------------
    def test_eq1_softmin_veto_and_nan_guard(self) -> None:
        # Critical axes at/above floor -> veto == 1.0 exactly
        res_pass = compute_soft_veto_utility(
            {"comp": 0.90, "pose": 0.90, "act": 0.92, "tech": 0.88, "style": 0.90}
        )
        self.assertTrue(res_pass.valid_rubric)
        self.assertAlmostEqual(res_pass.veto_multiplier, 1.0, places=5)
        self.assertAlmostEqual(res_pass.base_weighted_sum, 0.9014, places=4)
        self.assertAlmostEqual(res_pass.u_vlm, 0.9014, places=4)

        # Broken pose despite glowing style -> smoothly vetoed below 0.60
        res_broken = compute_soft_veto_utility(
            {"comp": 0.95, "pose": 0.50, "act": 0.95, "tech": 0.95, "style": 0.95}
        )
        self.assertTrue(res_broken.valid_rubric)
        self.assertAlmostEqual(res_broken.veto_multiplier, 0.6742, places=3)
        self.assertAlmostEqual(res_broken.u_vlm, 0.5586, places=3)

        # Missing / NaN / out-of-range fail-closed guard
        for bad in (
            None,
            {"comp": 0.9, "pose": float("nan"), "act": 0.9, "tech": 0.9, "style": 0.9},
            {"comp": 1.2, "pose": 0.8, "act": 0.8, "tech": 0.8, "style": 0.8},
            {"comp": 0.8, "pose": 0.8},
        ):
            r = compute_soft_veto_utility(bad)
            self.assertFalse(r.valid_rubric)
            self.assertEqual(r.u_vlm, 0.0)
            self.assertEqual(r.veto_multiplier, 0.0)

        # Unnormalized weights auto-normalize
        res_unnorm = compute_soft_veto_utility([0.8, 0.8, 0.8, 0.8, 0.8], a=[1, 2, 2, 1, 4])
        self.assertAlmostEqual(sum(res_unnorm.weights_norm), 1.0, places=6)
        self.assertAlmostEqual(res_unnorm.base_weighted_sum, 0.8, places=5)

    # ------------------------------------------------------------------
    # Eq 2
    # ------------------------------------------------------------------
    def test_eq2_pava_fusion_defect_cap_and_metrics(self) -> None:
        # Unrated uses g_cal directly with full 0.12 defect cap
        all_7_defects = [
            "ugly-face", "extra-limbs", "missing-fingers", "missing-limbs",
            "wrong-action", "overcooked-lora", "plastic-skin",
        ]
        unrated = compute_effective_utility(0.80, human_rating=None, tags=all_7_defects)
        self.assertAlmostEqual(unrated.defect_penalty, 0.12, places=5)
        self.assertAlmostEqual(unrated.effective_q, 0.68, places=5)

        # Human-rated halves defect cap (0.06) to avoid double counting
        rated = compute_effective_utility(0.72, human_rating=5, tags=["missing-fingers", "plastic-skin"], cal_model={"kind": "affine", "a_cal": -0.04, "b_cal": 1.0})
        self.assertAlmostEqual(rated.defect_penalty, 0.0225, places=4)
        self.assertAlmostEqual(rated.effective_q, 0.4808, places=3)

        rated_capped = compute_effective_utility(0.80, human_rating=5, tags=all_7_defects)
        self.assertAlmostEqual(rated_capped.defect_penalty, 0.06, places=5)

        # PAVA isotonic calibrator (>= 20 points) is strictly non-decreasing
        rng = np.random.default_rng(7)
        us = np.linspace(0.2, 0.95, 25)
        ys = np.clip(us ** 1.3 + rng.normal(0, 0.04, size=25), 0.0, 1.0)
        cal = fit_vlm_calibrator(us, ys)
        self.assertEqual(cal["kind"], "pava_isotonic")
        preds = [apply_vlm_calibrator(x, cal) for x in np.linspace(0.1, 0.99, 20)]
        for i in range(len(preds) - 1):
            self.assertLessEqual(preds[i], preds[i + 1] + 1e-9)

        # Eval loss returns None when no rated rows exist
        empty_metrics = compute_critic_eval_loss([{"vlm_utility": 0.8, "human_rating": None, "valid_rubric": True}])
        self.assertEqual(empty_metrics.n_rated, 0)
        self.assertIsNone(empty_metrics.eval_loss_mse)

        # Rated rows compute MSE, Spearman, Kendall
        recs = [
            {"vlm_utility": float(us[i]), "human_rating": int(round(1 + 9 * ys[i])), "effective_q": float(ys[i]), "lineage_id": f"L{i % 5}", "valid_rubric": True}
            for i in range(25)
        ]
        m = compute_critic_eval_loss(recs, cal_model=cal)
        self.assertEqual(m.n_rated, 25)
        self.assertIsNotNone(m.eval_loss_mse)
        self.assertGreater(m.spearman_rho, 0.7)
        self.assertGreater(m.kendall_tau, 0.5)

    # ------------------------------------------------------------------
    # Eq 3
    # ------------------------------------------------------------------
    def test_eq3_slsqp_qp_youden_and_ci_gates(self) -> None:
        # < 8 rated -> insufficient_data fallback
        small = recommend_calibrated_hyperparams([
            {"rubric": [0.9, 0.9, 0.9, 0.9, 0.9], "human_rating": 10, "lineage_id": "L1"}
            for _ in range(5)
        ])
        self.assertEqual(small.status, "insufficient_data")

        # Single-class (all h>=9) -> single_class fallback
        single = recommend_calibrated_hyperparams([
            {"rubric": [0.9, 0.9, 0.9, 0.9, 0.9], "human_rating": 9, "lineage_id": f"L{i}"}
            for i in range(10)
        ])
        self.assertEqual(single.status, "single_class")

        # 12 rated with both classes -> low_confidence_preview
        rng = np.random.default_rng(123)
        preview_recs = []
        for i in range(12):
            hi = i >= 6
            r = np.clip(rng.normal(0.90 if hi else 0.62, 0.05, size=5), 0.1, 0.99)
            preview_recs.append({"rubric": r.tolist(), "human_rating": 9 if hi else 4, "lineage_id": f"L{i % 4}"})
        prev_res = recommend_calibrated_hyperparams(preview_recs, bootstrap_resamples=40)
        self.assertEqual(prev_res.status, "low_confidence_preview")

        # Full dataset (32 rated across 8 lineages, strong signal on 'act', includes borderline h=8)
        true_w = np.array([0.05, 0.15, 0.62, 0.13, 0.05])
        full_recs = []
        for i in range(36):
            r = np.clip(rng.uniform(0.72, 0.99, size=5), 0.0, 1.0)
            score = float(r @ true_w) + float(rng.normal(0, 0.015))
            if i % 9 == 0:
                h = 8  # borderline repair tier excluded from Youden
            elif score >= 0.88:
                h = 10
            elif score >= 0.85:
                h = 9
            elif score <= 0.78:
                h = 4
            else:
                h = 6
            full_recs.append({"rubric": r.tolist(), "human_rating": h, "lineage_id": f"L{i % 8}"})

        full_res = recommend_calibrated_hyperparams(full_recs, bootstrap_resamples=80)
        self.assertEqual(full_res.explanation["excluded_borderline_h8_count"], 4)
        self.assertAlmostEqual(sum(full_res.a_hat.values()), 1.0, places=3)
        self.assertGreater(full_res.a_hat["act"], 0.30)  # Learned dominant act axis
        self.assertGreaterEqual(full_res.tau_stop_hat, 0.75)
        self.assertLessEqual(full_res.tau_stop_hat, 0.95)
        self.assertIsNotNone(full_res.ci_max_halfwidth)

    # ------------------------------------------------------------------
    # Eq 4
    # ------------------------------------------------------------------
    def test_eq4_lexicographic_anchor_hysteresis_and_oracle(self) -> None:
        # Lexicographic anchor prefers gate-passing iter even if unlocked iter had slightly higher raw Q
        lin = [
            {"id": 1, "iter_index": 1, "seed": 111, "seed_locked": False, "effective_q": 0.76, "exec_effective_q": 0.76, "vlm_utility": 0.76, "valid_rubric": True, "rubric": {"comp": 0.60, "pose": 0.60, "act": 0.95, "tech": 0.95, "style": 0.95}, "loras": {}, "sections": {}},
            {"id": 2, "iter_index": 2, "seed": 222, "seed_locked": False, "effective_q": 0.74, "exec_effective_q": 0.74, "vlm_utility": 0.74, "valid_rubric": True, "rubric": {"comp": 0.75, "pose": 0.76, "act": 0.72, "tech": 0.74, "style": 0.74}, "loras": {}, "sections": {}},
        ]
        dec = decide_seed_and_step_policy(lin, max_waves=6)
        self.assertEqual(dec.action, "lock_hill_climb")
        self.assertEqual(dec.anchor_iter_id, 2)
        self.assertEqual(dec.target_seed, 222)

        # keep-seed-refine tag overrides weak geometry
        lin_override = [
            {"id": 10, "iter_index": 1, "seed": 555, "seed_locked": False, "effective_q": 0.55, "vlm_utility": 0.55, "valid_rubric": True, "rubric": {"comp": 0.50, "pose": 0.50, "act": 0.60, "tech": 0.60, "style": 0.60}, "tags": ["keep-seed-refine"], "loras": {}, "sections": {}}
        ]
        dec_ov = decide_seed_and_step_policy(lin_override, max_waves=6)
        self.assertEqual(dec_ov.action, "lock_human_override")
        self.assertEqual(dec_ov.lock_reason, "explicit_override")
        self.assertTrue(dec_ov.seed_locked)

        # Hysteresis: locked frame at pose=0.68 (> 0.70 - 0.04 = 0.66) stays locked!
        lin_hyst = [
            {"id": 20, "iter_index": 1, "seed": 777, "seed_locked": True, "effective_q": 0.76, "vlm_utility": 0.76, "valid_rubric": True, "rubric": {"comp": 0.72, "pose": 0.74, "act": 0.78, "tech": 0.76, "style": 0.75}, "loras": {}, "sections": {}},
            {"id": 21, "iter_index": 2, "seed": 777, "seed_locked": True, "effective_q": 0.75, "vlm_utility": 0.75, "valid_rubric": True, "rubric": {"comp": 0.66, "pose": 0.68, "act": 0.78, "tech": 0.76, "style": 0.75}, "loras": {}, "sections": {}},
        ]
        dec_hyst = decide_seed_and_step_policy(lin_hyst, max_waves=6)
        self.assertTrue(dec_hyst.seed_locked)

        # Persistent r_tech < 0.55 for 2 consecutive locked steps unlocks hands failure
        lin_tech = [
            {"id": 30, "iter_index": 1, "seed": 888, "seed_locked": True, "effective_q": 0.72, "vlm_utility": 0.72, "valid_rubric": True, "rubric": {"comp": 0.80, "pose": 0.80, "act": 0.80, "tech": 0.45, "style": 0.80}, "loras": {}, "sections": {}},
            {"id": 31, "iter_index": 2, "seed": 888, "seed_locked": True, "effective_q": 0.71, "vlm_utility": 0.71, "valid_rubric": True, "rubric": {"comp": 0.80, "pose": 0.80, "act": 0.80, "tech": 0.48, "style": 0.80}, "loras": {}, "sections": {}},
        ]
        dec_tech = decide_seed_and_step_policy(lin_tech, max_waves=6)
        self.assertEqual(dec_tech.action, "reroll_geometry_fail")
        self.assertFalse(dec_tech.seed_locked)

        # Inner LR worked example at Q=0.90, k_fail=0 -> ~0.177
        self.assertAlmostEqual(compute_inner_lr(0.90, k_fail=0), 0.1768, places=3)

        # parse_strength_spec checks
        sp_slider = parse_strength_spec("-4 to 6", category="sliders")
        self.assertEqual((sp_slider["w_min"], sp_slider["w_max"], sp_slider["span"]), (-4.0, 6.0, 10.0))
        sp_non = parse_strength_spec("0.7–1.0", category="general")
        self.assertAlmostEqual(sp_non["prior_w"], 0.85, places=3)
        sp_gt = parse_strength_spec(">2", category="general")
        self.assertEqual((sp_gt["w_min"], sp_gt["w_max"]), (1.0, 3.0))

        # 200-lineage noisy-oracle simulation: flip-flop < 5%, spurious rollback < 10%
        rng = np.random.default_rng(2026)
        sigma = 0.025
        flip_flops = 0
        spurious_rbs = 0
        total_steps = 0
        for l_idx in range(200):
            # Constant true quality with pure observation noise
            true_r = np.array([0.74, 0.75, 0.78, 0.78, 0.80])
            true_u = compute_soft_veto_utility(true_r).u_vlm
            lin_sim: list[dict] = []
            prev_lock = True
            for step in range(1, 5):
                obs_r = np.clip(true_r + rng.normal(0, 0.015, size=5), 0.0, 1.0)
                obs_u = float(np.clip(true_u + rng.normal(0, sigma), 0.0, 1.0))
                lin_sim.append({
                    "id": l_idx * 10 + step,
                    "iter_index": step,
                    "seed": 1000 + l_idx,
                    "seed_locked": prev_lock,
                    "effective_q": obs_u,
                    "exec_effective_q": obs_u,
                    "vlm_utility": obs_u,
                    "valid_rubric": True,
                    "rubric": {ax: float(obs_r[i]) for i, ax in enumerate(("comp", "pose", "act", "tech", "style"))},
                    "loras": {"Krea/a.safetensors": 0.8},
                    "sections": {},
                })
                d = decide_seed_and_step_policy(lin_sim, sigma_u=sigma, max_waves=6)
                if step >= 2:
                    total_steps += 1
                    if d.seed_locked != prev_lock:
                        flip_flops += 1
                    if d.action == "rollback_and_lock":
                        spurious_rbs += 1
                prev_lock = d.seed_locked
        self.assertLess(flip_flops / total_steps, 0.05)
        self.assertLess(spurious_rbs / total_steps, 0.10)

    # ------------------------------------------------------------------
    # Eq 5
    # ------------------------------------------------------------------
    def test_eq5_fts5_nomic_rrf_mmr_and_fallbacks(self) -> None:
        v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.99, 0.1, 0.0, 0.0], dtype=np.float32)
        v3 = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
        v4 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

        pool = [
            {"id": 1, "brief": "pirate deck", "prompt_text": "deck squat", "checkpoint": "ckptA", "loras": {"a": 0.8}, "width": 1536, "height": 1024, "sampler": "euler", "seed": 99, "effective_q": 0.93, "tags": [], "embedding_blob": v1.tobytes(), "embedding_model": "nomic", "sections": {"pose": "v1"}},
            {"id": 2, "brief": "pirate deck", "prompt_text": "deck squat clone", "checkpoint": "ckptA", "loras": {"a": 0.8}, "width": 1536, "height": 1024, "sampler": "euler", "seed": 100, "effective_q": 0.92, "tags": [], "embedding_blob": v2.tobytes(), "embedding_model": "nomic", "sections": {"pose": "v1"}},
            {"id": 3, "brief": "pirate deck", "prompt_text": "deck squat diverse", "checkpoint": "ckptA", "loras": {"a": 0.7}, "width": 1536, "height": 1024, "sampler": "euler", "seed": 101, "effective_q": 0.90, "tags": [], "embedding_blob": v3.tobytes(), "embedding_model": "nomic", "sections": {"pose": "v2"}},
            {"id": 4, "brief": "pirate deck", "prompt_text": "explore mid", "checkpoint": "ckptA", "loras": {"b": 0.6}, "width": 1536, "height": 1024, "sampler": "euler", "seed": 102, "effective_q": 0.74, "tags": [], "embedding_blob": v4.tobytes(), "embedding_model": "nomic", "sections": {"pose": "v3"}},
            # Locked-seed bad frame (same seed=99 as id=1!)
            {"id": 5, "brief": "pirate deck", "prompt_text": "deck squat", "checkpoint": "ckptA", "loras": {"a": 1.3}, "width": 1536, "height": 1024, "sampler": "euler", "seed": 99, "effective_q": 0.28, "tags": ["overcooked-lora"], "embedding_blob": v1.tobytes(), "embedding_model": "nomic", "sections": {"pose": "v1"}},
        ]
        bundle = retrieve_exemplars_and_fixes(
            query_lex_ranks={1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
            query_vec=v1,
            pool=pool,
            target_checkpoint="ckptA",
            target_loras=["a"],
            embedding_model="nomic",
        )
        self.assertEqual(len(bundle.positive_exemplars), 2)
        self.assertIsNotNone(bundle.explore_exemplar)
        self.assertEqual(bundle.explore_exemplar["id"], 4)
        self.assertIsNotNone(bundle.contrastive_fix_pair)
        self.assertEqual(bundle.contrastive_fix_pair["bad_id"], 5)
        self.assertEqual(bundle.contrastive_fix_pair["good_id"], 1)
        self.assertIsNotNone(bundle.anti_pattern)
        self.assertEqual(bundle.anti_pattern["id"], 5)

        # Fallback when vectors unavailable
        no_vec = retrieve_exemplars_and_fixes({1: 1}, None, pool, target_checkpoint="ckptA")
        self.assertEqual(no_vec.explanation["eff_w_lex"], 1.0)
        self.assertEqual(no_vec.explanation["eff_w_sem"], 0.0)

        # Cold-start empty
        empty = retrieve_exemplars_and_fixes({}, None, [])
        self.assertEqual(empty.fallback_mode, "cold_start_empty")

    # ------------------------------------------------------------------
    # Eq 6
    # ------------------------------------------------------------------
    def test_eq6_normalized_kappa_recursive_eq_and_burn_guard(self) -> None:
        specs = {"Krea/test.safetensors": {"prior_w": 0.85, "w_min": 0.0, "w_max": 1.5, "span": 1.5}}
        # Single solo perfect frame Q=1.0 at w=0.65 -> (2.5*0.85 + 1.0*0.65)/3.5 = 0.7929, K_conf=0.2857, K_outer=0.7143
        recs1 = [{"id": 1, "created_at": "2026-12-13T00:00:01Z", "brief_domain": "general", "effective_q": 1.0, "loras": {"Krea/test.safetensors": 0.65}}]
        p1 = compute_lora_posteriors(recs1, specs, kappa=2.5)["Krea/test.safetensors"]
        self.assertAlmostEqual(p1.learned_w, 0.7929, places=3)
        self.assertAlmostEqual(p1.k_conf, 0.2857, places=3)
        self.assertAlmostEqual(p1.k_outer, 0.7143, places=3)

        # Order independence of learned_w, k_conf, k_outer
        recs_multi = [
            {"id": 1, "created_at": "2026-12-13T00:00:01Z", "brief_domain": "general", "effective_q": 0.95, "loras": {"Krea/test.safetensors": 0.70}},
            {"id": 2, "created_at": "2026-12-13T00:00:02Z", "brief_domain": "general", "effective_q": 0.88, "loras": {"Krea/test.safetensors": 0.80, "Krea/other.safetensors": 0.6}},
            {"id": 3, "created_at": "2026-12-13T00:00:03Z", "brief_domain": "general", "effective_q": 0.92, "loras": {"Krea/test.safetensors": 0.72}},
        ]
        pa = compute_lora_posteriors(recs_multi, specs, kappa=2.5)["Krea/test.safetensors"]
        pb = compute_lora_posteriors(list(reversed(recs_multi)), specs, kappa=2.5)["Krea/test.safetensors"]
        self.assertAlmostEqual(pa.learned_w, pb.learned_w, places=10)
        self.assertAlmostEqual(pa.k_conf, pb.k_conf, places=10)
        self.assertAlmostEqual(pa.k_outer, pb.k_outer, places=10)

        # Concave burn guard clamps peak when high weights drop Q sharply
        burn_recs = [
            {"id": i + 1, "created_at": f"2026-12-13T00:00:{i:02d}Z", "brief_domain": "general", "effective_q": q, "loras": {"Krea/test.safetensors": w}}
            for i, (w, q) in enumerate([
                (0.2, 0.55), (0.5, 0.85), (0.7, 0.95), (0.8, 0.92), (1.1, 0.55), (1.3, 0.30), (1.4, 0.20)
            ])
        ]
        p_burn = compute_lora_posteriors(burn_recs, specs, kappa=2.5, burn_min_n=6)["Krea/test.safetensors"]
        self.assertIsNotNone(p_burn.burn_peak_w)
        self.assertLessEqual(p_burn.learned_w, p_burn.burn_peak_w + 1e-4)

    # ------------------------------------------------------------------
    # Eq 7
    # ------------------------------------------------------------------
    def test_eq7_ucb_disjoint_psi_and_missing_pairs(self) -> None:
        cands = [
            {"lora_path": "Krea/a.safetensors", "category": "general"},
            {"lora_path": "Krea/b.safetensors", "category": "general"},
            {"lora_path": "Krea/sys.safetensors", "category": "system"},
        ]
        records = []
        idx = 1
        # A alone: high Q; B alone: high Q; Neither: medium; A+B together (6 runs): bad Q -> confirmed clash!
        for _ in range(6):
            records.append({"id": idx, "iter_index": 1, "checkpoint": "ckptA", "brief_domain": "general", "q_raw": 0.90, "effective_q": 0.90, "tags": [], "loras": {"Krea/a.safetensors": 0.8}}); idx += 1
            records.append({"id": idx, "iter_index": 1, "checkpoint": "ckptA", "brief_domain": "general", "q_raw": 0.88, "effective_q": 0.88, "tags": [], "loras": {"Krea/b.safetensors": 0.8}}); idx += 1
            records.append({"id": idx, "iter_index": 1, "checkpoint": "ckptA", "brief_domain": "general", "q_raw": 0.75, "effective_q": 0.75, "tags": [], "loras": {}}); idx += 1
            records.append({"id": idx, "iter_index": 1, "checkpoint": "ckptA", "brief_domain": "general", "q_raw": 0.42, "effective_q": 0.42, "tags": ["overcooked-lora"], "loras": {"Krea/a.safetensors": 0.8, "Krea/b.safetensors": 0.8}}); idx += 1

        ucb_rows, pair_rows = compute_ucb_and_synergy_matrix(records, cands, checkpoint="ckptA", brief_domain="general")
        # 'system' excluded from UCB
        self.assertNotIn("Krea/sys.safetensors", [u["lora_path"] for u in ucb_rows])
        # Confirmed clash detected
        ab = [p for p in pair_rows if {p["lora_a"], p["lora_b"]} == {"Krea/a.safetensors", "Krea/b.safetensors"}][0]
        self.assertEqual(ab["clash_status"], "confirmed_clash")
        self.assertLess(ab["psi_shrunk"], -0.12)

    # ------------------------------------------------------------------
    # Workflow Patcher & Catalog Guardrails
    # ------------------------------------------------------------------
    def test_workflow_patcher_and_catalog_guardrails(self) -> None:
        if DEFAULT_SOURCE_WORKFLOW.is_file():
            raw = json.loads(DEFAULT_SOURCE_WORKFLOW.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(raw), 12)
            stripped = strip_ui_only_nodes(raw)
        else:
            stripped = load_or_import_base_workflow()

        for nid in DISCONNECTED_LATENT_NODES:
            self.assertNotIn(nid, stripped)
        for nid in UI_COMPARER_NODES:
            self.assertNotIn(nid, stripped)

        mock_catalog = {
            "checkpoints": ["Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"],
            "samplers": ["euler", "er_sde"],
            "schedulers": ["simple", "beta", "beta57"],
            "all_live_loras": [
                "Krea/insta_group/TheLook-Krea2Turbo.safetensors",
                "Krea/sliders/detail_slider_krea2_loraholic.safetensors",
                "Krea/anal_helper_krea2_loraholic.safetensors",
            ],
            "loras": [
                {"lora_path": "Krea/insta_group/TheLook-Krea2Turbo.safetensors", "category": "insta_group", "w_min": 0.0, "w_max": 1.2, "prior_w": 1.0},
                {"lora_path": "Krea/sliders/detail_slider_krea2_loraholic.safetensors", "category": "sliders", "w_min": -4.0, "w_max": 4.0, "prior_w": 0.0},
                {"lora_path": "Krea/anal_helper_krea2_loraholic.safetensors", "category": "general", "w_min": 0.0, "w_max": 1.2, "prior_w": 0.8},
            ],
        }
        patched, eff, warns = patch_and_validate_workflow(
            stripped,
            {
                "prompt_text": "== subject ==\nTest subject",
                "cfg": 4.5,  # must be locked to 1.0
                "steps": 40,  # must be clamped to 14
                "width": 1500,
                "height": 1000,  # snaps to preset 1536x1024
                "loras": {
                    r"Krea\TheLook-Krea2Turbo.safetensors": 0.9,  # backslash + missing subfolder!
                    r"Krea\sliders\detail_slider_krea2_loraholic.safetensors": 2.5,
                    r"Krea\anal_helper_krea2_loraholic.safetensors": 0.6,
                },
            },
            catalog=mock_catalog,
        )
        self.assertEqual(eff["cfg"], 1.0)
        self.assertEqual(eff["steps"], 14)
        self.assertEqual((eff["width"], eff["height"]), (1536, 1024))
        self.assertIn("Krea/insta_group/TheLook-Krea2Turbo.safetensors", eff["loras"])
        self.assertEqual(patched[NODE_KSAMPLER]["inputs"]["cfg"], 1.0)
        self.assertEqual(patched[NODE_LORA_SLIDERS]["inputs"]["lora_1"]["lora"], "Krea/sliders/detail_slider_krea2_loraholic.safetensors")
        self.assertEqual(patched[NODE_LORA_ACTION]["inputs"]["lora_1"]["lora"], "Krea/anal_helper_krea2_loraholic.safetensors")
        self.assertEqual(patched[NODE_LORA_STYLE]["inputs"]["lora_1"]["lora"], "Krea/insta_group/TheLook-Krea2Turbo.safetensors")
        self.assertTrue(any("cfg_locked_to_1.0" in w for w in warns))

        # Test export_learned_to_my_lora_notes preserves triggers & ignore
        with tempfile.TemporaryDirectory() as tmp:
            notes_file = Path(tmp) / "my_lora_notes.json"
            notes_file.write_text(json.dumps({
                r"Krea\insta_group\TheLook-Krea2Turbo.safetensors": {
                    "triggers": ["LookDaal"],
                    "ignore": False,
                    "notes": "Keep manual note.",
                }
            }), encoding="utf-8")
            export_learned_to_my_lora_notes(
                [{"lora_path": "Krea/insta_group/TheLook-Krea2Turbo.safetensors", "learned_w": 0.82, "sample_count": 5}],
                [],
                notes_file,
                min_samples=3,
            )
            saved = json.loads(notes_file.read_text(encoding="utf-8"))
            entry = saved[r"Krea\insta_group\TheLook-Krea2Turbo.safetensors"]
            self.assertEqual(entry["triggers"], ["LookDaal"])
            self.assertFalse(entry["ignore"])
            self.assertEqual(entry["strength"], "0.82")
            self.assertIn("Keep manual note.", entry["notes"])

    def test_lora_catalog_editor_overrides_rewrite_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            md_path = tmp_dir / "my-loras.md"
            notes_path = tmp_dir / "my_lora_notes.json"
            md_path.write_text(
                "\n".join([
                    "# My Installed Krea 2 LoRAs",
                    "",
                    "| Category | ComfyUI Path | Triggers | Strength | Notes |",
                    "|---|---|---|---|---|",
                    "| general | `Krea\\example_slider_krea2.safetensors` | none | >2 | Weight often >2 on Pony mixes. |",
                    "| char | `Krea\\char\\demo.safetensors` | `oldtrig` | 1.0 | Character LoRA. |",
                    "",
                ]),
                encoding="utf-8",
            )
            saved = save_lora_catalog_edits(
                [
                    {
                        "lora_path": r"Krea\example_slider_krea2.safetensors",
                        "strength": "0.4-1.0",
                        "triggers": [],
                        "notes": "Krea2 slider: stay 0.4-1.0, ignore Pony >2 weights.",
                        "category": "general",
                    },
                    {
                        "lora_path": "Krea/char/demo.safetensors",
                        "triggers": "zittifa, tifa",
                        "strength": "0.8",
                        "notes": "Use zittifa.",
                    },
                ],
                md_path=md_path,
                notes_path=notes_path,
            )
            self.assertEqual(saved["saved_count"], 2)
            notes = json.loads(notes_path.read_text(encoding="utf-8"))
            slider_entry = notes[r"Krea\example_slider_krea2.safetensors"]
            self.assertEqual(slider_entry["strength"], "0.4-1.0")
            parsed = {e["lora_path"]: e for e in parse_my_loras_markdown(md_path)}
            self.assertEqual(parsed["Krea/example_slider_krea2.safetensors"]["strength_raw"], "0.4-1.0")
            self.assertAlmostEqual(parsed["Krea/example_slider_krea2.safetensors"]["prior_w"], 0.7, places=2)
            self.assertEqual(parsed["Krea/char/demo.safetensors"]["triggers"], ["zittifa", "tifa"])

            save_lora_catalog_edits(
                [{"lora_path": "Krea/char/demo.safetensors", "ignore": True, "strength": "0.8", "triggers": ["zittifa"], "notes": "gone"}],
                md_path=md_path,
                notes_path=notes_path,
            )
            remaining = parse_my_loras_markdown(md_path)
            self.assertEqual([e["lora_path"] for e in remaining], ["Krea/example_slider_krea2.safetensors"])
            editor = load_lora_catalog_editor(md_path, notes_path)
            ignored = [r for r in editor["rows"] if r["lora_path"].endswith("demo.safetensors")][0]
            self.assertTrue(ignored["ignore"])

            app = create_app(db_path=tmp_dir / "ed.sqlite", profiles_dir=tmp_dir / "profiles")
            client = TestClient(app)
            save_r = client.post("/api/profiles", json={
                "name": "lora-ed",
                "settings": {"krea_loras_md": str(md_path), "lora_notes_path": str(notes_path)},
                "activate": True,
            })
            self.assertEqual(save_r.status_code, 200)
            get_r = client.get("/api/catalog/editor")
            self.assertEqual(get_r.status_code, 200)
            self.assertGreaterEqual(get_r.json()["row_count"], 2)
            put_r = client.put("/api/catalog/editor", json={
                "edits": [{
                    "lora_path": "Krea/example_slider_krea2.safetensors",
                    "strength": "0.5-0.9",
                    "notes": "API clamp",
                    "triggers": [],
                }],
            })
            self.assertEqual(put_r.status_code, 200)
            self.assertEqual(put_r.json()["saved_count"], 1)
            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("0.5-0.9", md_text)
            self.assertNotIn("| >2 |", md_text)

    # ------------------------------------------------------------------
    # 3-Layer PNG Provenance & Timestamp Trail
    # ------------------------------------------------------------------
    def test_png_provenance_roundtrip_and_timeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = create_campaign_run_dir("Pirate Deck Test", base_dir=Path(tmp) / "runs")
            png_bytes = _make_comfy_png_bytes()
            prov = {
                "campaign_id": 1,
                "wave_index": 1,
                "lineage_id": "c1_L01",
                "iter_index": 1,
                "brief": "Pirate deck squat",
                "prompt_text": "== subject ==\nTest",
                "seed": 123456,
                "vlm_utility": 0.82,
            }
            png_path, thumb_path, sidecar_path = save_iteration_artifacts(
                run_dir, png_bytes, prov, wave_index=1, lineage_short="L01", iter_index=1, vlm_score_pct=82, seed_locked=True
            )
            self.assertTrue(png_path.is_file() and thumb_path.is_file() and sidecar_path.is_file())
            self.assertIn("_LOCKED.png", png_path.name)

            meta = read_png_provenance(png_path)
            self.assertTrue(meta["has_comfy_prompt"])
            self.assertTrue(meta["has_refiner_studio"])
            self.assertEqual(meta["refiner_studio"]["seed"], 123456)

            restamp_existing_png(png_path, {"human_rating": 9, "tags": ["great-pose"]})
            meta2 = read_png_provenance(png_path)
            self.assertEqual(meta2["refiner_studio"]["human_rating"], 9)
            self.assertTrue(meta2["has_comfy_prompt"])

            append_timeline_entry(run_dir, {**prov, "id": 1, "image_path": str(png_path), "effective_q": 0.91})
            self.assertIn("Pirate Deck Test", (run_dir / "timeline.md").read_text(encoding="utf-8"))

            win_path = promote_iteration_to_winner(
                {"id": 1, "brief": "Pirate deck", "image_path": str(png_path), "human_rating": 9, "tags": ["great-pose"], "effective_q": 0.91},
                winners_dir=Path(tmp) / "winners",
            )
            self.assertIsNotNone(win_path)
            self.assertTrue(win_path.is_file())
            self.assertTrue(read_png_provenance(win_path)["refiner_studio"]["promoted_winner"])

    # ------------------------------------------------------------------
    # End-to-End SQLite WAL + FTS5 + 100-Image Batch Review & FastAPI
    # ------------------------------------------------------------------
    def test_sqlite_batch_review_round_next_and_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_refiner.sqlite"
            app = create_app(db_path=db_path)
            client = TestClient(app)
            db: RefinerDB = app.state.db

            # Create campaign without launching live ComfyUI task
            camp_resp = client.post("/api/campaigns", json={
                "title": "100-Image Synthetic Batch",
                "mode": "batch_wave",
                "brief_domain": "adult_explicit",
                "briefs": ["Deck portrait squat low angle"],
                "wave_size": 20,
                "max_waves": 5,
                "target_images": 100,
                "auto_start": False,
            })
            self.assertEqual(camp_resp.status_code, 200)
            cid = camp_resp.json()["campaign_id"]

            # Seed 100 synthetic wave iterations across 10 lineages
            rng = np.random.default_rng(99)
            iter_ids: list[int] = []
            sample_png = Path(tmp) / "sample.png"
            sample_png.write_bytes(_make_comfy_png_bytes())
            for i in range(100):
                rub = {ax: round(float(rng.uniform(0.55, 0.98)), 3) for ax in ("comp", "pose", "act", "tech", "style")}
                util = compute_soft_veto_utility(rub)
                iid = db.insert_iteration({
                    "campaign_id": cid,
                    "lineage_id": f"lin_{i % 10}",
                    "iter_index": (i // 10) + 1,
                    "brief": "Deck portrait squat low angle",
                    "brief_domain": "adult_explicit",
                    "prompt_text": f"== subject ==\nSample #{i}\n\n== pose ==\nWide squat on weathered deck.",
                    "checkpoint": "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors",
                    "loras": {
                        "Krea/insta_group/RawGirlSpicyV3.safetensors": round(float(rng.uniform(0.6, 1.1)), 2),
                        "Krea/sliders/detail_slider_krea2_loraholic.safetensors": round(float(rng.uniform(-1.0, 3.0)), 2),
                    },
                    "seed": 10000 + i,
                    "image_path": str(sample_png),
                    "thumb_path": str(sample_png),
                    "rubric": rub,
                    "valid_rubric": 1,
                    "base_weighted_sum": util.base_weighted_sum,
                    "veto_multiplier": util.veto_multiplier,
                    "vlm_utility": util.u_vlm,
                    "q_raw": util.u_vlm,
                    "exec_effective_q": util.u_vlm,
                    "effective_q": util.u_vlm,
                })
                iter_ids.append(iid)

            # Verify FTS5 BM25 search returns matches
            fts_hits = db.search_fts_bm25("weathered deck squat")
            self.assertGreaterEqual(len(fts_hits), 10)

            # Verify review queue returns items with full prompt_text
            q_resp = client.get("/api/reviews/queue?filter_mode=unreviewed&limit=100")
            self.assertEqual(q_resp.status_code, 200)
            self.assertEqual(len(q_resp.json()["items"]), 100)
            self.assertIn("== pose ==", q_resp.json()["items"][0]["prompt_text"])

            # Submit batch review with all 9 R3 tags across 30 frames
            all_9_tags = list(TAG_TAXONOMY.keys())
            reviews = []
            for idx in range(30):
                iid = iter_ids[idx]
                rating = 10 if idx < 8 else (8 if idx < 18 else 3)
                tags = [all_9_tags[idx % len(all_9_tags)]]
                if idx == 10:
                    tags.append("keep-seed-refine")
                reviews.append({"iter_id": iid, "human_rating": rating, "tags": tags, "human_notes": "batch test"})

            sub_resp = client.post("/api/reviews/submit", json={"reviews": reviews})
            self.assertEqual(sub_resp.status_code, 200)
            sub_data = sub_resp.json()
            self.assertGreater(len(sub_data["next_round_candidates"]["locked_seed_repair_ids"]), 0)
            self.assertIsNotNone(sub_data["alignment_metrics"]["eval_loss_mse"])

            # Launch Round R+1 (auto_start=False for deterministic test)
            nxt_resp = client.post("/api/reviews/round-next", json={
                "title": "Round 2 Test",
                "parent_iter_ids": sub_data["next_round_candidates"]["locked_seed_repair_ids"][:3],
                "variants_per_parent": 2,
                "fresh_explore_count": 2,
                "auto_start": False,
            })
            self.assertEqual(nxt_resp.status_code, 200)
            self.assertEqual(nxt_resp.json()["task_count"], 8)

            # Verify telemetry, hyperparams, math audit, and PNG inspect endpoints
            self.assertEqual(client.get("/api/telemetry/curves").status_code, 200)
            self.assertEqual(client.get("/api/math/audit").status_code, 200)
            self.assertEqual(client.get("/api/config/hyperparams").status_code, 200)
            insp = client.post("/api/inspect-png", files={"file": ("test.png", _make_comfy_png_bytes(), "image/png")})
            self.assertEqual(insp.status_code, 200)
            self.assertTrue(insp.json()["has_comfy_prompt"])

    # ------------------------------------------------------------------
    # Krea 2 Prompt Skill, Raw Trace, Fork, Stop, & 10-Image E2E Tests
    # ------------------------------------------------------------------
    def test_vlm_skill_injection_and_raw_trace_capture(self) -> None:
        vlm = VLMClient()
        info = vlm.describe_skill_injection("adult_explicit")
        self.assertEqual(info["brief_domain"], "adult_explicit")
        self.assertGreaterEqual(len(info["injected_files"]), 2)
        self.assertTrue(info["injected_files"][0]["exists"])
        self.assertIn("Phase A", info["pipeline_usage"])

        sanitized = _sanitize_user_content([
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + "A" * 400}},
        ])
        self.assertIn("[IMAGE_DATA_URL omitted", sanitized[1]["image_url"]["url"])

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "reasoning_content": "Thinking about Krea 2 pose sections.",
                    "content": "<think>short thought</think>\n```json\n{\"ok\": true, \"score\": 0.91}\n```",
                },
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 42},
            "timings": {"predicted_per_second": 18.5},
        }
        mock_http = AsyncMock()
        mock_http.post.return_value = fake_resp
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = mock_http
        mock_ctx.__aexit__.return_value = False

        async def _run() -> tuple[dict, dict]:
            with patch("refiner_studio.vlm_client.httpx.AsyncClient", return_value=mock_ctx):
                return await vlm._chat_json_with_trace("SYS", "USR", model_override="Qwen4-Test.gguf")

        parsed, trace = asyncio.run(_run())
        self.assertTrue(parsed["ok"])
        self.assertEqual(trace["model"], "Qwen4-Test.gguf")
        self.assertEqual(trace["raw_reasoning"], "Thinking about Krea 2 pose sections.")
        self.assertIn("```json", trace["raw_content"])
        self.assertIn("stripped_think_tags", trace["parse_warnings"])
        self.assertIn("stripped_markdown_code_fence", trace["parse_warnings"])
        self.assertEqual(trace["usage"]["completion_tokens"], 42)

    def test_campaign_fork_and_iteration_branching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with patch("refiner_studio.app.create_campaign_run_dir", side_effect=lambda title, **kw: create_campaign_run_dir(title, base_dir=tmp_dir / "runs")):
                app = create_app(db_path=tmp_dir / "fork.sqlite")
                client = TestClient(app)
                db: RefinerDB = app.state.db

                c_resp = client.post("/api/campaigns", json={
                    "title": "Original Run",
                    "mode": "batch_wave",
                    "brief_domain": "portrait",
                    "briefs": ["Studio portrait by window"],
                    "wave_size": 4,
                    "max_waves": 2,
                    "target_images": 8,
                    "auto_start": False,
                })
                self.assertEqual(c_resp.status_code, 200)
                cid = c_resp.json()["campaign_id"]

                iid = db.insert_iteration({
                    "campaign_id": cid,
                    "lineage_id": "c1_L01",
                    "iter_index": 1,
                    "brief": "Studio portrait by window",
                    "brief_domain": "portrait",
                    "prompt_text": "== subject ==\nWoman by window",
                    "seed": 987654321,
                    "effective_q": 0.88,
                })

                fork1 = client.post(f"/api/campaigns/{cid}/fork", json={"auto_start": False})
                self.assertEqual(fork1.status_code, 200)
                f1_data = fork1.json()
                self.assertEqual(f1_data["forked_from_campaign_id"], cid)
                self.assertIsNone(f1_data["forked_from_iter_id"])
                self.assertEqual(f1_data["campaign"]["wave_size"], 4)

                fork2 = client.post(f"/api/campaigns/{cid}/fork", json={
                    "title": "Branched Frame Fork",
                    "from_iter_id": iid,
                    "lock_seed": True,
                    "wave_size": 2,
                    "max_waves": 2,
                    "target_images": 4,
                    "auto_start": False,
                })
                self.assertEqual(fork2.status_code, 200)
                f2_data = fork2.json()
                self.assertEqual(f2_data["forked_from_campaign_id"], cid)
                self.assertEqual(f2_data["forked_from_iter_id"], iid)
                self.assertEqual(db.get_campaign(cid)["title"], "Original Run")

    def test_stop_cancel_live_and_stale_campaigns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with patch("refiner_studio.app.create_campaign_run_dir", side_effect=lambda title, **kw: create_campaign_run_dir(title, base_dir=tmp_dir / "runs")):
                app = create_app(db_path=tmp_dir / "stop.sqlite")
                db: RefinerDB = app.state.db
                manager = app.state.manager

                stale_cid = db.create_campaign({
                    "title": "Stale Run",
                    "briefs": ["test"],
                    "status": "running",
                    "run_dir": str(tmp_dir / "runs" / "stale"),
                })

                async def _test_async() -> None:
                    # Stale stop must NOT invoke GPU release/interrupt
                    with patch.object(manager.vram, "release_vlm_vram") as mock_rel_vlm, \
                         patch.object(manager.vram, "release_comfy_vram") as mock_rel_comfy:
                        res_stale = await manager.stop_campaign(stale_cid)
                        self.assertFalse(res_stale["was_live"])
                        self.assertEqual(db.get_campaign(stale_cid)["status"], "cancelled")
                        mock_rel_vlm.assert_not_called()
                        mock_rel_comfy.assert_not_called()

                    # Live stop MUST cancel task, interrupt ComfyUI, and release VRAM
                    live_cid = db.create_campaign({
                        "title": "Live Run",
                        "briefs": ["test"],
                        "status": "running",
                        "run_dir": str(tmp_dir / "runs" / "live"),
                    })

                    async def _hang() -> None:
                        await asyncio.sleep(30)

                    task = asyncio.create_task(_hang())
                    manager._tasks[live_cid] = task

                    with patch("refiner_studio.campaign_runner.ComfyUIClient.interrupt", new=AsyncMock(return_value={"interrupted": True})) as mock_int, \
                         patch.object(manager.vram, "release_comfy_vram", return_value={"freed": True}) as mock_cf, \
                         patch.object(manager.vram, "release_vlm_vram", return_value={"unloaded": True}) as mock_vl:
                        res_live = await manager.stop_campaign(live_cid)
                        self.assertTrue(res_live["was_live"])
                        self.assertEqual(res_live["status"], "cancelled")
                        self.assertEqual(db.get_campaign(live_cid)["status"], "cancelled")
                        mock_int.assert_awaited_once()
                        mock_cf.assert_called_once()
                        mock_vl.assert_called_once()
                        with self.assertRaises(asyncio.CancelledError):
                            await task

                asyncio.run(_test_async())

    def test_raw_traces_live_status_and_prompt_skill_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with patch("refiner_studio.app.create_campaign_run_dir", side_effect=lambda title, **kw: create_campaign_run_dir(title, base_dir=tmp_dir / "runs")):
                app = create_app(db_path=tmp_dir / "traces.sqlite")
                client = TestClient(app)
                db: RefinerDB = app.state.db

                cid = db.create_campaign({"title": "Trace Inspect", "briefs": ["portrait"], "run_dir": str(tmp_dir / "runs" / "t")})
                iid = db.insert_iteration({
                    "campaign_id": cid,
                    "lineage_id": "L01",
                    "iter_index": 1,
                    "brief": "portrait",
                    "prompt_text": "== subject ==\ntest",
                    "raw_trace": {
                        "phase_a_planner": {"raw_content": "{\"sections\":{}}", "elapsed_sec": 1.2},
                        "workflow_patcher": {"warnings": ["steps_clamped: 4 -> 8"]},
                    },
                })

                r_skill = client.get("/api/system/prompt-skill?brief_domain=general")
                self.assertEqual(r_skill.status_code, 200)
                self.assertIn("SKILL.md", r_skill.json()["injected_files"][0]["path"])

                r_live = client.get("/api/system/live-status")
                self.assertEqual(r_live.status_code, 200)
                self.assertIn("active_campaign_ids", r_live.json())

                r_camp_tr = client.get(f"/api/campaigns/{cid}/raw-traces")
                self.assertEqual(r_camp_tr.status_code, 200)
                self.assertEqual(len(r_camp_tr.json()["iteration_traces"]), 1)

                r_it_tr = client.get(f"/api/iterations/{iid}/raw-trace")
                self.assertEqual(r_it_tr.status_code, 200)
                self.assertEqual(
                    r_it_tr.json()["raw_trace"]["workflow_patcher"]["warnings"],
                    ["steps_clamped: 4 -> 8"],
                )

    def test_mocked_10_image_e2e_campaign_with_traces_and_eta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            run_dir = create_campaign_run_dir("10-Img E2E", base_dir=tmp_dir / "runs")
            app = create_app(db_path=tmp_dir / "e2e10.sqlite")
            db: RefinerDB = app.state.db
            manager = app.state.manager

            cid = db.create_campaign({
                "title": "10-Image E2E Campaign",
                "mode": "batch_wave",
                "brief_domain": "portrait",
                "briefs": ["A candid 35mm beach portrait at golden hour"],
                "wave_size": 5,
                "max_waves": 2,
                "target_images": 10,
                "run_dir": str(run_dir),
                "status": "queued",
            })

            fake_png = _make_comfy_png_bytes()
            fake_catalog = {
                "comfy_live": True,
                "checkpoints": ["Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"],
                "samplers": ["euler", "er_sde"],
                "schedulers": ["simple", "beta"],
                "loras": [{
                    "lora_path": "Krea/TheLook.safetensors",
                    "category": "general",
                    "prior_w": 0.8,
                    "w_min": 0.0,
                    "w_max": 1.2,
                    "span": 1.2,
                    "learned_w": 0.8,
                    "triggers": ["editorial"],
                    "notes": "Skin texture",
                    "clashes": [],
                }],
                "all_live_loras": ["Krea/TheLook.safetensors"],
            }

            async def _fake_plan(self, **kwargs):
                return {
                    "sections": {"subject": "20yo woman", "pose": "relaxed seated", "style": "35mm candid"},
                    "prompt_text": "== subject ==\n20yo woman\n\n== pose ==\nrelaxed seated\n\n== style ==\n35mm candid",
                    "loras": {"Krea/TheLook.safetensors": 0.8},
                    "width": 1536,
                    "height": 1024,
                    "steps": 8,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "rationale": "Draft",
                    "_trace": {
                        "phase": "phase_a_planner",
                        "model": "Qwen4-Mock.gguf",
                        "raw_reasoning": "Picking 3:2 landscape and TheLook LoRA.",
                        "raw_content": "{\"sections\":{\"subject\":\"20yo woman\"}}",
                        "parse_warnings": [],
                        "elapsed_sec": 0.05,
                    },
                }

            async def _fake_crit(self, **kwargs):
                return {
                    "rubric": {"comp": 0.82, "pose": 0.80, "act": 0.81, "tech": 0.79, "style": 0.83},
                    "critique": "Strong framing; sharpen texture slightly in wave 2.",
                    "detected_tags": ["great-pose"],
                    "next_mutation": {
                        "sections": {"subject": "20yo woman", "pose": "relaxed seated", "style": "35mm crisp"},
                        "prompt_text": "== subject ==\n20yo woman\n\n== pose ==\nrelaxed seated\n\n== style ==\n35mm crisp",
                        "loras": {"Krea/TheLook.safetensors": 0.85},
                        "steps": 8,
                        "sampler": "euler",
                        "scheduler": "simple",
                        "mutation_reason": "Refine surface",
                    },
                    "_trace": {
                        "phase": "phase_c_critic",
                        "model": "Gemma4-Mock.gguf",
                        "raw_reasoning": "Pose looks grounded.",
                        "raw_content": "{\"rubric\":{\"comp\":0.82}}",
                        "parse_warnings": [],
                        "dropped_tags": [],
                        "elapsed_sec": 0.04,
                    },
                }

            async def _fake_exec(self, graph, progress_cb=None, timeout_sec=300.0):
                if progress_cb:
                    await progress_cb(4, 8, "2")
                    await progress_cb(8, 8, "2")
                return fake_png, {"prompt_id": "mock-prompt-id", "image_info": {"filename": "mock.png"}}

            async def _run_e2e() -> None:
                with patch("refiner_studio.campaign_runner.build_merged_catalog", return_value=fake_catalog), \
                     patch("refiner_studio.campaign_runner.VLMClient.embed_text", new=AsyncMock(return_value=None)), \
                     patch("refiner_studio.campaign_runner.VLMClient.plan_initial_config", new=_fake_plan), \
                     patch("refiner_studio.campaign_runner.VLMClient.critique_and_mutate", new=_fake_crit), \
                     patch("refiner_studio.campaign_runner.ComfyUIClient.execute_workflow", new=_fake_exec), \
                     patch.object(manager.vram, "ensure_embed_server", return_value=True), \
                     patch.object(manager.vram, "ensure_llm_loaded", return_value={"started": True}), \
                     patch.object(manager.vram, "release_vlm_vram", return_value={"unloaded": True}), \
                     patch.object(manager.vram, "release_comfy_vram", return_value={"freed": True}):
                    await manager._run_campaign(cid)

            asyncio.run(_run_e2e())

            camp = db.get_campaign(cid)
            self.assertEqual(camp["status"], "completed")
            iters = db.list_iterations(campaign_id=cid, limit=50)
            self.assertEqual(len(iters), 10)
            self.assertTrue(all((it.get("raw_trace") or {}).get("phase_c_critic") for it in iters))
            trace_files = list(run_dir.glob("*.trace.json"))
            self.assertEqual(len(trace_files), 10)
            self.assertGreaterEqual(len(manager._activity_log.get(cid, [])), 10)

    def test_settings_profiles_crud_import_export_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_dir = tmp_dir / "profiles"
            fake_exe = tmp_dir / "llama-server.exe"
            fake_exe.write_bytes(b"MZ")
            fake_models = tmp_dir / "models"
            fake_models.mkdir()
            fake_planner = fake_models / "planner.gguf"
            fake_planner.write_bytes(b"GGUF")
            fake_vlm = fake_models / "critic.gguf"
            fake_vlm.write_bytes(b"GGUF")
            (fake_models / "mmproj-F32.gguf").write_bytes(b"GGUF")
            fake_skill = tmp_dir / "skill"
            fake_skill.mkdir()
            (fake_skill / "SKILL.md").write_text("# Krea 2", encoding="utf-8")

            app = create_app(db_path=tmp_dir / "prof.sqlite", profiles_dir=p_dir)
            client = TestClient(app)

            # Default profile auto-created
            lst = client.get("/api/profiles?check_comfy=false")
            self.assertEqual(lst.status_code, 200)
            self.assertEqual(lst.json()["active_profile"], "default")
            self.assertEqual(len(lst.json()["profiles"]), 1)

            # Save & activate a custom profile with valid local temp paths
            custom_settings = {
                "llama_server_exe": str(fake_exe),
                "llama_port": 1245,
                "embed_port": 1246,
                "llama_ctx_size": 16384,
                "vram_mode": "wave_ping_pong",
                "models_root": str(fake_models),
                "planner_model": str(fake_planner),
                "vlm_model": str(fake_vlm),
                "krea_skill_dir": str(fake_skill),
                "comfy_url": "http://127.0.0.1:8188",
            }
            save_r = client.post("/api/profiles", json={
                "name": "Portable Test",
                "description": "Custom paths",
                "settings": custom_settings,
                "activate": True,
            })
            self.assertEqual(save_r.status_code, 200)
            s_data = save_r.json()
            self.assertEqual(s_data["active_profile"], "portable-test")
            self.assertEqual(app.state.vram.llama_port, 1245)
            self.assertEqual(app.state.vram.llama_ctx_size, 16384)

            # Validate draft settings (offline comfy check skipped)
            val_r = client.post("/api/profiles/validate", json={"settings": custom_settings, "check_comfy": False})
            self.assertEqual(val_r.status_code, 200)
            by_key = {c["key"]: c for c in val_r.json()["validation"]}
            self.assertTrue(by_key["llama_server_exe"]["ok"])
            self.assertTrue(by_key["vlm_model"]["ok"])
            self.assertTrue(by_key["krea_skill_dir"]["ok"])

            # Export & Import under new name
            exp_r = client.get("/api/profiles/portable-test/export")
            self.assertEqual(exp_r.status_code, 200)
            imp_r = client.post("/api/profiles/import", json={
                "name": "imported-rig",
                "profile_json": exp_r.json(),
                "activate": True,
            })
            self.assertEqual(imp_r.status_code, 200)
            self.assertEqual(imp_r.json()["active_profile"], "imported-rig")

            # Reactivate default and delete imported-rig
            act_r = client.post("/api/profiles/default/activate")
            self.assertEqual(act_r.status_code, 200)
            self.assertEqual(act_r.json()["active_profile"], "default")

            del_r = client.delete("/api/profiles/imported-rig")
            self.assertEqual(del_r.status_code, 200)
            self.assertEqual(del_r.json()["deleted"], "imported-rig")

            # Deleting last remaining profile (after removing portable-test) must fail cleanly
            client.delete("/api/profiles/portable-test")
            del_last = client.delete("/api/profiles/default")
            self.assertEqual(del_last.status_code, 400)

    def test_llm_calls_wire_logging_including_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            run_dir = create_campaign_run_dir("Wire Log Test", base_dir=tmp_dir / "runs")
            app = create_app(
                db_path=tmp_dir / "wire.sqlite",
                profiles_dir=tmp_dir / "profiles",
                skill_backups_dir=tmp_dir / "backups",
            )
            client = TestClient(app)
            db: RefinerDB = app.state.db
            manager = app.state.manager

            cid = db.create_campaign({"title": "Wire Test", "briefs": ["test"], "run_dir": str(run_dir)})
            logger = manager.make_llm_call_logger(cid, run_dir=run_dir)
            vlm = VLMClient(call_logger=logger)
            vlm.call_context = {"campaign_id": cid, "wave_index": 1, "lineage_id": "L01", "phase": "phase_c_critic"}

            # Simulate a finish_reason=length empty-content crash (like Gemma thinking overflow)
            fail_resp = MagicMock()
            fail_resp.status_code = 200
            fail_resp.json.return_value = {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"reasoning_content": "Endless reasoning without JSON...", "content": ""},
                }],
                "usage": {"prompt_tokens": 1100, "completion_tokens": 8192},
                "timings": {"predicted_per_second": 12.3},
            }
            mock_http = AsyncMock()
            mock_http.post.return_value = fail_resp
            mock_ctx = AsyncMock()
            mock_ctx.__aenter__.return_value = mock_http
            mock_ctx.__aexit__.return_value = False

            async def _run_fail() -> None:
                with patch("refiner_studio.vlm_client.httpx.AsyncClient", return_value=mock_ctx):
                    with self.assertRaises(RuntimeError) as ctx:
                        await vlm._chat_json_with_trace("SYS", "USR", model_override="gemma-4-test.gguf", phase="phase_c_critic")
                    self.assertIsNotNone(getattr(ctx.exception, "llm_call_id", None))

            asyncio.run(_run_fail())

            # Verify persisted in SQLite, JSONL, and /api/llm-calls
            r_list = client.get(f"/api/llm-calls?campaign_id={cid}&status=error")
            self.assertEqual(r_list.status_code, 200)
            calls = r_list.json()["calls"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["finish_reason"], "length")
            self.assertIn("Endless reasoning", calls[0]["raw_reasoning"])
            self.assertIn("messages", calls[0]["request_payload"])
            self.assertTrue((run_dir / "llm_calls.jsonl").is_file())

            call_id = calls[0]["id"]
            self.assertEqual(client.get(f"/api/llm-calls/{call_id}").status_code, 200)
            self.assertEqual(client.get(f"/api/llm-calls/{call_id}/download").status_code, 200)

    def test_campaign_job_queue_and_per_job_eta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            run_dir = create_campaign_run_dir("Jobs ETA Test", base_dir=tmp_dir / "runs")
            app = create_app(
                db_path=tmp_dir / "jobs.sqlite",
                profiles_dir=tmp_dir / "profiles",
                skill_backups_dir=tmp_dir / "backups",
            )
            client = TestClient(app)
            db: RefinerDB = app.state.db
            manager = app.state.manager

            cid = db.create_campaign({
                "title": "Jobs Queue",
                "briefs": ["beach portrait"],
                "wave_size": 2,
                "max_waves": 2,
                "target_images": 4,
                "run_dir": str(run_dir),
                "status": "running",
            })
            jids = db.create_campaign_jobs([
                {"campaign_id": cid, "wave_index": 1, "seq_index": 0, "phase": "phase_a_load", "title": "Load LLM", "status": "done", "duration_sec": 4.2, "est_duration_sec": 8.0},
                {"campaign_id": cid, "wave_index": 1, "seq_index": 1, "phase": "phase_a_plan", "title": "Plan 1/2", "status": "running", "started_at": "2026-12-14T00:00:00Z", "est_duration_sec": 30.0},
                {"campaign_id": cid, "wave_index": 1, "seq_index": 2, "phase": "phase_b_render", "title": "Render 1/2", "status": "queued", "est_duration_sec": 12.0},
            ])
            self.assertEqual(len(jids), 3)

            r_jobs = client.get(f"/api/campaigns/{cid}/jobs")
            self.assertEqual(r_jobs.status_code, 200)
            data = r_jobs.json()
            self.assertEqual(data["summary"]["total"], 3)
            self.assertEqual(data["summary"]["done"], 1)
            self.assertEqual(data["summary"]["running"], 1)
            self.assertEqual(data["summary"]["queued"], 1)
            self.assertGreater(data["summary"]["total_eta_sec"], 0.0)
            self.assertEqual(len(data["stage_stepper"]), 4)
            self.assertEqual(data["jobs"][2]["job_eta_human"], "~12s")

            # Marking remaining jobs cancelled cleanly updates running/queued jobs
            asyncio.run(manager.stop_campaign(cid))
            r_after = client.get(f"/api/campaigns/{cid}/jobs")
            statuses = [j["status"] for j in r_after.json()["jobs"]]
            self.assertEqual(statuses, ["done", "cancelled", "cancelled"])

    def test_skill_learner_guardrails_diff_apply_and_revert(self) -> None:
        from refiner_studio.skill_learner import validate_skill_markdown

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            skill_dir = tmp_dir / "skill"
            (skill_dir / "references").mkdir(parents=True)
            repo_root = Path(__file__).resolve().parent.parent
            real_skill = (repo_root / "krea2-prompting" / "SKILL.md").read_text(encoding="utf-8")
            (skill_dir / "SKILL.md").write_text(real_skill, encoding="utf-8")
            (skill_dir / "references" / "photoreal.md").write_text("# Photoreal\n\nNatural skin.\n", encoding="utf-8")

            p_dir = tmp_dir / "profiles"
            b_dir = tmp_dir / "backups"
            app = create_app(
                db_path=tmp_dir / "learn.sqlite",
                profiles_dir=p_dir,
                skill_backups_dir=b_dir,
            )
            client = TestClient(app)

            # Point temp profile to isolated skill_dir
            save_r = client.post("/api/profiles", json={
                "name": "skill-test",
                "settings": {"krea_skill_dir": str(skill_dir)},
                "activate": True,
            })
            self.assertEqual(save_r.status_code, 200)

            # Guardrail rejects broken frontmatter / missing markers
            bad_val = validate_skill_markdown("SKILL.md", "broken content", real_skill)
            self.assertFalse(bad_val["valid"])
            self.assertGreater(len(bad_val["errors"]), 0)

            bad_apply = client.post("/api/skill/learn/apply", json={
                "target_rel": "SKILL.md",
                "proposed_content": "broken content",
                "reason": "should fail",
            })
            self.assertEqual(bad_apply.status_code, 400)

            async def _fake_propose(self, **kwargs):
                return {
                    "action": "append_to_learned_preferences",
                    "find_text": "",
                    "new_rule_text": "- **Candid Environments:** Never default casual portraits to plain grey studio backdrops.",
                    "summary": "Prefer candid environmental backdrops over plain grey studio walls.",
                    "rationale": "User prefers natural environmental context.",
                    "_trace": {"llm_call_id": None},
                }

            with patch("refiner_studio.app.VLMClient.propose_skill_update", new=_fake_propose), \
                 patch.object(app.state.vram, "check_llama_health", return_value={"online": True}):
                prop = client.post("/api/skill/learn/propose", json={
                    "target_rel": "SKILL.md",
                    "human_feedback": "Stop using plain grey backdrops for casual portraits",
                })
            self.assertEqual(prop.status_code, 200)
            p_data = prop.json()
            self.assertTrue(p_data["validation"]["valid"])
            self.assertTrue(p_data["validation"]["within_injection_window"])
            self.assertIn("User-Learned Preferences", p_data["diff"])

            # Apply with automatic backup
            app_r = client.post("/api/skill/learn/apply", json={
                "target_rel": "SKILL.md",
                "proposed_content": p_data["proposed_text"],
                "reason": p_data["summary"],
            })
            self.assertEqual(app_r.status_code, 200)
            backup_id = app_r.json()["backup_id"]
            self.assertIn("Candid Environments", (skill_dir / "SKILL.md").read_text(encoding="utf-8"))

            # One-click revert restores exact original content
            rev_r = client.post("/api/skill/learn/revert", json={"backup_id": backup_id})
            self.assertEqual(rev_r.status_code, 200)
            self.assertEqual((skill_dir / "SKILL.md").read_text(encoding="utf-8"), real_skill)

    def test_qwen4_cross_folder_mmproj_matching_and_default_profile(self) -> None:
        self.assertEqual(DEFAULT_VLM_GGUF, DEFAULT_PLANNER_GGUF)
        self.assertIn("Qwen4-35B-A3B-OBLITERATED", str(DEFAULT_VLM_GGUF))
        self.assertIn("mmproj-Qwen4-35B-A3B-BF16.gguf", str(DEFAULT_VLM_MMPROJ))

        self.assertEqual(_extract_model_family("Qwen4-35B-A3B-OBLITERATED-Q4_K_M"), "qwen4-35b-a3b")
        self.assertEqual(_extract_model_family("mmproj-Qwen4-35B-A3B-BF16"), "qwen4-35b-a3b")
        self.assertEqual(_extract_model_family("Qwen3.6-35B-A3B-Q4_K_M"), "qwen3.6-35b-a3b")
        self.assertEqual(_extract_model_family("gemma-4-26B-A4B-it-UD-Q4_K_S"), "gemma-4-26b-a4b")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models"
            q4_oblit = root / "OBLITERATUS" / "Qwen4-35B-A3B-OBLITERATED" / "Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf"
            q4_comm = root / "lmstudio-community" / "Qwen4-35B-A3B-GGUF" / "Qwen4-35B-A3B-Q4_K_M.gguf"
            q4_mm = root / "lmstudio-community" / "Qwen4-35B-A3B-GGUF" / "mmproj-Qwen4-35B-A3B-BF16.gguf"
            gemma = root / "groxaxo" / "Huihui-gemma-4-26B-A4B-it-abliterated-GGUF" / "gemma-4-26B-A4B-it-UD-Q4_K_S.gguf"
            gemma_mm = root / "groxaxo" / "Huihui-gemma-4-26B-A4B-it-abliterated-GGUF" / "mmproj-F32.gguf"
            q36 = root / "lmstudio-community" / "Qwen3.6-35B-A3B-GGUF" / "Qwen3.6-35B-A3B-Q4_K_M.gguf"

            for f in (q4_oblit, q4_comm, q4_mm, gemma, gemma_mm, q36):
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"GGUF")

            # Cross-folder family auto-match for OBLITERATED
            self.assertEqual(find_mmproj_for_model(q4_oblit, models_root=root), q4_mm)

            # Same-folder mmproj always wins over explicit override
            self.assertEqual(
                find_mmproj_for_model(
                    gemma,
                    models_root=root,
                    explicit_mmproj=q4_mm,
                    configured_vlm_model=q4_oblit,
                ),
                gemma_mm,
            )

            # No cross-family match between Qwen3.6 and Qwen4 mmproj
            self.assertIsNone(
                find_mmproj_for_model(
                    q36,
                    models_root=root,
                    explicit_mmproj=q4_mm,
                    configured_vlm_model=q4_oblit,
                )
            )

            # Scanner pairs Qwen4-OBLITERATED with Qwen4 mmproj, keeps Qwen3.6 vision=False
            scanned = {Path(m["path"]).name: m for m in scan_local_gguf_models(root)}
            self.assertTrue(scanned["Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf"]["vision"])
            self.assertEqual(
                Path(scanned["Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf"]["mmproj_path"]),
                q4_mm,
            )
            self.assertFalse(scanned["Qwen3.6-35B-A3B-Q4_K_M.gguf"]["vision"])

            # Profile dependency validation checks both explicit override and auto-pairing
            checks = {
                c["key"]: c
                for c in validate_profile_dependencies({
                    "models_root": str(root),
                    "planner_model": str(q4_oblit),
                    "vlm_model": str(q4_oblit),
                    "vlm_mmproj_path": str(q4_mm),
                })
            }
            self.assertTrue(checks["vlm_model"]["ok"])
            self.assertTrue(checks["vlm_mmproj_path"]["ok"])
            self.assertIn("mmproj-Qwen4-35B-A3B-BF16.gguf", checks["vlm_model"]["detail"])

            checks_auto = {
                c["key"]: c
                for c in validate_profile_dependencies({
                    "models_root": str(root),
                    "planner_model": str(q4_oblit),
                    "vlm_model": str(q4_oblit),
                    "vlm_mmproj_path": "",
                })
            }
            self.assertTrue(checks_auto["vlm_model"]["ok"])
            self.assertEqual(checks_auto["vlm_mmproj_path"]["detail"], "Auto-pair by folder/family")

    def test_run_presets_skip_critic_and_phase_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            db_path = tmp_p / "presets_test.sqlite"
            profiles_dir = tmp_p / "profiles"
            app = create_app(db_path=db_path, profiles_dir=profiles_dir)
            client = TestClient(app)

            # 1. Built-in presets available via /api/run-presets and /api/health
            r = client.get("/api/run-presets")
            self.assertEqual(r.status_code, 200)
            ids = [p["id"] for p in r.json()["run_presets"]]
            for expected in ("single_prompt_test", "quick_test", "standard_run", "long_refinement", "marathon_run"):
                self.assertIn(expected, ids)

            # 2. Custom preset CRUD persisted into active Settings Profile
            save_r = client.post("/api/run-presets", json={
                "label": "My 3x3 Test",
                "description": "Custom 3x3 exploration",
                "mode": "batch_wave",
                "wave_size": 3,
                "max_waves": 3,
                "target_images": 9,
                "vram_mode": "wave_ping_pong",
                "skip_critic": False,
            })
            self.assertEqual(save_r.status_code, 200)
            saved_id = save_r.json()["saved_preset"]["id"]
            self.assertEqual(saved_id, "my-3x3-test")
            self.assertIn(saved_id, [p["id"] for p in client.get("/api/run-presets").json()["run_presets"]])

            # Built-in preset cannot be deleted
            del_builtin = client.delete("/api/run-presets/single_prompt_test")
            self.assertEqual(del_builtin.status_code, 400)

            # Custom preset can be deleted
            del_custom = client.delete(f"/api/run-presets/{saved_id}")
            self.assertEqual(del_custom.status_code, 200)
            self.assertNotIn(saved_id, [p["id"] for p in client.get("/api/run-presets").json()["run_presets"]])

            # 3. Single Prompt Test with skip_critic=True runs Phase A + B and skips Phase C
            create_r = client.post("/api/campaigns", json={
                "title": "Prompt Smoke",
                "mode": "interactive",
                "brief_domain": "portrait",
                "briefs": ["Studio daylight portrait with natural skin pores"],
                "wave_size": 1,
                "max_waves": 1,
                "target_images": 1,
                "run_preset": "single_prompt_test",
                "skip_critic": True,
                "auto_start": False,
            })
            self.assertEqual(create_r.status_code, 200)
            cid = create_r.json()["campaign_id"]
            camp = create_r.json()["campaign"]
            self.assertTrue(camp["skip_critic"])
            self.assertEqual(camp["run_preset"], "single_prompt_test")

            img_buf = io.BytesIO()
            Image.new("RGB", (64, 64), color=(140, 110, 90)).save(img_buf, format="PNG")
            fake_png = img_buf.getvalue()

            critic_mock = AsyncMock(side_effect=AssertionError("Phase C critic must not run when skip_critic=True"))
            fake_plan = {
                "sections": {"subject": "Young woman in daylight", "lighting": "Soft window light"},
                "prompt_text": "== subject ==\nYoung woman in daylight\n\n== lighting ==\nSoft window light",
                "loras": {"Krea/insta_group/TheLook_Krea2.safetensors": 0.6},
                "width": 1536,
                "height": 1024,
                "steps": 8,
                "sampler": "euler",
                "scheduler": "simple",
                "plan_reason": "Single prompt sanity check",
                "_trace": {"phase": "phase_a_planner", "raw_content": "{}"},
            }
            fake_catalog = {
                "checkpoints": ["Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"],
                "loras": [{
                    "lora_path": "Krea/insta_group/TheLook_Krea2.safetensors",
                    "category": "insta_group",
                    "prior_w": 0.6,
                    "w_min": 0.2,
                    "w_max": 1.0,
                    "span": 0.8,
                    "triggers": [],
                    "notes": "",
                }],
            }

            with (
                patch("refiner_studio.campaign_runner.build_merged_catalog", return_value=fake_catalog),
                patch("refiner_studio.campaign_runner.VRAMOrchestrator.ensure_llm_loaded", return_value={"started": True}),
                patch("refiner_studio.campaign_runner.VRAMOrchestrator.ensure_embed_server", return_value=False),
                patch("refiner_studio.campaign_runner.VRAMOrchestrator.release_vlm_vram", return_value={"unloaded": True}),
                patch("refiner_studio.campaign_runner.VRAMOrchestrator.release_comfy_vram", return_value={"freed": True}),
                patch("refiner_studio.campaign_runner.VLMClient.embed_text", new=AsyncMock(return_value=None)),
                patch("refiner_studio.campaign_runner.VLMClient.plan_initial_config", new=AsyncMock(return_value=fake_plan)),
                patch("refiner_studio.campaign_runner.VLMClient.critique_and_mutate", new=critic_mock),
                patch("refiner_studio.campaign_runner.ComfyUIClient.execute_workflow", new=AsyncMock(return_value=(fake_png, {"prompt_id": "prompt-1", "image_info": {"filename": "test.png"}}))),
            ):
                asyncio.run(app.state.manager._run_campaign(cid))

            self.assertEqual(critic_mock.await_count, 0)
            iters_data = client.get(f"/api/campaigns/{cid}/iterations").json()
            self.assertEqual(iters_data["campaign"]["status"], "completed")
            self.assertEqual(len(iters_data["iterations"]), 1)
            it1 = iters_data["iterations"][0]
            self.assertTrue(it1["raw_trace"]["phase_c_critic"]["skipped"])

            # 4. Promote Single Test -> Quick Test (4) with seed lock & pinned frame LoRAs
            prom1 = client.post(f"/api/campaigns/{cid}/promote", json={
                "target_preset_id": "quick_test",
                "from_iter_id": it1["id"],
                "lock_seed": True,
                "pin_frame_loras": True,
                "auto_start": False,
            })
            self.assertEqual(prom1.status_code, 200)
            c2 = prom1.json()["campaign"]
            self.assertEqual(c2["run_preset"], "quick_test")
            self.assertEqual(c2["wave_size"], 2)
            self.assertEqual(c2["max_waves"], 2)
            self.assertEqual(c2["target_images"], 4)
            self.assertFalse(c2["skip_critic"])
            self.assertEqual(c2["forked_from_campaign_id"], cid)
            self.assertEqual(c2["forked_from_iter_id"], it1["id"])
            self.assertIn("Krea/insta_group/TheLook_Krea2.safetensors", c2["pinned_loras"])

            # 5. Escalate Quick Test -> Long Refinement (25)
            prom2 = client.post(f"/api/campaigns/{c2['id']}/promote", json={
                "target_preset_id": "long_refinement",
                "auto_start": False,
            })
            self.assertEqual(prom2.status_code, 200)
            c3 = prom2.json()["campaign"]
            self.assertEqual(c3["run_preset"], "long_refinement")
            self.assertEqual(c3["wave_size"], 5)
            self.assertEqual(c3["max_waves"], 5)
            self.assertEqual(c3["target_images"], 25)

    def test_ram_warm_ping_pong_and_vision_server_reuse(self) -> None:
        from refiner_studio.vram_orchestrator import VRAMOrchestrator

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_exe = tmp_p / "llama-server.exe"
            fake_gguf = tmp_p / "Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf"
            fake_mm = tmp_p / "mmproj-Qwen4-35B-A3B-BF16.gguf"
            for f in (fake_exe, fake_gguf, fake_mm):
                f.write_bytes(b"stub")

            vram = VRAMOrchestrator(llama_server_exe=fake_exe, models_root=tmp_p, vram_mode="ram_warm_ping_pong")

            # 1. release_comfy_vram keeps RAM cache warm (free_memory=False) in ram_warm_ping_pong
            posted: list[dict] = []

            class _Resp:
                status_code = 200

            class _Client:
                def __init__(self, *a, **kw):
                    pass
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False
                def post(self, url, json=None):
                    posted.append(dict(json or {}))
                    return _Resp()
                def get(self, url):
                    return _Resp()

            with patch("refiner_studio.vram_orchestrator.httpx.Client", _Client):
                r_warm = vram.release_comfy_vram("ram_warm_ping_pong")
                r_strict = vram.release_comfy_vram("wave_ping_pong")
            self.assertTrue(r_warm["freed"])
            self.assertFalse(r_warm["free_memory"])
            self.assertEqual(posted[0], {"unload_models": True, "free_memory": False})
            self.assertEqual(posted[1], {"unload_models": True, "free_memory": True})

            # 2. ensure_llm_loaded(with_vision=False) reuses healthy vision-loaded server of same GGUF
            fake_proc = MagicMock()
            fake_proc.poll.return_value = None
            vram._llm_proc = fake_proc
            vram._llm_model_loaded = str(fake_gguf)
            vram._llm_mmproj_loaded = str(fake_mm)
            vram._llm_with_vision = True
            with patch("refiner_studio.vram_orchestrator.httpx.Client", _Client):
                res = vram.ensure_llm_loaded(fake_gguf, with_vision=False)
            self.assertTrue(res["reused"])
            self.assertTrue(res["reused_vision_for_text"])
            fake_proc.terminate.assert_not_called()
            vram._llm_proc = None

    def test_slm_mutation_guardrails_and_parent_child_diff(self) -> None:
        from refiner_studio.campaign_runner import compute_mutation_diff, enforce_mutation_guardrails

        parent = {
            "id": 15,
            "seed": 12345,
            "steps": 8,
            "sampler": "euler",
            "scheduler": "simple",
            "sections": {
                "subject": "Orig subject",
                "pose": "Orig pose",
                "action": "Orig action",
                "expression": "Orig expr",
                "outfit": "Orig outfit",
                "camera": "Orig cam",
                "lighting": "Orig light",
                "style": "Orig style",
                "scenery": "Orig scenery",
            },
            "prompt_text": "orig",
            "loras": {
                "Krea/RawGirlSpicyV3.safetensors": 0.60,
                "Krea/TheLook.safetensors": 0.50,
            },
        }
        # Aggressive SLM proposal mimicking real Iter #15 -> #16 drift on a locked seed
        proposed = {
            "steps": 14,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "sections": {k: f"Rewritten {k}" for k in parent["sections"]},
            "loras": {
                "Krea/Famegrid.safetensors": 0.85,
                "Krea/Cutifier.safetensors": 0.55,
            },
            "mutation_reason": "Fix gripping fingers and remove dangling strap",
        }
        guarded, notes = enforce_mutation_guardrails(
            parent_iter=parent,
            proposed_mutation=proposed,
            inner_lr=0.20,
            seed_locked=True,
            detected_tags=["missing-fingers"],
        )
        self.assertEqual(guarded["steps"], 8)
        self.assertEqual(guarded["sampler"], "euler")
        self.assertEqual(guarded["scheduler"], "simple")
        # Surgical cap: <= 3 prompt sections changed
        changed_sec = [k for k in parent["sections"] if guarded["sections"][k] != parent["sections"][k]]
        self.assertLessEqual(len(changed_sec), 3)
        # Seed-locked LoRA stability: at most 1 removed and 1 added
        self.assertEqual(len([k for k in parent["loras"] if k not in guarded["loras"]]), 1)
        self.assertEqual(len([k for k in guarded["loras"] if k not in parent["loras"]]), 1)
        self.assertTrue(len(notes) >= 4)

        child = {
            **parent,
            "id": 16,
            "parent_iter_id": 15,
            "seed_locked": True,
            "sections": guarded["sections"],
            "prompt_text": guarded["prompt_text"],
            "loras": guarded["loras"],
            "raw_trace": {"mutation_guardrails_applied": {"mutation_reason": proposed["mutation_reason"], "notes": notes}},
        }
        diff = compute_mutation_diff(parent, child)
        self.assertIsNotNone(diff)
        self.assertEqual(diff["parent_iter_id"], 15)
        self.assertTrue(diff["seed_same"])
        self.assertLessEqual(len(diff["changed_sections"]), 3)
        self.assertEqual(diff["steps_change"], "")
        self.assertEqual(len(diff["loras_added"]), 1)
        self.assertEqual(len(diff["loras_removed"]), 1)
        self.assertEqual(diff["mutation_reason"], proposed["mutation_reason"])

    def test_training_import_parse_score_and_trends(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            archive = tmp_p / "comfy_archive"
            archive.mkdir()

            def _save_comfy_png(path: Path, ckpt: str, lora_w: float, prompt_txt: str, color: tuple[int, int, int]) -> None:
                im = Image.new("RGB", (128, 128), color=color)
                meta = PngImagePlugin.PngInfo()
                graph = {
                    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": ckpt}},
                    "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": r"Krea\insta_group\TheLook.safetensors", "strength_model": lora_w}},
                    "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt_txt}},
                    "4": {"class_type": "KSampler", "inputs": {"steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "seed": 777}},
                }
                meta.add_text("prompt", json.dumps(graph))
                im.save(path, format="PNG", pnginfo=meta)

            _save_comfy_png(
                archive / "krea_good.png",
                "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors",
                0.55,
                "== subject ==\nNatural daylight portrait with crisp pores",
                (120, 140, 160),
            )
            _save_comfy_png(
                archive / "krea_burned.png",
                "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors",
                0.95,
                "== subject ==\nOvercooked plastic portrait",
                (180, 100, 90),
            )
            _save_comfy_png(
                archive / "sdxl_other.png",
                "sdxl_base_1.0.safetensors",
                0.70,
                "SDXL test image",
                (90, 90, 90),
            )
            Image.new("RGB", (64, 64), color=(10, 10, 10)).save(archive / "plain_no_meta.png", format="PNG")

            app = create_app(db_path=tmp_p / "train.sqlite", profiles_dir=tmp_p / "profiles")
            client = TestClient(app)

            # 1. Scan & filter by "krea"
            scan_r = client.post("/api/training/scan", json={
                "folder": str(archive),
                "checkpoint_filter": "krea",
                "recursive": True,
                "max_images": 50,
            })
            self.assertEqual(scan_r.status_code, 200)
            sdata = scan_r.json()
            self.assertEqual(sdata["matched_count"], 2)
            self.assertEqual(sdata["skipped_checkpoint_mismatch"], 1)
            self.assertEqual(sdata["skipped_no_metadata"], 1)

            # 2. Import without auto_start and run training pipeline with mocked VLM critic (0 ComfyUI renders)
            imp_r = client.post("/api/training/import", json={
                "folder": str(archive),
                "checkpoint_filter": "krea",
                "brief_domain": "portrait",
                "run_vlm_scoring": True,
                "auto_start": False,
            })
            self.assertEqual(imp_r.status_code, 200)
            cid = imp_r.json()["campaign_id"]
            items = imp_r.json()["items"]
            self.assertEqual(len(items), 2)

            async def _fake_critique(self_vlm, brief, current_iter, **kwargs):
                w = float((current_iter.get("loras") or {}).get("Krea/insta_group/TheLook.safetensors", 0.5))
                if w >= 0.85:
                    return {
                        "rubric": {"comp": 0.6, "pose": 0.7, "act": 0.7, "tech": 0.42, "style": 0.5},
                        "critique": "Overcooked skin from excessive LoRA weight.",
                        "detected_tags": ["overcooked-lora"],
                        "next_mutation": {},
                        "_trace": {"phase": "phase_c_training_analysis", "raw_content": "{}"},
                    }
                return {
                    "rubric": {"comp": 0.90, "pose": 0.88, "act": 0.89, "tech": 0.91, "style": 0.90},
                    "critique": "Clean natural skin texture at balanced LoRA weight.",
                    "detected_tags": [],
                    "next_mutation": {},
                    "_trace": {"phase": "phase_c_training_analysis", "raw_content": "{}"},
                }

            comfy_guard = AsyncMock(side_effect=AssertionError("ComfyUI must NOT be called during training_import"))
            load_mock = MagicMock(return_value={"started": True, "vision": True})
            release_mock = MagicMock(return_value={"unloaded": True})
            with (
                patch("refiner_studio.campaign_runner.ComfyUIClient.execute_workflow", new=comfy_guard),
                patch("refiner_studio.campaign_runner.VRAMOrchestrator.ensure_embed_server", return_value=False),
                patch("refiner_studio.campaign_runner.VRAMOrchestrator.ensure_llm_loaded", new=load_mock),
                patch("refiner_studio.campaign_runner.VRAMOrchestrator.release_vlm_vram", new=release_mock),
                patch("refiner_studio.campaign_runner.VLMClient.embed_text", new=AsyncMock(return_value=None)),
                patch("refiner_studio.campaign_runner.VLMClient.critique_and_mutate", new=_fake_critique),
            ):
                asyncio.run(app.state.manager._run_training_import(cid, items, run_vlm_scoring=True))

            self.assertEqual(comfy_guard.await_count, 0)
            self.assertEqual(load_mock.call_count, 1)
            self.assertEqual(release_mock.call_count, 1)

            # 3. Verify Good vs Bad trends + burn alert + suggested_skill_feedback
            tr_r = client.get(f"/api/campaigns/{cid}/trends")
            self.assertEqual(tr_r.status_code, 200)
            tr = tr_r.json()
            self.assertEqual(tr["total_frames"], 2)
            self.assertEqual(tr["good_count"], 1)
            self.assertEqual(tr["bad_count"], 1)
            self.assertTrue(any(b["short_name"] == "TheLook.safetensors" and b["burn_alert"] for b in tr["burn_alerts"]))
            self.assertTrue(any(d["tag"] == "overcooked-lora" for d in tr["top_defect_tags"]))
            self.assertIn("TheLook.safetensors", tr["suggested_skill_feedback"])

            # 4. Re-scanning skips already-imported PNGs as duplicates
            rescan = client.post("/api/training/scan", json={"folder": str(archive), "checkpoint_filter": "krea"}).json()
            self.assertEqual(rescan["matched_count"], 0)
            self.assertEqual(rescan["skipped_duplicate"], 2)

    def test_routes_static_headers_and_concurrency_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = create_app(db_path=tmp_path / "test.sqlite", profiles_dir=tmp_path / "profiles")
            client = TestClient(app)

            # 1. Favicon GET & HEAD return 200 (no 404)
            fav_get = client.get("/favicon.ico")
            fav_head = client.head("/favicon.ico")
            self.assertEqual(fav_get.status_code, 200)
            self.assertEqual(fav_head.status_code, 200)

            # 2. index.html references canonical /static/js/main.js without ?v= mismatch, and JS serves no-cache
            html_r = client.get("/")
            self.assertEqual(html_r.status_code, 200)
            self.assertIn('src="/static/js/main.js"', html_r.text)
            self.assertNotIn('src="/static/js/main.js?', html_r.text)

            js_r = client.get("/static/js/main.js")
            self.assertEqual(js_r.status_code, 200)
            self.assertEqual(js_r.headers.get("cache-control"), "no-cache")

            # 3. HEAD /api/media/{iter_id}/{kind} returns 200 (not 405)
            cid = app.state.db.create_campaign({
                "title": "Media Head Test",
                "briefs": ["a cute cat"],
                "run_dir": str(tmp_path / "run_media"),
            })
            thumb_p = tmp_path / "run_media" / "thumb.jpg"
            thumb_p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (64, 64), (30, 120, 200)).save(thumb_p, format="JPEG")
            iid = app.state.db.insert_iteration({
                "campaign_id": cid,
                "lineage_id": "L01",
                "brief": "a cute cat",
                "prompt_text": "a cute cat",
                "thumb_path": str(thumb_p),
                "image_path": str(thumb_p),
            })
            head_r = client.head(f"/api/media/{iid}/thumb")
            self.assertEqual(head_r.status_code, 200)

            # 4. /api/health?include_models=false succeeds and omits local_models
            with (
                patch.object(app.state.vram, "get_gpu_stats", return_value={"available": True, "used_mb": 500, "total_mb": 16000, "free_mb": 15500}),
                patch.object(app.state.vram, "check_comfy_health", return_value={"online": False}),
                patch.object(app.state.vram, "check_llama_health", return_value={"online": False, "binary_ok": True}),
            ):
                hr = client.get("/api/health?include_models=false")
                self.assertEqual(hr.status_code, 200)
                self.assertNotIn("local_models", hr.json())

            # 5. Active-campaign concurrency guard returns 409 Conflict + VRAMOrchestrator has locks
            fake_task = MagicMock()
            fake_task.done.return_value = False
            app.state.manager._tasks[cid] = fake_task
            try:
                dup = client.post("/api/campaigns", json={
                    "title": "Blocked Concurrent Run",
                    "briefs": ["a cute cat"],
                    "auto_start": True,
                })
                self.assertEqual(dup.status_code, 409)
                with self.assertRaises(RuntimeError):
                    app.state.manager.start_campaign_background(cid + 1)
            finally:
                app.state.manager._tasks.pop(cid, None)

            vram = VRAMOrchestrator()
            self.assertTrue(hasattr(vram, "_llm_lock"))
            self.assertTrue(hasattr(vram, "_embed_lock"))

    def test_vlm_reasoning_budget_retry_and_vram_release_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = create_app(db_path=tmp_path / "retry.sqlite", profiles_dir=tmp_path / "profiles")
            logged: list[dict[str, object]] = []

            def _log(rec: dict[str, object]) -> int:
                logged.append(rec)
                return len(logged)

            vlm = VLMClient(call_logger=_log)

            # 1. Truncated JSON on attempt 1 -> automatic retry with reasoning_budget=0 succeeds
            trunc_resp = MagicMock()
            trunc_resp.status_code = 200
            trunc_resp.json.return_value = {
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "reasoning_content": "Long reasoning...",
                        "content": '{"sections": {"subject": "unterminated string',
                    },
                }],
                "usage": {"prompt_tokens": 500, "completion_tokens": 8192},
                "timings": {"predicted_per_second": 75.0},
            }
            ok_resp = MagicMock()
            ok_resp.status_code = 200
            ok_resp.json.return_value = {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "reasoning_content": "",
                        "content": '{"sections": {"subject": "clean prompt"}, "loras": {}}',
                    },
                }],
                "usage": {"prompt_tokens": 500, "completion_tokens": 120},
                "timings": {"predicted_per_second": 78.0},
            }
            sent_bodies: list[dict[str, object]] = []

            async def _fake_post(url: str, json: dict[str, object]):
                sent_bodies.append(json)
                return trunc_resp if len(sent_bodies) == 1 else ok_resp

            mock_http = AsyncMock()
            mock_http.post.side_effect = _fake_post
            mock_ctx = AsyncMock()
            mock_ctx.__aenter__.return_value = mock_http
            mock_ctx.__aexit__.return_value = False

            async def _run_retry():
                with patch("refiner_studio.vlm_client.httpx.AsyncClient", return_value=mock_ctx):
                    return await vlm._chat_json_with_trace(
                        "SYS",
                        "USR",
                        model_override="Qwen4-test.gguf",
                        temperature=0.72,
                        phase="phase_a_planner",
                        retry_on_truncation=True,
                    )

            parsed, trace = asyncio.run(_run_retry())
            self.assertEqual(parsed["sections"]["subject"], "clean prompt")
            self.assertEqual(len(sent_bodies), 2)
            self.assertEqual(sent_bodies[0]["reasoning_budget"], 1536)
            self.assertEqual(sent_bodies[1]["reasoning_budget"], 0)
            self.assertLessEqual(float(sent_bodies[1]["temperature"]), 0.25)
            self.assertIn("retried_with_reasoning_budget_0", trace["parse_warnings"])
            self.assertEqual(len(logged), 2)
            self.assertEqual(logged[0]["status"], "error")
            self.assertEqual(logged[1]["status"], "ok")

            # 2. Campaign error path releases LLM VRAM cleanly
            cid = app.state.db.create_campaign({
                "title": "Error VRAM Release Test",
                "briefs": ["test prompt"],
                "wave_size": 1,
                "max_waves": 1,
                "target_images": 1,
                "run_dir": str(tmp_path / "run_err"),
            })
            release_mock = MagicMock(return_value={"unloaded": True})
            with (
                patch.object(app.state.vram, "ensure_embed_server", return_value=False),
                patch.object(app.state.vram, "ensure_llm_loaded", return_value={"started": True}),
                patch.object(app.state.vram, "release_vlm_vram", new=release_mock),
                patch("refiner_studio.campaign_runner.VLMClient.embed_text", new=AsyncMock(return_value=None)),
                patch("refiner_studio.campaign_runner.VLMClient.plan_initial_config", new=AsyncMock(side_effect=RuntimeError("boom"))),
            ):
                asyncio.run(app.state.manager._run_campaign(cid))

            self.assertGreaterEqual(release_mock.call_count, 1)
            self.assertEqual(app.state.db.get_campaign(cid)["status"], "error")

            # 3. Verify VRAMOrchestrator passes CLI --reasoning-budget & --reasoning-budget-message (and honors overrides)
            fake_exe = tmp_path / "llama-server.exe"
            fake_gguf = tmp_path / "Qwen4-test.gguf"
            fake_exe.write_bytes(b"exe")
            fake_gguf.write_bytes(b"gguf")
            vram_cli = VRAMOrchestrator(llama_server_exe=fake_exe, models_root=tmp_path)
            spawned_cmds: list[list[str]] = []

            class _DummyProc:
                returncode = None
                def poll(self):
                    return None
                def terminate(self):
                    return None
                def wait(self, timeout=None):
                    return 0

            def _fake_popen(cmd, **kwargs):
                spawned_cmds.append(list(cmd))
                return _DummyProc()

            ok_health = MagicMock()
            ok_health.status_code = 200
            mock_sync_client = MagicMock()
            mock_sync_client.__enter__.return_value.get.return_value = ok_health

            with (
                patch("refiner_studio.vram_orchestrator.subprocess.Popen", side_effect=_fake_popen),
                patch("refiner_studio.vram_orchestrator.httpx.Client", return_value=mock_sync_client),
            ):
                vram_cli.ensure_llm_loaded(fake_gguf, with_vision=False)
                self.assertIn("--reasoning-budget", spawned_cmds[-1])
                self.assertEqual(spawned_cmds[-1][spawned_cmds[-1].index("--reasoning-budget") + 1], "1536")
                self.assertIn("--reasoning-budget-message", spawned_cmds[-1])
                self.assertEqual(
                    spawned_cmds[-1][spawned_cmds[-1].index("--reasoning-budget-message") + 1],
                    "I have to answer now.",
                )

                # User override in llama_extra_flags must not be duplicated
                vram_cli.release_vlm_vram("wave_ping_pong")
                vram_cli.llama_extra_flags = "--fit-target 512 --reasoning-budget 512"
                vram_cli.ensure_llm_loaded(fake_gguf, with_vision=False)
                self.assertEqual(spawned_cmds[-1].count("--reasoning-budget"), 1)
                self.assertEqual(spawned_cmds[-1][spawned_cmds[-1].index("--reasoning-budget") + 1], "512")
                vram_cli.shutdown_all()

    def test_off_prompt_good_tag_and_retrieval_routing(self) -> None:
        from refiner_studio.campaign_runner import analyze_campaign_trends
        from refiner_studio.vlm_client import VLMClient

        # 1. Taxonomy & Eq 2: zero defect penalty
        self.assertIn("off-prompt-good", TAG_TAXONOMY)
        self.assertEqual(TAG_TAXONOMY["off-prompt-good"]["hotkey"], "O")
        self.assertEqual(TAG_TAXONOMY["off-prompt-good"]["severity"], 0.0)
        eff = compute_effective_utility(0.45, human_rating=9, tags=["off-prompt-good"])
        self.assertAlmostEqual(eff.defect_penalty, 0.0, places=6)
        self.assertGreater(eff.effective_q, 0.72)

        # 2. Good vs Bad Trends treats high-rated off-prompt-good as Good (not defective)
        trends = analyze_campaign_trends([
            {
                "id": 1,
                "effective_q": 0.88,
                "human_rating": 9,
                "tags": ["off-prompt-good"],
                "loras": {"Krea/style.safetensors": 0.8},
            }
        ])
        self.assertEqual(trends["good_count"], 1)
        self.assertEqual(trends["bad_count"], 0)

        # 3. Eq 5 Retrieval: excluded from Exploit (positive_exemplars), routed to Explore with tags & notes
        pool = [
            {
                "id": 101,
                "brief": "studio portrait moody lighting",
                "prompt_text": "== subject == portrait moody lighting",
                "checkpoint": "krea2.safetensors",
                "loras": {"Krea/style.safetensors": 0.8},
                "effective_q": 0.94,
                "tags": ["off-prompt-good"],
                "human_notes": "Diverged from pose, great skin and lighting",
                "seed": 1,
                "width": 1024,
                "height": 1024,
                "sampler": "euler",
                "scheduler": "simple",
                "steps": 8,
            },
            {
                "id": 102,
                "brief": "studio portrait moody lighting",
                "prompt_text": "== subject == portrait moody lighting exact match",
                "checkpoint": "krea2.safetensors",
                "loras": {"Krea/exact.safetensors": 0.75},
                "effective_q": 0.88,
                "tags": ["great-pose"],
                "human_notes": "Nailed the brief",
                "seed": 2,
                "width": 1024,
                "height": 1024,
                "sampler": "euler",
                "scheduler": "simple",
                "steps": 8,
            },
        ]
        bundle = retrieve_exemplars_and_fixes(
            query_lex_ranks={101: 1, 102: 2},
            query_vec=None,
            pool=pool,
            target_checkpoint="krea2.safetensors",
        )
        pos_ids = [e["id"] for e in bundle.positive_exemplars]
        self.assertEqual(pos_ids, [102])
        self.assertEqual(bundle.positive_exemplars[0]["human_notes"], "Nailed the brief")
        self.assertIsNotNone(bundle.explore_exemplar)
        self.assertEqual(bundle.explore_exemplar["id"], 101)
        self.assertIn("off-prompt-good", bundle.explore_exemplar["tags"])
        self.assertIn("great skin", bundle.explore_exemplar["human_notes"])

        # 4. VLMClient Phase A planner formats off-prompt-good explore exemplar with aesthetic-only caveat
        captured_user_prompts: list[str] = []

        async def _fake_chat(sys_prompt, user_content, **kwargs):
            captured_user_prompts.append(str(user_content))
            return ({"sections": {"subject": "test"}, "loras": {}, "width": 1024, "height": 1024, "steps": 8}, {"parse_warnings": []})

        vlm = VLMClient()
        with patch.object(vlm, "_chat_json_with_trace", side_effect=_fake_chat):
            asyncio.run(
                vlm.plan_initial_config(
                    brief="studio portrait moody lighting",
                    brief_domain="general",
                    catalog={"loras": []},
                    retrieval_bundle=bundle.to_dict(),
                )
            )
        self.assertEqual(len(captured_user_prompts), 1)
        self.assertIn("AESTHETIC EXEMPLAR (OFF-PROMPT GOOD", captured_user_prompts[0])
        self.assertIn("borrow LoRA/style balance only", captured_user_prompts[0])
        self.assertIn("human_note='Nailed the brief'", captured_user_prompts[0])
        self.assertIn("human_note='Diverged from pose, great skin and lighting'", captured_user_prompts[0])

    def test_campaign_manager_safe_delete_and_runs_dir_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_app(db_path=tmp_dir / "mgr.sqlite", profiles_dir=tmp_dir / "profiles")
            client = TestClient(app)
            db: RefinerDB = app.state.db
            manager = app.state.manager

            # 1. Pytest runs_dir isolation: automatically scoped inside tmp_dir / "runs"
            self.assertEqual(app.state.runs_dir.resolve(), (tmp_dir / "runs").resolve())
            c1_resp = client.post("/api/campaigns", json={
                "title": "Parent Campaign",
                "briefs": ["portrait by window"],
                "checkpoint": "krea2.safetensors",
                "auto_start": False,
            })
            self.assertEqual(c1_resp.status_code, 200)
            c1_id = c1_resp.json()["campaign_id"]
            c1_dir = Path(c1_resp.json()["run_dir"]).resolve()
            self.assertIn((tmp_dir / "runs").resolve(), c1_dir.parents)
            (c1_dir / "dummy.png").write_bytes(b"PNGDATA" * 100)

            # Create iteration + llm_call + external source PNG (simulating training_import)
            ext_archive = tmp_dir / "external_comfy"
            ext_archive.mkdir(parents=True, exist_ok=True)
            ext_png = ext_archive / "keep_me.png"
            ext_png.write_bytes(b"EXT_ORIG_PNG")

            i1 = db.insert_iteration({
                "campaign_id": c1_id,
                "lineage_id": "L01",
                "iter_index": 1,
                "brief": "portrait by window",
                "prompt_text": "== subject == portrait",
                "checkpoint": "krea2.safetensors",
                "loras": {"Krea/style.safetensors": 0.85},
                "effective_q": 0.90,
                "image_path": str(ext_png),
            })
            db.insert_llm_call({
                "campaign_id": c1_id,
                "phase": "phase_a_planner",
                "model": "qwen4",
                "status": "ok",
            })
            manager.recompute_materialized_lora_stats("krea2.safetensors")

            # Fork child campaign referencing parent campaign & iteration
            f_resp = client.post(f"/api/campaigns/{c1_id}/fork", json={
                "title": "Child Fork",
                "from_iter_id": i1,
                "auto_start": False,
            })
            self.assertEqual(f_resp.status_code, 200)
            c2_id = f_resp.json()["campaign_id"]
            i2 = db.insert_iteration({
                "campaign_id": c2_id,
                "lineage_id": "L02",
                "iter_index": 1,
                "parent_iter_id": i1,
                "brief": "portrait by window",
                "prompt_text": "== subject == portrait fork",
                "checkpoint": "krea2.safetensors",
                "effective_q": 0.70,
            })

            # Empty/failed campaign for prune-empty
            c3_resp = client.post("/api/campaigns", json={
                "title": "Empty Failed Run",
                "briefs": ["empty"],
                "auto_start": False,
            })
            c3_id = c3_resp.json()["campaign_id"]
            db.update_campaign(c3_id, status="error")

            # Preview deletion of parent campaign detects detached child & disk bytes
            prev = client.post("/api/campaigns/delete-preview", json={"campaign_ids": [c1_id]})
            self.assertEqual(prev.status_code, 200)
            self.assertGreater(prev.json()["estimated_freed_bytes"], 0)
            self.assertEqual([d["id"] for d in prev.json()["detached_children"]], [c2_id])

            # Delete parent campaign -> cascades iterations/llm_calls/FTS5, detaches child, removes run_dir, preserves external PNG
            del_resp = client.delete(f"/api/campaigns/{c1_id}")
            self.assertEqual(del_resp.status_code, 200)
            self.assertEqual(del_resp.json()["deleted_ids"], [c1_id])
            self.assertFalse(c1_dir.exists())
            self.assertTrue(ext_png.exists())
            self.assertIsNone(db.get_campaign(c1_id))
            self.assertIsNone(db.get_iteration(i1))
            self.assertEqual(len(db.list_llm_calls(campaign_id=c1_id)), 0)
            # Child fork survives with unlinked foreign references
            c2_after = db.get_campaign(c2_id)
            self.assertIsNotNone(c2_after)
            self.assertIsNone(c2_after["forked_from_campaign_id"])
            self.assertIsNone(c2_after["forked_from_iter_id"])
            self.assertIsNone(db.get_iteration(i2)["parent_iter_id"])
            # FTS5 no longer finds deleted iteration
            fts_ids = [rid for rid, _ in db.search_fts_bm25("portrait")]
            self.assertNotIn(i1, fts_ids)
            self.assertIn(i2, fts_ids)

            # Prune empty/failed dry-run then execute
            prune_dry = client.post("/api/campaigns/prune-empty", json={"dry_run": True})
            self.assertEqual(prune_dry.status_code, 200)
            self.assertIn(c3_id, prune_dry.json()["campaign_ids"])
            self.assertNotIn(c2_id, prune_dry.json()["campaign_ids"])

            prune_exec = client.post("/api/campaigns/prune-empty", json={"dry_run": False})
            self.assertEqual(prune_exec.status_code, 200)
            self.assertIn(c3_id, prune_exec.json()["deleted_ids"])
            self.assertIsNone(db.get_campaign(c3_id))
            self.assertIsNotNone(db.get_campaign(c2_id))

            # Active live campaign deletion is blocked with 409
            async def _check_live_block() -> None:
                t = asyncio.create_task(asyncio.sleep(10))
                manager._tasks[c2_id] = t
                try:
                    r409 = client.delete(f"/api/campaigns/{c2_id}")
                    self.assertEqual(r409.status_code, 409)
                finally:
                    t.cancel()
                    manager._tasks.pop(c2_id, None)
                    try:
                        await t
                    except asyncio.CancelledError:
                        pass

            asyncio.run(_check_live_block())

    def test_mid_run_nudge_override_and_steer_continue_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_app(db_path=tmp_dir / "steer.sqlite", profiles_dir=tmp_dir / "profiles")
            client = TestClient(app)
            db: RefinerDB = app.state.db
            manager = app.state.manager

            # Create a dummy PNG for ComfyUI render mock
            img = Image.new("RGB", (64, 64), color=(120, 80, 90))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            dummy_png = buf.getvalue()

            # --- Part A: Mid-run Send Nudge overrides stale next_plan on Wave 2 ---
            c_nudge = client.post("/api/campaigns", json={
                "title": "Nudge Override Test",
                "mode": "interactive",
                "wave_size": 1,
                "max_waves": 2,
                "target_images": 2,
                "briefs": ["Studio portrait moody light"],
                "checkpoint": "krea2.safetensors",
                "skip_critic": False,
                "auto_start": False,
            }).json()["campaign_id"]

            critique_calls: list[dict] = []

            async def _mock_plan(*args, **kwargs):
                return {
                    "sections": {"subject": "woman", "pose": "standing", "lighting": "bright"},
                    "prompt_text": "== subject ==\nwoman\n== pose ==\nstanding\n== lighting ==\nbright",
                    "loras": {},
                    "width": 1024,
                    "height": 1024,
                    "steps": 8,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "_trace": {},
                }

            async def _mock_critique(*args, **kwargs):
                critique_calls.append(dict(kwargs))
                # After Wave 1 critic runs, inject a live nudge before Wave 2 starts
                if len(critique_calls) == 1:
                    manager.nudge_campaign(c_nudge, "drop camera lower and warm sunset lighting")
                return {
                    "rubric": {"comp": 0.72, "pose": 0.75, "act": 0.65, "tech": 0.70, "style": 0.68},
                    "critique": "Applied mutation",
                    "detected_tags": [],
                    "next_mutation": {
                        "sections": {"subject": "woman", "pose": "standing", "lighting": "warm sunset"},
                        "prompt_text": "== subject ==\nwoman\n== pose ==\nstanding\n== lighting ==\nwarm sunset",
                        "loras": {},
                        "steps": 8,
                        "sampler": "euler",
                        "scheduler": "simple",
                        "mutation_reason": "Applied live nudge",
                    },
                    "_trace": {},
                }

            with (
                patch.object(manager.vram, "ensure_embed_server", return_value=False),
                patch.object(manager.vram, "ensure_llm_loaded", return_value={"started": True}),
                patch.object(manager.vram, "release_vlm_vram", return_value={"unloaded": True}),
                patch.object(manager.vram, "release_comfy_vram", return_value={"freed": True}),
                patch("refiner_studio.campaign_runner.build_merged_catalog", return_value={"loras": [], "checkpoints": ["krea2.safetensors"], "comfy_live": False}),
                patch("refiner_studio.campaign_runner.load_or_import_base_workflow", return_value={"1": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 8, "cfg": 1.0}}}),
                patch("refiner_studio.campaign_runner.patch_and_validate_workflow", side_effect=lambda g, p, **kw: (g, {"cfg": 1.0, **p}, [])),
                patch("refiner_studio.campaign_runner.VLMClient.embed_text", new=AsyncMock(return_value=None)),
                patch("refiner_studio.campaign_runner.VLMClient.plan_initial_config", new=AsyncMock(side_effect=_mock_plan)),
                patch("refiner_studio.campaign_runner.VLMClient.critique_and_mutate", new=AsyncMock(side_effect=_mock_critique)),
                patch("refiner_studio.campaign_runner.ComfyUIClient.execute_workflow", new=AsyncMock(return_value=(dummy_png, {"elapsed": 0.1}))),
            ):
                asyncio.run(manager._run_campaign(c_nudge))

            # Wave 1 Phase C (call 0) + Wave 2 Phase A nudge override (call 1) + Wave 2 Phase C (call 2)
            self.assertGreaterEqual(len(critique_calls), 3)
            self.assertIn("drop camera lower", critique_calls[1].get("human_notes", ""))
            iters_nudge = db.list_iterations(campaign_id=c_nudge)
            self.assertEqual(len(iters_nudge), 2)
            self.assertTrue((iters_nudge[0].get("retrieval_audit") or {}).get("nudge_override"))

            # --- Part B: In-place Steer & Render Next (+1) on completed single-image campaign ---
            c_live = client.post("/api/campaigns", json={
                "title": "Single Live Test",
                "mode": "interactive",
                "wave_size": 1,
                "max_waves": 1,
                "target_images": 1,
                "briefs": ["Portrait by neon sign"],
                "checkpoint": "krea2.safetensors",
                "skip_critic": True,
                "auto_start": False,
            }).json()["campaign_id"]
            run_dir = Path(db.get_campaign(c_live)["run_dir"])
            thumb_p = run_dir / "w01_L01_i01.thumb.jpg"
            img.save(thumb_p, format="JPEG")
            db.create_wave(c_live, 1, phase="completed")
            i1 = db.insert_iteration({
                "campaign_id": c_live,
                "lineage_id": f"c{c_live}_L01",
                "iter_index": 1,
                "brief": "Portrait by neon sign",
                "prompt_text": "== subject ==\nred-haired woman\n== pose ==\nlooking left\n== scenery ==\nrainy alley",
                "sections": {"subject": "red-haired woman", "pose": "looking left", "scenery": "rainy alley"},
                "checkpoint": "krea2.safetensors",
                "loras": {"Krea/base.safetensors": 0.8},
                "seed": 424242,
                "width": 1024,
                "height": 1024,
                "thumb_path": str(thumb_p),
                "image_path": str(thumb_p),
            })
            db.update_campaign(c_live, status="completed")

            steer_calls: list[dict] = []

            async def _mock_steer_mut(*args, **kwargs):
                steer_calls.append(dict(kwargs))
                return {
                    "rubric": {"comp": 0.8, "pose": 0.8, "act": 0.8, "tech": 0.8, "style": 0.8},
                    "critique": "Steered",
                    "detected_tags": [],
                    "next_mutation": {
                        # Deliberately try to overwrite subject so keep_sections guardrail gets verified!
                        "sections": {"subject": "blonde man", "pose": "arms crossed", "scenery": "rainy alley"},
                        "prompt_text": "== subject ==\nblonde man\n== pose ==\narms crossed\n== scenery ==\nrainy alley",
                        "loras": {"Krea/base.safetensors": 0.8},
                        "steps": 8,
                        "sampler": "euler",
                        "scheduler": "simple",
                        "mutation_reason": "Changed pose per human steer",
                    },
                    "_trace": {},
                }

            mock_cat = {
                "loras": [
                    {"lora_path": "Krea/base.safetensors", "prior_w": 0.8, "w_min": 0.2, "w_max": 1.2, "span": 1.0, "category": "general"},
                    {"lora_path": "Krea/neon_glow.safetensors", "prior_w": 0.7, "w_min": 0.2, "w_max": 1.2, "span": 1.0, "category": "style"},
                ],
                "checkpoints": ["krea2.safetensors"],
                "comfy_live": False,
            }

            with (
                patch.object(manager.vram, "ensure_embed_server", return_value=False),
                patch.object(manager.vram, "ensure_llm_loaded", return_value={"started": True}),
                patch.object(manager.vram, "release_vlm_vram", return_value={"unloaded": True}),
                patch.object(manager.vram, "release_comfy_vram", return_value={"freed": True}),
                patch("refiner_studio.app.build_merged_catalog", return_value=mock_cat),
                patch("refiner_studio.campaign_runner.build_merged_catalog", return_value=mock_cat),
                patch("refiner_studio.campaign_runner.load_or_import_base_workflow", return_value={"1": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 8, "cfg": 1.0}}}),
                patch("refiner_studio.campaign_runner.patch_and_validate_workflow", side_effect=lambda g, p, **kw: (g, {"cfg": 1.0, **p}, [])),
                patch("refiner_studio.campaign_runner.VLMClient.embed_text", new=AsyncMock(return_value=None)),
                patch("refiner_studio.campaign_runner.VLMClient.critique_and_mutate", new=AsyncMock(side_effect=_mock_steer_mut)),
                patch("refiner_studio.campaign_runner.ComfyUIClient.execute_workflow", new=AsyncMock(return_value=(dummy_png, {"elapsed": 0.1}))),
            ):
                # Plan without background loop first to check API response, then execute _run_campaign synchronously
                sc_resp = client.post(f"/api/campaigns/{c_live}/steer-continue", json={
                    "instruction": "keep character & alley, cross arms, add neon_glow",
                    "from_iter_id": i1,
                    "lock_seed": True,
                    "keep_sections": ["subject", "scenery"],
                    "change_sections": ["pose"],
                    "inject_loras": ["neon_glow:0.65"],
                    "auto_start": False,
                })
                self.assertEqual(sc_resp.status_code, 200)
                sc_data = sc_resp.json()
                self.assertEqual(sc_data["campaign_id"], c_live)
                self.assertEqual(sc_data["wave_index"], 2)
                self.assertEqual(sc_data["iter_index"], 2)
                self.assertEqual(sc_data["inject_loras"], {"Krea/neon_glow.safetensors": 0.65})

                task_def = manager.build_steer_continue_task(
                    campaign_id=c_live,
                    source_iter=db.get_iteration(i1),
                    instruction="keep character & alley, cross arms, add neon_glow",
                    lock_seed=True,
                    keep_sections=["subject", "scenery"],
                    change_sections=["pose"],
                    inject_loras=sc_data["inject_loras"],
                )
                asyncio.run(
                    manager._run_campaign(
                        c_live,
                        round_tasks=[task_def],
                        start_wave_index=2,
                        run_wave_count=1,
                        initial_rendered_total=1,
                        skip_critic_override=True,
                    )
                )

            # Verify appended IN-PLACE inside the same campaign & lineage, preserving KEEP sections & injecting LoRA
            all_iters = db.list_iterations(campaign_id=c_live)
            self.assertEqual(len(all_iters), 2)
            child = max(all_iters, key=lambda x: x["id"])
            self.assertEqual(child["parent_iter_id"], i1)
            self.assertEqual(child["lineage_id"], f"c{c_live}_L01")
            self.assertEqual(child["iter_index"], 2)
            self.assertEqual(child["seed"], 424242)
            self.assertTrue(child["seed_locked"])
            self.assertEqual(child["sections"]["subject"], "red-haired woman")  # preserved verbatim by KEEP guardrail!
            self.assertEqual(child["sections"]["pose"], "arms crossed")
            self.assertAlmostEqual(child["loras"]["Krea/neon_glow.safetensors"], 0.65, places=3)

            # --- Part C: Multi-variant x Multi-wave in-place extension with blank instruction ---
            ext_resp = client.post(f"/api/campaigns/{c_live}/steer-continue", json={
                "instruction": "",
                "from_iter_id": child["id"],
                "variants": 3,
                "waves": 2,
                "lock_seed": True,
                "auto_start": False,
            })
            self.assertEqual(ext_resp.status_code, 200)
            ext_data = ext_resp.json()
            self.assertEqual(ext_data["campaign_id"], c_live)
            self.assertEqual(ext_data["variants"], 3)
            self.assertEqual(ext_data["waves"], 2)
            self.assertEqual(ext_data["task_count"], 3)
            self.assertEqual(ext_data["added_images"], 6)
            self.assertEqual(ext_data["wave_index"], 3)
            self.assertEqual(ext_data["campaign"]["max_waves"], 4)
            self.assertEqual(ext_data["campaign"]["target_images"], 8)
            ext_tasks, eff_lock = manager.build_steer_continue_tasks(
                campaign_id=c_live,
                source_iter=child,
                instruction="",
                variants=3,
                lock_seed=True,
            )
            self.assertEqual(len(ext_tasks), 3)
            self.assertTrue(eff_lock)
            self.assertEqual(ext_tasks[0]["lineage_id"], child["lineage_id"])
            self.assertTrue(ext_tasks[0]["seed_locked"])
            self.assertFalse(ext_tasks[1]["seed_locked"])
            self.assertNotEqual(ext_tasks[1]["lineage_id"], child["lineage_id"])

    def test_directed_pivot_and_anti_pattern_notes(self) -> None:
        from refiner_studio.vlm_client import VLMClient

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_app(db_path=tmp_dir / "pivot.sqlite", profiles_dir=tmp_dir / "profiles")
            client = TestClient(app)
            db: RefinerDB = app.state.db

            # 1. Anti-pattern human_notes flow into Eq 5 retrieval and Phase A prompt
            pool = [
                {
                    "id": 201,
                    "brief": "beach sunset portrait",
                    "prompt_text": "== subject == beach sunset",
                    "checkpoint": "krea2.safetensors",
                    "loras": {"Krea/overcook.safetensors": 1.1},
                    "effective_q": 0.22,
                    "tags": ["overcooked-lora"],
                    "human_notes": "Background sky turned plastic and washed out",
                    "seed": 11,
                    "width": 1024,
                    "height": 1024,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "steps": 8,
                }
            ]
            bundle = retrieve_exemplars_and_fixes(
                query_lex_ranks={201: 1},
                query_vec=None,
                pool=pool,
                target_checkpoint="krea2.safetensors",
            )
            self.assertIsNotNone(bundle.anti_pattern)
            self.assertEqual(bundle.anti_pattern["human_notes"], "Background sky turned plastic and washed out")

            captured_prompts: list[str] = []

            async def _fake_chat(sys_prompt, user_content, **kwargs):
                captured_prompts.append(str(user_content))
                return ({"sections": {"subject": "test"}, "loras": {}, "width": 1024, "height": 1024, "steps": 8}, {"parse_warnings": []})

            vlm = VLMClient()
            with patch.object(vlm, "_chat_json_with_trace", side_effect=_fake_chat):
                asyncio.run(
                    vlm.plan_initial_config(
                        brief="beach sunset portrait",
                        brief_domain="general",
                        catalog={"loras": []},
                        retrieval_bundle=bundle.to_dict(),
                    )
                )
            self.assertIn("AVOID ANTI-PATTERN", captured_prompts[0])
            self.assertIn("Background sky turned plastic and washed out", captured_prompts[0])

            # 2. Directed Pivot endpoint: auto-unlocks seed on pose/action change & resolves short-name LoRAs
            cid = client.post("/api/campaigns", json={
                "title": "Base Campaign",
                "briefs": ["Woman in cozy cafe"],
                "checkpoint": "krea2.safetensors",
                "auto_start": False,
            }).json()["campaign_id"]
            iid = db.insert_iteration({
                "campaign_id": cid,
                "lineage_id": "L01",
                "iter_index": 1,
                "brief": "Woman in cozy cafe",
                "prompt_text": "== subject ==\nwoman\n== pose ==\nsitting\n== scenery ==\ncafe",
                "sections": {"subject": "woman", "pose": "sitting", "scenery": "cafe"},
                "checkpoint": "krea2.safetensors",
                "loras": {"Krea/base.safetensors": 0.75},
                "seed": 77777,
            })

            mock_cat = {
                "loras": [
                    {"lora_path": "Krea/base.safetensors", "prior_w": 0.75, "w_min": 0.2, "w_max": 1.2, "span": 1.0, "category": "general"},
                    {"lora_path": "Krea/cinematic_light.safetensors", "prior_w": 0.65, "w_min": 0.2, "w_max": 1.2, "span": 1.0, "category": "style"},
                ],
                "checkpoints": ["krea2.safetensors"],
                "comfy_live": False,
            }

            with patch("refiner_studio.app.build_merged_catalog", return_value=mock_cat):
                # Pose pivot with lock_seed=None -> auto-unlocks seed
                p1 = client.post("/api/reviews/directed-pivot", json={
                    "from_iter_id": iid,
                    "instruction": "Keep woman and cafe identical, stand up waving, add cinematic_light",
                    "variants": 2,
                    "max_waves": 2,
                    "keep_sections": ["subject", "scenery"],
                    "change_sections": ["pose", "action"],
                    "inject_loras": ["cinematic_light"],
                    "auto_start": False,
                })
                self.assertEqual(p1.status_code, 200)
                d1 = p1.json()
                self.assertFalse(d1["seed_locked"])
                self.assertEqual(d1["keep_sections"], ["subject", "scenery"])
                self.assertEqual(d1["change_sections"], ["pose", "action"])
                self.assertEqual(d1["inject_loras"], {"Krea/cinematic_light.safetensors": 0.65})
                self.assertEqual(d1["task_count"], 2)

                # Lighting-only pivot with lock_seed=None -> keeps seed locked
                p2 = client.post("/api/reviews/directed-pivot", json={
                    "from_iter_id": iid,
                    "instruction": "Warm golden hour window light",
                    "variants": 1,
                    "max_waves": 1,
                    "keep_sections": ["subject", "pose"],
                    "change_sections": ["lighting"],
                    "auto_start": False,
                })
                self.assertEqual(p2.status_code, 200)
                self.assertTrue(p2.json()["seed_locked"])

    # ------------------------------------------------------------------
    # v2.1 Split Scoring (7-Axis Prompt Fit vs Aesthetic), Anchors & Drift Fixes
    # ------------------------------------------------------------------
    def test_v21_7axis_split_scoring_subj_veto_and_dual_calibration(self) -> None:
        # 1. Off-prompt-good frame: low subj & act, high tech/style/appeal -> high u_aesthetic, low u_adherence & vetoed u_vlm
        opg = compute_soft_veto_utility({
            "subj": 0.42, "comp": 0.80, "pose": 0.85, "act": 0.38,
            "tech": 0.92, "style": 0.90, "appeal": 0.95,
        })
        self.assertTrue(opg.valid_rubric)
        self.assertEqual(opg.explanation["rubric_mode"], "v2_7axis")
        self.assertGreater(opg.u_aesthetic, 0.90)
        self.assertLess(opg.u_adherence, 0.45)
        self.assertLess(opg.u_vlm, 0.50)

        # 2. Wrong subject triggers subj veto even if pose/act/tech/style/appeal are 0.95
        wrong_subj = compute_soft_veto_utility({
            "subj": 0.40, "comp": 0.92, "pose": 0.95, "act": 0.95,
            "tech": 0.95, "style": 0.95, "appeal": 0.95,
        })
        self.assertTrue(wrong_subj.valid_rubric)
        self.assertLess(wrong_subj.veto_multiplier, 0.70)
        self.assertLess(wrong_subj.u_adherence, 0.65)
        self.assertGreater(wrong_subj.u_aesthetic, 0.93)

        # 3. Dual human rating (1..10 visual + 0..2 adherence) blends cleanly in Eq 2
        eff_hit = compute_effective_utility(0.75, human_rating=9, human_adherence=2)
        eff_miss = compute_effective_utility(0.75, human_rating=9, human_adherence=0)
        self.assertGreater(eff_hit.effective_q, eff_miss.effective_q + 0.15)
        self.assertAlmostEqual(eff_hit.y_human_adherence, 1.0, places=4)
        self.assertAlmostEqual(eff_miss.y_human_adherence, 0.0, places=4)

        # 4. Eq 3 7-axis calibration excludes unsplit off-prompt-good and fits split diagnostic weights when human_adherence is given
        rng = np.random.default_rng(99)
        recs = []
        for i in range(28):
            hi = i >= 14
            r7 = {
                "subj": float(np.clip(rng.normal(0.92 if hi else 0.50, 0.04), 0.1, 0.99)),
                "comp": float(np.clip(rng.normal(0.85 if hi else 0.65, 0.05), 0.1, 0.99)),
                "pose": float(np.clip(rng.normal(0.90 if hi else 0.60, 0.05), 0.1, 0.99)),
                "act": float(np.clip(rng.normal(0.92 if hi else 0.45, 0.04), 0.1, 0.99)),
                "tech": float(np.clip(rng.normal(0.88 if hi else 0.58, 0.05), 0.1, 0.99)),
                "style": float(np.clip(rng.normal(0.86 if hi else 0.62, 0.05), 0.1, 0.99)),
                "appeal": float(np.clip(rng.normal(0.92 if hi else 0.48, 0.04), 0.1, 0.99)),
            }
            recs.append({
                "rubric": r7,
                "human_rating": 9 if hi else 3,
                "human_adherence": 2 if hi else 0,
                "lineage_id": f"L{i % 7}",
            })
        # Add 6 unsplit off-prompt-good frames (no human_adherence) — should be excluded from adherence-mixed QP
        for j in range(6):
            recs.append({
                "rubric": {"subj": 0.4, "comp": 0.7, "pose": 0.6, "act": 0.35, "tech": 0.9, "style": 0.9, "appeal": 0.95},
                "human_rating": 9,
                "tags": ["off-prompt-good"],
                "lineage_id": f"OPG_{j}",
            })
        cal = recommend_calibrated_hyperparams(recs, bootstrap_resamples=40)
        self.assertEqual(len(cal.a_hat), 7)
        self.assertIn("subj", cal.a_hat)
        self.assertIn("appeal", cal.a_hat)
        self.assertEqual(cal.explanation["excluded_off_prompt_good_count"], 6)
        self.assertEqual(cal.explanation["n_dual_rated"], 28)
        self.assertIsNotNone(cal.explanation["a_hat_aesthetic"])
        self.assertIsNotNone(cal.explanation["a_hat_adherence"])

    def test_v21_subject_drift_fixes_and_structured_constraints_roundtrip(self) -> None:
        from refiner_studio.campaign_runner import enforce_mutation_guardrails
        from refiner_studio.vlm_client import _strip_subject_from_prompt_snippet

        # 1. Bug Fix #2: Retrieved winner snippet strips == subject == & == outfit == so dark hair never bleeds
        winner_prompt = (
            "== subject ==\nOne young adult woman with straight jet-black hair and dark eyes\n\n"
            "== outfit ==\nblack lace dress\n\n"
            "== camera ==\n35mm lens, shallow depth of field\n\n"
            "== lighting ==\nsoft warm window light"
        )
        stripped = _strip_subject_from_prompt_snippet(winner_prompt)
        self.assertNotIn("jet-black", stripped.lower())
        self.assertNotIn("black lace", stripped.lower())
        self.assertIn("35mm lens", stripped)

        # 2. Bug Fix #1 + i=10 Anchor Guardrail: partial mutation dict NEVER wipes == subject == and protects i=10 anchors
        parent = {
            "sections": {
                "subject": "Elsa from Frozen, platinum-blonde braid, pale porcelain skin, blue eyes",
                "outfit": "ice-blue bikini top",
                "pose": "standing on balcony",
                "action": "looking over snowy valley",
            },
            "loras": {"Krea/base.safetensors": 0.8},
            "steps": 8,
            "sampler": "euler",
            "scheduler": "simple",
        }
        constraints = {
            "subject": {"text": "Elsa from Frozen, platinum-blonde braid, pale skin", "importance": 10},
            "pose": {"text": "standing", "importance": 5},
        }
        # Partial SLM output omitting 'subject' completely (the exact Campaign #38 bug!)
        partial_mut = {
            "sections": {"pose": "leaning on railing", "action": "smiling softly"},
            "loras": {"Krea/base.safetensors": 0.8},
            "steps": 8,
            "sampler": "euler",
            "scheduler": "simple",
        }
        guarded, notes = enforce_mutation_guardrails(
            parent_iter=parent,
            proposed_mutation=partial_mut,
            inner_lr=0.3,
            seed_locked=False,
            brief_constraints=constraints,
        )
        self.assertIn("Elsa from Frozen", guarded["sections"]["subject"])
        self.assertIn("== subject ==", guarded["prompt_text"])
        self.assertTrue(any("omitted/blank" in n for n in notes))

        # Unprompted rewrite of i=10 locked subject is blocked when wrong-subject wasn't flagged
        drift_mut = {
            "sections": {
                "subject": "dark-haired woman in a bedroom",
                "pose": "leaning on railing",
            },
            "loras": {"Krea/base.safetensors": 0.8},
            "steps": 8,
            "sampler": "euler",
            "scheduler": "simple",
        }
        guarded2, notes2 = enforce_mutation_guardrails(
            parent_iter=parent,
            proposed_mutation=drift_mut,
            inner_lr=0.3,
            seed_locked=False,
            detected_tags=[],
            brief_constraints=constraints,
        )
        self.assertIn("Elsa from Frozen", guarded2["sections"]["subject"])
        self.assertTrue(any("locked-anchor" in n for n in notes2))

        # 3. API Roundtrip: Structured brief_constraints + Option B human_adherence review submission
        with tempfile.TemporaryDirectory() as td:
            app = create_app(db_path=Path(td) / "test.sqlite", runs_dir=Path(td) / "runs")
            client = TestClient(app)
            c_resp = client.post("/api/campaigns", json={
                "title": "Structured Elsa Run",
                "brief_domain": "portrait",
                "briefs": [],
                "brief_constraints": {
                    "subject": {"text": "Elsa from Frozen, platinum-blonde braid, pale skin", "importance": 10},
                    "outfit": {"text": "ice-blue bikini top", "importance": 8},
                    "pose": {"text": "standing confidently", "importance": 7},
                    "action": {"text": "holding an ice crystal", "importance": 9},
                    "scenery": {"text": "snowy balcony", "importance": 6},
                    "camera": {"text": "medium portrait 50mm", "importance": 6},
                    "lighting": {"text": "auto (planner decides)", "importance": 2},
                    "expression": {"text": "calm smile", "importance": 6},
                    "style": {"text": "photorealistic", "importance": 8},
                },
                "auto_start": False,
            })
            self.assertEqual(c_resp.status_code, 200)
            camp = c_resp.json()["campaign"]
            self.assertEqual(camp["brief_constraints"]["subject"]["importance"], 10)
            self.assertTrue(camp["brief_constraints"]["lighting"]["is_auto"])
            self.assertIn("Elsa from Frozen", camp["briefs"][0])

            # Insert a 7-axis scored iteration and submit an Option B review with human_adherence
            db: RefinerDB = app.state.db
            iid = db.insert_iteration({
                "campaign_id": camp["id"],
                "lineage_id": "L01",
                "iter_index": 1,
                "brief": camp["briefs"][0],
                "prompt_text": "== subject ==\nElsa",
                "sections": {"subject": "Elsa"},
                "rubric": {"subj": 0.45, "comp": 0.85, "pose": 0.88, "act": 0.40, "tech": 0.92, "style": 0.90, "appeal": 0.94},
                "valid_rubric": 1,
                "vlm_utility": 0.42,
                "vlm_adherence": 0.39,
                "vlm_aesthetic": 0.92,
                "effective_q": 0.42,
            })
            r_resp = client.post("/api/reviews/submit", json={
                "reviews": [{
                    "iter_id": iid,
                    "human_rating": 9,
                    "human_adherence": 0,
                    "tags": ["off-prompt-good", "wrong-subject"],
                    "human_notes": "Looks great visually, but wrong hair color",
                }]
            })
            self.assertEqual(r_resp.status_code, 200)
            saved = db.get_iteration(iid)
            self.assertEqual(saved["human_rating"], 9)
            self.assertEqual(saved["human_adherence"], 0)
            self.assertAlmostEqual(saved["vlm_aesthetic"], 0.92, places=3)
            self.assertAlmostEqual(saved["vlm_adherence"], 0.39, places=3)

    def test_public_onboarding_bundled_workflow_asset_resolution_and_flag_compat(self) -> None:
        from refiner_studio.config import load_base_runtime_settings, resolve_executable_path
        from refiner_studio.vram_orchestrator import filter_unsupported_optional_flags
        from refiner_studio.workflow_patcher import NODE_CLIP, NODE_KSAMPLER, NODE_SEED, NODE_VAE

        # 1. Bundled workflow exists cleanly with direct KSampler seed (no SeedNode)
        repo_root = Path(__file__).resolve().parent.parent
        bundled = repo_root / "workflows" / "krea2_turbo_api.json"
        self.assertTrue(bundled.is_file())
        raw_wf = json.loads(bundled.read_text(encoding="utf-8"))
        self.assertNotIn(NODE_SEED, raw_wf)
        self.assertIsInstance(raw_wf[NODE_KSAMPLER]["inputs"]["seed"], int)

        # Direct integer seed patching + CLIP/VAE subfolder auto-resolution
        patched, eff, warns = patch_and_validate_workflow(
            raw_wf,
            {"prompt_text": "== subject ==\nPortrait", "seed": 123456, "loras": {}},
            catalog={
                "checkpoints": ["krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"],
                "clips": ["qwen3VLInstruct4bHeretic_int8Convrot.safetensors"],
                "vaes": ["Qwen_Image-VAE.safetensors"],
                "samplers": ["euler"],
                "schedulers": ["simple"],
                "all_live_loras": [],
                "loras": [],
            },
        )
        self.assertEqual(patched[NODE_KSAMPLER]["inputs"]["seed"], 123456)
        self.assertEqual(eff["seed"], 123456)
        self.assertEqual(patched[NODE_CLIP]["inputs"]["clip_name"], "qwen3VLInstruct4bHeretic_int8Convrot.safetensors")
        self.assertEqual(patched[NODE_VAE]["inputs"]["vae_name"], "Qwen_Image-VAE.safetensors")
        self.assertTrue(any(w.startswith("clip_resolved:") for w in warns))
        self.assertTrue(any(w.startswith("vae_resolved:") for w in warns))

        # Official qwen3vl_4b_fp8_scaled preferred over non-VL qwen3_4b when Heretic encoder is absent
        patched_off, _, _ = patch_and_validate_workflow(
            raw_wf,
            {"prompt_text": "== subject ==\nPortrait", "seed": 777, "loras": {}},
            catalog={
                "checkpoints": ["krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"],
                "clips": ["qwen3_4b.safetensors", "qwen3vl_4b_fp8_scaled.safetensors"],
                "vaes": ["qwen_image_vae.safetensors"],
                "samplers": ["euler"],
                "schedulers": ["simple"],
                "all_live_loras": [],
                "loras": [],
            },
        )
        self.assertEqual(patched_off[NODE_CLIP]["inputs"]["clip_name"], "qwen3vl_4b_fp8_scaled.safetensors")

        # Backwards compatibility when a legacy workflow DOES contain NODE_SEED ("156")
        legacy_wf = json.loads(json.dumps(raw_wf))
        legacy_wf[NODE_SEED] = {"inputs": {"seed": 1}, "class_type": "SeedNode"}
        patched_legacy, _, _ = patch_and_validate_workflow(legacy_wf, {"prompt_text": "hi", "seed": 99999})
        self.assertEqual(patched_legacy[NODE_SEED]["inputs"]["seed"], 99999)
        self.assertEqual(patched_legacy[NODE_KSAMPLER]["inputs"]["seed"], [NODE_SEED, 0])

        # 2. Optional llama.cpp flags stripped cleanly when absent from --help
        cmd = [
            "llama-server", "-m", "model.gguf", "--fit-target", "512",
            "--cache-reuse", "256", "--reasoning-budget", "1536",
            "--reasoning-budget-message", "Answer now", "--mmproj", "mm.gguf", "--no-mmproj-offload",
        ]
        filtered, dropped = filter_unsupported_optional_flags(cmd, {"--mmproj", "--port", "--host"})
        self.assertEqual(filtered, ["llama-server", "-m", "model.gguf", "--mmproj", "mm.gguf"])
        self.assertEqual(
            set(dropped),
            {"--fit-target", "--cache-reuse", "--reasoning-budget", "--reasoning-budget-message", "--no-mmproj-offload"},
        )

        # 3. Default runtime settings auto-pair mmproj (no false health-check error) & PATH resolver works
        import sys
        base = load_base_runtime_settings()
        self.assertEqual(base["vlm_mmproj_path"], "")
        self.assertIsNotNone(resolve_executable_path(sys.executable))


    def test_json_auto_repair_slm_fix_phase_tags_step_resilience_and_resume(self) -> None:
        from refiner_studio.vlm_client import _extract_json_object_with_repairs, _hoist_misnested_plan_fields

        # 1. Deterministic repair: missing final '}', mismatched ']' vs '}', trailing comma, misnested fields
        missing_brace = '{"rubric": {"subj": 0.8}, "next_mutation": {"sections": {"subject": "ok"}, "steps": 8}'
        obj1, w1 = _extract_json_object_with_repairs(missing_brace)
        self.assertEqual(obj1["rubric"]["subj"], 0.8)
        self.assertEqual(obj1["next_mutation"]["steps"], 8)
        self.assertIn("json_repaired:auto_closed_delimiters:}", w1)

        mismatched = '{"detected_tags": ["wrong-subject", "ugly-face"}, "critique": "fix",}'
        obj2, w2 = _extract_json_object_with_repairs(mismatched)
        self.assertEqual(obj2["detected_tags"], ["wrong-subject", "ugly-face"])
        self.assertTrue(any("fixed_mismatched_delimiter" in x for x in w2))
        self.assertTrue(any("removed_trailing_comma" in x for x in w2))

        misnested_raw = '{"sections": {"subject": "hero", "loras": {"Krea/a.safetensors": 0.7}, "width": 1280, "height": 896, "steps": 8}'
        obj3, _ = _extract_json_object_with_repairs(misnested_raw)
        warns3: list[str] = []
        hoisted_top, clean_sec = _hoist_misnested_plan_fields(obj3, obj3["sections"], warns3)
        self.assertEqual(clean_sec, {"subject": "hero"})
        self.assertEqual(hoisted_top["loras"], {"Krea/a.safetensors": 0.7})
        self.assertEqual(hoisted_top["width"], 1280)
        self.assertTrue(any("hoisted_misnested_keys_from_sections" in x for x in warns3))

        # Unterminated string must STILL raise JSONDecodeError so truncated output triggers SLM retry
        with self.assertRaises(json.JSONDecodeError):
            _extract_json_object_with_repairs('{"sections": {"subject": "truncated mid string')

        # 2. Targeted SLM JSON syntax repair retry on unrepairable non-truncated malformed JSON + phase tagging
        logged_calls: list[dict[str, object]] = []

        def _log_call(rec: dict[str, object]) -> int:
            logged_calls.append(rec)
            return len(logged_calls)

        vlm = VLMClient(call_logger=_log_call)
        vlm.call_context = {"campaign_id": 99, "wave_index": 5, "lineage_id": "L01", "phase": "phase_a_planner"}

        bad_mid_resp = MagicMock()
        bad_mid_resp.status_code = 200
        bad_mid_resp.json.return_value = {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "reasoning_content": "",
                    "content": '{"rubric": {"subj": 0.8 "comp": 0.7}, "critique": "missing comma", "next_mutation": {"sections": {"subject": "hero"}}}',
                },
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "timings": {"predicted_per_second": 80.0},
        }
        fixed_resp = MagicMock()
        fixed_resp.status_code = 200
        fixed_resp.json.return_value = {
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "reasoning_content": "",
                    "content": '{"rubric": {"subj": 0.8, "comp": 0.7}, "critique": "fixed", "detected_tags": [], "next_mutation": {"sections": {"subject": "hero"}, "loras": {}, "steps": 8, "sampler": "euler", "scheduler": "simple", "mutation_reason": "ok"}}',
                },
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 60},
            "timings": {"predicted_per_second": 82.0},
        }
        sent_payloads: list[dict[str, object]] = []

        async def _fake_post(url: str, json: dict[str, object]):
            sent_payloads.append(json)
            return bad_mid_resp if len(sent_payloads) == 1 else fixed_resp

        mock_http = AsyncMock()
        mock_http.post.side_effect = _fake_post
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = mock_http
        mock_ctx.__aexit__.return_value = False

        async def _run_phase_a_mutate():
            with patch("refiner_studio.vlm_client.httpx.AsyncClient", return_value=mock_ctx):
                return await vlm.critique_and_mutate(
                    brief="hero portrait",
                    current_iter={"prompt_text": "== subject ==\nhero", "sections": {"subject": "hero"}, "loras": {}, "width": 1024, "height": 1024, "steps": 8, "sampler": "euler", "scheduler": "simple", "seed": 42},
                    preview_image_path=None,
                    catalog={"loras": []},
                    inner_lr=0.25,
                    seed_decision_hint="refine",
                    phase="phase_a_planner",
                )

        mut_res = asyncio.run(_run_phase_a_mutate())
        self.assertEqual(len(sent_payloads), 2)
        self.assertEqual(sent_payloads[1]["temperature"], 0.0)
        self.assertEqual(sent_payloads[1]["reasoning_budget"], 0)
        self.assertIn("JSON syntax repair", str(sent_payloads[1]["messages"][0]["content"]))
        self.assertIn("repaired_via_slm_json_fix", mut_res["_trace"]["parse_warnings"])
        # Phase MUST be logged as phase_a_planner (NOT phase_c_critic!)
        self.assertEqual(mut_res["_trace"]["phase"], "phase_a_planner")
        self.assertTrue(all(c["phase"] == "phase_a_planner" for c in logged_calls))

        # 3. Single-lineage Phase A failure does NOT kill a multi-lineage wave + real Resume restarts failed/stopped campaigns
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = create_app(db_path=tmp_path / "resilience.sqlite", profiles_dir=tmp_path / "profiles", runs_dir=tmp_path / "runs")
            db: RefinerDB = app.state.db
            mgr = app.state.manager

            cid = db.create_campaign({
                "title": "Step Resilience & Resume Test",
                "briefs": ["brief alpha", "brief beta"],
                "wave_size": 2,
                "max_waves": 1,
                "target_images": 4,
                "run_dir": str(tmp_path / "runs" / "resilience_run"),
                "skip_critic": True,
            })

            plan_calls = {"n": 0}
            tiny_png = _make_comfy_png_bytes()

            async def _flaky_plan(*args, **kwargs):
                plan_calls["n"] += 1
                if plan_calls["n"] == 1:
                    raise json.JSONDecodeError("Simulated unrecoverable JSON", "{bad", 1)
                return {
                    "sections": {"subject": "survivor lineage"},
                    "prompt_text": "== subject ==\nsurvivor lineage",
                    "loras": {},
                    "width": 1024,
                    "height": 1024,
                    "steps": 8,
                    "sampler": "euler",
                    "scheduler": "simple",
                    "rationale": "ok",
                    "_trace": {"phase": "phase_a_planner"},
                }

            with (
                patch.object(app.state.vram, "ensure_embed_server", return_value=False),
                patch.object(app.state.vram, "ensure_llm_loaded", return_value={"started": True}),
                patch.object(app.state.vram, "release_vlm_vram", return_value={"unloaded": True}),
                patch.object(app.state.vram, "release_comfy_vram", return_value={"freed": True}),
                patch("refiner_studio.campaign_runner.VLMClient.embed_text", new=AsyncMock(return_value=None)),
                patch("refiner_studio.campaign_runner.VLMClient.plan_initial_config", new=AsyncMock(side_effect=_flaky_plan)),
                patch("refiner_studio.campaign_runner.ComfyUIClient.execute_workflow", new=AsyncMock(return_value=(tiny_png, {"prompt_id": "p1"}))),
                patch("refiner_studio.campaign_runner.build_merged_catalog", return_value={"loras": [], "checkpoints": []}),
            ):
                asyncio.run(mgr._run_campaign(cid))

            # Lineage 1 failed Phase A, Lineage 2 succeeded -> campaign did NOT die with status='error'
            camp_after = db.get_campaign(cid)
            self.assertEqual(camp_after["status"], "completed")
            iters_after = db.list_iterations(campaign_id=cid)
            self.assertEqual(len(iters_after), 1)
            jobs_after = db.list_campaign_jobs(cid)
            plan_jobs = [j for j in jobs_after if j["phase"] == "phase_a_plan"]
            render_jobs = [j for j in jobs_after if j["phase"] == "phase_b_render"]
            self.assertEqual([j["status"] for j in plan_jobs], ["failed", "done"])
            self.assertEqual([j["status"] for j in render_jobs], ["skipped", "done"])

            # Now mark campaign as error (1/4 rendered) and verify POST /api/campaigns/{cid}/resume actually restarts it
            db.update_campaign(cid, status="error", status_detail="Failed", last_error="simulated crash")
            client = TestClient(app)

            started_calls: list[dict[str, object]] = []

            def _fake_start(campaign_id: int, round_tasks=None, **kwargs):
                started_calls.append({"campaign_id": campaign_id, "round_tasks": round_tasks, **kwargs})

            with patch.object(mgr, "start_campaign_background", side_effect=_fake_start):
                r_res = client.post(f"/api/campaigns/{cid}/resume")
                self.assertEqual(r_res.status_code, 200)
                body = r_res.json()
                self.assertEqual(body["action"], "restarted")
                self.assertEqual(body["wave_index"], 2)
                self.assertEqual(body["rendered_count"], 1)
                self.assertEqual(body["target_images"], 4)
                self.assertEqual(len(started_calls), 1)
                self.assertEqual(started_calls[0]["start_wave_index"], 2)
                self.assertEqual(started_calls[0]["initial_rendered_total"], 1)
                self.assertEqual(len(started_calls[0]["round_tasks"]), 2)

            # Pausing a non-live campaign returns 409 instead of corrupting DB status
            p_res = client.post(f"/api/campaigns/{cid}/pause")
            self.assertEqual(p_res.status_code, 409)

            # Resuming a campaign that already hit target_images returns 400
            db.update_campaign(cid, target_images=1, status="error")
            r_done = client.post(f"/api/campaigns/{cid}/resume")
            self.assertEqual(r_done.status_code, 400)


if __name__ == "__main__":
    unittest.main()
