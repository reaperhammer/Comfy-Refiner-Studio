"""Configuration, canonical hyperparameter registry, resolution presets, and tag taxonomy.

Single source of truth for Refiner Studio v2.0.0.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORMULA_VERSION = "2.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
DATA_DIR = REPO_ROOT / "refiner_data"
RUNS_DIR = DATA_DIR / "runs"
WINNERS_DIR = DATA_DIR / "winners"
WORKFLOWS_DIR = DATA_DIR / "workflows"
PROFILES_DIR = DATA_DIR / "profiles"
ACTIVE_PROFILE_FILE = DATA_DIR / "active_profile.json"
DB_PATH = DATA_DIR / "refiner_memory.sqlite"
DEFAULT_SOURCE_WORKFLOW = Path(
    os.environ.get("REFINER_SOURCE_WORKFLOW") or str(REPO_ROOT / "workflows" / "krea2_turbo_api.json")
)
LOCAL_WORKFLOW_PATH = WORKFLOWS_DIR / "krea2_turbo_api.json"
DEFAULT_CHECKPOINT_NAME = "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"
DEFAULT_LLAMA_CTX_SIZE = 32768
DEFAULT_LLAMA_EXTRA_FLAGS = "--fit-target 512 --cache-type-k q8_0 --cache-type-v q8_0 --cache-reuse 256 -fa on -t 8 --threads-batch 16"
DEFAULT_LLAMA_REASONING_BUDGET = 1536
DEFAULT_LLAMA_REASONING_BUDGET_MSG = "I have to answer now."

LLAMA_BACKENDS_DIR = Path.home() / ".cache" / "lm-studio" / "extensions" / "backends"
LLAMA_SERVER_FALLBACK = Path(
    os.environ.get("LLAMA_SERVER_EXE") or ("llama-server.exe" if os.name == "nt" else "llama-server")
)


def resolve_executable_path(path_or_cmd: Path | str | None) -> Path | None:
    """Resolve an executable from an explicit file path or system PATH."""
    raw = str(path_or_cmd or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    found = shutil.which(raw)
    if found:
        return Path(found)
    return None


def resolve_default_llama_server_exe() -> Path:
    """Auto-pick the newest llama-server binary (env -> LM Studio backends -> PATH -> fallback)."""
    env_exe = resolve_executable_path(os.environ.get("LLAMA_SERVER_EXE"))
    if env_exe is not None:
        return env_exe

    if LLAMA_BACKENDS_DIR.is_dir():
        bin_names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server", "llama-server.exe")
        patterns = (
            "llama.cpp-*cuda13*",
            "llama.cpp-*cuda12*",
            "llama.cpp-*cuda*",
            "llama.cpp-*vulkan*",
            "llama.cpp-*rocm*",
            "llama.cpp-*",
        )
        for pat in patterns:
            for bname in bin_names:
                cands = sorted(LLAMA_BACKENDS_DIR.glob(f"{pat}/{bname}"))
                if cands:
                    return cands[-1]

    for cmd in ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server", "llama-server.exe"):
        found = shutil.which(cmd)
        if found:
            return Path(found)

    return LLAMA_SERVER_FALLBACK


LLAMA_SERVER_EXE_DEFAULT = resolve_default_llama_server_exe()
MODELS_ROOT_DEFAULT = Path(os.environ.get("MODELS_ROOT") or str(Path.home() / ".lmstudio" / "models"))
DEFAULT_PLANNER_GGUF = (
    MODELS_ROOT_DEFAULT / "Qwen4-35B-A3B-OBLITERATED" / "Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf"
)
DEFAULT_VLM_GGUF = DEFAULT_PLANNER_GGUF
DEFAULT_VLM_MMPROJ = (
    MODELS_ROOT_DEFAULT / "Qwen4-35B-A3B-GGUF" / "mmproj-Qwen4-35B-A3B-BF16.gguf"
)
DEFAULT_EMBED_GGUF = (
    Path.home()
    / ".cache"
    / "lm-studio"
    / ".internal"
    / "bundled-models"
    / "nomic-ai"
    / "nomic-embed-text-v1.5-GGUF"
    / "nomic-embed-text-v1.5.Q4_K_M.gguf"
)
LLAMA_SERVER_PORT = 1235
LLAMA_EMBED_PORT = 1236

AXES: tuple[str, ...] = ("subj", "comp", "pose", "act", "tech", "style", "appeal")
LEGACY_AXES_5: tuple[str, ...] = ("comp", "pose", "act", "tech", "style")
ADHERENCE_AXES: tuple[str, ...] = ("subj", "comp", "pose", "act")
AESTHETIC_AXES: tuple[str, ...] = ("tech", "style", "appeal")
AXIS_LABELS: dict[str, str] = {
    "subj": "Subject & Identity",
    "comp": "Composition & Framing",
    "pose": "Anatomy & Pose",
    "act": "Core Action & Concept",
    "tech": "Technical & Surface",
    "style": "Style & Lighting",
    "appeal": "Aesthetic Appeal",
}

PROMPT_SECTIONS: tuple[str, ...] = (
    "subject", "outfit", "pose", "action", "scenery", "camera", "lighting", "expression", "style"
)
DEFAULT_SECTION_IMPORTANCE: dict[str, int] = {
    "subject": 10,
    "outfit": 7,
    "pose": 8,
    "action": 9,
    "scenery": 6,
    "camera": 6,
    "lighting": 5,
    "expression": 6,
    "style": 7,
}
AUTO_FIELD_TOKENS: frozenset[str] = frozenset({
    "auto", "auto (planner decides)", "planner decides", "any", "n/a", "default"
})


def sanitize_brief_constraints(raw: Any) -> dict[str, dict[str, Any]]:
    """Normalize structured 9-section brief field constraints ({section: {text, importance}})."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for sec in PROMPT_SECTIONS:
        val = raw.get(sec)
        if val is None:
            continue
        if isinstance(val, str):
            txt = val.strip()
            imp = DEFAULT_SECTION_IMPORTANCE.get(sec, 6)
        elif isinstance(val, dict):
            txt = str(val.get("text") or "").strip()
            try:
                imp = int(round(float(val.get("importance", DEFAULT_SECTION_IMPORTANCE.get(sec, 6)))))
            except (TypeError, ValueError):
                imp = DEFAULT_SECTION_IMPORTANCE.get(sec, 6)
        else:
            continue
        if not txt:
            continue
        imp = max(1, min(10, imp))
        is_auto = txt.lower() in AUTO_FIELD_TOKENS
        if is_auto:
            imp = min(imp, 3)
        out[sec] = {"text": txt, "importance": imp, "is_auto": is_auto}
    return out


def format_brief_from_constraints(constraints: dict[str, dict[str, Any]]) -> str:
    """Synthesize a clean human-readable single-line brief summary from structured field constraints."""
    clean = sanitize_brief_constraints(constraints)
    if not clean:
        return ""
    parts: list[str] = []
    for sec in PROMPT_SECTIONS:
        item = clean.get(sec)
        if not item or item.get("is_auto"):
            continue
        imp = int(item.get("importance", 6))
        tag = f" [i={imp}]" if imp >= 9 else ""
        parts.append(f"{sec}: {item['text']}{tag}")
    if not parts:
        parts = [f"{sec}: {clean[sec]['text']}" for sec in PROMPT_SECTIONS if sec in clean]
    return " | ".join(parts)

BRIEF_DOMAINS: tuple[str, ...] = ("portrait", "adult_explicit", "style", "general")
VRAM_MODES: tuple[str, ...] = ("ram_warm_ping_pong", "wave_ping_pong", "comfy_free_only", "co_resident")

DEFAULT_MUTATION_GUARDRAILS: dict[str, bool] = {
    "lock_sampler_steps": True,
    "bound_lora_deltas": True,
    "surgical_prompt_when_locked": True,
}

DEFAULT_RUN_PRESETS: list[dict[str, Any]] = [
    {
        "id": "single_prompt_test",
        "label": "Single Test (1)",
        "stage": 1,
        "description": "Live single-image prompt & LoRA sanity check (skips Phase C critic for fastest turnaround)",
        "mode": "interactive",
        "wave_size": 1,
        "max_waves": 1,
        "target_images": 1,
        "vram_mode": "ram_warm_ping_pong",
        "skip_critic": True,
        "next_preset_id": "quick_test",
        "builtin": True,
    },
    {
        "id": "quick_test",
        "label": "Quick Test (4)",
        "stage": 2,
        "description": "Fast 2x2 exploration + 1 Phase C vision critic refinement wave",
        "mode": "batch_wave",
        "wave_size": 2,
        "max_waves": 2,
        "target_images": 4,
        "vram_mode": "ram_warm_ping_pong",
        "skip_critic": False,
        "next_preset_id": "standard_run",
        "builtin": True,
    },
    {
        "id": "standard_run",
        "label": "Standard (10)",
        "stage": 3,
        "description": "Balanced 5x2 batch-wave exploration & vision refinement",
        "mode": "batch_wave",
        "wave_size": 5,
        "max_waves": 2,
        "target_images": 10,
        "vram_mode": "ram_warm_ping_pong",
        "skip_critic": False,
        "next_preset_id": "long_refinement",
        "builtin": True,
    },
    {
        "id": "long_refinement",
        "label": "Long Run (25)",
        "stage": 4,
        "description": "Multi-wave 5x5 self-improvement once prompt & LoRAs look strong",
        "mode": "batch_wave",
        "wave_size": 5,
        "max_waves": 5,
        "target_images": 25,
        "vram_mode": "ram_warm_ping_pong",
        "skip_critic": False,
        "next_preset_id": "marathon_run",
        "builtin": True,
    },
    {
        "id": "marathon_run",
        "label": "Marathon (50)",
        "stage": 5,
        "description": "Full 5x10 extended batch-wave optimization",
        "mode": "batch_wave",
        "wave_size": 5,
        "max_waves": 10,
        "target_images": 50,
        "vram_mode": "ram_warm_ping_pong",
        "skip_critic": False,
        "next_preset_id": "",
        "builtin": True,
    },
]

# All 31 exact EmptyLatentImage resolution presets for Krea 2 Turbo
RESOLUTION_PRESETS: list[dict[str, Any]] = [
    {"node_id": "284", "width": 1536, "height": 1024, "label": "3:2 Landscape (1536x1024)", "default": True},
    {"node_id": "10",  "width": 2048, "height": 2048, "label": "1:1 Ultra (2048x2048)", "default": False},
    {"node_id": "206", "width": 1680, "height": 1680, "label": "1:1 High (1680x1680)", "default": False},
    {"node_id": "207", "width": 1440, "height": 1440, "label": "1:1 Medium (1440x1440)", "default": False},
    {"node_id": "210", "width": 1040, "height": 1040, "label": "1:1 Fast (1040x1040)", "default": False},
    {"node_id": "209", "width": 1536, "height": 1920, "label": "4:5 Portrait High (1536x1920)", "default": False},
    {"node_id": "208", "width": 1152, "height": 1440, "label": "4:5 Portrait Med (1152x1440)", "default": False},
    {"node_id": "211", "width": 832,  "height": 1040, "label": "4:5 Portrait Fast (832x1040)", "default": False},
    {"node_id": "214", "width": 1440, "height": 1920, "label": "3:4 Portrait High (1440x1920)", "default": False},
    {"node_id": "212", "width": 1200, "height": 1600, "label": "3:4 Portrait Med (1200x1600)", "default": False},
    {"node_id": "213", "width": 912,  "height": 1216, "label": "3:4 Portrait Fast (912x1216)", "default": False},
    {"node_id": "281", "width": 896,  "height": 1152, "label": "7:9 Portrait (896x1152)", "default": False},
    {"node_id": "218", "width": 1280, "height": 1920, "label": "2:3 Portrait High (1280x1920)", "default": False},
    {"node_id": "217", "width": 1120, "height": 1680, "label": "2:3 Portrait Med (1120x1680)", "default": False},
    {"node_id": "219", "width": 832,  "height": 1248, "label": "2:3 Portrait Fast (832x1248)", "default": False},
    {"node_id": "229", "width": 1088, "height": 1920, "label": "9:16 Tall High (1088x1920)", "default": False},
    {"node_id": "227", "width": 864,  "height": 1536, "label": "9:16 Tall Med (864x1536)", "default": False},
    {"node_id": "228", "width": 720,  "height": 1280, "label": "9:16 Tall Fast (720x1280)", "default": False},
    {"node_id": "216", "width": 1920, "height": 1536, "label": "5:4 Landscape High (1920x1536)", "default": False},
    {"node_id": "220", "width": 1440, "height": 1152, "label": "5:4 Landscape Med (1440x1152)", "default": False},
    {"node_id": "224", "width": 1040, "height": 832,  "label": "5:4 Landscape Fast (1040x832)", "default": False},
    {"node_id": "215", "width": 1920, "height": 1440, "label": "4:3 Landscape High (1920x1440)", "default": False},
    {"node_id": "221", "width": 1600, "height": 1200, "label": "4:3 Landscape Med (1600x1200)", "default": False},
    {"node_id": "225", "width": 1216, "height": 912,  "label": "4:3 Landscape Fast (1216x912)", "default": False},
    {"node_id": "222", "width": 1920, "height": 1280, "label": "3:2 Landscape High (1920x1280)", "default": False},
    {"node_id": "223", "width": 1680, "height": 1120, "label": "3:2 Landscape Med (1680x1120)", "default": False},
    {"node_id": "226", "width": 1248, "height": 832,  "label": "3:2 Landscape Fast (1248x832)", "default": False},
    {"node_id": "232", "width": 1920, "height": 1088, "label": "16:9 Wide High (1920x1088)", "default": False},
    {"node_id": "230", "width": 1536, "height": 864,  "label": "16:9 Wide Med (1536x864)", "default": False},
    {"node_id": "238", "width": 1376, "height": 768,  "label": "16:9 Wide Std (1376x768)", "default": False},
    {"node_id": "231", "width": 1280, "height": 720,  "label": "16:9 Wide Fast (1280x720)", "default": False},
]

# Standardized review tags
TAG_TAXONOMY: dict[str, dict[str, Any]] = {
    "wrong-subject": {
        "key": "wrong-subject",
        "label": "Wrong Subject",
        "hotkey": "U",
        "severity": 1.0,
        "kind": "defect",
        "target_axis": "subj",
        "fix_hint": "Restore exact subject identity, age, hair color/style, body type, facial features, and outfit from == subject == / == outfit == and locked high-importance anchors.",
    },
    "ugly-face": {
        "key": "ugly-face",
        "label": "Ugly Face",
        "hotkey": "F",
        "severity": 1.0,
        "kind": "defect",
        "target_axis": "subj",
        "fix_hint": "Refine facial features, gaze, symmetry, and natural expression in == subject == and == expression ==; consider TheLook or reducing conflicting LoRAs.",
    },
    "extra-limbs": {
        "key": "extra-limbs",
        "label": "Extra Limbs",
        "hotkey": "E",
        "severity": 1.0,
        "kind": "defect",
        "target_axis": "pose",
        "fix_hint": "Assign left/right arms and legs strictly once in == pose == with clear gravity support; avoid conflicting limb placements in == action ==.",
    },
    "missing-fingers": {
        "key": "missing-fingers",
        "label": "Missing Fingers",
        "hotkey": "M",
        "severity": 1.0,
        "kind": "defect",
        "target_axis": "tech",
        "fix_hint": "Clarify exact hand/finger grip and camera visibility in == pose == / == action ==; slightly adjust detail slider or reduce competing LoRAs.",
    },
    "missing-limbs": {
        "key": "missing-limbs",
        "label": "Missing Limbs",
        "hotkey": "X",
        "severity": 1.0,
        "kind": "defect",
        "target_axis": "pose",
        "fix_hint": "Specify full visible limb positions and camera crop in == pose == and == camera == so no limbs disappear awkwardly out of frame or behind anatomy.",
    },
    "wrong-action": {
        "key": "wrong-action",
        "label": "Wrong Action",
        "hotkey": "W",
        "severity": 1.0,
        "kind": "defect",
        "target_axis": "act",
        "fix_hint": "Front-load the requested core interaction and exact LoRA trigger words in == action ==; check whether the matching concept LoRA is active at effective strength.",
    },
    "overcooked-lora": {
        "key": "overcooked-lora",
        "label": "Overcooked LoRA",
        "hotkey": "L",
        "severity": 1.0,
        "kind": "defect",
        "target_axis": "tech",
        "fix_hint": "Reduce highest-weight LoRA and slider strengths by 20-35%, drop redundant stacked LoRAs, and verify CFG stays locked at 1.0 with 8-12 steps.",
    },
    "plastic-skin": {
        "key": "plastic-skin",
        "label": "Plastic Skin",
        "hotkey": "S",
        "severity": 0.5,
        "kind": "defect",
        "target_axis": "tech",
        "fix_hint": "Lower smoothing/beauty LoRAs, emphasize natural pores, subtle skin texture, and ungraded lighting in == style == / == lighting ==.",
    },
    "great-pose": {
        "key": "great-pose",
        "label": "Great Pose",
        "hotkey": "P",
        "severity": 0.0,
        "kind": "praise",
        "target_axis": "pose",
        "fix_hint": "Preserve current == pose == and == camera == framing.",
    },
    "off-prompt-good": {
        "key": "off-prompt-good",
        "label": "Off-Prompt Good",
        "hotkey": "O",
        "severity": 0.0,
        "kind": "praise",
        "target_axis": "style",
        "fix_hint": "Output is visually strong despite diverging from the prompt; preserve aesthetic/LoRA balance without assuming its prompt solved the requested action.",
    },
    "keep-seed-refine": {
        "key": "keep-seed-refine",
        "label": "Keep Seed & Refine",
        "hotkey": "K",
        "severity": 0.0,
        "kind": "control",
        "target_axis": "pose",
        "fix_hint": "Force-lock the current seed and apply surgical edits only to tagged defects.",
    },
}


@dataclass(frozen=True)
class ParamSpec:
    key: str
    symbol: str
    label: str
    default: float
    min_val: float
    max_val: float
    step: float
    formula: str
    classification: str


HYPERPARAM_SPECS: list[ParamSpec] = [
    # Eq 1 & Eq 3 rubric weights (7 axes: Prompt Fit [subj, comp, pose, act] + Aesthetic [tech, style, appeal]; auto-renormalized to 1.0)
    ParamSpec("rubric_weight_subj", "a_subj", "Weight: Subject & Identity", 0.16, 0.02, 0.80, 0.01, "Eq 1, 3", "Objective Weight"),
    ParamSpec("rubric_weight_comp", "a_comp", "Weight: Composition & Framing", 0.11, 0.02, 0.80, 0.01, "Eq 1, 3", "Objective Weight"),
    ParamSpec("rubric_weight_pose", "a_pose", "Weight: Anatomy & Pose", 0.20, 0.02, 0.80, 0.01, "Eq 1, 3", "Objective Weight"),
    ParamSpec("rubric_weight_act", "a_act", "Weight: Core Action", 0.21, 0.02, 0.80, 0.01, "Eq 1, 3", "Objective Weight"),
    ParamSpec("rubric_weight_tech", "a_tech", "Weight: Technical Surface", 0.12, 0.02, 0.80, 0.01, "Eq 1, 3", "Objective Weight"),
    ParamSpec("rubric_weight_style", "a_style", "Weight: Style & Light", 0.08, 0.02, 0.80, 0.01, "Eq 1, 3", "Objective Weight"),
    ParamSpec("rubric_weight_appeal", "a_appeal", "Weight: Aesthetic Appeal", 0.12, 0.02, 0.80, 0.01, "Eq 1, 3", "Objective Weight"),
    # Eq 1 Veto gates
    ParamSpec("veto_tau_subj", "tau_subj", "Veto Floor: Subject", 0.70, 0.05, 0.95, 0.01, "Eq 1", "Operational Gate"),
    ParamSpec("veto_tau_pose", "tau_pose", "Veto Floor: Pose", 0.70, 0.05, 0.95, 0.01, "Eq 1", "Operational Gate"),
    ParamSpec("veto_tau_act", "tau_act", "Veto Floor: Action", 0.75, 0.05, 0.95, 0.01, "Eq 1", "Operational Gate"),
    ParamSpec("veto_tau_tech", "tau_tech", "Veto Floor: Surface", 0.70, 0.05, 0.95, 0.01, "Eq 1", "Operational Gate"),
    ParamSpec("veto_gamma", "gamma", "Veto Penalty Exponent", 1.50, 0.50, 3.00, 0.10, "Eq 1", "Objective Shaping"),
    ParamSpec("veto_softmin_beta", "beta_veto", "Veto Softmin Sharpness", 20.0, 5.0, 50.0, 1.0, "Eq 1", "Objective Shaping"),
    ParamSpec("stop_threshold", "tau_stop", "Auto-Accept Stop Threshold", 0.85, 0.70, 0.97, 0.01, "Eq 1, 3", "Operational Gate"),
    # Eq 2 Fusion & defect penalties
    ParamSpec("human_fusion_weight", "lambda_H", "Human Rating Fusion Weight", 0.75, 0.0, 1.0, 0.05, "Eq 2", "Objective Fusion"),
    ParamSpec("defect_penalty_unit", "phi_defect", "Defect Penalty per Severe Tag", 0.03, 0.0, 0.10, 0.005, "Eq 2", "Heuristic Penalty"),
    ParamSpec("defect_penalty_cap", "phi_cap", "Defect Penalty Cap (Unrated)", 0.12, 0.0, 0.30, 0.01, "Eq 2", "Heuristic Penalty"),
    # Eq 3 Ridge calibration & Youden
    ParamSpec("ridge_nu", "nu", "Ridge Prior Strength", 5.0, 0.5, 50.0, 0.5, "Eq 3", "Statistical Prior"),
    ParamSpec("cal_reg_lambda", "lambda_cal", "Affine Intercept/Slope Reg", 0.25, 0.01, 5.0, 0.05, "Eq 3", "Statistical Prior"),
    ParamSpec("calib_min_full", "N_H_min", "Min Ratings for Ready Badge", 20.0, 10.0, 50.0, 1.0, "Eq 3", "Statistical Guard"),
    ParamSpec("calib_min_preview", "N_H_prev", "Min Ratings for Preview", 8.0, 4.0, 19.0, 1.0, "Eq 3", "Statistical Guard"),
    ParamSpec("calib_min_lineages", "L_min", "Min Lineages for Ready", 4.0, 2.0, 10.0, 1.0, "Eq 3", "Statistical Guard"),
    ParamSpec("calib_ci_max", "CI_max", "Max 90% Bootstrap CI Half-Width", 0.12, 0.05, 0.30, 0.01, "Eq 3", "Statistical Guard"),
    ParamSpec("youden_w_sens", "w_sens", "Youden Sensitivity Weight", 0.60, 0.10, 0.90, 0.05, "Eq 3", "Cost Weight"),
    ParamSpec("youden_w_spec", "w_spec", "Youden Specificity Weight", 0.40, 0.10, 0.90, 0.05, "Eq 3", "Cost Weight"),
    # Eq 4 Seed policy & trust region
    ParamSpec("seed_lock_comp", "tau_lock_comp", "Seed-Lock Floor: Comp", 0.68, 0.40, 0.90, 0.01, "Eq 4", "Heuristic Gate"),
    ParamSpec("seed_lock_pose", "tau_lock_pose", "Seed-Lock Floor: Pose", 0.70, 0.40, 0.90, 0.01, "Eq 4", "Heuristic Gate"),
    ParamSpec("seed_unlock_hyst", "delta_hyst", "Unlock Hysteresis Margin", 0.04, 0.01, 0.15, 0.01, "Eq 4", "Heuristic Gate"),
    ParamSpec("rollback_min_margin", "delta_rb_min", "Min Rollback Drop Margin", 0.03, 0.01, 0.15, 0.01, "Eq 4", "Heuristic Guard"),
    ParamSpec("max_rollbacks", "R_max", "Max Rollbacks per Lineage", 2.0, 1.0, 5.0, 1.0, "Eq 4", "Heuristic Guard"),
    ParamSpec("patience_iters", "P_max", "Early-Stop Patience Iters", 3.0, 2.0, 8.0, 1.0, "Eq 4", "Heuristic Guard"),
    ParamSpec("inner_lr_max", "eta_max", "Inner Trust-Region Base LR", 0.45, 0.10, 1.00, 0.05, "Eq 4", "Operational Heuristic"),
    ParamSpec("inner_lr_floor", "z_min", "Inner LR Gap Floor", 0.15, 0.05, 0.50, 0.05, "Eq 4", "Operational Heuristic"),
    ParamSpec("inner_lr_power", "p", "Inner LR Decay Power", 0.85, 0.20, 2.00, 0.05, "Eq 4", "Operational Heuristic"),
    ParamSpec("rollback_shrink", "gamma_tr", "Rollback Step Shrink Factor", 0.65, 0.30, 0.95, 0.05, "Eq 4", "Operational Heuristic"),
    # Eq 5 Retrieval & MMR
    ParamSpec("rrf_w_lex", "w_lex", "RRF Weight: BM25 Lexical", 0.45, 0.0, 1.0, 0.05, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("rrf_w_sem", "w_sem", "RRF Weight: Nomic Vector", 0.55, 0.0, 1.0, 0.05, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("rrf_k", "k_rrf", "RRF Rank Constant", 60.0, 10.0, 120.0, 5.0, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("rerank_beta1", "beta_1", "Relevance Exponent", 1.0, 0.1, 3.0, 0.1, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("rerank_beta2", "beta_2", "Quality Exponent", 1.5, 0.1, 3.0, 0.1, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("version_decay_eta", "eta_ver", "Stack-Mismatch Decay", 0.25, 0.0, 1.0, 0.05, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("mmr_mu", "mu", "MMR Relevance vs Diversity", 0.70, 0.10, 1.00, 0.05, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("retrieval_k_pos", "K_pos", "Positive Exemplars Budget", 3.0, 1.0, 6.0, 1.0, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("retrieval_q_pos", "Q_pos", "Exploit Exemplar Min Q", 0.82, 0.70, 0.95, 0.02, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("retrieval_q_explore", "Q_exp", "Explore Exemplar Min Q", 0.68, 0.50, 0.81, 0.02, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("retrieval_q_anti", "Q_anti", "Anti-Pattern Max Q", 0.35, 0.10, 0.50, 0.02, "Eq 5", "Retrieval Heuristic"),
    ParamSpec("fix_pair_min_delta", "dQ_fix", "Fix-Pair Min Delta Q", 0.15, 0.05, 0.40, 0.02, "Eq 5", "Retrieval Heuristic"),
    # Eq 6 LoRA shrinkage
    ParamSpec("lora_prior_kappa", "kappa", "LoRA Prior Evidence Count", 2.5, 0.5, 15.0, 0.5, "Eq 6", "Shrinkage Estimator"),
    ParamSpec("lora_q_base", "Q_base", "Excess-Quality Floor", 0.65, 0.40, 0.80, 0.05, "Eq 6", "Shrinkage Estimator"),
    ParamSpec("lora_burn_min_n", "n_burn", "Burn Guard Min Samples", 6.0, 4.0, 20.0, 1.0, "Eq 6", "Shrinkage Estimator"),
    # Eq 7 UCB & clash matrix
    ParamSpec("ucb_prior_a", "a_ucb", "UCB Beta Prior Successes", 1.5, 0.5, 5.0, 0.1, "Eq 7", "Exploration Heuristic"),
    ParamSpec("ucb_prior_b", "b_ucb", "UCB Beta Prior Failures", 1.5, 0.5, 5.0, 0.1, "Eq 7", "Exploration Heuristic"),
    ParamSpec("ucb_c", "c_ucb", "UCB Exploration Constant", 0.65, 0.05, 2.00, 0.05, "Eq 7", "Exploration Heuristic"),
    ParamSpec("ucb_rho", "rho", "UCB Defect Penalty Weight", 0.20, 0.0, 0.80, 0.05, "Eq 7", "Exploration Heuristic"),
    ParamSpec("clash_pair_shrink_m", "m_pair", "Pair Clash Shrinkage Count", 5.0, 1.0, 15.0, 1.0, "Eq 7", "Statistical Guard"),
    ParamSpec("clash_min_runs", "n_min", "Confirmed Clash Min Co-Runs", 5.0, 3.0, 10.0, 1.0, "Eq 7", "Statistical Guard"),
    ParamSpec("clash_thresh", "Psi_clash", "Clash Detection Threshold", -0.12, -0.30, -0.05, 0.01, "Eq 7", "Statistical Guard"),
    ParamSpec("synergy_thresh", "Psi_syn", "Synergy Detection Threshold", 0.10, 0.05, 0.30, 0.01, "Eq 7", "Statistical Guard"),
    ParamSpec("clash_z_thresh", "z_clash", "Clash SE Margin Multiplier", 2.0, 1.0, 3.5, 0.1, "Eq 7", "Statistical Guard"),
]

HYPERPARAM_SPEC_MAP: dict[str, ParamSpec] = {s.key: s for s in HYPERPARAM_SPECS}


def default_hyperparams() -> dict[str, float]:
    return {s.key: float(s.default) for s in HYPERPARAM_SPECS}


def normalize_rubric_weights(params: dict[str, float]) -> list[float]:
    keys = [f"rubric_weight_{ax}" for ax in AXES]
    raw = [max(0.02, float(params.get(k, HYPERPARAM_SPEC_MAP[k].default))) for k in keys]
    total = sum(raw) or 1.0
    return [v / total for v in raw]


def sanitize_hyperparams(incoming: dict[str, Any], base: dict[str, float] | None = None) -> dict[str, float]:
    merged = dict(base or default_hyperparams())
    for k, v in (incoming or {}).items():
        if k not in HYPERPARAM_SPEC_MAP:
            continue
        spec = HYPERPARAM_SPEC_MAP[k]
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv != fv:  # NaN guard
            continue
        merged[k] = min(spec.max_val, max(spec.min_val, fv))
    # Auto-renormalize rubric weights so sum == 1.0
    w_norm = normalize_rubric_weights(merged)
    for ax, wv in zip(AXES, w_norm):
        merged[f"rubric_weight_{ax}"] = round(wv, 4)
    return merged


def load_dotenv(env_path: Path | None = None) -> None:
    path = env_path or (REPO_ROOT / ".env")
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


PROFILE_SETTING_KEYS: tuple[str, ...] = (
    "llama_server_exe",
    "llama_port",
    "embed_port",
    "vram_mode",
    "llama_ctx_size",
    "llama_extra_flags",
    "models_root",
    "planner_model",
    "vlm_model",
    "vlm_mmproj_path",
    "embed_model",
    "comfy_url",
    "source_workflow_path",
    "local_workflow_path",
    "default_checkpoint",
    "lora_scan_dir",
    "lora_comfy_root",
    "lora_cache_path",
    "lora_notes_path",
    "krea_loras_md",
    "krea_skill_dir",
    "custom_run_presets",
)


def _resolve_profiles_paths(
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> tuple[Path, Path]:
    if profiles_dir is not None:
        p_dir = Path(profiles_dir)
        a_file = Path(active_file) if active_file is not None else (p_dir.parent / "active_profile.json")
        return p_dir, a_file
    env_dir = os.environ.get("REFINER_PROFILES_DIR")
    if env_dir:
        p_dir = Path(env_dir)
        a_file = Path(active_file) if active_file is not None else (p_dir.parent / "active_profile.json")
        return p_dir, a_file
    return PROFILES_DIR, (Path(active_file) if active_file is not None else ACTIVE_PROFILE_FILE)


def slugify_profile_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", (name or "").strip().lower()).strip("-_")
    return slug[:48] or "default"


def load_base_runtime_settings() -> dict[str, Any]:
    load_dotenv()
    sync_cfg_path = REPO_ROOT / "lora_sync_config.json"
    sync_cfg: dict[str, Any] = {}
    if sync_cfg_path.is_file():
        try:
            sync_cfg = json.loads(sync_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            sync_cfg = {}

    krea_target = (sync_cfg.get("targets") or {}).get("krea") or {}
    llama_port = int(os.environ.get("LLAMA_SERVER_PORT") or str(LLAMA_SERVER_PORT))
    embed_port = int(os.environ.get("LLAMA_EMBED_PORT") or str(LLAMA_EMBED_PORT))
    llama_exe = Path(os.environ.get("LLAMA_SERVER_EXE") or str(LLAMA_SERVER_EXE_DEFAULT))
    models_root = Path(os.environ.get("MODELS_ROOT") or str(MODELS_ROOT_DEFAULT))
    comfy_url = (os.environ.get("COMFY_URL") or "http://127.0.0.1:8188").rstrip("/")
    planner_model = os.environ.get("REFINER_PLANNER_MODEL") or str(DEFAULT_PLANNER_GGUF)
    vlm_model = os.environ.get("REFINER_VLM_MODEL") or str(DEFAULT_VLM_GGUF)
    vlm_mmproj_path = os.environ.get("REFINER_VLM_MMPROJ") or ""
    embed_model = os.environ.get("REFINER_EMBED_MODEL") or str(DEFAULT_EMBED_GGUF)
    studio_port = int(os.environ.get("REFINER_STUDIO_PORT") or "8420")
    vram_mode = os.environ.get("REFINER_VRAM_MODE") or "ram_warm_ping_pong"
    if vram_mode not in VRAM_MODES:
        vram_mode = "ram_warm_ping_pong"

    return {
        "active_profile": "default",
        "llama_server_exe": str(llama_exe),
        "models_root": str(models_root),
        "llama_server_url": f"http://127.0.0.1:{llama_port}/v1",
        "llama_embed_url": f"http://127.0.0.1:{embed_port}/v1",
        "llama_port": llama_port,
        "embed_port": embed_port,
        "llama_ctx_size": int(os.environ.get("LLAMA_CTX_SIZE") or str(DEFAULT_LLAMA_CTX_SIZE)),
        "llama_extra_flags": os.environ.get("LLAMA_EXTRA_FLAGS") or DEFAULT_LLAMA_EXTRA_FLAGS,
        "comfy_url": comfy_url,
        "planner_model": planner_model,
        "vlm_model": vlm_model,
        "vlm_mmproj_path": vlm_mmproj_path,
        "embed_model": embed_model,
        "studio_port": studio_port,
        "vram_mode": vram_mode,
        "default_checkpoint": os.environ.get("REFINER_DEFAULT_CHECKPOINT") or DEFAULT_CHECKPOINT_NAME,
        "lora_scan_dir": str(krea_target.get("scan_dir") or (Path.home() / "ComfyUI" / "models" / "loras" / "Krea")),
        "lora_comfy_root": str(krea_target.get("comfy_root") or (Path.home() / "ComfyUI" / "models" / "loras")),
        "lora_cache_path": str(REPO_ROOT / sync_cfg.get("cache_file", "lora_cache.json")),
        "lora_notes_path": str(REPO_ROOT / sync_cfg.get("notes_file", "my_lora_notes.json")),
        "krea_loras_md": str(REPO_ROOT / krea_target.get("output_md", "krea2-prompting/references/my-loras.md")),
        "krea_skill_dir": str(REPO_ROOT / "krea2-prompting"),
        "source_workflow_path": str(DEFAULT_SOURCE_WORKFLOW),
        "local_workflow_path": str(LOCAL_WORKFLOW_PATH),
        "custom_run_presets": [],
    }


def _sanitize_custom_run_presets(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        pid = slugify_profile_name(str(item.get("id") or item.get("label") or ""))
        if not pid or pid in seen:
            continue
        seen.add(pid)
        mode = str(item.get("mode") or "batch_wave").strip()
        if mode not in ("interactive", "batch_wave"):
            mode = "batch_wave"
        vram_mode = str(item.get("vram_mode") or "wave_ping_pong").strip()
        if vram_mode not in VRAM_MODES:
            vram_mode = "wave_ping_pong"
        try:
            wave_size = max(1, min(50, int(item.get("wave_size", 5))))
        except (TypeError, ValueError):
            wave_size = 5
        try:
            max_waves = max(1, min(20, int(item.get("max_waves", 2))))
        except (TypeError, ValueError):
            max_waves = 2
        if mode == "interactive":
            wave_size = 1
        try:
            target_images = max(1, min(250, int(item.get("target_images", wave_size * max_waves))))
        except (TypeError, ValueError):
            target_images = max(1, wave_size * max_waves)
        out.append({
            "id": pid,
            "label": str(item.get("label") or pid).strip()[:48] or pid,
            "stage": int(item.get("stage") or 99),
            "description": str(item.get("description") or "").strip()[:180],
            "mode": mode,
            "wave_size": wave_size,
            "max_waves": max_waves,
            "target_images": target_images,
            "vram_mode": vram_mode,
            "skip_critic": bool(item.get("skip_critic", False)),
            "next_preset_id": slugify_profile_name(str(item.get("next_preset_id") or "")) if item.get("next_preset_id") else "",
            "builtin": False,
        })
    return out


def get_effective_run_presets(settings: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    s = settings if settings is not None else load_runtime_settings()
    custom = _sanitize_custom_run_presets(s.get("custom_run_presets"))
    by_id: dict[str, dict[str, Any]] = {p["id"]: dict(p) for p in DEFAULT_RUN_PRESETS}
    order: list[str] = [p["id"] for p in DEFAULT_RUN_PRESETS]
    for cp in custom:
        if cp["id"] in by_id:
            merged = {**by_id[cp["id"]], **cp, "builtin": True}
            by_id[cp["id"]] = merged
        else:
            by_id[cp["id"]] = cp
            order.append(cp["id"])
    return [by_id[k] for k in order]


def upsert_custom_run_preset(
    preset: dict[str, Any],
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    cleaned = _sanitize_custom_run_presets([preset])
    if not cleaned:
        raise ValueError("Invalid run preset payload (label/id required).")
    new_p = cleaned[0]
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    active_prof = ensure_default_profile(profiles_dir=p_dir, active_file=a_file)
    cur_settings = dict(active_prof.get("settings") or {})
    existing = _sanitize_custom_run_presets(cur_settings.get("custom_run_presets"))
    updated = [p for p in existing if p["id"] != new_p["id"]]
    updated.append(new_p)
    cur_settings["custom_run_presets"] = updated
    save_profile(
        name=active_prof["name"],
        settings=cur_settings,
        description=str(active_prof.get("description") or ""),
        activate=True,
        profiles_dir=p_dir,
        active_file=a_file,
    )
    return new_p


def delete_custom_run_preset(
    preset_id: str,
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    pid = slugify_profile_name(preset_id)
    builtin_ids = {p["id"] for p in DEFAULT_RUN_PRESETS}
    if pid in builtin_ids:
        raise ValueError(f"Built-in run preset '{pid}' cannot be deleted.")
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    active_prof = ensure_default_profile(profiles_dir=p_dir, active_file=a_file)
    cur_settings = dict(active_prof.get("settings") or {})
    existing = _sanitize_custom_run_presets(cur_settings.get("custom_run_presets"))
    remaining = [p for p in existing if p["id"] != pid]
    if len(remaining) == len(existing):
        raise FileNotFoundError(f"Custom run preset '{pid}' not found.")
    cur_settings["custom_run_presets"] = remaining
    save_profile(
        name=active_prof["name"],
        settings=cur_settings,
        description=str(active_prof.get("description") or ""),
        activate=True,
        profiles_dir=p_dir,
        active_file=a_file,
    )
    return {"deleted": pid}


def _sanitize_profile_settings(raw: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    out = {k: base[k] for k in PROFILE_SETTING_KEYS if k in base}
    for k in PROFILE_SETTING_KEYS:
        if k not in raw or raw[k] is None:
            continue
        val = raw[k]
        if k in ("llama_port", "embed_port", "llama_ctx_size"):
            try:
                iv = int(val)
                if k == "llama_ctx_size":
                    out[k] = max(2048, min(131072, iv))
                else:
                    out[k] = max(1024, min(65535, iv))
            except (TypeError, ValueError):
                pass
        elif k == "vram_mode":
            sv = str(val).strip()
            out[k] = sv if sv in VRAM_MODES else out[k]
        elif k == "comfy_url":
            sv = str(val).strip().rstrip("/")
            if sv:
                out[k] = sv
        elif k == "custom_run_presets":
            out[k] = _sanitize_custom_run_presets(val)
        else:
            out[k] = str(val).strip()
    return out


def get_active_profile_name(
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> str:
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    if a_file.is_file():
        try:
            data = json.loads(a_file.read_text(encoding="utf-8"))
            name = slugify_profile_name(str(data.get("active_profile") or ""))
            if (p_dir / f"{name}.json").is_file():
                return name
        except Exception:
            pass
    if p_dir.is_dir():
        existing = sorted(p_dir.glob("*.json"))
        if existing:
            return existing[0].stem
    return "default"


def ensure_default_profile(
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    p_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p_dir.glob("*.json"))
    if not existing:
        base = load_base_runtime_settings()
        return save_profile(
            name="default",
            settings=base,
            description="Auto-created default ComfyUI / Krea 2 profile",
            activate=True,
            profiles_dir=p_dir,
            active_file=a_file,
        )
    active_name = get_active_profile_name(p_dir, a_file)
    if not a_file.is_file():
        a_file.parent.mkdir(parents=True, exist_ok=True)
        a_file.write_text(json.dumps({"active_profile": active_name}, indent=2), encoding="utf-8")
    return load_profile(active_name, profiles_dir=p_dir)


def load_profile(
    name: str,
    profiles_dir: Path | str | None = None,
) -> dict[str, Any]:
    p_dir, _ = _resolve_profiles_paths(profiles_dir, None)
    slug = slugify_profile_name(name)
    fp = p_dir / f"{slug}.json"
    if not fp.is_file():
        raise FileNotFoundError(f"Settings profile '{slug}' not found at {fp}")
    raw = json.loads(fp.read_text(encoding="utf-8"))
    base = load_base_runtime_settings()
    settings = _sanitize_profile_settings(raw.get("settings") or raw, base)
    return {
        "name": slug,
        "display_name": str(raw.get("display_name") or slug),
        "description": str(raw.get("description") or ""),
        "updated_at": str(raw.get("updated_at") or ""),
        "path": str(fp),
        "settings": settings,
    }


def save_profile(
    name: str,
    settings: dict[str, Any],
    description: str = "",
    activate: bool = True,
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    p_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify_profile_name(name)
    base = load_base_runtime_settings()
    clean = _sanitize_profile_settings(settings, base)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "name": slug,
        "display_name": (name or slug).strip() or slug,
        "description": description.strip(),
        "updated_at": now,
        "settings": clean,
    }
    fp = p_dir / f"{slug}.json"
    tmp = fp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(fp)
    if activate:
        a_file.parent.mkdir(parents=True, exist_ok=True)
        a_file.write_text(json.dumps({"active_profile": slug, "updated_at": now}, indent=2), encoding="utf-8")
    return {**payload, "path": str(fp)}


def activate_profile(
    name: str,
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    prof = load_profile(name, profiles_dir=p_dir)
    a_file.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    a_file.write_text(json.dumps({"active_profile": prof["name"], "updated_at": now}, indent=2), encoding="utf-8")
    return prof


def delete_profile(
    name: str,
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    slug = slugify_profile_name(name)
    files = sorted(p_dir.glob("*.json")) if p_dir.is_dir() else []
    if len(files) <= 1:
        raise ValueError("Cannot delete the last remaining settings profile.")
    fp = p_dir / f"{slug}.json"
    if not fp.is_file():
        raise FileNotFoundError(f"Settings profile '{slug}' not found.")
    fp.unlink()
    active = get_active_profile_name(p_dir, a_file)
    if active == slug:
        remaining = sorted(p_dir.glob("*.json"))
        active = remaining[0].stem
        a_file.write_text(json.dumps({"active_profile": active}, indent=2), encoding="utf-8")
    return {"deleted": slug, "active_profile": active}


def list_profiles(
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    ensure_default_profile(p_dir, a_file)
    active = get_active_profile_name(p_dir, a_file)
    items: list[dict[str, Any]] = []
    for fp in sorted(p_dir.glob("*.json")):
        try:
            prof = load_profile(fp.stem, profiles_dir=p_dir)
            prof["is_active"] = prof["name"] == active
            items.append(prof)
        except Exception:
            continue
    return {"active_profile": active, "profiles": items}


def validate_profile_dependencies(settings: dict[str, Any], check_comfy: bool = True) -> list[dict[str, Any]]:
    """Fast, safe on-disk + optional ComfyUI HTTP reachability check for all profile paths & dependencies."""
    checks: list[dict[str, Any]] = []

    def _file_check(key: str, label: str, category: str, path_str: str, required: bool = True) -> dict[str, Any]:
        p = Path(path_str) if path_str else Path("")
        ok = bool(path_str) and p.is_file()
        sev = "ok" if ok else ("error" if required else "warn")
        detail = f"Found ({p.stat().st_size // 1024} KB)" if ok else ("Missing path" if not path_str else "File not found on disk")
        return {"key": key, "label": label, "category": category, "path": path_str, "ok": ok, "severity": sev, "detail": detail}

    llama_raw = str(settings.get("llama_server_exe") or "")
    llama_resolved = resolve_executable_path(llama_raw)
    checks.append({
        "key": "llama_server_exe",
        "label": "llama-server Binary",
        "category": "llama.cpp",
        "path": str(llama_resolved or llama_raw),
        "ok": llama_resolved is not None,
        "severity": "ok" if llama_resolved is not None else "error",
        "detail": (
            f"Found ({llama_resolved.stat().st_size // 1024} KB)"
            if llama_resolved is not None
            else ("Missing path" if not llama_raw else "Executable not found on disk or PATH")
        ),
    })

    mroot = str(settings.get("models_root") or "")
    mroot_p = Path(mroot) if mroot else Path("")
    mroot_ok = bool(mroot) and mroot_p.is_dir()
    gguf_count = sum(1 for _ in mroot_p.rglob("*.gguf")) if mroot_ok else 0
    checks.append({
        "key": "models_root",
        "label": "Local GGUF Models Folder",
        "category": "Models",
        "path": mroot,
        "ok": mroot_ok,
        "severity": "ok" if mroot_ok else "error",
        "detail": f"Directory found ({gguf_count} GGUFs)" if mroot_ok else "Directory not found",
    })

    checks.append(_file_check("planner_model", "Phase A Text Planner GGUF", "Models", str(settings.get("planner_model") or "")))

    from .vram_orchestrator import find_mmproj_for_model

    vlm_str = str(settings.get("vlm_model") or "")
    vlm_p = Path(vlm_str) if vlm_str else Path("")
    vlm_ok = bool(vlm_str) and vlm_p.is_file()
    vlm_mmproj_str = str(settings.get("vlm_mmproj_path") or "")
    models_root_str = str(settings.get("models_root") or "")
    resolved_mm = (
        find_mmproj_for_model(
            vlm_p,
            models_root=models_root_str or None,
            explicit_mmproj=vlm_mmproj_str or None,
            configured_vlm_model=vlm_str or None,
        )
        if vlm_ok
        else None
    )
    mm_ok = vlm_ok and resolved_mm is not None
    mm_detail = "GGUF file not found"
    if vlm_ok and resolved_mm is not None:
        source_note = "same folder" if resolved_mm.parent == vlm_p.parent else f"paired from {resolved_mm.parent.name}"
        mm_detail = f"Model + {resolved_mm.name} ({source_note})"
    elif vlm_ok:
        mm_detail = "Model found, missing matching mmproj*.gguf (set VLM mmproj Override)"

    checks.append({
        "key": "vlm_model",
        "label": "Phase C Vision Critic GGUF + mmproj",
        "category": "Models",
        "path": vlm_str,
        "ok": mm_ok,
        "severity": "ok" if mm_ok else ("warn" if vlm_ok else "error"),
        "detail": mm_detail,
    })

    if vlm_mmproj_str:
        checks.append(_file_check("vlm_mmproj_path", "Vision mmproj Override GGUF", "Models", vlm_mmproj_str, required=True))
    else:
        checks.append({
            "key": "vlm_mmproj_path",
            "label": "Vision mmproj Override GGUF",
            "category": "Models",
            "path": "",
            "ok": True,
            "severity": "ok",
            "detail": "Auto-pair by folder/family",
        })

    checks.append(_file_check("embed_model", "Nomic CPU Embedder GGUF", "Models", str(settings.get("embed_model") or ""), required=False))

    comfy_url = str(settings.get("comfy_url") or "").rstrip("/")
    comfy_ok = False
    comfy_detail = "Reachability probe skipped"
    if check_comfy and comfy_url:
        try:
            import httpx
            with httpx.Client(timeout=1.5) as client:
                r = client.get(f"{comfy_url}/system_stats")
                comfy_ok = r.status_code == 200
                comfy_detail = "Online (/system_stats 200)" if comfy_ok else f"HTTP {r.status_code}"
        except Exception as exc:
            comfy_detail = f"Offline / unreachable ({type(exc).__name__})"
    checks.append({
        "key": "comfy_url",
        "label": "ComfyUI API Endpoint",
        "category": "ComfyUI",
        "path": comfy_url,
        "ok": comfy_ok,
        "severity": "ok" if comfy_ok else "warn",
        "detail": comfy_detail,
    })

    src_wf = str(settings.get("source_workflow_path") or "")
    loc_wf = str(settings.get("local_workflow_path") or "")
    wf_ok = (bool(src_wf) and Path(src_wf).is_file()) or (bool(loc_wf) and Path(loc_wf).is_file())
    checks.append({
        "key": "source_workflow_path",
        "label": "Base Krea 2 ComfyUI Workflow JSON",
        "category": "ComfyUI",
        "path": src_wf or loc_wf,
        "ok": wf_ok,
        "severity": "ok" if wf_ok else "warn",
        "detail": "Workflow JSON found" if wf_ok else "Neither source nor local cached workflow JSON found (will use built-in graph)",
    })

    scan_dir = str(settings.get("lora_scan_dir") or "")
    scan_ok = bool(scan_dir) and Path(scan_dir).is_dir()
    checks.append({
        "key": "lora_scan_dir",
        "label": "LoRA Scan Folder (Krea)",
        "category": "LoRAs & Skills",
        "path": scan_dir,
        "ok": scan_ok,
        "severity": "ok" if scan_ok else "warn",
        "detail": "Folder reachable" if scan_ok else "Folder not found (drive unmounted or ComfyUI-only mode)",
    })

    checks.append(_file_check("lora_cache_path", "LoRA Metadata Cache (lora_cache.json)", "LoRAs & Skills", str(settings.get("lora_cache_path") or ""), required=False))
    checks.append(_file_check("lora_notes_path", "LoRA Overrides (my_lora_notes.json)", "LoRAs & Skills", str(settings.get("lora_notes_path") or ""), required=False))
    checks.append(_file_check("krea_loras_md", "LoRA Prompt Catalog (my-loras.md)", "LoRAs & Skills", str(settings.get("krea_loras_md") or ""), required=False))

    skill_dir = str(settings.get("krea_skill_dir") or "")
    skill_md_ok = bool(skill_dir) and (Path(skill_dir) / "SKILL.md").is_file()
    checks.append({
        "key": "krea_skill_dir",
        "label": "Krea 2 Prompting Skill (SKILL.md)",
        "category": "LoRAs & Skills",
        "path": skill_dir,
        "ok": skill_md_ok,
        "severity": "ok" if skill_md_ok else "error",
        "detail": "SKILL.md present" if skill_md_ok else "Missing SKILL.md in skill directory",
    })
    return checks


def load_runtime_settings(
    profile_name: str | None = None,
    profiles_dir: Path | str | None = None,
    active_file: Path | str | None = None,
) -> dict[str, Any]:
    merged = load_base_runtime_settings()
    p_dir, a_file = _resolve_profiles_paths(profiles_dir, active_file)
    target = slugify_profile_name(profile_name) if profile_name else get_active_profile_name(p_dir, a_file)
    prof_file = p_dir / f"{target}.json"
    if prof_file.is_file():
        try:
            prof = load_profile(target, profiles_dir=p_dir)
            merged.update(prof["settings"])
            merged["active_profile"] = prof["name"]
        except Exception:
            pass
    merged["llama_server_url"] = f"http://127.0.0.1:{int(merged['llama_port'])}/v1"
    merged["llama_embed_url"] = f"http://127.0.0.1:{int(merged['embed_port'])}/v1"
    return merged


def ensure_data_dirs() -> None:
    for d in (DATA_DIR, RUNS_DIR, WINNERS_DIR, WORKFLOWS_DIR, PROFILES_DIR):
        d.mkdir(parents=True, exist_ok=True)
