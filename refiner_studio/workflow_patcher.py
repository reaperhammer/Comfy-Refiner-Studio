"""3-Tier Krea 2 API Workflow Patcher & Guardrail Validator."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz, process

from .catalog import infer_category, normalize_comfy_path
from .config import (
    DEFAULT_SOURCE_WORKFLOW,
    LOCAL_WORKFLOW_PATH,
    RESOLUTION_PRESETS,
    ensure_data_dirs,
    load_runtime_settings,
)

# Standard Krea 2 Turbo API node IDs
NODE_KSAMPLER = "2"
NODE_VAE_DECODE = "3"
NODE_VAE = "4"
NODE_POS_PROMPT = "6"
NODE_NEG_ZERO = "8"
NODE_CLIP = "13"
NODE_CKPT = "27"
NODE_LORA_SLIDERS = "182"
NODE_LORA_ACTION = "34"
NODE_LORA_STYLE = "152"
NODE_SEED = "156"
NODE_LATENT = "284"
NODE_SAVE = "145"

DISCONNECTED_LATENT_NODES = {
    "10", "206", "207", "208", "209", "210", "211", "212", "213", "214",
    "215", "216", "217", "218", "219", "220", "221", "222", "223", "224",
    "225", "226", "227", "228", "229", "230", "231", "232", "238", "281",
}
UI_COMPARER_NODES = {"138", "157", "166", "176", "198"}

ALLOWED_RESOLUTIONS: set[tuple[int, int]] = {(p["width"], p["height"]) for p in RESOLUTION_PRESETS}


def _fallback_base_workflow() -> dict[str, Any]:
    """Minimal clean Krea 2 Turbo API graph used when no external workflow JSON is supplied."""
    return {
        NODE_CKPT: {
            "inputs": {"ckpt_name": "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"},
            "class_type": "CheckpointLoaderSimple",
            "_meta": {"title": "Load Checkpoint"},
        },
        NODE_CLIP: {
            "inputs": {
                "clip_name": "Krea2/qwen3VLInstruct4bHeretic_int8Convrot.safetensors",
                "type": "krea2",
                "device": "default",
            },
            "class_type": "CLIPLoader",
            "_meta": {"title": "CLIP Loader - Krea2"},
        },
        NODE_VAE: {
            "inputs": {"vae_name": "qwen/Qwen_Image-VAE.safetensors"},
            "class_type": "VAELoader",
            "_meta": {"title": "VAE Loader"},
        },
        NODE_LORA_SLIDERS: {
            "inputs": {
                "PowerLoraLoaderHeaderWidget": {"type": "PowerLoraLoaderHeaderWidget"},
                "➕ Add Lora": "",
                "model": [NODE_CKPT, 0],
                "clip": [NODE_CLIP, 0],
            },
            "class_type": "Power Lora Loader (rgthree)",
            "_meta": {"title": "Sliders"},
        },
        NODE_LORA_ACTION: {
            "inputs": {
                "PowerLoraLoaderHeaderWidget": {"type": "PowerLoraLoaderHeaderWidget"},
                "➕ Add Lora": "",
                "model": [NODE_LORA_SLIDERS, 0],
                "clip": [NODE_LORA_SLIDERS, 1],
            },
            "class_type": "Power Lora Loader (rgthree)",
            "_meta": {"title": "Action / Character LoRAs"},
        },
        NODE_LORA_STYLE: {
            "inputs": {
                "PowerLoraLoaderHeaderWidget": {"type": "PowerLoraLoaderHeaderWidget"},
                "➕ Add Lora": "",
                "model": [NODE_LORA_ACTION, 0],
                "clip": [NODE_LORA_ACTION, 1],
            },
            "class_type": "Power Lora Loader (rgthree)",
            "_meta": {"title": "Style / Realism LoRAs"},
        },
        NODE_POS_PROMPT: {
            "inputs": {"text": "", "clip": [NODE_LORA_STYLE, 1]},
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "Positive Prompt"},
        },
        NODE_NEG_ZERO: {
            "inputs": {"conditioning": [NODE_POS_PROMPT, 0]},
            "class_type": "ConditioningZeroOut",
            "_meta": {"title": "Negative (Zero Out)"},
        },
        NODE_LATENT: {
            "inputs": {"width": 1536, "height": 1024, "batch_size": 1},
            "class_type": "EmptyLatentImage",
            "_meta": {"title": "Empty Latent Image"},
        },
        NODE_KSAMPLER: {
            "inputs": {
                "seed": 42,
                "steps": 8,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1,
                "model": [NODE_LORA_STYLE, 0],
                "positive": [NODE_POS_PROMPT, 0],
                "negative": [NODE_NEG_ZERO, 0],
                "latent_image": [NODE_LATENT, 0],
            },
            "class_type": "KSampler",
            "_meta": {"title": "KSampler"},
        },
        NODE_VAE_DECODE: {
            "inputs": {"samples": [NODE_KSAMPLER, 0], "vae": [NODE_VAE, 0]},
            "class_type": "VAEDecode",
            "_meta": {"title": "VAE Decode"},
        },
        NODE_SAVE: {
            "inputs": {"filename_prefix": "krea2/refiner_studio_", "images": [NODE_VAE_DECODE, 0]},
            "class_type": "SaveImage",
            "_meta": {"title": "Save Image"},
        },
    }


def strip_ui_only_nodes(raw_graph: dict[str, Any]) -> dict[str, Any]:
    """Remove the 30 disconnected EmptyLatentImage presets and 5 UI-only Image Comparer nodes."""
    cleaned = copy.deepcopy(raw_graph)
    active_latent_id = NODE_LATENT
    ks = cleaned.get(NODE_KSAMPLER)
    if isinstance(ks, dict):
        lat_link = (ks.get("inputs") or {}).get("latent_image")
        if isinstance(lat_link, list) and lat_link:
            active_latent_id = str(lat_link[0])

    for nid in list(cleaned.keys()):
        node = cleaned[nid]
        ctype = node.get("class_type", "")
        if nid in UI_COMPARER_NODES or ctype == "Image Comparer (rgthree)":
            del cleaned[nid]
        elif (nid in DISCONNECTED_LATENT_NODES or ctype == "EmptyLatentImage") and nid != active_latent_id:
            del cleaned[nid]

    # Ensure active latent is stored at NODE_LATENT for uniform patching
    if active_latent_id != NODE_LATENT and active_latent_id in cleaned:
        cleaned[NODE_LATENT] = cleaned.pop(active_latent_id)
        if NODE_KSAMPLER in cleaned:
            cleaned[NODE_KSAMPLER]["inputs"]["latent_image"] = [NODE_LATENT, 0]

    return cleaned


def load_or_import_base_workflow(
    source_path: Path | str | None = None,
    local_path: Path | str | None = None,
) -> dict[str, Any]:
    ensure_data_dirs()
    settings = load_runtime_settings()
    loc = Path(local_path or settings.get("local_workflow_path") or LOCAL_WORKFLOW_PATH)
    if loc.is_file():
        return strip_ui_only_nodes(json.loads(loc.read_text(encoding="utf-8")))

    src = Path(source_path or settings.get("source_workflow_path") or DEFAULT_SOURCE_WORKFLOW)
    if src.is_file():
        raw = json.loads(src.read_text(encoding="utf-8"))
        cleaned = strip_ui_only_nodes(raw)
        loc.parent.mkdir(parents=True, exist_ok=True)
        loc.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8")
        return cleaned

    return _fallback_base_workflow()


def _resolve_lora_name(
    requested: str,
    valid_loras: list[str],
    fuzzy_cutoff: float = 78.0,
) -> tuple[str | None, str | None]:
    """Normalize slash separator and fuzzy-match near-miss paths (e.g. missing subfolder)."""
    norm = normalize_comfy_path(requested)
    if not valid_loras:
        return norm, None
    valid_set = set(valid_loras)
    if norm in valid_set:
        return norm, None

    # Exact case-insensitive or basename match first
    lower_map = {v.lower(): v for v in valid_loras}
    if norm.lower() in lower_map:
        matched = lower_map[norm.lower()]
        return matched, f"case_normalized: {requested} -> {matched}"

    req_base = norm.split("/")[-1].lower()
    base_matches = [v for v in valid_loras if v.split("/")[-1].lower() == req_base]
    if len(base_matches) == 1:
        return base_matches[0], f"subfolder_resolved: {requested} -> {base_matches[0]}"

    # RapidFuzz fallback
    hit = process.extractOne(norm, valid_loras, scorer=fuzz.WRatio)
    if hit and hit[1] >= fuzzy_cutoff:
        return str(hit[0]), f"fuzzy_matched ({hit[1]:.0f}%): {requested} -> {hit[0]}"

    return None, f"invalid_lora_rejected: {requested}"


def _nearest_resolution_preset(width: int, height: int) -> tuple[int, int]:
    if (width, height) in ALLOWED_RESOLUTIONS:
        return width, height
    best = min(
        RESOLUTION_PRESETS,
        key=lambda p: abs(p["width"] - width) + abs(p["height"] - height),
    )
    return int(best["width"]), int(best["height"])


def _populate_power_lora_node(
    node: dict[str, Any],
    entries: list[tuple[str, float]],
    model_link: list[Any],
    clip_link: list[Any],
) -> None:
    inputs: dict[str, Any] = {
        "PowerLoraLoaderHeaderWidget": {"type": "PowerLoraLoaderHeaderWidget"},
    }
    for idx, (lora_path, strength) in enumerate(entries, start=1):
        inputs[f"lora_{idx}"] = {
            "on": True,
            "lora": lora_path,
            "strength": round(float(strength), 4),
        }
    inputs["➕ Add Lora"] = ""
    inputs["model"] = model_link
    inputs["clip"] = clip_link
    node["inputs"] = inputs


def patch_and_validate_workflow(
    base_graph: dict[str, Any],
    params: dict[str, Any],
    catalog: dict[str, Any] | None = None,
    pinned_loras: list[str] | None = None,
    banned_loras: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Apply 3-Tier guardrails, validate enums, and produce ready-to-queue ComfyUI API JSON.

    Returns (patched_graph, effective_params, warnings).
    """
    graph = strip_ui_only_nodes(base_graph)
    warnings: list[str] = []

    cat_loras_list = (catalog or {}).get("loras") or []
    cat_by_path = {normalize_comfy_path(x["lora_path"]): x for x in cat_loras_list}
    valid_lora_pool = list((catalog or {}).get("all_live_loras") or cat_by_path.keys())
    valid_ckpts = list((catalog or {}).get("checkpoints") or [])
    valid_clips = list((catalog or {}).get("clips") or [])
    valid_vaes = list((catalog or {}).get("vaes") or [])
    valid_samplers = list((catalog or {}).get("samplers") or ["euler", "er_sde"])
    valid_schedulers = list((catalog or {}).get("schedulers") or ["simple", "beta", "beta57"])

    def _resolve_model_asset(
        requested: str,
        pool: list[str],
        label: str,
        preferred_tokens: tuple[str, ...],
    ) -> str:
        norm = normalize_comfy_path(requested)
        if not pool or norm in pool:
            return norm
        lower_map = {v.lower(): v for v in pool}
        if norm.lower() in lower_map:
            matched = lower_map[norm.lower()]
            warnings.append(f"{label}_resolved: {norm} -> {matched}")
            return matched
        req_base = norm.split("/")[-1].lower()
        base_hits = [v for v in pool if v.split("/")[-1].lower() == req_base]
        if base_hits:
            warnings.append(f"{label}_resolved: {norm} -> {base_hits[0]}")
            return base_hits[0]
        hit = process.extractOne(norm, pool, scorer=fuzz.WRatio)
        if hit and hit[1] >= 75.0:
            warnings.append(f"{label}_resolved: {norm} -> {hit[0]}")
            return str(hit[0])
        for tok in preferred_tokens:
            pref = [v for v in pool if tok in v.lower()]
            if pref:
                warnings.append(f"{label}_fallback_to_available: {norm} -> {pref[0]}")
                return pref[0]
        warnings.append(f"{label}_fallback_to_default: {norm} -> {pool[0]}")
        return pool[0]

    # --- Tier 3: Checkpoint / UNET, CLIP, VAE & CFG hard guardrails ---
    ckpt_node = graph.get(NODE_CKPT) or {}
    ckpt_field = "unet_name" if ckpt_node.get("class_type") == "UNETLoader" else "ckpt_name"
    cur_ckpt = normalize_comfy_path(
        params.get("checkpoint")
        or (ckpt_node.get("inputs", {}) or {}).get(ckpt_field, "")
    )
    if valid_ckpts and ckpt_field == "ckpt_name" and cur_ckpt not in valid_ckpts:
        hit = process.extractOne(cur_ckpt, valid_ckpts, scorer=fuzz.WRatio)
        if hit and hit[1] >= 75.0:
            warnings.append(f"checkpoint_resolved: {cur_ckpt} -> {hit[0]}")
            cur_ckpt = str(hit[0])
        else:
            warnings.append(f"checkpoint_fallback_to_default: {cur_ckpt} -> {valid_ckpts[0]}")
            cur_ckpt = valid_ckpts[0]
    if NODE_CKPT in graph and cur_ckpt:
        graph[NODE_CKPT]["inputs"][ckpt_field] = cur_ckpt

    # Auto-resolve CLIP & VAE against live ComfyUI /object_info so different subfolder/variant names work out of the box
    if NODE_CLIP in graph and valid_clips:
        cur_clip = str((graph[NODE_CLIP].get("inputs") or {}).get("clip_name") or "")
        if cur_clip:
            graph[NODE_CLIP]["inputs"]["clip_name"] = _resolve_model_asset(
                cur_clip,
                valid_clips,
                "clip",
                ("krea", "qwen3vl", "qwen3_vl", "qwen3-vl", "qwen3", "qwen"),
            )
    if NODE_VAE in graph and valid_vaes:
        cur_vae = str((graph[NODE_VAE].get("inputs") or {}).get("vae_name") or "")
        if cur_vae:
            graph[NODE_VAE]["inputs"]["vae_name"] = _resolve_model_asset(
                cur_vae, valid_vaes, "vae", ("qwen", "krea")
            )

    # Hard-lock CFG to 1.0 on Krea 2 Turbo
    req_cfg = float(params.get("cfg", 1.0))
    if abs(req_cfg - 1.0) > 1e-6:
        warnings.append(f"cfg_locked_to_1.0 (requested {req_cfg})")
    cfg = 1.0

    # --- Tier 2: Steps, Sampler, Scheduler, Resolution ---
    req_steps = int(params.get("steps", 8))
    steps = max(8, min(14, req_steps))
    if steps != req_steps:
        warnings.append(f"steps_clamped: {req_steps} -> {steps}")

    sampler = str(params.get("sampler") or "euler")
    if sampler not in valid_samplers:
        warnings.append(f"sampler_fallback: {sampler} -> euler")
        sampler = "euler" if "euler" in valid_samplers else valid_samplers[0]

    scheduler = str(params.get("scheduler") or "simple")
    if scheduler not in valid_schedulers:
        warnings.append(f"scheduler_fallback: {scheduler} -> simple")
        scheduler = "simple" if "simple" in valid_schedulers else valid_schedulers[0]

    req_w = int(params.get("width", 1536))
    req_h = int(params.get("height", 1024))
    width, height = _nearest_resolution_preset(req_w, req_h)
    if (width, height) != (req_w, req_h):
        warnings.append(f"resolution_snapped_to_preset: {req_w}x{req_h} -> {width}x{height}")

    # --- Tier 1: Prompt, Seed, LoRAs (max 3 main + max 4 sliders) ---
    prompt_text = str(params.get("prompt_text") or "").strip()
    if NODE_POS_PROMPT in graph:
        graph[NODE_POS_PROMPT]["inputs"]["text"] = prompt_text

    seed = int(params.get("seed") or random.randint(1, 2**50 - 1))
    if NODE_SEED in graph:
        graph[NODE_SEED]["inputs"]["seed"] = seed

    banned_set = {normalize_comfy_path(x) for x in (banned_loras or [])}
    pinned_set = {normalize_comfy_path(x) for x in (pinned_loras or [])}

    raw_loras = params.get("loras") or {}
    if isinstance(raw_loras, list):
        parsed_req: list[tuple[str, float]] = [
            (str(x.get("name") or x.get("lora") or ""), float(x.get("strength", 0.8)))
            for x in raw_loras
            if isinstance(x, dict)
        ]
    elif isinstance(raw_loras, dict):
        parsed_req = [(str(k), float(v)) for k, v in raw_loras.items()]
    else:
        parsed_req = []

    # Ensure pinned LoRAs are always present
    req_norm_keys = {normalize_comfy_path(k) for k, _ in parsed_req}
    for pin in pinned_set:
        if pin not in req_norm_keys and pin not in banned_set:
            meta = cat_by_path.get(pin) or {}
            parsed_req.insert(0, (pin, float(meta.get("learned_w", meta.get("prior_w", 0.85)))))

    sliders_bucket: list[tuple[str, float]] = []
    action_bucket: list[tuple[str, float]] = []
    style_bucket: list[tuple[str, float]] = []
    effective_loras: dict[str, float] = {}
    seen: set[str] = set()
    main_count = 0

    for raw_name, raw_w in parsed_req:
        if abs(raw_w) < 1e-4:
            continue
        resolved, note = _resolve_lora_name(raw_name, valid_lora_pool)
        if note:
            warnings.append(note)
        if not resolved or resolved in seen:
            continue
        if resolved in banned_set:
            warnings.append(f"banned_lora_blocked: {resolved}")
            continue

        meta = cat_by_path.get(resolved) or {}
        cat = str(meta.get("category") or infer_category(resolved)).lower()
        w_min = float(meta.get("w_min", -4.0 if cat == "sliders" else 0.0))
        w_max = float(meta.get("w_max", 4.0 if cat == "sliders" else 1.2))
        burn_peak = meta.get("burn_peak_w")
        if burn_peak is not None:
            w_max = min(w_max, float(burn_peak))
        w_clamped = round(min(w_max, max(w_min, float(raw_w))), 4)
        if abs(w_clamped - raw_w) > 1e-3:
            warnings.append(f"lora_weight_clamped: {resolved} {raw_w} -> {w_clamped}")

        if cat == "sliders":
            if len(sliders_bucket) >= 4 and resolved not in pinned_set:
                warnings.append(f"slider_cap_4_dropped: {resolved}")
                continue
            sliders_bucket.append((resolved, w_clamped))
        else:
            if main_count >= 3 and resolved not in pinned_set:
                warnings.append(f"main_lora_cap_3_dropped: {resolved}")
                continue
            main_count += 1
            if cat in ("insta_group", "sfw"):
                style_bucket.append((resolved, w_clamped))
            else:
                action_bucket.append((resolved, w_clamped))

        seen.add(resolved)
        effective_loras[resolved] = w_clamped

    # Populate chained Power Lora Loader nodes (182 -> 34 -> 152)
    if NODE_LORA_SLIDERS in graph:
        _populate_power_lora_node(graph[NODE_LORA_SLIDERS], sliders_bucket, [NODE_CKPT, 0], [NODE_CLIP, 0])
    if NODE_LORA_ACTION in graph:
        _populate_power_lora_node(graph[NODE_LORA_ACTION], action_bucket, [NODE_LORA_SLIDERS, 0], [NODE_LORA_SLIDERS, 1])
    if NODE_LORA_STYLE in graph:
        _populate_power_lora_node(graph[NODE_LORA_STYLE], style_bucket, [NODE_LORA_ACTION, 0], [NODE_LORA_ACTION, 1])

    if NODE_LATENT in graph:
        graph[NODE_LATENT]["inputs"]["width"] = width
        graph[NODE_LATENT]["inputs"]["height"] = height
        graph[NODE_LATENT]["inputs"]["batch_size"] = 1

    if NODE_KSAMPLER in graph:
        ks_in = graph[NODE_KSAMPLER]["inputs"]
        ks_in["steps"] = steps
        ks_in["cfg"] = cfg
        ks_in["sampler_name"] = sampler
        ks_in["scheduler"] = scheduler
        ks_in["latent_image"] = [NODE_LATENT, 0]
        ks_in["seed"] = [NODE_SEED, 0] if NODE_SEED in graph else seed

    prefix = str(params.get("filename_prefix") or "krea2/refiner_studio_")
    if NODE_SAVE in graph:
        graph[NODE_SAVE]["inputs"]["filename_prefix"] = prefix

    effective_params = {
        "checkpoint": cur_ckpt,
        "prompt_text": prompt_text,
        "loras": effective_loras,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "sampler": sampler,
        "scheduler": scheduler,
        "seed": seed,
    }
    return graph, effective_params, warnings
