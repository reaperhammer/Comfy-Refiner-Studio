"""Live ComfyUI /object_info catalog merger with lora_cache.json, my-loras.md, and my_lora_notes.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from .config import load_runtime_settings

NUM_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")

DEFAULT_CHECKPOINTS = ["Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"]
DEFAULT_SAMPLERS = ["euler", "er_sde", "dpmpp_2m_sde_gpu", "euler_ancestral"]
DEFAULT_SCHEDULERS = ["simple", "beta", "beta57", "normal", "karras"]
LORA_CATEGORIES = ("char", "general", "insta_group", "sfw", "sliders", "system")
CATALOG_MD_PREAMBLE = """# My Installed {label} LoRAs

> **Usage rules for prompting:**
> - **Never** write A1111 `<lora:name:0.8>` syntax inside `Positive Prompt` (ComfyUI loads LoRAs via loader nodes).
> - Weave the chosen LoRA's exact **Triggers** and **Notes** naturally into `Positive Prompt`.
> - List every selected LoRA under `Settings -> LoRAs (ComfyUI Loader)` using the exact **ComfyUI Path** and recommended **Strength**.
> - LoRAs in `sliders` support both positive and negative weights depending on desired direction.

| Category | ComfyUI Path | Triggers | Strength | Notes |
|---|---|---|---|---|
"""


def normalize_comfy_path(path_str: str) -> str:
    return (path_str or "").strip().replace("\\", "/").lstrip("/")


def infer_category(comfy_path: str) -> str:
    norm = normalize_comfy_path(comfy_path).lower()
    parts = norm.split("/")
    if len(parts) >= 3:
        sub = parts[1]
        if sub in ("sliders", "char", "insta_group", "sfw", "system"):
            return sub
    if "slider" in norm:
        return "sliders"
    return "general"


def parse_strength_spec(strength_raw: Any, category: str = "general") -> dict[str, float]:
    """Deterministic parser converting heterogeneous catalog strength strings into (prior_w, w_min, w_max, span)."""
    cat = (category or "general").lower()
    is_slider = cat == "sliders"

    # Explicit dict bounds (e.g. from my_lora_notes.json)
    if isinstance(strength_raw, dict):
        w_min = float(strength_raw.get("w_min", -4.0 if is_slider else 0.0))
        w_max = float(strength_raw.get("w_max", 4.0 if is_slider else 1.2))
        if w_max < w_min:
            w_min, w_max = w_max, w_min
        prior_w = float(strength_raw.get("prior_w", 0.0 if is_slider else 0.5 * (w_min + w_max)))
        prior_w = min(w_max, max(w_min, prior_w))
        return {
            "prior_w": round(prior_w, 4),
            "w_min": round(w_min, 4),
            "w_max": round(w_max, 4),
            "span": round(max(0.4, w_max - w_min), 4),
        }

    text = str(strength_raw or "").strip()
    if not text or text.lower() in ("none", "n/a", "unknown"):
        if is_slider:
            return {"prior_w": 0.0, "w_min": -4.0, "w_max": 4.0, "span": 8.0}
        return {"prior_w": 0.85, "w_min": 0.0, "w_max": 1.2, "span": 1.2}

    # First clause when separated by ';' or '/'
    clause = re.split(r"[;/]", text)[0].strip()

    # Greater-than / plus forms: ">2", "2+"
    gt_match = re.match(r"^(?:>|>=)\s*([+-]?\d+(?:\.\d+)?)$|^([+-]?\d+(?:\.\d+)?)\+$", clause)
    if gt_match:
        base_v = float(gt_match.group(1) or gt_match.group(2))
        w_min = max(-10.0, base_v * 0.5)
        w_max = base_v * 1.5
        return {
            "prior_w": round(base_v, 4),
            "w_min": round(w_min, 4),
            "w_max": round(w_max, 4),
            "span": round(max(0.4, w_max - w_min), 4),
        }

    # Range forms: "-4 to 6", "0.7–1.0", "+1.0 ~ +1.5", "-1.0 to +1.0", "0.7-1.33"
    range_match = re.match(
        r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:to|~|–|—|-)\s*([+-]?\d+(?:\.\d+)?)\s*$",
        clause,
        flags=re.IGNORECASE,
    )
    if range_match:
        lo = float(range_match.group(1))
        hi = float(range_match.group(2))
        if hi < lo:
            lo, hi = hi, lo
        if is_slider:
            prior = 0.0 if (lo <= 0.0 <= hi) else 0.5 * (lo + hi)
            w_min, w_max = lo, hi
        else:
            prior = 0.5 * (lo + hi)
            # Allow modest operational headroom around recommended non-slider band
            w_min = max(0.0, round(lo - 0.3, 4)) if lo >= 0.4 else lo
            w_max = max(hi, round(hi + 0.2, 4)) if hi <= 1.0 else hi
        return {
            "prior_w": round(prior, 4),
            "w_min": round(w_min, 4),
            "w_max": round(w_max, 4),
            "span": round(max(0.4, w_max - w_min), 4),
        }

    # Single numeric fallback
    nums = NUM_RE.findall(clause)
    if nums:
        val = float(nums[0])
        if is_slider:
            w_min, w_max = min(-4.0, val - 2.0), max(4.0, val + 2.0)
        else:
            w_min, w_max = max(0.0, val - 0.4), max(1.2, val + 0.3)
        return {
            "prior_w": round(val, 4),
            "w_min": round(w_min, 4),
            "w_max": round(w_max, 4),
            "span": round(max(0.4, w_max - w_min), 4),
        }

    if is_slider:
        return {"prior_w": 0.0, "w_min": -4.0, "w_max": 4.0, "span": 8.0}
    return {"prior_w": 0.85, "w_min": 0.0, "w_max": 1.2, "span": 1.2}


def parse_my_loras_markdown(md_path: Path) -> list[dict[str, Any]]:
    """Parse markdown table generated by sync_loras.py."""
    if not md_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in md_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s.startswith("|") or s.startswith("| Category") or s.startswith("|---"):
            continue
        parts = [p.strip() for p in s.strip("|").split("|")]
        if len(parts) < 5:
            continue
        cat, raw_path, raw_trig, raw_str, notes = parts[0], parts[1], parts[2], parts[3], parts[4]
        comfy_path = normalize_comfy_path(raw_path.strip("`"))
        if not comfy_path:
            continue
        triggers: list[str] = []
        if raw_trig.lower() != "none":
            triggers = [t.strip().strip("`") for t in raw_trig.split(",") if t.strip().strip("`")]
        spec = parse_strength_spec(raw_str, category=cat)
        rows.append({
            "lora_path": comfy_path,
            "category": cat.lower() or infer_category(comfy_path),
            "triggers": triggers,
            "strength_raw": raw_str,
            "notes": notes,
            **spec,
        })
    return rows


def load_my_lora_notes(notes_path: Path) -> dict[str, dict[str, Any]]:
    if not notes_path.is_file():
        return {}
    try:
        raw = json.loads(notes_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw.items():
        if k.startswith("_") or not isinstance(v, dict):
            continue
        out[normalize_comfy_path(k)] = v
    return out


def fetch_comfy_object_info(comfy_url: str, timeout: float = 4.0) -> dict[str, Any]:
    """Query live WSL ComfyUI /object_info for checkpoints, CLIP, VAE, samplers, schedulers, and LoRAs."""
    base = comfy_url.rstrip("/")
    nodes = [
        "CheckpointLoaderSimple",
        "CLIPLoader",
        "VAELoader",
        "KSampler",
        "LoraLoader",
        "Power Lora Loader (rgthree)",
    ]
    result: dict[str, Any] = {
        "live": False,
        "checkpoints": list(DEFAULT_CHECKPOINTS),
        "clips": ["Krea2/qwen3VLInstruct4bHeretic_int8Convrot.safetensors"],
        "vaes": ["qwen/Qwen_Image-VAE.safetensors"],
        "samplers": list(DEFAULT_SAMPLERS),
        "schedulers": list(DEFAULT_SCHEDULERS),
        "loras": [],
        "error": "",
    }
    try:
        with httpx.Client(timeout=timeout) as client:
            fetched: dict[str, Any] = {}
            for node_name in nodes:
                resp = client.get(f"{base}/object_info/{httpx.URL(node_name)}")
                if resp.status_code == 200:
                    data = resp.json()
                    if node_name in data:
                        fetched[node_name] = data[node_name]
            if not fetched:
                # Fallback full /object_info
                resp = client.get(f"{base}/object_info")
                if resp.status_code == 200:
                    fetched = resp.json()

            if fetched:
                result["live"] = True

            def _extract_combo(node: str, field: str) -> list[str]:
                nd = fetched.get(node) or {}
                inp = nd.get("input") or {}
                for grp in ("required", "optional"):
                    spec = (inp.get(grp) or {}).get(field)
                    if isinstance(spec, list) and spec and isinstance(spec[0], list):
                        return [normalize_comfy_path(str(x)) if field.endswith("name") and "sampler" not in field else str(x) for x in spec[0]]
                return []

            ckpts = _extract_combo("CheckpointLoaderSimple", "ckpt_name")
            if ckpts:
                result["checkpoints"] = ckpts
            clips = _extract_combo("CLIPLoader", "clip_name")
            if clips:
                result["clips"] = clips
            vaes = _extract_combo("VAELoader", "vae_name")
            if vaes:
                result["vaes"] = vaes
            samplers = _extract_combo("KSampler", "sampler_name")
            if samplers:
                result["samplers"] = samplers
            schedulers = _extract_combo("KSampler", "scheduler")
            if schedulers:
                result["schedulers"] = schedulers
            loras = _extract_combo("LoraLoader", "lora_name")
            if loras:
                result["loras"] = [normalize_comfy_path(x) for x in loras]
    except Exception as exc:
        result["error"] = str(exc)
    return result


def build_merged_catalog(
    comfy_url: str | None = None,
    krea_loras_md: Path | str | None = None,
    notes_path: Path | str | None = None,
    posteriors: dict[str, dict[str, Any]] | None = None,
    clash_stats: list[dict[str, Any]] | None = None,
    probe_comfy: bool = True,
) -> dict[str, Any]:
    """Merge live WSL ComfyUI /object_info with my-loras.md, my_lora_notes.json, and learned posteriors."""
    settings = load_runtime_settings()
    c_url = comfy_url or settings["comfy_url"]
    md_path = Path(krea_loras_md or settings["krea_loras_md"])
    n_path = Path(notes_path or settings["lora_notes_path"])

    obj_info = fetch_comfy_object_info(c_url) if probe_comfy else {
        "live": False,
        "checkpoints": list(DEFAULT_CHECKPOINTS),
        "clips": ["Krea2/qwen3VLInstruct4bHeretic_int8Convrot.safetensors"],
        "vaes": ["qwen/Qwen_Image-VAE.safetensors"],
        "samplers": list(DEFAULT_SAMPLERS),
        "schedulers": list(DEFAULT_SCHEDULERS),
        "loras": [],
        "error": "probe_skipped",
    }

    md_entries = {e["lora_path"]: e for e in parse_my_loras_markdown(md_path)}
    user_notes = load_my_lora_notes(n_path)

    # Index clashes per LoRA
    clash_by_lora: dict[str, list[dict[str, Any]]] = {}
    for pair in (clash_stats or []):
        st = pair.get("clash_status")
        if st in ("provisional_clash", "confirmed_clash", "synergy"):
            la, lb = pair["lora_a"], pair["lora_b"]
            clash_by_lora.setdefault(la, []).append({"other": lb, "status": st, "psi": pair["psi_shrunk"], "runs": pair["pair_runs"]})
            clash_by_lora.setdefault(lb, []).append({"other": la, "status": st, "psi": pair["psi_shrunk"], "runs": pair["pair_runs"]})

    live_loras = obj_info.get("loras") or []
    live_set = set(live_loras)
    # If ComfyUI is live, keep Krea-prefixed live LoRAs (plus any cataloged live LoRAs)
    if obj_info.get("live") and live_loras:
        krea_paths = [lp for lp in live_loras if lp.lower().startswith("krea/") or lp in md_entries]
        # Fall back to all live loras if none matched Krea prefix
        candidate_paths = krea_paths if krea_paths else live_loras
    else:
        candidate_paths = sorted(md_entries.keys())

    merged_loras: list[dict[str, Any]] = []
    for lp in candidate_paths:
        base = dict(md_entries.get(lp) or {})
        cat = base.get("category") or infer_category(lp)
        ov = user_notes.get(lp) or user_notes.get(lp.split("/")[-1]) or {}
        if ov.get("ignore"):
            continue
        if ov.get("category"):
            cat = str(ov["category"]).lower()
        strength_raw = ov.get("strength") if "strength" in ov else base.get("strength_raw", "")
        spec = parse_strength_spec(strength_raw, category=cat)
        triggers = ov.get("triggers") if "triggers" in ov else base.get("triggers", [])
        if isinstance(triggers, str):
            triggers = [triggers]
        notes = str(ov.get("notes") or base.get("notes") or "")
        post = (posteriors or {}).get(lp) or {}

        merged_loras.append({
            "lora_path": lp,
            "category": cat,
            "triggers": list(triggers or []),
            "strength_raw": str(strength_raw),
            "notes": notes,
            "prior_w": spec["prior_w"],
            "w_min": spec["w_min"],
            "w_max": spec["w_max"],
            "span": spec["span"],
            "learned_w": post.get("learned_w", spec["prior_w"]),
            "spread_s2": post.get("spread_s2"),
            "k_conf": post.get("k_conf", 0.0),
            "k_outer": post.get("k_outer", 1.0),
            "burn_peak_w": post.get("burn_peak_w"),
            "sample_count": post.get("sample_count", 0),
            "ucb_score": post.get("ucb_score", 0.5),
            "defect_rate": post.get("defect_rate", 0.2),
            "clashes": clash_by_lora.get(lp, []),
            "verified_in_comfy": (lp in live_set) if obj_info.get("live") else None,
        })

    merged_loras.sort(key=lambda x: (x["category"], x["lora_path"].lower()))
    return {
        "comfy_live": bool(obj_info.get("live")),
        "comfy_error": obj_info.get("error", ""),
        "checkpoints": obj_info["checkpoints"],
        "clips": obj_info["clips"],
        "vaes": obj_info["vaes"],
        "samplers": obj_info["samplers"],
        "schedulers": obj_info["schedulers"],
        "all_live_loras": live_loras,
        "loras": merged_loras,
    }


def export_learned_to_my_lora_notes(
    posteriors: list[dict[str, Any]],
    pair_stats: list[dict[str, Any]],
    notes_path: Path | str,
    min_samples: int = 3,
) -> dict[str, Any]:
    """Export proven LoRA sweet-spots and confirmed clashes to my_lora_notes.json without clobbering triggers/ignore."""
    path = Path(notes_path)
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    if "_comment" not in existing:
        existing["_comment"] = (
            "Managed overrides & empirical sweet-spots from Refiner Studio. "
            "Preserves manual triggers and ignore flags across sync_loras.py runs."
        )

    # Index existing keys by normalized path
    norm_to_key = {normalize_comfy_path(k): k for k in existing if not k.startswith("_")}

    clashes_map: dict[str, list[str]] = {}
    for p in pair_stats:
        if p.get("clash_status") == "confirmed_clash":
            la, lb = p["lora_a"], p["lora_b"]
            clashes_map.setdefault(la, []).append(f"{lb.split('/')[-1]} (Psi={p['psi_shrunk']:.2f}, n={p['pair_runs']})")
            clashes_map.setdefault(lb, []).append(f"{la.split('/')[-1]} (Psi={p['psi_shrunk']:.2f}, n={p['pair_runs']})")

    exported_count = 0
    for post in posteriors:
        if int(post.get("sample_count", 0)) < min_samples:
            continue
        lp = normalize_comfy_path(post["lora_path"])
        win_key = norm_to_key.get(lp) or lp.replace("/", "\\")
        entry = dict(existing.get(win_key) or {})
        learned_w = float(post["learned_w"])
        entry["strength"] = f"{learned_w:.2f}"
        note_tag = f"[Learned sweet-spot={learned_w:.2f} over n={post['sample_count']} runs]"
        if lp in clashes_map:
            note_tag += f" [Avoid stacking with: {', '.join(clashes_map[lp][:3])}]"
        old_notes = str(entry.get("notes") or "")
        # Replace previous [Learned ...] block if present while preserving user's manual notes
        cleaned = re.sub(r"\s*\[Learned sweet-spot=.*$", "", old_notes).strip()
        entry["notes"] = f"{cleaned} {note_tag}".strip()
        # Explicitly keep triggers / ignore untouched if present
        existing[win_key] = entry
        exported_count += 1

    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return {"exported_count": exported_count, "path": str(path)}


def _fmt_strength_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.4f}".rstrip("0").rstrip(".")


def format_strength_cell(spec: dict[str, float], category: str = "general") -> str:
    """Render a compact catalog Strength cell from parsed bounds."""
    w_min = float(spec["w_min"])
    w_max = float(spec["w_max"])
    prior = float(spec["prior_w"])
    if abs(w_max - w_min) < 0.05:
        return _fmt_strength_num(prior)
    if (category or "").lower() == "sliders":
        return f"{_fmt_strength_num(w_min)} to {_fmt_strength_num(w_max)}"
    return f"{_fmt_strength_num(w_min)}-{_fmt_strength_num(w_max)}"


def strength_to_cell(strength: Any, category: str = "general") -> str:
    if isinstance(strength, dict):
        return format_strength_cell(parse_strength_spec(strength, category=category), category)
    text = str(strength or "").strip()
    return text


def format_triggers_cell(triggers: Any) -> str:
    seen: set[str] = set()
    cleaned: list[str] = []
    raw_items = triggers if isinstance(triggers, list) else [triggers]
    for raw in raw_items:
        for part in re.split(r"[,，]", str(raw or "")):
            tag = re.sub(r"\s+", " ", part).strip().replace("`", "").replace("|", "/")
            if not tag or tag.lower() == "none":
                continue
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(tag)
    if not cleaned:
        return "none"
    return ", ".join(f"`{t}`" for t in cleaned)


def parse_triggers_cell(raw: Any) -> list[str]:
    if isinstance(raw, list):
        items = raw
    else:
        items = re.split(r"[,，]", str(raw or ""))
    out: list[str] = []
    seen: set[str] = set()
    for part in items:
        tag = re.sub(r"\s+", " ", str(part or "")).strip().strip("`")
        if not tag or tag.lower() == "none":
            continue
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            out.append(tag)
    return out


def clean_md_cell(text: str, max_len: int | None = None) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip().replace("|", "/")
    if max_len is not None and len(cleaned) > max_len:
        cut = cleaned[: max_len - 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        cleaned = cut.rstrip(" ,;:-") + "…"
    return cleaned


def _notes_storage_key(existing: dict[str, Any], lora_path: str) -> str:
    posix = normalize_comfy_path(lora_path)
    for key in existing:
        if str(key).startswith("_"):
            continue
        if normalize_comfy_path(str(key)) == posix:
            return key
    return posix.replace("/", "\\")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def rewrite_my_loras_markdown(
    md_path: Path | str,
    rows: list[dict[str, Any]],
    label: str = "Krea 2",
) -> str:
    """Write a compact catalog table that parse_my_loras_markdown() can round-trip."""
    path = Path(md_path)
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            str(r.get("category") or "general").lower(),
            normalize_comfy_path(str(r.get("lora_path") or "")).lower(),
        ),
    )
    preamble = CATALOG_MD_PREAMBLE.format(label=label)
    if path.is_file():
        existing = path.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^# My Installed (.+?) LoRAs\s*$", existing, flags=re.MULTILINE)
        if m:
            preamble = CATALOG_MD_PREAMBLE.format(label=m.group(1).strip())
        # Keep any custom intro above the table if present.
        table_idx = existing.find("| Category | ComfyUI Path |")
        if table_idx > 0:
            head = existing[:table_idx].rstrip() + "\n\n"
            preamble = head + "| Category | ComfyUI Path | Triggers | Strength | Notes |\n|---|---|---|---|---|\n"

    lines = [preamble.rstrip("\n")]
    for row in sorted_rows:
        cat = clean_md_cell(str(row.get("category") or infer_category(str(row.get("lora_path") or ""))), 32)
        comfy = normalize_comfy_path(str(row.get("lora_path") or "")).replace("/", "\\")
        triggers = format_triggers_cell(row.get("triggers"))
        strength = clean_md_cell(strength_to_cell(row.get("strength_raw") or row.get("strength") or "", cat), 48)
        notes = clean_md_cell(str(row.get("notes") or ""))
        lines.append(f"| {cat} | `{comfy}` | {triggers} | {strength} | {notes} |")
    lines.append("")
    text = "\n".join(lines)
    _atomic_write_text(path, text)
    return text


def load_lora_catalog_editor(
    md_path: Path | str | None = None,
    notes_path: Path | str | None = None,
) -> dict[str, Any]:
    """Editor payload: markdown rows merged with persistent my_lora_notes.json overrides (including ignored)."""
    if md_path is None or notes_path is None:
        settings = load_runtime_settings()
        md_path = md_path or settings["krea_loras_md"]
        notes_path = notes_path or settings["lora_notes_path"]
    md = Path(md_path)
    notes = Path(notes_path)
    md_rows = {e["lora_path"]: e for e in parse_my_loras_markdown(md)}
    user_notes = load_my_lora_notes(notes)

    paths: list[str] = []
    seen: set[str] = set()
    for lp in list(md_rows.keys()) + list(user_notes.keys()):
        norm = normalize_comfy_path(lp)
        if norm and norm not in seen:
            seen.add(norm)
            paths.append(norm)

    rows: list[dict[str, Any]] = []
    for lp in paths:
        base = dict(md_rows.get(lp) or {})
        ov = user_notes.get(lp) or user_notes.get(lp.split("/")[-1]) or {}
        cat = str(ov.get("category") or base.get("category") or infer_category(lp)).lower()
        if cat not in LORA_CATEGORIES:
            cat = infer_category(lp)
        strength_raw = ov.get("strength") if "strength" in ov else base.get("strength_raw", "")
        spec = parse_strength_spec(strength_raw, category=cat)
        triggers = ov.get("triggers") if "triggers" in ov else base.get("triggers", [])
        notes_text = str(ov.get("notes") if "notes" in ov else base.get("notes") or "")
        rows.append({
            "lora_path": lp,
            "basename": lp.split("/")[-1],
            "category": cat,
            "triggers": parse_triggers_cell(triggers),
            "strength_raw": strength_to_cell(strength_raw, cat),
            "notes": notes_text,
            "prior_w": spec["prior_w"],
            "w_min": spec["w_min"],
            "w_max": spec["w_max"],
            "has_override": bool(ov),
            "override_fields": sorted(k for k in ov.keys() if k in ("strength", "triggers", "notes", "category", "ignore")),
            "ignore": bool(ov.get("ignore")),
            "in_markdown": lp in md_rows,
        })
    rows.sort(key=lambda x: (x["ignore"], x["category"], x["lora_path"].lower()))
    return {
        "md_path": str(md),
        "notes_path": str(notes),
        "categories": list(LORA_CATEGORIES),
        "row_count": len(rows),
        "override_count": sum(1 for r in rows if r["has_override"]),
        "rows": rows,
    }


def save_lora_catalog_edits(
    edits: list[dict[str, Any]],
    md_path: Path | str | None = None,
    notes_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist LoRA catalog edits to my_lora_notes.json (survives sync_loras) and rewrite my-loras.md."""
    if not edits:
        raise ValueError("No LoRA catalog edits were provided.")
    if md_path is None or notes_path is None:
        settings = load_runtime_settings()
        md_path = md_path or settings["krea_loras_md"]
        notes_path = notes_path or settings["lora_notes_path"]
    md = Path(md_path)
    notes_file = Path(notes_path)

    existing_notes: dict[str, Any] = {}
    if notes_file.is_file():
        try:
            loaded = json.loads(notes_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_notes = loaded
        except Exception:
            existing_notes = {}
    if "_comment" not in existing_notes:
        existing_notes["_comment"] = (
            "Managed overrides from Refiner Studio LoRA Catalog Editor. "
            "Fields here override Civitai/LLM auto-generation and survive sync_loras.py."
        )

    md_rows = {e["lora_path"]: dict(e) for e in parse_my_loras_markdown(md)}
    updated = 0
    ignored = 0

    for raw in edits:
        if not isinstance(raw, dict):
            continue
        lp = normalize_comfy_path(str(raw.get("lora_path") or ""))
        if not lp:
            continue
        win_key = _notes_storage_key(existing_notes, lp)
        entry = dict(existing_notes.get(win_key) or {})
        base = dict(md_rows.get(lp) or {})

        if raw.get("category") not in (None, ""):
            cat = str(raw["category"]).strip().lower()
            entry["category"] = cat if cat in LORA_CATEGORIES else infer_category(lp)
        else:
            cat = str(entry.get("category") or base.get("category") or infer_category(lp)).lower()

        if raw.get("triggers") is not None:
            entry["triggers"] = parse_triggers_cell(raw.get("triggers"))
        if raw.get("notes") is not None:
            entry["notes"] = str(raw.get("notes") or "")
        if raw.get("ignore") is not None:
            entry["ignore"] = bool(raw["ignore"])

        strength_cell = None
        if raw.get("strength") not in (None, ""):
            strength_cell = strength_to_cell(raw.get("strength"), cat)
        elif any(k in raw and raw[k] is not None for k in ("w_min", "w_max", "prior_w")):
            spec = parse_strength_spec(
                {
                    "w_min": raw.get("w_min", base.get("w_min", 0.0)),
                    "w_max": raw.get("w_max", base.get("w_max", 1.2)),
                    "prior_w": raw.get("prior_w", base.get("prior_w", 0.85)),
                },
                category=cat,
            )
            strength_cell = format_strength_cell(spec, cat)
        if strength_cell is not None:
            entry["strength"] = strength_cell

        existing_notes[win_key] = entry
        updated += 1

        row = dict(base)
        row["lora_path"] = lp
        row["category"] = str(entry.get("category") or cat)
        if "triggers" in entry:
            row["triggers"] = parse_triggers_cell(entry.get("triggers"))
        if "notes" in entry:
            row["notes"] = str(entry.get("notes") or "")
        if "strength" in entry:
            row["strength_raw"] = strength_to_cell(entry.get("strength"), row["category"])

        if entry.get("ignore"):
            md_rows.pop(lp, None)
            ignored += 1
        else:
            md_rows[lp] = row

    _atomic_write_text(
        notes_file,
        json.dumps(existing_notes, indent=2, ensure_ascii=False) + "\n",
    )
    rewrite_my_loras_markdown(md, list(md_rows.values()))
    payload = load_lora_catalog_editor(md, notes_file)
    payload["saved_count"] = updated
    payload["ignored_count"] = ignored
    return payload
