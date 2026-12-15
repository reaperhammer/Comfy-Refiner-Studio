#!/usr/bin/env python3
"""Sync local Krea 2 / Anima LoRA folders with Civitai metadata into compact
Markdown catalogs for Bionic local-model skills.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
USER_AGENT = "ComfyGeneral-LoraSync/1.0"
DEFAULT_CONFIG = SCRIPT_DIR / "lora_sync_config.json"


# ---------------------------------------------------------------------------
# Environment & Config Helpers
# ---------------------------------------------------------------------------

def load_dotenv(env_path: Path) -> None:
    """Load KEY=VALUE pairs from .env without clobbering existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def load_json_file(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[warn] Failed to parse {path}: {exc}", file=sys.stderr)
        return default


def save_json_file(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Safetensors Header & Hashing
# ---------------------------------------------------------------------------

def read_safetensors_metadata(file_path: Path) -> dict[str, Any]:
    """Read __metadata__ from a .safetensors header without loading weights."""
    try:
        with file_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return {}
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
                return {}
            hdr = json.loads(f.read(hdr_len).decode("utf-8", errors="replace"))
        meta = hdr.get("__metadata__", {})
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def extract_header_hints(meta: dict[str, Any]) -> dict[str, Any]:
    """Extract compact offline hints from safetensors __metadata__."""
    top_tags: list[str] = []
    raw_freq = meta.get("ss_tag_frequency")
    if isinstance(raw_freq, str):
        try:
            freq_obj = json.loads(raw_freq)
            counts: dict[str, int] = {}
            if isinstance(freq_obj, dict):
                for sub in freq_obj.values():
                    if isinstance(sub, dict):
                        for tag, cnt in sub.items():
                            t = tag.strip()
                            if t and isinstance(cnt, (int, float)):
                                counts[t] = counts.get(t, 0) + int(cnt)
            top_tags = [k for k, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:8]]
        except Exception:
            pass
    return {
        "architecture": str(meta.get("modelspec.architecture") or "").strip(),
        "base_model": str(meta.get("ss_base_model_version") or "").strip(),
        "title": str(meta.get("modelspec.title") or meta.get("name") or "").strip(),
        "notes": str(meta.get("notes") or "").strip(),
        "top_tags": top_tags,
    }


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(2 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Civitai API Client (civitai.red primary -> civitai.com fallback)
# ---------------------------------------------------------------------------

def http_get_json(url: str, api_key: str, retries: int = 2) -> tuple[int, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(body)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries:
                delay = 2.0 * (attempt + 1)
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after and retry_after.isdigit():
                    delay = min(float(retry_after), 15.0)
                time.sleep(delay)
                continue
            return exc.code, None
        except Exception:
            if attempt < retries:
                time.sleep(1.5)
                continue
            return 0, None
    return 0, None


def extract_sample_weights(version_data: dict[str, Any]) -> list[float]:
    """Pull LoRA weights from Civitai sample image metadata when present."""
    weights: list[float] = []
    ver_id = version_data.get("id")
    model_name = ((version_data.get("model") or {}).get("name") or "").lower()
    for img in version_data.get("images") or []:
        meta = img.get("meta")
        if not isinstance(meta, dict):
            continue
        for res in meta.get("civitaiResources") or []:
            if not isinstance(res, dict):
                continue
            if str(res.get("type", "")).lower() == "lora" and res.get("modelVersionId") == ver_id:
                w = res.get("weight")
                if isinstance(w, (int, float)):
                    weights.append(float(w))
        for res in meta.get("resources") or []:
            if not isinstance(res, dict):
                continue
            if str(res.get("type", "")).lower() == "lora":
                rname = str(res.get("name", "")).lower()
                if rname and (rname in model_name or model_name in rname):
                    w = res.get("weight")
                    if isinstance(w, (int, float)):
                        weights.append(float(w))
    return weights


def fetch_civitai_by_hash(
    sha256: str, hosts: list[str], api_key: str, polite_delay: float = 0.25
) -> dict[str, Any] | None:
    """Query civitai.red first, falling back to civitai.com."""
    for host in hosts:
        ver_url = f"https://{host}/api/v1/model-versions/by-hash/{sha256}"
        status, ver_data = http_get_json(ver_url, api_key)
        if status == 200 and isinstance(ver_data, dict):
            model_id = ver_data.get("modelId")
            model_desc = ""
            model_tags: list[str] = []
            if model_id:
                time.sleep(polite_delay)
                m_status, m_data = http_get_json(f"https://{host}/api/v1/models/{model_id}", api_key)
                if m_status == 200 and isinstance(m_data, dict):
                    model_desc = m_data.get("description") or ""
                    model_tags = [str(t) for t in (m_data.get("tags") or []) if t]
            return {
                "source": host,
                "model_id": model_id,
                "version_id": ver_data.get("id"),
                "model_name": (ver_data.get("model") or {}).get("name") or "",
                "version_name": ver_data.get("name") or "",
                "base_model": ver_data.get("baseModel") or "",
                "trained_words": [str(w).strip() for w in (ver_data.get("trainedWords") or []) if str(w).strip()],
                "tags": model_tags,
                "version_desc": ver_data.get("description") or "",
                "model_desc": model_desc,
                "sample_weights": extract_sample_weights(ver_data),
            }
        if status == 404:
            continue
    return None


# ---------------------------------------------------------------------------
# Distillation, Strength Parsing & Optional Local LM Studio Summarization
# ---------------------------------------------------------------------------

def strip_html(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<br\s*/?>", " ", raw, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</li\s*>", "; ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


NUM = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
STRENGTH_PATTERNS = [
    re.compile(
        rf"(?:recommended\s+)?(?:lora\s+)?(?:strength|weight)s?\s*(?:of|is|:|=|around|between|at)?\s*"
        rf"({NUM})\s*(?:[-–—~]|to|and)\s*({NUM})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"between\s+({NUM})\s*(?:[-–—~]|to|and)\s*({NUM})\s*(?:is\s+recommended\s+)?(?:for\s+)?(?:strength|weight)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:recommended\s+)?(?:lora\s+)?(?:strength|weight)\s*(?:of|is|:|=|around|at)?\s*({NUM})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:works?\s+(?:best|well)\s+(?:at|around|between)|best\s+(?:at|around|between)|use\s+(?:at|between))\s*"
        rf"({NUM})(?:\s*(?:[-–—~]|to|and)\s*({NUM}))?",
        re.IGNORECASE,
    ),
]


def parse_recommended_strength(
    combined_text: str, sample_weights: list[float], category: str
) -> str:
    for pat in STRENGTH_PATTERNS:
        m = pat.search(combined_text)
        if not m:
            continue
        vals = [g for g in m.groups() if g is not None]
        try:
            nums = [float(v) for v in vals]
        except ValueError:
            continue
        if all(-5.0 <= n <= 5.0 for n in nums):
            if len(nums) == 2:
                return f"{vals[0]}–{vals[1]}"
            return vals[0]

    if sample_weights:
        lo = min(sample_weights)
        hi = max(sample_weights)
        if abs(hi - lo) < 0.01:
            return f"{lo:g}"
        return f"{lo:g}–{hi:g}"

    if "slider" in category.lower():
        return "-1.0 to +1.0"
    return "0.7–1.0"


def clean_md_cell(text: str, max_len: int | None = 500) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = text.replace("|", "/")
    if max_len is not None and len(text) > max_len:
        cut = text[: max_len - 1]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        text = cut.rstrip(" ,;:-") + "…"
    return text


def format_triggers_cell(triggers: list[str]) -> str:
    """Split comma-separated trigger blobs, deduplicate, and format without truncation or broken backticks."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in triggers:
        for part in re.split(r"[,，]", str(raw)):
            tag = re.sub(r"\s+", " ", part).strip().replace("`", "").replace("|", "/")
            if not tag:
                continue
            key = tag.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(tag)
    if not cleaned:
        return "none"
    return ", ".join(f"`{t}`" for t in cleaned)


def detect_lm_studio_model(base_url: str, configured_model: str) -> tuple[str, str, list[str]]:
    """Return (selected_model, selection_source, loaded_or_available_models).

    Checks LM Studio's native /api/v0/models first so we pick a model that is
    actually loaded (state == 'loaded') rather than JIT-loading an unloaded model.
    """
    embed_markers = ("embed", "bge-", "e5-", "rerank")
    root_url = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    loaded_llms: list[str] = []

    # 1. Prefer LM Studio native /api/v0/models to inspect actual loaded state
    try:
        req = urllib.request.Request(f"{root_url}/api/v0/models", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            for item in data.get("data") or []:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("id") or "")
                mtype = str(item.get("type") or "").lower()
                state = str(item.get("state") or "").lower()
                if mid and state == "loaded" and mtype != "embeddings" and not any(m in mid.lower() for m in embed_markers):
                    loaded_llms.append(mid)
    except Exception:
        pass

    if configured_model:
        return configured_model, "configured", loaded_llms
    if loaded_llms:
        return loaded_llms[0], "loaded in LM Studio", loaded_llms

    # 2. Fallback to OpenAI-compatible /v1/models
    available: list[str] = []
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/models", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            for item in data.get("data") or []:
                if isinstance(item, dict) and item.get("id"):
                    available.append(str(item["id"]))
    except Exception:
        return "", "", []

    for mid in available:
        if not any(m in mid.lower() for m in embed_markers):
            return mid, "auto-detected via /v1/models", available
    if available:
        return available[0], "auto-detected via /v1/models", available
    return "", "", available


def summarize_with_lm_studio(
    base_url: str,
    model_id: str,
    model_name: str,
    triggers: list[str],
    raw_desc: str,
    category: str,
) -> tuple[str, str, str]:
    """Use local LM Studio OpenAI-compatible API to distill actionable prompting notes + numeric weight.

    Returns (lora_weight, notes, actual_model_reported_by_server).
    """
    prompt = (
        "You are distilling a Civitai LoRA page into a compact cheat-sheet entry for an AI image-prompting agent.\n"
        "IGNORE creator chatter, epoch/training logs, contest wins, thank-yous, changelogs, and links.\n"
        "EXTRACT ONLY actionable prompting instructions (max 320 chars):\n"
        "  1. What visual concept/character/style/slider effect the LoRA adds.\n"
        "  2. How to phrase triggers or companion keywords (do NOT copy-paste a giant trigger list).\n"
        "  3. Any required settings (CFG, steps, sampler, aspect/angle limits) or known pitfalls.\n"
        "For `lora_weight`, extract ONLY a numeric LoRA weight/strength if explicitly stated "
        "(e.g. \"0.6-0.8\", \"0.8\", \"-1.0 to +1.0\"). If no numeric weight is stated, return \"\" — "
        "NEVER put prose or sentences in `lora_weight`.\n\n"
        "Respond strictly as a single JSON object: {\"lora_weight\": \"...\", \"notes\": \"...\"}\n\n"
        f"LoRA Name: {model_name}\n"
        f"Folder Category: {category}\n"
        f"Trigger Words: {', '.join(triggers) if triggers else 'none'}\n"
        f"Full Civitai Description:\n{raw_desc[:12000]}"
    )
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "Output strictly a single valid JSON object with keys lora_weight and notes. No markdown fences.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 1500,
        }
    ).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            actual_model = str(data.get("model") or model_id)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            finish = choice.get("finish_reason") or ""
            content = (msg.get("content") or "").strip()
            # Strip <think>...</think> if a model embeds reasoning inside content
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            m = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not m:
                print(
                    f"  [warn] LM Studio returned no JSON for '{model_name}' (finish_reason={finish}, len={len(content)})",
                    file=sys.stderr,
                )
                return "", "", actual_model
            parsed = json.loads(m.group(0))
            raw_weight = str(parsed.get("lora_weight") or "").strip()
            # Reject prose accidentally placed in lora_weight
            if raw_weight and (len(raw_weight) > 24 or not re.search(r"\d", raw_weight)):
                raw_weight = ""
            notes = str(parsed.get("notes") or "").strip()
            return raw_weight, notes, actual_model
    except Exception as exc:
        print(f"  [warn] LM Studio summarize failed for '{model_name}': {exc}", file=sys.stderr)
    return "", "", ""


# ---------------------------------------------------------------------------
# Override Lookup & Markdown Generation
# ---------------------------------------------------------------------------

def lookup_override(overrides: dict[str, Any], comfy_rel: str, basename: str) -> dict[str, Any]:
    """Match user notes by ComfyUI relative path (either slash style) or bare filename."""
    candidates = [
        comfy_rel,
        comfy_rel.replace("\\", "/"),
        comfy_rel.replace("/", "\\"),
        basename,
    ]
    for key in candidates:
        val = overrides.get(key)
        if isinstance(val, dict):
            return val
    return {}


def build_catalog_markdown(label: str, rows: list[dict[str, str]]) -> str:
    lines = [
        f"# My Installed {label} LoRAs",
        "",
        "> **Usage rules for prompting:**",
        "> - **Never** write A1111 `<lora:name:0.8>` syntax inside `Positive Prompt` (ComfyUI loads LoRAs via loader nodes).",
        "> - Weave the chosen LoRA's exact **Triggers** and **Notes** naturally into `Positive Prompt`.",
        "> - List every selected LoRA under `Settings -> LoRAs (ComfyUI Loader)` using the exact **ComfyUI Path** and recommended **Strength**.",
        "> - LoRAs in `sliders` support both positive and negative weights depending on desired direction.",
        "",
        "| Category | ComfyUI Path | Triggers | Strength | Notes |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['category']} | `{r['comfy_path']}` | {r['triggers']} | {r['strength']} | {r['notes']} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core Sync Logic
# ---------------------------------------------------------------------------

def sync_target(
    target_key: str,
    target_cfg: dict[str, Any],
    hosts: list[str],
    api_key: str,
    cache: dict[str, Any],
    overrides: dict[str, Any],
    args: argparse.Namespace,
    lm_url: str,
    lm_model: str,
) -> tuple[int, int, int]:
    scan_dir = Path(target_cfg["scan_dir"])
    comfy_root = Path(target_cfg["comfy_root"])
    out_md = Path(args.output) if args.output else (SCRIPT_DIR / target_cfg["output_md"])
    label = target_cfg.get("label") or target_key

    if args.only_subfolder:
        sub_path = scan_dir / args.only_subfolder
        if not sub_path.is_dir():
            print(f"[warn] Subfolder not found: {sub_path}", file=sys.stderr)
            return 0, 0, 0
        walk_root = sub_path
    else:
        walk_root = scan_dir

    if not walk_root.is_dir():
        print(f"[warn] Scan directory not found: {walk_root}", file=sys.stderr)
        return 0, 0, 0

    files_cache: dict[str, Any] = cache.setdefault("files", {})
    hashes_cache: dict[str, Any] = cache.setdefault("hashes", {})

    safetensors_files = sorted(
        p for p in walk_root.rglob("*") if p.is_file() and p.suffix.lower() == ".safetensors"
    )
    print(f"[{target_key}] Scanning {len(safetensors_files)} LoRA(s) in {walk_root}")

    rows: list[dict[str, str]] = []
    api_hits = 0
    cache_hits = 0
    llm_hits = 0
    llm_models_used: set[str] = set()

    for idx, fp in enumerate(safetensors_files, start=1):
        rel_from_scan = fp.relative_to(scan_dir)
        category = rel_from_scan.parts[0] if len(rel_from_scan.parts) > 1 else "general"
        try:
            comfy_path = str(fp.relative_to(comfy_root))
        except ValueError:
            comfy_path = fp.name

        override = lookup_override(overrides, comfy_path, fp.name)
        if override.get("ignore") is True:
            continue

        stat = fp.stat()
        f_key = str(fp.resolve())
        cached_file = files_cache.get(f_key)
        if (
            isinstance(cached_file, dict)
            and cached_file.get("size") == stat.st_size
            and cached_file.get("mtime_ns") == stat.st_mtime_ns
            and cached_file.get("sha256")
        ):
            sha = cached_file["sha256"]
        else:
            sha = compute_sha256(fp)
            files_cache[f_key] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": sha,
            }

        entry = hashes_cache.get(sha)
        if isinstance(entry, dict) and not args.refresh:
            cache_hits += 1
        else:
            header_hints = extract_header_hints(read_safetensors_metadata(fp))
            civ = fetch_civitai_by_hash(sha, hosts, api_key)
            api_hits += 1
            if civ:
                entry = {**civ, "header_meta": header_hints}
            else:
                entry = {
                    "source": "header",
                    "model_name": header_hints.get("title") or fp.stem,
                    "version_name": "",
                    "base_model": header_hints.get("base_model") or header_hints.get("architecture") or label,
                    "trained_words": [],
                    "tags": header_hints.get("top_tags") or [],
                    "version_desc": "",
                    "model_desc": header_hints.get("notes") or "",
                    "sample_weights": [],
                    "header_meta": header_hints,
                }
            hashes_cache[sha] = entry

        # Distill fields
        ver_text = strip_html(entry.get("version_desc") or "")
        mod_text = strip_html(entry.get("model_desc") or "")
        combined_desc = " ".join(p for p in (ver_text, mod_text) if p).strip()
        triggers_list = list(entry.get("trained_words") or [])

        # Optional local LM Studio summarization (cached per hash)
        needs_summary = args.summarize and combined_desc and lm_model and (
            args.resummarize or not entry.get("llm_summary")
        )
        if needs_summary:
            print(
                f"  [{idx}/{len(safetensors_files)}] Summarizing '{fp.name}' ({len(combined_desc)} chars) via {lm_model}...",
                flush=True,
            )
            llm_str, llm_notes, actual_model = summarize_with_lm_studio(
                lm_url,
                lm_model,
                entry.get("model_name") or fp.stem,
                triggers_list,
                combined_desc,
                category,
            )
            if llm_notes:
                entry["llm_summary"] = llm_notes
                entry["llm_model"] = actual_model or lm_model
                llm_hits += 1
                llm_models_used.add(actual_model or lm_model)
            if llm_str:
                entry["llm_strength"] = llm_str
            elif args.resummarize:
                entry.pop("llm_strength", None)

        strength = (
            entry.get("llm_strength")
            or parse_recommended_strength(combined_desc, entry.get("sample_weights") or [], category)
        )

        # Build concise notes
        model_name = (entry.get("model_name") or "").strip()
        tags = [t for t in (entry.get("tags") or []) if t][:5]
        if entry.get("llm_summary"):
            notes = entry["llm_summary"]
        elif combined_desc:
            notes = combined_desc
        elif tags:
            notes = f"Tags: {', '.join(tags)}"
        else:
            notes = "No Civitai notes found (check filename/category)."

        if model_name and model_name.lower() not in fp.name.lower() and model_name.lower() not in notes.lower():
            notes = f"{model_name} — {notes}"

        # Apply persistent personal overrides
        final_cat = str(override.get("category") or category)
        if "triggers" in override:
            ov_tr = override["triggers"]
            triggers_list = ov_tr if isinstance(ov_tr, list) else [str(ov_tr)]
        final_strength = str(override.get("strength") or strength)
        final_notes = str(override.get("notes") or notes)

        triggers_cell = format_triggers_cell(triggers_list)
        notes_cap = None if (override.get("notes") or entry.get("llm_summary")) else 1200
        rows.append(
            {
                "category": clean_md_cell(final_cat, 32),
                "comfy_path": comfy_path.replace("|", "/"),
                "triggers": triggers_cell,
                "strength": clean_md_cell(final_strength, 32),
                "notes": clean_md_cell(final_notes, notes_cap),
            }
        )

    rows.sort(key=lambda r: (r["category"].lower(), r["comfy_path"].lower()))
    md_text = build_catalog_markdown(label, rows)

    llm_info = (
        f", llm_summarized={llm_hits} via {', '.join(sorted(llm_models_used))}"
        if llm_hits
        else ""
    )
    if args.dry_run:
        print(f"[{target_key}] Dry-run: {len(rows)} rows ready (cache_hits={cache_hits}, api_hits={api_hits}{llm_info})")
    else:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")
        print(f"[{target_key}] Wrote {len(rows)} LoRA(s) -> {out_md} (cache_hits={cache_hits}, api_hits={api_hits}{llm_info})")

    return len(rows), cache_hits, api_hits


def main() -> int:
    load_dotenv(SCRIPT_DIR / ".env")

    parser = argparse.ArgumentParser(description="Sync local LoRA folders with Civitai metadata.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to lora_sync_config.json")
    parser.add_argument("--target", choices=["all", "krea", "anima"], default="all", help="Which skill catalog to sync")
    parser.add_argument("--only-subfolder", default="", help="Restrict scan to a specific subfolder (e.g. sfw)")
    parser.add_argument("--output", default="", help="Override output markdown path (single target only)")
    parser.add_argument("--notes", default="", help="Override path to my_lora_notes.json")
    parser.add_argument("--cache", default="", help="Override path to lora_cache.json")
    parser.add_argument("--summarize", action="store_true", help="Summarize descriptions via local LM Studio")
    parser.add_argument("--resummarize", action="store_true", help="Re-run LM Studio summarization even for cached entries")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached Civitai lookups and re-fetch")
    parser.add_argument("--dry-run", action="store_true", help="Do not write output Markdown files")
    args = parser.parse_args()

    cfg = load_json_file(Path(args.config), None)
    if not isinstance(cfg, dict):
        print(f"[error] Config file missing or invalid: {args.config}", file=sys.stderr)
        return 1

    if args.output and args.target == "all":
        print("[error] --output can only be used with a single --target (krea or anima).", file=sys.stderr)
        return 1

    hosts = list(cfg.get("civitai_hosts") or ["civitai.red", "civitai.com"])
    api_key = os.environ.get("CIVITAI_API_KEY", "").strip()
    if not api_key:
        print("[warn] CIVITAI_API_KEY not set in .env or environment; NSFW/restricted Civitai lookups may 404.", file=sys.stderr)

    cache_path = Path(args.cache) if args.cache else (SCRIPT_DIR / cfg.get("cache_file", "lora_cache.json"))
    notes_path = Path(args.notes) if args.notes else (SCRIPT_DIR / cfg.get("notes_file", "my_lora_notes.json"))
    cache = load_json_file(cache_path, {"files": {}, "hashes": {}})
    overrides = load_json_file(notes_path, {})

    lm_url = os.environ.get("LM_STUDIO_URL") or cfg.get("lm_studio_url") or "http://localhost:1234/v1"
    lm_model = ""
    if args.summarize:
        lm_model, lm_source, lm_available = detect_lm_studio_model(
            lm_url, os.environ.get("LM_STUDIO_MODEL") or cfg.get("lm_studio_model") or ""
        )
        if lm_model:
            print(f"[lm-studio] Model selected ({lm_source}): {lm_model}")
            if len(lm_available) > 1:
                print(f"[lm-studio] Other loaded models: {', '.join(m for m in lm_available if m != lm_model)}")
        else:
            print(f"[lm-studio] Not reachable at {lm_url} — no LLM used (falling back to deterministic notes).")
    else:
        print("[lm-studio] Disabled — no LLM used (deterministic mode).")

    targets = cfg.get("targets") or {}
    selected = list(targets.keys()) if args.target == "all" else [args.target]

    for key in selected:
        if key not in targets:
            print(f"[warn] Target '{key}' not found in config.", file=sys.stderr)
            continue
        sync_target(key, targets[key], hosts, api_key, cache, overrides, args, lm_url, lm_model)

    if not args.dry_run:
        save_json_file(cache_path, cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
