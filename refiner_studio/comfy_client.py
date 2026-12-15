"""Async ComfyUI WebSocket runner + 3-Layer PNG Provenance & Timestamp Trail manager."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
import websockets
from PIL import Image, PngImagePlugin

from .config import FORMULA_VERSION, RUNS_DIR, WINNERS_DIR, ensure_data_dirs

PROVENANCE_CHUNK_KEY = "refiner_studio"


def slugify(text: str, max_len: int = 32) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "run").strip().lower()).strip("-")
    return (s[:max_len].strip("-")) or "run"


def create_campaign_run_dir(title: str, base_dir: Path | None = None) -> Path:
    ensure_data_dirs()
    root = base_dir or RUNS_DIR
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    slug = slugify(title)
    candidate = root / f"{stamp}_{slug}"
    idx = 2
    while candidate.exists():
        candidate = root / f"{stamp}_{slug}-{idx}"
        idx += 1
    candidate.mkdir(parents=True, exist_ok=True)
    timeline = candidate / "timeline.md"
    if not timeline.exists():
        timeline.write_text(
            f"# Campaign Timeline — {title}\n\n"
            f"- **Started:** `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`\n"
            f"- **Folder:** `{candidate}`\n\n"
            f"---\n\n",
            encoding="utf-8",
        )
    return candidate


def stamp_png_provenance(png_bytes: bytes, provenance: dict[str, Any]) -> bytes:
    """Preserve all native ComfyUI PNG chunks (prompt, workflow) and attach `refiner_studio` JSON tEXt chunk."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        pnginfo = PngImagePlugin.PngInfo()
        # Copy all existing string text chunks (including ComfyUI's 'prompt' and 'workflow')
        for k, v in (img.info or {}).items():
            if k == PROVENANCE_CHUNK_KEY:
                continue
            if isinstance(v, str):
                pnginfo.add_text(k, v)
        payload = dict(provenance)
        payload.setdefault("formula_version", FORMULA_VERSION)
        payload.setdefault("stamped_at_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        pnginfo.add_text(PROVENANCE_CHUNK_KEY, json.dumps(payload, ensure_ascii=False))
        out = io.BytesIO()
        img.save(out, format="PNG", pnginfo=pnginfo)
        return out.getvalue()


def read_png_provenance(source: Path | str | bytes) -> dict[str, Any]:
    """Read embedded `refiner_studio` chunk + native ComfyUI `prompt` chunk from any PNG."""
    if isinstance(source, (bytes, bytearray)):
        stream: Any = io.BytesIO(source)
        filename = "<uploaded.png>"
    else:
        p = Path(source)
        stream = p
        filename = p.name

    with Image.open(stream) as img:
        info = dict(img.info or {})
        width, height = img.size

    refiner_meta: dict[str, Any] | None = None
    comfy_prompt: dict[str, Any] | None = None
    if PROVENANCE_CHUNK_KEY in info:
        try:
            refiner_meta = json.loads(info[PROVENANCE_CHUNK_KEY])
        except Exception:
            refiner_meta = {"raw": str(info[PROVENANCE_CHUNK_KEY])}
    if "prompt" in info:
        try:
            comfy_prompt = json.loads(info["prompt"])
        except Exception:
            comfy_prompt = None

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "has_refiner_studio": refiner_meta is not None,
        "has_comfy_prompt": comfy_prompt is not None,
        "refiner_studio": refiner_meta,
        "comfy_prompt": comfy_prompt,
    }


def make_preview_jpeg(png_path: Path, thumb_path: Path, max_edge: int = 1024, quality: int = 88) -> Path:
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(png_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        rgb.save(thumb_path, format="JPEG", quality=quality, optimize=True)
    return thumb_path


def save_iteration_artifacts(
    run_dir: Path,
    png_bytes: bytes,
    provenance: dict[str, Any],
    wave_index: int,
    lineage_short: str,
    iter_index: int,
    vlm_score_pct: int | None = None,
    seed_locked: bool = False,
) -> tuple[Path, Path, Path]:
    """Save stamped PNG, 1024px JPEG preview, and human-readable JSON sidecar with timestamped filename."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%H%M%S")
    score_part = f"_v{vlm_score_pct:02d}" if vlm_score_pct is not None else ""
    lock_part = "_LOCKED" if seed_locked else ""
    stem = f"w{wave_index:02d}_{lineage_short}_i{iter_index:02d}_{ts}{score_part}{lock_part}"
    png_path = run_dir / f"{stem}.png"
    thumb_path = run_dir / f"{stem}.thumb.jpg"
    sidecar_path = run_dir / f"{stem}.json"

    stamped = stamp_png_provenance(png_bytes, provenance)
    png_path.write_bytes(stamped)
    make_preview_jpeg(png_path, thumb_path, max_edge=768)
    sidecar_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    return png_path, thumb_path, sidecar_path


def save_iteration_trace(png_path: Path, raw_trace: dict[str, Any]) -> Path:
    """Persist full raw LLM/ComfyUI I/O trace alongside the iteration PNG."""
    trace_path = png_path.with_suffix(".trace.json")
    trace_path.write_text(json.dumps(raw_trace or {}, indent=2, ensure_ascii=False), encoding="utf-8")
    return trace_path


def restamp_existing_png(png_path: Path, provenance_updates: dict[str, Any]) -> None:
    """Update the `refiner_studio` PNG tEXt chunk & matching JSON sidecar after scoring or human review."""
    if not png_path.is_file():
        return
    raw = png_path.read_bytes()
    existing = read_png_provenance(raw).get("refiner_studio") or {}
    merged = {**existing, **provenance_updates}
    png_path.write_bytes(stamp_png_provenance(raw, merged))
    sidecar = png_path.with_suffix(".json")
    sidecar.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")


def append_timeline_entry(run_dir: Path, entry: dict[str, Any]) -> None:
    """Append a plain-English chronological diary entry to timeline.md."""
    timeline = run_dir / "timeline.md"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    vlm_pct = int(round(float(entry.get("vlm_utility", 0.0)) * 100))
    eff_pct = int(round(float(entry.get("effective_q", 0.0)) * 100))
    lock_str = f"LOCKED ({entry.get('lock_reason', '')})" if entry.get("seed_locked") else f"REROLL ({entry.get('lock_reason', '')})"
    loras = entry.get("loras") or {}
    lora_str = ", ".join(f"`{k.split('/')[-1]}:{v}`" for k, v in loras.items()) or "None"
    rubric = entry.get("rubric") or {}
    rub_str = " · ".join(f"{k}={rubric.get(k, 0):.2f}" for k in ("comp", "pose", "act", "tech", "style"))
    block = (
        f"### `{ts}` — Wave {entry.get('wave_index', 1)} · Lineage `{entry.get('lineage_id')}` · Iter {entry.get('iter_index', 1)} (`#{entry.get('id')}`)\n"
        f"- **File:** `{Path(str(entry.get('image_path', ''))).name}` | **Seed:** `{entry.get('seed')}` ({lock_str}) | **Size:** `{entry.get('width')}x{entry.get('height')}`\n"
        f"- **Scores:** VLM `{vlm_pct}%` · Effective Q `{eff_pct}%` (`{rub_str}`)\n"
        f"- **LoRAs:** {lora_str}\n"
        f"- **Critique / Decision:** {entry.get('vlm_critique') or 'Initial draft'}\n\n"
    )
    with timeline.open("a", encoding="utf-8") as f:
        f.write(block)


def promote_iteration_to_winner(iter_rec: dict[str, Any], winners_dir: Path | None = None) -> Path | None:
    """Re-stamp PNG with latest human rating/tags and copy into refiner_data/winners/."""
    src = Path(str(iter_rec.get("image_path") or ""))
    if not src.is_file():
        return None
    ensure_data_dirs()
    out_dir = winners_dir or WINNERS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H%M")
    slug = slugify(iter_rec.get("brief", "winner"), max_len=24)
    h_part = f"_h{iter_rec['human_rating']}" if iter_rec.get("human_rating") is not None else ""
    q_pct = int(round(float(iter_rec.get("effective_q", 0.0)) * 100))
    dst = out_dir / f"{ts}_{slug}_id{iter_rec['id']}{h_part}_q{q_pct:02d}.png"

    raw = src.read_bytes()
    existing = read_png_provenance(raw).get("refiner_studio") or {}
    merged = {
        **existing,
        "promoted_winner": True,
        "human_rating": iter_rec.get("human_rating"),
        "tags": iter_rec.get("tags") or [],
        "human_notes": iter_rec.get("human_notes") or "",
        "effective_q": iter_rec.get("effective_q"),
    }
    dst.write_bytes(stamp_png_provenance(raw, merged))
    return dst


class ComfyUIClient:
    """Async REST + WebSocket ComfyUI workflow executor."""

    def __init__(self, comfy_url: str = "http://127.0.0.1:8188") -> None:
        self.comfy_url = comfy_url.rstrip("/")
        self.ws_url = self.comfy_url.replace("https://", "wss://").replace("http://", "ws://")

    async def interrupt(self) -> dict[str, Any]:
        """Request immediate ComfyUI execution interrupt via POST /interrupt."""
        try:
            async with httpx.AsyncClient(timeout=5.0) as http:
                r = await http.post(f"{self.comfy_url}/interrupt")
                return {"interrupted": r.status_code == 200, "status_code": r.status_code}
        except Exception as exc:
            return {"interrupted": False, "error": str(exc)}

    async def execute_workflow(
        self,
        workflow_graph: dict[str, Any],
        progress_cb: Callable[[int, int, str], Awaitable[None]] | None = None,
        timeout_sec: float = 300.0,
    ) -> tuple[bytes, dict[str, Any]]:
        """Submit API workflow, track live WS progress, and download the generated PNG bytes."""
        client_id = str(uuid.uuid4())
        ws_endpoint = f"{self.ws_url}/ws?clientId={client_id}"

        async with httpx.AsyncClient(timeout=timeout_sec) as http:
            async with websockets.connect(ws_endpoint, max_size=20 * 1024 * 1024) as ws:
                resp = await http.post(
                    f"{self.comfy_url}/prompt",
                    json={"prompt": workflow_graph, "client_id": client_id},
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"ComfyUI /prompt error {resp.status_code}: {resp.text[:500]}")
                payload = resp.json()
                prompt_id = payload.get("prompt_id")
                if not prompt_id:
                    raise RuntimeError(f"ComfyUI /prompt missing prompt_id: {payload}")

                # Wait for execution completion via WebSocket
                deadline = asyncio.get_event_loop().time() + timeout_sec
                while True:
                    remaining = deadline - asyncio.get_event_loop().time()
                    if remaining <= 0:
                        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s")
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=remaining)
                    if isinstance(raw_msg, bytes):
                        continue  # skip binary preview frames
                    msg = json.loads(raw_msg)
                    mtype = msg.get("type")
                    mdata = msg.get("data") or {}
                    if mtype == "progress" and mdata.get("prompt_id") in (None, prompt_id):
                        if progress_cb:
                            await progress_cb(int(mdata.get("value", 0)), int(mdata.get("max", 8)), str(mdata.get("node", "")))
                    elif mtype == "execution_error" and mdata.get("prompt_id") == prompt_id:
                        raise RuntimeError(f"ComfyUI execution error: {mdata.get('exception_message') or mdata}")
                    elif mtype == "executing" and mdata.get("prompt_id") == prompt_id and mdata.get("node") is None:
                        break

            # Fetch output filename from /history/{prompt_id}
            hist_resp = await http.get(f"{self.comfy_url}/history/{prompt_id}")
            hist_resp.raise_for_status()
            hist = hist_resp.json().get(prompt_id) or {}
            outputs = hist.get("outputs") or {}
            image_info: dict[str, Any] | None = None
            for node_out in outputs.values():
                imgs = node_out.get("images") or []
                if imgs:
                    image_info = imgs[0]
                    break
            if not image_info:
                raise RuntimeError(f"ComfyUI prompt {prompt_id} produced no output images.")

            view_resp = await http.get(
                f"{self.comfy_url}/view",
                params={
                    "filename": image_info["filename"],
                    "subfolder": image_info.get("subfolder", ""),
                    "type": image_info.get("type", "output"),
                },
            )
            view_resp.raise_for_status()
            return view_resp.content, {"prompt_id": prompt_id, "image_info": image_info}


# --- Section 15: Historical ComfyUI PNG Metadata Extractor & Archive Scanner ---

_SECTION_SPLIT_RE = re.compile(r"(?:^|\n)==\s*([a-zA-Z0-9_ -]+?)\s*==\s*\n")


def _parse_sections_from_prompt(prompt_text: str) -> dict[str, str]:
    txt = str(prompt_text or "").strip()
    if "==" not in txt:
        return {}
    parts = _SECTION_SPLIT_RE.split(txt)
    if len(parts) < 3:
        return {}
    out: dict[str, str] = {}
    for idx in range(1, len(parts) - 1, 2):
        key = parts[idx].strip().lower().replace(" ", "_")
        val = parts[idx + 1].strip()
        if key and val:
            out[key] = val
    return out


def _resolve_graph_string(graph: dict[str, Any], val: Any, depth: int = 0) -> str:
    if depth > 4:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list) and len(val) >= 1:
        ref_node = graph.get(str(val[0]))
        if isinstance(ref_node, dict):
            inp = ref_node.get("inputs") or {}
            for k in ("value", "string", "text", "prompt", "positive"):
                if k in inp:
                    resolved = _resolve_graph_string(graph, inp[k], depth + 1)
                    if resolved:
                        return resolved
    return ""


def parse_comfy_png_metadata(png_path: Path | str) -> dict[str, Any]:
    """Extract checkpoint, prompt, LoRAs, sampler, steps, seed, and dimensions from a ComfyUI PNG."""
    p = Path(png_path)
    raw_bytes = p.read_bytes()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]

    with Image.open(io.BytesIO(raw_bytes)) as im:
        width, height = im.size
        info = dict(im.info or {})

    refiner_meta: dict[str, Any] = {}
    if PROVENANCE_CHUNK_KEY in info:
        try:
            refiner_meta = json.loads(info[PROVENANCE_CHUNK_KEY])
        except Exception:
            refiner_meta = {}

    prompt_graph: dict[str, Any] = {}
    if "prompt" in info:
        try:
            parsed = json.loads(info["prompt"])
            if isinstance(parsed, dict):
                prompt_graph = parsed
        except Exception:
            prompt_graph = {}

    has_metadata = bool(prompt_graph or refiner_meta)
    checkpoint = str(refiner_meta.get("checkpoint") or "")
    prompt_text = str(refiner_meta.get("prompt_text") or "")
    loras: dict[str, float] = {}
    if isinstance(refiner_meta.get("loras"), dict):
        for k, v in refiner_meta["loras"].items():
            try:
                loras[str(k).replace("\\", "/")] = round(float(v), 3)
            except (TypeError, ValueError):
                pass

    steps = int(refiner_meta.get("steps") or 8)
    cfg = float(refiner_meta.get("cfg") or 1.0)
    sampler = str(refiner_meta.get("sampler") or "euler")
    scheduler = str(refiner_meta.get("scheduler") or "simple")
    seed = int(refiner_meta.get("seed") or 0)

    if prompt_graph:
        pos_candidates: list[str] = []
        for _nid, node in prompt_graph.items():
            if not isinstance(node, dict):
                continue
            ctype = str(node.get("class_type") or "")
            inp = node.get("inputs") or {}
            title = str((node.get("_meta") or {}).get("title") or "").lower()

            if not checkpoint and ctype in (
                "UNETLoader", "CheckpointLoaderSimple", "CheckpointLoader",
                "DiffusionModelLoader", "UnetLoaderGGUF", "GGUFLoader",
            ):
                for ck in ("unet_name", "ckpt_name", "model_name"):
                    if inp.get(ck):
                        checkpoint = str(inp[ck]).replace("\\", "/")
                        break

            if ctype in ("LoraLoaderModelOnly", "LoraLoader"):
                lname = str(inp.get("lora_name") or "").strip().replace("\\", "/")
                if lname and lname.lower() != "none":
                    try:
                        w = float(inp.get("strength_model", inp.get("strength", 0.0)))
                        if abs(w) > 1e-6:
                            loras[lname] = round(w, 3)
                    except (TypeError, ValueError):
                        pass
            elif "power lora loader" in ctype.lower():
                for lk, lv in inp.items():
                    if str(lk).startswith("lora_") and isinstance(lv, dict) and lv.get("on"):
                        lname = str(lv.get("lora") or "").strip().replace("\\", "/")
                        if lname and lname.lower() != "none":
                            try:
                                w = float(lv.get("strength", 0.0))
                                if abs(w) > 1e-6:
                                    loras[lname] = round(w, 3)
                            except (TypeError, ValueError):
                                pass
            elif "lora stack" in ctype.lower():
                for idx in range(1, 10):
                    sw = str(inp.get(f"switch_{idx}", "On")).lower()
                    lname = str(inp.get(f"lora_name_{idx}") or "").strip().replace("\\", "/")
                    if sw != "off" and lname and lname.lower() != "none":
                        try:
                            w = float(inp.get(f"model_weight_{idx}", 0.0))
                            if abs(w) > 1e-6:
                                loras[lname] = round(w, 3)
                        except (TypeError, ValueError):
                            pass

            if ctype in ("CLIPTextEncode", "CLIPTextEncodeFlux", "CLIPTextEncodeSDXL") and "negative" not in title:
                for tk in ("text", "clip_l", "t5xxl", "prompt"):
                    if tk in inp:
                        resolved = _resolve_graph_string(prompt_graph, inp[tk]).strip()
                        if resolved:
                            pos_candidates.append(resolved)

            if ctype in ("KSampler", "KSamplerAdvanced"):
                if "steps" in inp and isinstance(inp["steps"], (int, float)):
                    steps = int(inp["steps"])
                if "cfg" in inp and isinstance(inp["cfg"], (int, float)):
                    cfg = float(inp["cfg"])
                if isinstance(inp.get("sampler_name"), str):
                    sampler = inp["sampler_name"]
                if isinstance(inp.get("scheduler"), str):
                    scheduler = inp["scheduler"]
                for sk in ("seed", "noise_seed"):
                    if isinstance(inp.get(sk), int):
                        seed = int(inp[sk])
                        break
            elif ctype == "KSamplerSelect" and isinstance(inp.get("sampler_name"), str):
                sampler = inp["sampler_name"]
            elif ctype in ("BasicScheduler", "Flux2Scheduler"):
                if isinstance(inp.get("steps"), (int, float)):
                    steps = int(inp["steps"])
                if isinstance(inp.get("scheduler"), str):
                    scheduler = inp["scheduler"]
            elif ctype == "RandomNoise" and isinstance(inp.get("noise_seed"), int):
                seed = int(inp["noise_seed"])
            elif ctype == "CFGGuider" and isinstance(inp.get("cfg"), (int, float)):
                cfg = float(inp["cfg"])

        if not prompt_text and pos_candidates:
            prompt_text = max(pos_candidates, key=len)

    sections = refiner_meta.get("sections") if isinstance(refiner_meta.get("sections"), dict) else _parse_sections_from_prompt(prompt_text)
    return {
        "source_path": str(p),
        "filename": p.name,
        "file_hash": file_hash,
        "has_metadata": has_metadata,
        "checkpoint": checkpoint,
        "prompt_text": prompt_text,
        "sections": sections or {},
        "loras": loras,
        "width": int(width),
        "height": int(height),
        "steps": int(steps),
        "cfg": float(cfg),
        "sampler": sampler,
        "scheduler": scheduler,
        "seed": int(seed),
    }


def make_thumbnail_for_existing_png(src_png: Path | str, run_dir: Path, stem_prefix: str) -> Path:
    """Create a 512px JPEG thumbnail in run_dir without modifying or copying the original PNG."""
    run_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = run_dir / f"{stem_prefix}.thumb.jpg"
    with Image.open(src_png) as im:
        im_rgb = im.convert("RGB")
        im_rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
        im_rgb.save(thumb_path, format="JPEG", quality=86)
    return thumb_path


def scan_comfy_archive_folder(
    folder: Path | str,
    checkpoint_filter: str = "krea",
    recursive: bool = True,
    max_images: int = 200,
    existing_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Scan a folder of historical ComfyUI PNGs and filter by checkpoint compatibility."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Archive folder not found: {root}")

    pattern_iter = root.rglob("*.png") if recursive else root.glob("*.png")
    all_pngs = sorted((f for f in pattern_iter if f.is_file()), key=lambda f: f.stat().st_mtime, reverse=True)

    filt = (checkpoint_filter or "").strip().lower()
    seen_hashes: set[str] = set(existing_hashes or set())
    matched: list[dict[str, Any]] = []
    checkpoint_counts: dict[str, int] = {}
    skipped_no_meta = 0
    skipped_mismatch = 0
    skipped_dup = 0

    for fp in all_pngs:
        try:
            meta = parse_comfy_png_metadata(fp)
        except Exception:
            skipped_no_meta += 1
            continue
        if not meta["has_metadata"]:
            skipped_no_meta += 1
            continue
        ckpt = meta["checkpoint"] or "(unknown)"
        checkpoint_counts[ckpt] = checkpoint_counts.get(ckpt, 0) + 1
        if filt and filt not in ckpt.lower():
            skipped_mismatch += 1
            continue
        if meta["file_hash"] in seen_hashes:
            skipped_dup += 1
            continue
        seen_hashes.add(meta["file_hash"])
        matched.append(meta)
        if len(matched) >= max(1, int(max_images)):
            break

    return {
        "folder": str(root),
        "checkpoint_filter": checkpoint_filter,
        "total_pngs_found": len(all_pngs),
        "matched_count": len(matched),
        "skipped_no_metadata": skipped_no_meta,
        "skipped_checkpoint_mismatch": skipped_mismatch,
        "skipped_duplicate": skipped_dup,
        "checkpoint_counts": checkpoint_counts,
        "items": matched,
    }
