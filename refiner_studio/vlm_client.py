"""Stateless OpenAI-compatible VLM & Nomic Embedding client reading local krea2-prompting skills."""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

from .config import (
    PROMPT_SECTIONS,
    RESOLUTION_PRESETS,
    TAG_TAXONOMY,
    load_runtime_settings,
    sanitize_brief_constraints,
)


def _encode_image_data_url(image_path: Path | str) -> str:
    p = Path(image_path)
    raw = p.read_bytes()
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _repair_json_syntax(raw: str) -> tuple[str, list[str]]:
    """Deterministically repair minor structural JSON syntax glitches (missing/mismatched braces, trailing commas).

    Does NOT close unterminated strings (truncated mid-value output must still trigger SLM retry).
    """
    repairs: list[str] = []
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    escaped = False
    n = len(raw)
    i = 0

    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue

        if ch == "{":
            stack.append("}")
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            stack.append("]")
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            # Skip trailing comma immediately before '}' or ']'
            j = i + 1
            while j < n and raw[j] in " \t\r\n":
                j += 1
            if j < n and raw[j] in "}]":
                if "removed_trailing_comma" not in repairs:
                    repairs.append("removed_trailing_comma")
                i += 1
                continue
            out.append(ch)
            i += 1
            continue

        if ch in "}]":
            if not stack:
                if "dropped_extra_closing_delimiter" not in repairs:
                    repairs.append("dropped_extra_closing_delimiter")
                i += 1
                continue
            expected = stack.pop()
            if ch != expected:
                repairs.append(f"fixed_mismatched_delimiter:{ch}->{expected}")
            out.append(expected)
            i += 1
            continue

        out.append(ch)
        i += 1

    if not in_str and stack:
        suffix = "".join(reversed(stack))
        out.append(suffix)
        repairs.append(f"auto_closed_delimiters:{suffix}")

    return "".join(out), repairs


def _extract_json_object_with_repairs(text: str) -> tuple[dict[str, Any], list[str]]:
    """Robustly parse JSON from local LLM responses with deterministic structural syntax repair."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*)\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        # Handle unclosed leading markdown fence (e.g. ```json\n{...)
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE).strip()

    start = cleaned.find("{")
    if start == -1:
        # Let json.loads raise a standard JSONDecodeError
        obj = json.loads(cleaned)
        if not isinstance(obj, dict):
            raise json.JSONDecodeError("Expected top-level JSON object", cleaned, 0)
        return obj, []

    sliced_from_start = cleaned[start:]
    end = sliced_from_start.rfind("}")
    candidate = sliced_from_start[: end + 1] if end > 0 else sliced_from_start

    # 1. Strict parse first
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj, []
    except json.JSONDecodeError as orig_exc:
        first_exc: json.JSONDecodeError | None = orig_exc
    else:
        first_exc = json.JSONDecodeError("Expected top-level JSON object", candidate, 0)

    # 2. Try raw_decode (strips trailing commentary or stray extra braces after a complete object)
    try:
        dec_obj, dec_end = json.JSONDecoder().raw_decode(sliced_from_start)
        if isinstance(dec_obj, dict) and dec_end > 0:
            return dec_obj, ["json_repaired:stripped_trailing_text"]
    except json.JSONDecodeError:
        pass

    # 3. Deterministic structural repair (missing trailing '}', mismatched ']' vs '}', trailing commas)
    for attempt_src in (sliced_from_start, candidate):
        repaired, repairs = _repair_json_syntax(attempt_src)
        if not repairs:
            continue
        try:
            obj = json.loads(repaired)
            if isinstance(obj, dict):
                return obj, [f"json_repaired:{r}" for r in repairs]
        except json.JSONDecodeError:
            try:
                dec_obj, dec_end = json.JSONDecoder().raw_decode(repaired)
                if isinstance(dec_obj, dict) and dec_end > 0:
                    return dec_obj, [f"json_repaired:{r}" for r in repairs] + ["json_repaired:stripped_trailing_text"]
            except json.JSONDecodeError:
                pass

    assert first_exc is not None
    raise first_exc


def _extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse JSON from local LLM responses (stripping reasoning/code fences & repairing minor syntax glitches)."""
    parsed, _ = _extract_json_object_with_repairs(text)
    return parsed


def _sanitize_user_content(user_content: list[dict[str, Any]] | str) -> Any:
    """Replace base64 image data URLs with compact byte-length placeholders for raw trace storage."""
    if isinstance(user_content, str):
        return user_content
    out: list[dict[str, Any]] = []
    for item in user_content:
        if not isinstance(item, dict):
            out.append(item)
            continue
        if item.get("type") == "image_url":
            url = str((item.get("image_url") or {}).get("url") or "")
            approx_bytes = int(len(url) * 3 / 4) if url.startswith("data:") else len(url)
            out.append({"type": "image_url", "image_url": {"url": f"[IMAGE_DATA_URL omitted, ~{approx_bytes} bytes]"}})
        else:
            out.append(dict(item))
    return out


def _clean_section_key(raw_key: str) -> str:
    return re.sub(r"^[\s=]+|[\s=]+$", "", str(raw_key or "")).strip().lower()


def _strip_subject_from_prompt_snippet(prompt_text: str, max_chars: int = 200) -> str:
    """Strip == subject == and == outfit == blocks from historical exemplar snippets so old character traits never bleed into new briefs."""
    txt = str(prompt_text or "").strip()
    if not txt:
        return ""
    if "==" in txt:
        parts = re.split(r"(?m)^\s*==\s*([^=\n]+?)\s*==\s*$", txt)
        kept: list[str] = []
        # parts = [preamble, key1, body1, key2, body2, ...]
        for idx in range(1, len(parts) - 1, 2):
            k = _clean_section_key(parts[idx])
            body = parts[idx + 1].strip()
            if k in ("subject", "subject 1", "subject 2", "outfit") or not body:
                continue
            kept.append(f"== {k} == {body}")
        if kept:
            return " | ".join(kept)[:max_chars]
        return "(subject/outfit omitted — borrow LoRA/style balance only)"
    # Unstructured legacy prompt: omit raw subject tokens to prevent hair/age bleed
    return "(unstructured legacy prompt omitted to prevent subject bleed — borrow LoRA stack only)"


def _format_constraints_block(brief_constraints: dict[str, Any] | None, *, critic_mode: bool = False) -> str:
    """Format user-authored 9-section structured constraints & importance (1..10) for Phase A / Phase C."""
    clean = sanitize_brief_constraints(brief_constraints)
    if not clean:
        return ""
    locked: list[str] = []
    high: list[str] = []
    flex: list[str] = []
    for sec in PROMPT_SECTIONS:
        item = clean.get(sec)
        if not item:
            continue
        imp = int(item.get("importance", 6))
        txt = str(item.get("text") or "").strip()
        if item.get("is_auto"):
            flex.append(f"- == {sec} == [i={imp}, AUTO]: planner chooses best fit")
        elif imp >= 9:
            locked.append(f"- == {sec} == [i={imp}, LOCKED ANCHOR]: {txt}")
        elif imp >= 5:
            high.append(f"- == {sec} == [i={imp}, HIGH]: {txt}")
        else:
            flex.append(f"- == {sec} == [i={imp}, FLEX]: {txt}")

    lines: list[str] = []
    if critic_mode:
        lines.append("USER STRUCTURED FIELD CONSTRAINTS (CHECK EVERY LOCKED ANCHOR):")
        if locked:
            lines.append("  MANDATORY LOCKED ANCHORS (i=9-10 — if ANY is violated or drifted, score its axis <= 0.45 and restore it in next_mutation):")
            lines.extend(f"    {x}" for x in locked)
        if high:
            lines.append("  HIGH-PRIORITY FIELDS (i=5-8):")
            lines.extend(f"    {x}" for x in high)
        if flex:
            lines.append("  FLEXIBLE / AUTO FIELDS (i=1-4 — creative variation OK):")
            lines.extend(f"    {x}" for x in flex)
    else:
        lines.append("USER STRUCTURED FIELD CONSTRAINTS (OBEY IMPORTANCE WEIGHTS STRICTLY):")
        if locked:
            lines.append("  LOCKED ANCHORS (i=9-10 — NON-NEGOTIABLE; expand into concrete visual traits in that section, NEVER drift or contradict):")
            lines.extend(f"    {x}" for x in locked)
        if high:
            lines.append("  HIGH-PRIORITY FIELDS (i=5-8 — follow closely):")
            lines.extend(f"    {x}" for x in high)
        if flex:
            lines.append("  FLEXIBLE / AUTO FIELDS (i=1-4 — creative freedom allowed):")
            lines.extend(f"    {x}" for x in flex)
    return "\n".join(lines)


_NON_SECTION_PLAN_KEYS = frozenset({
    "loras",
    "width",
    "height",
    "steps",
    "sampler",
    "scheduler",
    "rationale",
    "mutation_reason",
    "prompt_text",
})


def _hoist_misnested_plan_fields(
    container: dict[str, Any],
    sections: dict[str, Any],
    warnings: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rescue plan fields (loras, width, height, steps, etc.) if the SLM forgot to close `sections` before them."""
    if not isinstance(sections, dict):
        return container, {}
    out_container = dict(container or {})
    clean_sections: dict[str, Any] = {}
    hoisted: list[str] = []
    for raw_k, raw_v in sections.items():
        ck = _clean_section_key(raw_k)
        if ck in _NON_SECTION_PLAN_KEYS:
            if ck not in out_container or out_container.get(ck) in (None, "", {}):
                out_container[ck] = raw_v
            hoisted.append(ck)
        else:
            clean_sections[raw_k] = raw_v
    if hoisted:
        warnings.append(f"hoisted_misnested_keys_from_sections:{','.join(hoisted)}")
    return out_container, clean_sections


def format_sections_to_prompt(sections: dict[str, str]) -> str:
    order = ["subject", "outfit", "pose", "action", "scenery", "camera", "lighting", "expression", "style"]
    cleaned_map: dict[str, str] = {}
    for raw_k, raw_v in (sections or {}).items():
        k = _clean_section_key(raw_k)
        v = str(raw_v or "").strip()
        if k and v:
            cleaned_map[k] = v
    blocks: list[str] = []
    used: set[str] = set()
    for key in order:
        val = cleaned_map.get(key, "")
        if val:
            blocks.append(f"== {key} ==\n{val}")
            used.add(key)
    for key, val in cleaned_map.items():
        if key not in used and val:
            blocks.append(f"== {key} ==\n{val}")
    return "\n\n".join(blocks)


class VLMClient:
    """Stateless multimodal client talking to LM Studio/Bionic Local Model API (:1234/v1)."""

    def __init__(
        self,
        llama_server_url: str | None = None,
        llama_embed_url: str | None = None,
        vlm_model: str | None = None,
        planner_model: str | None = None,
        embed_model: str | None = None,
        skill_dir: Path | str | None = None,
        call_logger: Callable[[dict[str, Any]], int | None] | None = None,
    ) -> None:
        settings = load_runtime_settings()
        self.llama_server_url = (llama_server_url or settings["llama_server_url"]).rstrip("/")
        self.llama_embed_url = (llama_embed_url or settings["llama_embed_url"]).rstrip("/")
        self.vlm_model = vlm_model or settings["vlm_model"]
        self.planner_model = planner_model or settings["planner_model"]
        self.embed_model = embed_model or settings["embed_model"]
        self.skill_dir = Path(skill_dir or settings["krea_skill_dir"])
        self.call_logger = call_logger
        self.call_context: dict[str, Any] = {}

    SKILL_DOMAIN_MAP: dict[str, str] = {
        "adult_explicit": "adult.md",
        "portrait": "photoreal.md",
        "style": "styles.md",
        "general": "poses.md",
    }
    SKILL_MD_MAX_CHARS = 26000
    SKILL_REF_MAX_CHARS = 2600

    def describe_skill_injection(self, brief_domain: str = "general") -> dict[str, Any]:
        """Return exact Krea 2 prompting skill files, truncation stats, and pipeline usage metadata."""
        domain = brief_domain if brief_domain in self.SKILL_DOMAIN_MAP else "general"
        ref_name = self.SKILL_DOMAIN_MAP.get(domain, "poses.md")
        skill_md = self.skill_dir / "SKILL.md"
        ref_file = self.skill_dir / "references" / ref_name
        refs_dir = self.skill_dir / "references"

        injected_files: list[dict[str, Any]] = []
        parts: list[str] = []

        for role, fp, max_chars in (
            ("core_skill", skill_md, self.SKILL_MD_MAX_CHARS),
            (f"domain_reference:{domain}", ref_file, self.SKILL_REF_MAX_CHARS),
        ):
            exists = fp.is_file()
            txt = fp.read_text(encoding="utf-8", errors="replace") if exists else ""
            excerpt = txt[:max_chars]
            if exists:
                parts.append(excerpt)
            injected_files.append({
                "role": role,
                "path": str(fp),
                "exists": exists,
                "total_chars": len(txt),
                "injected_chars": len(excerpt),
                "truncated": len(txt) > max_chars,
                "max_chars": max_chars,
            })

        avail_refs = sorted(f.name for f in refs_dir.glob("*.md")) if refs_dir.is_dir() else []
        return {
            "skill_dir": str(self.skill_dir),
            "brief_domain": domain,
            "domain_map": dict(self.SKILL_DOMAIN_MAP),
            "injected_files": injected_files,
            "available_reference_files": avail_refs,
            "pipeline_usage": (
                f"Phase A (Text Planner) injects krea2-prompting/SKILL.md (first {self.SKILL_MD_MAX_CHARS:,} chars) + "
                f"references/{ref_name} (first {self.SKILL_REF_MAX_CHARS:,} chars) + up to 32 compact LoRA menu entries + "
                "Eq 5 retrieved winners/fix-pairs into the llama.cpp system/user prompts. "
                "Phase C (Vision Critic) injects the 7-axis split rubric rules (Prompt Fit vs Aesthetic) + up to 24 compact LoRA menu "
                "entries + current 9-section prompt + locked field anchors + human tags/notes + image(s)."
            ),
            "excerpt_text": "\n\n---\n\n".join(parts),
        }

    def _load_skill_excerpt(self, brief_domain: str = "general") -> str:
        """Load compact Krea 2 prompting rules from the configured krea2-prompting skill directory."""
        return str(self.describe_skill_injection(brief_domain).get("excerpt_text") or "")

    def _format_compact_lora_menu(self, catalog_loras: list[dict[str, Any]], max_items: int = 32) -> str:
        lines: list[str] = []
        for item in catalog_loras[:max_items]:
            trigs = ", ".join(item.get("triggers") or []) or "none"
            clash_notes = ""
            clashes = [c for c in (item.get("clashes") or []) if "clash" in c.get("status", "")]
            if clashes:
                clash_notes = " [CLASH: " + ", ".join(c["other"].split("/")[-1] for c in clashes[:2]) + "]"
            lines.append(
                f"- `{item['lora_path']}` ({item['category']}) | learned={item.get('learned_w', item['prior_w']):.2f} "
                f"[{item['w_min']}..{item['w_max']}] | UCB={item.get('ucb_score', 0.5):.2f} | triggers: {trigs} | "
                f"{str(item.get('notes', ''))[:140]}{clash_notes}"
            )
        return "\n".join(lines)

    async def embed_text(self, text: str, is_query: bool = False) -> bytes | None:
        """Compute L2-normalized float32 Nomic embedding on CPU-only llama-server (:1236)."""
        prefix = "search_query: " if is_query else "search_document: "
        payload = {"model": "nomic-embed-text-v1.5", "input": f"{prefix}{(text or '').strip()[:3000]}"}
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                r = await client.post(f"{self.llama_embed_url}/embeddings", json=payload)
                if r.status_code != 200:
                    return None
                data = r.json().get("data") or []
                if not data:
                    return None
                vec = np.asarray(data[0]["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm <= 1e-12:
                    return None
                return (vec / norm).astype(np.float32).tobytes()
        except Exception:
            return None

    async def _chat_json_with_trace(
        self,
        system_prompt: str,
        user_content: list[dict[str, Any]] | str,
        model_override: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        timeout_sec: float = 600.0,
        phase: str = "",
        reasoning_budget: int | None = 1536,
        retry_on_truncation: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            return await self._chat_json_with_trace_once(
                system_prompt=system_prompt,
                user_content=user_content,
                model_override=model_override,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_sec=timeout_sec,
                phase=phase,
                reasoning_budget=reasoning_budget,
            )
        except (json.JSONDecodeError, RuntimeError) as exc:
            first_trace = getattr(exc, "raw_trace", None) or {}
            finish_reason = str(first_trace.get("finish_reason") or "")
            raw_content = str(first_trace.get("raw_content") or "").strip()
            is_retryable = (
                isinstance(exc, json.JSONDecodeError)
                or finish_reason == "length"
                or "returned empty content" in str(exc)
            )
            if not (retry_on_truncation and is_retryable):
                raise

            # Path A: If we got a non-truncated malformed JSON payload, ask the SLM directly to fix ONLY the JSON syntax.
            if isinstance(exc, json.JSONDecodeError) and raw_content and finish_reason != "length":
                repair_sys = (
                    "You are a strict JSON syntax repair utility. Output ONLY the single repaired, syntactically valid JSON object. "
                    "Preserve all existing keys, values, prompts, and numbers verbatim. Fix missing braces, brackets, commas, or unescaped quotes. "
                    "No markdown fences, no commentary."
                )
                repair_user = (
                    f"The previous response failed JSON parsing with: {exc}\n\n"
                    f"Repair this malformed JSON and return ONLY the valid JSON object:\n{raw_content}"
                )
                try:
                    repaired_parsed, repair_trace = await self._chat_json_with_trace_once(
                        system_prompt=repair_sys,
                        user_content=repair_user,
                        model_override=model_override,
                        temperature=0.0,
                        max_tokens=max(int(max_tokens), 10240),
                        timeout_sec=timeout_sec,
                        phase=phase,
                        reasoning_budget=0,
                    )
                    repair_trace.setdefault("parse_warnings", []).append("repaired_via_slm_json_fix")
                    return repaired_parsed, repair_trace
                except (json.JSONDecodeError, RuntimeError):
                    pass

            # Path B: Full regeneration retry with reasoning_budget=0 (handles length truncation, empty content, or failed syntax repair).
            if reasoning_budget == 0 and finish_reason == "length":
                raise
            if finish_reason == "length" or "returned empty content" in str(exc):
                retry_hint = (
                    "\nCRITICAL: Your previous reply hit the length limit or returned empty content. "
                    "Skip lengthy thinking and emit ONLY the complete valid JSON object immediately."
                )
            else:
                retry_hint = (
                    f"\nCRITICAL: Your previous reply had invalid JSON ({exc}). "
                    "Double-check all closing braces `}`, brackets `]`, commas, and escaped quotes, "
                    "and emit ONLY one complete valid JSON object with zero markdown fences or extra text."
                )
            parsed, retry_trace = await self._chat_json_with_trace_once(
                system_prompt=system_prompt + retry_hint,
                user_content=user_content,
                model_override=model_override,
                temperature=min(float(temperature), 0.25),
                max_tokens=max(int(max_tokens), 10240),
                timeout_sec=timeout_sec,
                phase=phase,
                reasoning_budget=0,
            )
            retry_trace.setdefault("parse_warnings", []).append("retried_with_reasoning_budget_0")
            return parsed, retry_trace

    async def _chat_json_with_trace_once(
        self,
        system_prompt: str,
        user_content: list[dict[str, Any]] | str,
        model_override: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        timeout_sec: float = 600.0,
        phase: str = "",
        reasoning_budget: int | None = 1536,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        t0 = time.monotonic()
        model_label = Path(model_override or self.vlm_model).name
        endpoint = f"{self.llama_server_url}/chat/completions"
        full_system = system_prompt + "\nKeep internal reasoning concise (under 400 words) and output the final JSON object immediately."
        sanitized_user = _sanitize_user_content(user_content)
        body: dict[str, Any] = {
            "model": model_label,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_content},
            ],
        }
        sanitized_request: dict[str, Any] = {
            "model": model_label,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": full_system},
                {"role": "user", "content": sanitized_user},
            ],
        }
        if reasoning_budget is not None:
            body["reasoning_budget"] = int(reasoning_budget)
            sanitized_request["reasoning_budget"] = int(reasoning_budget)
        eff_phase = phase or str(self.call_context.get("phase") or "")
        trace: dict[str, Any] = {
            "phase": eff_phase,
            "model": model_label,
            "model_path": str(model_override or self.vlm_model),
            "endpoint": endpoint,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "system_prompt": full_system,
            "user_prompt": sanitized_user,
            "request_json": sanitized_request,
            "response_json": {},
            "status_code": None,
            "finish_reason": None,
            "usage": {},
            "timings": {},
            "raw_content": "",
            "raw_reasoning": "",
            "parse_warnings": [],
            "parsed_json": None,
            "elapsed_sec": 0.0,
            "error": "",
            "llm_call_id": None,
        }
        err_exc: Exception | None = None
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                r = await client.post(endpoint, json=body)
                trace["status_code"] = r.status_code
                if r.status_code != 200:
                    trace["raw_content"] = r.text[:4000]
                    trace["response_json"] = {"status_code": r.status_code, "raw_text": r.text[:4000]}
                    err_msg = f"llama-server API error {r.status_code}: {r.text[:400]}"
                    trace["error"] = err_msg
                    raise RuntimeError(err_msg)
                resp_json = r.json()
                trace["response_json"] = resp_json
                choice = (resp_json.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                finish = choice.get("finish_reason")
                trace["finish_reason"] = finish
                trace["usage"] = resp_json.get("usage") or {}
                trace["timings"] = resp_json.get("timings") or {}
                trace["raw_content"] = content
                trace["raw_reasoning"] = reasoning

                if "<think>" in content:
                    trace["parse_warnings"].append("stripped_think_tags")
                if "```" in content:
                    trace["parse_warnings"].append("stripped_markdown_code_fence")

                if not content:
                    if reasoning and "{" in reasoning and "}" in reasoning:
                        try:
                            parsed, repair_warns = _extract_json_object_with_repairs(reasoning)
                            trace["parse_warnings"].append("extracted_json_from_reasoning_fallback")
                            trace["parse_warnings"].extend(repair_warns)
                            trace["parsed_json"] = parsed
                            return parsed, trace
                        except Exception:
                            pass
                    err_msg = (
                        f"Model '{model_label}' returned empty content (finish_reason={finish}, reasoning_chars={len(reasoning)}). "
                        "Try switching planner/critic GGUF."
                    )
                    trace["error"] = err_msg
                    raise RuntimeError(err_msg)

                parsed, repair_warns = _extract_json_object_with_repairs(content)
                if repair_warns:
                    trace["parse_warnings"].extend(repair_warns)
                trace["parsed_json"] = parsed
                return parsed, trace
        except Exception as exc:
            err_exc = exc
            if not trace["error"]:
                trace["error"] = f"{type(exc).__name__}: {exc}"
            setattr(exc, "raw_trace", trace)
            raise
        finally:
            trace["elapsed_sec"] = round(time.monotonic() - t0, 3)
            if self.call_logger is not None:
                try:
                    usage = trace.get("usage") or {}
                    timings = trace.get("timings") or {}
                    call_id = self.call_logger({
                        "campaign_id": self.call_context.get("campaign_id"),
                        "wave_index": self.call_context.get("wave_index"),
                        "iter_id": self.call_context.get("iter_id"),
                        "lineage_id": self.call_context.get("lineage_id") or "",
                        "phase": eff_phase,
                        "model": trace["model"],
                        "endpoint": trace["endpoint"],
                        "status": "error" if trace["error"] else "ok",
                        "http_status": trace["status_code"],
                        "finish_reason": trace["finish_reason"] or "",
                        "elapsed_sec": trace["elapsed_sec"],
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "tok_per_sec": timings.get("predicted_per_second"),
                        "request_json": trace["request_json"],
                        "response_json": trace["response_json"],
                        "raw_reasoning": trace["raw_reasoning"],
                        "raw_content": trace["raw_content"],
                        "parse_warnings": trace["parse_warnings"],
                        "error_text": trace["error"],
                    })
                    trace["llm_call_id"] = call_id
                    if err_exc is not None and call_id is not None:
                        setattr(err_exc, "llm_call_id", call_id)
                except Exception:
                    pass

    async def _chat_json(
        self,
        system_prompt: str,
        user_content: list[dict[str, Any]] | str,
        model_override: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 8192,
        timeout_sec: float = 600.0,
    ) -> dict[str, Any]:
        parsed, _ = await self._chat_json_with_trace(
            system_prompt=system_prompt,
            user_content=user_content,
            model_override=model_override,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_sec=timeout_sec,
        )
        return parsed

    async def plan_initial_config(
        self,
        brief: str,
        brief_domain: str,
        catalog: dict[str, Any],
        retrieval_bundle: dict[str, Any],
        pinned_loras: list[str] | None = None,
        banned_loras: list[str] | None = None,
        variation_hint: str = "",
        reference_image_path: str | None = None,
        brief_constraints: dict[str, Any] | None = None,
        phase: str | None = None,
    ) -> dict[str, Any]:
        """Draft a fresh 9-section Krea 2 prompt + validated LoRA stack & resolution preset."""
        skill_info = self.describe_skill_injection(brief_domain)
        skill_text = str(skill_info.get("excerpt_text") or "")
        catalog_loras = catalog.get("loras") or []
        lora_menu = self._format_compact_lora_menu(catalog_loras)
        preset_str = ", ".join(f"{p['width']}x{p['height']}" for p in RESOLUTION_PRESETS[:18])

        retrieval_lines: list[str] = []
        for ex in retrieval_bundle.get("positive_exemplars") or []:
            note_txt = str(ex.get("human_notes") or "").strip()
            note_part = f" | human_note='{note_txt[:140]}'" if note_txt else ""
            safe_snip = _strip_subject_from_prompt_snippet(ex.get("prompt_text") or "", max_chars=200)
            retrieval_lines.append(
                f"PROVEN WINNER (Q={ex['effective_q']:.2f}): loras={ex['loras']} | "
                f"craft_snippet='{safe_snip}'{note_part}"
            )
        if retrieval_bundle.get("explore_exemplar"):
            ex = retrieval_bundle["explore_exemplar"]
            ex_tags = set(ex.get("tags") or [])
            note_txt = str(ex.get("human_notes") or "").strip()
            note_part = f" | human_note='{note_txt[:140]}'" if note_txt else ""
            if "off-prompt-good" in ex_tags:
                retrieval_lines.append(
                    f"AESTHETIC EXEMPLAR (OFF-PROMPT GOOD, Q={ex['effective_q']:.2f}): visually strong output that diverged from its original prompt — "
                    f"borrow LoRA/style balance only, NOT prompt-to-action phrasing or subject traits | loras={ex['loras']}{note_part}"
                )
            else:
                safe_snip = _strip_subject_from_prompt_snippet(ex.get("prompt_text") or "", max_chars=160)
                retrieval_lines.append(
                    f"EXPLORE EXEMPLAR (Q={ex['effective_q']:.2f}): loras={ex['loras']} | "
                    f"craft_snippet='{safe_snip}'{note_part}"
                )
        if retrieval_bundle.get("contrastive_fix_pair"):
            fp = retrieval_bundle["contrastive_fix_pair"]
            retrieval_lines.append(
                f"LOCKED-SEED FIX PAIR (+{fp['delta_q']:.2f} Q): delta={fp['delta']}"
            )
        if retrieval_bundle.get("anti_pattern"):
            ap = retrieval_bundle["anti_pattern"]
            ap_note = str(ap.get("human_notes") or "").strip()
            ap_note_part = f" | human_note='{ap_note[:140]}'" if ap_note else ""
            retrieval_lines.append(
                f"AVOID ANTI-PATTERN (Q={ap['effective_q']:.2f}, tags={ap['tags']}): loras={ap['loras']}{ap_note_part}"
            )

        constraints_block = _format_constraints_block(brief_constraints, critic_mode=False)

        sys_prompt = (
            "You are a precision Krea 2 Turbo ComfyUI art-director. Output STRICT valid JSON ONLY.\n"
            "Follow these Krea 2 prompting rules:\n"
            f"{skill_text}\n\n"
            "Available Valid LoRAs (use exact path strings ONLY; max 3 non-slider + max 4 sliders; NEVER use A1111 <lora:> syntax):\n"
            f"{lora_menu}\n\n"
            f"Valid Resolution Presets (pick one): {preset_str}\n"
            "Rules: CFG is locked to 1.0, steps must be 8-12, sampler in ['euler','er_sde'], scheduler in ['simple','beta','beta57'].\n"
            "SUBJECT FIDELITY RULE: Obey the User Brief and LOCKED ANCHORS (i=9-10) strictly. NEVER copy subject identity, hair color, eye color, age, ethnicity, or outfit from Retrieved Historical Memory — borrow ONLY LoRA weights, lighting/camera craft, and structure.\n"
            "Do NOT output raw `i=10` or `[i=10]` tokens inside the rendered prompt sections; translate every constraint into clean visual Krea 2 prose.\n"
            "Respond with JSON matching:\n"
            '{"sections": {"subject":"...","outfit":"...","pose":"...","action":"...","scenery":"...","camera":"...","lighting":"...","expression":"...","style":"..."}, '
            '"loras": {"Krea/...safetensors": 0.8}, "width": 1536, "height": 1024, "steps": 8, "sampler": "euler", "scheduler": "simple", "rationale": "..."}'
        )

        user_text = (
            f"User Brief ({brief_domain}): {brief}\n"
            + (f"\n{constraints_block}\n\n" if constraints_block else "")
            + f"Pinned LoRAs (must include): {pinned_loras or []}\n"
            + f"Banned LoRAs (never include): {banned_loras or []}\n"
            + f"Variation direction: {variation_hint or 'Best direct realization of the brief.'}\n\n"
            + "Retrieved Historical Memory (LoRA & craft patterns ONLY — do NOT copy subject appearance):\n"
            + ("\n".join(retrieval_lines) if retrieval_lines else "None (cold start).")
        )

        if reference_image_path and Path(reference_image_path).is_file():
            content: Any = [
                {"type": "text", "text": user_text + "\nUse the attached reference image for pose/framing/vibe inspiration."},
                {"type": "image_url", "image_url": {"url": _encode_image_data_url(reference_image_path)}},
            ]
            # Image input requires the native multimodal VLM
            target_model = self.vlm_model
        else:
            content = user_text
            target_model = self.planner_model

        eff_phase = phase or str(self.call_context.get("phase") or "") or "phase_a_planner"
        parsed, llm_trace = await self._chat_json_with_trace(
            sys_prompt,
            content,
            model_override=target_model,
            temperature=0.72,
            phase=eff_phase,
            retry_on_truncation=True,
        )
        parsed, sections = _hoist_misnested_plan_fields(parsed, parsed.get("sections") or {}, llm_trace["parse_warnings"])
        prompt_text = parsed.get("prompt_text") or format_sections_to_prompt(sections)
        if not parsed.get("prompt_text") and not sections:
            llm_trace["parse_warnings"].append("empty_sections_and_prompt_text")
        return {
            "sections": sections,
            "prompt_text": prompt_text,
            "loras": parsed.get("loras") or {},
            "width": int(parsed.get("width", 1536)),
            "height": int(parsed.get("height", 1024)),
            "steps": int(parsed.get("steps", 8)),
            "sampler": str(parsed.get("sampler", "euler")),
            "scheduler": str(parsed.get("scheduler", "simple")),
            "rationale": str(parsed.get("rationale", "")),
            "_trace": {
                "phase": eff_phase,
                "skill_injection": {
                    "skill_dir": skill_info["skill_dir"],
                    "brief_domain": skill_info["brief_domain"],
                    "injected_files": skill_info["injected_files"],
                    "pipeline_usage": skill_info["pipeline_usage"],
                },
                "lora_menu_count": min(len(catalog_loras), 32),
                "retrieval_lines_count": len(retrieval_lines),
                **llm_trace,
            },
        }

    async def critique_and_mutate(
        self,
        brief: str,
        current_iter: dict[str, Any],
        preview_image_path: Path | str | None,
        catalog: dict[str, Any],
        inner_lr: float,
        seed_decision_hint: str,
        rejected_deltas: list[dict[str, Any]] | None = None,
        human_tags: list[str] | None = None,
        human_notes: str = "",
        best_preview_path: Path | str | None = None,
        keep_sections: list[str] | None = None,
        change_sections: list[str] | None = None,
        inject_loras: dict[str, float] | None = None,
        brief_constraints: dict[str, Any] | None = None,
        phase: str | None = None,
    ) -> dict[str, Any]:
        """Inspect rendered image on 7 split rubric axes (Prompt Fit vs Aesthetic) and propose bounded surgical mutation."""
        lora_menu = self._format_compact_lora_menu(catalog.get("loras") or [], max_items=24)
        tag_hints = [
            f"- {t}: {TAG_TAXONOMY[t]['fix_hint']}"
            for t in (human_tags or [])
            if t in TAG_TAXONOMY
        ]
        directive_lines: list[str] = []
        if keep_sections:
            directive_lines.append(
                f"KEEP THESE SECTIONS VERBATIM (do NOT change): {', '.join(keep_sections)}"
            )
        if change_sections:
            directive_lines.append(
                f"TARGET THESE SECTIONS FOR CREATIVE CHANGE: {', '.join(change_sections)}"
            )
        if inject_loras:
            directive_lines.append(
                f"MANDATORY HUMAN-REQUESTED LORAS (must include at requested weights): {json.dumps(inject_loras)}"
            )
        constraints_block = _format_constraints_block(brief_constraints, critic_mode=True)

        sys_prompt = (
            "You are a strict, uncensored visual critic and Krea 2 ComfyUI refinement optimizer. Output STRICT valid JSON ONLY.\n"
            "Score the rendered image honestly from 0.00 to 1.00 on 7 orthogonal axes split into two groups:\n"
            "GROUP 1 — PROMPT FIT (did the image match the brief, 9-section prompt, and locked anchors?):\n"
            "- subj: Subject identity, character likeness, age, hair color/style, body type, outfit & expression match\n"
            "- comp: Camera angle, framing, crop, and scenery/setting match\n"
            "- pose: Anatomical limb count, grounded gravity, requested body pose, no extra/missing limbs or fused joints\n"
            "- act: Core requested action/interaction rendered accurately\n"
            "GROUP 2 — AESTHETIC & CRAFT (score strictly on visual quality INDEPENDENT of prompt misses!):\n"
            "- tech: Hands/fingers/face sharpness, natural skin pores, zero LoRA burn/artifacts/plastic skin\n"
            "- style: Lighting, lens optics, color grading, realism/art-style cohesion\n"
            "- appeal: Overall aesthetic pleasingness, attractiveness, and keep-worthy beauty (score HIGH if visually pleasing even when off-prompt, score LOW if awkward/uncanny even when sharp)\n"
            "SCORING DISCIPLINE:\n"
            "- Be harsh on subject drift (wrong hair/age/character vs brief or locked anchor -> subj <= 0.45 and tag 'wrong-subject'), anatomical flaws (extra limbs, missing fingers -> <= 0.55), and wrong actions (act <= 0.50).\n"
            "- Keep Prompt Fit and Aesthetic orthogonal: do NOT drag down appeal/style just because action missed, and do NOT inflate subj/act just because the image looks pretty.\n"
            "- FULL-SECTIONS PRESERVATION: In next_mutation.sections, ALWAYS include ALL unchanged sections from Current Prompt (never drop == subject == or other sections!). Modify AT MOST 3 targeted sections when seed-locked.\n"
            "- HUMAN DIRECTIVE RULE: Always obey explicit Human Notes, LOCKED ANCHORS (i=9-10), KEEP/CHANGE section directives, and mandatory LoRA injections.\n\n"
            "Valid LoRA menu:\n"
            f"{lora_menu}\n\n"
            "Return JSON ONLY:\n"
            '{"rubric": {"subj":0.0,"comp":0.0,"pose":0.0,"act":0.0,"tech":0.0,"style":0.0,"appeal":0.0}, '
            '"critique": "2-3 concise sentences separating visual appeal from prompt/subject/action defects and stating the exact fix", '
            '"detected_tags": ["wrong-subject", "missing-fingers"], '
            '"next_mutation": {"sections": {"subject":"...","outfit":"...","pose":"...","action":"...","scenery":"...","camera":"...","lighting":"...","expression":"...","style":"..."}, "loras": {...}, "steps": 8, "sampler": "euler", "scheduler": "simple", "mutation_reason": "..."}}'
        )

        text_prompt = (
            f"Target Brief: {brief}\n"
            + (f"\n{constraints_block}\n\n" if constraints_block else "")
            + f"Current Prompt:\n{current_iter.get('prompt_text', '')}\n\n"
            + f"Current LoRAs: {json.dumps(current_iter.get('loras') or {})}\n"
            + f"Current Settings: {current_iter.get('width')}x{current_iter.get('height')}, steps={current_iter.get('steps')}, "
            + f"sampler={current_iter.get('sampler')}/{current_iter.get('scheduler')}, seed={current_iter.get('seed')}\n"
            + f"Policy Guidance: {seed_decision_hint} | Max LoRA step fraction eta_inner={inner_lr:.3f}\n"
            + f"Human Feedback Tags: {human_tags or []} | Notes: {human_notes or 'None'}\n"
            + ("Targeted Tag Fixes:\n" + "\n".join(tag_hints) + "\n" if tag_hints else "")
            + ("Explicit Steering Directives:\n" + "\n".join(directive_lines) + "\n" if directive_lines else "")
            + (
                f"DO NOT REPEAT FAILED DELTAS (rolled back previously): {json.dumps(rejected_deltas[-3:])}\n"
                if rejected_deltas
                else ""
            )
        )

        has_preview = bool(preview_image_path and Path(preview_image_path).is_file())
        if has_preview:
            content: Any = [
                {"type": "text", "text": text_prompt},
                {"type": "image_url", "image_url": {"url": _encode_image_data_url(preview_image_path)}},
            ]
            if best_preview_path and Path(best_preview_path).is_file() and str(best_preview_path) != str(preview_image_path):
                content.append({"type": "text", "text": "Second image is the best-so-far anchor frame for A/B comparison:"})
                content.append({"type": "image_url", "image_url": {"url": _encode_image_data_url(best_preview_path)}})
            target_model = self.vlm_model
        else:
            content = text_prompt
            target_model = self.planner_model

        eff_phase = phase or str(self.call_context.get("phase") or "") or "phase_c_critic"
        parsed, llm_trace = await self._chat_json_with_trace(
            sys_prompt,
            content,
            model_override=target_model,
            temperature=0.35,
            phase=eff_phase,
            retry_on_truncation=True,
        )
        raw_tags = parsed.get("detected_tags") or []
        valid_tags = [t for t in raw_tags if t in TAG_TAXONOMY]
        dropped_tags = [t for t in raw_tags if t not in TAG_TAXONOMY]
        if dropped_tags:
            llm_trace["parse_warnings"].append(f"dropped_unknown_tags:{','.join(map(str, dropped_tags))}")
        mut = parsed.get("next_mutation") or {}
        raw_mut_sec = mut.get("sections") if isinstance(mut.get("sections"), dict) else {}
        mut, raw_mut_sec = _hoist_misnested_plan_fields(mut, raw_mut_sec, llm_trace["parse_warnings"])
        # Always MERGE partial mutation sections onto current_iter sections so omitted sections (especially == subject ==) are NEVER wiped!
        base_sec = {_clean_section_key(k): str(v or "").strip() for k, v in (current_iter.get("sections") or {}).items() if _clean_section_key(k)}
        sec = dict(base_sec)
        for raw_k, raw_v in raw_mut_sec.items():
            ck = _clean_section_key(raw_k)
            if not ck:
                continue
            val_s = str(raw_v or "").strip()
            if val_s:
                sec[ck] = val_s
            elif ck == "outfit" and "nude" in str(raw_mut_sec.get("subject") or base_sec.get("subject") or "").lower():
                sec[ck] = ""
        mut_prompt = format_sections_to_prompt(sec) if sec else (mut.get("prompt_text") or current_iter.get("prompt_text", ""))
        return {
            "rubric": parsed.get("rubric") or {},
            "critique": str(parsed.get("critique") or ""),
            "detected_tags": valid_tags,
            "next_mutation": {
                "sections": sec,
                "prompt_text": mut_prompt,
                "loras": mut.get("loras") if isinstance(mut.get("loras"), dict) else (current_iter.get("loras") or {}),
                "steps": int(mut.get("steps", current_iter.get("steps", 8))),
                "sampler": str(mut.get("sampler", current_iter.get("sampler", "euler"))),
                "scheduler": str(mut.get("scheduler", current_iter.get("scheduler", "simple"))),
                "mutation_reason": str(mut.get("mutation_reason", "")),
            },
            "_trace": {
                "phase": eff_phase,
                "dropped_tags": dropped_tags,
                **llm_trace,
            },
        }

    async def propose_skill_update(
        self,
        target_rel: str,
        current_text: str,
        human_feedback: str,
        evidence_items: list[dict[str, Any]] | None = None,
        injection_budget: int = SKILL_MD_MAX_CHARS,
    ) -> dict[str, Any]:
        """Ask the local SLM to propose a targeted, non-destructive rule update for a Krea 2 skill file."""
        sys_prompt = (
            "You are a careful Krea 2 Prompting Skill maintainer. Output STRICT valid JSON ONLY.\n"
            "Your job is to distill the user's preferences/feedback into a concise, actionable prompting rule "
            "WITHOUT breaking YAML frontmatter, CFG=1.0 / 8-step ComfyUI rules, or the 9-section == section == format.\n"
            "Prefer `action: \"append_to_learned_preferences\"` so rules are safely added inside the injected prompt budget "
            f"(first {injection_budget} chars of `{target_rel}`). Only use `\"replace_exact\"` if fixing a specific existing line.\n"
            "Respond with JSON matching:\n"
            '{"action": "append_to_learned_preferences", "find_text": "", '
            '"new_rule_text": "- **Rule Title:** Concrete, observable Krea 2 rule...", '
            '"summary": "1-sentence summary of the update", "rationale": "Why this fixes the human feedback"}'
        )

        ev_lines: list[str] = []
        for it in (evidence_items or [])[:6]:
            ev_lines.append(
                f"- Iter #{it.get('id')} | Human={it.get('human_rating')}/10 | VLM={round(float(it.get('vlm_utility', 0)) * 100)}% | "
                f"Tags={it.get('tags') or []} | Notes={it.get('human_notes') or ''} | "
                f"LoRAs={it.get('loras') or {}} | Brief={str(it.get('brief') or '')[:100]}"
            )

        user_prompt = (
            f"Target Skill File: `{target_rel}` (total={len(current_text)} chars, injected_budget={injection_budget} chars)\n\n"
            f"Human Feedback / Preference to Learn:\n{human_feedback.strip()}\n\n"
            + ("Recent Rated Evidence:\n" + "\n".join(ev_lines) + "\n\n" if ev_lines else "")
            + f"Current File Excerpt (first {injection_budget} chars):\n```markdown\n{current_text[:injection_budget]}\n```"
        )

        parsed, llm_trace = await self._chat_json_with_trace(
            sys_prompt,
            user_prompt,
            model_override=self.planner_model,
            temperature=0.3,
            max_tokens=4096,
            phase="skill_learn",
            retry_on_truncation=True,
        )
        return {
            "action": str(parsed.get("action") or "append_to_learned_preferences"),
            "find_text": str(parsed.get("find_text") or ""),
            "new_rule_text": str(parsed.get("new_rule_text") or "").strip(),
            "summary": str(parsed.get("summary") or "Proposed skill preference update"),
            "rationale": str(parsed.get("rationale") or ""),
            "_trace": llm_trace,
        }
