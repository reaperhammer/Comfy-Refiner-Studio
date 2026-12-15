"""Wave-Batched & Interactive Refinement Campaign Runner + Batch Human Review Processor."""

from __future__ import annotations

import asyncio
import json
import math
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .catalog import build_merged_catalog, normalize_comfy_path
from .comfy_client import (
    ComfyUIClient,
    append_timeline_entry,
    create_campaign_run_dir,
    make_thumbnail_for_existing_png,
    promote_iteration_to_winner,
    restamp_existing_png,
    save_iteration_artifacts,
    save_iteration_trace,
)
from .config import (
    AXES,
    DEFAULT_MUTATION_GUARDRAILS,
    FORMULA_VERSION,
    RUNS_DIR,
    TAG_TAXONOMY,
    load_runtime_settings,
    normalize_rubric_weights,
    sanitize_brief_constraints,
)
from .db import RefinerDB, utc_now_iso
from .math_engine import (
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
from .vlm_client import VLMClient, format_sections_to_prompt
from .vram_orchestrator import VRAMOrchestrator
from .workflow_patcher import load_or_import_base_workflow, patch_and_validate_workflow

_AXIS_PRIORITY_SECTIONS: dict[str, tuple[str, ...]] = {
    "subj": ("subject", "outfit", "expression"),
    "comp": ("camera", "scenery"),
    "pose": ("pose", "action", "camera"),
    "act": ("action", "pose", "subject"),
    "tech": ("style", "lighting", "outfit", "subject"),
    "style": ("style", "lighting", "scenery"),
    "appeal": ("style", "lighting", "expression", "camera"),
}
_SECTION_DEFECT_AXES: dict[str, tuple[str, ...]] = {
    "subject": ("subj",),
    "outfit": ("subj",),
    "expression": ("subj", "appeal"),
    "camera": ("comp", "appeal"),
    "scenery": ("comp", "style"),
    "pose": ("pose",),
    "action": ("act",),
    "lighting": ("style", "tech"),
    "style": ("style", "tech", "appeal"),
}
_DEFAULT_SECTION_ORDER: tuple[str, ...] = (
    "action", "pose", "expression", "subject", "outfit", "camera", "lighting", "style", "scenery"
)


def compute_mutation_diff(
    parent_iter: dict[str, Any] | None,
    child_iter: dict[str, Any],
    guardrail_notes: list[str] | None = None,
) -> dict[str, Any] | None:
    """Compute a concise Parent -> Current parameter & prompt diff for Frame Inspector."""
    if not parent_iter:
        return None
    p_sec = parent_iter.get("sections") or {}
    c_sec = child_iter.get("sections") or {}
    changed_sections = [
        k for k in sorted(set(p_sec) | set(c_sec))
        if str(p_sec.get(k) or "").strip() != str(c_sec.get(k) or "").strip()
    ]
    p_loras = parent_iter.get("loras") or {}
    c_loras = child_iter.get("loras") or {}
    added = {k: round(float(v), 3) for k, v in c_loras.items() if k not in p_loras}
    removed = [k for k in p_loras if k not in c_loras]
    weight_deltas = {
        k: {
            "from": round(float(p_loras[k]), 3),
            "to": round(float(c_loras[k]), 3),
            "delta": round(float(c_loras[k]) - float(p_loras[k]), 3),
        }
        for k in c_loras
        if k in p_loras and abs(float(c_loras[k]) - float(p_loras[k])) > 1e-4
    }
    p_steps, c_steps = parent_iter.get("steps"), child_iter.get("steps")
    p_samp = f"{parent_iter.get('sampler', '')}/{parent_iter.get('scheduler', '')}"
    c_samp = f"{child_iter.get('sampler', '')}/{child_iter.get('scheduler', '')}"
    raw_trace = child_iter.get("raw_trace") or {}
    mg_trace = raw_trace.get("mutation_guardrails_applied") or {}
    reason = str(
        mg_trace.get("mutation_reason")
        or (raw_trace.get("phase_a_planner") or {}).get("plan_reason")
        or ""
    )
    notes = list(guardrail_notes if guardrail_notes is not None else (mg_trace.get("notes") or []))
    return {
        "parent_iter_id": parent_iter.get("id"),
        "seed_locked": bool(child_iter.get("seed_locked")),
        "seed_same": parent_iter.get("seed") == child_iter.get("seed"),
        "changed_sections": changed_sections,
        "prompt_changed": str(parent_iter.get("prompt_text") or "").strip() != str(child_iter.get("prompt_text") or "").strip(),
        "loras_added": added,
        "loras_removed": removed,
        "loras_weight_deltas": weight_deltas,
        "steps_change": f"{p_steps}→{c_steps}" if p_steps != c_steps else "",
        "sampler_change": f"{p_samp}→{c_samp}" if p_samp != c_samp else "",
        "mutation_reason": reason,
        "guardrail_notes": notes,
    }


def resolve_human_lora_directives(
    raw_loras: dict[str, Any] | list[str] | None,
    catalog: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Resolve user-requested LoRA paths or short names against the merged catalog."""
    if not raw_loras:
        return {}
    cat_loras = (catalog or {}).get("loras") or []
    by_exact = {str(x["lora_path"]): x for x in cat_loras if x.get("lora_path")}
    by_lower = {k.lower(): k for k in by_exact}
    by_stem = {k.split("/")[-1].rsplit(".", 1)[0].lower(): k for k in by_exact}

    items: list[tuple[str, float | None]] = []
    if isinstance(raw_loras, dict):
        for k, v in raw_loras.items():
            try:
                wf = float(v) if v is not None else None
            except (TypeError, ValueError):
                wf = None
            items.append((str(k).strip(), wf))
    elif isinstance(raw_loras, list):
        for entry in raw_loras:
            s = str(entry or "").strip()
            if not s:
                continue
            if ":" in s and not s.lower().endswith(".safetensors"):
                name_part, w_part = s.rsplit(":", 1)
                try:
                    items.append((name_part.strip(), float(w_part.strip())))
                    continue
                except ValueError:
                    pass
            items.append((s, None))

    resolved: dict[str, float] = {}
    for raw_key, w_opt in items:
        if not raw_key:
            continue
        low = raw_key.lower()
        stem = low.split("/")[-1].rsplit(".", 1)[0]
        matched: str | None = None
        if raw_key in by_exact:
            matched = raw_key
        elif low in by_lower:
            matched = by_lower[low]
        elif stem in by_stem:
            matched = by_stem[stem]
        else:
            for lp in by_exact:
                if low in lp.lower():
                    matched = lp
                    break
        target_path = matched or raw_key
        if w_opt is not None:
            w_val = round(float(w_opt), 3)
        elif matched and matched in by_exact:
            w_val = round(float(by_exact[matched].get("learned_w", by_exact[matched].get("prior_w", 0.8))), 3)
        else:
            w_val = 0.8
        resolved[target_path] = w_val
    return resolved


def enforce_mutation_guardrails(
    parent_iter: dict[str, Any],
    proposed_mutation: dict[str, Any],
    inner_lr: float,
    seed_locked: bool,
    catalog_specs: dict[str, dict[str, float]] | None = None,
    detected_tags: list[str] | None = None,
    guardrails: dict[str, bool] | None = None,
    keep_sections: list[str] | None = None,
    change_sections: list[str] | None = None,
    inject_loras: dict[str, float] | None = None,
    brief_constraints: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply hard Python guardrails to Phase C SLM next_mutation proposals."""
    cfg = {**DEFAULT_MUTATION_GUARDRAILS, **(guardrails or {})}
    specs = catalog_specs or {}
    mut = dict(proposed_mutation or {})
    notes: list[str] = []

    # 1. Lock steps / sampler / scheduler (protects Krea 2 Turbo 8-step euler/simple stability)
    if cfg.get("lock_sampler_steps", True):
        p_steps = int(parent_iter.get("steps") or 8)
        p_sampler = str(parent_iter.get("sampler") or "euler")
        p_sched = str(parent_iter.get("scheduler") or "simple")
        if int(mut.get("steps") or p_steps) != p_steps:
            notes.append(f"Locked steps={p_steps} (SLM proposed {mut.get('steps')})")
            mut["steps"] = p_steps
        if str(mut.get("sampler") or p_sampler) != p_sampler or str(mut.get("scheduler") or p_sched) != p_sched:
            notes.append(f"Locked sampler={p_sampler}/{p_sched} (SLM proposed {mut.get('sampler')}/{mut.get('scheduler')})")
            mut["sampler"] = p_sampler
            mut["scheduler"] = p_sched

    # 2. Enforce Eq 4 eta_inner LoRA weight step bounds + prevent wholesale LoRA churn when seed-locked
    if cfg.get("bound_lora_deltas", True):
        p_loras = dict(parent_iter.get("loras") or {})
        raw_c_loras = dict(mut.get("loras") or {}) if isinstance(mut.get("loras"), dict) else dict(p_loras)
        new_loras: dict[str, float] = {}

        if seed_locked and p_loras:
            # Cap removals to at most 1 and additions to at most 1 when seed is locked
            removed_keys = [k for k in p_loras if k not in raw_c_loras]
            added_keys = [k for k in raw_c_loras if k not in p_loras]
            kept_removed = set(removed_keys[:1])
            restored_keys = removed_keys[1:]
            allowed_added = set(added_keys[:1])
            blocked_added = added_keys[1:]
            if restored_keys:
                notes.append(f"Seed-locked: preserved {len(restored_keys)} parent LoRA(s) from wholesale drop")
            if blocked_added:
                notes.append(f"Seed-locked: capped new LoRA additions to 1 (deferred {len(blocked_added)})")

            for k, old_w in p_loras.items():
                if k in kept_removed:
                    continue
                if k in restored_keys:
                    new_loras[k] = round(float(old_w), 3)
                    continue
                target_w = float(raw_c_loras.get(k, old_w))
                span = float((specs.get(k) or {}).get("span", 0.8))
                max_step = max(0.05, float(inner_lr) * span)
                delta = target_w - float(old_w)
                if abs(delta) > max_step + 1e-6:
                    clamped_w = round(float(old_w) + math.copysign(max_step, delta), 3)
                    notes.append(f"Clamped {k.split('/')[-1]} {old_w:.2f}→{target_w:.2f} to {clamped_w:.2f} (η={inner_lr:.2f})")
                    new_loras[k] = clamped_w
                else:
                    new_loras[k] = round(target_w, 3)
            for k in allowed_added:
                new_loras[k] = round(float(raw_c_loras[k]), 3)
        else:
            for k, v in raw_c_loras.items():
                target_w = float(v)
                if k in p_loras:
                    old_w = float(p_loras[k])
                    span = float((specs.get(k) or {}).get("span", 0.8))
                    max_step = max(0.05, float(inner_lr) * span)
                    delta = target_w - old_w
                    if abs(delta) > max_step + 1e-6:
                        clamped_w = round(old_w + math.copysign(max_step, delta), 3)
                        notes.append(f"Clamped {k.split('/')[-1]} {old_w:.2f}→{target_w:.2f} to {clamped_w:.2f} (η={inner_lr:.2f})")
                        new_loras[k] = clamped_w
                    else:
                        new_loras[k] = round(target_w, 3)
                else:
                    new_loras[k] = round(target_w, 3)
        mut["loras"] = new_loras

    # 2b. Human-directive LoRA injections bypass locked-seed 1-swap caps & weight clamps
    if inject_loras:
        cur_loras = dict(mut.get("loras") or {})
        injected_labels: list[str] = []
        for lp, w_val in inject_loras.items():
            cur_loras[lp] = round(float(w_val), 3)
            injected_labels.append(f"{lp.split('/')[-1]}@{round(float(w_val), 2)}")
        mut["loras"] = cur_loras
        notes.append(f"Human-directed LoRA injection: {', '.join(injected_labels)}")

    # 3. Always MERGE partial mutation sections onto parent sections so omitted sections (e.g. == subject ==) are NEVER wiped!
    p_sec = {str(k).strip().strip("=").strip().lower(): str(v or "").strip() for k, v in (parent_iter.get("sections") or {}).items() if str(k).strip()}
    raw_c_sec = {str(k).strip().strip("=").strip().lower(): str(v or "").strip() for k, v in (mut.get("sections") or {}).items() if str(k).strip()}
    if p_sec and raw_c_sec:
        c_sec = dict(p_sec)
        dropped_empty: list[str] = []
        for k, v in raw_c_sec.items():
            if v:
                c_sec[k] = v
            elif k == "outfit" and "nude" in str(raw_c_sec.get("subject") or p_sec.get("subject") or "").lower():
                c_sec[k] = ""
            elif k in p_sec and p_sec[k]:
                dropped_empty.append(k)
        missing_restored = [k for k in p_sec if p_sec[k] and k not in raw_c_sec]
        if missing_restored or dropped_empty:
            notes.append(f"Preserved omitted/blank parent section(s): {', '.join(sorted(set(missing_restored + dropped_empty)))}")
        mut["sections"] = c_sec
        mut["prompt_text"] = format_sections_to_prompt(c_sec)
    else:
        c_sec = raw_c_sec or dict(p_sec)

    keep_set = {str(s).strip().lower() for s in (keep_sections or []) if str(s).strip()}
    change_set = {str(s).strip().lower() for s in (change_sections or []) if str(s).strip()}

    # 3a. High-importance brief anchors (importance >= 9) auto-protect their sections unless critic flagged a defect on that exact axis or user marked CHANGE
    clean_constraints = sanitize_brief_constraints(brief_constraints)
    flagged_axes = {
        (TAG_TAXONOMY.get(t) or {}).get("target_axis")
        for t in (detected_tags or [])
        if t in TAG_TAXONOMY and (TAG_TAXONOMY[t].get("severity") or 0) > 0
    }
    anchor_keep: set[str] = set()
    for sec_name, item in clean_constraints.items():
        if not item.get("is_auto") and int(item.get("importance", 6)) >= 9:
            if sec_name in change_set:
                continue
            sec_axes = set(_SECTION_DEFECT_AXES.get(sec_name, ()))
            if sec_axes & flagged_axes:
                continue  # Allow critic to repair a defective anchor (e.g. wrong-subject -> repair subject)
            anchor_keep.add(sec_name)
    effective_keep = keep_set | anchor_keep

    if cfg.get("surgical_prompt_when_locked", True) and seed_locked and p_sec and c_sec:
        changed = [k for k in set(p_sec) | set(c_sec) if str(p_sec.get(k) or "").strip() != str(c_sec.get(k) or "").strip()]
        cap_n = max(3, len(change_set))
        if len(changed) > cap_n:
            prio: list[str] = []
            for s_name in sorted(change_set):
                if s_name in changed and s_name not in prio:
                    prio.append(s_name)
            for t in (detected_tags or []):
                ax = (TAG_TAXONOMY.get(t) or {}).get("target_axis")
                for s_name in _AXIS_PRIORITY_SECTIONS.get(ax or "", ()):
                    if s_name in changed and s_name not in prio and s_name not in effective_keep:
                        prio.append(s_name)
            for s_name in _DEFAULT_SECTION_ORDER:
                if s_name in changed and s_name not in prio and s_name not in effective_keep:
                    prio.append(s_name)
            for s_name in sorted(changed):
                if s_name not in prio and s_name not in effective_keep:
                    prio.append(s_name)
            keep_changed = set(prio[:cap_n])
            merged_sec = dict(p_sec)
            for k in keep_changed:
                if k in c_sec:
                    merged_sec[k] = c_sec[k]
            c_sec = merged_sec
            mut["sections"] = merged_sec
            mut["prompt_text"] = format_sections_to_prompt(merged_sec)
            notes.append(
                f"Seed-locked surgical cap: kept {sorted(keep_changed)} edits, reverted {len(changed) - len(keep_changed)} other section(s)"
            )

    if effective_keep and p_sec:
        merged_keep = dict(c_sec or p_sec)
        locked_applied: list[str] = []
        for k in sorted(effective_keep):
            if k in p_sec and p_sec[k]:
                if str(merged_keep.get(k) or "").strip() != str(p_sec.get(k) or "").strip():
                    locked_applied.append(k)
                merged_keep[k] = p_sec[k]
        mut["sections"] = merged_keep
        mut["prompt_text"] = format_sections_to_prompt(merged_keep)
        if locked_applied:
            notes.append(f"Preserved KEEP / locked-anchor section(s) verbatim: {', '.join(locked_applied)}")

    return mut, notes


def analyze_campaign_trends(iterations: list[dict[str, Any]]) -> dict[str, Any]:
    """Mine Good vs Bad trends across iterations (LoRA sweet spots, burn alerts, defect tags) for Skill Learning."""
    if not iterations:
        return {
            "total_frames": 0,
            "good_count": 0,
            "bad_count": 0,
            "lora_trends": [],
            "burn_alerts": [],
            "top_defect_tags": [],
            "good_iter_ids": [],
            "bad_iter_ids": [],
            "suggested_skill_feedback": "No iterations available yet to mine trends.",
        }

    good_iters: list[dict[str, Any]] = []
    bad_iters: list[dict[str, Any]] = []
    tag_counts: dict[str, int] = {}
    lora_acc: dict[str, dict[str, Any]] = {}

    for it in iterations:
        q = float(it.get("effective_q") or it.get("vlm_utility") or 0.0)
        hr = it.get("human_rating")
        tags = list(it.get("tags") or [])
        has_defect = any((TAG_TAXONOMY.get(t) or {}).get("severity", 0) > 0 for t in tags)
        for t in tags:
            if (TAG_TAXONOMY.get(t) or {}).get("severity", 0) > 0:
                tag_counts[t] = tag_counts.get(t, 0) + 1

        is_good = (hr is not None and int(hr) >= 8 and not has_defect) or (hr is None and q >= 0.78 and not has_defect)
        is_bad = (hr is not None and int(hr) <= 5) or (hr is None and q > 0 and q < 0.60) or has_defect
        if is_good:
            good_iters.append(it)
        elif is_bad:
            bad_iters.append(it)

        loras = it.get("loras") or {}
        if isinstance(loras, dict):
            for lp, w_raw in loras.items():
                try:
                    w = float(w_raw)
                except (TypeError, ValueError):
                    continue
                rec = lora_acc.setdefault(lp, {
                    "lora_path": lp,
                    "short_name": lp.split("/")[-1],
                    "runs": 0,
                    "q_sum": 0.0,
                    "good_w": [],
                    "bad_w": [],
                    "defect_runs": 0,
                })
                rec["runs"] += 1
                rec["q_sum"] += q
                if is_good:
                    rec["good_w"].append(w)
                if is_bad:
                    rec["bad_w"].append(w)
                if has_defect:
                    rec["defect_runs"] += 1

    lora_trends: list[dict[str, Any]] = []
    burn_alerts: list[dict[str, Any]] = []
    for rec in lora_acc.values():
        avg_q = round(rec["q_sum"] / max(1, rec["runs"]), 3)
        avg_w_good = round(sum(rec["good_w"]) / len(rec["good_w"]), 2) if rec["good_w"] else None
        avg_w_bad = round(sum(rec["bad_w"]) / len(rec["bad_w"]), 2) if rec["bad_w"] else None
        defect_rate = round(rec["defect_runs"] / max(1, rec["runs"]), 2)
        burn = bool(avg_w_good is not None and avg_w_bad is not None and avg_w_bad >= avg_w_good + 0.10)
        entry = {
            "lora_path": rec["lora_path"],
            "short_name": rec["short_name"],
            "runs": rec["runs"],
            "avg_q": avg_q,
            "good_runs": len(rec["good_w"]),
            "bad_runs": len(rec["bad_w"]),
            "avg_w_good": avg_w_good,
            "avg_w_bad": avg_w_bad,
            "defect_rate": defect_rate,
            "burn_alert": burn,
        }
        lora_trends.append(entry)
        if burn or (defect_rate >= 0.5 and rec["runs"] >= 2):
            burn_alerts.append(entry)

    lora_trends.sort(key=lambda x: (-x["avg_q"], -x["runs"]))
    top_defects = [{"tag": k, "count": v} for k, v in sorted(tag_counts.items(), key=lambda kv: -kv[1])[:6]]

    lines: list[str] = [
        f"Trend summary from {len(iterations)} frames ({len(good_iters)} strong, {len(bad_iters)} weak/defective):"
    ]
    if burn_alerts:
        for b in burn_alerts[:4]:
            if b["avg_w_good"] is not None and b["avg_w_bad"] is not None:
                lines.append(
                    f"- Burn/overcook trend: {b['short_name']} performed well around {b['avg_w_good']:.2f} "
                    f"but degraded/defected at {b['avg_w_bad']:.2f}+."
                )
            else:
                lines.append(f"- High defect rate ({int(b['defect_rate'] * 100)}%) when using {b['short_name']}.")
    top_good_loras = [x for x in lora_trends if x["good_runs"] >= 1 and not x["burn_alert"]][:3]
    if top_good_loras:
        lines.append(
            "- Strong LoRAs: "
            + ", ".join(
                f"{x['short_name']} (avg Q={int(x['avg_q'] * 100)}%"
                + (f", sweet spot ~{x['avg_w_good']:.2f}" if x["avg_w_good"] is not None else "")
                + ")"
                for x in top_good_loras
            )
            + "."
        )
    if top_defects:
        lines.append(
            "- Most frequent defects to prevent in prompts: "
            + ", ".join(f"{d['tag']} ({d['count']}x)" for d in top_defects[:4])
            + "."
        )

    good_ids = [int(x["id"]) for x in sorted(good_iters, key=lambda r: float(r.get("effective_q") or 0), reverse=True)[:4]]
    bad_ids = [int(x["id"]) for x in sorted(bad_iters, key=lambda r: float(r.get("effective_q") or 0))[:4]]
    return {
        "total_frames": len(iterations),
        "good_count": len(good_iters),
        "bad_count": len(bad_iters),
        "lora_trends": lora_trends[:20],
        "burn_alerts": burn_alerts[:8],
        "top_defect_tags": top_defects,
        "good_iter_ids": good_ids,
        "bad_iter_ids": bad_ids,
        "suggested_skill_feedback": "\n".join(lines),
    }


def format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "--"
    sec = max(0, int(round(seconds)))
    if sec <= 5:
        return "< 5s"
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"~{h}h {m:02d}m"
    if m > 0:
        return f"~{m}m {s:02d}s"
    return f"~{s}s"


class EventBus:
    """In-memory Server-Sent Events pub/sub for live UI progress streaming."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"type": event_type, "ts": utc_now_iso(), **payload}
        for q in list(self._subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass


class CampaignManager:
    """Coordinates Wave-Batched VRAM ping-pong runs, live steering, and batch human review evolution."""

    def __init__(
        self,
        db: RefinerDB,
        bus: EventBus | None = None,
        vram: VRAMOrchestrator | None = None,
        runs_dir: Path | str | None = None,
    ) -> None:
        self.db = db
        self.bus = bus or EventBus()
        self.vram = vram or VRAMOrchestrator()
        self.runs_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
        self.settings = load_runtime_settings()
        self._tasks: dict[int, asyncio.Task[Any]] = {}
        self._paused: set[int] = set()
        self._cancelled: set[int] = set()
        self._nudges: dict[int, list[str]] = {}
        self._live_state: dict[int, dict[str, Any]] = {}
        self._activity_log: dict[int, list[dict[str, Any]]] = {}
        self._live_traces: dict[int, list[dict[str, Any]]] = {}
        self._phase_timings: dict[int, dict[str, list[float]]] = {}

    def _append_activity(self, campaign_id: int, message: str, phase: str = "", level: str = "info") -> dict[str, Any]:
        entry = {
            "ts": utc_now_iso(),
            "campaign_id": campaign_id,
            "phase": phase,
            "level": level,
            "message": message,
        }
        buf = self._activity_log.setdefault(campaign_id, [])
        buf.append(entry)
        if len(buf) > 100:
            del buf[: len(buf) - 100]
        return entry

    async def _log_activity(self, campaign_id: int, message: str, phase: str = "", level: str = "info") -> None:
        entry = self._append_activity(campaign_id, message, phase=phase, level=level)
        await self.bus.publish("activity_log", entry)

    def _avg_phase_sec(self, campaign_id: int, key: str, fallback: float) -> float:
        vals = (self._phase_timings.get(campaign_id) or {}).get(key) or []
        if not vals:
            return fallback
        return sum(vals[-12:]) / len(vals[-12:])

    def _compute_live_snapshot(self, state: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        cid = int(state["campaign_id"])
        snap = dict(state)
        started_ts = float(snap.get("started_at_ts") or now)
        step_ts = float(snap.get("step_started_at_ts") or now)
        snap["elapsed_seconds"] = round(max(0.0, now - started_ts), 1)
        snap["step_elapsed_seconds"] = round(max(0.0, now - step_ts), 1)

        avg_a = self._avg_phase_sec(cid, "phase_a", 35.0)
        avg_b = self._avg_phase_sec(cid, "phase_b", 12.0)
        avg_c = self._avg_phase_sec(cid, "phase_c", 22.0)
        snap["avg_phase_a_sec"] = round(avg_a, 1)
        snap["avg_phase_b_sec"] = round(avg_b, 1)
        snap["avg_phase_c_sec"] = round(avg_c, 1)

        wave_target = max(1, int(snap.get("wave_target_count") or snap.get("wave_size") or 1))
        wave_planned = int(snap.get("wave_planned") or 0)
        wave_rendered = int(snap.get("wave_rendered") or 0)
        wave_critiqued = int(snap.get("wave_critiqued") or 0)
        target_images = max(1, int(snap.get("target_images") or 1))
        rendered_total = int(snap.get("rendered_total") or 0)
        wave_size = max(1, int(snap.get("wave_size") or 1))

        rem_a = max(0, wave_target - wave_planned)
        rem_b = max(0, wave_target - wave_rendered)
        rem_c = max(0, wave_target - wave_critiqued)
        future_imgs = max(0, target_images - rendered_total - rem_b)
        rem_future_waves = math.ceil(future_imgs / wave_size) if future_imgs > 0 else 0

        eta = (
            rem_a * avg_a
            + rem_b * avg_b
            + rem_c * avg_c
            + future_imgs * (avg_a + avg_b + avg_c)
            + rem_future_waves * 6.0
        )
        # Subtract elapsed time on the currently executing sub-step
        phase = str(snap.get("phase") or "")
        cur_cap = avg_a if "phase_a" in phase else avg_b if "phase_b" in phase else avg_c if "phase_c" in phase else 8.0
        eta = max(0.0, eta - min(cur_cap * 0.9, snap["step_elapsed_seconds"]))
        snap["eta_seconds"] = round(eta, 1)
        snap["eta_human"] = format_eta(eta)

        # Progress across 3 phases per target image (plan, render, critique)
        completed_units = (
            max(0, rendered_total - wave_rendered) * 3
            + wave_planned
            + wave_rendered
            + wave_critiqued
        )
        total_units = max(1, target_images * 3)
        snap["overall_progress_pct"] = round(min(99.0, max(1.0, (completed_units / total_units) * 100.0)), 1)
        return snap

    async def _set_live_state(self, campaign_id: int, reset_step_timer: bool = False, **updates: Any) -> dict[str, Any]:
        st = self._live_state.setdefault(campaign_id, {"campaign_id": campaign_id, "started_at_ts": time.time(), "step_started_at_ts": time.time()})
        st.update(updates)
        if reset_step_timer:
            st["step_started_at_ts"] = time.time()
        snap = self._compute_live_snapshot(st)
        await self.bus.publish("live_status", snap)
        return snap

    def get_live_status(self, campaign_id: int | None = None) -> dict[str, Any]:
        live_campaigns: dict[str, Any] = {}
        active_ids: list[int] = []
        for cid, task in list(self._tasks.items()):
            if not task.done():
                active_ids.append(cid)
                st = self._live_state.get(cid)
                if st:
                    live_campaigns[str(cid)] = self._compute_live_snapshot(st)
        target_cid = campaign_id if campaign_id is not None else (active_ids[0] if active_ids else None)
        logs = list(self._activity_log.get(target_cid, []))[-60:] if target_cid is not None else []
        job_summary = None
        if target_cid is not None:
            try:
                job_summary = self.get_campaign_jobs_with_eta(target_cid).get("summary")
            except Exception:
                job_summary = None
        return {
            "active_campaign_ids": active_ids,
            "campaigns": live_campaigns,
            "activity_log": logs,
            "job_summary": job_summary,
            "gpu": self.vram.get_gpu_stats(),
            "llama": self.vram.check_llama_health(),
            "comfy": self.vram.check_comfy_health(),
        }

    def make_llm_call_logger(self, campaign_id: int | None = None, run_dir: Path | None = None) -> Callable[[dict[str, Any]], int | None]:
        """Return a failure-safe logger persisting every llama.cpp wire request/response to SQLite + llm_calls.jsonl."""
        def _log_call(rec: dict[str, Any]) -> int | None:
            payload = dict(rec)
            if payload.get("campaign_id") is None and campaign_id is not None:
                payload["campaign_id"] = campaign_id
            call_id = self.db.insert_llm_call(payload)
            if run_dir is not None:
                try:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    jsonl_path = run_dir / "llm_calls.jsonl"
                    with jsonl_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps({"id": call_id, "created_at": utc_now_iso(), **payload}, ensure_ascii=False) + "\n")
                except Exception:
                    pass
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(
                    self.bus.publish(
                        "llm_call_recorded",
                        {
                            "call_id": call_id,
                            "campaign_id": payload.get("campaign_id"),
                            "phase": payload.get("phase"),
                            "model": payload.get("model"),
                            "status": payload.get("status"),
                            "elapsed_sec": payload.get("elapsed_sec"),
                            "error_text": payload.get("error_text") or "",
                        },
                    )
                )
            except RuntimeError:
                pass
            return call_id

        return _log_call

    def _est_sec_for_job_phase(self, campaign_id: int, phase: str) -> float:
        if phase == "phase_a_load":
            return 8.0
        if phase == "phase_a_plan":
            return self._avg_phase_sec(campaign_id, "phase_a", 35.0)
        if phase == "vram_swap":
            return 3.0
        if phase == "phase_b_render":
            return self._avg_phase_sec(campaign_id, "phase_b", 12.0)
        if phase == "phase_c_load":
            return 8.0
        if phase == "phase_c_score":
            return self._avg_phase_sec(campaign_id, "phase_c", 22.0)
        return 10.0

    def get_campaign_jobs_with_eta(self, campaign_id: int) -> dict[str, Any]:
        """Build ordered per-job queue, pipeline stage stepper, and rolling per-job / cumulative ETA."""
        camp = self.db.get_campaign(campaign_id)
        rows = self.db.list_campaign_jobs(campaign_id, limit=500)
        now_dt = datetime.now(timezone.utc)
        avg_a = self._avg_phase_sec(campaign_id, "phase_a", 35.0)
        avg_b = self._avg_phase_sec(campaign_id, "phase_b", 12.0)
        avg_c = self._avg_phase_sec(campaign_id, "phase_c", 22.0)

        enriched: list[dict[str, Any]] = []
        cum_eta = 0.0
        counts = {"total": len(rows), "done": 0, "running": 0, "queued": 0, "failed": 0, "cancelled": 0, "skipped": 0}

        for r in rows:
            st = str(r.get("status") or "queued")
            counts[st] = counts.get(st, 0) + 1
            est = float(r.get("est_duration_sec") or self._est_sec_for_job_phase(campaign_id, str(r.get("phase") or "")))
            if st in ("phase_a_plan", "phase_b_render", "phase_c_score"):
                est = self._est_sec_for_job_phase(campaign_id, str(r.get("phase") or ""))
            elapsed_sec: float | None = None
            if r.get("duration_sec") is not None:
                elapsed_sec = float(r["duration_sec"])
            elif st == "running" and r.get("started_at"):
                try:
                    sdt = datetime.strptime(str(r["started_at"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                    elapsed_sec = round(max(0.0, (now_dt - sdt).total_seconds()), 1)
                except Exception:
                    elapsed_sec = 0.0

            if st in ("done", "failed", "cancelled", "skipped"):
                rem = 0.0
            elif st == "running":
                rem = max(0.0, est - min(est * 0.9, float(elapsed_sec or 0.0)))
            else:
                rem = est
            cum_eta += rem

            item = dict(r)
            item["est_duration_sec"] = round(est, 1)
            item["elapsed_sec"] = elapsed_sec
            item["job_eta_sec"] = round(rem, 1)
            item["job_eta_human"] = "done" if st == "done" else ("--" if st in ("failed", "cancelled", "skipped") else format_eta(rem))
            item["cumulative_eta_sec"] = round(cum_eta, 1)
            item["cumulative_eta_human"] = format_eta(cum_eta) if st in ("running", "queued") else ("done" if st == "done" else "--")
            enriched.append(item)

        # Future waves beyond currently planned wave
        future_imgs = 0
        if camp and camp.get("status") in ("running", "paused", "queued"):
            target_imgs = int(camp.get("target_images") or 0)
            render_jobs = sum(1 for r in rows if r.get("phase") == "phase_b_render")
            future_imgs = max(0, target_imgs - render_jobs)
        wave_size = max(1, int((camp or {}).get("wave_size") or 1))
        future_waves = math.ceil(future_imgs / wave_size) if future_imgs > 0 else 0
        future_eta = future_imgs * (avg_a + avg_b + avg_c) + future_waves * 22.0
        total_eta = cum_eta + future_eta

        # Stage stepper for latest wave
        latest_wave = max((int(r.get("wave_index") or 1) for r in rows), default=1)
        w_rows = [r for r in enriched if int(r.get("wave_index") or 1) == latest_wave]
        stages_def = [
            ("phase_a", "Phase A · Plan", ("phase_a_load", "phase_a_plan")),
            ("swap_ab", "VRAM Swap", ("vram_swap",)),
            ("phase_b", "Phase B · Render", ("phase_b_render",)),
            ("phase_c", "Phase C · Critic", ("phase_c_load", "phase_c_score")),
        ]
        stage_stepper: list[dict[str, Any]] = []
        for s_key, s_label, phases in stages_def:
            sub = [r for r in w_rows if r.get("phase") in phases]
            if s_key == "swap_ab":
                sub = [r for r in w_rows if r.get("phase") == "vram_swap"]
            if not sub:
                st_state = "queued"
                cnt_lbl = "0/0"
            else:
                done_n = sum(1 for r in sub if r["status"] == "done")
                run_n = sum(1 for r in sub if r["status"] == "running")
                fail_n = sum(1 for r in sub if r["status"] == "failed")
                canc_n = sum(1 for r in sub if r["status"] == "cancelled")
                if fail_n > 0:
                    st_state = "failed"
                elif run_n > 0:
                    st_state = "running"
                elif done_n == len(sub):
                    st_state = "done"
                elif canc_n > 0 and done_n < len(sub):
                    st_state = "cancelled"
                else:
                    st_state = "queued"
                cnt_lbl = f"{done_n}/{len(sub)}"
            stage_stepper.append({"key": s_key, "label": s_label, "status": st_state, "count_label": cnt_lbl, "wave_index": latest_wave})

        finished_n = counts["done"] + counts["failed"] + counts["cancelled"] + counts["skipped"]
        pct = round((finished_n / max(1, counts["total"])) * 100.0, 1) if counts["total"] else 0.0
        counts["pct_complete"] = pct
        return {
            "campaign_id": campaign_id,
            "latest_wave": latest_wave,
            "summary": {
                **counts,
                "total_eta_sec": round(total_eta, 1),
                "total_eta_human": format_eta(total_eta) if (counts["running"] or counts["queued"] or future_imgs) else "0s",
                "future_images_unscheduled": future_imgs,
            },
            "stage_stepper": stage_stepper,
            "jobs": enriched,
        }

    def get_live_traces(self, campaign_id: int) -> list[dict[str, Any]]:
        return list(self._live_traces.get(campaign_id, []))

    def _upsert_live_trace(self, campaign_id: int, trace_key: str, entry: dict[str, Any]) -> None:
        buf = self._live_traces.setdefault(campaign_id, [])
        for idx, existing in enumerate(buf):
            if existing.get("trace_key") == trace_key:
                buf[idx] = entry
                return
        buf.append(entry)
        if len(buf) > 40:
            del buf[: len(buf) - 40]

    def get_catalog_specs_map(self, catalog: dict[str, Any]) -> dict[str, dict[str, float]]:
        return {
            item["lora_path"]: {
                "prior_w": float(item["prior_w"]),
                "w_min": float(item["w_min"]),
                "w_max": float(item["w_max"]),
                "span": float(item["span"]),
            }
            for item in (catalog.get("loras") or [])
        }

    def recompute_materialized_lora_stats(self, checkpoint: str, catalog: dict[str, Any] | None = None) -> dict[str, Any]:
        """Recompute Eq 6 lora_posteriors and Eq 7 lora_pair_stats in SQLite."""
        hp = self.db.get_hyperparams()
        cat = catalog or build_merged_catalog(probe_comfy=False)
        all_iters = self.db.list_iterations(limit=5000)
        ckpt_iters = [r for r in all_iters if not checkpoint or r.get("checkpoint") == checkpoint]
        specs = self.get_catalog_specs_map(cat)

        posteriors = compute_lora_posteriors(
            ckpt_iters,
            specs,
            kappa=hp["lora_prior_kappa"],
            q_base=hp["lora_q_base"],
            burn_min_n=int(hp["lora_burn_min_n"]),
        )
        active_cal = self.db.get_active_calibration() or {}
        sigma_u = float(active_cal.get("vlm_noise_sigma", 0.025))

        ucb_rows, pair_rows = compute_ucb_and_synergy_matrix(
            ckpt_iters,
            cat.get("loras") or [],
            checkpoint=checkpoint,
            brief_domain="all",
            a_ucb=hp["ucb_prior_a"],
            b_ucb=hp["ucb_prior_b"],
            c_ucb=hp["ucb_c"],
            rho=hp["ucb_rho"],
            m_pair=hp["clash_pair_shrink_m"],
            clash_min_runs=int(hp["clash_min_runs"]),
            clash_thresh=hp["clash_thresh"],
            synergy_thresh=hp["synergy_thresh"],
            clash_z_thresh=hp["clash_z_thresh"],
            sigma_u=sigma_u,
        )
        ucb_by_path = {u["lora_path"]: u for u in ucb_rows}

        db_post_rows: list[dict[str, Any]] = []
        for lp, post in posteriors.items():
            u = ucb_by_path.get(lp) or {}
            db_post_rows.append({
                "lora_path": lp,
                "prior_w": post.prior_w,
                "w_min": post.w_min,
                "w_max": post.w_max,
                "span": post.span,
                "learned_w": post.learned_w,
                "spread_s2": post.spread_s2,
                "c_total": post.c_total,
                "k_conf": post.k_conf,
                "k_outer": post.k_outer,
                "burn_peak_w": post.burn_peak_w,
                "sample_count": post.sample_count,
                "ucb_score": u.get("ucb_score", 0.5),
                "defect_rate": u.get("defect_rate", 0.2),
            })

        target_ckpt = checkpoint or "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"
        self.db.replace_lora_posteriors(target_ckpt, db_post_rows)
        self.db.replace_lora_pair_stats(target_ckpt, pair_rows)
        return {"posteriors_count": len(db_post_rows), "pairs_count": len(pair_rows)}

    def submit_review_batch(self, reviews: list[dict[str, Any]]) -> dict[str, Any]:
        """Batch human 1..10 rating + 9-tag submission (Eq 2 prequential L_eval -> Eq 3 QP/Youden -> Eq 6 & 7)."""
        hp = self.db.get_hyperparams()
        prior_cal = self.db.get_active_calibration() or {}
        prior_cal_model = prior_cal.get("cal_model") or {"kind": "identity"}
        sigma_u = float(prior_cal.get("vlm_noise_sigma", 0.025))

        # 1. Evaluate prequential (out-of-sample BEFORE refit!) alignment on newly rated items
        prequential_records: list[dict[str, Any]] = []
        human_scores_norm: list[float] = []
        checkpoints_seen: set[str] = set()

        for rev in reviews:
            it = self.db.get_iteration(int(rev["iter_id"]))
            if not it:
                continue
            h_rating = rev.get("human_rating")
            if h_rating is not None:
                h_rating = max(1, min(10, int(h_rating)))
                human_scores_norm.append((h_rating - 1.0) / 9.0)
            h_adherence = rev.get("human_adherence")
            if h_adherence is not None:
                h_adherence = max(0, min(2, int(h_adherence)))
            tags = [t for t in (rev.get("tags") or []) if t in TAG_TAXONOMY]
            eff = compute_effective_utility(
                u_vlm=float(it.get("vlm_utility", 0.0)),
                human_rating=h_rating,
                human_adherence=h_adherence,
                tags=tags,
                cal_model=prior_cal_model,
                lambda_h=hp["human_fusion_weight"],
                phi_defect=hp["defect_penalty_unit"],
                phi_cap=hp["defect_penalty_cap"],
            )
            preq = dict(it)
            preq["human_rating"] = h_rating
            preq["human_adherence"] = h_adherence
            preq["tags"] = tags
            preq["effective_q"] = eff.effective_q
            prequential_records.append(preq)
            if it.get("checkpoint"):
                checkpoints_seen.add(it["checkpoint"])

        align = compute_critic_eval_loss(prequential_records, cal_model=prior_cal_model)

        batch_id = self.db.insert_review_batch({
            "rated_count": len(prequential_records),
            "mean_human_score": round(float(np.mean(human_scores_norm)), 4) if human_scores_norm else None,
            "eval_loss_mse_oof": align.eval_loss_mse,
            "spearman_rho": align.spearman_rho,
            "kendall_tau": align.kendall_tau,
            "post_fusion_mae": align.post_fusion_mae,
        })

        # 2. Persist updated human ratings, tags, notes, and fused Q on each iteration + re-stamp PNG
        now = utc_now_iso()
        for rev in reviews:
            iter_id = int(rev["iter_id"])
            it = self.db.get_iteration(iter_id)
            if not it:
                continue
            h_rating = rev.get("human_rating")
            if h_rating is not None:
                h_rating = max(1, min(10, int(h_rating)))
            h_adherence = rev.get("human_adherence")
            if h_adherence is not None:
                h_adherence = max(0, min(2, int(h_adherence)))
            tags = [t for t in (rev.get("tags") or []) if t in TAG_TAXONOMY]
            notes = str(rev.get("human_notes") or "").strip()
            eff = compute_effective_utility(
                u_vlm=float(it.get("vlm_utility", 0.0)),
                human_rating=h_rating,
                human_adherence=h_adherence,
                tags=tags,
                cal_model=prior_cal_model,
                lambda_h=hp["human_fusion_weight"],
                phi_defect=hp["defect_penalty_unit"],
                phi_cap=hp["defect_penalty_cap"],
            )
            self.db.update_iteration(
                iter_id,
                human_rating=h_rating,
                human_adherence=h_adherence,
                tags=tags,
                human_notes=notes,
                reviewed_at=now,
                needs_audit=0,
                q_raw=eff.q_raw,
                effective_q=eff.effective_q,
                review_batch_id=batch_id,
            )
            # Re-stamp embedded PNG provenance & auto-promote 9-10 clean winners
            img_p = Path(str(it.get("image_path") or ""))
            if img_p.is_file():
                restamp_existing_png(
                    img_p,
                    {
                        "human_rating": h_rating,
                        "human_adherence": h_adherence,
                        "tags": tags,
                        "human_notes": notes,
                        "effective_q": eff.effective_q,
                        "review_batch_id": batch_id,
                    },
                )
            if h_rating is not None and h_rating >= 9 and not any(TAG_TAXONOMY[t]["severity"] > 0 for t in tags):
                updated_it = self.db.get_iteration(iter_id)
                if updated_it:
                    win_path = promote_iteration_to_winner(updated_it)
                    if win_path:
                        self.db.update_iteration(iter_id, winner_path=str(win_path))

        # 3. Refit Eq 3 Calibration Snapshot across all human-rated history
        all_rated = self.db.list_iterations(only_reviewed=True, limit=5000)
        a0_vec = normalize_rubric_weights(hp)
        calib = recommend_calibrated_hyperparams(
            all_rated,
            a0=a0_vec,
            nu=hp["ridge_nu"],
            lambda_cal=hp["cal_reg_lambda"],
            taus=(hp["veto_tau_subj"], hp["veto_tau_pose"], hp["veto_tau_act"], hp["veto_tau_tech"]),
            gamma=hp["veto_gamma"],
            beta_veto=hp["veto_softmin_beta"],
            default_tau_stop=hp["stop_threshold"],
            w_sens=hp["youden_w_sens"],
            w_spec=hp["youden_w_spec"],
            calib_min_full=int(hp["calib_min_full"]),
            calib_min_preview=int(hp["calib_min_preview"]),
            calib_min_lineages=int(hp["calib_min_lineages"]),
            calib_ci_max=hp["calib_ci_max"],
        )

        snap_id = self.db.insert_calibration_snapshot(
            {
                "review_batch_id": batch_id,
                "formula_version": FORMULA_VERSION,
                "vlm_noise_sigma": sigma_u,
                "n_human": calib.n_human,
                "n_pos": calib.n_pos,
                "n_neg": calib.n_neg,
                "n_lineages": calib.n_lineages,
                "a_hat": calib.a_hat,
                "b0": calib.b0,
                "b1": calib.b1,
                "cal_model": calib.cal_model,
                "tau_stop_hat": calib.tau_stop_hat,
                "youden_j_w": calib.youden_j_w,
                "cv_mse_hat": calib.cv_mse_hat,
                "cv_mse_default": calib.cv_mse_default,
                "ci_max_halfwidth": calib.ci_max_halfwidth,
                "ci_bounds": calib.ci_bounds,
                "status": calib.status,
            },
            activate=True,
        )
        with self.db.connect() as conn:
            conn.execute("UPDATE review_batches SET calibration_snapshot_id = ? WHERE id = ?", (snap_id, batch_id))

        # 4. Recompute Eq 6 & Eq 7 materialized LoRA tables
        stats_summary = {}
        for ckpt in (checkpoints_seen or {"Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors"}):
            stats_summary[ckpt] = self.recompute_materialized_lora_stats(ckpt)

        # 5. Identify Round R+1 candidate sets for preview
        repair_parents = []
        winner_exemplars = []
        for rev in reviews:
            it = self.db.get_iteration(int(rev["iter_id"]))
            if not it:
                continue
            h = it.get("human_rating")
            tags = set(it.get("tags") or [])
            has_defect = any(TAG_TAXONOMY[t]["severity"] > 0 for t in tags if t in TAG_TAXONOMY)
            if "keep-seed-refine" in tags or (h is not None and 7 <= h <= 9 and (has_defect or h <= 8)):
                repair_parents.append(it["id"])
            elif h is not None and h >= 9 and not has_defect:
                winner_exemplars.append(it["id"])

        return {
            "review_batch_id": batch_id,
            "calibration_snapshot_id": snap_id,
            "alignment_metrics": align.to_dict(),
            "calibration": calib.to_dict(),
            "lora_stats": stats_summary,
            "next_round_candidates": {
                "locked_seed_repair_ids": repair_parents,
                "clean_winner_ids": winner_exemplars,
            },
        }

    def build_next_round_plan(
        self,
        parent_iter_ids: list[int],
        variants_per_parent: int = 2,
        fresh_explore_count: int = 4,
    ) -> dict[str, Any]:
        """Build Round R+1 seed queue from reviewed parents (locked-seed surgical repairs + fresh explorations)."""
        parents = [self.db.get_iteration(i) for i in parent_iter_ids]
        parents = [p for p in parents if p is not None]
        if not parents:
            return {"tasks": [], "brief_domain": "general", "checkpoint": ""}

        hp = self.db.get_hyperparams()
        tasks: list[dict[str, Any]] = []
        for p in parents:
            tags = p.get("tags") or []
            lr = compute_inner_lr(
                q_best=float(p.get("effective_q", 0.75)),
                k_fail=0,
                tau_lock_pose=hp["seed_lock_pose"],
                eta_max=hp["inner_lr_max"],
                z_min=hp["inner_lr_floor"],
                power=hp["inner_lr_power"],
                gamma_tr=hp["rollback_shrink"],
            )
            for v_idx in range(max(1, variants_per_parent)):
                tasks.append({
                    "kind": "locked_seed_repair",
                    "parent_iter_id": p["id"],
                    "lineage_id": f"{p['lineage_id']}_r{v_idx + 1}",
                    "brief": p["brief"],
                    "brief_domain": p.get("brief_domain", "general"),
                    "seed": int(p["seed"]),
                    "seed_locked": True,
                    "lock_reason": "explicit_override" if "keep-seed-refine" in tags else "human_preference_band",
                    "inner_lr": lr,
                    "human_tags": tags,
                    "human_notes": p.get("human_notes", ""),
                })

        # Add fresh exploratory seeds seeded from top reviewed brief
        anchor_brief = parents[0]["brief"]
        anchor_domain = parents[0].get("brief_domain", "general")
        for e_idx in range(max(0, fresh_explore_count)):
            tasks.append({
                "kind": "fresh_explore",
                "parent_iter_id": None,
                "lineage_id": f"exp_r{e_idx + 1}_{random.randint(100, 999)}",
                "brief": anchor_brief,
                "brief_domain": anchor_domain,
                "seed": random.randint(1, 2**50 - 1),
                "seed_locked": False,
                "lock_reason": "initial",
                "inner_lr": hp["inner_lr_max"],
                "human_tags": [],
                "human_notes": "",
            })

        return {
            "tasks": tasks,
            "brief_domain": anchor_domain,
            "checkpoint": parents[0].get("checkpoint", ""),
        }

    def get_active_campaign_ids(self) -> list[int]:
        return [cid for cid, t in self._tasks.items() if t is not None and not t.done()]

    def start_campaign_background(
        self,
        campaign_id: int,
        round_tasks: list[dict[str, Any]] | None = None,
        *,
        start_wave_index: int = 1,
        run_wave_count: int | None = None,
        initial_rendered_total: int = 0,
        skip_critic_override: bool | None = None,
    ) -> None:
        existing = self._tasks.get(campaign_id)
        if existing is not None and not existing.done():
            return
        other = [cid for cid in self.get_active_campaign_ids() if cid != campaign_id]
        if other:
            raise RuntimeError(f"Campaign #{other[0]} is already running. Stop it before starting Campaign #{campaign_id}.")
        self._cancelled.discard(campaign_id)
        self._paused.discard(campaign_id)
        task = asyncio.create_task(
            self._run_campaign(
                campaign_id,
                round_tasks=round_tasks,
                start_wave_index=start_wave_index,
                run_wave_count=run_wave_count,
                initial_rendered_total=initial_rendered_total,
                skip_critic_override=skip_critic_override,
            )
        )
        self._tasks[campaign_id] = task

    def pause_campaign(self, campaign_id: int) -> dict[str, Any]:
        task = self._tasks.get(campaign_id)
        if task is None or task.done():
            raise RuntimeError(f"Campaign #{campaign_id} is not currently running live.")
        self._paused.add(campaign_id)
        self.db.update_campaign(campaign_id, status="paused", status_detail="Paused by user")
        return {"status": "paused", "campaign_id": campaign_id, "action": "paused"}

    def _build_resume_tasks(self, camp: dict[str, Any], existing_iters: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """Reconstruct active lineage tasks from persisted SQLite iterations to resume a stopped/failed campaign."""
        if not existing_iters:
            return None
        hp = self.db.get_hyperparams()
        wave_size = max(1, int(camp.get("wave_size") or 1))
        briefs = camp.get("briefs") or ["A photorealistic studio portrait."]

        # Group by lineage_id and keep the latest iteration per lineage (list_iterations is newest-first by id)
        latest_by_lin: dict[str, dict[str, Any]] = {}
        for it in existing_iters:
            lid = str(it.get("lineage_id") or "")
            if not lid:
                continue
            prev = latest_by_lin.get(lid)
            if prev is None or (int(it.get("iter_index") or 0), int(it.get("id") or 0)) > (
                int(prev.get("iter_index") or 0),
                int(prev.get("id") or 0),
            ):
                latest_by_lin[lid] = it

        # Prefer lineages that have not already stopped as winners, ordered by most recent activity
        ordered_lins = sorted(
            latest_by_lin.values(),
            key=lambda it: (
                0 if ((it.get("raw_trace") or {}).get("policy_decision") or {}).get("action") not in ("stop_winner", "stop_budget_or_patience") else 1,
                -int(it.get("id") or 0),
            ),
        )
        chosen = ordered_lins[:wave_size]
        tasks: list[dict[str, Any]] = []
        for it in chosen:
            policy = (it.get("raw_trace") or {}).get("policy_decision") or {}
            seed_locked = bool(policy.get("seed_locked_next", it.get("seed_locked")))
            tasks.append({
                "kind": "resume_lineage",
                "parent_iter_id": int(it["id"]),
                "lineage_id": str(it["lineage_id"]),
                "iter_index": int(it.get("iter_index") or 1) + 1,
                "brief": it.get("brief") or briefs[0],
                "brief_domain": it.get("brief_domain") or camp.get("brief_domain", "general"),
                "seed": int(it.get("seed") or random.randint(1, 2**50 - 1)),
                "seed_locked": seed_locked,
                "lock_reason": str(policy.get("lock_reason") or "resumed_from_checkpoint"),
                "inner_lr": float(policy.get("inner_lr") or it.get("inner_lr") or hp["inner_lr_max"]),
                "human_tags": list(it.get("tags") or []),
                "human_notes": str(it.get("human_notes") or ""),
            })

        # Pad any remaining wave slots with fresh lineages if fewer than wave_size lineages rendered so far
        cid = int(camp["id"])
        pad_idx = len(tasks)
        while len(tasks) < wave_size:
            br = briefs[pad_idx % len(briefs)]
            tasks.append({
                "kind": "resume_fresh",
                "parent_iter_id": None,
                "lineage_id": f"c{cid}_L{pad_idx + 1:02d}_res{random.randint(100, 999)}",
                "iter_index": 1,
                "brief": br,
                "brief_domain": camp.get("brief_domain", "general"),
                "seed": random.randint(1, 2**50 - 1),
                "seed_locked": False,
                "lock_reason": "resumed_fresh",
                "inner_lr": hp["inner_lr_max"],
                "human_tags": [],
                "human_notes": "",
            })
            pad_idx += 1
        return tasks

    def resume_campaign(self, campaign_id: int) -> dict[str, Any]:
        """Unpause a live paused campaign OR restart a failed/cancelled/stale campaign from its last persisted state."""
        task = self._tasks.get(campaign_id)
        if task is not None and not task.done():
            if campaign_id in self._paused:
                self._paused.discard(campaign_id)
                self.db.update_campaign(campaign_id, status="running", status_detail="Resumed by user", last_error="")
                return {"status": "running", "campaign_id": campaign_id, "action": "unpaused"}
            return {"status": "running", "campaign_id": campaign_id, "action": "already_running"}

        camp = self.db.get_campaign(campaign_id)
        if not camp:
            raise KeyError(f"Campaign #{campaign_id} not found")
        if camp.get("mode") == "training_import":
            raise ValueError("Training import campaigns cannot be resumed; run Train Import again (existing PNGs are skipped automatically).")

        other = [cid for cid in self.get_active_campaign_ids() if cid != campaign_id]
        if other:
            raise RuntimeError(f"Campaign #{other[0]} is already running. Stop it before resuming Campaign #{campaign_id}.")

        existing_iters = self.db.list_iterations(campaign_id=campaign_id, limit=1000)
        rendered_count = len(existing_iters)
        target_images = max(1, int(camp.get("target_images") or 1))
        if rendered_count >= target_images:
            if camp.get("status") in ("running", "paused", "queued"):
                self.db.update_campaign(
                    campaign_id,
                    status="completed",
                    status_detail=f"Finished ({rendered_count} images rendered)",
                )
            raise ValueError(
                f"Campaign #{campaign_id} already reached its target ({rendered_count}/{target_images} images). "
                "Use 'Extend Same Campaign' to add more waves."
            )

        wave_size = max(1, int(camp.get("wave_size") or 1))
        remaining_imgs = target_images - rendered_count
        rem_waves = max(1, math.ceil(remaining_imgs / wave_size))
        next_wave_idx = max(self.db.get_max_wave_index(campaign_id), 0) + 1
        new_max_waves = max(int(camp.get("max_waves") or 1), next_wave_idx + rem_waves - 1)
        round_tasks = self._build_resume_tasks(camp, existing_iters)
        status_msg = f"Resuming from Wave {next_wave_idx} ({rendered_count}/{target_images} rendered)"

        self.db.update_campaign(
            campaign_id,
            max_waves=new_max_waves,
            status="queued",
            status_detail=status_msg,
            last_error="",
        )
        self.start_campaign_background(
            campaign_id,
            round_tasks=round_tasks,
            start_wave_index=next_wave_idx,
            run_wave_count=rem_waves,
            initial_rendered_total=rendered_count,
        )
        return {
            "status": "running",
            "campaign_id": campaign_id,
            "action": "restarted",
            "wave_index": next_wave_idx,
            "rendered_count": rendered_count,
            "target_images": target_images,
            "remaining_waves": rem_waves,
        }

    def cancel_campaign(self, campaign_id: int) -> None:
        self._cancelled.add(campaign_id)
        self._paused.discard(campaign_id)
        self.db.update_campaign(campaign_id, status="cancelled", status_detail="Stopped by user")

    async def stop_campaign(self, campaign_id: int) -> dict[str, Any]:
        """Immediately stop an active campaign, interrupt ComfyUI, terminate llama-server, and mark cancelled."""
        self._cancelled.add(campaign_id)
        self._paused.discard(campaign_id)
        task = self._tasks.get(campaign_id)
        was_live = task is not None and not task.done()
        if was_live and task is not None:
            task.cancel()

        comfy_interrupt: dict[str, Any] = {"skipped": True}
        comfy_free: dict[str, Any] = {"skipped": True}
        vlm_unload: dict[str, Any] = {"skipped": True}

        # Only interrupt/free GPU processes if this campaign was actually running live in this server
        if was_live:
            comfy_interrupt = await ComfyUIClient(self.settings["comfy_url"]).interrupt()
            comfy_free = await asyncio.to_thread(self.vram.release_comfy_vram, "wave_ping_pong")
            vlm_unload = await asyncio.to_thread(self.vram.release_vlm_vram, "wave_ping_pong")

        camp = self.db.get_campaign(campaign_id)
        rendered_count = len(self.db.list_iterations(campaign_id=campaign_id, limit=500)) if camp else 0
        detail = f"Stopped by user ({rendered_count} images rendered)" if was_live else "Marked stopped (no active worker)"
        self.db.update_campaign(campaign_id, status="cancelled", status_detail=detail)
        self.db.mark_remaining_jobs(campaign_id, ("queued", "running"), "cancelled", detail=detail)
        self._live_state.pop(campaign_id, None)
        await self._log_activity(campaign_id, detail, phase="stopped", level="warn")
        await self.bus.publish("job_update", {"campaign_id": campaign_id, "status": "cancelled"})
        await self.bus.publish(
            "campaign_finished",
            {"campaign_id": campaign_id, "status": "cancelled", "rendered": rendered_count},
        )
        return {
            "status": "cancelled",
            "campaign_id": campaign_id,
            "was_live": was_live,
            "comfy_interrupt": comfy_interrupt,
            "comfy_free": comfy_free,
            "vlm_unload": vlm_unload,
        }

    def build_fork_round_tasks(
        self,
        source_iter: dict[str, Any],
        wave_size: int = 1,
        lock_seed: bool = False,
        brief_override: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build initial tasks when forking a new campaign from a specific iteration."""
        hp = self.db.get_hyperparams()
        tasks: list[dict[str, Any]] = []
        brief = (brief_override or source_iter.get("brief") or "").strip()
        domain = source_iter.get("brief_domain", "general")
        tags = source_iter.get("tags") or []
        lr = compute_inner_lr(
            q_best=float(source_iter.get("effective_q", 0.75)),
            k_fail=0,
            tau_lock_pose=hp["seed_lock_pose"],
            eta_max=hp["inner_lr_max"],
            z_min=hp["inner_lr_floor"],
            power=hp["inner_lr_power"],
            gamma_tr=hp["rollback_shrink"],
        )
        for idx in range(max(1, wave_size)):
            tasks.append({
                "kind": "fork_branch",
                "parent_iter_id": source_iter["id"],
                "lineage_id": f"fork_{source_iter['id']}_L{idx + 1:02d}_{random.randint(100, 999)}",
                "brief": brief,
                "brief_domain": domain,
                "seed": int(source_iter["seed"]) if lock_seed else random.randint(1, 2**50 - 1),
                "seed_locked": bool(lock_seed),
                "lock_reason": "fork_seed_locked" if lock_seed else "fork_from_iter",
                "inner_lr": lr,
                "human_tags": tags,
                "human_notes": source_iter.get("human_notes", ""),
            })
        return tasks

    def _is_safe_run_dir(self, run_dir_str: str | Path) -> Path | None:
        """Verify run_dir resolves strictly inside self.runs_dir so we never touch winners/ or external archives."""
        raw = str(run_dir_str or "").strip()
        if not raw:
            return None
        try:
            root = self.runs_dir.resolve()
            candidate = Path(raw).resolve()
            if candidate == root or root not in candidate.parents:
                return None
            return candidate
        except Exception:
            return None

    def compute_run_dir_size(self, run_dir_str: str | Path) -> int:
        safe = self._is_safe_run_dir(run_dir_str)
        if safe is None or not safe.is_dir():
            return 0
        total = 0
        try:
            for p in safe.rglob("*"):
                if p.is_file():
                    try:
                        total += p.stat().st_size
                    except OSError:
                        pass
        except OSError:
            return total
        return total

    def find_prune_candidates(self, include_failed: bool = True, include_cancelled: bool = True) -> list[int]:
        active = set(self.get_active_campaign_ids())
        candidates: list[int] = []
        for c in self.db.list_campaigns(limit=500):
            cid = int(c["id"])
            if cid in active:
                continue
            rendered = int(c.get("rendered_count") or 0)
            status = str(c.get("status") or "")
            if rendered == 0:
                candidates.append(cid)
            elif include_failed and status == "error":
                candidates.append(cid)
            elif include_cancelled and status == "cancelled" and rendered == 0:
                candidates.append(cid)
        return candidates

    def preview_campaign_deletion(self, campaign_ids: list[int]) -> dict[str, Any]:
        active = set(self.get_active_campaign_ids())
        blocked_live = [int(cid) for cid in campaign_ids if int(cid) in active]
        impact = self.db.get_campaign_deletion_impact(campaign_ids)
        est_bytes = sum(self.compute_run_dir_size(rd) for rd in impact["run_dirs"])
        return {
            "campaign_ids": impact["campaign_ids"],
            "blocked_live_ids": blocked_live,
            "count": len(impact["campaign_ids"]),
            "total_iterations": impact["total_iterations"],
            "detached_children": impact["detached_children"],
            "estimated_freed_bytes": est_bytes,
            "affected_checkpoints": impact["affected_checkpoints"],
        }

    def delete_campaigns_safe(self, campaign_ids: list[int], delete_files: bool = True) -> dict[str, Any]:
        """5-step safe campaign deletion: live-guard -> DB unlink/cascade -> recompute LoRA stats -> scoped rmtree."""
        cids = sorted({int(c) for c in campaign_ids if int(c) > 0})
        if not cids:
            return {
                "deleted_ids": [],
                "detached_children": [],
                "deleted_iterations": 0,
                "freed_bytes": 0,
                "deleted_dirs": [],
                "skipped_dirs": [],
            }
        active = set(self.get_active_campaign_ids())
        live_conflicts = [cid for cid in cids if cid in active]
        if live_conflicts:
            raise RuntimeError(
                f"Cannot delete active running campaign(s): {live_conflicts}. Stop them first."
            )

        res = self.db.delete_campaigns(cids)
        for cid in res["deleted_ids"]:
            self._live_state.pop(cid, None)
            self._activity_log.pop(cid, None)
            self._live_traces.pop(cid, None)
            self._phase_timings.pop(cid, None)
            self._nudges.pop(cid, None)
            self._paused.discard(cid)
            self._cancelled.discard(cid)

        # Recompute materialized Eq 6/7 stats for affected checkpoints from remaining iterations
        if res["affected_checkpoints"]:
            cat = build_merged_catalog(probe_comfy=False)
            for ckpt in res["affected_checkpoints"]:
                self.recompute_materialized_lora_stats(ckpt, catalog=cat)

        freed_bytes = 0
        deleted_dirs: list[str] = []
        skipped_dirs: list[str] = []
        if delete_files:
            for rd in res["run_dirs"]:
                safe = self._is_safe_run_dir(rd)
                if safe is None:
                    skipped_dirs.append(rd)
                    continue
                if safe.is_dir():
                    freed_bytes += self.compute_run_dir_size(safe)
                    shutil.rmtree(safe, ignore_errors=True)
                    deleted_dirs.append(str(safe))

        return {
            "deleted_ids": res["deleted_ids"],
            "detached_children": res["detached_children"],
            "deleted_iterations": res["deleted_iterations"],
            "affected_checkpoints": res["affected_checkpoints"],
            "freed_bytes": freed_bytes,
            "deleted_dirs": deleted_dirs,
            "skipped_dirs": skipped_dirs,
        }

    def build_directed_pivot_tasks(
        self,
        source_iter: dict[str, Any],
        instruction: str,
        *,
        variants: int = 2,
        lock_seed: bool | None = None,
        keep_sections: list[str] | None = None,
        change_sections: list[str] | None = None,
        inject_loras: dict[str, float] | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Build directed creative-pivot tasks from a reviewed frame with section locks, auto-seed-unlock, and LoRA injection."""
        hp = self.db.get_hyperparams()
        change_norm = [str(s).strip().lower() for s in (change_sections or []) if str(s).strip()]
        keep_norm = [str(s).strip().lower() for s in (keep_sections or []) if str(s).strip() and str(s).strip().lower() not in change_norm]
        # Automatically unlock seed when pose/action/camera pivot is requested unless caller explicitly set lock_seed
        if lock_seed is None:
            effective_lock = not any(s in ("pose", "action", "camera") for s in change_norm)
        else:
            effective_lock = bool(lock_seed)

        tasks: list[dict[str, Any]] = []
        base_seed = int(source_iter.get("seed") or random.randint(1, 2**50 - 1))
        for idx in range(max(1, min(10, int(variants)))):
            use_seed = base_seed if (effective_lock and idx == 0) else random.randint(1, 2**50 - 1)
            tasks.append({
                "kind": "directed_pivot",
                "parent_iter_id": int(source_iter["id"]),
                "lineage_id": f"pivot_{source_iter['id']}_v{idx + 1}_{random.randint(100, 999)}",
                "iter_index": 1,
                "brief": source_iter.get("brief") or "",
                "brief_domain": source_iter.get("brief_domain", "general"),
                "seed": use_seed,
                "seed_locked": bool(effective_lock and idx == 0),
                "lock_reason": "directed_pivot_locked" if (effective_lock and idx == 0) else "directed_pivot_reroll",
                "inner_lr": hp["inner_lr_max"],
                "human_tags": list(source_iter.get("tags") or []),
                "human_notes": str(instruction or "").strip(),
                "keep_sections": keep_norm,
                "change_sections": change_norm,
                "inject_loras": dict(inject_loras or {}),
            })
        return tasks, effective_lock

    def build_steer_continue_tasks(
        self,
        campaign_id: int,
        source_iter: dict[str, Any],
        instruction: str,
        *,
        variants: int = 1,
        lock_seed: bool | None = None,
        keep_sections: list[str] | None = None,
        change_sections: list[str] | None = None,
        inject_loras: dict[str, float] | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Build 1..N in-place continuation tasks appended inside the same campaign (variant 0 continues the source lineage)."""
        hp = self.db.get_hyperparams()
        change_norm = [str(s).strip().lower() for s in (change_sections or []) if str(s).strip()]
        keep_norm = [str(s).strip().lower() for s in (keep_sections or []) if str(s).strip() and str(s).strip().lower() not in change_norm]
        if lock_seed is None:
            effective_lock = not any(s in ("pose", "action", "camera") for s in change_norm)
        else:
            effective_lock = bool(lock_seed)

        lin_id = str(source_iter.get("lineage_id") or f"c{campaign_id}_L01")
        lin_hist = self.db.get_lineage(lin_id)
        next_iter_idx = max((int(x.get("iter_index") or 0) for x in lin_hist), default=int(source_iter.get("iter_index") or 1)) + 1
        base_seed = int(source_iter.get("seed") or random.randint(1, 2**50 - 1))
        clean_notes = str(instruction or "").strip()

        tasks: list[dict[str, Any]] = []
        for idx in range(max(1, min(10, int(variants)))):
            is_primary = idx == 0
            use_lock = bool(effective_lock and is_primary)
            tasks.append({
                "kind": "steer_continue",
                "parent_iter_id": int(source_iter["id"]),
                "lineage_id": lin_id if is_primary else f"{lin_id}_ext{idx + 1}_{random.randint(100, 999)}",
                "iter_index": next_iter_idx if is_primary else 1,
                "brief": source_iter.get("brief") or "",
                "brief_domain": source_iter.get("brief_domain", "general"),
                "seed": base_seed if use_lock else random.randint(1, 2**50 - 1),
                "seed_locked": use_lock,
                "lock_reason": "live_steer_locked" if use_lock else "live_steer_reroll",
                "inner_lr": hp["inner_lr_max"],
                "human_tags": list(source_iter.get("tags") or []),
                "human_notes": clean_notes,
                "keep_sections": keep_norm,
                "change_sections": change_norm,
                "inject_loras": dict(inject_loras or {}),
            })
        return tasks, effective_lock

    def build_steer_continue_task(
        self,
        campaign_id: int,
        source_iter: dict[str, Any],
        instruction: str,
        *,
        lock_seed: bool = True,
        keep_sections: list[str] | None = None,
        change_sections: list[str] | None = None,
        inject_loras: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Build a single in-place continuation task appended to the same campaign & lineage."""
        tasks, _ = self.build_steer_continue_tasks(
            campaign_id=campaign_id,
            source_iter=source_iter,
            instruction=instruction,
            variants=1,
            lock_seed=lock_seed,
            keep_sections=keep_sections,
            change_sections=change_sections,
            inject_loras=inject_loras,
        )
        return tasks[0]

    def nudge_campaign(self, campaign_id: int, instruction: str) -> None:
        self._nudges.setdefault(campaign_id, []).append(instruction.strip())

    async def _run_campaign(
        self,
        campaign_id: int,
        round_tasks: list[dict[str, Any]] | None = None,
        *,
        start_wave_index: int = 1,
        run_wave_count: int | None = None,
        initial_rendered_total: int = 0,
        skip_critic_override: bool | None = None,
    ) -> None:
        camp = self.db.get_campaign(campaign_id)
        if not camp:
            return

        self.settings = load_runtime_settings()
        self.vram.reload_settings(self.settings)
        run_dir = Path(camp["run_dir"]) if camp.get("run_dir") else create_campaign_run_dir(camp["title"], base_dir=self.runs_dir)
        self.db.update_campaign(campaign_id, run_dir=str(run_dir), status="running")
        await self.bus.publish("campaign_started", {"campaign_id": campaign_id, "run_dir": str(run_dir)})

        hp = self.db.get_hyperparams()
        vram = self.vram
        vram.vram_mode = camp.get("vram_mode") or self.settings["vram_mode"]
        vlm = VLMClient(
            vlm_model=camp.get("vlm_model") or self.settings["vlm_model"],
            planner_model=camp.get("planner_model") or self.settings["planner_model"],
            call_logger=self.make_llm_call_logger(campaign_id, run_dir=run_dir),
        )
        comfy = ComfyUIClient(self.settings["comfy_url"])
        base_graph = load_or_import_base_workflow()

        # Fetch live ComfyUI catalog once up front
        post_map = {p["lora_path"]: p for p in self.db.get_lora_posteriors(camp.get("checkpoint") or None)}
        pair_stats = self.db.get_lora_pair_stats(camp.get("checkpoint") or None)
        catalog = build_merged_catalog(posteriors=post_map, clash_stats=pair_stats, probe_comfy=True)

        active_cal = self.db.get_active_calibration() or {}
        cal_model = active_cal.get("cal_model") or {"kind": "identity"}
        sigma_u = float(active_cal.get("vlm_noise_sigma", 0.025))
        a_weights = normalize_rubric_weights(hp)
        taus = (hp["veto_tau_subj"], hp["veto_tau_pose"], hp["veto_tau_act"], hp["veto_tau_tech"])
        brief_constraints = camp.get("brief_constraints") or None

        briefs = camp.get("briefs") or ["A photorealistic studio portrait."]
        wave_size = max(1, int(camp.get("wave_size", 1)))
        max_waves = max(1, int(camp.get("max_waves", 5)))
        target_images = max(1, int(camp.get("target_images", wave_size * max_waves)))
        skip_critic = bool(camp.get("skip_critic", False)) if skip_critic_override is None else bool(skip_critic_override)
        rendered_total = max(0, int(initial_rendered_total))
        start_wave = max(1, int(start_wave_index))
        end_wave = (start_wave + max(1, int(run_wave_count)) - 1) if run_wave_count is not None else max_waves
        if end_wave > max_waves:
            max_waves = end_wave

        # Active lineage states for wave evolution
        lineages: list[dict[str, Any]] = []
        if round_tasks:
            for idx, rt in enumerate(round_tasks):
                lineages.append({
                    "lineage_id": rt["lineage_id"],
                    "short_id": f"L{idx + 1:02d}",
                    "brief": rt["brief"],
                    "brief_domain": rt.get("brief_domain", camp.get("brief_domain", "general")),
                    "iter_index": int(rt.get("iter_index", 1)),
                    "done": False,
                    "next_plan": None,
                    "seed_override": rt.get("seed"),
                    "seed_locked": bool(rt.get("seed_locked")),
                    "lock_reason": rt.get("lock_reason", "initial"),
                    "parent_iter_id": rt.get("parent_iter_id"),
                    "human_tags": rt.get("human_tags") or [],
                    "human_notes": rt.get("human_notes", ""),
                    "keep_sections": list(rt.get("keep_sections") or []),
                    "change_sections": list(rt.get("change_sections") or []),
                    "inject_loras": dict(rt.get("inject_loras") or {}),
                    "inner_lr": float(rt.get("inner_lr", hp["inner_lr_max"])),
                })
        else:
            for idx in range(wave_size):
                br = briefs[idx % len(briefs)]
                lineages.append({
                    "lineage_id": f"c{campaign_id}_L{idx + 1:02d}",
                    "short_id": f"L{idx + 1:02d}",
                    "brief": br,
                    "brief_domain": camp.get("brief_domain", "general"),
                    "iter_index": 1,
                    "done": False,
                    "next_plan": None,
                    "seed_override": None,
                    "seed_locked": False,
                    "lock_reason": "initial",
                    "parent_iter_id": None,
                    "human_tags": [],
                    "human_notes": "",
                    "keep_sections": [],
                    "change_sections": [],
                    "inject_loras": {},
                    "inner_lr": hp["inner_lr_max"],
                })

        effective_wave_size = max(1, len(lineages))
        self._phase_timings[campaign_id] = {"phase_a": [], "phase_b": [], "phase_c": []}
        self._live_traces[campaign_id] = []
        await self._set_live_state(
            campaign_id,
            reset_step_timer=True,
            title=camp.get("title", f"Campaign #{campaign_id}"),
            phase="initializing",
            active_process="Probing ComfyUI & loading LoRA catalog",
            wave_index=0,
            max_waves=max_waves,
            wave_size=effective_wave_size,
            wave_target_count=effective_wave_size,
            wave_planned=0,
            wave_rendered=0,
            wave_critiqued=0,
            step_index=0,
            step_total=effective_wave_size,
            rendered_total=rendered_total,
            target_images=target_images,
            active_model="",
        )
        await self._log_activity(campaign_id, f"Campaign #{campaign_id} started ({target_images} target imgs, wave_size={effective_wave_size})", phase="init")

        try:
            for wave_idx in range(start_wave, end_wave + 1):
                if campaign_id in self._cancelled or rendered_total >= target_images:
                    break
                while campaign_id in self._paused and campaign_id not in self._cancelled:
                    await self._set_live_state(
                        campaign_id,
                        phase="paused",
                        active_process="Paused by user",
                    )
                    await asyncio.sleep(0.5)

                if campaign_id in self._cancelled:
                    break

                active_lins = [ln for ln in lineages if not ln["done"]][: max(1, min(wave_size, target_images - rendered_total))]
                if not active_lins:
                    break

                wave_id = self.db.create_wave(campaign_id, wave_idx, phase="phase_a_plan")
                swap_count = 0
                await self.bus.publish("wave_phase", {"campaign_id": campaign_id, "wave_index": wave_idx, "phase": "phase_a_plan", "count": len(active_lins)})

                # --- Create ordered Wave Job Queue (Section 9) ---
                needs_vision_in_a = bool(camp.get("reference_image_path")) or any(ln.get("parent_iter_id") is not None for ln in active_lins)
                phase_a_model = vlm.vlm_model if needs_vision_in_a else vlm.planner_model
                phase_a_name = Path(phase_a_model).name
                vlm_name = Path(vlm.vlm_model).name

                wave_job_defs: list[dict[str, Any]] = [
                    {
                        "campaign_id": campaign_id,
                        "wave_index": wave_idx,
                        "seq_index": 0,
                        "phase": "phase_a_load",
                        "title": "Load Phase A LLM + Embedder",
                        "target_label": phase_a_name,
                        "est_duration_sec": 8.0,
                    }
                ]
                seq_cursor = 1
                for p_idx, ln in enumerate(active_lins, start=1):
                    wave_job_defs.append({
                        "campaign_id": campaign_id,
                        "wave_index": wave_idx,
                        "seq_index": seq_cursor,
                        "phase": "phase_a_plan",
                        "title": f"Plan {p_idx}/{len(active_lins)}",
                        "target_label": f"{ln['lineage_id']} · i{ln['iter_index']}",
                        "lineage_id": ln["lineage_id"],
                        "est_duration_sec": self._est_sec_for_job_phase(campaign_id, "phase_a_plan"),
                    })
                    seq_cursor += 1
                wave_job_defs.append({
                    "campaign_id": campaign_id,
                    "wave_index": wave_idx,
                    "seq_index": seq_cursor,
                    "phase": "vram_swap",
                    "title": "VRAM Swap (LLM → ComfyUI)",
                    "target_label": "Release LLM VRAM",
                    "est_duration_sec": 3.0,
                })
                seq_cursor += 1
                for r_idx, ln in enumerate(active_lins, start=1):
                    wave_job_defs.append({
                        "campaign_id": campaign_id,
                        "wave_index": wave_idx,
                        "seq_index": seq_cursor,
                        "phase": "phase_b_render",
                        "title": f"Render {r_idx}/{len(active_lins)}",
                        "target_label": f"{ln['lineage_id']} · i{ln['iter_index']}",
                        "lineage_id": ln["lineage_id"],
                        "est_duration_sec": self._est_sec_for_job_phase(campaign_id, "phase_b_render"),
                    })
                    seq_cursor += 1
                wave_job_defs.append({
                    "campaign_id": campaign_id,
                    "wave_index": wave_idx,
                    "seq_index": seq_cursor,
                    "phase": "vram_swap",
                    "title": "Free ComfyUI VRAM" if skip_critic else "VRAM Swap (ComfyUI → Critic)",
                    "target_label": "Free ComfyUI VRAM",
                    "est_duration_sec": 3.0,
                })
                seq_cursor += 1
                if not skip_critic:
                    wave_job_defs.append({
                        "campaign_id": campaign_id,
                        "wave_index": wave_idx,
                        "seq_index": seq_cursor,
                        "phase": "phase_c_load",
                        "title": "Load Phase C Vision Critic",
                        "target_label": vlm_name,
                        "est_duration_sec": 8.0,
                    })
                    seq_cursor += 1
                    for c_idx, ln in enumerate(active_lins, start=1):
                        wave_job_defs.append({
                            "campaign_id": campaign_id,
                            "wave_index": wave_idx,
                            "seq_index": seq_cursor,
                            "phase": "phase_c_score",
                            "title": f"Critique {c_idx}/{len(active_lins)}",
                            "target_label": f"{ln['lineage_id']} · i{ln['iter_index']}",
                            "lineage_id": ln["lineage_id"],
                            "est_duration_sec": self._est_sec_for_job_phase(campaign_id, "phase_c_score"),
                        })
                        seq_cursor += 1

                w_job_ids = self.db.create_campaign_jobs(wave_job_defs)
                n_lin = len(active_lins)
                job_a_load = w_job_ids[0]
                plan_job_ids = w_job_ids[1 : 1 + n_lin]
                job_swap_ab = w_job_ids[1 + n_lin]
                render_job_ids = w_job_ids[2 + n_lin : 2 + 2 * n_lin]
                job_swap_bc = w_job_ids[2 + 2 * n_lin]
                job_c_load = None if skip_critic else w_job_ids[3 + 2 * n_lin]
                score_job_ids = [] if skip_critic else w_job_ids[4 + 2 * n_lin : 4 + 3 * n_lin]
                active_job_id: int | None = None

                async def _job_start(jid: int, detail: str = "") -> None:
                    nonlocal active_job_id
                    active_job_id = jid
                    self.db.update_campaign_job(jid, status="running", started_at=utc_now_iso(), detail=detail)
                    await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": jid, "status": "running"})

                async def _job_done(jid: int, t_start: float, **fields: Any) -> None:
                    nonlocal active_job_id
                    dur = round(time.monotonic() - t_start, 2)
                    self.db.update_campaign_job(jid, status="done", finished_at=utc_now_iso(), duration_sec=dur, **fields)
                    if active_job_id == jid:
                        active_job_id = None
                    await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": jid, "status": "done"})

                await self.bus.publish("job_update", {"campaign_id": campaign_id, "wave_index": wave_idx})

                # --- PHASE A: Direct llama-server.exe Warm Once — Plan all configs + CPU embed ---
                t_load_a = time.monotonic()
                await _job_start(job_a_load, f"Starting {phase_a_name}")
                self.db.update_campaign(campaign_id, status_detail=f"Wave {wave_idx}: Starting llama-server for Phase A ({phase_a_name})...", last_error="")
                await self._set_live_state(
                    campaign_id,
                    reset_step_timer=True,
                    phase="phase_a_load",
                    active_process=f"Phase A: Loading {phase_a_name} + CPU embedder",
                    active_model=phase_a_name,
                    wave_index=wave_idx,
                    wave_target_count=len(active_lins),
                    wave_planned=0,
                    wave_rendered=0,
                    wave_critiqued=0,
                    step_index=0,
                    step_total=len(active_lins),
                    rendered_total=rendered_total,
                )
                await self._log_activity(campaign_id, f"Wave {wave_idx}: Loading Phase A model {phase_a_name}", phase="phase_a_load")
                await asyncio.to_thread(vram.ensure_embed_server)
                await asyncio.to_thread(vram.ensure_llm_loaded, phase_a_model, needs_vision_in_a)
                await _job_done(job_a_load, t_load_a, detail="Model ready")
                if campaign_id in self._cancelled:
                    break

                planned_batch: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], bytes | None, dict[str, Any], dict[str, Any], int | None, int, int | None]] = []
                nudge_notes = " | ".join(self._nudges.pop(campaign_id, []))
                last_plan_exc: Exception | None = None

                for plan_idx, ln in enumerate(active_lins, start=1):
                    if campaign_id in self._cancelled:
                        break
                    p_job_id = plan_job_ids[plan_idx - 1]
                    r_job_id_bound = render_job_ids[plan_idx - 1]
                    s_job_id_bound = score_job_ids[plan_idx - 1] if (not skip_critic and plan_idx - 1 < len(score_job_ids)) else None
                    t_plan0 = time.monotonic()
                    await _job_start(p_job_id, f"Planning {ln['lineage_id']}")
                    vlm.call_context = {
                        "campaign_id": campaign_id,
                        "wave_index": wave_idx,
                        "iter_id": None,
                        "lineage_id": ln["lineage_id"],
                        "phase": "phase_a_planner",
                    }
                    self.db.update_campaign(campaign_id, status_detail=f"Wave {wave_idx}: Phase A planning {plan_idx}/{len(active_lins)} ({phase_a_name})")
                    await self._set_live_state(
                        campaign_id,
                        reset_step_timer=True,
                        phase="phase_a_plan",
                        active_process=f"Phase A: Text Planner ({phase_a_name}) [{plan_idx}/{len(active_lins)}]",
                        active_model=phase_a_name,
                        step_index=plan_idx,
                        step_total=len(active_lins),
                        wave_planned=plan_idx - 1,
                    )
                    await self.bus.publish("wave_phase", {"campaign_id": campaign_id, "wave_index": wave_idx, "phase": f"phase_a_plan ({plan_idx}/{len(active_lins)})", "count": len(active_lins)})

                    try:
                        phase_a_trace: dict[str, Any] = {}
                        # Section 21: If a live steering nudge arrived, bypass stale pre-computed next_plan so the nudge is applied!
                        if ln.get("next_plan") is not None and not nudge_notes:
                            plan = dict(ln["next_plan"])
                            retrieval_audit = {"reused_from_phase_c": True}
                            phase_a_trace = {
                                "phase": "phase_a_reused_from_prev_phase_c",
                                "model": phase_a_name,
                                "prompt_text": plan.get("prompt_text", ""),
                                "sections": plan.get("sections") or {},
                                "loras": plan.get("loras") or {},
                                "mutation_reason": plan.get("mutation_reason", ""),
                            }
                            emb_blob = await vlm.embed_text(plan["prompt_text"], is_query=False)
                        elif ln.get("parent_iter_id") is not None:
                            parent = self.db.get_iteration(int(ln["parent_iter_id"]))
                            if parent:
                                p_thumb = parent.get("thumb_path") or parent.get("image_path") or ""
                                preview_p = p_thumb if (p_thumb and Path(p_thumb).is_file()) else None
                                combined_notes = " | ".join(
                                    x for x in (str(ln.get("human_notes") or "").strip(), nudge_notes) if x
                                )
                                seed_mode_lbl = "LOCKED SEED surgical refinement" if ln.get("seed_locked") else "UNLOCKED SEED creative pivot"
                                resolved_inject = resolve_human_lora_directives(ln.get("inject_loras"), catalog=catalog)
                                mut_res = await vlm.critique_and_mutate(
                                    brief=ln["brief"],
                                    current_iter=parent,
                                    preview_image_path=preview_p,
                                    catalog=catalog,
                                    inner_lr=ln["inner_lr"],
                                    seed_decision_hint=f"{seed_mode_lbl} ({ln['lock_reason']}). {combined_notes}".strip(),
                                    human_tags=ln["human_tags"],
                                    human_notes=combined_notes,
                                    keep_sections=ln.get("keep_sections") or None,
                                    change_sections=ln.get("change_sections") or None,
                                    inject_loras=resolved_inject or None,
                                    brief_constraints=brief_constraints,
                                    phase="phase_a_planner",
                                )
                                phase_a_trace = mut_res.pop("_trace", None) or {}
                                plan, rep_notes = enforce_mutation_guardrails(
                                    parent_iter=parent,
                                    proposed_mutation=mut_res["next_mutation"],
                                    inner_lr=ln["inner_lr"],
                                    seed_locked=bool(ln.get("seed_locked")),
                                    catalog_specs=self.get_catalog_specs_map(catalog),
                                    detected_tags=ln.get("human_tags") or [],
                                    guardrails=camp.get("mutation_guardrails") or {},
                                    keep_sections=ln.get("keep_sections") or None,
                                    change_sections=ln.get("change_sections") or None,
                                    inject_loras=resolved_inject or None,
                                    brief_constraints=brief_constraints,
                                )
                                plan["_guardrail_notes"] = rep_notes
                                plan["width"] = parent["width"]
                                plan["height"] = parent["height"]
                                retrieval_audit = {
                                    "repair_from_parent": parent["id"],
                                    "tags": ln["human_tags"],
                                    "nudge_override": bool(nudge_notes),
                                    "keep_sections": ln.get("keep_sections") or [],
                                    "change_sections": ln.get("change_sections") or [],
                                    "inject_loras": resolved_inject,
                                }
                            else:
                                plan = {
                                    "sections": (parent or {}).get("sections") or {},
                                    "prompt_text": (parent or {}).get("prompt_text") or ln["brief"],
                                    "loras": (parent or {}).get("loras") or {},
                                    "width": (parent or {}).get("width", 1536),
                                    "height": (parent or {}).get("height", 1024),
                                    "steps": (parent or {}).get("steps", 8),
                                    "sampler": (parent or {}).get("sampler", "euler"),
                                    "scheduler": (parent or {}).get("scheduler", "simple"),
                                }
                                retrieval_audit = {"repair_fallback": True}
                                phase_a_trace = {"phase": "phase_a_repair_fallback", "parent_iter_id": ln.get("parent_iter_id")}
                            emb_blob = await vlm.embed_text(plan["prompt_text"], is_query=False)
                        else:
                            # Eq 5 Hybrid Retrieval (FTS5 BM25 + Nomic vector)
                            lex_hits = self.db.search_fts_bm25(ln["brief"], limit=50)
                            lex_ranks = {rid: idx + 1 for idx, (rid, _) in enumerate(lex_hits)}
                            q_blob = await vlm.embed_text(ln["brief"], is_query=True)
                            pool = self.db.list_iterations(include_blob=True, limit=400)
                            bundle = retrieve_exemplars_and_fixes(
                                query_lex_ranks=lex_ranks,
                                query_vec=q_blob,
                                pool=pool,
                                target_checkpoint=camp.get("checkpoint", ""),
                                target_loras=camp.get("pinned_loras") or [],
                                embedding_model=self.settings["embed_model"],
                                w_lex=hp["rrf_w_lex"],
                                w_sem=hp["rrf_w_sem"],
                                k_rrf=hp["rrf_k"],
                                beta1=hp["rerank_beta1"],
                                beta2=hp["rerank_beta2"],
                                eta_ver=hp["version_decay_eta"],
                                mmr_mu=hp["mmr_mu"],
                                q_pos=hp["retrieval_q_pos"],
                                q_explore=hp["retrieval_q_explore"],
                                q_anti=hp["retrieval_q_anti"],
                                fix_pair_min_delta=hp["fix_pair_min_delta"],
                                sigma_u=sigma_u,
                            )
                            plan = await vlm.plan_initial_config(
                                brief=ln["brief"],
                                brief_domain=ln["brief_domain"],
                                catalog=catalog,
                                retrieval_bundle=bundle.to_dict(),
                                pinned_loras=camp.get("pinned_loras") or [],
                                banned_loras=camp.get("banned_loras") or [],
                                variation_hint=nudge_notes or f"Wave {wave_idx} candidate {ln['short_id']}",
                                reference_image_path=camp.get("reference_image_path") or None,
                                brief_constraints=brief_constraints,
                                phase="phase_a_planner",
                            )
                            phase_a_trace = plan.pop("_trace", None) or {}
                            retrieval_audit = bundle.to_dict()
                            emb_blob = await vlm.embed_text(plan["prompt_text"], is_query=False)

                        plan["checkpoint"] = camp.get("checkpoint") or ""
                        plan["seed"] = ln["seed_override"] if (ln["seed_locked"] and ln["seed_override"] is not None) else random.randint(1, 2**50 - 1)
                        mg_notes = list(plan.pop("_guardrail_notes", None) or [])
                        mg_reason = str(plan.get("mutation_reason") or "")
                        patched_graph, eff_params, warnings = patch_and_validate_workflow(
                            base_graph,
                            plan,
                            catalog=catalog,
                            pinned_loras=camp.get("pinned_loras") or [],
                            banned_loras=camp.get("banned_loras") or [],
                        )
                        plan_elapsed = round(time.monotonic() - t_plan0, 2)
                        self._phase_timings[campaign_id]["phase_a"].append(plan_elapsed)

                        raw_trace_obj: dict[str, Any] = {
                            "trace_key": f"w{wave_idx}_{ln['lineage_id']}_i{ln['iter_index']}",
                            "wave_index": wave_idx,
                            "lineage_id": ln["lineage_id"],
                            "iter_index": ln["iter_index"],
                            "phase_a_planner": phase_a_trace,
                            "mutation_guardrails_applied": {
                                "mutation_reason": mg_reason,
                                "notes": mg_notes,
                            },
                            "workflow_patcher": {
                                "warnings": warnings,
                                "effective_params": eff_params,
                                "patched_graph": patched_graph,
                            },
                            "phase_b_comfy": {},
                            "phase_c_critic": {},
                        }
                        self._upsert_live_trace(campaign_id, raw_trace_obj["trace_key"], raw_trace_obj)
                        await self.bus.publish("raw_trace_update", {"campaign_id": campaign_id, "trace_key": raw_trace_obj["trace_key"], "phase": "phase_a"})
                        await self._set_live_state(campaign_id, wave_planned=plan_idx)
                        await self._log_activity(
                            campaign_id,
                            f"Wave {wave_idx}: Planned {plan_idx}/{len(active_lins)} ({ln['lineage_id']}) in {plan_elapsed:.1f}s"
                            + (f" [{len(warnings)} patcher warnings]" if warnings else ""),
                            phase="phase_a_plan",
                        )
                        phase_a_call_id = phase_a_trace.get("llm_call_id")
                        await _job_done(
                            p_job_id,
                            t_plan0,
                            llm_call_id=phase_a_call_id,
                            detail=f"Planned {len(eff_params.get('loras') or {})} LoRAs" + (f" ({len(warnings)} warn)" if warnings else ""),
                        )
                        planned_batch.append((ln, patched_graph, {**eff_params, "sections": plan.get("sections") or {}, "warnings": warnings}, emb_blob, retrieval_audit, raw_trace_obj, phase_a_call_id, r_job_id_bound, s_job_id_bound))
                    except asyncio.CancelledError:
                        raise
                    except Exception as step_exc:
                        last_plan_exc = step_exc
                        step_err = f"{type(step_exc).__name__}: {step_exc}"
                        step_call_id = getattr(step_exc, "llm_call_id", None)
                        step_dur = round(time.monotonic() - t_plan0, 2)
                        upd_fail: dict[str, Any] = {
                            "status": "failed",
                            "finished_at": utc_now_iso(),
                            "duration_sec": step_dur,
                            "detail": "Plan failed after retries (skipping this lineage for this wave)",
                            "error_text": step_err[:500],
                        }
                        if step_call_id is not None:
                            upd_fail["llm_call_id"] = step_call_id
                        self.db.update_campaign_job(p_job_id, **upd_fail)
                        self.db.update_campaign_job(r_job_id_bound, status="skipped", finished_at=utc_now_iso(), detail="Skipped: Phase A plan failed")
                        if s_job_id_bound is not None:
                            self.db.update_campaign_job(s_job_id_bound, status="skipped", finished_at=utc_now_iso(), detail="Skipped: Phase A plan failed")
                        if active_job_id == p_job_id:
                            active_job_id = None
                        await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": p_job_id, "status": "failed"})
                        await self._log_activity(
                            campaign_id,
                            f"Wave {wave_idx}: Plan {plan_idx}/{len(active_lins)} ({ln['lineage_id']}) failed ({step_err[:160]}) — continuing remaining lineages",
                            phase="phase_a_plan",
                            level="warn",
                        )

                if campaign_id in self._cancelled:
                    break
                if not planned_batch and last_plan_exc is not None:
                    raise last_plan_exc

                # Unload VLM ONCE before Phase B
                t_swap_ab = time.monotonic()
                await _job_start(job_swap_ab, f"Unloading {phase_a_name}")
                self.db.update_campaign(campaign_id, status_detail=f"Wave {wave_idx}: Unloading LLM & starting Phase B ComfyUI render ({len(planned_batch)} imgs)...")
                await self._set_live_state(
                    campaign_id,
                    reset_step_timer=True,
                    phase="vram_swap",
                    active_process=f"VRAM Swap: Unloading {phase_a_name} -> ComfyUI",
                    active_model="ComfyUI :8188",
                )
                await asyncio.to_thread(vram.release_vlm_vram)
                await _job_done(job_swap_ab, t_swap_ab, detail="LLM VRAM released")
                swap_count += 1
                self.db.update_wave(wave_id, phase="phase_b_render", swap_count=swap_count)
                await self.bus.publish("wave_phase", {"campaign_id": campaign_id, "wave_index": wave_idx, "phase": "phase_b_render"})
                await self._log_activity(campaign_id, f"Wave {wave_idx}: Released LLM VRAM, starting Phase B ComfyUI renders ({len(planned_batch)} imgs)", phase="phase_b_render")

                # --- PHASE B: ComfyUI Warm Once — Render all B images sequentially ---
                rendered_batch: list[tuple[dict[str, Any], int, Path, Path, dict[str, Any], int | None]] = []
                last_render_exc: Exception | None = None
                for idx_b, (ln, graph, eff_params, emb_blob, retrieval_audit, raw_trace_obj, phase_a_call_id, r_job_id, s_job_id_bound) in enumerate(planned_batch, start=1):
                    if campaign_id in self._cancelled:
                        break
                    t_ren0 = time.monotonic()
                    await _job_start(r_job_id, f"ComfyUI {eff_params['width']}x{eff_params['height']}")
                    self.db.update_campaign(campaign_id, status_detail=f"Wave {wave_idx}: Phase B ComfyUI rendering {idx_b}/{len(planned_batch)} ({ln['lineage_id']})")
                    await self._set_live_state(
                        campaign_id,
                        reset_step_timer=True,
                        phase="phase_b_render",
                        active_process=f"Phase B: ComfyUI Render [{idx_b}/{len(planned_batch)} · {eff_params['width']}x{eff_params['height']}]",
                        active_model="ComfyUI :8188",
                        step_index=idx_b,
                        step_total=len(planned_batch),
                        wave_rendered=idx_b - 1,
                    )

                    async def _on_step(step: int, max_steps: int, node_id: str) -> None:
                        await self._set_live_state(
                            campaign_id,
                            active_process=f"Phase B: ComfyUI Render [{idx_b}/{len(planned_batch)} · Step {step}/{max_steps}]",
                        )
                        await self.bus.publish(
                            "render_progress",
                            {
                                "campaign_id": campaign_id,
                                "wave_index": wave_idx,
                                "item_index": idx_b,
                                "item_total": len(planned_batch),
                                "lineage_id": ln["lineage_id"],
                                "step": step,
                                "max_steps": max_steps,
                            },
                        )

                    try:
                        png_bytes, comfy_meta = await comfy.execute_workflow(graph, progress_cb=_on_step)
                        ren_elapsed = round(time.monotonic() - t_ren0, 2)
                        self._phase_timings[campaign_id]["phase_b"].append(ren_elapsed)
                        raw_trace_obj["phase_b_comfy"] = {
                            **(comfy_meta or {}),
                            "render_elapsed_sec": ren_elapsed,
                        }

                        prov = {
                            "campaign_id": campaign_id,
                            "wave_index": wave_idx,
                            "lineage_id": ln["lineage_id"],
                            "iter_index": ln["iter_index"],
                            "parent_iter_id": ln.get("parent_iter_id"),
                            "brief": ln["brief"],
                            "brief_domain": ln["brief_domain"],
                            **eff_params,
                            "seed_locked": ln["seed_locked"],
                            "lock_reason": ln["lock_reason"],
                            "inner_lr": ln["inner_lr"],
                        }
                        png_path, thumb_path, _ = save_iteration_artifacts(
                            run_dir=run_dir,
                            png_bytes=png_bytes,
                            provenance=prov,
                            wave_index=wave_idx,
                            lineage_short=ln["short_id"],
                            iter_index=ln["iter_index"],
                            seed_locked=ln["seed_locked"],
                        )
                        iter_id = self.db.insert_iteration({
                            "campaign_id": campaign_id,
                            "wave_id": wave_id,
                            "lineage_id": ln["lineage_id"],
                            "iter_index": ln["iter_index"],
                            "parent_iter_id": ln.get("parent_iter_id"),
                            "brief": ln["brief"],
                            "brief_domain": ln["brief_domain"],
                            "prompt_text": eff_params["prompt_text"],
                            "sections": eff_params.get("sections") or {},
                            "checkpoint": eff_params["checkpoint"],
                            "loras": eff_params["loras"],
                            "width": eff_params["width"],
                            "height": eff_params["height"],
                            "steps": eff_params["steps"],
                            "cfg": eff_params["cfg"],
                            "sampler": eff_params["sampler"],
                            "scheduler": eff_params["scheduler"],
                            "seed": eff_params["seed"],
                            "seed_locked": ln["seed_locked"],
                            "lock_reason": ln["lock_reason"],
                            "inner_lr": ln["inner_lr"],
                            "image_path": str(png_path),
                            "thumb_path": str(thumb_path),
                            "vlm_model": vlm.vlm_model,
                            "needs_audit": 1 if random.random() < 0.05 else 0,
                            "retrieval_audit": retrieval_audit,
                            "raw_trace": raw_trace_obj,
                            "embedding_blob": emb_blob,
                            "embedding_model": self.settings["embed_model"] if emb_blob else "",
                            "embedding_dim": (len(emb_blob) // 4) if emb_blob else 0,
                        })
                        raw_trace_obj["iter_id"] = iter_id
                        if phase_a_call_id is not None:
                            self.db.link_llm_call_iteration(phase_a_call_id, iter_id)
                        save_iteration_trace(png_path, raw_trace_obj)
                        self._upsert_live_trace(campaign_id, raw_trace_obj["trace_key"], raw_trace_obj)

                        rendered_total += 1
                        rendered_batch.append((ln, iter_id, png_path, thumb_path, raw_trace_obj, s_job_id_bound))
                        await _job_done(r_job_id, t_ren0, iter_id=iter_id, detail=f"Frame #{iter_id} ({png_path.name})")
                        await self._set_live_state(campaign_id, wave_rendered=idx_b, rendered_total=rendered_total)
                        await self._log_activity(campaign_id, f"Wave {wave_idx}: Rendered #{iter_id} ({idx_b}/{len(planned_batch)}) in {ren_elapsed:.1f}s", phase="phase_b_render")
                        await self.bus.publish("iteration_rendered", {"campaign_id": campaign_id, "iter_id": iter_id, "wave_index": wave_idx})
                    except asyncio.CancelledError:
                        raise
                    except Exception as ren_exc:
                        last_render_exc = ren_exc
                        ren_err = f"{type(ren_exc).__name__}: {ren_exc}"
                        self.db.update_campaign_job(
                            r_job_id,
                            status="failed",
                            finished_at=utc_now_iso(),
                            duration_sec=round(time.monotonic() - t_ren0, 2),
                            detail="Render failed (continuing remaining lineages)",
                            error_text=ren_err[:500],
                        )
                        if s_job_id_bound is not None:
                            self.db.update_campaign_job(s_job_id_bound, status="skipped", finished_at=utc_now_iso(), detail="Skipped: Phase B render failed")
                        if active_job_id == r_job_id:
                            active_job_id = None
                        await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": r_job_id, "status": "failed"})
                        await self._log_activity(
                            campaign_id,
                            f"Wave {wave_idx}: Render {idx_b}/{len(planned_batch)} ({ln['lineage_id']}) failed ({ren_err[:160]}) — continuing",
                            phase="phase_b_render",
                            level="warn",
                        )

                if campaign_id in self._cancelled:
                    break
                if not rendered_batch and last_render_exc is not None:
                    raise last_render_exc

                # Unload ComfyUI VRAM ONCE before Phase C
                t_swap_bc = time.monotonic()
                await _job_start(job_swap_bc, "Freeing ComfyUI VRAM")
                self.db.update_campaign(campaign_id, status_detail=f"Wave {wave_idx}: Freeing ComfyUI VRAM & starting Phase C critique ({vlm_name})...")
                await self._set_live_state(
                    campaign_id,
                    reset_step_timer=True,
                    phase="vram_swap",
                    active_process=f"VRAM Swap: Freeing ComfyUI -> {vlm_name}",
                    active_model=vlm_name,
                )
                await asyncio.to_thread(vram.release_comfy_vram)
                await _job_done(job_swap_bc, t_swap_bc, detail="ComfyUI VRAM freed")
                swap_count += 1

                if skip_critic:
                    for ln, iter_id, png_path, thumb_path, raw_trace_obj, _s_jid in rendered_batch:
                        raw_trace_obj["phase_c_critic"] = {"skipped": True, "reason": "skip_critic_fast_prompt_test"}
                        self.db.update_iteration(iter_id, raw_trace=raw_trace_obj)
                        save_iteration_trace(png_path, raw_trace_obj)
                        self._upsert_live_trace(campaign_id, raw_trace_obj["trace_key"], raw_trace_obj)
                        final_rec = self.db.get_iteration(iter_id) or {}
                        append_timeline_entry(run_dir, {**final_rec, "wave_index": wave_idx})
                        ln["iter_index"] += 1
                        ln["next_plan"] = None
                    await self._log_activity(
                        campaign_id,
                        f"Wave {wave_idx}: Skipped Phase C Vision Critic (fast prompt test mode)",
                        phase="phase_c_score",
                    )
                    self.db.update_wave(wave_id, phase="completed", swap_count=swap_count, finished_at=utc_now_iso())
                    self.recompute_materialized_lora_stats(camp.get("checkpoint") or "", catalog=catalog)
                    continue

                self.db.update_wave(wave_id, phase="phase_c_score", swap_count=swap_count)
                await self.bus.publish("wave_phase", {"campaign_id": campaign_id, "wave_index": wave_idx, "phase": "phase_c_score"})

                # --- PHASE C: Direct llama-server.exe Vision Critic Warm Once ---
                t_load_c = time.monotonic()
                await _job_start(job_c_load, f"Starting {vlm_name}")
                self.db.update_campaign(campaign_id, status_detail=f"Wave {wave_idx}: Starting llama-server Vision Critic ({vlm_name})...")
                await self._set_live_state(
                    campaign_id,
                    reset_step_timer=True,
                    phase="phase_c_load",
                    active_process=f"Phase C: Loading Vision Critic ({vlm_name})",
                    active_model=vlm_name,
                    step_index=0,
                    step_total=max(1, len(rendered_batch)),
                )
                await self._log_activity(campaign_id, f"Wave {wave_idx}: Freed ComfyUI VRAM, loading Vision Critic {vlm_name}", phase="phase_c_load")
                await asyncio.to_thread(vram.ensure_llm_loaded, vlm.vlm_model, True)
                await _job_done(job_c_load, t_load_c, detail="Critic ready")
                for crit_idx, (ln, iter_id, png_path, thumb_path, raw_trace_obj, s_job_id) in enumerate(rendered_batch, start=1):
                    if campaign_id in self._cancelled:
                        break
                    t_crit0 = time.monotonic()
                    if s_job_id is not None:
                        await _job_start(s_job_id, f"Scoring Frame #{iter_id}")
                    vlm.call_context = {
                        "campaign_id": campaign_id,
                        "wave_index": wave_idx,
                        "iter_id": iter_id,
                        "lineage_id": ln["lineage_id"],
                        "phase": "phase_c_critic",
                    }
                    self.db.update_campaign(campaign_id, status_detail=f"Wave {wave_idx}: Phase C scoring {crit_idx}/{len(rendered_batch)} ({vlm_name})")
                    await self._set_live_state(
                        campaign_id,
                        reset_step_timer=True,
                        phase="phase_c_score",
                        active_process=f"Phase C: Vision Critic ({vlm_name}) [{crit_idx}/{len(rendered_batch)}]",
                        active_model=vlm_name,
                        step_index=crit_idx,
                        step_total=len(rendered_batch),
                        wave_critiqued=crit_idx - 1,
                    )
                    cur_rec = self.db.get_iteration(iter_id)
                    if not cur_rec:
                        continue
                    lin_history = self.db.get_lineage(ln["lineage_id"])
                    rejected = [x["rejected_delta"] for x in lin_history if x.get("rejected_delta")]
                    best_prev = max(lin_history[:-1], key=lambda x: float(x.get("effective_q", 0.0)), default=None)

                    try:
                        crit = await vlm.critique_and_mutate(
                            brief=ln["brief"],
                            current_iter=cur_rec,
                            preview_image_path=thumb_path,
                            catalog=catalog,
                            inner_lr=ln["inner_lr"],
                            seed_decision_hint="Evaluate honestly and propose next surgical refinement.",
                            rejected_deltas=rejected,
                            best_preview_path=best_prev.get("thumb_path") if best_prev else None,
                            brief_constraints=brief_constraints,
                            phase="phase_c_critic",
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as crit_exc:
                        crit_err = f"{type(crit_exc).__name__}: {crit_exc}"
                        crit_call_id = getattr(crit_exc, "llm_call_id", None)
                        crit_dur = round(time.monotonic() - t_crit0, 2)
                        if s_job_id is not None:
                            upd_cf: dict[str, Any] = {
                                "status": "failed",
                                "finished_at": utc_now_iso(),
                                "duration_sec": crit_dur,
                                "iter_id": iter_id,
                                "detail": "Critique failed after retries (continuing wave)",
                                "error_text": crit_err[:500],
                            }
                            if crit_call_id is not None:
                                upd_cf["llm_call_id"] = crit_call_id
                            self.db.update_campaign_job(s_job_id, **upd_cf)
                            if active_job_id == s_job_id:
                                active_job_id = None
                            await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": s_job_id, "status": "failed"})
                        raw_trace_obj["phase_c_critic"] = {"error": crit_err, "llm_call_id": crit_call_id}
                        self.db.update_iteration(iter_id, raw_trace=raw_trace_obj)
                        save_iteration_trace(png_path, raw_trace_obj)
                        ln["iter_index"] += 1
                        ln["parent_iter_id"] = iter_id
                        ln["next_plan"] = None
                        await self._log_activity(
                            campaign_id,
                            f"Wave {wave_idx}: Critique #{iter_id} failed ({crit_err[:160]}) — continuing remaining frames",
                            phase="phase_c_score",
                            level="warn",
                        )
                        continue
                    phase_c_trace = crit.pop("_trace", None) or {}
                    util = compute_soft_veto_utility(
                        crit["rubric"],
                        a=a_weights,
                        taus=taus,
                        gamma=hp["veto_gamma"],
                        beta_veto=hp["veto_softmin_beta"],
                    )
                    eff = compute_effective_utility(
                        u_vlm=util.u_vlm,
                        human_rating=None,
                        tags=crit.get("detected_tags") or [],
                        cal_model=cal_model,
                        lambda_h=0.0,
                        phi_defect=hp["defect_penalty_unit"],
                        phi_cap=hp["defect_penalty_cap"],
                    )
                    self.db.update_iteration(
                        iter_id,
                        rubric=crit["rubric"],
                        valid_rubric=1 if util.valid_rubric else 0,
                        base_weighted_sum=util.base_weighted_sum,
                        veto_multiplier=util.veto_multiplier,
                        vlm_utility=util.u_vlm,
                        vlm_adherence=util.u_adherence,
                        vlm_aesthetic=util.u_aesthetic,
                        vlm_critique=crit["critique"],
                        q_raw=eff.q_raw,
                        exec_effective_q=eff.effective_q,
                        effective_q=eff.effective_q,
                    )

                    # Eq 4 Policy Decision on updated lineage
                    updated_lin = self.db.get_lineage(ln["lineage_id"])
                    dec = decide_seed_and_step_policy(
                        updated_lin,
                        sigma_u=sigma_u,
                        max_waves=max_waves,
                        tau_stop=hp["stop_threshold"],
                        tau_lock_comp=hp["seed_lock_comp"],
                        tau_lock_pose=hp["seed_lock_pose"],
                        delta_hyst=hp["seed_unlock_hyst"],
                        rollback_min_margin=hp["rollback_min_margin"],
                        max_rollbacks=int(hp["max_rollbacks"]),
                        patience_iters=int(hp["patience_iters"]),
                        eta_max=hp["inner_lr_max"],
                        z_min=hp["inner_lr_floor"],
                        power=hp["inner_lr_power"],
                        gamma_tr=hp["rollback_shrink"],
                        cal_model=cal_model,
                    )
                    if dec.rejected_delta is not None:
                        self.db.update_iteration(iter_id, rejected_delta=dec.rejected_delta, rolled_back_from=dec.rolled_back_from)

                    raw_trace_obj["phase_c_critic"] = phase_c_trace
                    raw_trace_obj["policy_decision"] = {
                        "action": dec.action,
                        "seed_locked_next": dec.seed_locked,
                        "lock_reason": dec.lock_reason,
                        "inner_lr": dec.inner_lr,
                        "vlm_utility": util.u_vlm,
                        "effective_q": eff.effective_q,
                    }
                    self.db.update_iteration(iter_id, raw_trace=raw_trace_obj)
                    save_iteration_trace(png_path, raw_trace_obj)
                    self._upsert_live_trace(campaign_id, raw_trace_obj["trace_key"], raw_trace_obj)

                    # Re-stamp PNG provenance & append timeline.md diary
                    final_rec = self.db.get_iteration(iter_id) or {}
                    restamp_existing_png(
                        png_path,
                        {
                            "id": iter_id,
                            "rubric": crit["rubric"],
                            "base_weighted_sum": util.base_weighted_sum,
                            "veto_multiplier": util.veto_multiplier,
                            "vlm_utility": util.u_vlm,
                            "vlm_adherence": util.u_adherence,
                            "vlm_aesthetic": util.u_aesthetic,
                            "effective_q": eff.effective_q,
                            "vlm_critique": crit["critique"],
                            "policy_action": dec.action,
                            "seed_locked_next": dec.seed_locked,
                            "lock_reason": dec.lock_reason,
                        },
                    )
                    append_timeline_entry(run_dir, {**final_rec, "wave_index": wave_idx})

                    if dec.action in ("stop_winner", "stop_budget_or_patience"):
                        ln["done"] = True
                        if dec.action == "stop_winner":
                            win_p = promote_iteration_to_winner(final_rec)
                            if win_p:
                                self.db.update_iteration(iter_id, winner_path=str(win_p))
                    else:
                        ln["iter_index"] += 1
                        ln["seed_locked"] = dec.seed_locked
                        ln["lock_reason"] = dec.lock_reason
                        ln["seed_override"] = dec.target_seed
                        ln["parent_iter_id"] = dec.parent_iter_id
                        ln["inner_lr"] = dec.inner_lr
                        next_mut, guardrail_notes = enforce_mutation_guardrails(
                            parent_iter=cur_rec,
                            proposed_mutation=crit["next_mutation"],
                            inner_lr=dec.inner_lr,
                            seed_locked=dec.seed_locked,
                            catalog_specs=self.get_catalog_specs_map(catalog),
                            detected_tags=crit.get("detected_tags") or [],
                            guardrails=camp.get("mutation_guardrails") or {},
                            brief_constraints=brief_constraints,
                        )
                        # Lock resolution after iter 1
                        next_mut["width"] = cur_rec["width"]
                        next_mut["height"] = cur_rec["height"]
                        next_mut["_guardrail_notes"] = guardrail_notes
                        ln["next_plan"] = next_mut

                    crit_elapsed = round(time.monotonic() - t_crit0, 2)
                    self._phase_timings[campaign_id]["phase_c"].append(crit_elapsed)
                    if s_job_id is not None:
                        await _job_done(
                            s_job_id,
                            t_crit0,
                            iter_id=iter_id,
                            llm_call_id=phase_c_trace.get("llm_call_id"),
                            detail=f"Q={round(eff.effective_q * 100)}% ({dec.action})",
                        )
                    await self._set_live_state(campaign_id, wave_critiqued=crit_idx)
                    await self._log_activity(
                        campaign_id,
                        f"Wave {wave_idx}: Scored #{iter_id} Q={round(eff.effective_q * 100)}% ({dec.action}) in {crit_elapsed:.1f}s",
                        phase="phase_c_score",
                    )
                    await self.bus.publish("raw_trace_update", {"campaign_id": campaign_id, "trace_key": raw_trace_obj["trace_key"], "phase": "phase_c"})
                    await self.bus.publish(
                        "iteration_scored",
                        {
                            "campaign_id": campaign_id,
                            "iter_id": iter_id,
                            "vlm_utility": util.u_vlm,
                            "vlm_adherence": util.u_adherence,
                            "vlm_aesthetic": util.u_aesthetic,
                            "effective_q": eff.effective_q,
                            "action": dec.action,
                        },
                    )

                self.db.update_wave(wave_id, phase="completed", finished_at=utc_now_iso())
                self.recompute_materialized_lora_stats(camp.get("checkpoint") or "", catalog=catalog)

            final_status = "cancelled" if campaign_id in self._cancelled else "completed"
            if final_status == "cancelled":
                self.db.mark_remaining_jobs(campaign_id, ("queued", "running"), "cancelled", detail="Stopped by user")
            detail_msg = f"Stopped by user ({rendered_total} images rendered)" if final_status == "cancelled" else f"Finished ({rendered_total} images rendered)"
            self.db.update_campaign(campaign_id, status=final_status, status_detail=detail_msg)
            await self._log_activity(campaign_id, detail_msg, phase="finished")
            await self.bus.publish("job_update", {"campaign_id": campaign_id, "status": final_status})
            await self.bus.publish("campaign_finished", {"campaign_id": campaign_id, "status": final_status, "rendered": rendered_total})
        except asyncio.CancelledError:
            self._cancelled.add(campaign_id)
            detail_msg = f"Stopped by user ({rendered_total} images rendered)"
            self.db.update_campaign(campaign_id, status="cancelled", status_detail=detail_msg)
            self.db.mark_remaining_jobs(campaign_id, ("queued", "running"), "cancelled", detail=detail_msg)
            await asyncio.to_thread(vram.release_vlm_vram)
            await self._log_activity(campaign_id, detail_msg, phase="stopped", level="warn")
            await self.bus.publish("job_update", {"campaign_id": campaign_id, "status": "cancelled"})
            await self.bus.publish("campaign_finished", {"campaign_id": campaign_id, "status": "cancelled", "rendered": rendered_total})
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[campaign #{campaign_id} error] {err_msg}", flush=True)
            err_call_id = getattr(exc, "llm_call_id", None)
            if "active_job_id" in locals() and active_job_id is not None:
                upd_fields: dict[str, Any] = {"status": "failed", "finished_at": utc_now_iso(), "error_text": err_msg[:500]}
                if err_call_id is not None:
                    upd_fields["llm_call_id"] = err_call_id
                self.db.update_campaign_job(active_job_id, **upd_fields)
            self.db.mark_remaining_jobs(campaign_id, ("queued", "running"), "skipped", detail="Aborted due to earlier error")
            self.db.update_campaign(campaign_id, status="error", status_detail="Failed", last_error=err_msg[:600])
            try:
                await asyncio.to_thread(vram.release_vlm_vram)
            except Exception:
                pass
            await self._log_activity(campaign_id, f"Error: {err_msg[:200]}", phase="error", level="error")
            await self.bus.publish("job_update", {"campaign_id": campaign_id, "status": "error"})
            await self.bus.publish("campaign_error", {"campaign_id": campaign_id, "error": err_msg})
        finally:
            self._live_state.pop(campaign_id, None)
            self._tasks.pop(campaign_id, None)
            self._cancelled.discard(campaign_id)
            self._paused.discard(campaign_id)

    # --- Section 15: Training-Only Historical ComfyUI Archive Import & Phase C Analysis ---

    def start_training_import_background(
        self,
        campaign_id: int,
        items: list[dict[str, Any]],
        run_vlm_scoring: bool = True,
    ) -> asyncio.Task[Any]:
        if campaign_id in self._tasks and not self._tasks[campaign_id].done():
            return self._tasks[campaign_id]
        other = [cid for cid in self.get_active_campaign_ids() if cid != campaign_id]
        if other:
            raise RuntimeError(f"Campaign #{other[0]} is already running. Stop it before starting Campaign #{campaign_id}.")
        self._cancelled.discard(campaign_id)
        self._paused.discard(campaign_id)
        task = asyncio.create_task(self._run_training_import(campaign_id, items, run_vlm_scoring=run_vlm_scoring))
        self._tasks[campaign_id] = task
        return task

    async def _run_training_import(
        self,
        campaign_id: int,
        items: list[dict[str, Any]],
        run_vlm_scoring: bool = True,
    ) -> None:
        camp = self.db.get_campaign(campaign_id)
        if not camp:
            return
        self.settings = load_runtime_settings()
        self.vram.reload_settings(self.settings)
        run_dir = Path(camp["run_dir"]) if camp.get("run_dir") else create_campaign_run_dir(camp["title"], base_dir=self.runs_dir)
        self.db.update_campaign(campaign_id, run_dir=str(run_dir), status="running", last_error="")
        await self.bus.publish("campaign_started", {"campaign_id": campaign_id, "run_dir": str(run_dir)})

        hp = self.db.get_hyperparams()
        vram = self.vram
        vlm = VLMClient(
            vlm_model=camp.get("vlm_model") or self.settings["vlm_model"],
            planner_model=camp.get("planner_model") or self.settings["planner_model"],
            call_logger=self.make_llm_call_logger(campaign_id, run_dir=run_dir),
        )
        active_cal = self.db.get_active_calibration() or {}
        cal_model = active_cal.get("cal_model") or {"kind": "identity"}
        a_weights = normalize_rubric_weights(hp)
        taus = (hp["veto_tau_subj"], hp["veto_tau_pose"], hp["veto_tau_act"], hp["veto_tau_tech"])
        brief_constraints = camp.get("brief_constraints") or None
        catalog = build_merged_catalog(probe_comfy=False)
        vlm_name = Path(vlm.vlm_model).name
        total_items = len(items)
        imported_records: list[tuple[int, dict[str, Any], Path]] = []

        self._phase_timings[campaign_id] = {"phase_a": [], "phase_b": [], "phase_c": []}
        self._live_traces[campaign_id] = []
        await self._set_live_state(
            campaign_id,
            reset_step_timer=True,
            title=camp.get("title", f"Training Import #{campaign_id}"),
            phase="initializing",
            active_process=f"Training Import: Ingesting {total_items} historical PNGs (0 ComfyUI renders)",
            wave_index=1,
            max_waves=1,
            wave_size=total_items,
            wave_target_count=total_items,
            step_index=0,
            step_total=max(1, total_items),
            rendered_total=0,
            target_images=max(1, total_items),
            active_model=vlm_name if run_vlm_scoring else "CPU ingest only",
        )

        wave_id = self.db.create_wave(campaign_id, 1, phase="phase_c_score" if run_vlm_scoring else "completed")
        job_defs: list[dict[str, Any]] = [
            {
                "campaign_id": campaign_id,
                "wave_index": 1,
                "seq_index": 0,
                "phase": "phase_a_plan",
                "title": f"Ingest {total_items} Archive PNGs",
                "target_label": "Thumbnails + CPU Embeddings",
                "est_duration_sec": max(2.0, total_items * 0.2),
            }
        ]
        if run_vlm_scoring and total_items > 0:
            job_defs.append({
                "campaign_id": campaign_id,
                "wave_index": 1,
                "seq_index": 1,
                "phase": "phase_c_load",
                "title": "Load Phase C Vision Critic (Once)",
                "target_label": vlm_name,
                "est_duration_sec": 8.0,
            })
            for idx, itm in enumerate(items, start=1):
                job_defs.append({
                    "campaign_id": campaign_id,
                    "wave_index": 1,
                    "seq_index": 1 + idx,
                    "phase": "phase_c_score",
                    "title": f"Analyze {idx}/{total_items}",
                    "target_label": str(itm.get("filename") or f"img_{idx}"),
                    "lineage_id": f"train_{campaign_id}_L{idx:03d}",
                    "est_duration_sec": self._est_sec_for_job_phase(campaign_id, "phase_c_score"),
                })

        job_ids = self.db.create_campaign_jobs(job_defs)
        ingest_job_id = job_ids[0]
        load_job_id = job_ids[1] if (run_vlm_scoring and total_items > 0) else None
        score_job_ids = job_ids[2:] if (run_vlm_scoring and total_items > 0) else []
        active_job_id: int | None = None

        try:
            t_ing = time.monotonic()
            active_job_id = ingest_job_id
            self.db.update_campaign_job(ingest_job_id, status="running", started_at=utc_now_iso(), detail="Building thumbnails & CPU embeddings")
            await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": ingest_job_id, "status": "running"})

            await asyncio.to_thread(vram.ensure_embed_server)
            checkpoints_seen: set[str] = set()

            for idx, itm in enumerate(items, start=1):
                if campaign_id in self._cancelled:
                    break
                src_p = Path(itm["source_path"])
                thumb_p = await asyncio.to_thread(make_thumbnail_for_existing_png, src_p, run_dir, f"train_{idx:03d}_{itm['file_hash'][:8]}")
                prompt_text = str(itm.get("prompt_text") or "").strip()
                emb_blob = await vlm.embed_text(prompt_text, is_query=False) if prompt_text else None
                ckpt = str(itm.get("checkpoint") or camp.get("checkpoint") or "")
                if ckpt:
                    checkpoints_seen.add(ckpt)
                lineage_id = f"train_{campaign_id}_L{idx:03d}"
                raw_trace = {
                    "trace_key": f"train_{campaign_id}_{idx:03d}",
                    "wave_index": 1,
                    "lineage_id": lineage_id,
                    "iter_index": 1,
                    "training_import": {
                        "source_path": str(src_p),
                        "filename": itm.get("filename", src_p.name),
                        "file_hash": itm.get("file_hash", ""),
                        "checkpoint": ckpt,
                    },
                    "phase_c_critic": {},
                }
                iter_id = self.db.insert_iteration({
                    "campaign_id": campaign_id,
                    "wave_id": wave_id,
                    "lineage_id": lineage_id,
                    "iter_index": 1,
                    "parent_iter_id": None,
                    "brief": prompt_text[:280] or f"Imported: {src_p.name}",
                    "brief_domain": camp.get("brief_domain", "general"),
                    "prompt_text": prompt_text,
                    "sections": itm.get("sections") or {},
                    "loras": itm.get("loras") or {},
                    "checkpoint": ckpt,
                    "width": int(itm.get("width") or 1024),
                    "height": int(itm.get("height") or 1024),
                    "steps": int(itm.get("steps") or 8),
                    "cfg": float(itm.get("cfg") or 1.0),
                    "sampler": str(itm.get("sampler") or "euler"),
                    "scheduler": str(itm.get("scheduler") or "simple"),
                    "seed": int(itm.get("seed") or 0),
                    "seed_locked": False,
                    "lock_reason": "training_import",
                    "inner_lr": 0.0,
                    "image_path": str(src_p),
                    "thumb_path": str(thumb_p),
                    "vlm_model": vlm.vlm_model if run_vlm_scoring else "",
                    "needs_audit": 0,
                    "retrieval_audit": {"source": "training_import", "file_hash": itm.get("file_hash", "")},
                    "raw_trace": raw_trace,
                    "embedding_blob": emb_blob,
                    "embedding_model": self.settings["embed_model"] if emb_blob else "",
                    "embedding_dim": (len(emb_blob) // 4) if emb_blob else 0,
                })
                imported_records.append((iter_id, itm, thumb_p))
                await self._set_live_state(campaign_id, rendered_total=len(imported_records), step_index=idx)

            self.db.update_campaign_job(
                ingest_job_id,
                status="done",
                finished_at=utc_now_iso(),
                duration_sec=round(time.monotonic() - t_ing, 2),
                detail=f"Ingested {len(imported_records)} archive PNGs",
            )
            active_job_id = None
            await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": ingest_job_id, "status": "done"})

            if run_vlm_scoring and imported_records and campaign_id not in self._cancelled:
                t_load = time.monotonic()
                active_job_id = load_job_id
                if load_job_id is not None:
                    self.db.update_campaign_job(load_job_id, status="running", started_at=utc_now_iso(), detail=f"Loading {vlm_name}")
                    await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": load_job_id, "status": "running"})
                await self._set_live_state(
                    campaign_id,
                    reset_step_timer=True,
                    phase="phase_c_load",
                    active_process=f"Training Analysis: Loading Vision Critic ({vlm_name})",
                    active_model=vlm_name,
                )
                await asyncio.to_thread(vram.ensure_llm_loaded, vlm.vlm_model, True)
                if load_job_id is not None:
                    self.db.update_campaign_job(
                        load_job_id,
                        status="done",
                        finished_at=utc_now_iso(),
                        duration_sec=round(time.monotonic() - t_load, 2),
                        detail="Vision Critic ready",
                    )
                    active_job_id = None
                    await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": load_job_id, "status": "done"})

                for idx, (iter_id, itm, thumb_p) in enumerate(imported_records, start=1):
                    if campaign_id in self._cancelled:
                        break
                    s_jid = score_job_ids[idx - 1]
                    t_c0 = time.monotonic()
                    active_job_id = s_jid
                    self.db.update_campaign_job(s_jid, status="running", started_at=utc_now_iso(), detail=f"Analyzing Frame #{iter_id}")
                    await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": s_jid, "status": "running"})
                    await self._set_live_state(
                        campaign_id,
                        reset_step_timer=True,
                        phase="phase_c_score",
                        active_process=f"Training Analysis: Scoring {idx}/{len(imported_records)} ({itm.get('filename', '')})",
                        step_index=idx,
                        step_total=len(imported_records),
                        wave_critiqued=idx - 1,
                    )
                    cur_rec = self.db.get_iteration(iter_id)
                    if not cur_rec:
                        continue
                    vlm.call_context = {
                        "campaign_id": campaign_id,
                        "wave_index": 1,
                        "iter_id": iter_id,
                        "lineage_id": cur_rec["lineage_id"],
                        "phase": "phase_c_training_analysis",
                    }
                    try:
                        crit = await vlm.critique_and_mutate(
                            brief=cur_rec.get("brief") or cur_rec.get("prompt_text", "")[:280],
                            current_iter=cur_rec,
                            preview_image_path=thumb_p,
                            catalog=catalog,
                            inner_lr=0.15,
                            seed_decision_hint="Training-only archive critique: score honestly and identify LoRA/prompt strengths or defects.",
                            phase="phase_c_training_analysis",
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as crit_exc:
                        c_err = f"{type(crit_exc).__name__}: {crit_exc}"
                        c_call_id = getattr(crit_exc, "llm_call_id", None)
                        upd_tf: dict[str, Any] = {
                            "status": "failed",
                            "finished_at": utc_now_iso(),
                            "duration_sec": round(time.monotonic() - t_c0, 2),
                            "iter_id": iter_id,
                            "detail": "Analysis failed after retries (continuing archive)",
                            "error_text": c_err[:500],
                        }
                        if c_call_id is not None:
                            upd_tf["llm_call_id"] = c_call_id
                        self.db.update_campaign_job(s_jid, **upd_tf)
                        active_job_id = None
                        await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": s_jid, "status": "failed"})
                        await self._log_activity(
                            campaign_id,
                            f"Training Analysis: Frame #{iter_id} failed ({c_err[:160]}) — continuing",
                            phase="phase_c_score",
                            level="warn",
                        )
                        continue
                    c_trace = crit.pop("_trace", None) or {}
                    util = compute_soft_veto_utility(
                        crit["rubric"],
                        a_weights,
                        taus=taus,
                        beta_veto=hp["veto_softmin_beta"],
                    )
                    eff = compute_effective_utility(
                        u_vlm=util.u_vlm,
                        human_rating=None,
                        tags=crit.get("detected_tags") or [],
                        cal_model=cal_model,
                        lambda_h=0.0,
                        phi_defect=hp["defect_penalty_unit"],
                        phi_cap=hp["defect_penalty_cap"],
                    )
                    rt = dict(cur_rec.get("raw_trace") or {})
                    rt["phase_c_critic"] = c_trace
                    self.db.update_iteration(
                        iter_id,
                        rubric=crit["rubric"],
                        base_weighted_sum=util.base_weighted_sum,
                        veto_multiplier=util.veto_multiplier,
                        vlm_utility=util.u_vlm,
                        vlm_adherence=util.u_adherence,
                        vlm_aesthetic=util.u_aesthetic,
                        valid_rubric=1 if util.valid_rubric else 0,
                        vlm_critique=crit["critique"],
                        tags=crit.get("detected_tags") or [],
                        q_raw=eff.q_raw,
                        exec_effective_q=eff.effective_q,
                        effective_q=eff.effective_q,
                        raw_trace=rt,
                    )
                    c_dur = round(time.monotonic() - t_c0, 2)
                    self._phase_timings[campaign_id]["phase_c"].append(c_dur)
                    self.db.update_campaign_job(
                        s_jid,
                        status="done",
                        finished_at=utc_now_iso(),
                        duration_sec=c_dur,
                        iter_id=iter_id,
                        llm_call_id=c_trace.get("llm_call_id"),
                        detail=f"Q={round(eff.effective_q * 100)}%",
                    )
                    active_job_id = None
                    await self.bus.publish("job_update", {"campaign_id": campaign_id, "job_id": s_jid, "status": "done"})
                    await self._set_live_state(campaign_id, wave_critiqued=idx)

                await asyncio.to_thread(vram.release_vlm_vram)

            for ckpt in (checkpoints_seen or {camp.get("checkpoint") or ""}):
                self.recompute_materialized_lora_stats(ckpt, catalog=catalog)

            self.db.update_wave(wave_id, phase="completed", finished_at=utc_now_iso())
            final_status = "cancelled" if campaign_id in self._cancelled else "completed"
            detail_msg = f"Training import {final_status} ({len(imported_records)} archive images analyzed)"
            self.db.update_campaign(campaign_id, status=final_status, status_detail=detail_msg)
            await self.bus.publish("job_update", {"campaign_id": campaign_id, "status": final_status})
            await self.bus.publish("campaign_finished", {"campaign_id": campaign_id, "status": final_status, "rendered": len(imported_records)})
        except asyncio.CancelledError:
            self._cancelled.add(campaign_id)
            self.db.update_campaign(campaign_id, status="cancelled", status_detail="Training import stopped by user")
            self.db.mark_remaining_jobs(campaign_id, ("queued", "running"), "cancelled", detail="Stopped by user")
            await asyncio.to_thread(vram.release_vlm_vram)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if active_job_id is not None:
                self.db.update_campaign_job(active_job_id, status="failed", finished_at=utc_now_iso(), error_text=err_msg[:500])
            self.db.mark_remaining_jobs(campaign_id, ("queued", "running"), "skipped", detail="Aborted due to error")
            self.db.update_campaign(campaign_id, status="error", status_detail="Training import failed", last_error=err_msg[:600])
            try:
                await asyncio.to_thread(vram.release_vlm_vram)
            except Exception:
                pass
            await self.bus.publish("campaign_error", {"campaign_id": campaign_id, "error": err_msg})
        finally:
            self._live_state.pop(campaign_id, None)
            self._tasks.pop(campaign_id, None)
            self._cancelled.discard(campaign_id)
            self._paused.discard(campaign_id)
