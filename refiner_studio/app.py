"""FastAPI server, REST endpoints, SSE progress stream, and static Studio UI host."""

from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .campaign_runner import CampaignManager, EventBus, analyze_campaign_trends, compute_mutation_diff
from .catalog import (
    build_merged_catalog,
    export_learned_to_my_lora_notes,
    load_lora_catalog_editor,
    save_lora_catalog_edits,
)
from .comfy_client import (
    create_campaign_run_dir,
    promote_iteration_to_winner,
    read_png_provenance,
    scan_comfy_archive_folder,
)
from .config import (
    AXES,
    AXIS_LABELS,
    BRIEF_DOMAINS,
    DATA_DIR,
    DEFAULT_MUTATION_GUARDRAILS,
    DEFAULT_PLANNER_GGUF,
    DEFAULT_RUN_PRESETS,
    DEFAULT_VLM_GGUF,
    FORMULA_VERSION,
    HYPERPARAM_SPECS,
    PACKAGE_DIR,
    PROFILE_SETTING_KEYS,
    REPO_ROOT,
    RESOLUTION_PRESETS,
    RUNS_DIR,
    TAG_TAXONOMY,
    VRAM_MODES,
    activate_profile,
    default_hyperparams,
    delete_custom_run_preset,
    delete_profile,
    ensure_data_dirs,
    ensure_default_profile,
    format_brief_from_constraints,
    get_effective_run_presets,
    list_profiles,
    load_profile,
    load_runtime_settings,
    normalize_rubric_weights,
    sanitize_brief_constraints,
    sanitize_hyperparams,
    save_profile,
    upsert_custom_run_preset,
    validate_profile_dependencies,
)
from .db import RefinerDB
from .math_engine import (
    build_learning_curves,
    compute_lora_posteriors,
    compute_soft_veto_utility,
)
from .skill_learner import (
    SKILL_BACKUPS_DIR,
    SKILL_MD_BUDGET,
    SKILL_REF_BUDGET,
    apply_structured_skill_patch,
    backup_and_write_skill,
    build_unified_diff,
    list_editable_skill_files,
    list_skill_backups,
    resolve_safe_skill_path,
    revert_skill_backup,
    validate_skill_markdown,
)
from .vlm_client import VLMClient
from .vram_orchestrator import VRAMOrchestrator

STATIC_DIR = PACKAGE_DIR / "static"


class CampaignCreateRequest(BaseModel):
    title: str = Field(default="Krea 2 Refinement Campaign")
    mode: str = Field(default="batch_wave")  # "interactive" | "batch_wave"
    brief_domain: str = Field(default="general")
    briefs: list[str] = Field(default_factory=list)
    brief_constraints: dict[str, Any] = Field(default_factory=dict)
    wave_size: int = Field(default=10, ge=1, le=50)
    max_waves: int = Field(default=5, ge=1, le=20)
    target_images: int = Field(default=50, ge=1, le=250)
    checkpoint: str = Field(default="Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors")
    planner_model: str = Field(default=str(DEFAULT_PLANNER_GGUF))
    vlm_model: str = Field(default=str(DEFAULT_VLM_GGUF))
    vram_mode: str = Field(default="ram_warm_ping_pong")
    pinned_loras: list[str] = Field(default_factory=list)
    banned_loras: list[str] = Field(default_factory=list)
    reference_image_path: str = Field(default="")
    run_preset: str = Field(default="")
    skip_critic: bool = Field(default=False)
    mutation_guardrails: dict[str, bool] = Field(default_factory=lambda: dict(DEFAULT_MUTATION_GUARDRAILS))
    auto_start: bool = Field(default=True)


class NudgeRequest(BaseModel):
    instruction: str = Field(min_length=1)


class CampaignSteerContinueRequest(BaseModel):
    instruction: str = Field(default="")
    from_iter_id: int | None = None
    variants: int = Field(default=1, ge=1, le=10)
    waves: int = Field(default=1, ge=1, le=20)
    lock_seed: bool | None = None
    skip_critic: bool | None = None
    keep_sections: list[str] = Field(default_factory=list)
    change_sections: list[str] = Field(default_factory=list)
    inject_loras: dict[str, float] | list[str] = Field(default_factory=dict)
    auto_start: bool = Field(default=True)


class CampaignForkRequest(BaseModel):
    title: str | None = None
    from_iter_id: int | None = None
    lock_seed: bool = False
    briefs: list[str] | None = None
    mode: str | None = None
    brief_domain: str | None = None
    wave_size: int | None = Field(default=None, ge=1, le=50)
    max_waves: int | None = Field(default=None, ge=1, le=20)
    target_images: int | None = Field(default=None, ge=1, le=250)
    checkpoint: str | None = None
    planner_model: str | None = None
    vlm_model: str | None = None
    vram_mode: str | None = None
    pinned_loras: list[str] | None = None
    banned_loras: list[str] | None = None
    run_preset: str | None = None
    skip_critic: bool | None = None
    auto_start: bool = True


class RunPresetSaveRequest(BaseModel):
    id: str = Field(default="")
    label: str = Field(min_length=1, max_length=48)
    description: str = Field(default="", max_length=180)
    mode: str = Field(default="batch_wave")
    wave_size: int = Field(default=5, ge=1, le=50)
    max_waves: int = Field(default=2, ge=1, le=20)
    target_images: int = Field(default=10, ge=1, le=250)
    vram_mode: str = Field(default="wave_ping_pong")
    skip_critic: bool = Field(default=False)
    next_preset_id: str = Field(default="")


class CampaignPromoteRequest(BaseModel):
    target_preset_id: str = Field(min_length=1)
    from_iter_id: int | None = None
    lock_seed: bool = False
    pin_frame_loras: bool = False
    title: str | None = None
    auto_start: bool = True


class TrainingScanRequest(BaseModel):
    folder: str = Field(min_length=1)
    checkpoint_filter: str = Field(default="krea")
    recursive: bool = Field(default=True)
    max_images: int = Field(default=200, ge=1, le=1000)


class TrainingImportRequest(BaseModel):
    folder: str = Field(min_length=1)
    title: str = Field(default="")
    brief_domain: str = Field(default="general")
    checkpoint_filter: str = Field(default="krea")
    recursive: bool = Field(default=True)
    max_images: int = Field(default=50, ge=1, le=500)
    vlm_model: str = Field(default="")
    run_vlm_scoring: bool = Field(default=True)
    auto_start: bool = Field(default=True)


class ReviewItem(BaseModel):
    iter_id: int
    human_rating: int | None = Field(default=None, ge=1, le=10)
    human_adherence: int | None = Field(default=None, ge=0, le=2)
    tags: list[str] = Field(default_factory=list)
    human_notes: str = Field(default="")


class ReviewSubmitRequest(BaseModel):
    reviews: list[ReviewItem] = Field(min_length=1)


class DirectedPivotRequest(BaseModel):
    from_iter_id: int
    instruction: str = Field(min_length=1)
    title: str = Field(default="")
    variants: int = Field(default=2, ge=1, le=10)
    max_waves: int = Field(default=2, ge=1, le=20)
    lock_seed: bool | None = None
    keep_sections: list[str] = Field(default_factory=list)
    change_sections: list[str] = Field(default_factory=list)
    inject_loras: dict[str, float] | list[str] = Field(default_factory=dict)
    skip_critic: bool = Field(default=False)
    auto_start: bool = Field(default=True)


class RoundNextRequest(BaseModel):
    title: str = Field(default="Round R+1 Evolution")
    parent_iter_ids: list[int] = Field(min_length=1)
    variants_per_parent: int = Field(default=2, ge=1, le=5)
    fresh_explore_count: int = Field(default=4, ge=0, le=20)
    wave_size: int = Field(default=10, ge=1, le=50)
    max_waves: int = Field(default=3, ge=1, le=10)
    vlm_model: str = Field(default=str(DEFAULT_VLM_GGUF))
    vram_mode: str = Field(default="wave_ping_pong")
    auto_start: bool = Field(default=True)


class HyperparamsUpdateRequest(BaseModel):
    params: dict[str, float]


class NoiseCalibrateRequest(BaseModel):
    iter_ids: list[int] = Field(default_factory=list)
    repeats: int = Field(default=3, ge=2, le=5)


class ProfileSaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default="")
    settings: dict[str, Any] = Field(default_factory=dict)
    activate: bool = Field(default=True)


class ProfileValidateRequest(BaseModel):
    settings: dict[str, Any] = Field(default_factory=dict)
    check_comfy: bool = Field(default=True)


class ProfileImportRequest(BaseModel):
    name: str | None = None
    profile_json: dict[str, Any]
    activate: bool = Field(default=True)


class SkillLearnProposeRequest(BaseModel):
    target_rel: str = Field(default="SKILL.md")
    human_feedback: str = Field(min_length=2)
    campaign_id: int | None = None
    iter_ids: list[int] = Field(default_factory=list)
    include_recent_rated: bool = Field(default=True)
    planner_model: str | None = None


class SkillLearnApplyRequest(BaseModel):
    target_rel: str = Field(default="SKILL.md")
    proposed_content: str = Field(min_length=10)
    reason: str = Field(default="")


class SkillLearnRevertRequest(BaseModel):
    backup_id: str = Field(min_length=1)


class LoraCatalogEditItem(BaseModel):
    lora_path: str = Field(min_length=1)
    category: str | None = None
    triggers: list[str] | str | None = None
    strength: str | None = None
    w_min: float | None = None
    w_max: float | None = None
    prior_w: float | None = None
    notes: str | None = None
    ignore: bool | None = None


class CampaignBulkDeleteRequest(BaseModel):
    campaign_ids: list[int] = Field(default_factory=list)
    delete_files: bool = Field(default=True)


class CampaignPruneRequest(BaseModel):
    include_failed: bool = Field(default=True)
    include_cancelled: bool = Field(default=True)
    delete_files: bool = Field(default=True)
    dry_run: bool = Field(default=False)


class LoraCatalogSaveRequest(BaseModel):
    edits: list[LoraCatalogEditItem] = Field(min_length=1)


def create_app(
    db_path: Path | str | None = None,
    profiles_dir: Path | str | None = None,
    skill_backups_dir: Path | str | None = None,
    runs_dir: Path | str | None = None,
) -> FastAPI:
    ensure_data_dirs()
    p_dir = Path(profiles_dir) if profiles_dir is not None else None
    a_file = (p_dir.parent / "active_profile.json") if p_dir is not None else None
    b_dir = Path(skill_backups_dir) if skill_backups_dir is not None else SKILL_BACKUPS_DIR
    if runs_dir is not None:
        r_dir = Path(runs_dir)
    elif db_path is not None:
        r_dir = Path(db_path).parent / "runs"
    else:
        r_dir = RUNS_DIR
    r_dir.mkdir(parents=True, exist_ok=True)
    ensure_default_profile(profiles_dir=p_dir, active_file=a_file)
    app = FastAPI(title="T2I Self-Improving Refinement Studio", version=FORMULA_VERSION)
    db = RefinerDB(db_path=db_path)
    bus = EventBus()
    vram = VRAMOrchestrator()
    vram.reload_settings(load_runtime_settings(profiles_dir=p_dir, active_file=a_file))
    manager = CampaignManager(db=db, bus=bus, vram=vram, runs_dir=r_dir)
    manager.settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)

    app.state.db = db
    app.state.bus = bus
    app.state.vram = vram
    app.state.manager = manager
    app.state.profiles_dir = p_dir
    app.state.skill_backups_dir = b_dir
    app.state.runs_dir = r_dir

    @app.on_event("shutdown")
    async def _on_shutdown() -> None:
        vram.shutdown_all()

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def _static_revalidation_headers(request: Request, call_next):
        resp = await call_next(request)
        path = request.url.path
        if path.startswith("/static/js/") or path == "/static/styles.css":
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    def _require_no_active_campaign(exclude_id: int | None = None) -> None:
        active = [cid for cid in manager.get_active_campaign_ids() if cid != exclude_id]
        if active:
            raise HTTPException(
                status_code=409,
                detail=f"Campaign #{active[0]} is already running. Stop it before starting another campaign.",
            )

    @app.api_route("/favicon.ico", methods=["GET", "HEAD"])
    async def favicon() -> Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" rx="7" fill="#0f172a"/>'
            '<circle cx="16" cy="16" r="8" fill="#4f8cff"/>'
            '<circle cx="16" cy="16" r="3.5" fill="#10b981"/>'
            '</svg>'
        )
        return Response(content=svg, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        idx_file = STATIC_DIR / "index.html"
        if not idx_file.is_file():
            return HTMLResponse("<h1>Refiner Studio UI missing</h1>", status_code=500)
        return HTMLResponse(idx_file.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    @app.get("/guide", response_class=HTMLResponse)
    async def user_guide() -> HTMLResponse:
        guide_file = REPO_ROOT / "docs" / "user_guide.html"
        if not guide_file.is_file():
            return HTMLResponse(
                "<h1>User Guide Not Built Yet</h1><p>Expected at <code>docs/user_guide.html</code>.</p>",
                status_code=404,
            )
        return HTMLResponse(guide_file.read_text(encoding="utf-8"))

    # --- System & Health ---

    @app.get("/api/health")
    async def api_health(include_models: bool = Query(default=True)) -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        if include_models:
            gpu, comfy, llama, local_models = await asyncio.gather(
                asyncio.to_thread(vram.get_gpu_stats),
                asyncio.to_thread(vram.check_comfy_health),
                asyncio.to_thread(vram.check_llama_health),
                asyncio.to_thread(vram.list_local_models),
            )
        else:
            gpu, comfy, llama = await asyncio.gather(
                asyncio.to_thread(vram.get_gpu_stats),
                asyncio.to_thread(vram.check_comfy_health),
                asyncio.to_thread(vram.check_llama_health),
            )
            local_models = None
        out = {
            "version": FORMULA_VERSION,
            "gpu": gpu,
            "comfy": comfy,
            "llama": llama,
            "settings": {
                "active_profile": settings.get("active_profile", "default"),
                "comfy_url": settings["comfy_url"],
                "llama_server_exe": settings["llama_server_exe"],
                "llama_server_url": settings["llama_server_url"],
                "llama_port": settings["llama_port"],
                "embed_port": settings["embed_port"],
                "llama_ctx_size": settings.get("llama_ctx_size", 32768),
                "llama_extra_flags": settings.get("llama_extra_flags", ""),
                "models_root": settings["models_root"],
                "planner_model": settings["planner_model"],
                "vlm_model": settings["vlm_model"],
                "vlm_mmproj_path": settings["vlm_mmproj_path"],
                "embed_model": settings["embed_model"],
                "vram_mode": settings["vram_mode"],
                "default_checkpoint": settings.get("default_checkpoint", ""),
            },
            "meta": {
                "axes": list(AXES),
                "axis_labels": AXIS_LABELS,
                "brief_domains": list(BRIEF_DOMAINS),
                "vram_modes": list(VRAM_MODES),
                "tag_taxonomy": TAG_TAXONOMY,
                "resolution_presets": RESOLUTION_PRESETS,
                "profile_keys": list(PROFILE_SETTING_KEYS),
                "run_presets": get_effective_run_presets(settings),
            },
        }
        if include_models and local_models is not None:
            out["local_models"] = local_models
        return out

    # --- Settings Profiles & Dependency Validation ---

    @app.get("/api/profiles")
    async def api_list_profiles(check_comfy: bool = Query(default=True)) -> dict[str, Any]:
        data = list_profiles(profiles_dir=p_dir, active_file=a_file)
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        data["validation"] = await asyncio.to_thread(validate_profile_dependencies, runtime, check_comfy=check_comfy)
        return data

    @app.post("/api/profiles")
    async def api_save_profile(req: ProfileSaveRequest) -> dict[str, Any]:
        saved = save_profile(
            name=req.name,
            settings=req.settings,
            description=req.description,
            activate=req.activate,
            profiles_dir=p_dir,
            active_file=a_file,
        )
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        if req.activate:
            vram.reload_settings(runtime)
            manager.settings = runtime
        data = list_profiles(profiles_dir=p_dir, active_file=a_file)
        data["saved_profile"] = saved
        data["validation"], data["local_models"] = await asyncio.gather(
            asyncio.to_thread(validate_profile_dependencies, saved["settings"], check_comfy=True),
            asyncio.to_thread(vram.list_local_models),
        )
        return data

    @app.post("/api/profiles/validate")
    async def api_validate_profile(req: ProfileValidateRequest) -> dict[str, Any]:
        base = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        merged = {**base, **(req.settings or {})}
        validation = await asyncio.to_thread(validate_profile_dependencies, merged, check_comfy=req.check_comfy)
        return {"validation": validation}

    @app.post("/api/profiles/{profile_name}/activate")
    async def api_activate_profile(profile_name: str) -> dict[str, Any]:
        try:
            prof = activate_profile(profile_name, profiles_dir=p_dir, active_file=a_file)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        vram.reload_settings(runtime)
        manager.settings = runtime
        data = list_profiles(profiles_dir=p_dir, active_file=a_file)
        data["activated"] = prof
        data["validation"], data["local_models"] = await asyncio.gather(
            asyncio.to_thread(validate_profile_dependencies, runtime, check_comfy=True),
            asyncio.to_thread(vram.list_local_models),
        )
        return data

    @app.get("/api/profiles/{profile_name}/export")
    async def api_export_profile(profile_name: str) -> JSONResponse:
        try:
            prof = load_profile(profile_name, profiles_dir=p_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return JSONResponse(
            content={
                "name": prof["name"],
                "display_name": prof["display_name"],
                "description": prof["description"],
                "updated_at": prof["updated_at"],
                "settings": prof["settings"],
            },
            headers={"Content-Disposition": f'attachment; filename="refiner-profile-{prof["name"]}.json"'},
        )

    @app.post("/api/profiles/import")
    async def api_import_profile(req: ProfileImportRequest) -> dict[str, Any]:
        raw = req.profile_json or {}
        name = (req.name or raw.get("name") or raw.get("display_name") or "imported").strip()
        desc = str(raw.get("description") or "Imported portable profile")
        settings = raw.get("settings") if isinstance(raw.get("settings"), dict) else raw
        saved = save_profile(
            name=name,
            settings=settings,
            description=desc,
            activate=req.activate,
            profiles_dir=p_dir,
            active_file=a_file,
        )
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        if req.activate:
            vram.reload_settings(runtime)
            manager.settings = runtime
        data = list_profiles(profiles_dir=p_dir, active_file=a_file)
        data["saved_profile"] = saved
        data["validation"], data["local_models"] = await asyncio.gather(
            asyncio.to_thread(validate_profile_dependencies, saved["settings"], check_comfy=True),
            asyncio.to_thread(vram.list_local_models),
        )
        return data

    @app.delete("/api/profiles/{profile_name}")
    async def api_delete_profile(profile_name: str) -> dict[str, Any]:
        try:
            res = delete_profile(profile_name, profiles_dir=p_dir, active_file=a_file)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        vram.reload_settings(runtime)
        manager.settings = runtime
        data = list_profiles(profiles_dir=p_dir, active_file=a_file)
        data["deleted"] = res["deleted"]
        data["validation"] = await asyncio.to_thread(validate_profile_dependencies, runtime, check_comfy=True)
        return data

    # --- Staged Run Presets (Built-in + Profile-Persisted Custom Presets) ---

    @app.get("/api/run-presets")
    async def api_list_run_presets() -> dict[str, Any]:
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        return {
            "active_profile": runtime.get("active_profile", "default"),
            "run_presets": get_effective_run_presets(runtime),
            "builtin_ids": [p["id"] for p in DEFAULT_RUN_PRESETS],
        }

    @app.post("/api/run-presets")
    async def api_save_run_preset(req: RunPresetSaveRequest) -> dict[str, Any]:
        try:
            saved = upsert_custom_run_preset(
                req.model_dump(),
                profiles_dir=p_dir,
                active_file=a_file,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        manager.settings = runtime
        return {
            "saved_preset": saved,
            "active_profile": runtime.get("active_profile", "default"),
            "run_presets": get_effective_run_presets(runtime),
        }

    @app.delete("/api/run-presets/{preset_id}")
    async def api_delete_run_preset(preset_id: str) -> dict[str, Any]:
        try:
            res = delete_custom_run_preset(preset_id, profiles_dir=p_dir, active_file=a_file)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        manager.settings = runtime
        return {
            "deleted": res["deleted"],
            "active_profile": runtime.get("active_profile", "default"),
            "run_presets": get_effective_run_presets(runtime),
        }

    @app.post("/api/system/free-vram")
    async def api_free_vram() -> dict[str, Any]:
        vlm_res, comfy_res, gpu = await asyncio.gather(
            asyncio.to_thread(vram.release_vlm_vram, "wave_ping_pong"),
            asyncio.to_thread(vram.release_comfy_vram, "wave_ping_pong"),
            asyncio.to_thread(vram.get_gpu_stats),
        )
        return {
            "vlm": vlm_res,
            "comfy": comfy_res,
            "gpu": gpu,
        }

    @app.get("/api/system/live-status")
    async def api_live_status(campaign_id: int | None = Query(default=None)) -> dict[str, Any]:
        return manager.get_live_status(campaign_id=campaign_id)

    @app.get("/api/system/prompt-skill")
    async def api_prompt_skill(brief_domain: str = Query(default="general")) -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        vlm = VLMClient(skill_dir=settings["krea_skill_dir"])
        skill_info = vlm.describe_skill_injection(brief_domain=brief_domain)
        cat = build_merged_catalog(probe_comfy=False)
        loras = cat.get("loras") or []
        skill_info["lora_catalog_summary"] = {
            "total_loras": len(loras),
            "phase_a_menu_cap": 32,
            "phase_c_menu_cap": 24,
            "sample_menu_preview": vlm._format_compact_lora_menu(loras, max_items=6),
        }
        return skill_info

    # --- Wire-Level Raw SLM I/O Calls (Section 8) ---

    @app.get("/api/llm-calls")
    async def api_list_llm_calls(
        campaign_id: int | None = Query(default=None),
        phase: str = Query(default=""),
        status: str = Query(default=""),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        calls = db.list_llm_calls(
            campaign_id=campaign_id,
            phase=phase.strip() or None,
            status=status.strip() or None,
            limit=limit,
        )
        return {"calls": calls, "count": len(calls)}

    @app.get("/api/llm-calls/{call_id}")
    async def api_get_llm_call(call_id: int) -> dict[str, Any]:
        rec = db.get_llm_call(call_id)
        if not rec:
            raise HTTPException(status_code=404, detail="LLM call log not found")
        return rec

    @app.get("/api/llm-calls/{call_id}/download")
    async def api_download_llm_call(call_id: int) -> JSONResponse:
        rec = db.get_llm_call(call_id)
        if not rec:
            raise HTTPException(status_code=404, detail="LLM call log not found")
        return JSONResponse(
            content=rec,
            headers={"Content-Disposition": f'attachment; filename="llm_call_{call_id}.json"'},
        )

    # --- Human-in-the-Loop Skill Learning (Section 7) ---

    @app.get("/api/skill/files")
    async def api_skill_files() -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        skill_dir = settings["krea_skill_dir"]
        return {
            "skill_dir": skill_dir,
            "files": list_editable_skill_files(skill_dir),
            "backups": list_skill_backups(b_dir),
        }

    @app.post("/api/skill/learn/propose")
    async def api_skill_learn_propose(req: SkillLearnProposeRequest) -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        skill_dir = settings["krea_skill_dir"]
        try:
            target_path = resolve_safe_skill_path(skill_dir, req.target_rel)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not target_path.is_file():
            raise HTTPException(status_code=404, detail=f"Skill file not found: {target_path}")

        original_text = target_path.read_text(encoding="utf-8", errors="replace")
        budget = SKILL_MD_BUDGET if req.target_rel == "SKILL.md" else SKILL_REF_BUDGET

        evidence: list[dict[str, Any]] = []
        for iid in req.iter_ids[:6]:
            it = db.get_iteration(iid)
            if it:
                evidence.append(it)
        if not evidence and req.include_recent_rated:
            evidence = db.list_iterations(campaign_id=req.campaign_id, only_reviewed=True, limit=6)
            if not evidence and req.campaign_id is not None:
                evidence = db.list_iterations(campaign_id=req.campaign_id, limit=4)

        planner_model = req.planner_model or settings["planner_model"]
        vlm = VLMClient(
            llama_server_url=settings["llama_server_url"],
            planner_model=planner_model,
            vlm_model=settings["vlm_model"],
            skill_dir=skill_dir,
            call_logger=manager.make_llm_call_logger(req.campaign_id),
        )
        vlm.call_context = {
            "campaign_id": req.campaign_id,
            "wave_index": None,
            "iter_id": req.iter_ids[0] if req.iter_ids else None,
            "lineage_id": "skill_learn",
            "phase": "skill_learn",
        }
        try:
            llama_health = vram.check_llama_health()
            if not llama_health.get("online"):
                await asyncio.to_thread(vram.ensure_llm_loaded, planner_model, False)
            res = await vlm.propose_skill_update(
                target_rel=req.target_rel,
                current_text=original_text,
                human_feedback=req.human_feedback,
                evidence_items=evidence,
                injection_budget=budget,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"SLM skill proposal failed: {exc} (llm_call_id={getattr(exc, 'llm_call_id', None)})",
            )

        proposed_text = apply_structured_skill_patch(original_text, res, target_rel=req.target_rel)
        validation = validate_skill_markdown(req.target_rel, proposed_text, original_text)
        diff_text = build_unified_diff(original_text, proposed_text, req.target_rel)
        trace = res.get("_trace") or {}
        return {
            "target_rel": req.target_rel,
            "summary": res["summary"],
            "rationale": res["rationale"],
            "action": res["action"],
            "new_rule_text": res["new_rule_text"],
            "original_text": original_text,
            "proposed_text": proposed_text,
            "diff": diff_text,
            "validation": validation,
            "llm_call_id": trace.get("llm_call_id"),
            "backups": list_skill_backups(b_dir),
        }

    @app.post("/api/skill/learn/apply")
    async def api_skill_learn_apply(req: SkillLearnApplyRequest) -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        skill_dir = settings["krea_skill_dir"]
        try:
            result = backup_and_write_skill(
                skill_dir=skill_dir,
                target_rel=req.target_rel,
                new_content=req.proposed_content,
                backups_dir=b_dir,
                reason=req.reason,
            )
            result["files"] = list_editable_skill_files(skill_dir)
            result["backups"] = list_skill_backups(b_dir)
            return result
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/skill/learn/revert")
    async def api_skill_learn_revert(req: SkillLearnRevertRequest) -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        skill_dir = settings["krea_skill_dir"]
        try:
            res = revert_skill_backup(req.backup_id, skill_dir=skill_dir, backups_dir=b_dir)
            res["files"] = list_editable_skill_files(skill_dir)
            res["backups"] = list_skill_backups(b_dir)
            return res
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Live Catalog ---

    @app.get("/api/catalog")
    async def api_catalog(probe_comfy: bool = Query(default=True), checkpoint: str = Query(default="")) -> dict[str, Any]:
        post_map = {p["lora_path"]: p for p in db.get_lora_posteriors(checkpoint or None)}
        pair_stats = db.get_lora_pair_stats(checkpoint or None)
        return await asyncio.to_thread(build_merged_catalog, posteriors=post_map, clash_stats=pair_stats, probe_comfy=probe_comfy)

    @app.post("/api/catalog/export-notes")
    async def api_export_notes(checkpoint: str = Query(default=""), min_samples: int = Query(default=3, ge=1)) -> dict[str, Any]:
        settings = load_runtime_settings()
        posts = db.get_lora_posteriors(checkpoint or None)
        pairs = db.get_lora_pair_stats(checkpoint or None)
        return export_learned_to_my_lora_notes(posts, pairs, settings["lora_notes_path"], min_samples=min_samples)

    @app.get("/api/catalog/editor")
    async def api_catalog_editor() -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        return load_lora_catalog_editor(settings["krea_loras_md"], settings["lora_notes_path"])

    @app.put("/api/catalog/editor")
    async def api_catalog_editor_save(req: LoraCatalogSaveRequest) -> dict[str, Any]:
        settings = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        try:
            payload = save_lora_catalog_edits(
                [item.model_dump(exclude_unset=True) for item in req.edits],
                md_path=settings["krea_loras_md"],
                notes_path=settings["lora_notes_path"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return payload

    # --- Campaigns & Live SSE ---

    @app.get("/api/campaigns")
    async def api_list_campaigns() -> dict[str, Any]:
        camps = db.list_campaigns(limit=200)
        live = manager.get_live_status()
        live_map = live.get("campaigns") or {}
        active_set = set(live.get("active_campaign_ids") or [])
        disk_sizes = await asyncio.to_thread(
            lambda: [manager.compute_run_dir_size(c.get("run_dir") or "") for c in camps]
        )
        for c, sz in zip(camps, disk_sizes):
            cid = c["id"]
            c["is_live"] = cid in active_set
            c["live_status"] = live_map.get(str(cid))
            c["disk_bytes"] = sz
        return {"campaigns": camps, "active_campaign_ids": list(active_set)}

    @app.post("/api/campaigns/delete-preview")
    async def api_campaigns_delete_preview(req: CampaignBulkDeleteRequest) -> dict[str, Any]:
        return await asyncio.to_thread(manager.preview_campaign_deletion, req.campaign_ids)

    @app.post("/api/campaigns/bulk-delete")
    async def api_campaigns_bulk_delete(req: CampaignBulkDeleteRequest) -> dict[str, Any]:
        if not req.campaign_ids:
            raise HTTPException(status_code=400, detail="Provide at least one campaign_id to delete.")
        try:
            res = await asyncio.to_thread(
                manager.delete_campaigns_safe,
                req.campaign_ids,
                req.delete_files,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        await bus.publish("campaigns_deleted", {"deleted_ids": res["deleted_ids"]})
        return res

    @app.post("/api/campaigns/prune-empty")
    async def api_campaigns_prune_empty(req: CampaignPruneRequest) -> dict[str, Any]:
        cands = await asyncio.to_thread(
            manager.find_prune_candidates,
            req.include_failed,
            req.include_cancelled,
        )
        if req.dry_run:
            preview = await asyncio.to_thread(manager.preview_campaign_deletion, cands)
            return {"dry_run": True, **preview}
        if not cands:
            return {
                "dry_run": False,
                "deleted_ids": [],
                "detached_children": [],
                "deleted_iterations": 0,
                "freed_bytes": 0,
                "deleted_dirs": [],
                "skipped_dirs": [],
            }
        try:
            res = await asyncio.to_thread(
                manager.delete_campaigns_safe,
                cands,
                req.delete_files,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        await bus.publish("campaigns_deleted", {"deleted_ids": res["deleted_ids"]})
        return {"dry_run": False, **res}

    @app.delete("/api/campaigns/{campaign_id}")
    async def api_delete_campaign(
        campaign_id: int,
        delete_files: bool = Query(default=True),
    ) -> dict[str, Any]:
        if not db.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        try:
            res = await asyncio.to_thread(
                manager.delete_campaigns_safe,
                [campaign_id],
                delete_files,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        await bus.publish("campaigns_deleted", {"deleted_ids": res["deleted_ids"]})
        return res

    @app.post("/api/campaigns")
    async def api_create_campaign(req: CampaignCreateRequest) -> dict[str, Any]:
        clean_constraints = sanitize_brief_constraints(req.brief_constraints)
        clean_briefs = [b.strip() for b in (req.briefs or []) if b.strip()]
        if not clean_briefs and clean_constraints:
            synth = format_brief_from_constraints(clean_constraints)
            if synth:
                clean_briefs = [synth]
        if not clean_briefs:
            raise HTTPException(status_code=400, detail="At least one non-empty brief or structured field set is required.")
        if req.auto_start:
            _require_no_active_campaign()
        run_dir = create_campaign_run_dir(req.title, base_dir=r_dir)
        wave_size = 1 if req.mode == "interactive" else req.wave_size
        target_images = req.max_waves if req.mode == "interactive" else req.target_images
        cid = db.create_campaign({
            "title": req.title,
            "mode": req.mode,
            "brief_domain": req.brief_domain if req.brief_domain in BRIEF_DOMAINS else "general",
            "briefs": clean_briefs,
            "brief_constraints": clean_constraints,
            "wave_size": wave_size,
            "max_waves": req.max_waves,
            "target_images": target_images,
            "checkpoint": req.checkpoint,
            "planner_model": req.planner_model,
            "vlm_model": req.vlm_model,
            "vram_mode": req.vram_mode if req.vram_mode in VRAM_MODES else "wave_ping_pong",
            "pinned_loras": req.pinned_loras,
            "banned_loras": req.banned_loras,
            "reference_image_path": req.reference_image_path,
            "run_preset": req.run_preset,
            "skip_critic": req.skip_critic,
            "mutation_guardrails": {**DEFAULT_MUTATION_GUARDRAILS, **(req.mutation_guardrails or {})},
            "run_dir": str(run_dir),
            "status": "queued",
        })
        if req.auto_start:
            manager.start_campaign_background(cid)
        return {"campaign_id": cid, "run_dir": str(run_dir), "campaign": db.get_campaign(cid)}

    @app.get("/api/campaigns/{campaign_id}/iterations")
    async def api_campaign_iterations(campaign_id: int) -> dict[str, Any]:
        camp = db.get_campaign(campaign_id)
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        live = manager.get_live_status(campaign_id=campaign_id)
        camp["is_live"] = campaign_id in (live.get("active_campaign_ids") or [])
        camp["live_status"] = (live.get("campaigns") or {}).get(str(campaign_id))
        iters = db.list_iterations(campaign_id=campaign_id, limit=500)
        ordered = list(reversed(iters))
        by_id = {it["id"]: it for it in ordered}
        for it in ordered:
            pid = it.get("parent_iter_id")
            if pid:
                parent = by_id.get(pid) or db.get_iteration(pid)
                it["mutation_diff"] = compute_mutation_diff(parent, it)
            else:
                it["mutation_diff"] = None
        return {"campaign": camp, "iterations": ordered}

    @app.get("/api/campaigns/{campaign_id}/jobs")
    async def api_campaign_jobs(campaign_id: int) -> dict[str, Any]:
        camp = db.get_campaign(campaign_id)
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        return manager.get_campaign_jobs_with_eta(campaign_id)

    @app.get("/api/campaigns/{campaign_id}/trends")
    async def api_campaign_trends(campaign_id: int) -> dict[str, Any]:
        camp = db.get_campaign(campaign_id)
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        iters = db.list_iterations(campaign_id=campaign_id, limit=500)
        report = analyze_campaign_trends(iters)
        return {"campaign_id": campaign_id, "title": camp.get("title", ""), **report}

    # --- Section 15: Training-Only Historical ComfyUI Archive Import ---

    def _existing_import_hashes() -> set[str]:
        hashes: set[str] = set()
        for it in db.list_iterations(limit=2000):
            ra = it.get("retrieval_audit") or {}
            if isinstance(ra, dict) and ra.get("file_hash"):
                hashes.add(str(ra["file_hash"]))
        return hashes

    @app.post("/api/training/scan")
    async def api_training_scan(req: TrainingScanRequest) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(
                scan_comfy_archive_folder,
                req.folder,
                checkpoint_filter=req.checkpoint_filter,
                recursive=req.recursive,
                max_images=req.max_images,
                existing_hashes=_existing_import_hashes(),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        preview = [
            {
                "filename": x["filename"],
                "checkpoint": x["checkpoint"],
                "loras_count": len(x.get("loras") or {}),
                "width": x["width"],
                "height": x["height"],
                "steps": x["steps"],
                "prompt_preview": (x.get("prompt_text") or "")[:140],
            }
            for x in res["items"][:25]
        ]
        return {k: v for k, v in res.items() if k != "items"} | {"preview": preview}

    @app.post("/api/training/import")
    async def api_training_import(req: TrainingImportRequest) -> dict[str, Any]:
        try:
            scan = await asyncio.to_thread(
                scan_comfy_archive_folder,
                req.folder,
                checkpoint_filter=req.checkpoint_filter,
                recursive=req.recursive,
                max_images=req.max_images,
                existing_hashes=_existing_import_hashes(),
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        items = scan["items"]
        if not items:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No new matching ComfyUI PNGs found in '{req.folder}' "
                    f"(filter='{req.checkpoint_filter}', skipped_mismatch={scan['skipped_checkpoint_mismatch']}, "
                    f"skipped_duplicate={scan['skipped_duplicate']}, skipped_no_meta={scan['skipped_no_metadata']})."
                ),
            )
        if req.auto_start:
            _require_no_active_campaign()
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        title = (req.title or "").strip() or f"Training Archive ({Path(req.folder).name} · {len(items)} imgs)"
        run_dir = create_campaign_run_dir(title, base_dir=r_dir)
        first_ckpt = next((x["checkpoint"] for x in items if x.get("checkpoint")), "")
        cid = db.create_campaign({
            "title": title,
            "mode": "training_import",
            "brief_domain": req.brief_domain if req.brief_domain in BRIEF_DOMAINS else "general",
            "briefs": [f"Training archive import from {req.folder} (filter={req.checkpoint_filter or 'all'})"],
            "wave_size": len(items),
            "max_waves": 1,
            "target_images": len(items),
            "checkpoint": first_ckpt,
            "planner_model": runtime["planner_model"],
            "vlm_model": req.vlm_model or runtime["vlm_model"],
            "vram_mode": runtime.get("vram_mode", "ram_warm_ping_pong"),
            "pinned_loras": [],
            "banned_loras": [],
            "reference_image_path": "",
            "run_preset": "training_import",
            "skip_critic": not req.run_vlm_scoring,
            "run_dir": str(run_dir),
            "status": "queued",
        })
        if req.auto_start:
            manager.start_training_import_background(cid, items, run_vlm_scoring=req.run_vlm_scoring)
        return {
            "campaign_id": cid,
            "matched_count": len(items),
            "run_dir": str(run_dir),
            "scan_summary": {k: v for k, v in scan.items() if k != "items"},
            "items": items,
            "campaign": db.get_campaign(cid),
        }

    @app.get("/api/campaigns/{campaign_id}/raw-traces")
    async def api_campaign_raw_traces(campaign_id: int) -> dict[str, Any]:
        camp = db.get_campaign(campaign_id)
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        iters = list(reversed(db.list_iterations(campaign_id=campaign_id, limit=200)))
        persisted = [
            {
                "iter_id": it["id"],
                "lineage_id": it["lineage_id"],
                "iter_index": it["iter_index"],
                "raw_trace": it.get("raw_trace") or {},
            }
            for it in iters
        ]
        return {
            "campaign_id": campaign_id,
            "live_traces": manager.get_live_traces(campaign_id),
            "iteration_traces": persisted,
        }

    @app.get("/api/iterations/{iter_id}/raw-trace")
    async def api_iteration_raw_trace(iter_id: int) -> dict[str, Any]:
        it = db.get_iteration(iter_id)
        if not it:
            raise HTTPException(status_code=404, detail="Iteration not found")
        return {
            "iter_id": iter_id,
            "campaign_id": it["campaign_id"],
            "lineage_id": it["lineage_id"],
            "iter_index": it["iter_index"],
            "raw_trace": it.get("raw_trace") or {},
        }

    @app.post("/api/campaigns/{campaign_id}/start")
    async def api_start_campaign(campaign_id: int) -> dict[str, Any]:
        camp = db.get_campaign(campaign_id)
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        _require_no_active_campaign(exclude_id=campaign_id)
        manager.start_campaign_background(campaign_id)
        return {"status": "running", "campaign_id": campaign_id}

    @app.post("/api/campaigns/{campaign_id}/fork")
    async def api_fork_campaign(campaign_id: int, req: CampaignForkRequest) -> dict[str, Any]:
        src = db.get_campaign(campaign_id)
        if not src:
            raise HTTPException(status_code=404, detail="Source campaign not found")

        src_iter: dict[str, Any] | None = None
        if req.from_iter_id is not None:
            src_iter = db.get_iteration(req.from_iter_id)
            if not src_iter:
                raise HTTPException(status_code=404, detail="Source iteration not found")

        new_title = (req.title or "").strip() or (
            f"{src['title']} (Fork from #{campaign_id}" + (f" · Iter #{src_iter['id']}" if src_iter else "") + ")"
        )
        raw_briefs = req.briefs if req.briefs is not None else (
            [src_iter["brief"]] if src_iter and src_iter.get("brief") else (src.get("briefs") or [])
        )
        clean_briefs = [b.strip() for b in raw_briefs if str(b).strip()]
        if not clean_briefs:
            raise HTTPException(status_code=400, detail="Fork requires at least one non-empty brief.")

        mode = req.mode if req.mode in ("interactive", "batch_wave") else src.get("mode", "batch_wave")
        domain = req.brief_domain if (req.brief_domain in BRIEF_DOMAINS) else src.get("brief_domain", "general")
        wave_size = 1 if mode == "interactive" else (req.wave_size or int(src.get("wave_size", 10)))
        max_waves = req.max_waves or int(src.get("max_waves", 5))
        target_images = (
            req.target_images
            if req.target_images is not None
            else (max_waves if mode == "interactive" else int(src.get("target_images", wave_size * max_waves)))
        )
        if req.auto_start:
            _require_no_active_campaign()
        run_dir = create_campaign_run_dir(new_title, base_dir=r_dir)
        new_cid = db.create_campaign({
            "title": new_title,
            "mode": mode,
            "brief_domain": domain,
            "briefs": clean_briefs,
            "brief_constraints": src.get("brief_constraints") or {},
            "wave_size": wave_size,
            "max_waves": max_waves,
            "target_images": target_images,
            "checkpoint": req.checkpoint if req.checkpoint is not None else src.get("checkpoint", ""),
            "planner_model": req.planner_model if req.planner_model is not None else src.get("planner_model", ""),
            "vlm_model": req.vlm_model if req.vlm_model is not None else src.get("vlm_model", ""),
            "vram_mode": req.vram_mode if (req.vram_mode in VRAM_MODES) else src.get("vram_mode", "wave_ping_pong"),
            "pinned_loras": req.pinned_loras if req.pinned_loras is not None else (src.get("pinned_loras") or []),
            "banned_loras": req.banned_loras if req.banned_loras is not None else (src.get("banned_loras") or []),
            "reference_image_path": src.get("reference_image_path", ""),
            "run_dir": str(run_dir),
            "status": "queued",
            "forked_from_campaign_id": campaign_id,
            "forked_from_iter_id": src_iter["id"] if src_iter else None,
            "run_preset": req.run_preset if req.run_preset is not None else src.get("run_preset", ""),
            "skip_critic": req.skip_critic if req.skip_critic is not None else bool(src.get("skip_critic", False)),
            "mutation_guardrails": src.get("mutation_guardrails") or dict(DEFAULT_MUTATION_GUARDRAILS),
        })

        round_tasks = (
            manager.build_fork_round_tasks(
                src_iter,
                wave_size=wave_size,
                lock_seed=req.lock_seed,
                brief_override=clean_briefs[0],
            )
            if src_iter is not None
            else None
        )
        if req.auto_start:
            manager.start_campaign_background(new_cid, round_tasks=round_tasks)
        return {
            "campaign_id": new_cid,
            "forked_from_campaign_id": campaign_id,
            "forked_from_iter_id": src_iter["id"] if src_iter else None,
            "run_dir": str(run_dir),
            "campaign": db.get_campaign(new_cid),
        }

    @app.post("/api/campaigns/{campaign_id}/promote")
    async def api_promote_campaign(campaign_id: int, req: CampaignPromoteRequest) -> dict[str, Any]:
        src = db.get_campaign(campaign_id)
        if not src:
            raise HTTPException(status_code=404, detail="Source campaign not found")

        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        presets = {p["id"]: p for p in get_effective_run_presets(runtime)}
        target = presets.get(req.target_preset_id)
        if not target:
            raise HTTPException(status_code=404, detail=f"Run preset '{req.target_preset_id}' not found")

        src_iter: dict[str, Any] | None = None
        if req.from_iter_id is not None:
            src_iter = db.get_iteration(req.from_iter_id)
            if not src_iter:
                raise HTTPException(status_code=404, detail="Source iteration not found")
        else:
            iters = db.list_iterations(campaign_id=campaign_id, limit=200)
            if iters:
                src_iter = max(iters, key=lambda x: (float(x.get("effective_q") or 0.0), int(x.get("id") or 0)))

        raw_briefs = [src_iter["brief"]] if (src_iter and src_iter.get("brief")) else (src.get("briefs") or [])
        clean_briefs = [b.strip() for b in raw_briefs if str(b).strip()]
        if not clean_briefs:
            raise HTTPException(status_code=400, detail="Cannot promote campaign without a non-empty brief.")

        pinned = list(src.get("pinned_loras") or [])
        banned = list(src.get("banned_loras") or [])
        if req.pin_frame_loras and src_iter:
            frame_loras = src_iter.get("loras") or {}
            if isinstance(frame_loras, dict):
                for lp in frame_loras.keys():
                    if lp not in banned and lp not in pinned:
                        pinned.append(lp)

        base_title = re.sub(r"\s*\[[^\]]+\]\s*$", "", str(src.get("title") or f"Campaign #{campaign_id}")).strip()
        new_title = (req.title or "").strip() or f"{base_title} [{target['label']}]"
        mode = target["mode"]
        wave_size = 1 if mode == "interactive" else int(target["wave_size"])
        max_waves = int(target["max_waves"])
        target_images = int(target["target_images"])
        if req.auto_start:
            _require_no_active_campaign()
        vram_mode = target["vram_mode"] if target.get("vram_mode") in VRAM_MODES else src.get("vram_mode", "wave_ping_pong")
        run_dir = create_campaign_run_dir(new_title, base_dir=r_dir)

        new_cid = db.create_campaign({
            "title": new_title,
            "mode": mode,
            "brief_domain": src.get("brief_domain", "general"),
            "briefs": clean_briefs,
            "brief_constraints": src.get("brief_constraints") or {},
            "wave_size": wave_size,
            "max_waves": max_waves,
            "target_images": target_images,
            "checkpoint": src.get("checkpoint", ""),
            "planner_model": src.get("planner_model", ""),
            "vlm_model": src.get("vlm_model", ""),
            "vram_mode": vram_mode,
            "pinned_loras": pinned,
            "banned_loras": banned,
            "reference_image_path": src.get("reference_image_path", ""),
            "run_dir": str(run_dir),
            "status": "queued",
            "forked_from_campaign_id": campaign_id,
            "forked_from_iter_id": src_iter["id"] if src_iter else None,
            "run_preset": target["id"],
            "skip_critic": bool(target.get("skip_critic", False)),
            "mutation_guardrails": src.get("mutation_guardrails") or dict(DEFAULT_MUTATION_GUARDRAILS),
        })

        round_tasks = (
            manager.build_fork_round_tasks(
                src_iter,
                wave_size=wave_size,
                lock_seed=req.lock_seed,
                brief_override=clean_briefs[0],
            )
            if src_iter is not None
            else None
        )
        if req.auto_start:
            manager.start_campaign_background(new_cid, round_tasks=round_tasks)
        return {
            "campaign_id": new_cid,
            "promoted_from_campaign_id": campaign_id,
            "promoted_from_iter_id": src_iter["id"] if src_iter else None,
            "target_preset": target,
            "run_dir": str(run_dir),
            "campaign": db.get_campaign(new_cid),
        }

    @app.post("/api/campaigns/{campaign_id}/pause")
    async def api_pause_campaign(campaign_id: int) -> dict[str, Any]:
        if not db.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        try:
            return manager.pause_campaign(campaign_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/campaigns/{campaign_id}/resume")
    async def api_resume_campaign(campaign_id: int) -> dict[str, Any]:
        if not db.get_campaign(campaign_id):
            raise HTTPException(status_code=404, detail="Campaign not found")
        try:
            res = manager.resume_campaign(campaign_id)
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/campaigns/{campaign_id}/cancel")
    async def api_cancel_campaign(campaign_id: int) -> dict[str, Any]:
        return await manager.stop_campaign(campaign_id)

    @app.post("/api/campaigns/{campaign_id}/stop")
    async def api_stop_campaign(campaign_id: int) -> dict[str, Any]:
        return await manager.stop_campaign(campaign_id)

    @app.post("/api/campaigns/{campaign_id}/nudge")
    async def api_nudge_campaign(campaign_id: int, req: NudgeRequest) -> dict[str, Any]:
        manager.nudge_campaign(campaign_id, req.instruction)
        return {"status": "nudged", "campaign_id": campaign_id}

    @app.post("/api/campaigns/{campaign_id}/steer-continue")
    async def api_steer_continue_campaign(campaign_id: int, req: CampaignSteerContinueRequest) -> dict[str, Any]:
        """Extend a completed/stopped campaign in-place by N variants x M waves inside the same campaign."""
        camp = db.get_campaign(campaign_id)
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        if req.auto_start:
            _require_no_active_campaign()

        iters = db.list_iterations(campaign_id=campaign_id, limit=500)
        if not iters:
            raise HTTPException(status_code=400, detail="Campaign has no rendered frames to steer from yet.")

        src_iter: dict[str, Any] | None = None
        if req.from_iter_id is not None:
            src_iter = db.get_iteration(req.from_iter_id)
            if not src_iter or int(src_iter.get("campaign_id") or 0) != campaign_id:
                raise HTTPException(status_code=404, detail="Source iteration not found in this campaign.")
        else:
            src_iter = max(iters, key=lambda x: int(x["id"]))

        variants_to_add = max(1, min(10, int(req.variants)))
        waves_to_add = max(1, min(20, int(req.waves)))
        clean_instruction = (req.instruction or "").strip() or "Continue refining and exploring from this frame."

        next_wave_idx = max(db.get_max_wave_index(campaign_id), 0) + 1
        existing_count = len(iters)
        added_images = variants_to_add * waves_to_add
        new_max_waves = max(int(camp.get("max_waves") or 1) + waves_to_add, next_wave_idx + waves_to_add - 1)
        new_target_images = max(int(camp.get("target_images") or existing_count) + added_images, existing_count + added_images)

        # If extending a skip_critic single-test campaign by >1 wave, auto-enable the critic unless caller explicitly forced skip_critic
        effective_skip_critic = req.skip_critic
        if effective_skip_critic is None and waves_to_add > 1 and bool(camp.get("skip_critic", False)):
            effective_skip_critic = False

        # Resolve any requested LoRA directives against catalog (supports short names or full paths)
        cat = build_merged_catalog(probe_comfy=False)
        from .campaign_runner import resolve_human_lora_directives
        resolved_loras = resolve_human_lora_directives(req.inject_loras, catalog=cat)

        tasks, effective_lock = manager.build_steer_continue_tasks(
            campaign_id=campaign_id,
            source_iter=src_iter,
            instruction=clean_instruction,
            variants=variants_to_add,
            lock_seed=req.lock_seed,
            keep_sections=req.keep_sections,
            change_sections=req.change_sections,
            inject_loras=resolved_loras,
        )
        primary_task = tasks[0]
        wave_span = f"Wave {next_wave_idx}" if waves_to_add == 1 else f"Waves {next_wave_idx}–{next_wave_idx + waves_to_add - 1}"
        status_msg = f"Extending {wave_span} ({variants_to_add}×{waves_to_add}) from Frame #{src_iter['id']}: {clean_instruction[:100]}"

        db.update_campaign(
            campaign_id,
            max_waves=new_max_waves,
            target_images=new_target_images,
            status="queued" if req.auto_start else camp.get("status", "completed"),
            status_detail=status_msg,
            last_error="",
        )
        if req.auto_start:
            manager.start_campaign_background(
                campaign_id,
                round_tasks=tasks,
                start_wave_index=next_wave_idx,
                run_wave_count=waves_to_add,
                initial_rendered_total=existing_count,
                skip_critic_override=effective_skip_critic,
            )

        return {
            "status": "continued" if req.auto_start else "planned",
            "campaign_id": campaign_id,
            "wave_index": next_wave_idx,
            "variants": variants_to_add,
            "waves": waves_to_add,
            "task_count": len(tasks),
            "added_images": added_images,
            "from_iter_id": int(src_iter["id"]),
            "lineage_id": primary_task["lineage_id"],
            "iter_index": primary_task["iter_index"],
            "seed_locked": effective_lock,
            "inject_loras": resolved_loras,
            "campaign": db.get_campaign(campaign_id),
        }

    @app.get("/api/events")
    async def api_events() -> StreamingResponse:
        queue = bus.subscribe()

        async def _stream():
            try:
                yield f"data: {json.dumps({'type': 'connected'})}\n\n"
                while True:
                    try:
                        evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(evt)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                bus.unsubscribe(queue)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    # --- Batch Review Queue & Round R+1 Evolution ---

    @app.get("/api/reviews/queue")
    async def api_review_queue(
        filter_mode: str = Query(default="unreviewed"),
        campaign_id: int | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=500),
    ) -> dict[str, Any]:
        hp = db.get_hyperparams()
        kwargs: dict[str, Any] = {"campaign_id": campaign_id, "limit": limit}
        if filter_mode == "unreviewed":
            kwargs["only_unreviewed"] = True
        elif filter_mode == "audit":
            kwargs["only_audit"] = True
        elif filter_mode == "vlm_high":
            kwargs["min_vlm"] = hp["stop_threshold"]
        elif filter_mode == "repair":
            kwargs["min_human"] = 7
            kwargs["max_human"] = 9
        elif filter_mode == "winners":
            kwargs["min_human"] = 9
        items = db.list_iterations(**kwargs)
        # Attach parent preview URL if parent_iter_id exists for A/B comparison in Loupe
        by_id = {it["id"]: it for it in items}
        for it in items:
            it["thumb_url"] = f"/api/media/{it['id']}/thumb" if it.get("thumb_path") else ""
            it["image_url"] = f"/api/media/{it['id']}/image" if it.get("image_path") else ""
            pid = it.get("parent_iter_id")
            if pid:
                parent = by_id.get(pid) or db.get_iteration(pid)
                it["parent_thumb_url"] = f"/api/media/{pid}/thumb" if (parent and parent.get("thumb_path")) else ""
            else:
                it["parent_thumb_url"] = ""
        return {"items": items, "tag_taxonomy": TAG_TAXONOMY}

    @app.post("/api/reviews/submit")
    async def api_review_submit(req: ReviewSubmitRequest) -> dict[str, Any]:
        payload = [r.model_dump() for r in req.reviews]
        return manager.submit_review_batch(payload)

    @app.post("/api/reviews/directed-pivot")
    async def api_review_directed_pivot(req: DirectedPivotRequest) -> dict[str, Any]:
        """Spawn a Directed Evolution / Creative Pivot campaign from a reviewed frame (Section 22)."""
        src_iter = db.get_iteration(req.from_iter_id)
        if not src_iter:
            raise HTTPException(status_code=404, detail="Source iteration not found.")
        src_camp = db.get_campaign(int(src_iter["campaign_id"])) or {}
        if req.auto_start:
            _require_no_active_campaign()

        cat = build_merged_catalog(probe_comfy=False)
        from .campaign_runner import resolve_human_lora_directives
        resolved_loras = resolve_human_lora_directives(req.inject_loras, catalog=cat)

        tasks, effective_lock = manager.build_directed_pivot_tasks(
            source_iter=src_iter,
            instruction=req.instruction,
            variants=req.variants,
            lock_seed=req.lock_seed,
            keep_sections=req.keep_sections,
            change_sections=req.change_sections,
            inject_loras=resolved_loras,
        )
        runtime = load_runtime_settings(profiles_dir=p_dir, active_file=a_file)
        new_title = (req.title or "").strip() or f"Directed Pivot (from Frame #{src_iter['id']})"
        run_dir = create_campaign_run_dir(new_title, base_dir=r_dir)
        mode = "interactive" if req.variants == 1 else "batch_wave"
        cid = db.create_campaign({
            "title": new_title,
            "mode": mode,
            "brief_domain": src_iter.get("brief_domain") or src_camp.get("brief_domain", "general"),
            "briefs": [src_iter.get("brief") or (src_camp.get("briefs") or ["Directed pivot"])[0]],
            "brief_constraints": src_camp.get("brief_constraints") or {},
            "wave_size": len(tasks),
            "max_waves": req.max_waves,
            "target_images": len(tasks) * req.max_waves,
            "checkpoint": src_iter.get("checkpoint") or src_camp.get("checkpoint") or runtime["default_checkpoint"],
            "planner_model": src_camp.get("planner_model") or runtime["planner_model"],
            "vlm_model": src_camp.get("vlm_model") or runtime["vlm_model"],
            "vram_mode": src_camp.get("vram_mode") or runtime.get("vram_mode", "ram_warm_ping_pong"),
            "pinned_loras": list(src_camp.get("pinned_loras") or []),
            "banned_loras": list(src_camp.get("banned_loras") or []),
            "reference_image_path": src_camp.get("reference_image_path", ""),
            "run_dir": str(run_dir),
            "status": "queued",
            "forked_from_campaign_id": src_iter.get("campaign_id"),
            "forked_from_iter_id": int(src_iter["id"]),
            "run_preset": "directed_pivot",
            "skip_critic": req.skip_critic,
            "mutation_guardrails": src_camp.get("mutation_guardrails") or dict(DEFAULT_MUTATION_GUARDRAILS),
        })
        if req.auto_start:
            manager.start_campaign_background(cid, round_tasks=tasks)
        return {
            "campaign_id": cid,
            "from_iter_id": int(src_iter["id"]),
            "task_count": len(tasks),
            "seed_locked": effective_lock,
            "keep_sections": tasks[0]["keep_sections"],
            "change_sections": tasks[0]["change_sections"],
            "inject_loras": resolved_loras,
            "run_dir": str(run_dir),
            "campaign": db.get_campaign(cid),
        }

    @app.post("/api/reviews/round-next")
    async def api_review_round_next(req: RoundNextRequest) -> dict[str, Any]:
        plan = manager.build_next_round_plan(
            parent_iter_ids=req.parent_iter_ids,
            variants_per_parent=req.variants_per_parent,
            fresh_explore_count=req.fresh_explore_count,
        )
        tasks = plan["tasks"]
        if not tasks:
            raise HTTPException(status_code=400, detail="No valid parent iterations found.")
        if req.auto_start:
            _require_no_active_campaign()
        run_dir = create_campaign_run_dir(req.title, base_dir=r_dir)
        cid = db.create_campaign({
            "title": req.title,
            "mode": "batch_wave",
            "brief_domain": plan["brief_domain"],
            "briefs": sorted({t["brief"] for t in tasks}),
            "wave_size": min(req.wave_size, len(tasks)),
            "max_waves": req.max_waves,
            "target_images": len(tasks) * req.max_waves,
            "checkpoint": plan["checkpoint"] or "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors",
            "vlm_model": req.vlm_model,
            "vram_mode": req.vram_mode,
            "run_dir": str(run_dir),
            "status": "queued",
        })
        if req.auto_start:
            manager.start_campaign_background(cid, round_tasks=tasks)
        return {"campaign_id": cid, "task_count": len(tasks), "run_dir": str(run_dir)}

    # --- Telemetry, Learning Curves, Policy Sliders, & Live Formula Audit ---

    @app.get("/api/telemetry/curves")
    async def api_telemetry_curves(checkpoint: str = Query(default="")) -> dict[str, Any]:
        hp = db.get_hyperparams()
        iters = db.list_iterations(limit=2000)
        batches = db.list_review_batches()
        cat = build_merged_catalog(probe_comfy=False)
        specs = manager.get_catalog_specs_map(cat)
        post_objs = compute_lora_posteriors(
            iters, specs, kappa=hp["lora_prior_kappa"], q_base=hp["lora_q_base"], burn_min_n=int(hp["lora_burn_min_n"])
        )
        curves = build_learning_curves(iters, batches, post_objs, tau_stop=hp["stop_threshold"])
        return {
            "curves": curves,
            "lora_posteriors": db.get_lora_posteriors(checkpoint or None),
            "lora_pair_stats": db.get_lora_pair_stats(checkpoint or None),
            "active_calibration": db.get_active_calibration(),
            "totals": {
                "iterations": len(iters),
                "reviewed": sum(1 for i in iters if i.get("human_rating") is not None),
                "winners": sum(1 for i in iters if (i.get("human_rating") or 0) >= 9 or float(i.get("effective_q", 0)) >= hp["stop_threshold"]),
                "review_batches": len(batches),
            },
        }

    @app.get("/api/config/hyperparams")
    async def api_get_hyperparams() -> dict[str, Any]:
        current = db.get_hyperparams()
        defaults = default_hyperparams()
        calib = db.get_active_calibration() or {}
        rec_map: dict[str, float] = {}
        if calib.get("a_hat"):
            for ax in AXES:
                if ax in calib["a_hat"]:
                    rec_map[f"rubric_weight_{ax}"] = float(calib["a_hat"][ax])
        if calib.get("tau_stop_hat") is not None:
            rec_map["stop_threshold"] = float(calib["tau_stop_hat"])

        specs_out = [
            {
                "key": s.key,
                "symbol": s.symbol,
                "label": s.label,
                "formula": s.formula,
                "classification": s.classification,
                "min": s.min_val,
                "max": s.max_val,
                "step": s.step,
                "default": defaults[s.key],
                "current": current[s.key],
                "recommended": rec_map.get(s.key),
            }
            for s in HYPERPARAM_SPECS
        ]
        return {
            "formula_version": FORMULA_VERSION,
            "specs": specs_out,
            "calibration": calib,
        }

    @app.put("/api/config/hyperparams")
    async def api_put_hyperparams(req: HyperparamsUpdateRequest) -> dict[str, Any]:
        cur = db.get_hyperparams()
        clean = sanitize_hyperparams(req.params, base=cur)
        db.save_hyperparams(clean)
        return {"formula_version": FORMULA_VERSION, "params": clean}

    @app.post("/api/config/hyperparams/reset")
    async def api_reset_hyperparams() -> dict[str, Any]:
        defs = default_hyperparams()
        db.save_hyperparams(defs)
        return {"formula_version": FORMULA_VERSION, "params": defs}

    @app.get("/api/math/audit")
    async def api_math_audit() -> dict[str, Any]:
        """Live Formula Audit payload populating Eq 1..7 with real database state for Tab 4."""
        hp = db.get_hyperparams()
        calib = db.get_active_calibration() or {}
        iters = db.list_iterations(limit=100)
        latest = iters[0] if iters else None
        sample_rubric = (latest or {}).get("rubric") or {
            "subj": 0.90, "comp": 0.88, "pose": 0.86, "act": 0.88,
            "tech": 0.85, "style": 0.88, "appeal": 0.90,
        }
        a_norm = normalize_rubric_weights(hp)
        eq1_sample = compute_soft_veto_utility(
            sample_rubric,
            a=a_norm,
            taus=(hp["veto_tau_subj"], hp["veto_tau_pose"], hp["veto_tau_act"], hp["veto_tau_tech"]),
            gamma=hp["veto_gamma"],
            beta_veto=hp["veto_softmin_beta"],
        ).to_dict()

        return {
            "formula_version": FORMULA_VERSION,
            "hyperparams": hp,
            "calibration": calib,
            "latest_iteration": latest,
            "eq1_live_sample": eq1_sample,
            "formulas": [
                {
                    "id": "Eq 1",
                    "name": "7-Axis Split Soft-Veto Utility (Prompt Fit vs Aesthetic)",
                    "gloss": "Scores 4 Prompt Fit axes (subj, comp, pose, act) and 3 Aesthetic axes (tech, style, appeal) separately, smoothly throttling overall utility whenever Subject, Pose, Action, or Technical Surface falls below its floor.",
                    "latex": r"U_{\text{VLM}} = \operatorname{softmin}_\beta\!\left(\min(1, r_m/\tau_m)\right)^\gamma \cdot \sum_{m=1}^{7} a_m r_m, \quad U_{\text{adh}}, U_{\text{aes}}",
                    "code_ref": "math_engine.py::compute_soft_veto_utility",
                },
                {
                    "id": "Eq 2",
                    "name": "Human 1-10 Fusion, PAVA g_cal & Critic Eval Loss",
                    "gloss": "Maps raw VLM scores onto your 1-10 scale via PAVA isotonic regression, blends 25/75 with human ratings, caps defect penalties, and tracks MSE/Spearman/Kendall.",
                    "latex": r"Q_i = \operatorname{clip}_{[0,1]}\!\big((1-\lambda_H)\widetilde{U}_i + \lambda_H y_{H,i} - \min(\phi_{\text{cap}}, \phi_{\text{eff}} s_i)\big), \quad \mathcal{L}_{\text{eval}} = \frac{1}{|\mathcal{R}|}\sum (\widetilde{U}_i - y_{H,i})^2",
                    "code_ref": "math_engine.py::compute_effective_utility / compute_critic_eval_loss",
                },
                {
                    "id": "Eq 3",
                    "name": "Constrained SLSQP QP & Cost-Weighted Youden Threshold",
                    "gloss": "Fits personal rubric weights on veto-weighted features with simplex bounds and computes optimal stop threshold excluding borderline h=8 frames.",
                    "latex": r"(\hat{\mathbf{a}}, \hat{b}_0, \hat{b}_1) = \arg\min \sum (b_0 + b_1 \tilde{\mathbf{r}}_i^\top \mathbf{a} - y_{H,i})^2 + \nu_{\text{eff}}\|\mathbf{a}-\mathbf{a}_0\|_2^2",
                    "code_ref": "math_engine.py::recommend_calibrated_hyperparams",
                },
                {
                    "id": "Eq 4",
                    "name": "Lexicographic Anchor, Hysteresis Seed Lock & Trust-Region LR",
                    "gloss": "Keeps good geometry seeds locked with hysteresis, rolls back past VLM noise bounds, and decays slider step size smoothly near target quality.",
                    "latex": r"\eta_{\text{inner}}(t^*, k_{\text{fail}}) = \eta_{\max} \cdot \operatorname{clip}_{[0.15,1]}\!\left(\frac{1-Q_{t^*}}{1-\tau_{\text{lock}}}\right)^{p} \cdot \gamma_{\text{tr}}^{k_{\text{fail}}}",
                    "code_ref": "math_engine.py::decide_seed_and_step_policy",
                },
                {
                    "id": "Eq 5",
                    "name": "Hybrid BM25 + Nomic Vector RRF, Version Decay & MMR",
                    "gloss": "Fuses exact FTS5 BM25 triggers with Nomic semantic vectors, weights by utility & stack match, and selects diverse winners plus fix-pair & anti-pattern.",
                    "latex": r"\text{RankScore}(q, d) = \widetilde{S}_{\text{rel}}(q, d)^{\beta_1} \cdot \max(0.05, Q_d)^{\beta_2} \cdot e^{-\eta_{\text{ver}}\,\text{mismatch}_d}",
                    "code_ref": "math_engine.py::retrieve_exemplars_and_fixes",
                },
                {
                    "id": "Eq 6",
                    "name": "Precision-Weighted LoRA Shrinkage & Concave Burn Guard",
                    "gloss": "Shrinks multi-LoRA results toward catalog prior weight, tracks order-independent confidence and outer LR decay, and clamps burn peaks.",
                    "latex": r"\hat{w}_\ell = \frac{\kappa w_{\ell,0} + \sum \tilde{q}_i w_{\ell,i}}{\kappa + C_\ell}, \quad K_{\text{outer}}(\ell) = \frac{\kappa}{\kappa + C_\ell}",
                    "code_ref": "math_engine.py::compute_lora_posteriors",
                },
                {
                    "id": "Eq 7",
                    "name": "Stratified UCB Exploration & Disjoint 2x2 Clash Matrix",
                    "gloss": "Balances proven LoRAs with untested ones per checkpoint-domain context while flagging empirically clashing LoRA pairs.",
                    "latex": r"\text{UCB}(\ell|\text{ctx}) = \frac{a_{\text{ucb}}+\sum Q_{\text{raw}}}{a_{\text{ucb}}+b_{\text{ucb}}+n} + c_{\text{ucb}}\sqrt{\frac{\ln(1+N)}{1+n}} - \rho\hat{p}_{\text{defect}}, \quad \Psi = \frac{n_{ab}}{n_{ab}+m_{\text{pair}}}\Psi_{\text{raw}}",
                    "code_ref": "math_engine.py::compute_ucb_and_synergy_matrix",
                },
            ],
        }

    @app.post("/api/calibrate/vlm-noise")
    async def api_calibrate_vlm_noise(req: NoiseCalibrateRequest) -> dict[str, Any]:
        """Measure live VLM test-retest noise sigma_U across repeated scorings of anchor images."""
        vlm = VLMClient()
        hp = db.get_hyperparams()
        a_norm = normalize_rubric_weights(hp)
        taus = (hp["veto_tau_subj"], hp["veto_tau_pose"], hp["veto_tau_act"], hp["veto_tau_tech"])
        cat = build_merged_catalog(probe_comfy=False)

        ids = req.iter_ids or [it["id"] for it in db.list_iterations(limit=3) if it.get("thumb_path")]
        stds: list[float] = []
        for iid in ids:
            it = db.get_iteration(iid)
            if not it or not Path(str(it.get("thumb_path", ""))).is_file():
                continue
            vals: list[float] = []
            for _ in range(req.repeats):
                res = await vlm.critique_and_mutate(
                    brief=it["brief"],
                    current_iter=it,
                    preview_image_path=it["thumb_path"],
                    catalog=cat,
                    inner_lr=0.2,
                    seed_decision_hint="Independent reliability re-score only.",
                    phase="phase_c_critic",
                )
                u = compute_soft_veto_utility(res["rubric"], a=a_norm, taus=taus, gamma=hp["veto_gamma"], beta_veto=hp["veto_softmin_beta"]).u_vlm
                vals.append(u)
            if len(vals) >= 2:
                mean_v = sum(vals) / len(vals)
                var_v = sum((x - mean_v) ** 2 for x in vals) / (len(vals) - 1)
                stds.append(math.sqrt(var_v))

        sigma_u = round(max(0.008, sum(stds) / len(stds)), 5) if stds else 0.025
        active = db.get_active_calibration()
        if active:
            with db.connect() as conn:
                conn.execute("UPDATE calibration_snapshots SET vlm_noise_sigma = ? WHERE id = ?", (sigma_u, active["id"]))
        return {"vlm_noise_sigma": sigma_u, "images_tested": len(stds)}

    # --- 3-Layer PNG Provenance Inspector & Winner Promotion ---

    @app.post("/api/inspect-png")
    async def api_inspect_png(file: UploadFile = File(...)) -> dict[str, Any]:
        raw = await file.read()
        try:
            return read_png_provenance(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read PNG metadata: {exc}")

    @app.post("/api/iterations/{iter_id}/promote")
    async def api_promote_iteration(iter_id: int) -> dict[str, Any]:
        it = db.get_iteration(iter_id)
        if not it:
            raise HTTPException(status_code=404, detail="Iteration not found")
        win_path = promote_iteration_to_winner(it)
        if not win_path:
            raise HTTPException(status_code=400, detail="Source PNG file not found on disk.")
        db.update_iteration(iter_id, winner_path=str(win_path))
        return {"iter_id": iter_id, "winner_path": str(win_path)}

    @app.api_route("/api/media/{iter_id}/{kind}", methods=["GET", "HEAD"])
    async def api_media(iter_id: int, kind: str) -> FileResponse:
        it = db.get_iteration(iter_id)
        if not it:
            raise HTTPException(status_code=404, detail="Iteration not found")
        target_str = it.get("thumb_path") if kind == "thumb" else it.get("image_path")
        target = Path(str(target_str or ""))
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Media file not found")
        media_type = "image/jpeg" if target.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return FileResponse(path=str(target), media_type=media_type)

    return app


app = create_app()
