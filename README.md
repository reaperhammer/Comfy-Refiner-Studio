# Comfy Refiner Studio — Local Krea 2 / Anima Prompting & T2I Self-Improving Refinement Studio

Local, uncensored tooling for **ComfyUI** (Windows or WSL2) and standalone **`llama.cpp` (`llama-server.exe`)** — built for both SFW and NSFW workflows with zero cloud dependencies or refusal guardrails.

## Why This Tool Exists

Honestly, I was surprised a local tool like this didn't already exist—it felt like too cool of a concept *not* to build:

- **Exploring Prompt Steering vs. LoRA Training:** A big motivation behind this studio is experimenting with how far disciplined, iterative prompt steering and LoRA composition can push a base model *before* you actually need to curate datasets and train a dedicated LoRA.
- **Saving Hours of Manual Trial-and-Error:** Dialing in the exact outcome you have in mind usually means burning time manually testing prompt tweaks, LoRA weights, seeds, steps, and resolutions. Refiner Studio automates that iteration loop locally—letting a Vision-Language Model critique each render, tighten weak sections, and converge on your target while you steer with fast keyboard culling and directed pivots.
- **Solving Real Local Workflow Friction:** Hand-tuning (or using a generic LLM) runs into three constant headaches: **prompt & subject drift**, **LoRA weight guesswork & silent clashes**, and **16 GB VRAM bottlenecks** when running a local multimodal critic alongside ComfyUI.

Comfy Refiner Studio solves all of these in one 100% local, self-improving workspace with zero cloud APIs and zero Node.js build steps.

---

## What's Inside

1. **LoRA Metadata Sync (`sync_loras.py`):** Scans your local Krea 2 / Anima LoRA folders, pulls Civitai & `.safetensors` metadata into `lora_cache.json`, applies persistent overrides from `my_lora_notes.json`, and builds compact `my-loras.md` catalogs for `krea2-prompting` and `anima-prompting`.
2. **T2I Self-Improving Refinement Studio (`refiner_studio/`):** A local FastAPI + zero-Node ES-module Studio Web UI (`http://127.0.0.1:8420`) wrapping your Krea 2 Turbo ComfyUI API workflow with:
   - **Direct `llama-server.exe` RAM-Warm Ping-Pong (No LM Studio Required):** Automatically detects CUDA `llama-server.exe` (or uses `LLAMA_SERVER_EXE` / Settings Profile) with hybrid RAM+GPU flags (`-ngl -1 --fit-target 512 --cache-type-k q8_0 --cache-type-v q8_0 -fa on --jinja --no-mmproj-offload`). Default `ram_warm_ping_pong` mode keeps Krea 2 Turbo + CLIP + VAE warm in system RAM (`POST /free` with `free_memory=False`, 0% GPU VRAM) and reuses a vision-loaded `llama-server.exe` across Phase C → Wave $w+1$ Phase A when Planner & Critic share the same GGUF. Meanwhile, the 84 MB `nomic-embed-text-v1.5` embedder runs CPU-only (`-ngl 0` on port `1236`) using **0 MB GPU VRAM**.
   - **Unified Uncensored Planner + Multimodal Vision Critic (Cross-Folder `mmproj` Pairing):** Auto-scans `MODELS_ROOT` for GGUFs and pairs same-folder `mmproj*.gguf` files first, falling back to an explicit `vlm_mmproj_path` override or family-matched projectors (`_extract_model_family()`). Works cleanly with abliterated/uncensored multimodal models (such as `Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf` + `mmproj-Qwen4-35B-A3B-BF16.gguf`).
   - **3-Layer PNG Provenance & Timestamp Trail:** Every rendered PNG preserves ComfyUI's native `prompt`/`workflow` chunks unchanged while embedding a `refiner_studio` JSON `tEXt` chunk (full prompt, LoRAs, seed/lock status, rubric scores, human ratings/tags), saved into `refiner_data/runs/YYYY-MM-DD_HHMM_<slug>/` with matching `.json` sidecars, `.trace.json` raw LLM/ComfyUI I/O traces, and a chronological `timeline.md` diary, plus promoted `refiner_data/winners/` PNGs and a drag-and-drop **Inspect PNG** modal.
   - **Live Execution Telemetry, Staged Run Presets, Visual Job Queue, Campaign Manager, Fault-Isolated Resume & In-Place `Steer & Render Next (+1)`:** Real-time phase/process banner, Wave/Image counters, rolling ETA, expandable Activity Log, 1-click **Run Stage Presets** (`Single Test (1)` with fast `skip_critic` mode → `Quick Test (4)` → `Standard (10)` → `Long Run (25)` → `Marathon (50)` + profile-saved custom presets) with 1-click **Escalate Phase** promotion (`POST /api/campaigns/{id}/promote`), **Job Queue & Pipeline Progress** board (`campaign_jobs` with 4-stage wave stepper, per-job/cumulative ETA, and Raw/Frame jump links), **resilient JSON auto-repair + targeted SLM retry**, **step-level fault isolation** (a single failed lineage won't abort surviving lineages in a wave), **real campaign resume** (`POST /api/campaigns/{id}/resume` continuing from the next wave), clean **Stop / Abort** (interrupting ComfyUI + releasing `llama-server.exe` VRAM), **Campaign Manager** (status filters, disk-size badges, safe per-campaign/bulk delete & **Prune Empty / Failed** preserving `winners/` and external archive PNGs), **Fork Campaign / Fork Frame**, and **in-place `Steer & Render Next (+1)`** (`POST /api/campaigns/{id}/steer-continue`) plus mid-run `Send Nudge` steering on active multi-wave campaigns.
   - **Tab 5 Raw SLM I/O & Wire Logs + Skill Traceability:** Dedicated **5. Raw SLM I/O & Logs** tab backed by failure-safe `llm_calls` SQLite logging + `llm_calls.jsonl` (capturing OK calls, HTTP errors, and `finish_reason=length` crashes), verbatim Request/Response JSON, plus the per-frame **Krea 2 Prompt Skill** & `workflow_patcher` inspector.
   - **Settings Profiles & Dependency Validator (`refiner_data/profiles/*.json`):** Prominent `Load / Save Settings` topbar button + inline **Settings Profile** quick-loader bar to save, load, switch, import/export portable JSON profiles covering `llama-server.exe`, GGUF models (including `vlm_mmproj_path`), ComfyUI/workflow paths, and LoRA/skill directories with a live 13-point dependency health check.
   - **Human-in-the-Loop Skill Learning (`Learn Skill`) & Training-Only ComfyUI Archive Import (`Train Import`):** Distill human preferences, notes, and rated evidence into `krea2-prompting` via safe SLM-proposed structured patches, YAML/marker/budget guardrails, Unified Diff Preview, and automatic timestamped backups (`refiner_data/skill_backups/`) with 1-click **Revert**. Use **Train Import** (`POST /api/training/scan` & `/api/training/import`) to ingest historical ComfyUI PNGs (0 ComfyUI renders, 1 warm Vision Critic pass, checkpoint-filtered & hash-deduplicated), bootstrap Eq 5/6/7 LoRA posteriors, and mine Good vs Bad trends (`GET /api/campaigns/{id}/trends`) directly into **Learn Skill**.
   - **Human Walkthrough Guide (`docs/user_guide.html` / `GET /guide`):** Self-contained visual HTML guide with annotated screenshots from an end-to-end Studio walkthrough.
   - **Structured 9-Field Brief Composer & Importance Anchors (`1–10`):** Tab 1 defaults to a required 9-section field composer (`subject`, `outfit`, `pose`, `action`, `scenery`, `camera`, `lighting`, `expression`, `style`) with per-field **1–10 importance sliders** (`9–10 LOCK` hard anchors, `5–8 HIGH`, `1–4 FLEX`), 1-click **`Auto` / `Blanks → Auto`** & **`From Frame`** helpers, plus a `Quick Text` multi-brief toggle. Locked anchors (`i >= 9`) are enforced across Phase A planning, Phase C critique checklists, and Python mutation guardrails (with automatic partial-section merging and subject-stripped Phase A historical snippets to eliminate subject drift).
   - **Lightroom-Style Batch Review, Option B Dual Culling & Dual-Mode Steering (`1–10` Aesthetic + `Z/C/V` Prompt Fit + 11 Tags + Directed Pivots):** Keyboard-driven (`1`–`9`, `0`=10 Aesthetic/Visual rating; `Z`=`Miss`, `C`=`Partial`, `V`=`Hit` Prompt Fit; `U`=`wrong-subject`, `F`=`ugly-face`, `E`=`extra-limbs`, `M`=`missing-fingers`, `X`=`missing-limbs`, `W`=`wrong-action`, `L`=`overcooked-lora`, `S`=`plastic-skin`, `P`=`great-pose`, `O`=`off-prompt-good`, `K`=`keep-seed-refine`) with side-by-side 9-section prompt, **Taste / Critique Note** (fed into Eq 5 exemplar/anti-pattern retrieval & 1-click **Distill into Skill**), and **Creative Direction / Pivot** (`POST /api/reviews/directed-pivot` with 9-section `KEEP`/`CHANGE` locks, automatic seed unlock on pose/camera pivots, and catalog-resolved LoRA injection).
   - **Closed-Form Self-Improvement Math Engine (`Eq 1–7`) & Telemetry:** Single-file WAL SQLite (`refiner_data/refiner_memory.sqlite`) with FTS5 `bm25()` + local `text-embedding-nomic-embed-text-v1.5` hybrid RRF retrieval, live SVG learning curves, per-LoRA shrinkage & clash detection, and `Default` vs. human-calibrated `Recommended (90% CI)` hyperparameter sliders with offline KaTeX rendering.

---

## Quick Start

### 1. Prerequisites & ComfyUI Setup
- **Python 3.11+**
- **ComfyUI** (Windows or WSL2/Linux) reachable at `http://127.0.0.1:8188` (or set `COMFY_URL` in `.env` / Settings).
- **Required ComfyUI Custom Node (only 1):** Install **[rgthree-comfy](https://github.com/rgthree/rgthree-comfy)** for `Power Lora Loader (rgthree)` (used by the bundled Krea 2 workflow). No `SeedNode` or other custom nodes are required.
- **Krea 2 Models in ComfyUI:**
  - **Checkpoint:** Krea 2 Turbo (e.g., `Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors` in `models/checkpoints/`). The bundled workflow uses `CheckpointLoaderSimple`; if you use a split Krea 2 diffusion model (`models/diffusion_models/`), swap node `"27"` in `workflows/krea2_turbo_api.json` to `UNETLoader` (`unet_name`).
  - **Text Encoder / CLIP (`type: krea2`):** Any Krea 2-compatible **Qwen3-VL 4B** encoder works — e.g., the official `qwen3vl_4b_fp8_scaled.safetensors` / `bf16`, or an uncensored Heretic build like `qwen3VLInstruct4bHeretic_int8Convrot.safetensors`. Auto-resolved from ComfyUI `/object_info` even if your filename or subfolder differs.
  - **VAE:** `Qwen_Image-VAE.safetensors` (auto-resolved from ComfyUI `/object_info`).
- **Bundled Workflow (`workflows/krea2_turbo_api.json`):** Ready out of the box and pre-wired to `workflow_patcher.py`. If you customize the graph (e.g., adding an upscaler downstream of `VAEDecode`), preserve the core node IDs (`2` = `KSampler`, `4` = `VAELoader`, `6` = `CLIPTextEncode`, `13` = `CLIPLoader`, `27` = `CheckpointLoaderSimple`, `182`/`34`/`152` = chained `Power Lora Loader (rgthree)`, `284` = `EmptyLatentImage`, `145` = `SaveImage`).
- **Local `llama.cpp` (`llama-server`):** A modern GPU build (`llama-server.exe` / `llama-server`, CUDA/Vulkan/ROCm — auto-discovered from `LLAMA_SERVER_EXE`, LM Studio's backend cache, or system `PATH`) plus your local GGUF Planner/Vision Critic + matching `mmproj*.gguf`. Optional flags (`--fit-target`, `--reasoning-budget`, `--no-mmproj-offload`) are automatically skipped if your `llama-server` build doesn't support them.

### 2. Install Python Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure & First-Run Checklist
1. Copy `.env.example` to `.env` and fill in your local paths (`COMFY_URL`, `LLAMA_SERVER_EXE`, `MODELS_ROOT`, GGUF paths, and optionally `CIVITAI_API_KEY` for `sync_loras.py`).
2. Update `lora_sync_config.json` with your local ComfyUI `models/loras` paths if you plan to run `sync_loras.py`.
3. Launch Refiner Studio (double-click `start_studio.bat` or run):

```powershell
python -m uvicorn refiner_studio.app:app --host 127.0.0.1 --port 8420
```

4. Open **`http://127.0.0.1:8420`** in your browser (visit **`http://127.0.0.1:8420/guide`** for the visual HTML walkthrough) and click **`Load / Save Settings`** in the top bar first to confirm the **13-point Dependency Health Check** is green before launching your first campaign.

### 4. Sync Local LoRA Catalogs (Optional / After Adding LoRAs)
```powershell
sync_loras.bat
```
*(Or run `python sync_loras.py --target all`. Refiner Studio also probes live LoRAs directly from ComfyUI `/object_info` even before running `sync_loras.py`.)*

### 5. Run Automated Tests
```powershell
python -m unittest discover -s tests -v
```

---

## Prompting Skills & Human-in-the-Loop Learning

- `krea2-prompting/` and `anima-prompting/` contain modular prompting skill guides covering photorealism, styles, pose biomechanics, resolutions, ComfyUI setup, and optional adult/NSFW prompting references.
- When you use **Learn Skill** inside Refiner Studio, the SLM distills your rated frames and taste notes into structured markdown patches under `## User-Learned Preferences` (with diff preview, validation guardrails, and timestamped backups in `refiner_data/skill_backups/`).

---

## Formula-to-Code Traceability Matrix (`v2.1.0`)

| Formula | Python Function (`refiner_studio/math_engine.py`) | SQLite Storage (`refiner_studio/db.py`) | Studio UI Surface |
|---|---|---|---|
| **Eq 1** 7-Axis Split Soft-Veto Utility ($U_{\text{VLM}}, U_{\text{adh}}, U_{\text{aes}}$) | `compute_soft_veto_utility()` | `iterations`: `rubric_json`, `base_weighted_sum`, `veto_multiplier`, `vlm_utility`, `vlm_adherence`, `vlm_aesthetic`, `valid_rubric` | `#frame-score-badge`, `#frame-adh-badge`, `#frame-aes-badge`, `#rubric-bars`, `#veto-pill` |
| **Eq 2** Dual Human Fusion (`1–10` Visual + `0–2` Fit) $Q_i$, PAVA $g_{\text{cal}}$ & $\mathcal{L}_{\text{eval}}$ | `fit_vlm_calibrator()`, `compute_effective_utility()`, `compute_critic_eval_loss()` | `iterations`: `human_rating`, `human_adherence`, `tags_json`, `q_raw`, `exec_effective_q`, `effective_q`; `review_batches`: `eval_loss_mse_oof`, `spearman_rho`, `kendall_tau` | `#cull-grid`, `#loupe-prompt-pane`, `#loupe-adherence-strip`, `#chart-eval-loss` |
| **Eq 3** Constrained SLSQP QP & Cost-Weighted Youden $J_w$ | `recommend_calibrated_hyperparams()` | `calibration_snapshots`: `a_hat_json`, `tau_stop_hat`, `youden_j_w`, `ci_max_halfwidth`, `status` | `#policy-sliders` (`#badge-rec-*`, `#ci-pill-*`, `#btn-apply-rec`) |
| **Eq 4** Lexicographic Anchor, Hysteresis Seed Lock & $\eta_{\text{inner}}$ | `decide_seed_and_step_policy()`, `compute_inner_lr()` | `iterations`: `seed_locked`, `lock_reason`, `parent_iter_id`, `rolled_back_from`, `rejected_delta_json`, `inner_lr` | `#lineage-badge`, `#lineage-filmstrip`, `#chart-inner-lr` |
| **Eq 5** Hybrid FTS5 BM25 + Nomic Vector RRF, Version Decay & MMR | `retrieve_exemplars_and_fixes()` | `iterations_fts` (`FTS5`), `iterations.embedding_blob`, `iterations.retrieval_audit_json` | `#retrieved-recipes-drawer` |
| **Eq 6** Precision-Weighted LoRA Shrinkage & Concave Burn Guard | `compute_lora_posteriors()` | `lora_posteriors`: `prior_w`, `learned_w`, `spread_s2`, `c_total`, `k_conf`, `k_outer`, `burn_peak_w` | `#lora-catalog-drawer`, `#chart-outer-lr` |
| **Eq 7** Stratified UCB & Disjoint $2\times 2$ Clash Matrix $\Psi$ | `compute_ucb_and_synergy_matrix()` | `lora_pair_stats`: `pair_runs`, `psi_raw`, `psi_shrunk`, `psi_se`, `clash_status` | `#lora-leaderboard`, `#synergy-clash-matrix` |

---

## License

Released under the [MIT License](LICENSE).

