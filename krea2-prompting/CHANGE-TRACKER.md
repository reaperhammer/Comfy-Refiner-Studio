# Krea 2 Prompting Skill — Change Tracker & Design Rationale

> **Purpose:** Record *why* every major rule in `krea2-prompting` exists, what failure mode it solved, and what tradeoffs were accepted—so future edits (manual or via Refiner Studio's Skill Learner) do not re-introduce solved bugs or silently contradict earlier constraints.
>
> **Placement note:** This file lives alongside `SKILL.md` (not inside `references/`) so Refiner Studio does **not** inject it into Phase A LLM context or treat it as an editable prompt reference. Read it *before* making architectural changes to `SKILL.md`, `references/*.md`, or `refiner_studio/vlm_client.py`, and append an entry whenever you alter a rule or invariant.

---

## Non-Negotiable Invariants (Check Before Changing Anything)

| Invariant | Current Rule | Why It Exists (Failure Mode If Broken) |
|---|---|---|
| **Turbo Sampler Lock** | `8 steps`, `CFG 1.0`, `shift (mu) 1.15`, `euler / simple` | ComfyUI literal `CFG 0.0` produces broken unconditional noise; `CFG > 1.5` or `50 steps` shreds textures and oversaturates the 8-step distilled schedule. |
| **Hard 512-Token Ceiling** | Keep every prompt strictly `≤ 512 tokens` (~300–350 words / ~2,000 chars max) | Krea 2's Qwen3-VL encoder was trained on `max_sequence_length=512`. Exceeding it **silently truncates** tail sections in official/patched nodes or goes out-of-distribution into drift / **NaN black outputs** in unpatched stock ComfyUI (`Comfy-Org/ComfyUI` #14782 / #14849). |
| **Two Density Modes (Full vs. LoRA-Compact)** | Full Mode (~250–330 words, 2–4 enumerated items) for base/light-LoRA; **LoRA-Compact Mode** (~60–110 words / ~300–550 chars, 4–5 tight sections) when a concept/act/char LoRA drives the shot | Old `30–60+ words/section` rule regularly hit 3,300+ chars (~750–850 tokens), both overflowing the 512-token cap and drowning out short-caption LoRA triggers under 8-step attention. **Never** make `LoRA-Compact` vague on pose/camera angle—strip background clutter, not geometry. |
| **Resolution ↔ LoRA Coupling** | Start square/near-square `1024–1536` (`1:1`, `3:4`, `4:3`) for concept/act LoRAs; use native `2048` for base/light-LoRA skin texture; avoid `>2048` | `2048²` has **4×** the latent tokens of `1024²` while most LoRAs are trained on RAW `≤ 1024px` (square-heavy buckets). Moving to `2048` boosts skin texture but raises off-prompt drift and shifts LoRA strengths/ratios (blowing out realism/sliders or fading concept LoRAs). `>2048` causes base-model subject duplication. Respect per-LoRA exceptions in `references/my-loras.md` (e.g., aspect-specific concept LoRAs that prefer wide/tall). |
| **Act-First LoRA Priority** | For specific NSFW acts, act/geometry LoRAs (`general`) outrank face/style LoRAs (`insta_group`); fix camera visibility before raising weights | Face/realism LoRAs compete with body-geometry LoRAs without creating the act; no LoRA weight can rescue an orifice hidden by camera angle. |
| **`== section ==` Schema & Injection Sync** | Preserve `== section ==` headers (omitting unused sections cleanly) and keep `vlm_client.SKILL_MD_MAX_CHARS` == `skill_learner.SKILL_MD_BUDGET` ≥ `len(SKILL.md)` | Refiner Studio (`vlm_client.py`) builds prompts from a JSON `sections` dict (skipping empty strings) and slices `SKILL.md` at `SKILL_MD_MAX_CHARS` (currently `26,000` vs. ~20.3k file size). Letting `SKILL.md` exceed the cap silently blinds Phase A to the Pre-Flight Checklist and Output Shape. |

---

## Chronological Evolution Log (Newest First)

### 2026-12-15 — 512-Token Ceiling, LoRA-Compact Mode, Resolution–LoRA Coupling & Refiner Budget Sync
- **Files changed:** `SKILL.md`, `references/krea2-core.md`, `references/comfyui-setup.md`, `refiner_studio/vlm_client.py`, `refiner_studio/skill_learner.py`, `refiner_studio/static/js/skill_learn_modal.js`
- **Trigger / Empirical evidence:**
  1. Live Krea 2 testing showed short prompts (~340 chars) focusing on LoRA triggers + simple subject/background consistently outperforming long ~3,340-char prompts when using concept LoRAs.
  2. Live testing showed LoRA strengths/mixes calibrated at `1024×1024` broke at `2048×2048`; LoRAs were most stable at square resolutions and degraded at wide/tall aspect ratios.
  3. Live testing at `2048×2048` produced dramatically better skin texture but a much higher tendency to go completely off-prompt.
  4. Architecture audit confirmed Krea 2's Qwen3-VL encoder uses a **512-token** conditioning contract (`Comfy-Org/ComfyUI` #14782 / #14849): >512 tokens either silently truncates (official/patched) or runs OOD into drift / NaN black latents (unpatched ComfyUI). The previous `30–60+ words/section` rule regularly generated 700–850+ tokens.
  5. Codebase audit discovered `SKILL.md` (~17k chars before edit, ~20.3k after) was being truncated at `10,000` chars (line 84) by `VLMClient.SKILL_MD_MAX_CHARS`, hiding the entire Pre-Flight Checklist and Output Shape from Refiner Studio Phase A.
- **What changed:**
  - Enforced the hard `≤ 512 tokens` ceiling across all modes and lowered Full Mode targets from `30–60+ words/section` (`60–100+` scenery) to `20–35 words/section` (~50 scenery, ~250–330 words total, 2–4 enumerated items).
  - Added **LoRA-Compact Mode** (~60–110 words / ~300–550 chars across 4–5 crisp 1-sentence `== section ==` blocks) for primary concept/act/character LoRAs—retaining `== section ==` compatibility with Refiner Studio while cutting attention-diluting scenery/style essays.
  - Replaced the rigid `Native 2048; avoid 1024-then-upscale` rule with a tiered resolution strategy (`1024–1536` square/near-square for LoRA stability vs. `1536–2048` native for base/light-LoRA skin texture, noting `>2048` duplication and resolution-coupled LoRA weight re-tuning).
  - Documented the 512-token truncation/NaN failure mode and 4 new diagnostic rows in `references/comfyui-setup.md`, plus a side-by-side LoRA-Compact example in `references/krea2-core.md`.
  - Raised `SKILL_MD_MAX_CHARS` and `SKILL_MD_BUDGET` from `10,000` to `26,000` chars (dynamically reflected in `pipeline_usage` and UI guardrails).
- **Watch-outs for future edits:**
  - **Do not** re-inflate Full Mode word targets past ~330 words total or re-impose mandatory 3–5 item scenery enumeration on LoRA-Compact scenes.
  - **Do not** hardcode a one-way "always raise" or "always lower" LoRA multiplier when moving `1024 → 2048`; realism/slider LoRAs and concept/act LoRAs shift in different directions.
  - **Do not** make `1:1` an absolute ban on non-square ratios; keep honoring per-LoRA aspect overrides in `references/my-loras.md`.

### 2026-12-14 (`0b663c1`) — Empirical LoRA Strength Caps & Anti-Defect Guardrails in `adult.md`
- **Files changed:** `references/adult.md`
- **Why:** Learned from Refiner Studio human-rated campaign runs (`## User-Learned Preferences`): pushing anatomy LoRAs above measured sweet spots caused burn/deformation, and multi-action explicit prompts produced extra limbs and plastic skin.
- **What changed:** Added explicit safe strength ceiling guardrails for specialized anatomy/action LoRAs, one-clear-action-per-subject simplification, and matte-skin / intact-limb anti-defect phrasing under `## User-Learned Preferences`.
- **Watch-out:** Keep `## User-Learned Preferences` near the top of `references/adult.md` (within `SKILL_REF_MAX_CHARS = 2600`) so Refiner Studio Phase A always sees it.

### 2026-12-14 (`12d5200`) — Act-First LoRA Selection Priority (NSFW Acts)
- **Files changed:** `SKILL.md`
- **Why:** Planners repeatedly loaded `insta_group` realism/face LoRAs on explicit-act briefs, starving or fighting act-geometry LoRAs, and tried cranking LoRA weights even when the camera angle hid the target anatomy.
- **What changed:** Added `## LoRA Selection Priority (NSFW Acts)` establishing: act/geometry LoRAs win → drop face/style LoRAs first → one primary + at most one helper (never stack competing insertion LoRAs) → fix camera angle before touching weights.

### 2026-12-12 (`ff8a8d1`) — Multi-Character Depth Ordering, Anti-Cliché & Wardrobe/Nudity Lock
- **Files changed:** `SKILL.md`, `references/krea2-core.md`, `references/adult.md`
- **Why:** Two-person prompts bled traits across characters when split across shared `== subject ==`/`== outfit ==`/`== pose ==` blocks; LLMs defaulted to `golden hour, 35mm, shallow DOF, Kodak Portra 400` regardless of brief; nude/partially clothed scenes suffered contradictions (e.g., clothes in `== outfit ==` covering anatomy described as exposed in `== action ==`).
- **What changed:** Added depth-ordered `== subject N ==` per-character bundling for 2+ main subjects, banned unrequested style/lighting clichés, and enforced strict covered-vs-bare consistency (stating `completely nude` in `== subject ==` and omitting `== outfit ==` rather than using negations like `no clothes`).

### 2026-12-12 (`58cab52`) — Local Civitai LoRA Catalog Integration (`my-loras.md`)
- **Files changed:** `SKILL.md` (and `sync_loras.py`)
- **Why:** LLMs hallucinated LoRA filenames, forgot trigger phrases, or injected A1111 `<lora:...:0.8>` tags into Krea 2 prompts (which ComfyUI ignores as garbage text).
- **What changed:** Wired `references/my-loras.md` into Workflow Step 2, banned `<lora:...>` in `Positive Prompt`, and standardized `Settings -> LoRAs (ComfyUI Loader)` using exact ComfyUI relative paths, triggers, and slider `+/-` polarity notes.

### 2026-11-19 (`c7395ba`) — Reference Alignment & Compaction for Local 20B Models
- **Files changed:** `SKILL.md`, all 11 `references/*.md` files
- **Why:** Early reference docs had inconsistent formatting and bloated pose/style blocks that overwhelmed smaller local 20B planners and degraded adherence to the 9-section template.
- **What changed:** Unified every reference around the `== section ==` template and trimmed ~990 lines of redundant prose (notably compacting `pose-library.md` into 36 tight verified pose blocks).

### 2026-11-19 (`59f1aa5`) — Detail Enumeration & Anatomical / Camera-Visibility Guardrails
- **Files changed:** `SKILL.md`
- **Why:** Vague plural summaries (`messy room`, `posters on wall`) produced generic AI slop; conflicting limb assignments between `== pose ==` and `== action ==` caused 3-arm/twisted-neck anatomy; describing front-only features in rear shots caused impossible body twists.
- **What changed:** Added concrete item enumeration, single-source-of-truth 2-hand/2-leg accounting in `== pose ==`, gravity/joint-limit checks, and the camera-visibility lock. *(Note: the 30–60+ word enumeration target introduced here was later right-sized on 2026-12-15 to stay inside Krea 2's 512-token ceiling and support LoRA-Compact Mode.)*

### 2026-11-19 (`b4205b4`) — Baseline Krea 2 Prompting Skill
- **Files changed:** Initial creation of `SKILL.md` + `references/`
- **Why:** Established Krea 2 Turbo's core Qwen3-VL natural-language mental model, 9-section `== section ==` structure, `CFG 1.0` / 8-step / `shift 1.15` / `euler simple` ComfyUI baseline, no-negation positive steering, and domain reference routing.

---

## Template for Future Entries

```markdown
### YYYY-MM-DD (`<commit>` or `uncommitted`) — Short Title
- **Files changed:** `SKILL.md`, ...
- **Trigger / Empirical evidence:** What failed, drifted, or was verified (include runs, token/res numbers, or issues).
- **What changed:** Bullet list of exact rule additions, edits, or removals.
- **Watch-outs for future edits:** What NOT to regress or over-generalize.
```
