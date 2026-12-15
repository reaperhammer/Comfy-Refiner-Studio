---
name: krea2-prompting
description: >-
  Write, revise, and debug structured natural-language prompts and ComfyUI settings for Krea 2 and Krea 2 Turbo image
  generation (photorealism, portraits, products, architecture, styles, poses, giant-scale scenes, and 18+/NSFW). Use
  when the user mentions Krea, Krea 2, Qwen3-VL prompting, ComfyUI image prompts, or asks to write/enhance an image
  prompt when no other image model is specified. Outputs prompt text and settings only; does not run renders or touch
  ComfyUI.
compatibility: >-
  Text-only: no scripts, network, GPU, or ComfyUI endpoint required. Reads references/ from the same folder as this
  SKILL.md on demand when file-read tools are available; falls back cleanly to the rules below if file reads are
  unavailable.
---

# Krea 2 Turbo Prompting

Turn a visual brief, rough prompt, or scene idea into a detailed, copy-ready Krea 2 Turbo prompt using the structured `== section ==` format plus ComfyUI settings.

> **Important:**
> - `krea2-prompting` is a **text-only instruction skill**, NOT a callable tool or function. **Never call a tool named `krea2-prompting`.**
> - The `references/` folder lives **in the same directory as this `SKILL.md` file** (e.g., `krea2-prompting/references/photoreal.md`), **NOT** at the project root. Only use your file-read tool to open a guide from that `references/` subfolder, then write the prompt directly in your reply.

## Core Mental Model

Krea 2 uses **Qwen3-VL**, a language model text encoder (not CLIP/T5). Four rules govern every prompt:

1. **Hard 512-token ceiling & density mode (Full vs. LoRA-Compact):** Krea 2's Qwen3-VL encoder is trained on a strict **512-token** conditioning budget (~300–350 words / ~2,000 chars max). Exceeding 512 tokens silently truncates tail sections (official/patched nodes) or causes out-of-distribution drift and NaN/black outputs (unpatched stock ComfyUI). Match prompt density to LoRA load:
   - **Full Mode (base model, no LoRA, or light realism LoRA):** Tight 9-section prose (**20–35 words/section**, up to ~50 words for `== scenery ==`, **~250–330 words total**). Replace vague plural summaries (`posters all over the walls`, `messy desk`) with **2–4 specific individual items** (distinct colors, materials, placement, wear).
   - **LoRA-Compact Mode (primary concept, act, or character LoRA):** Target **~60–110 words (~300–550 chars total)** across 4–5 crisp 1-sentence `== section ==` blocks (`subject`, `pose`, `action` with exact trigger phrasing, minimal `scenery`, `camera`). Strip enumerated clutter and long style/lighting essays so the LoRA drives the look without 8-step attention dilution, while keeping pose and camera visibility explicit.
2. **Front-load the subject & LoRA triggers:** Put `== subject ==` (and primary LoRA trigger/core action early) at the top so the highest-priority semantics sit safely inside the front of the 512-token window.
3. **Anatomically grounded, camera-consistent poses & coverage:** Every human pose must obey real gravity, joint hinge limits, and the chosen camera angle. Assign each limb (`left leg`, `right leg`, `left hand`, `right hand`) **once** with zero conflicts between `== pose ==` and `== action ==`, keep garment drape/fit consistent with the pose and bare/covered zones (zero wardrobe or nudity contradictions), and never describe body parts or clothing details hidden from the camera's viewpoint.
4. **Observable visuals over buzzwords, poetry, or default clichés:** Replace generic filler (`8k, masterpiece, ultra realistic`), unseeable subjective adjectives (`mysterious, stunning, incredibly beautiful`), vague verbs (`interacts with`), and negations (`no CGI, no clothes, no hat`) with concrete anatomy, actions, camera optics, lighting, and surface details. **No default style clichés:** never slap `golden hour`, `35mm lens`, `shallow depth of field`, `cinematic lighting`, or `Kodak Portra 400` onto a prompt by habit—adapt style, lens, and light to the actual brief.

## Default ComfyUI Settings (Krea 2 Turbo)

| Setting | Default | Notes |
|---|---|---|
| Steps | `8` | Turbo is distilled to 8 steps; higher steps add noise. |
| CFG | **`1.0`** | **Critical:** ComfyUI `0.0` breaks output; > `1.5` oversaturates. Negatives are inert at `1.0`. |
| Shift (mu) | `1.15` | Set on the `ModelSampling` node. |
| Sampler / Scheduler | `euler` / `simple` | Official default (`beta` also works). |
| Resolution | `1024–1536` (LoRA) / Native `2048` (base) | Div by 16. Start square/near-square `1024–1536` for LoRA stability & prompt adherence; native `2048` boosts skin/material texture on base/light-LoRA scenes but raises off-prompt drift (avoid `> 2048`: subject duplication). |
| Token Budget | `≤ 512 tokens` | Hard ceiling (~300–350 words Full Mode; ~60–110 words / 300–550 chars LoRA-Compact Mode). |
| Text Encoder / VAE | `qwen3vl_4b` / `qwen_image_vae` | Community NSFW finetunes may specify different values on their model card. |

Aspect ratios: `1:1` (product/portrait & most stable for LoRAs), `3:4` or `4:3` (near-square stability), `16:9` (cinematic/hero), `21:9` (panoramic), `2:3` or `9:16` (poster/phone).

**Resolution ↔ LoRA strength coupling:** `2048²` has 4× the pixels/latent tokens of `1024²`, and most community LoRAs are trained on RAW at `≤ 1024px`. Never assume a tuned `1024` stack transfers 1:1 to `2048` or extreme ratios — re-tune strengths and mixing ratios per resolution tier (realism/detail/slider LoRAs may blow out and need lowering; concept/act LoRAs may fade or drift), and respect per-LoRA aspect notes in `references/my-loras.md`.

## Workflow (Follow in Order)

1. **Classify the brief:** Identify the primary route (photoreal, style, pose, adult, giant-scale, or ComfyUI setup) and hard constraints (text to render, aspect ratio, number of subjects, fixed details). Ask only if a missing detail fundamentally changes the scene; otherwise state your assumption briefly and proceed.
2. **Load LoRA catalog + at most ONE domain reference (optional if context is tight):**
   - Look inside the `references/` folder **in the same directory as this `SKILL.md`** (never the project root).
   - **Always check `references/my-loras.md` if present:** If the user names specific LoRAs, look them up and apply their triggers/notes/strengths; otherwise proactively pick **1–3 fitting LoRAs** from `references/my-loras.md` (respecting category, slider `+/-` polarity, and avoiding conflicting stacks). If `my-loras.md` is missing or no LoRA fits, list `LoRAs (ComfyUI Loader): None`.
   - Read **1** matching domain reference from the table below (load a 2nd only if the brief genuinely spans two routes).
   - *Fallback:* If file-read tools are unavailable or fail, proceed directly using the Section Template and Pre-Flight Checklist below.
3. **Lock camera & physical geometry first:** Choose one shot size, one camera angle, one crop, one aspect ratio, and the subject's weight-bearing support base (standing, seated, kneeling, lying) *before* detailing wardrobe, hands, or scenery.
4. **Draft using the 9-Section Template (Full Mode vs. LoRA-Compact Mode, or Multi-Character Variant for 2+ main subjects):**
   - **Pick density mode first (both strictly `≤ 512 tokens`):**
     - **Full Mode (no LoRA or light realism LoRA):** Fill applicable `== section ==` blocks with concise, concrete visual detail (**20–35 words/section**, up to **~50 words** for `== scenery ==`, **~250–330 words total**). Expand plural props/collections into **2–4 distinct individual items** (see example below).
     - **LoRA-Compact Mode (primary concept, act, or character LoRA):** Target **~60–110 words (~300–550 chars total)** using 4–5 crisp 1-sentence sections (`== subject ==`, `== pose ==`, `== action ==` with exact trigger phrasing, minimal `== scenery ==`, `== camera ==`). Omit (or leave blank) `== lighting ==`, `== style ==`, `== expression ==`, and `== outfit ==` (if nude) unless essential; skip multi-item scenery enumeration so the LoRA carries style/concept cleanly.
   - Treat `== pose ==` as the **single source of truth** for all limb placements (`left leg`, `right leg`, `left hand`, `right hand`). `== action ==` must only refine what those exact already-placed hands/body are doing—never relocate a limb or introduce a conflicting held prop.
   - **Multi-character scenes (2+ main subjects):** Replace `== subject ==` / `== outfit ==` / `== pose ==` / `== expression ==` with depth-ordered per-character blocks (`== subject 1 ==`, `== subject 2 ==`, etc.: closest foreground anchor → main interacting → secondary → background). Start each block with exact spatial position and relationship to the camera/other characters, then bundle that character's identity, outfit/nudity state, grounded pose (with possessive limbs), and expression so attributes never bleed across people. Follow with `== action ==` (shared interaction), `== scenery ==` (never introduce important characters here), `== camera ==`, `== lighting ==`, and `== style ==`.
   - **Omit inapplicable sections cleanly:** Omit `== outfit ==` and `== expression ==` for pure landscapes or inanimate products. For **fully nude subjects**, state `completely nude` / `bare body` directly in `== subject ==` and **omit `== outfit ==`** (never write negations like `no clothes`; if wearing only accessories like stockings or jewelry, keep `== outfit ==` strictly to those items plus explicit bare zones).
5. **Run the Pre-Flight Checklist** (fix every failure before outputting), then emit using the exact **Output Shape**.

### Detail Expansion Example (Scenery)

- **Bad (lazy summary):** `a cluttered bedroom with posters all over the walls, a messy bed, and a nightstand`
- **Good (enumerated items):** `a cramped bedroom whose cream plaster walls are tiled edge-to-edge with overlapping taped-up posters—a faded dark-blue 90s rock tour poster with curled corners, a glossy crimson anime film print, a crooked neon-green skate sticker collage held up by blue painter's tape, and a creased monochrome band photo; an unmade twin bed with rumpled plaid sheets and a kicked-back grey duvet; a scuffed pine nightstand crowded with stacked paperbacks, a chipped ceramic mug, tangled earbud wires, and a warm clip-on desk lamp; afternoon daylight filtering through slightly crooked white blinds`

## LoRA Selection Priority (NSFW Acts)

When the brief's core is a **specific sexual act** (insertion, penetration, fisting, fluids), pick LoRAs by what they *do*, not how polished their renders look:

- **Act/geometry LoRAs win:** Prefer `general` category entries from `references/my-loras.md` that map directly onto the target act or body geometry (with their exact catalog trigger phrases and orientation wording). These give the act a real anatomical target; realism-only LoRAs just paint over whatever the base model guesses.
- **Face/style LoRAs drop first:** `insta_group` / realism / face-shaping entries shape *appearance*, not acts — they compete with body-geometry LoRAs without helping. Keep at most one as a low-strength skin/fabric realism support and cut facial/expression LoRAs entirely when the act is failing.
- **One primary + at most one helper:** Never stack multiple competing act/insertion LoRAs; use one act-specific primary (~0.7–0.8) plus one geometry helper (~0.5) if needed.
- **Angle before weights:** If the act's orifice isn't visible from the chosen camera angle, no LoRA can rescue the scene — fix pose/camera first (see `references/adult.md` rear-view rules), then revisit LoRAs.
- **Compact prompt & square-first stability:** When a concept/act LoRA drives the shot, switch to **LoRA-Compact Mode** (~300–550 chars) and start at square/near-square **`1024×1024`–`1536×1536`** (unless `my-loras.md` notes a specific wide/tall requirement for a LoRA). Re-tune LoRA weights/ratios if moving to `2048` or wide/tall ratios — or lock composition square first, then refine/outpaint.

## Reference Routing Table

All files below are inside `references/` **next to this `SKILL.md`** (not at the project root):

| Brief Type | File to Read (relative to this `SKILL.md`) | Notes |
|---|---|---|
| Installed Krea 2 LoRAs (triggers, strengths, notes) | `references/my-loras.md` | Check on every prompt if present (generated by `sync_loras.py`). |
| Realistic photo, portrait, product, architecture | `references/photoreal.md` | Default for realistic scenes (~8.7 KB). |
| Prompt structure, resolutions, posters/text, consistency | `references/krea2-core.md` | Deep architecture, multi-character layout & resolution table (~10.4 KB). |
| Exact human pose needed | `references/poses.md` | Biomechanics checklist & pose guardrails (~4.3 KB). |
| Ready-made pose blocks | `references/pose-library.md` | 36 compact `== pose ==` blocks (~10.2 KB). |
| Specific artistic or visual style | `references/styles.md` | 285-entry style index & formulas (~11.1 KB). |
| Adult / NSFW (18+) | `references/adult.md` | Explicit vocab, coverage/nudity lock, geometry & failure fixes (~13.3 KB). |
| Megastructures / colossal cities | `references/megastructure.md` | Scale rules & surface units (~6.2 KB). |
| Kaiju / giant monsters | `references/colossal-monsters.md` | Giant beast scale (~5.2 KB). |
| Pure biological giant creatures | `references/pure-organic-monsters.md` | Organic-only giant creatures (~5.5 KB). |
| Cosmic / eldritch horror | `references/cosmic-horror.md` | Eldritch scale & dread (~4.9 KB). |
| ComfyUI nodes, weighting, troubleshooting | `references/comfyui-setup.md` | `Krea2PromptWeight` & graph setup (~6.0 KB). |

## Pre-Flight Checklist (Fix Before Output)

- [ ] **512-token ceiling & density mode:** Total prompt stays strictly under **512 tokens** (~250–330 words max in Full Mode; ~60–110 words / ~300–550 chars in LoRA-Compact Mode when a primary concept, act, or character LoRA is active).
- [ ] **No lazy summaries in Full Mode (enumerate collections):** In Full Mode, any plural prop/group (`posters`, `clutter`, `plants`, `shelves`, `decor`) is broken into 2–4 concrete individual items with distinct colors, placement, and imperfections (intentionally omitted in LoRA-Compact Mode to avoid diluting the LoRA).
- [ ] **2-hand / 2-leg accounting (zero conflict):** Left hand, right hand, left leg, and right leg are each assigned **once** in `== pose ==`; `== action ==` matches those exact placements with no extra limbs, conflicting grips, or impossible reaches.
- [ ] **Gravity, joint limits & reachability:** State what physically supports the body's weight (floor, mattress, chair, railing). Keep neck twist <= 90 degrees relative to shoulders, elbows/knees within natural hinge limits, and prefer grounded static positions over stacked mid-motion contortions.
- [ ] **Wardrobe, pose drape & nudity consistency:** Garment fit/drape matches the pose; for nude or partially clothed/NSFW scenes, every section agrees on exact covered vs. bare zones (no garment in `== outfit ==` covering anatomy described as exposed or acted on; fully nude subjects state `completely nude` and omit `== outfit ==`; discarded garments live only in `== scenery ==`).
- [ ] **Multi-character depth order & separation (2+ people):** Subjects are ordered closest-to-farthest in separate `== subject N ==` blocks with explicit spatial anchors/relationships and possessive limbs; no important characters are introduced late inside `== scenery ==`.
- [ ] **Camera-visibility lock:** Remove any detail in `== subject ==`, `== outfit ==`, `== pose ==`, or `== expression ==` that cannot physically be seen from the angle in `== camera ==` (e.g., omit front-only shirt graphics, chest, or full frontal facial features in a rear shot).
- [ ] **No negations anywhere:** Rewrite `no hat`, `no clothes`, `no people`, `no cinematic color grading`, `no CGI artifacts` -> `bareheaded`, `completely nude`, `an empty street`, `neutral ungraded color`, `authentic candid photograph look`.
- [ ] **Observable facts & no default clichés:** Cut buzzwords (`8k, masterpiece`), invisible subjective prose (`mysterious, stunning, incredibly beautiful`, symbolism, backstory), vague actions (`interacts with`), and unrequested default clichés (`golden hour`, `35mm`, `shallow DOF`, `cinematic lighting`). Specify real optics, light physics, foreground/background separation, and surface micro-detail matched to the brief.
- [ ] **No `(word:1.3)` weighting syntax** unless the user specifically uses `Krea2PromptWeight` (KJNodes). Use stronger, more specific words instead (`oxblood` beats `(red:1.4)`).
- [ ] **Rendered text in double quotes & short:** e.g., `"ITALIA"` or `a neon sign reading "OPEN LATE"` (under ~5 words; describe poster visual artwork instead of cramming readable text onto multiple posters).
- [ ] **No A1111 `<lora:...>` syntax in `Positive Prompt`:** ComfyUI loads LoRAs via loader nodes, never inside prompt text.
- [ ] **LoRA triggers & usage tips applied:** Include exact trigger words and creator phrasing rules (e.g., adjective placement, slider `+/-` strength sign) for every selected LoRA, and list exact ComfyUI paths under `Settings -> LoRAs (ComfyUI Loader)`.
- [ ] **Act-first LoRA priority & resolution stability:** When a specific sexual act is the scene's core, act/geometry LoRAs outrank `insta_group` realism/facial LoRAs; facial/expression LoRAs are cut first and only one low-strength realism support remains. Match resolution/aspect to LoRA load (`1024–1536` square/near-square for LoRA stability unless `my-loras.md` notes otherwise; re-tune strengths if scaling to `2048`).
- [ ] **Single-variable revision:** If revising a user's existing prompt, change only the requested section/variable and keep the rest intact.

## Output Shape

Unless the user asks for explanations or troubleshooting, output **only** these blocks with no extra chatter:

```
Positive Prompt
== subject ==
[age/type, build/proportions, skin/surface details, facial features, hair — only attributes visible from the chosen camera angle]

== outfit ==
[garments, colors, patterns, short text in quotes if visible, fit, state of wear]

== pose ==
[weight-bearing support base, torso/hip angle relative to camera, left & right leg placement, exact left & right hand placement, head turn]

== action ==
[active micro-interaction using ONLY the exact hand/body positions set in == pose == — never move a limb or add a conflicting prop — plus overall vibe]

== scenery ==
[walls & wall decor (enumerate 3–5 distinct items if decorated), immediate foreground & main furniture/fabrics, surface clutter & small props, midground/background & window/sky]

== camera ==
[camera/device or film stock, lens focal length, aperture, framing, angle, focus/DOF, foreground/background separation]

== lighting ==
[light source, direction, quality, highlights on skin/surfaces, shadow behavior]

== expression ==
[mouth, eyes, gaze direction, brow, facial flush/micro-expression, mood — omit if face is not visible]

== style ==
[photographic/artistic medium, skin/material micro-detail, color fidelity, grain/texture]

Settings
Resolution: [width x height]   Aspect ratio: [ratio]
Krea 2 Turbo (ComfyUI): 8 steps, CFG 1.0, shift 1.15, euler / simple
LoRAs (ComfyUI Loader):
- [exact ComfyUI relative path from my-loras.md] (strength: [value]) — triggers: [words or none]
```

*(In **LoRA-Compact Mode**, output only the 4–5 essential `== section ==` blocks — `subject`, `pose`, `action`, `scenery`, `camera`, plus `outfit`/`expression` only if required — at 1 crisp sentence each, ~300–550 chars total. For 2+ main characters, replace `== subject ==`, `== outfit ==`, `== pose ==`, and `== expression ==` with depth-ordered `== subject 1 ==`, `== subject 2 ==` blocks—each starting with spatial position/relationship and bundling that person's identity, outfit/nudity state, pose, and expression—followed by `== action ==`, `== scenery ==`, `== camera ==`, `== lighting ==`, `== style ==`, and `Settings`.)*

Add a short `Negative Prompt` block **only** if suppressing a specific recurring artifact (or when using a non-Turbo CFG > 1.5 path). Never claim a prompt was tested unless it was.
