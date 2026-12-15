---
name: anima-prompting
description: >-
  Write, revise, and debug hybrid tag + natural-language prompts, negative prompts, and ComfyUI settings for the Anima
  text-to-image model (Anima-Base, Anima-Aesthetic, Anima-Turbo) for anime, manga, illustration, non-photorealistic art,
  and 18+/NSFW scenes. Use when the user mentions Anima, Anima-Base, Anima-Aesthetic, Anima-Turbo, @anima-prompting, or
  asks for an Anima anime/illustration prompt. Outputs prompt text and settings only; does not run renders or touch
  ComfyUI.
compatibility: >-
  Text-only: no scripts, network, GPU, or ComfyUI endpoint required. Reads references/ from the same folder as this
  SKILL.md on demand when file-read tools are available; falls back cleanly to the rules below if file reads are
  unavailable.
---

# Anima Prompting

Turn a visual brief, rough idea, or tag list into a detailed, copy-ready **Anima** prompt (positive prompt, negative prompt when applicable, and ComfyUI settings).

> **Important:**
> - `anima-prompting` is a **text-only instruction skill**, NOT a callable tool or function. **Never call a tool named `anima-prompting`.**
> - The `references/` folder lives **in the same directory as this `SKILL.md` file** (e.g., `anima-prompting/references/anima-core.md`), **NOT** at the project root. Only use your file-read tool to open a guide from that `references/` subfolder, then write the prompt directly in your reply.

## Core Mental Model

Anima is a 2B-parameter anime, manga, and non-photorealistic illustration model using a **Qwen3 0.6B text encoder** (`qwen_3_06b_base`) and `qwen_image_vae`. It is built for **illustration and art, not photorealism**. Five rules govern every prompt:

1. **Hybrid beats pure tags or bare sentences:** Open with a structured **Tag Header** (quality/safety/count/character/series/`@artist`/core framing & look tags) to lock identity and style, followed by **dense natural-language prose** (3–6 rich sentences) covering subject details, outfit, grounded pose, enumerated scenery, lighting direction, and mood.
2. **Exact Anima tag formatting:**
   - All tags are **lowercase** with **spaces instead of underscores** (`long hair`, `blue eyes`, NOT `long_hair`).
   - **Only `score_*` tags use underscores** (`score_9`..`score_1`).
   - Prefer **Gelbooru** tag names when Danbooru/Gelbooru differ.
   - **Prefix every artist with `@`** (e.g., `@nardack`, `@artist name`). Without `@`, artist influence is very weak. Never put `@` on non-artist words.
3. **Variant-specific quality & negative rules:**
   - **Anima-Aesthetic (default if unspecified):** High-quality finetune with quality tags stripped. `masterpiece, best quality` is optional/safe, but **do NOT use `score_*` tags in positive OR negative prompts** (pushes into slop).
   - **Anima-Base:** Unrefined base; benefits from `masterpiece, best quality, score_7` in positive and `score_1, score_2, score_3` in negative, plus explicit `@artist` or style direction.
   - **Anima-Turbo:** Distilled fast variant at `CFG 1.0, 8–12 steps`; negative prompt is inert at `CFG 1.0` so steer everything positively.
4. **Dense, enumerated detail (no lazy summaries):** Never compress plural props into vague phrases (`posters all over the walls`, `messy desk`, `crowded shelves`). Always invent and describe **3–5 specific individual items** with distinct artwork, colors, placement, and imperfections (peeling tape, curled corners, clutter, scuffs).
5. **Anatomically grounded, camera-consistent poses:** Lock camera angle and weight-bearing support base first. Account for `left leg`, `right leg`, `left hand`, and `right hand` **once** with zero conflicts, obey joint/neck limits (`<= 90` degrees twist), and never describe anatomy or front clothing hidden from the chosen camera angle.

## Default ComfyUI Settings

| Variant | Steps | CFG | Sampler / Scheduler | Resolution (512^2–1536^2) | Text Encoder / VAE |
|---|---:|---:|---|---|---|
| **Anima-Aesthetic** *(default)* | `30–40` | `4.0–5.0` | `er_sde` (sharp/clean) or `euler_a` (softer) or `euler`; optional `beta57` for painterly texture | `1024x1024`, `896x1152`, `1152x896`, `832x1216`, `1216x832` | `qwen_3_06b_base` / `qwen_image_vae` |
| **Anima-Base** | `30–50` | `4.0–5.0` | `er_sde` (default) or `dpmpp_2m_sde_gpu` (creative) or `euler_a` | Same (`~1MP–1.5MP`) | `qwen_3_06b_base` / `qwen_image_vae` |
| **Anima-Turbo** | `8–12` | **`1.0`** | `euler` or `er_sde` | Same (`~1MP–1.5MP`) | `qwen_3_06b_base` / `qwen_image_vae` |

## Workflow (Follow in Order)

1. **Classify the brief:** Identify the Anima variant (default: `Anima-Aesthetic`), safety rating (`safe`, `sensitive`, `nsfw`, `explicit`; default negative style leans **Sensitive/NSFW** unless strictly SFW is requested or the user supplies their own `Positive ... / Negative ...` input), prompt mode (Hybrid default, Pure Tags, or non-anime `ye-pop` / `deviantart`), and aspect ratio. If the user provides their own `Positive ... / Negative ...` blocks, preserve and refine their negative prompt instead of replacing it. Ask only if a missing detail fundamentally changes the scene; otherwise state the assumption briefly and proceed.
2. **Load LoRA catalog + at most ONE domain reference (optional if context is tight):**
   - Look inside the `references/` folder **in the same directory as this `SKILL.md`** (never the project root).
   - **Always check `references/my-loras.md` if present:** If the user names specific LoRAs, look them up and apply their triggers/notes/strengths; otherwise proactively pick **1–3 fitting LoRAs** from `references/my-loras.md` (respecting category, slider `+/-` polarity, and avoiding conflicting stacks). If `my-loras.md` is missing or no LoRA fits, list `LoRAs (ComfyUI Loader): None`.
   - Read **1** matching domain reference from the table below (load a 2nd only if genuinely spanning two routes).
   - *Fallback:* If file-read tools are unavailable or fail, proceed directly using the Hybrid Blueprint and Pre-Flight Checklist below.
3. **Lock framing, camera & support base first:** Pick one shot (`cowboy shot`, `upper body`, `full body`, `wide shot`), one camera angle, one aspect ratio, and what physically supports the character's weight before detailing wardrobe or room clutter.
4. **Draft in Hybrid Format (Tag Header + Detailed Natural Language):**
   - **Line 1 (Tag Header — strict order):** `[quality/meta/year/safety], [count: 1girl/1boy/solo], [character], [series], [@artist], [core shot/framing, hair, eyes, key outfit & style tags]`
   - **Prose Block (must explicitly cover all visual dimensions with rich detail — aim for 120–220+ words total):**
     1. *Subject & Outfit:* Full character appearance (always describe hair, eyes, build, and clothing even for named characters — vital in multi-character scenes).
     2. *Grounded Pose & Action:* Support base, torso/hip angle, exact left/right leg and left/right hand placement (assigned once, zero contradiction), active interaction.
     3. *Enumerated Scenery:* Immediate foreground, walls/surfaces (break plural groups like posters/books/clutter into **3–5 distinct individual items**), furniture, background/window.
     4. *Lighting, Expression & Art Finish:* Exact light source/direction/shadows/rim light, facial expression & gaze (omit if face hidden), rendering finish (cel-shaded, painterly brushwork, soft watercolor, retro 90s anime, etc.).
5. **Run the Pre-Flight Checklist** (fix every failure before outputting), then emit using the exact **Output Shape**.

### Detail Expansion Example (Hybrid Prompt — Bedroom with Posters)

- **Bad (lazy summary):**
  `masterpiece, best quality, safe, 1girl, solo, bedroom, posters on walls, sitting on bed.`
- **Good (enumerated hybrid):**
  ```text
  masterpiece, best quality, newest, safe, 1girl, solo, cowboy shot, wavy dark brown hair, hazel eyes, oversized grey sweater, pleated skirt, bedroom, sitting on bed.

  A young woman with shoulder-length wavy dark brown hair tucked behind her left ear and warm hazel eyes sits cross-legged near the center of an unmade twin bed, angled three-quarters toward the viewer. She wears a slightly oversized heather-grey knit sweater with pushed-up cuffs, a dark pleated skirt, and white ribbed crew socks. Her weight rests evenly over her hips against stacked pillows, with her left forearm resting relaxed across her left knee and her right hand cradling a warm cream ceramic mug against her right thigh as she smiles softly toward the viewer. Behind the wooden headboard, the cream bedroom wall is tiled edge-to-edge with overlapping taped-up posters: a faded deep-blue 90s rock tour print with curled bottom corners, a vibrant crimson mecha anime key visual, a crooked mint-green botanical illustration held by strips of blue painter's tape, a monochrome vintage cityscape print, and a bright yellow retro arcade flyer. Rumpled plaid sheets and a bunched olive blanket cross the mattress, while a scuffed pine nightstand to the left holds stacked manga volumes, a switched-off brass clip lamp, tangled earbuds, and a glass tumbler. Warm late-afternoon sunlight streams through slanted blinds on the right, throwing striped golden light across her sweater, the bedding, and the posters while casting soft blue-tinted shadows into the far corner, rendered with crisp anime linework, rich painterly background detail, and soft atmospheric depth.
  ```

## Reference Routing Table

All files below are inside `references/` **next to this `SKILL.md`** (not at the project root):

| Brief Type | File to Read (relative to this `SKILL.md`) | Notes |
|---|---|---|
| Installed Anima LoRAs (triggers, strengths, notes) | `references/my-loras.md` | Check on every prompt if present (generated by `sync_loras.py`). |
| Tag order, hybrid/NL rules, `ye-pop`/`deviantart`, multi-char, resolutions | `references/anima-core.md` | Core Anima syntax, dataset tags & resolutions (~6.8 KB). |
| Art styles, era/year tags, `@artist` syntax, non-anime painterly looks | `references/anime-styles.md` | Anime/manga, retro, painterly & dataset style recipes (~5.1 KB). |
| Exact human pose & biomechanics | `references/poses.md` | Grounded pose checklist & limb/visibility guardrails (~3.4 KB). |
| Ready-made grounded pose blocks | `references/pose-library.md` | 36 compact pose blocks for standing, action & casual scenes (~10.2 KB). |
| Adult / NSFW / Explicit (18+) | `references/adult.md` | Safety tags, Gelbooru vocab, contact geometry & fixes (~6.7 KB). |
| ComfyUI workflow, Base/Aesthetic/Turbo, samplers & weighting | `references/comfyui-setup.md` | Model files, samplers, `(tag:2)` weighting & troubleshooting (~4.6 KB). |

## Pre-Flight Checklist (Fix Before Output)

- [ ] **Tag syntax valid:** Tags are lowercase with spaces (NOT underscores), except `score_*`; every artist name has an `@` prefix; no stray `@` on non-artist words.
- [ ] **Variant compliance:** On `Anima-Aesthetic`, confirm **zero `score_*` tags** appear in positive or negative prompts. On `Anima-Turbo`, confirm `CFG 1.0` and no reliance on negative prompts.
- [ ] **Safety tag explicitly set:** `safe`, `sensitive`, `nsfw`, or `explicit` is included in the header (prevents drift on under-specified prompts).
- [ ] **No lazy summaries (enumerate collections):** Any plural prop/group (`posters`, `clutter`, `books`, `plants`, `shelves`) is expanded into **3–5 specific individual items** with distinct colors, subjects, placement, and wear.
- [ ] **2-hand / 2-leg accounting & physical plausibility:** Left leg, right leg, left hand, and right hand are each assigned **once** with zero contradiction; body weight has a clear support base; neck turn `<= 90` degrees; no impossible joint bends.
- [ ] **Camera-visibility lock:** Strip any body part, facial feature, or front garment graphic hidden from the chosen camera angle (especially in rear views).
- [ ] **Named characters visually described:** If naming an anime/game character (especially 2+ characters), explicitly state their hair, eyes, and outfit in prose so traits don't swap.
- [ ] **Text kept minimal:** Keep rendered text to single words or very short phrases (describe poster visuals instead of cramming text onto posters).
- [ ] **No A1111 `<lora:...>` syntax in `Positive Prompt`:** ComfyUI loads LoRAs via loader nodes, never inside prompt text.
- [ ] **LoRA triggers woven cleanly into Tag Header / prose:** Include exact trigger words and creator notes for every selected LoRA (never add `@` to non-artist LoRA triggers), and list exact ComfyUI paths under `Settings -> LoRAs (ComfyUI Loader)`.
- [ ] **No photorealistic camera-gear mismatches:** Do not force DSLR/iPhone realism tricks onto Anima unless deliberately mixing a stylized 2.5D look; steer via illustration/anime lighting, linework, shading, and `@artist` or `ye-pop`/`deviantart` style cues.

## Output Shape

Unless the user asks for explanations, pure tags, or troubleshooting, output **only** these blocks with no extra chatter:

```
Positive Prompt
[Tag Header line: quality/meta/year/safety, subject count, character, series, @artist, core visual & framing tags.]

[Dense natural-language prose (3–6 rich sentences) covering subject & outfit, grounded pose & action, enumerated scenery/props, lighting direction & shadows, expression, and illustration finish.]

Negative Prompt
[Default (Anima-Aesthetic Sensitive/NSFW): worst quality, low quality, artist name, blurry, jpeg artifacts, chromatic aberration, censored, mosaic censoring, bar censor, text, signature, watermark. If the user supplied their own Positive/Negative blocks, preserve and refine their Negative Prompt instead of replacing it (only stripping score_1-3 on Aesthetic). Switch censor tags to nsfw, explicit only when strictly SFW is requested; add score_1, score_2, score_3 only for Anima-Base; omit for Anima-Turbo (CFG 1.0).]

Settings
Model: [Anima-Aesthetic / Anima-Base / Anima-Turbo]
Resolution: [width x height]   Aspect ratio: [ratio]
Sampler / Scheduler: [er_sde / normal (or euler_a / euler / beta57)]
Steps: [30–40 (Aesthetic) | 30–50 (Base) | 8–12 (Turbo)]   CFG: [4.5 (Base/Aesthetic) | 1.0 (Turbo)]
LoRAs (ComfyUI Loader):
- [exact ComfyUI relative path from my-loras.md] (strength: [value]) — triggers: [words or none]
```

Never claim a prompt was tested unless it was.
