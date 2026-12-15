# Krea 2 Core Reference

Deep prompt architecture, character consistency, poster/typography rules, composition modules, resolution table, negative-prompt families (for non-Turbo CFG > 1.5 paths), and reverse-engineering reference images.

## 1. What to Describe (Mapped to the 9-Section Template)

Write like a photographer, art director, or concept designer. Avoid meta openers such as `In this image`. Map every visual dimension into its matching section:

- **`== subject ==`:** Type, count, identity, build/proportions, skin/surface details, facial features, hair — only details visible from the chosen camera angle.
- **`== outfit ==`:** Garments, colors, patterns, short quoted text if visible, fit, and fixed state of wear consistent with the pose (omit for inanimate/landscape scenes or fully nude subjects; for partial nudity, state both remaining items and bare zones).
- **`== pose ==`:** Weight-bearing support base, body/torso orientation relative to camera, exact left/right leg and left/right hand placements, head turn.
- **`== action ==`:** Active micro-interaction using ONLY the exact hand/body placements already defined in `== pose ==`, plus overall energy/vibe.
- **`== scenery ==`:** Real or imagined setting broken into walls/surfaces (enumerate 3–5 specific items for any plural decor/clutter), main furniture/foreground, small props, and midground/background/sky. Never introduce important characters here.
- **`== camera ==`:** Shot size, crop boundary, angle, lens/device, aperture, depth of field, foreground/background separation, and subject placement.
- **`== lighting ==`:** Light source, direction, hardness, highlights on skin/surfaces, shadow behavior, haze/reflections, palette.
- **`== expression ==`:** Mouth, eyes, gaze direction, brow, facial flush/micro-expression, mood (omit if face is not visible).
- **`== style ==`:** Concrete medium (`editorial fashion photography`, `candid phone photo`, `Baroque oil painting`), material/skin micro-detail, color fidelity, and grain/texture.

### Token Budget & Prompt Density Modes (Hard 512-Token Ceiling)

Krea 2's Qwen3-VL text encoder was trained on a strict **512-token** sequence budget (~300–350 English words / ~2,000 chars total, including `== section ==` headers and punctuation). Staying inside this ceiling prevents silent tail truncation (official/patched encoders) and out-of-distribution drift or NaN/black latents (unpatched stock ComfyUI).

- **Full Mode (~250–330 words total):** Use for base model generations, no-LoRA scenes, or light realism LoRAs. Keep each section crisp (**20–35 words**, up to ~50 words for `== scenery ==`) and enumerate **2–4 concrete items** for plural clutter instead of writing multi-paragraph essays.
- **LoRA-Compact Mode (~60–110 words / ~300–550 chars total):** Use whenever a strong concept, act, or character LoRA drives the image. Under Turbo's 8 steps, verbose background/lighting prose dilutes attention on the LoRA trigger and fights short-caption LoRA priors. Front-load the subject and exact trigger phrasing across 4–5 tight 1-sentence sections (`== subject ==`, `== pose ==`, `== action ==`, `== scenery ==`, `== camera ==`), omitting non-essential sections while keeping pose and camera visibility explicit:

```text
== subject ==
Completely nude young woman in her early 20s with slim build, fair skin, and long black hair.

== pose ==
Kneeling on a bed leaning forward on both forearms, hips raised, buttocks facing the camera.

== action ==
beinsrt, a thick glass bottle is deeply inserted horizontally into her wide open dilated anus.

== scenery ==
Plain sunlit bedroom with rumpled white sheets and a pale plaster wall.

== camera ==
Rear three-quarter eye-level candid photo, sharp focus on her lower back and hips.
```

## 2. Pre-Draft Input Checklist

Before writing, lock:
1. Main subject, count, identity, and scale.
2. One shot size, one camera angle, one lens/perspective, crop boundary, and aspect ratio.
3. Support base, physically grounded limb positions (2-hand/2-leg check, consistent with camera visibility), and wardrobe/nudity alignment with the pose and action.
4. Appearance anchors (hair, eyes, wardrobe colors, signature props, surface anatomy) using strictly observable visual facts.
5. Environment layers (foreground, midground, background, enumerated props/clutter) with no major characters deferred into `== scenery ==`.
6. Light source/direction, shadow behavior, palette, and atmosphere matched to the brief (avoid unrequested default clichés like `golden hour`, `35mm`, `shallow depth of field`, `cinematic lighting`, or `Kodak Portra 400`).
7. Exact short text to render (if any) and concrete medium/style.

### Observable Prose & Anti-Cliché Rules

- **Describe only what the lens can see:** Cut invisible emotions, symbolism, backstory, and empty praise adjectives.
  - Bad: `a mysterious handsome man` / `an incredibly beautiful woman with a stunning appearance` / `He interacts with her.`
  - Good: `a man with short black hair, sharp facial features, and a clean-shaven face` / `a woman with long black hair, a slim build, and a white sleeveless dress` / `His left hand reaches toward her shoulder while he remains standing behind her.`
- **Adapt optics & lighting to the scene:** Choose deep focus, overcast light, harsh fluorescent, studio strobes, documentary framing, or non-photo mediums whenever they fit the brief better than warm shallow-DOF cinematic defaults.

### Multi-Character Layout & Spatial Ordering (2+ Main Subjects)

When a scene has 2 or more important people, splitting them across separate `== subject ==`, `== outfit ==`, `== pose ==`, and `== expression ==` sections invites attribute bleed. Instead, use **depth-ordered per-character blocks** (`== subject 1 ==`, `== subject 2 ==`, ...) followed by `== action ==`, `== scenery ==`, `== camera ==`, `== lighting ==`, and `== style ==`:

1. **Order by visual anchor / depth:** (1) closest foreground subject → (2) main interacting subject → (3) secondary subject → (4) distant background figure (keep background figures to 2–3 max).
2. **Spatial anchor first:** Open each `== subject N ==` block with where they stand relative to the camera, other subjects, and key objects (`In the foreground on the left, standing shoulder to shoulder with...`, `Seated across the wooden table on the right...`). Integrate spatial relationships inside each character block—do not wait until the end.
3. **Bundle per person:** Inside each `== subject N ==`, state location → identity & observable physical traits → clothing/nudity state → grounded pose with explicit possessive limbs (`his left hand`, `her right knee`) → expression. Keep all important characters out of `== scenery ==`.

For a reference photo, separate observed facts from enhancement choices; a faithful match should not invent prominent objects missing from the reference.

## 3. Character Replacement & Realistic Integration

- When replacing a person in a reference, preserve `== camera ==`, `== lighting ==`, and `== scenery ==`; replace only `== subject ==`, `== outfit ==`, `== expression ==`, and character-specific props. State hair, eyes, build, signature clothing/colors, and expression — a name alone is too thin.
- For an illustrated/anime character placed in a realistic environment, include `matching environmental light, consistent perspective and scale, grounded contact shadows under the feet, natural surface reflections, and distance atmospheric haze`.
- Lock the crop before detailing clothing — do not describe off-frame shoes, lower garments, or hidden anatomy just because they belong to the character.

## 4. Text & Poster Rules

Put exact words to render in double quotes, kept short (1–5 words):

```text
a weathered metal sign reading "OPEN LATE"
a minimalist paper label in the lower right reading "GEOMETRY"
```

- Short single words and brief titles render reliably; long sentences degrade.
- Specify placement, scale, lettering style, surface integration, and any occlusion.
- **Rooms covered in posters:** Describe each poster's **visual artwork, color scheme, subject, mounting tape/tacks, and paper wear** individually (3–5 distinct posters) rather than putting readable quoted text on all of them. Limit quoted words to 1–2 focal posters if needed.

## 5. Composition Modules

Weave these into `== camera ==` and `== scenery ==` when the scene benefits:

- **Vanishing point:** an empty road begins at bottom center and converges sharply to a distant central vanishing point lined with trees, railings, and shadows.
- **Four quadrants:** four architectural or landscape boundaries meet near center, dividing the frame into contrasting color, texture, and light zones.
- **Action perspective:** extreme low-angle wide lens placing a foreshortened foreground hand, shoe, or object close to the lens while the face stays sharp in the upper third.
- **C-shaped motion:** a light trail or sweeping fabric curve wraps from lower-left foreground around the upper edge toward the right.
- **Reflection symmetry:** a centered subject or structure meets still reflective water, mirroring sky and silhouette cleanly.
- **Typography layout:** one bold short word spans the upper/middle background, partially occluded behind the subject.

## 6. Resolution Table, Aspect Stability & LoRA Scaling

Choose resolution tier and aspect ratio based on **LoRA load vs. target micro-detail** (all dimensions divisible by 16):

| Use | Ratio | Typical resolution | Stability / Tradeoff |
| --- | ---: | ---: | --- |
| Portrait / headshot / product / **LoRA anchor** | 1:1 | `1024x1024`, `1280x1280`, `1440x1440`, `1536x1536`, `2048x2048` | Most stable ratio for LoRAs (`1024–1536` best for LoRA adherence; `2048` peak texture, higher drift). |
| Solo vertical portrait | 3:4 | `1024x1360`, `1152x1536`, `1536x2048` | Near-square stability; safe for most LoRAs at `1152x1536`. |
| Broad environment / editorial | 4:3 | `1360x1024`, `1600x1200`, `2048x1536` | Near-square stability; safe for most LoRAs at `1360–1600`. |
| Vertical poster / full-body | 2:3 | `1088x1632` or `1440x2160` | Moderate aspect stretch; simplify LoRA stacks at high res. |
| Wide action / side profile | 3:2 | `1536x1024`, `1632x1088`, `2160x1440` | Moderate aspect stretch; re-tune LoRA weights above 1.5K. |
| Phone vertical | 9:16 | `1080x1920` or `1440x2560` | Higher LoRA drift; prefer light stacks or square-first + outpaint. |
| Cinematic landscape / hero | 16:9 | `1920x1080` or `2048x1152` | Higher LoRA drift; prefer light stacks or square-first + outpaint. |
| Panoramic tension | 21:9 | `2560x1080` or `3440x1440` | Base/light-LoRA only; high duplication/drift risk with concept LoRAs. |

### Resolution Tradeoffs & LoRA Coupling Rules

1. **Square/near-square first for LoRAs:** Most community Krea 2 LoRAs are trained on RAW (`≤ 1024px`) with square/near-square bucket bias. Dial in concept/act LoRAs at **`1:1` (`1024²`–`1536²`)** (or `3:4`/`4:3`) before moving to wide/tall ratios — unless `references/my-loras.md` specifically notes a non-square preference (e.g., `penis_size_krea2_v2_loraholic`). For extreme ratios (`16:9`, `21:9`, `9:16`) with heavy LoRAs, lock the subject in a stable square/near-square render first, then outpaint/expand.
2. **Re-tune LoRA weights & ratios across resolution tiers:** `2048×2048` has **4×** the pixels and latent tokens of `1024×1024`. Under Turbo's 8 steps and `CFG 1.0`, moving up to `2048` shifts effective LoRA balance: realism/detail/slider LoRAs may blow out (requiring lower strength), while RAW-trained concept/act LoRAs may fade or lose geometry (requiring slight weight tuning or staying at `1024–1536`).
3. **`2048` skin texture vs. off-prompt drift:** Native `2048` produces visibly richer pores, hair strands, and surface micro-detail, but Turbo's fixed 8-step budget trades semantic alignment for texture across 4× tokens — raising the chance of going off-prompt. Pair `2048` with concise, geometry-locked prompts and lighter LoRA stacks (or lock composition at `1024–1536` and run a controlled low-denoise refine pass). Never exceed `2048` natively on square frames (base-model subject duplication begins past `2048×2048`).

## 7. Negative-Prompt Families (RAW / CFG > 1.5 Paths Only)

At Turbo `CFG 1.0`, negatives are inert — steer positively in the main prompt. Use these only on RAW (`CFG 3.5`) or pipelines with an active negative branch:

- **General:** `low quality, blurry, pixelated, jpeg artifacts, muddy colours, flat lighting, bad composition, distorted perspective, watermark, logo, text`.
- **People:** `wrong hair colour, wrong eye colour, distorted face, asymmetrical eyes, bad anatomy, extra fingers, missing fingers, broken hands, deformed limbs, cropped face`.
- **Realistic integration:** `cartoon background, fake compositing, mismatched lighting, wrong scale, floating character, no contact shadow, unrealistic perspective`.
- **Landscape:** `empty scene, no depth, weak vanishing point, distorted trees, warped buildings, bad horizon, overexposed sky, dull colours`.
- **Poster text:** `misspelled text, random letters, too much text, unreadable typography, extra words, paragraph text, watermark, logo`.

Drop `text` from the negative list whenever generated text is intended.

## 8. Reverse-Engineering a Reference Image

1. Record only visible facts across all applicable `== section ==` blocks (subject, outfit, grounded pose, enumerated scenery, camera/lens feel, lighting direction, expression, style).
2. Output a faithful version first (no invented major props).
3. Optionally output an enhanced version keeping framing and pose locked while sharpening optics, lighting, and surface textures.
4. Include settings (`Resolution`, `Aspect ratio`, `8 steps, CFG 1.0, shift 1.15, euler / simple`).

## 9. Character Consistency Across Scenes

Build a reusable `== subject ==` block naming concrete, checkable visual facts: age, build, skin tone, hair color/length/parting/tie height, eye color, face shape, and one countable marker (specific freckle patch, mole location, scar, or tattoo).

- Reuse `== subject ==` verbatim across scenes (trimming front-only features if switching to a rear-view camera).
- Keep transient scene state (flush, sweat, expression, lighting) out of the reusable identity block — place those in `== expression ==`, `== action ==`, and `== lighting ==`.
- Pin clothing colors and fixed wear states in `== outfit ==` every time; unpinned attributes drift.
- Nouns bind and intensifiers amplify — if a body feature renders exaggerated, drop the intensifier before dropping the noun.
