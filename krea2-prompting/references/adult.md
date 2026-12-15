# Adult / NSFW Photography Reference

Prompting guidance for adult glamour, boudoir, pin-up, editorial nude, and explicit photography (18+ only) on Krea 2 Turbo. The same realism rules as `photoreal.md` apply (concrete camera, light, and skin texture), plus one governing rule:

**The model renders exactly what is stated and hedges the rest.**

## User-Learned Preferences

<!-- Managed by Refiner Studio "Learn Skill": add or distill your own measured LoRA strength caps, anatomy guardrails, and preferred style phrasing here. -->
- **Baseline Guardrail (Replace/Extend via Learn Skill):** Keep `CFG=1.0`, 8-step Turbo settings, and the 9-section `== ... ==` format unchanged. Cap specialized anatomy/action LoRAs at empirically measured sweet spots from your `my-loras.md` catalog rather than pushing above recommended limits. For multi-subject or explicit action scenes, simplify to one clear physical action per subject and state contact points concretely. Add anti-defect phrasing in style/pose (`matte natural skin with pores and subtle imperfections`, `exactly two intact arms and legs`, `five fingers per visible hand or natural hand occlusion`, no plastic sheen) as needed.

## 1. Explicitness & Register Control

Write like a director describing what the camera physically sees in plain adult words. Euphemisms (`intimate area`, `womanhood`, `barely covered`) cause the model to hedge, obscure anatomy, or angle hips away.

Name the register clearly in `== camera ==` and `== style ==`:
- **Glamour / boudoir:** `boudoir photography, silk lingerie, warm bedside lamplight, intimate mood`.
- **Pin-up:** `1950s pin-up photograph, playful pose, saturated retro palette, studio strobe`.
- **Fine-art nude:** `fine-art nude study, sculptural side light, matte natural skin, muted palette, film grain`.
- **Explicit / amateur candid:** Put camera register first (`amateur smartphone photograph, harsh direct flash, deep shadows` or `90s camcorder still frame, grainy`) — burying amateur cues at the end lets a polished studio look take over.

### Clothing & Nudity Consistency (Zero Contradictions)

Every section (`== subject ==`, `== outfit ==`, `== pose ==`, `== action ==`, and `== scenery ==`) must agree 100% on what is covered, displaced, or bare. Never list a covering garment (`matching black lace panties`, `tight jeans`, `zipped dress`) in `== outfit ==` while describing exposed breasts, bare vulva, fingering, toy insertion, or penetration—Krea 2 will hallucinate phantom fabric over the anatomy or fuse clothing into skin.

1. **Fully nude:** State `completely nude` / `bare body` explicitly in `== subject ==` and **omit `== outfit ==`** (never write negations like `no clothes` or `no panties`). If discarded clothes sit nearby, describe them strictly inside `== scenery ==` (`a crumpled white t-shirt and jeans tossed beside the bed`).
2. **Accessories-only / partial nudity:** Name *only* the items remaining on the body and explicitly name the bare zones (`wearing only sheer black thigh-high stockings and a thin gold necklace, completely bare torso, breasts, and lower body`).
3. **Displaced garments (finished static state only):** Garment transitions (`pulling up`, `sliding off`, `rolled midway`) often snap back to fully worn. State the final resting position clearly so it clears the exposed/active anatomy (`unbuttoned flannel shirt hanging open exposing her bare breasts`, `pleated mini-skirt hiked high around her waist exposing her bare hips and vulva`, `black lace panties hooked around her left ankle, bare underneath`).
4. **Pose-drape & partner alignment:** Ensure fabric gravity matches the pose (e.g., an open oversized shirt hangs downward on all fours), and in partnered scenes explicitly state **each person's** clothing or nudity state inside their own `== subject N ==` block so a partner doesn't render randomly clothed or half-merged.

## 2. Vocabulary Reference

- **Anatomy (pick one register and stay consistent):**
  - Clinical/neutral: `vulva, labia majora, labia minora, clitoris, vaginal opening, mons pubis, perineum, anus, penis, glans, shaft, foreskin, testicles`.
  - Colloquial (strong token binding on NSFW finetunes): `pussy, cock, cum, asshole`.
  - State closed vs. parted explicitly (`parted labia` vs. `closed labia, inner lips hidden`).
- **Arousal cues (required above boudoir, or the body reads neutral):**
  - `erect nipples, flushed chest and cheeks, parted lips, heavy-lidded eyes, glistening wetness on the labia, arousal slick on the inner thighs, swollen lips, sweat sheen across collarbone and stomach, trembling thighs`.
- **Body hair (defaults hairless unless stated):**
  - `completely natural untrimmed pubic hair`, `trimmed landing strip`, `smoothly shaved with faint stubble`; for men: `natural chest and stomach hair`.
- **Fluids & mess (state literally; vague hints render dry):**
  - `thick white cum pooling in her vaginal opening and dripping down her perineum onto the sheets`, `ropes of cum across her stomach`, `mid-squirt stream of clear fluid spraying onto the sheets`, `thick stringy grool` (distinct opaque milky look), `saliva stringing between lips`, `wet spot darkening the sheets`.
  - **String anchoring rule:** Fluid strings render reliably when anchored to a **solid object** (e.g., `thick stringy grool stretching between her fingers and the glass shaft`); strings anchored only to her own labia tend to fall downward unrendered.

## 3. Anatomically Grounded Pose & Act Geometry

Always fit acts cleanly into `== pose ==` (single source of truth for body support, torso angle, left/right legs, left/right hands) and `== action ==` (exact contact state of those already-placed limbs). Give major body-position cues their own clear clause rather than burying them inside a fluid description.

### Partnered Positions (Lock Contact Points Explicitly)
- **Classic cowgirl:** `the man lies flat on his back on the mattress, the woman straddles his hips facing him with knees planted beside his ribs, hips pressed down, his cock buried inside her pussy with only the base visible from this angle`.
- **Reverse cowgirl:** `the man lies on his back, the woman straddles his hips facing his feet, leaning forward with both palms braced on his thighs, back arched, his cock visible entering her pussy from below`.
- **Missionary:** `she lies on her back with knees bent and thighs parted, he supports his weight on his forearms beside her shoulders, hips flush, full bodies visible from a wide side-profile angle`.
- **Doggy:** `she is on all fours near the edge of the bed with palms and knees planted on the mattress, back deeply arched, chest low; he kneels behind her with both hands gripping her hips, penetrating her pussy from behind`.
- Specify `vaginal` whenever the orifice could be misread (state the positive target, never `no anal`).

### Solo Acts & Insertion Wording (Tested Findings)
- **Contact verbs vs. `spread`:** Never combine `spread` with penetration in the same hand clause (`spread` hijacks the hand onto the outside). For penetration, write `two fingers of her right hand inserted inside her pussy, knuckles visible`.
- **Deep insertion wording:** Avoid vague depth adverbs like `halfway inside` (drifts to tip-at-entrance). State what is hidden vs. visible: `the full length of the thick glass dildo buried inside her pussy, only the base and her stretched labia visible, her right hand gripping the base`.
- **Above-entrance targeting:** On supine front shots, clitoris placement drifts downward toward the vaginal opening. Anchor it spatially: `a hot pink vibrator tip pressed above her entrance, directly at the hood of her clitoris`.
- **Anal angles:** Anal insertion fails from a front-on supine angle (camera cannot see the orifice). Use either:
  1. All-fours rear view: `seen from directly behind at bed level, full body visible from head to knees`, or
  2. Prone rear view: `lying flat on her stomach with a pillow under her hips, ass raised slightly, toy clearly visible inserted in her tight asshole between her cheeks, pussy visible below`.
- **Static garment states:** Always specify finished displaced garment positions (see Clothing & Nudity Consistency above) rather than mid-motion verbs (`pulling up`, `rolled midway`).

### Multi-Person Rules
- **Per-character grouped blocks (depth-ordered):** Use `== subject 1 ==`, `== subject 2 ==` (closest foreground anchor first), opening each block with spatial position relative to the camera and partner, then bundling that person's distinct physical traits, explicit clothing/nudity state, grounded pose, and expression to prevent face cloning, outfit bleed, and phantom clothing.
- **Explicit possessive ownership for every limb:** Always write `his left hand grips her right hip, her right hand braces on the headboard` — never write unassigned `"a hand"`.
- **Whole-body geometric angles:** Prefer `wide side profile shot`, `45-degree rear angle`, or `high overhead angle` with `full bodies visible`. Avoid POV framing when limb placement matters (POV causes floating/missing bodies).

### Rear-View Camera Visibility Lock (Prevents Twisted-Spine Artifacts)
In rear-focused shots (`seen from behind`, `45-degree rear angle`), describe **only attributes physically visible from behind or in profile** inside `== subject ==`, `== outfit ==`, and `== expression ==` (hair length/tie height, skin tone, shoulder/back/hip/glute shape, rear-visible anatomy, over-shoulder profile if turning her head `<= 90` degrees). **Omit chest, stomach, and full frontal facial features** — describing hidden front anatomy in a rear shot causes Krea 2 to twist the torso unnaturally or overlay front features onto the back.

### Expression & Orgasm States (Needs Unobstructed Face)
- Intense climax: `eyes squeezed tightly shut, brows drawn together, mouth wide open in a silent moan, cheeks and chest deeply flushed`.
- Ahegao / overwhelmed: `eyes rolled upward showing the whites, mouth open with tongue slightly extended, flushed skin`.
- Afterglow: `heavy-lidded half-open dazed eyes, parted lips, warm flush across cheeks and chest, light beads of sweat on brow and collarbone`.

## 4. Worked `== section ==` Example (Explicit Candid)

```text
== subject ==
23-year-old adult woman with a curvy athletic build, warm fair skin with a light sheen of sweat across her lower back and thighs, long dark brown hair gathered into a high messy bun with loose damp strands clinging to her nape, rounded hips and full glutes, visibly aroused wet pussy with glistening labia visible from behind

== outfit ==
dark plaid pleated mini-skirt hiked high around her waist exposing her bare ass and hips, black thigh-high stockings pulled smoothly to mid-thigh

== pose ==
on all fours near the edge of an unmade bed, both knees planted wide on the mattress and both palms braced flat near the pillows supporting her upper weight, lower back deeply arched with hips raised high toward the camera, head turned naturally over her right shoulder within a realistic angle to glance back toward the lens

== action ==
holding her arched stance steady on her hands and knees with arousal slick glistening down her inner thighs and a clear glass toy fully inserted in her ass with only the flared base visible, candid and uninhibited

== scenery ==
a dimly lit bedroom; a rumpled dark-grey cotton fitted sheet and twisted white duvet piled near the padded charcoal headboard; a scuffed wooden nightstand to the left holding a warm shaded lamp (switched off), a box of tissues, an open water bottle, and a phone lying face-down; framed band prints and a leaning full-length mirror dimly visible along the back plaster wall

== camera ==
amateur smartphone camera photograph, 24mm equivalent wide lens at f/1.8, 45-degree rear angle at bed height showing her full body from head to knees, casual handheld candid framing, sharp focus on her arched back, hips, and glancing face

== lighting ==
harsh direct on-camera smartphone flash illuminating her slick glistening skin and plaid fabric while casting crisp dark shadows onto the rumpled sheets and dim bedroom wall behind her

== expression ==
profile over-the-shoulder glance directly at the lens, heavy-lidded eyes, cheeks flushed warm pink, lips parted slightly in breathy pleasure

== style ==
raw amateur candid photograph, lifelike skin texture with visible pores, faint goosebumps and sweat sheen, realistic fabric folds, natural ungraded flash color, authentic smartphone sensor grain
```

## 5. Prompt-Level Failure Fixes

| Symptom | Cause | Fix |
|---|---|---|
| Tasteful result despite explicit brief | Euphemism or vague wording | Use plain adult nouns and state exact visible state |
| Fabric fused onto skin / phantom underwear | `== outfit ==` conflicts with exposed anatomy/act, or nudity left unstated / negated (`no panties`) | State `completely nude` and omit `== outfit ==`, or lock exact static bare/covered zones across every section; put discarded clothes only in `== scenery ==` |
| Genitals missing or turned away | Anatomy unstated (`between her legs`) | Name `vulva/labia/pussy` and open/wet state explicitly |
| Twisted torso / front-on-back artifact | Front features described in rear shot | Strip chest/stomach/frontal-face details from rear-view prompts |
| Bodies don't connect | Contact point unstated | Name exact orifice, entry angle, and what portion remains visible |
| Cloned faces / floating limbs (2+ people) | Unassigned limbs or POV framing | Separate per-person descriptions, possessive limb ownership, side/3-4 angle |
| Fingers spread instead of penetrating | `spread` paired with `inside` | Remove `spread`; write `two fingers inserted inside, knuckles visible` |
| Shallow toy insertion | Used `halfway inside` | Write `full length buried inside, only the base visible` |
| Anal toy resting under sheets | Front-on supine angle hides anus | Switch to rear all-fours or prone-on-pillow camera angle |
| Fluid looks dry or absent | Fluid clause omitted or hinted | State literal fluid location, texture, and pooling surface |
| Polished studio look won't go away | Amateur cues placed at prompt end | Open `== camera ==` and `== style ==` with `amateur smartphone photo, direct flash` |
| Ratios feel cramped on wide acts | Tall portrait ratio on horizontal act | Use `3:2` (`1632x1088`) or `16:9` for side profiles/multi-person; `3:4` (`1152x1536`) or `2:3` (`1088x1632`) for solo vertical |
