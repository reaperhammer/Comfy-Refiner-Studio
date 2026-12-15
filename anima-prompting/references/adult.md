# Adult / NSFW Anima Reference (18+)

Prompting rules for ecchi, pin-up, boudoir, nude, and explicit anime/illustration content on Anima. Anima responds strongly to **Gelbooru/Danbooru tags in the header** paired with **explicit anatomical prose and contact-point geometry**.

## 1. Safety Tags & Register Control

Always set the exact safety tier in the Tag Header:
- **`sensitive`:** Suggestive, ecchi, lingerie, swimsuit, teasing/partially clothed, implied nudity without explicit genitalia.
- **`nsfw`:** Exposed breasts/nude study, erotic poses, strong arousal cues.
- **`explicit`:** Direct sexual acts, explicit visible genitalia, toys, penetration, fluids.
- **Prevent unwanted censoring (on Base & Aesthetic):** Add `censored, mosaic censoring, bar censor` to the **Negative Prompt** and `uncensored` to the Tag Header when explicit anatomy is requested.

## 2. Tag + Prose Vocabulary (Gelbooru Lowercase, Spaces Not Underscores)

- **Anatomy tags:** `nude`, `completely nude`, `topless`, `bottomless`, `nipples`, `pussy`, `spread pussy`, `anus`, `penis`, `erection`, `testicles`, `pubic hair` (defaults shaved/hairless unless specified: `pubic hair`, `sparse pubic hair`, or `shaved pussy`).
- **Arousal & state cues:** `blush`, `heavy breathing`, `sweat`, `saliva`, `parted lips`, `half-closed eyes`, `bedroom eyes`, `pussy juice`, `arousal sheen`, `flushed chest`, `trembling`.
- **Acts & contact tags:** `masturbation`, `fingering`, `sex toy`, `dildo`, `vibrator`, `vaginal`, `anal`, `sex`, `missionary`, `cowgirl position`, `reverse cowgirl`, `sex from behind`, `doggystyle`, `paizuri`, `fellatio`, `cunnilingus`, `after sex`.
- **Fluids:** `cum`, `cum in pussy`, `cum overflow`, `cum on stomach`, `cum on breasts`, `pussy juice`, `saliva trail`, `wet spot`. State exact locations in prose rather than vague hints.

## 3. Grounded Contact Geometry & Multi-Character Rules

Named position tags (`cowgirl position`, `doggystyle`) alone leave too much room for floating or tangled limbs. Always reinforce them in prose with **support base + exact contact points + possessive limb ownership**:

- **Lock every limb once:** Account for `left hand`, `right hand`, `left leg`, and `right leg` for each character in prose and ensure the Tag Header does not contradict them.
- **Multi-character trait separation:** Always describe each character's full visual identity (`hair color/length, eye color, build, skin tone`) in prose AND use explicit possessives (`his left hand grips her right hip`, `her palms brace flat against the rumpled mattress`) so limbs and traits never merge or swap.
- **Avoid `pov` for complex acts:** Use whole-body geometric angles (`wide side view`, `from behind`, `three-quarter rear angle`, `high angle from above`) so bodies and contact points stay intact.
- **Static garment states:** Describe clothes in their final fixed position (`pleated skirt hiked up around her waist`, `button-up blouse completely open off her shoulders`, `panties discarded beside the pillow`) rather than mid-motion pulling.
- **Insertion clarity:** State what is hidden vs. visible (`the shaft buried inside with only the flared base visible`) instead of vague adverbs like `halfway`. For anal acts, use a rear all-fours or prone rear angle where the camera physically sees the orifice.

## 4. Rear-View Camera Visibility Lock

In rear-angle prompts (`from behind`, `three-quarter rear view`, `doggystyle`), describe **only attributes visible from behind or in profile** (hair length/tie height, skin tone, back/shoulder/hip/glute silhouette, rear-visible anatomy, over-shoulder glance `<= 90` degrees). **Omit front chest, stomach, and full frontal facial details** — describing front-only features in a rear shot causes twisted spines or mixed front/back anatomy.

## 5. Worked Hybrid Example (Explicit / Anima-Aesthetic)

```text
masterpiece, best quality, newest, explicit, uncensored, 1girl, solo, from behind, three-quarter view, all fours, looking back, long dark brown hair, messy bun, plaid miniskirt, thighhighs, on bed, bedroom, blush, sweat, pussy juice.

A curvy adult anime woman with fair skin and long dark brown hair tied into a loose high messy bun with damp stray strands along her nape is positioned on all fours near the edge of an unmade bed, seen from a three-quarter rear angle at mattress height. Both knees are planted wide on the rumpled sheets and both palms brace flat near the stacked pillows supporting her upper weight, her lower back deeply arched with hips raised toward the viewer while she turns her head smoothly over her right shoulder to glance back. She wears a dark green-and-navy plaid pleated mini-skirt hiked high around her waist and black thigh-high stockings pulled smoothly to mid-thigh, leaving her rounded hips, bare glutes, and glistening wet pussy fully visible from behind, with subtle arousal slick catching the light along her inner thighs. Her cheeks are warmly flushed and her lips are slightly parted with heavy-lidded eyes meeting the viewer. Around her, the lived-in bedroom features twisted dark-grey cotton sheets and a bunched white duvet against a charcoal headboard, a scuffed wooden nightstand to the left cluttered with a shaded bedside lamp casting warm amber glow, a tissue box, a half-full glass of water, and a smartphone, while three overlapping framed music prints and a leaning mirror sit dimly along the back plaster wall. Soft warm tungsten lamplight from the left highlights the sheen across her back and thighs while casting gentle indigo shadows across the bedding, rendered with crisp anime linework, lush painterly shading, and intimate atmospheric depth.
```

## 6. Prompt-Level Failure Fixes

| Symptom | Cause | Fix |
|---|---|---|
| Result stays clothed or soft/censored | Missing `explicit`/`uncensored`, euphemisms, or censor tags not negated | Use `explicit, uncensored` + plain Gelbooru nouns; put `censored, mosaic censoring, bar censor` in negative |
| Twisted torso / front features on back | Front chest/stomach/full face described in a rear view | Strip all front-only anatomy/clothes from rear-view prompts |
| Characters swap hair/clothes (2+ people) | Character names listed without descriptions | Write full hair, eyes, build, and outfit for each person + possessive limb ownership |
| Tangled or extra limbs | Header pose tags contradict prose hand placement, or used `pov` | Match header tags strictly to prose limb assignments; switch to side or 3/4 view |
| Overcooked / fried "slop" look on Aesthetic | Included `score_9` / `score_7` or `score_1-3` on `Anima-Aesthetic` | Remove all `score_*` tags from both positive and negative prompts |
| Clipped composition on wide partnered act | Vertical portrait aspect ratio on a horizontal position | Switch to `3:2` (`1216x832` / `1536x1024`) or `4:3` (`1152x896`) |
