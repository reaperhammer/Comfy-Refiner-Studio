# Anima Pose & Biomechanics Reference

Use this guide when a character's pose must read cleanly and stay physically possible. Vague pose labels (`"lounging"`, `"dynamic pose"`, `"crossed arms"`) cause contorted anatomy, floating limbs, or extra hands; concrete biomechanics in prose eliminate guesswork.

## Biomechanics Checklist (Weave into Prose)

Do NOT output raw `field_name:` labels — integrate these physical facts cleanly into the pose sentences of your hybrid prompt:

1. **Support base & weight distribution (highest priority):** State what physically holds the body up (`both feet planted shoulder-width on the wooden floor`, `80% of weight shifted onto her right leg`, `seated cross-legged on the mattress`, `upper weight braced on her right forearm`).
2. **Torso & hip orientation:** Spine curve, shoulder angle, and chest facing relative to the viewer (`body angled three-quarters to the left`, `upright neutral spine`, `hips shifted slightly right`).
3. **Leg placement (left & right):** Stance width, knee bend, and resting surface — assign **left leg** and **right leg** once.
4. **Arm & hand placement (left & right):** Upper-arm angle, elbow bend, and exact hand/finger contact point — assign **left hand** and **right hand** once.
5. **Head turn & gaze:** Chin level and neck rotation relative to the shoulders (`head turned gently over her right shoulder`, `chin tilted slightly down looking at the viewer`).
6. **Silhouette & energy:** Overall readable shape (`clean vertical silhouette`, `soft S-curve contrapposto`, `relaxed effortless posture` vs. `taut coiled athletic motion`).

## Physical Plausibility Guardrails

Run these four checks before outputting any prompt with human/humanoid characters:

- **Zero limb double-booking:** Account for left hand, right hand, left leg, and right leg **once** across the Tag Header and prose. Never tag `hands on hips` in the header while writing `holding a sword in her right hand` in prose.
- **Natural joint & neck limits:** Keep neck rotation `<= 90` degrees past the shoulders (over-the-shoulder glances show a profile or three-quarter face, never full back + straight-on front chest/face). Ensure elbows and knees hinge naturally and hands can physically reach their targets without crossing awkwardly through the torso.
- **Camera-visibility lock:** Only describe body parts, clothing details, and expressions physically visible from the chosen camera angle. In `from behind` rear views, omit front-of-shirt emblems, chest, stomach, and full frontal facial features.
- **Anchor poses to concrete surfaces/props:** Pair pose verbs with real furniture or props (`seated near the edge of an unmade twin mattress`, `leaning her lower back against a rusty school rooftop chain-link fence`, `perched on a wooden cafe barstool`) so the character sits grounded in the scene.
- **Static garment states over mid-motion wrestling:** Describe the finished resting garment state (`jacket slipped off one shoulder`, `pleated skirt hiked above her hips`, `sweater cuffs pushed up to her forearms`) rather than vague mid-transition wording.

## Adapting Library Poses

Browse [`pose-library.md`](pose-library.md) for 36 compact, physically grounded pose descriptions (standing, locomotion, kneeling/seated, object/weapon interaction, and everyday casual/bed poses). Paste the pose into your prose and swap only the prop or surface while keeping weight distribution and left/right limb accounting intact.
