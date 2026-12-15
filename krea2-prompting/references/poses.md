# Krea 2 Pose & Biomechanics Reference

Use this guide when a human figure's pose must read accurately and stay physically possible. Vague pose labels (`"crossed arms"`, `"lounging"`) invite generic or contorted anatomy; concrete biomechanics inside `== pose ==` eliminate guesswork.

## Biomechanics Checklist for `== pose ==`

Do NOT output raw `field_name:` labels unless the user explicitly asks for them — instead, weave these physical facts directly into `== pose ==` as clear declarative phrases:

1. **Support base & weight distribution (highest priority):** What physically holds the body up (`both feet planted shoulder-width on the floor`, `80% of weight shifted onto left leg`, `seated cross-legged on mattress`, `weight braced on left forearm`). This is the difference between a grounded figure and one pasted onto a scene.
2. **Torso & hip orientation:** Spine curve, shoulder line, chest direction relative to the camera (`body angled 3/4 to the left`, `upright neutral spine`, `hips shifted slightly right`).
3. **Leg placement (left & right):** Stance width, knee bend, foot contact or resting surface — account for both legs once.
4. **Arm & hand placement (left & right):** Upper-arm angle, elbow bend, and exact hand/finger contact point — account for **left hand** and **right hand** once.
5. **Head orientation & gaze:** Chin height and neck rotation relative to the shoulders.
6. **Silhouette & tension:** Overall readable outline (`clean vertical silhouette`, `soft S-curve contrapposto`, `relaxed low muscle tension` vs. `taut athletic exertion`).

## Physical Plausibility Guardrails

Run these four checks whenever describing a human pose:

- **Zero limb double-booking:** `== pose ==` owns all four limbs (`left leg`, `right leg`, `left hand`, `right hand`). `== action ==` may only describe the active tension/vibe of those exact already-placed hands — never reassign a hand or add a new held object in `== action ==`.
- **Natural joint & neck limits:** Keep neck turn `<= 90` degrees past the shoulder line (an over-the-shoulder glance shows profile/3/4 face, never a full frontal chest-away + straight-on face). Check that elbows and knees bend naturally along their hinge and hands can actually reach their targets without twisting through the torso.
- **Camera-visibility lock:** Only describe limbs, clothing, and facial details visible from the angle set in `== camera ==`. In rear shots, omit frontal anatomy and full-face descriptions; if a hand is behind the back, describe only what is visible (`arms drawn behind her lower back`).
- **Write state + quantify:** Describe the body's resting/frozen configuration as a present fact (`feet parallel at shoulder width, knees bent ~90 degrees`) rather than a vague motion instruction.

## Adapting Library Poses

Browse [`pose-library.md`](pose-library.md) for 36 compact, physically verified `== pose ==` blocks (standing, locomotion, kneeling/seated, object interaction, and everyday casual/bed poses). Swap in your specific prop or surface while keeping the support base, weight distribution, and limb accounting intact.

## Tested Krea 2 Pose Findings

- **Natural contact clauses beat rigid tags:** Concrete spatial geometry (`seen from directly behind at bed level`, `hips raised on a pillow`, `left elbow braced on the railing`) renders far more faithfully than abstract pose names.
- **Garment processes do not render reliably:** Transitional actions like `pulling up a skirt`, `rolling sleeves midway`, or `bunching at the calf` often collapse back to a normal worn state. State the **finished static garment state** (`fully on`, `hiked above hips`, `completely off`, `held in right hand`).
- **Name the equipment/furniture station:** A pose verb alone (`mid-squat`, `lounging`) floats or lands on the wrong surface; anchor it to the exact object (`inside a steel squat rack`, `at the edge of an unmade twin mattress`, `leaning against a green metal balcony railing`).
- **Camera height biases garment fit:** Low upward angles naturally pull necklines and hems open; state explicit coverage (`shirt fully buttoned to the collar`) when keeping clothes closed under low cameras.
- **Over-the-shoulder glances are highly reliable:** Turning the head naturally over one shoulder while keeping shoulders angled holds both facial identity and realistic neck geometry cleanly.
