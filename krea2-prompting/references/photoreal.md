# Photorealism Reference

Default reference for realistic photography: portraits, candid snapshots, products, interiors, landscapes, architecture, street, and editorial heroes. Krea 2's weights already resist the plastic "AI look" — your job is to specify concrete camera optics, light physics, and real-world surface textures across the `== section ==` template.

## Mapping Vocabulary to Sections

- **`== camera ==` (Shot, Angle, Lens, Device):**
  - Shots/angles: `extreme close-up`, `close-up`, `three-quarter portrait`, `half-body`, `full-body`, `wide establishing shot`; `low angle`, `high angle`, `eye level`, `top-down`, `dutch tilt`.
  - Optics: `24mm equivalent smartphone lens, f/1.78, ProRAW`, `35mm environmental`, `50mm natural`, `85mm portrait, f/1.4`, `shallow depth of field`, `deep focus`, `creamy bokeh`, `long-lens compression`, `macro`.
  - Candid/amateur register: Open `== camera ==` and `== style ==` with real-device cues (`shot on iPhone 15 Pro Max, 48MP main camera, quick casual handheld snapshot` or `amateur photo, harsh direct flash`) rather than burying register cues at the end.
- **`== lighting ==` (Source, Direction, Behavior):**
  - `soft diffused window daylight`, `hard directional key light`, `golden hour`, `blue hour`, `overcast`, `rim light`, `backlight`, `side light`, `warm tungsten bedside lamp`, `neon spill`, `motivated practical light`, `visible light shafts`, `soft contact shadows`.
- **`== scenery ==` (Concrete Surfaces & Enumerated Props):**
  - Name exact materials (`weathered oak`, `matte ceramic`, `wet asphalt`, `linen weave`, `cream plaster`, `brushed aluminum`, `terracotta`).
  - Never summarize plural clutter (`posters`, `books`, `plants`, `street stalls`) — enumerate 3–5 specific individual items with colors, placement, and imperfections (curled corners, painter's tape, scuffs, condensation, dust in light beams, fingerprints on glass).
- **`== style ==` (Film Stock, Anti-Plastic Micro-Detail):**
  - Film stocks: `Kodak Portra 400` (warm editorial), `Kodak Gold` (nostalgic warm), `Fuji Pro 400H` (cool airy), `Cinestill 800T` (tungsten night halation), `Ilford HP5` (B&W).
  - Skin/surface imperfections (state positively, never `no plastic skin`): `natural skin texture, visible pores, fine vellus hair, subsurface scattering, stray hairs, freckles, subtle sweat sheen, authentic sensor grain, neutral ungraded color`.

## Genre Rules

- **Portrait / Candid:** Pin facial features, skin micro-detail, eye catchlights, and exact pose support base. Keep `== camera ==` register consistent with `== style ==`.
- **Product / Still Life:** Omit `== outfit ==` and `== expression ==`. Name every surface (`wet black slate`, `matte frosted glass`, `brushed steel`) and light highlight (`condensation droplets`, `crisp rim reflection`).
- **Landscape / Architecture:** Omit `== outfit ==` and `== expression ==`. Lead with structural materials, weather, light path, and a distant scale cue.
- **Editorial / Landing-Page Hero:** Choose the aspect ratio first (`16:9` wide hero) and reserve an explicit quiet zone in `== scenery ==` (e.g., `generous calm dark sky across the left third left open for overlaid title text`).

## Worked `== section ==` Examples

### Example 1: Candid Interior Portrait (Enumerated Scenery + Grounded Pose)

```text
== subject ==
24-year-old adult woman with an athletic slim build, warm olive skin with faint freckles across the bridge of her nose, shoulder-length wavy dark brown hair tucked loosely behind her left ear with a few stray strands catching the light, hazel eyes, natural unmade-up brows and full lips

== outfit ==
faded heather-grey oversized cotton crewneck sweatshirt with slight pilling at the cuffs, relaxed dark-wash denim jeans, white ribbed crew socks

== pose ==
sitting cross-legged near the center of an unmade bed facing the camera at a slight 3/4 angle to the right, weight settled evenly over her hips, back relaxed and leaning lightly against stacked pillows behind her, left forearm resting across her left knee with fingers relaxed, right hand holding a ceramic mug resting against her right thigh, head turned toward the lens with chin level

== action ==
resting quietly with the warm mug held steady in her right hand against her thigh, relaxed candid pause between sips, unposed and natural

== scenery ==
a lived-in second-floor bedroom; the pale matte plaster wall behind the headboard is covered with five overlapping taped-up posters—a weathered dark-blue indie band tour print with curled bottom corners, a glossy red-and-black Japanese film poster, a crooked green botanical screenprint held by blue painter's tape, a small monochrome street-photography print, and a yellow geometric exhibition flyer; rumpled off-white linen sheets and a bunched olive knit throw blanket across the mattress; a scuffed walnut nightstand on the left crowded with three dog-eared paperbacks, a brass desk lamp switched off, a glass water tumbler with condensation, and a coiled white charging cable; sheer white curtains at a side window out of frame to the right

== camera ==
shot on 35mm film camera, 35mm environmental lens at f/2.0, eye-level three-quarter framing from mid-shin up, handheld natural candid framing slightly off-center, sharp focus on her eyes with gentle background softness across the wall posters

== lighting ==
soft late-afternoon natural window daylight entering from the right, wrapping gently across her cheek, shoulder, and the mug, casting soft falloff shadows toward the left wall and highlighting dust motes and linen fabric folds

== expression ==
soft closed-mouth half-smile, relaxed eyes looking directly into the camera with natural catchlights, calm unhurried warmth

== style ==
candid analog lifestyle photography shot on Kodak Portra 400, lifelike skin texture with visible pores and fine vellus hair, natural fabric weave, warm organic color tones, subtle fine film grain, neutral authentic photograph look
```

### Example 2: Product Still Life (Non-Human — `== outfit ==` & `== expression ==` Omitted)

```text
== subject ==
a heavy matte dark-amber glass perfume bottle with a knurled brushed-brass cap and a minimalist cream textured paper label reading "CEDAR" in crisp black serif lettering

== pose ==
standing upright slightly left of center on a wet dark basalt slab, angled 15 degrees so the front label and right glass bevel both catch light

== action ==
fine water droplets clinging to the glass shoulders and pooling across the uneven dark stone surface around the base

== scenery ==
a sculpted slab of wet charcoal basalt stone in the immediate foreground with tiny mineral pits and glossy puddles; two smooth river pebbles and a damp sprig of fresh green cedar needles resting in the lower-right foreground; a seamless dark warm-grey textured plaster backdrop dissolving softly into shadow behind the plinth

== camera ==
medium-format studio still-life photograph, 90mm macro lens at f/4.0, eye-level slight low angle, 4:3 framing, razor-sharp focus on the paper label texture and water droplets with creamy optical falloff

== lighting ==
soft directional key light from the upper left producing a clean vertical specular strip down the amber glass, paired with a crisp cool rim light from behind-right separating the brass cap and water beads from the dark backdrop

== style ==
commercial editorial product photography, physically accurate glass refraction and caustics, authentic paper fiber and stone micro-texture, refined neutral color fidelity, subtle natural grain
```

## Photoreal Failure Table

| Symptom | Cause | Fix |
|---|---|---|
| Pretty but empty image | Style adjectives front-loaded over subject | Lead with concrete subject and setup |
| Flat, un-photographed look | Missing light direction/source | Name light source, direction, quality, and shadows |
| Plastic or airbrushed skin | Relied on buzzwords (`8k`, `photoreal`) | Name pores, vellus hair, catchlights, film stock or sensor grain |
| Fake-looking materials | Surfaces unnamed | Name exact material + wear (`scuffed walnut`, `wet basalt`, `linen weave`) |
| Register ignored (stays glossy) | Amateur/phone cues buried at end | Put `amateur photo` / phone camera setup right at the start of `== camera ==` and `== style ==` |
| Adjacent objects merge | Crowded same-zone placement | Separate objects spatially and give contrasting colors/materials |
| Second character clones face | Described by name only | Fully describe hair, build, facial traits, and clothes for each person |
| Mangled background crowd | Too many detailed background people | Limit to 2–3 soft-focus background figures |
| Drift during revision | Multiple variables edited together | Change only one section/variable per iteration |

Settings remain **Krea 2 Turbo (ComfyUI)**: `8 steps, CFG 1.0, shift 1.15, euler / simple` (do not mix in FLUX.1 Krea dev or Krea 1 values).
