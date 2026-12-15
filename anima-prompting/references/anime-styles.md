# Anima Styles, Eras & Artist Modifiers

Style steering for Anima across anime, manga, cel animation, semi-realistic 2.5D illustration, and non-anime painterly art (`ye-pop` / `deviantart`). Remember: Anima is an illustration/art model and does not target camera photorealism.

## 1. Artist Tags (`@` Syntax)

- **Always prefix artist tags with `@`:** `@artist name` (lowercase, spaces instead of underscores). Without `@`, the artist token has very weak effect.
- **Blending multiple artists:** Combine 2–3 artists and balance them with standard weights:
  `(@artist a:1.2), (@artist b:0.9)`
  Note that Anima needs slightly higher weights than SDXL (`1.2`–`2.0`) to push strongly against a default look.
- **Avoid `@` anywhere else** in the prompt — stray `@` symbols confuse artist-token parsing.
- **Base vs. Aesthetic/Turbo:**
  - `Anima-Base` has a plain, neutral default style, so `@artist` and era/medium tags carry maximum leverage.
  - `Anima-Aesthetic` and `Anima-Turbo` have stronger baked-in modern anime aesthetics; use explicit medium/era tags or stronger weights (`1.3`–`1.6`) if pulling away from the default look.

## 2. Era & Period Steering

Combine a period tag + optional specific year tag in the Tag Header to shift linework, coloring, and eye/face proportions:

- **Retro 80s–90s Cel Anime:** `old, year 1995, retro artstyle, 1990s (style), anime screenshot, cel shading, film grain, hand-painted gouache background, subtle chromatic halation, warm muted palette`.
- **Early 2000s Digital Anime:** `early, year 2006, 2000s (style), crisp thin lineart, glossy hair highlights, high-contrast cel shading, vibrant saturated colors`.
- **2010s Modern TV / LN Illustration:** `mid, year 2016, official art, light novel cover style, clean digital lineart, soft gradient shading, delicate bloom lighting`.
- **Current High-Detail Anime (2023–2025):** `newest, year 2025, absurdres, intricate lighting, atmospheric depth, fine hair strands, rich painterly backgrounds with crisp foreground characters`.

## 3. Illustration Medium & Rendering Recipes

Drop the matching medium tags into the Tag Header and reinforce the finish in the final sentence of prose:

### Clean Anime Cel / Key Visual
- **Tags:** `anime coloring, cel shading, clean lineart, anime screenshot, official art`
- **Prose finish:** `crisp dark-brown ink linework, clean two-tone cel shading, luminous rim lighting, richly painted atmospheric background`

### Painterly Anime / Semi-Thick Impasto
- **Tags:** `painterly, impasto, visible brushstrokes, soft edges, lineless` *(or `sketchy lineart`)*
- **Prose finish:** `expressive painterly brushwork with blended edges, rich layered color temperature shifts, subtle canvas texture, soft ambient bounce light` *(pair with `beta57` scheduler in ComfyUI for extra texture)*

### Watercolor & Ink Illustration
- **Tags:** `watercolor (medium), traditional media, ink lines, paper texture, soft colors`
- **Prose finish:** `delicate hand-drawn ink outlines washed with translucent layered watercolor pigments, soft wet-on-wet color bleeds, visible cold-press paper grain`

### Monochrome Manga / Screenprint
- **Tags:** `monochrome, greyscale, manga, screentones, hatching (texture), high contrast`
- **Prose finish:** `crisp black-and-white Japanese manga inkwork with bold G-pen contour lines, fine halftone screentone shading, dramatic speedlines and clean negative white space`

### Stylized 2.5D / Game Splash Art
- **Tags:** `semi-realistic, detailed shading, dramatic lighting, splash art, rendered`
- **Prose finish:** `polished semi-realistic digital illustration with smooth subsurface skin shading, metallic specular highlights, dynamic atmospheric particles, and painterly depth of field`

### Non-Anime Fine Art (`ye-pop` Prefix)
Use `ye-pop` on line 1 (no Danbooru tag header) for oil painting, gouache, printmaking, woodblock, Art Nouveau, surrealism, or modernist editorial illustration:
- **Styles that respond strongly:** `impasto oil painting`, `vintage travel poster lithograph`, `Japanese woodblock ukiyo-e`, `Art Nouveau decorative ink and gold leaf`, `matte gouache storybook illustration`, `charcoal and pastel study`.

### Non-Anime Fantasy / Sci-Fi Concept Art (`deviantart` Prefix)
Use `deviantart` on line 1 for epic environments, dragons/creatures, dark fantasy, mecha concept art, and matte paintings:
- **Styles that respond strongly:** `epic dark-fantasy digital concept art`, `atmospheric matte painting`, `sci-fi environmental concept art`, `vivid fantasy creature illustration`.

## 4. Style Discipline Rules

- **Pick one dominant visual lane:** Mixing `cel shading` + `thick impasto oil painting` + `monochrome manga` creates muddy, indecisive rendering.
- **Match detail level to medium:** Heavy anatomical micro-detail fights `chibi` or `minimalist flat vector`; reserve dense folds, specular highlights, and itemized room props for full illustration, painterly, or detailed anime styles.
- **Lighting carries mood more than quality buzzwords:** Specify color temperature contrast (`warm amber sunset rim light against cool indigo shadows`, `pale cyan fluorescent glow`, `dappled green forest canopy light`) in prose rather than stacking generic tags like `dramatic, epic, stunning`.
