# Anima Core Reference

Tag ordering, Gelbooru rules, hybrid vs. pure-tag vs. natural-language modes, non-anime dataset prefixes (`ye-pop` and `deviantart`), multi-character consistency, resolutions, and negative prompt matrix.

## 1. Official Tag Order & Syntax

```text
[quality / meta / year / safety], [subject count], [character], [series], [@artist], [general visual & framing tags]
```

Within each bracketed group, tag order is flexible. Follow strict formatting:
- **Lowercase** for all tags (`twintails`, `school uniform`, `looking at viewer`).
- **Spaces, never underscores** (`blue eyes`, `short hair`), except `score_*` tags (`score_9`..`score_1`).
- **Gelbooru convention:** When a tag differs between Danbooru and Gelbooru, use the Gelbooru spelling.
- **Artist prefix:** Always put `@` directly before artist names (`@nardack`, `@big chungus`). Never use `@` for anything else.
- **Tag dropout:** Anima was trained with random tag dropout, so you do not need to spam redundant tags (`gloves, red gloves, holding, holding box`) when natural language covers the details cleanly.

## 2. Special Tag Vocabularies

- **Quality (Human-scored):** `masterpiece`, `best quality`, `good quality`, `normal quality`, `low quality`, `worst quality`.
- **Quality (Aesthetic score — Base only!):** `score_9`, `score_8`, `score_7`, ..., `score_1`.
  - *Warning:* On **Anima-Aesthetic**, omit `score_*` from **both** positive and negative prompts (it is already fine-tuned on high-quality images and `score_*` tags push outputs toward overcooked slop).
- **Time Period / Era:** Specific year (`year 2025`, `year 2024`, `year 2010`, `year 1998`) or bucket (`newest`, `recent`, `mid`, `early`, `old`). Knowledge cutoff for anime data is **September 2025**.
- **Meta Tags:** `highres`, `absurdres`, `anime screenshot`, `official art`, `key visual`, `character sheet`, `chibi`.
- **Safety / Rating Tags:** `safe`, `sensitive`, `nsfw`, `explicit`. Always declare one explicitly so short or open-ended prompts do not drift.
- **Subject Count:** `1girl`, `1boy`, `1other`, `solo`, `2girls`, `2boys`, `1girl, 1boy`, `multiple girls`, `no humans`.

## 3. Prompt Modes

### Mode A: Hybrid (Default & Recommended)
Combine a concise Tag Header line with 3–6 rich natural-language sentences:
- **Tag Header** loads quality, safety, subject count, character/series, `@artist`, shot framing, and anchor traits.
- **Natural Language Prose** controls exact spatial placement, left/right limb geometry, enumerated background props (3–5 specific items per collection), lighting direction, color interaction, and expression.
- In natural language prose, use normal English capitalization for character and series names (e.g., `Fern from Sousou no Frieren`).

### Mode B: Pure Natural Language
Write at least 2–5 descriptive sentences (extremely short natural-language prompts give erratic results). You may still prepend quality/safety/`@artist` tags before a period:
`masterpiece, best quality, safe, @artist name. Digital artwork of...`

### Mode C: Non-Anime Artistic Dataset Prefixes (`ye-pop` & `deviantart`)
Anima was trained on ~800k non-anime artistic images (filtered to exclude photos) using dataset tags on line 1, an optional artwork title on line 2, and rich natural-language prose on line 3:
- **`ye-pop`** — Fine art, oil painting, editorial/abstract illustration, gouache, watercolor, graphic poster art:
  ```text
  ye-pop
  Autumn Courtyard
  Textured oil painting of a quiet stone courtyard at dusk with three gnarled maple trees dropping crimson leaves across weathered flagstones...
  ```
- **`deviantart`** — Fantasy concept art, creature illustration, digital painting, sci-fi environments, painterly splash art:
  ```text
  deviantart
  Ember Wyrm
  Digital painting of a fiery dragon with glowing amber eyes, jagged obsidian horns, and a long sinuous tail perched atop fractured volcanic basalt...
  ```
Do not mix `1girl`/`score_7` Danbooru headers with `ye-pop`/`deviantart` unless intentionally blending anime with painterly art.

## 4. Multi-Character Consistency Rules

- **Always describe every named character's visual basics** (hair color/style, eye color, build, outfit colors) in prose — never list two character names without descriptions or Anima will blend/swap their hair and clothes.
- **Anchor positions spatially:** Assign left/right frame placement (`on the left side of the frame...`, `standing to her right...`) and explicit possessive limb ownership (`her right hand`, `his left arm`).
- **Keep counts consistent:** Match `2girls` / `1girl, 1boy` in the Tag Header to the exact number of people described in prose.

## 5. Framing, Composition & Text

- **Anime shot tags that bind reliably:** `portrait`, `close-up`, `upper body`, `cowboy shot` (mid-thigh up), `full body`, `wide shot`, `from above`, `from below`, `from side`, `from behind`, `dutch angle`, `fisheye`, `foreshortening`, `pov` (avoid `pov` for complex limb interactions).
- **Text rendering limitation:** Anima is weak at long text. Keep quoted text to a **single word or very short phrase** (`a wooden sign reading "RAMEN"`). When a scene has multiple posters or signs, describe each poster's visual artwork, colors, and paper wear instead of giving them text strings.

## 6. Resolution Table (512^2 to 1536^2 Native Range)

Target roughly 1.0–1.5 megapixels (dimensions divisible by 64 or 32 for clean ComfyUI latents):

| Use | Aspect Ratio | Recommended Resolution |
|---|---:|---:|
| Square avatar / icon / balanced scene | `1:1` | `1024x1024` or `1280x1280` |
| Standard vertical character portrait | `3:4` | `896x1152` or `1024x1344` |
| Tall full-body / illustration poster | `2:3` | `832x1216` or `1024x1536` |
| Vertical phone wallpaper | `9:16` | `768x1344` or `896x1536` |
| Classic horizontal illustration | `4:3` | `1152x896` or `1344x1024` |
| Wide action / two-character scene | `3:2` | `1216x832` or `1536x1024` |
| Cinematic anime wide shot / wallpaper | `16:9` | `1344x768` or `1536x896` |

## 7. Negative Prompt Matrix

| Variant / Goal | Recommended Negative Prompt |
|---|---|
| **Anima-Aesthetic (Sensitive/NSFW)** *(default)* | `worst quality, low quality, artist name, blurry, jpeg artifacts, chromatic aberration, censored, mosaic censoring, bar censor, text, signature, watermark` |
| **Anima-Aesthetic (SFW)** | `worst quality, low quality, artist name, blurry, jpeg artifacts, chromatic aberration, nsfw, explicit, text, signature, watermark` |
| **Anima-Base (Sensitive/NSFW)** | `worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration, censored, mosaic censoring, bar censor, text, signature, watermark` |
| **Anima-Base (SFW)** | `worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration, nsfw, explicit, text, signature, watermark` |
| **Anima-Turbo (CFG 1.0)** | *(Leave empty — negative branch is inert at CFG 1.0; steer everything positively.)* |

If the user supplies their own `Positive ... / Negative ...` prompt, preserve and refine their negative prompt rather than overwriting it with the default.
