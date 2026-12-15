# Anima ComfyUI Setup & Prompt Weighting

Pipeline files, Base vs. Aesthetic vs. Turbo settings, sampler/scheduler characteristics, prompt weighting, and troubleshooting for Anima in ComfyUI.

## 1. Required Model Files

| Component | Recommended File | ComfyUI Folder |
|---|---|---|
| Diffusion model (`UNETLoader`) | `anima-aesthetic-v1.0.safetensors` *(or `anima-base-v1.0.safetensors` / `anima-turbo`)* | `ComfyUI/models/diffusion_models/` |
| Text encoder (`CLIPLoader`) | `qwen_3_06b_base.safetensors` | `ComfyUI/models/text_encoders/` |
| VAE (`VAELoader`) | `qwen_image_vae.safetensors` | `ComfyUI/models/vae/` |

## 2. Model Variants & Settings Matrix

| Variant | Best Use | Steps | CFG | Quality Tags | Negative Prompt |
|---|---|---:|---:|---|---|
| **Anima-Aesthetic** *(recommended quality default)* | Polished default anime/illustration quality and stability | `30–40` | `4.0–5.0` | Optional `masterpiece, best quality` — **NO `score_*` tags** | Active (`worst quality, low quality, artist name, blurry, jpeg artifacts, chromatic aberration` — **NO `score_1-3`**) |
| **Anima-Base** | Maximum style diversity, `@artist` fidelity, LoRA training | `30–50` | `4.0–5.0` | `masterpiece, best quality, score_7` (or `score_8`/`score_9`) | Active (`worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration`) |
| **Anima-Turbo** | Fast prompt iteration and high compositional stability | `8–12` | **`1.0`** | Same as Aesthetic/Base (strong baked-in default style) | Inert at `CFG 1.0` — leave empty and steer positively |

- **Native Resolution Range:** `512^2` to `1536^2` pixels (sweet spot: `1024x1024`, `896x1152`, `1152x896`, `832x1216`, `1216x832`, `1344x768`, `768x1344`). Avoid pushing past `1536` on an edge natively; upscale in a second pass if needed.

## 3. Sampler & Scheduler Selection

- **`er_sde`:** Neutral default — crisp lineart, clean flat colors, reliable anatomy.
- **`euler_a`:** Softer, thinner lines; slightly leans toward a 2.5D finish and tolerates slightly higher CFG (`5.0–5.5`) without burning.
- **`dpmpp_2m_sde_gpu`:** Similar clean style to `er_sde` with higher creative variety (occasionally wild on complex scenes).
- **`euler`:** Fast, clean, slightly more creative than `er_sde`; pairs especially well with **Anima-Turbo** and **Anima-Aesthetic**.
- **`beta57` scheduler (via ComfyUI RES4LYF custom nodes):** Emphasizes low-noise detail steps — excellent when chasing painterly brushwork or richer surface textures.

## 4. Prompt Weighting

Standard ComfyUI `(keyword:weight)` syntax works natively on Anima, but **Anima requires stronger weights than SDXL** to produce a noticeable shift:
- Subtle emphasis: `(tag:1.2)` to `(tag:1.5)` — useful for balancing blended artists like `(@artist a:1.3), (@artist b:1.0)`.
- Strong override: `(chibi:1.8)` to `(chibi:2.0)`.
- Keep weighted spans short (1–4 words) rather than wrapping whole sentences.

## 5. Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| Overcooked, noisy, or generic "AI slop" on Aesthetic | `score_*` tags left in positive or negative prompt | Remove all `score_9..score_1` tags from both prompts |
| Burned contrast / oversaturated lines | CFG set too high (`> 6.0` on Base/Aesthetic, or `> 1.5` on Turbo) | Drop CFG to `4.0–5.0` (Base/Aesthetic) or `1.0` (Turbo) |
| Plain, flat, or generic style on Base | Missing `@artist` or style/era direction | Add `@artist` tag (with `@`!) or medium/era tags (`year 2025`, `painterly`, `cel shading`) |
| Artist tag has almost no effect | Forgot the `@` prefix | Prefix artist names strictly with `@` (`@artist name`) |
| Drifts into unintended NSFW or weird artifacts | Prompt too short or missing safety tag | Add `safe` in positive (and `nsfw, explicit` in negative) and write >= 3 descriptive sentences |
| Realistic photo prompt looks waxy/anime | Anima is not trained for photography | Switch to illustration/anime style or use a photoreal model (like Krea 2) |
| Garbled text on posters/signs | Long text strings | Keep text to 1–3 words max; describe visual poster artwork instead |
| Colors or details look muddy/off | Wrong VAE loaded | Confirm `qwen_image_vae.safetensors` is selected |

## Quick Reference Card

```text
AESTHETIC   30–40 steps · CFG 4–5 · er_sde or euler · NO score_* tags
BASE        30–50 steps · CFG 4–5 · er_sde · score_7 pos / score_1-3 neg
TURBO       8–12 steps  · CFG 1.0 · euler or er_sde · negatives inert
FILES       anima-aesthetic-v1.0 (or base/turbo) · qwen_3_06b_base · qwen_image_vae
TAGS        lowercase · spaces (not _) · ONLY score_* uses _ · @artist REQUIRED
WEIGHTING   stronger than SDXL: (artist:1.3), (concept:1.8–2.0)
```
