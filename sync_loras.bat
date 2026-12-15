@echo off
setlocal
REM ============================================================================
REM  LoRA Catalog Sync for Bionic Skills (Krea 2 & Anima)
REM ============================================================================
REM  What this does:
REM    1. Scans your local LoRA folders defined in lora_sync_config.json:
REM         - e.g. C:\ComfyUI\models\loras\Krea
REM         - e.g. C:\ComfyUI\models\loras\Anima
REM    2. Hashes new/changed .safetensors files (SHA256) and looks up triggers,
REM       strengths, and creator notes on civitai.red (with civitai.com and
REM       embedded .safetensors header fallbacks).
REM    3. Uses CIVITAI_API_KEY from .env (gitignored) for 18+/restricted LoRAs.
REM    4. Preserves your personal overrides from my_lora_notes.json if present
REM       (copy my_lora_notes.example.json -> my_lora_notes.json to customize).
REM    5. Caches hashes & API results in lora_cache.json so re-runs only query
REM       newly added LoRAs.
REM
REM  Output files written:
REM    - krea2-prompting\references\my-loras.md
REM    - anima-prompting\references\my-loras.md
REM
REM  Optional switches (edit SYNC_ARGS below or pass on command line):
REM    --summarize        Use local LM Studio (localhost:1234) if running to
REM                       condense messy Civitai descriptions into 1-line tips
REM                       (falls back cleanly to deterministic mode if closed)
REM    --resummarize      Re-run LM Studio summarization on cached LoRAs
REM    --refresh          Ignore cached Civitai results and re-fetch all LoRAs
REM    --target krea      Sync only Krea 2 (or --target anima for Anima only)
REM    --dry-run          Preview counts without writing my-loras.md
REM ============================================================================

cd /d "%~dp0"

set "SYNC_ARGS=--target all --summarize"

echo ============================================================================
echo  Syncing Krea 2 ^& Anima LoRA catalogs...
echo  Outputs:
echo    - %~dp0krea2-prompting\references\my-loras.md
echo    - %~dp0anima-prompting\references\my-loras.md
echo ============================================================================
echo.

python "%~dp0sync_loras.py" %SYNC_ARGS% %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if %EXIT_CODE% EQU 0 (
    echo [OK] Sync complete! Your Bionic skills will now read the updated my-loras.md files.
) else (
    echo [ERROR] sync_loras.py exited with code %EXIT_CODE%. Check the output above.
)
echo.
if not defined NO_PAUSE pause
exit /b %EXIT_CODE%
