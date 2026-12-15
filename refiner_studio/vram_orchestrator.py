"""Direct llama-server & ComfyUI VRAM Ping-Pong Orchestrator.

Runs standalone llama.cpp (`llama-server`) with hybrid RAM+GPU flags:
-ngl -1 --fit-target 512 --cache-type-k q8_0 --cache-type-v q8_0 --cache-reuse 256
--parallel 1 -b 2048 -ub 512 --jinja -fa on -t 8 --threads-batch 16 --cont-batching
plus --mmproj <file> --no-mmproj-offload for Phase C native Vision Critics, and a
CPU-only (-ngl 0) embedding server for 84 MB nomic-embed-text-v1.5.
"""

from __future__ import annotations

import atexit
import os
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from .config import (
    DATA_DIR,
    DEFAULT_LLAMA_CTX_SIZE,
    DEFAULT_LLAMA_EXTRA_FLAGS,
    DEFAULT_LLAMA_REASONING_BUDGET,
    DEFAULT_LLAMA_REASONING_BUDGET_MSG,
    ensure_data_dirs,
    load_runtime_settings,
    resolve_executable_path,
)

_LLAMA_HELP_FLAG_CACHE: dict[tuple[str, int], set[str] | None] = {}
_OPTIONAL_VALUED_FLAGS: frozenset[str] = frozenset({
    "--fit-target",
    "--reasoning-budget",
    "--reasoning-budget-message",
    "--cache-reuse",
})
_OPTIONAL_BOOL_FLAGS: frozenset[str] = frozenset({
    "--no-mmproj-offload",
})


def probe_llama_supported_flags(exe: Path) -> set[str] | None:
    """Inspect `llama-server --help` once per binary to detect supported optional CLI flags."""
    try:
        key = (str(exe.resolve()), int(exe.stat().st_mtime_ns))
    except OSError:
        return None
    if key in _LLAMA_HELP_FLAG_CACHE:
        return _LLAMA_HELP_FLAG_CACHE[key]
    try:
        proc = subprocess.run(
            [str(exe), "--help"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        flags = set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", out))
        result = flags if len(flags) >= 10 else None
    except Exception:
        result = None
    _LLAMA_HELP_FLAG_CACHE[key] = result
    return result


def filter_unsupported_optional_flags(
    cmd: list[str],
    supported_flags: set[str] | None,
) -> tuple[list[str], list[str]]:
    """Strip newer optional llama.cpp flags not supported by the user's llama-server binary."""
    if not supported_flags:
        return list(cmd), []
    out: list[str] = []
    dropped: list[str] = []
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        flag_name = tok.split("=", 1)[0] if tok.startswith("--") else ""
        if flag_name in _OPTIONAL_VALUED_FLAGS and flag_name not in supported_flags:
            dropped.append(flag_name)
            i += 1 if "=" in tok else 2
            continue
        if flag_name in _OPTIONAL_BOOL_FLAGS and flag_name not in supported_flags:
            dropped.append(flag_name)
            i += 1
            continue
        out.append(tok)
        i += 1
    return out, dropped

_QUANT_OR_MOD_RE = re.compile(
    r"(?:^|[-_.])(?:mmproj|ud|(?:iq|q)\d+(?:[-_](?:k|0|1|l|xl|xs|xxs|nl|[ms]))+|(?:iq|q)\d+[_a-z0-9]*|"
    r"bf16|fp16|f16|f32|fp32|mxfp4|nvfp4|"
    r"obliterated|abliterated|heretic|uncensored|gguf|instruct|chat|it|huihui|obliteratus|lmstudio|community)(?=$|[-_.])",
    re.IGNORECASE,
)


def _extract_model_family(name: str) -> str:
    """Normalize a GGUF stem or folder name into a base architecture/size family token."""
    raw = str(name or "").strip()
    if raw.lower().endswith(".gguf"):
        raw = raw[:-5]
    cleaned = raw
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _QUANT_OR_MOD_RE.sub("", cleaned)
    cleaned = cleaned.replace("_", "-")
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _QUANT_OR_MOD_RE.sub("", cleaned)
    tokens = [t.lower() for t in re.split(r"-+", cleaned) if t]
    return "-".join(tokens)


def _mmproj_family(mmproj_file: Path) -> str:
    fam = _extract_model_family(mmproj_file.stem)
    if fam:
        return fam
    return _extract_model_family(mmproj_file.parent.name)


def _same_resolved_path(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(str(a.resolve())) == os.path.normcase(str(b.resolve()))
    except OSError:
        return os.path.normcase(str(a)) == os.path.normcase(str(b))


def scan_local_gguf_models(
    models_root: Path | str,
    explicit_mmproj: Path | str | None = None,
    configured_vlm_model: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Scan local GGUF folder and pair same-directory or family-matched mmproj*.gguf files."""
    root = Path(models_root)
    if not root.is_dir():
        return []

    by_dir: dict[Path, list[Path]] = {}
    family_mmprojs: dict[str, list[Path]] = {}
    for fp in root.rglob("*.gguf"):
        if not fp.is_file():
            continue
        by_dir.setdefault(fp.parent, []).append(fp)
        if "mmproj" in fp.name.lower():
            fam = _mmproj_family(fp)
            if fam:
                family_mmprojs.setdefault(fam, []).append(fp)

    explicit_p = Path(explicit_mmproj) if explicit_mmproj else None
    explicit_valid = bool(explicit_p and explicit_p.is_file())
    explicit_fam = _mmproj_family(explicit_p) if explicit_valid and explicit_p else ""
    cfg_vlm_p = Path(configured_vlm_model) if configured_vlm_model else None

    models: list[dict[str, Any]] = []
    for folder, files in sorted(by_dir.items()):
        mmprojs = sorted([f for f in files if "mmproj" in f.name.lower()])
        llms = sorted([f for f in files if "mmproj" not in f.name.lower()])
        folder_mmproj = str(mmprojs[0]) if mmprojs else ""
        for mf in llms:
            mmproj_path = folder_mmproj
            if not mmproj_path and explicit_valid and explicit_p is not None:
                model_fam = _extract_model_family(mf.stem) or _extract_model_family(folder.name)
                if (cfg_vlm_p is not None and _same_resolved_path(mf, cfg_vlm_p)) or (
                    model_fam and explicit_fam and model_fam == explicit_fam
                ):
                    mmproj_path = str(explicit_p)
            if not mmproj_path:
                model_fam = _extract_model_family(mf.stem) or _extract_model_family(folder.name)
                fam_hits = sorted(family_mmprojs.get(model_fam, []))
                if fam_hits:
                    mmproj_path = str(fam_hits[0])
            rel_label = f"{folder.name}/{mf.name}"
            models.append({
                "path": str(mf),
                "name": mf.stem,
                "label": rel_label,
                "size_gb": round(mf.stat().st_size / (1024 ** 3), 2),
                "vision": bool(mmproj_path),
                "mmproj_path": mmproj_path,
            })

    models.sort(key=lambda m: (not m["vision"], m["label"].lower()))
    return models


def find_mmproj_for_model(
    model_path: Path | str,
    models_root: Path | str | None = None,
    explicit_mmproj: Path | str | None = None,
    configured_vlm_model: Path | str | None = None,
) -> Path | None:
    p = Path(model_path)
    if p.parent.is_dir():
        hits = sorted(f for f in p.parent.glob("*.gguf") if "mmproj" in f.name.lower())
        if hits:
            return hits[0]

    model_fam = _extract_model_family(p.stem) or _extract_model_family(p.parent.name)

    if explicit_mmproj:
        ep = Path(explicit_mmproj)
        if ep.is_file():
            is_cfg_vlm = bool(configured_vlm_model) and _same_resolved_path(p, Path(configured_vlm_model))
            ep_fam = _mmproj_family(ep)
            if is_cfg_vlm or (model_fam and ep_fam and model_fam == ep_fam):
                return ep

    if models_root and model_fam:
        root = Path(models_root)
        if root.is_dir():
            matches = sorted(
                f
                for f in root.rglob("*.gguf")
                if f.is_file() and "mmproj" in f.name.lower() and _mmproj_family(f) == model_fam
            )
            if matches:
                return matches[0]

    return None


class VRAMOrchestrator:
    """Manages direct llama-server.exe subprocesses (LLM/VLM on :1235, CPU embed on :1236) and ComfyUI (:8188)."""

    def __init__(
        self,
        llama_server_exe: Path | str | None = None,
        models_root: Path | str | None = None,
        comfy_url: str | None = None,
        vram_mode: str | None = None,
    ) -> None:
        settings = load_runtime_settings()
        self.llama_exe = Path(llama_server_exe or settings["llama_server_exe"])
        self.models_root = Path(models_root or settings["models_root"])
        self.llama_port = int(settings["llama_port"])
        self.embed_port = int(settings["embed_port"])
        self.embed_gguf = Path(settings["embed_model"])
        self.vlm_mmproj_path = str(settings.get("vlm_mmproj_path") or "").strip()
        self.default_vlm_model = str(settings.get("vlm_model") or "").strip()
        self.comfy_url = (comfy_url or settings["comfy_url"]).rstrip("/")
        self.vram_mode = vram_mode or settings["vram_mode"] or "wave_ping_pong"
        self.llama_ctx_size = int(settings.get("llama_ctx_size") or DEFAULT_LLAMA_CTX_SIZE)
        self.llama_extra_flags = str(settings.get("llama_extra_flags") or DEFAULT_LLAMA_EXTRA_FLAGS)

        self._llm_proc: subprocess.Popen[Any] | None = None
        self._llm_log_fp: Any = None
        self._llm_model_loaded: str = ""
        self._llm_mmproj_loaded: str = ""
        self._llm_with_vision: bool = False
        self._embed_proc: subprocess.Popen[Any] | None = None
        self._embed_log_fp: Any = None
        self._llm_lock = threading.RLock()
        self._embed_lock = threading.RLock()

        atexit.register(self.shutdown_all)

    def reload_settings(self, settings: dict[str, Any] | None = None) -> None:
        """Apply updated runtime profile settings without killing healthy processes unnecessarily."""
        s = settings or load_runtime_settings()
        self.llama_exe = Path(s["llama_server_exe"])
        self.models_root = Path(s["models_root"])
        self.llama_port = int(s["llama_port"])
        self.embed_port = int(s["embed_port"])
        self.embed_gguf = Path(s["embed_model"])
        self.vlm_mmproj_path = str(s.get("vlm_mmproj_path") or "").strip()
        self.default_vlm_model = str(s.get("vlm_model") or "").strip()
        self.comfy_url = str(s["comfy_url"]).rstrip("/")
        self.vram_mode = str(s.get("vram_mode") or "wave_ping_pong")
        self.llama_ctx_size = int(s.get("llama_ctx_size") or DEFAULT_LLAMA_CTX_SIZE)
        self.llama_extra_flags = str(s.get("llama_extra_flags") or DEFAULT_LLAMA_EXTRA_FLAGS)

    @property
    def llama_base_url(self) -> str:
        return f"http://127.0.0.1:{self.llama_port}"

    @property
    def embed_base_url(self) -> str:
        return f"http://127.0.0.1:{self.embed_port}"

    def list_local_models(self) -> list[dict[str, Any]]:
        return scan_local_gguf_models(
            self.models_root,
            explicit_mmproj=self.vlm_mmproj_path or None,
            configured_vlm_model=self.default_vlm_model or None,
        )

    def get_gpu_stats(self) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 4:
                    return {
                        "available": True,
                        "name": parts[0],
                        "total_mb": int(float(parts[1])),
                        "used_mb": int(float(parts[2])),
                        "free_mb": int(float(parts[3])),
                    }
        except Exception:
            pass
        return {"available": False, "name": "Unknown GPU", "total_mb": 0, "used_mb": 0, "free_mb": 0}

    def check_comfy_health(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=2.5) as client:
                r = client.get(f"{self.comfy_url}/system_stats")
                if r.status_code == 200:
                    return {"online": True, "stats": r.json()}
        except Exception as exc:
            return {"online": False, "error": str(exc)}
        return {"online": False}

    def check_llama_health(self) -> dict[str, Any]:
        binary_ok = self.llama_exe.is_file()
        running = self._llm_proc is not None and self._llm_proc.poll() is None
        ready = False
        if running:
            try:
                with httpx.Client(timeout=1.5) as client:
                    ready = client.get(f"{self.llama_base_url}/health").status_code == 200
            except Exception:
                ready = False
        embed_running = self._embed_proc is not None and self._embed_proc.poll() is None
        return {
            "binary_ok": binary_ok,
            "binary_path": str(self.llama_exe),
            "online": ready,
            "running": running,
            "loaded_model": Path(self._llm_model_loaded).name if (running and self._llm_model_loaded) else "",
            "mmproj_loaded": Path(self._llm_mmproj_loaded).name if (running and self._llm_mmproj_loaded) else "",
            "with_vision": self._llm_with_vision if running else False,
            "embed_cpu_online": embed_running,
            "port": self.llama_port,
        }

    def _build_llama_env(self) -> dict[str, str]:
        env = dict(os.environ)
        extra_dirs = [str(self.llama_exe.parent)]
        vendor_cuda13 = self.llama_exe.parent.parent / "vendor" / "win-llama-cuda13-vendor-v1"
        if vendor_cuda13.is_dir():
            extra_dirs.append(str(vendor_cuda13))
        env["PATH"] = os.pathsep.join(extra_dirs) + os.pathsep + env.get("PATH", "")
        return env

    def _stop_proc(self, proc: subprocess.Popen[Any] | None) -> bool:
        if proc is None:
            return False
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=6)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
            return True
        return False

    def ensure_llm_loaded(
        self,
        model_path: Path | str,
        with_vision: bool = False,
        ctx_size: int | None = None,
        startup_timeout: float = 120.0,
    ) -> dict[str, Any]:
        """Start llama-server.exe with the exact requested GGUF (+ --mmproj --no-mmproj-offload if vision)."""
        with self._llm_lock:
            return self._ensure_llm_loaded_unlocked(
                model_path=model_path,
                with_vision=with_vision,
                ctx_size=ctx_size,
                startup_timeout=startup_timeout,
            )

    def _ensure_llm_loaded_unlocked(
        self,
        model_path: Path | str,
        with_vision: bool = False,
        ctx_size: int | None = None,
        startup_timeout: float = 120.0,
    ) -> dict[str, Any]:
        mp = Path(model_path)
        resolved_exe = resolve_executable_path(self.llama_exe)
        if resolved_exe is None:
            raise FileNotFoundError(
                f"llama-server binary not found at '{self.llama_exe}' or on PATH. "
                "Set LLAMA_SERVER_EXE in .env or configure it in Load / Save Settings."
            )
        if not mp.is_file():
            raise FileNotFoundError(f"Model GGUF not found at {mp}")

        mmproj = (
            find_mmproj_for_model(
                mp,
                models_root=self.models_root,
                explicit_mmproj=self.vlm_mmproj_path or None,
                configured_vlm_model=self.default_vlm_model or None,
            )
            if with_vision
            else None
        )
        if with_vision and mmproj is None:
            raise ValueError(
                f"Vision requested for '{mp.name}' but no matching mmproj*.gguf found in {mp.parent} or under {self.models_root}"
            )

        mmproj_str = str(mmproj) if mmproj else ""
        # Reuse if the exact same GGUF is already healthy:
        # - If with_vision=True: require exact same mmproj loaded.
        # - If with_vision=False (Phase A text planning): ALSO reuse a vision-loaded server of the
        #   same GGUF because --no-mmproj-offload keeps mmproj in CPU RAM (0 MB GPU VRAM),
        #   eliminating redundant Phase C -> Wave w+1 Phase A reloads and preserving KV cache!
        vision_compatible = (
            (self._llm_with_vision and self._llm_mmproj_loaded == mmproj_str)
            if with_vision
            else True
        )
        if (
            self._llm_proc is not None
            and self._llm_proc.poll() is None
            and self._llm_model_loaded == str(mp)
            and vision_compatible
        ):
            try:
                with httpx.Client(timeout=2.0) as client:
                    if client.get(f"{self.llama_base_url}/health").status_code == 200:
                        return {
                            "reused": True,
                            "reused_vision_for_text": (not with_vision and self._llm_with_vision),
                            "model": mp.name,
                            "vision": self._llm_with_vision,
                        }
            except Exception:
                pass

        # Stop any previous model to reclaim 100% VRAM cleanly
        self.release_vlm_vram("wave_ping_pong")

        ensure_data_dirs()
        log_path = DATA_DIR / "llama_server.log"
        eff_ctx = int(ctx_size or self.llama_ctx_size or DEFAULT_LLAMA_CTX_SIZE)
        extra_tokens = shlex.split(self.llama_extra_flags or DEFAULT_LLAMA_EXTRA_FLAGS, posix=False)
        has_reason_budget = any(tok == "--reasoning-budget" or tok.startswith("--reasoning-budget=") for tok in extra_tokens)
        has_reason_msg = any(tok == "--reasoning-budget-message" or tok.startswith("--reasoning-budget-message=") for tok in extra_tokens)
        cmd = [
            str(resolved_exe),
            "-m", str(mp),
            "-c", str(eff_ctx),
            "-ngl", "-1",
            "--host", "127.0.0.1",
            "--port", str(self.llama_port),
            "--parallel", "1",
            "-b", "2048",
            "-ub", "512",
            "--jinja",
            "--cont-batching",
            *extra_tokens,
        ]
        if not has_reason_budget:
            cmd.extend(["--reasoning-budget", str(DEFAULT_LLAMA_REASONING_BUDGET)])
        if not has_reason_msg:
            cmd.extend(["--reasoning-budget-message", DEFAULT_LLAMA_REASONING_BUDGET_MSG])
        if mmproj is not None:
            cmd.extend(["--mmproj", str(mmproj), "--no-mmproj-offload"])

        supported_flags = probe_llama_supported_flags(resolved_exe)
        cmd, dropped_flags = filter_unsupported_optional_flags(cmd, supported_flags)

        log_fp = log_path.open("w", encoding="utf-8", errors="replace")
        if dropped_flags:
            log_fp.write(
                f"[Refiner Studio] Skipped unsupported optional llama-server flags for this build: {', '.join(dropped_flags)}\n"
            )
            log_fp.flush()
        self._llm_log_fp = log_fp
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._llm_proc = subprocess.Popen(
            cmd,
            cwd=str(resolved_exe.parent),
            env=self._build_llama_env(),
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        self._llm_model_loaded = str(mp)
        self._llm_mmproj_loaded = str(mmproj) if mmproj else ""
        self._llm_with_vision = mmproj is not None

        deadline = time.monotonic() + startup_timeout
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self._llm_proc.poll() is not None:
                    log_fp.close()
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                    raise RuntimeError(
                        f"llama-server exited early (code {self._llm_proc.returncode}) loading {mp.name}:\n{tail}"
                    )
                try:
                    r = client.get(f"{self.llama_base_url}/health")
                    if r.status_code == 200:
                        return {"started": True, "model": mp.name, "vision": mmproj is not None, "port": self.llama_port}
                except Exception:
                    pass
                time.sleep(0.5)

        self.release_vlm_vram("wave_ping_pong")
        raise TimeoutError(f"llama-server did not become healthy within {startup_timeout}s for {mp.name}")

    def ensure_embed_server(self, startup_timeout: float = 20.0) -> bool:
        """Lazily start 84 MB nomic-embed-text-v1.5 on CPU-only (-ngl 0, 0 MB VRAM)."""
        with self._embed_lock:
            resolved_exe = resolve_executable_path(self.llama_exe)
            if resolved_exe is None or not self.embed_gguf.is_file():
                return False
            if self._embed_proc is not None and self._embed_proc.poll() is None:
                try:
                    with httpx.Client(timeout=1.5) as client:
                        if client.get(f"{self.embed_base_url}/health").status_code == 200:
                            return True
                except Exception:
                    pass

            self._stop_proc(self._embed_proc)
            if self._embed_log_fp is not None:
                try:
                    self._embed_log_fp.close()
                except Exception:
                    pass
                self._embed_log_fp = None
            ensure_data_dirs()
            log_fp = (DATA_DIR / "llama_embed.log").open("w", encoding="utf-8", errors="replace")
            self._embed_log_fp = log_fp
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            cmd = [
                str(resolved_exe),
                "-m", str(self.embed_gguf),
                "--embeddings",
                "-ngl", "0",
                "-c", "2048",
                "--host", "127.0.0.1",
                "--port", str(self.embed_port),
                "-t", "4",
            ]
            self._embed_proc = subprocess.Popen(
                cmd,
                cwd=str(resolved_exe.parent),
                env=self._build_llama_env(),
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
            deadline = time.monotonic() + startup_timeout
            with httpx.Client(timeout=1.5) as client:
                while time.monotonic() < deadline:
                    if self._embed_proc.poll() is not None:
                        return False
                    try:
                        if client.get(f"{self.embed_base_url}/health").status_code == 200:
                            return True
                    except Exception:
                        pass
                    time.sleep(0.3)
            return False

    def release_vlm_vram(self, mode_override: str | None = None) -> dict[str, Any]:
        """Terminate llama-server.exe subprocess to immediately reclaim 100% GPU VRAM."""
        with self._llm_lock:
            mode = mode_override or self.vram_mode
            if mode not in ("wave_ping_pong", "ram_warm_ping_pong"):
                return {"skipped": True, "mode": mode}
            stopped = self._stop_proc(self._llm_proc)
            if self._llm_log_fp is not None:
                try:
                    self._llm_log_fp.close()
                except Exception:
                    pass
                self._llm_log_fp = None
            self._llm_proc = None
            self._llm_model_loaded = ""
            self._llm_mmproj_loaded = ""
            self._llm_with_vision = False
            return {"unloaded": stopped, "mode": mode}

    def release_comfy_vram(self, mode_override: str | None = None) -> dict[str, Any]:
        """Invoke ComfyUI POST /free; keeps CPU RAM cache warm in ram_warm_ping_pong mode."""
        mode = mode_override or self.vram_mode
        if mode == "co_resident":
            return {"skipped": True, "mode": mode}
        keep_ram_cache = mode == "ram_warm_ping_pong"
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.post(
                    f"{self.comfy_url}/free",
                    json={"unload_models": True, "free_memory": not keep_ram_cache},
                )
                return {
                    "freed": r.status_code == 200,
                    "status_code": r.status_code,
                    "free_memory": not keep_ram_cache,
                    "mode": mode,
                }
        except Exception as exc:
            return {"freed": False, "error": str(exc), "mode": mode}

    def shutdown_all(self) -> None:
        with self._llm_lock, self._embed_lock:
            self._stop_proc(self._llm_proc)
            self._stop_proc(self._embed_proc)
            for fp in (self._llm_log_fp, self._embed_log_fp):
                if fp is not None:
                    try:
                        fp.close()
                    except Exception:
                        pass
            self._llm_log_fp = None
            self._embed_log_fp = None
            self._llm_proc = None
            self._embed_proc = None
