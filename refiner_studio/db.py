"""Single-file SQLite persistence with WAL mode, FTS5 BM25 triggers, and telemetry tables."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH, FORMULA_VERSION, default_hyperparams, ensure_data_dirs

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS formula_params (
    version TEXT PRIMARY KEY,
    params_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campaigns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'batch_wave',
    brief_domain TEXT NOT NULL DEFAULT 'general',
    briefs_json TEXT NOT NULL,
    brief_constraints_json TEXT NOT NULL DEFAULT '{}',
    wave_size INTEGER NOT NULL DEFAULT 10,
    max_waves INTEGER NOT NULL DEFAULT 5,
    target_images INTEGER NOT NULL DEFAULT 50,
    checkpoint TEXT NOT NULL DEFAULT '',
    planner_model TEXT NOT NULL DEFAULT '',
    vlm_model TEXT NOT NULL DEFAULT '',
    vram_mode TEXT NOT NULL DEFAULT 'wave_ping_pong',
    pinned_loras_json TEXT NOT NULL DEFAULT '[]',
    banned_loras_json TEXT NOT NULL DEFAULT '[]',
    reference_image_path TEXT DEFAULT '',
    run_dir TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    status_detail TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    forked_from_campaign_id INTEGER DEFAULT NULL,
    forked_from_iter_id INTEGER DEFAULT NULL,
    hyperparams_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS waves (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    wave_index INTEGER NOT NULL,
    phase TEXT NOT NULL DEFAULT 'pending',
    swap_count INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    finished_at TEXT DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS review_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submitted_at TEXT NOT NULL,
    rated_count INTEGER NOT NULL DEFAULT 0,
    mean_human_score REAL DEFAULT NULL,
    eval_loss_mse_oof REAL DEFAULT NULL,
    spearman_rho REAL DEFAULT NULL,
    kendall_tau REAL DEFAULT NULL,
    post_fusion_mae REAL DEFAULT NULL,
    calibration_snapshot_id INTEGER DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS calibration_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_batch_id INTEGER DEFAULT NULL REFERENCES review_batches(id) ON DELETE SET NULL,
    formula_version TEXT NOT NULL,
    vlm_noise_sigma REAL NOT NULL DEFAULT 0.025,
    n_human INTEGER NOT NULL DEFAULT 0,
    n_pos INTEGER NOT NULL DEFAULT 0,
    n_neg INTEGER NOT NULL DEFAULT 0,
    n_lineages INTEGER NOT NULL DEFAULT 0,
    a_hat_json TEXT NOT NULL,
    b0 REAL NOT NULL DEFAULT 0.0,
    b1 REAL NOT NULL DEFAULT 1.0,
    cal_model_json TEXT NOT NULL DEFAULT '{"kind":"identity"}',
    tau_stop_hat REAL NOT NULL DEFAULT 0.85,
    youden_j_w REAL DEFAULT NULL,
    cv_mse_hat REAL DEFAULT NULL,
    cv_mse_default REAL DEFAULT NULL,
    ci_max_halfwidth REAL DEFAULT NULL,
    ci_bounds_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'insufficient_data',
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS iterations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    wave_id INTEGER DEFAULT NULL REFERENCES waves(id) ON DELETE SET NULL,
    lineage_id TEXT NOT NULL,
    iter_index INTEGER NOT NULL DEFAULT 1,
    parent_iter_id INTEGER DEFAULT NULL,
    rolled_back_from INTEGER DEFAULT NULL,
    brief TEXT NOT NULL,
    brief_domain TEXT NOT NULL DEFAULT 'general',
    prompt_text TEXT NOT NULL,
    sections_json TEXT NOT NULL DEFAULT '{}',
    checkpoint TEXT NOT NULL DEFAULT '',
    loras_json TEXT NOT NULL DEFAULT '{}',
    lora_tokens TEXT NOT NULL DEFAULT '',
    width INTEGER NOT NULL DEFAULT 1536,
    height INTEGER NOT NULL DEFAULT 1024,
    steps INTEGER NOT NULL DEFAULT 8,
    cfg REAL NOT NULL DEFAULT 1.0,
    sampler TEXT NOT NULL DEFAULT 'euler',
    scheduler TEXT NOT NULL DEFAULT 'simple',
    seed INTEGER NOT NULL DEFAULT 0,
    seed_locked INTEGER NOT NULL DEFAULT 0,
    lock_reason TEXT NOT NULL DEFAULT 'initial',
    rejected_delta_json TEXT DEFAULT NULL,
    inner_lr REAL NOT NULL DEFAULT 0.45,
    image_path TEXT NOT NULL DEFAULT '',
    thumb_path TEXT NOT NULL DEFAULT '',
    winner_path TEXT NOT NULL DEFAULT '',
    rubric_json TEXT NOT NULL DEFAULT '{}',
    valid_rubric INTEGER NOT NULL DEFAULT 0,
    base_weighted_sum REAL NOT NULL DEFAULT 0.0,
    veto_multiplier REAL NOT NULL DEFAULT 0.0,
    vlm_utility REAL NOT NULL DEFAULT 0.0,
    vlm_adherence REAL DEFAULT NULL,
    vlm_aesthetic REAL DEFAULT NULL,
    vlm_critique TEXT NOT NULL DEFAULT '',
    vlm_model TEXT NOT NULL DEFAULT '',
    human_rating INTEGER DEFAULT NULL,
    human_adherence INTEGER DEFAULT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    tag_tokens TEXT NOT NULL DEFAULT '',
    human_notes TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT DEFAULT NULL,
    needs_audit INTEGER NOT NULL DEFAULT 0,
    q_raw REAL NOT NULL DEFAULT 0.0,
    exec_effective_q REAL NOT NULL DEFAULT 0.0,
    effective_q REAL NOT NULL DEFAULT 0.0,
    calibration_version TEXT NOT NULL DEFAULT '2.0.0',
    review_batch_id INTEGER DEFAULT NULL REFERENCES review_batches(id) ON DELETE SET NULL,
    retrieval_audit_json TEXT NOT NULL DEFAULT '{}',
    raw_trace_json TEXT NOT NULL DEFAULT '{}',
    embedding_blob BLOB DEFAULT NULL,
    embedding_model TEXT NOT NULL DEFAULT '',
    embedding_dim INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS iterations_fts USING fts5(
    brief,
    prompt_text,
    lora_tokens,
    tag_tokens,
    content='iterations',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS iterations_ai AFTER INSERT ON iterations BEGIN
    INSERT INTO iterations_fts(rowid, brief, prompt_text, lora_tokens, tag_tokens)
    VALUES (new.id, new.brief, new.prompt_text, new.lora_tokens, new.tag_tokens);
END;

CREATE TRIGGER IF NOT EXISTS iterations_ad AFTER DELETE ON iterations BEGIN
    INSERT INTO iterations_fts(iterations_fts, rowid, brief, prompt_text, lora_tokens, tag_tokens)
    VALUES ('delete', old.id, old.brief, old.prompt_text, old.lora_tokens, old.tag_tokens);
END;

CREATE TRIGGER IF NOT EXISTS iterations_au AFTER UPDATE OF brief, prompt_text, lora_tokens, tag_tokens ON iterations BEGIN
    INSERT INTO iterations_fts(iterations_fts, rowid, brief, prompt_text, lora_tokens, tag_tokens)
    VALUES ('delete', old.id, old.brief, old.prompt_text, old.lora_tokens, old.tag_tokens);
    INSERT INTO iterations_fts(rowid, brief, prompt_text, lora_tokens, tag_tokens)
    VALUES (new.id, new.brief, new.prompt_text, new.lora_tokens, new.tag_tokens);
END;

CREATE TABLE IF NOT EXISTS lora_posteriors (
    checkpoint TEXT NOT NULL,
    lora_path TEXT NOT NULL,
    prior_w REAL NOT NULL,
    w_min REAL NOT NULL,
    w_max REAL NOT NULL,
    span REAL NOT NULL,
    learned_w REAL NOT NULL,
    spread_s2 REAL NOT NULL,
    c_total REAL NOT NULL,
    k_conf REAL NOT NULL,
    k_outer REAL NOT NULL,
    burn_peak_w REAL DEFAULT NULL,
    sample_count INTEGER NOT NULL DEFAULT 0,
    ucb_score REAL NOT NULL DEFAULT 0.5,
    defect_rate REAL NOT NULL DEFAULT 0.2,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (checkpoint, lora_path)
);

CREATE TABLE IF NOT EXISTS lora_pair_stats (
    checkpoint TEXT NOT NULL,
    lora_a TEXT NOT NULL,
    lora_b TEXT NOT NULL,
    weight_regime TEXT NOT NULL DEFAULT 'all',
    pair_runs INTEGER NOT NULL DEFAULT 0,
    psi_raw REAL NOT NULL DEFAULT 0.0,
    psi_shrunk REAL NOT NULL DEFAULT 0.0,
    psi_se REAL NOT NULL DEFAULT 0.0,
    clash_status TEXT NOT NULL DEFAULT 'untested',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (checkpoint, lora_a, lora_b, weight_regime)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER DEFAULT NULL REFERENCES campaigns(id) ON DELETE SET NULL,
    wave_index INTEGER DEFAULT NULL,
    iter_id INTEGER DEFAULT NULL,
    lineage_id TEXT NOT NULL DEFAULT '',
    phase TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    endpoint TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'ok',
    http_status INTEGER DEFAULT NULL,
    finish_reason TEXT NOT NULL DEFAULT '',
    elapsed_sec REAL NOT NULL DEFAULT 0.0,
    prompt_tokens INTEGER DEFAULT NULL,
    completion_tokens INTEGER DEFAULT NULL,
    tok_per_sec REAL DEFAULT NULL,
    request_json TEXT NOT NULL DEFAULT '{}',
    response_json TEXT NOT NULL DEFAULT '{}',
    raw_reasoning TEXT NOT NULL DEFAULT '',
    raw_content TEXT NOT NULL DEFAULT '',
    parse_warnings_json TEXT NOT NULL DEFAULT '[]',
    error_text TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS campaign_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    wave_index INTEGER NOT NULL DEFAULT 1,
    seq_index INTEGER NOT NULL DEFAULT 0,
    phase TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    target_label TEXT NOT NULL DEFAULT '',
    lineage_id TEXT NOT NULL DEFAULT '',
    iter_id INTEGER DEFAULT NULL,
    llm_call_id INTEGER DEFAULT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    detail TEXT NOT NULL DEFAULT '',
    error_text TEXT NOT NULL DEFAULT '',
    started_at TEXT DEFAULT NULL,
    finished_at TEXT DEFAULT NULL,
    duration_sec REAL DEFAULT NULL,
    est_duration_sec REAL DEFAULT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_iter_campaign ON iterations(campaign_id, id);
CREATE INDEX IF NOT EXISTS idx_iter_lineage ON iterations(lineage_id, iter_index, id);
CREATE INDEX IF NOT EXISTS idx_iter_review_batch ON iterations(review_batch_id, human_rating);
CREATE INDEX IF NOT EXISTS idx_iter_effective_q ON iterations(effective_q DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_calib_active ON calibration_snapshots(is_active, id DESC);
CREATE INDEX IF NOT EXISTS idx_llm_calls_campaign ON llm_calls(campaign_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_llm_calls_created ON llm_calls(id DESC);
CREATE INDEX IF NOT EXISTS idx_campaign_jobs_order ON campaign_jobs(campaign_id, wave_index, seq_index, id);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _loras_to_tokens(loras: dict[str, Any] | list[dict[str, Any]]) -> str:
    if isinstance(loras, dict):
        names = list(loras.keys())
    elif isinstance(loras, list):
        names = [str(item.get("name") or item.get("lora") or "") for item in loras if isinstance(item, dict)]
    else:
        names = []
    cleaned = []
    for n in names:
        base = n.replace("\\", "/").split("/")[-1].replace(".safetensors", "")
        cleaned.append(n.replace("\\", "/"))
        if base:
            cleaned.append(base.replace("_", " ").replace("-", " "))
    return " ".join(cleaned)


def _tags_to_tokens(tags: list[str]) -> str:
    return " ".join(t.replace("-", " ") + " " + t for t in tags if t)


class RefinerDB:
    """Thin, deterministic SQLite wrapper for Refiner Studio."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        ensure_data_dirs()
        self.db_path = Path(db_path) if db_path is not None else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe additive migration for existing DBs
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(campaigns)").fetchall()}
            if "planner_model" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN planner_model TEXT NOT NULL DEFAULT ''")
            if "status_detail" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN status_detail TEXT NOT NULL DEFAULT ''")
            if "last_error" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN last_error TEXT NOT NULL DEFAULT ''")
            if "forked_from_campaign_id" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN forked_from_campaign_id INTEGER DEFAULT NULL")
            if "forked_from_iter_id" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN forked_from_iter_id INTEGER DEFAULT NULL")
            if "run_preset" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN run_preset TEXT NOT NULL DEFAULT ''")
            if "skip_critic" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN skip_critic INTEGER NOT NULL DEFAULT 0")
            if "mutation_guardrails_json" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN mutation_guardrails_json TEXT NOT NULL DEFAULT '{}'")
            if "brief_constraints_json" not in cols:
                conn.execute("ALTER TABLE campaigns ADD COLUMN brief_constraints_json TEXT NOT NULL DEFAULT '{}'")
            iter_cols = {r["name"] for r in conn.execute("PRAGMA table_info(iterations)").fetchall()}
            if "raw_trace_json" not in iter_cols:
                conn.execute("ALTER TABLE iterations ADD COLUMN raw_trace_json TEXT NOT NULL DEFAULT '{}'")
            if "vlm_adherence" not in iter_cols:
                conn.execute("ALTER TABLE iterations ADD COLUMN vlm_adherence REAL DEFAULT NULL")
            if "vlm_aesthetic" not in iter_cols:
                conn.execute("ALTER TABLE iterations ADD COLUMN vlm_aesthetic REAL DEFAULT NULL")
            if "human_adherence" not in iter_cols:
                conn.execute("ALTER TABLE iterations ADD COLUMN human_adherence INTEGER DEFAULT NULL")
            cur = conn.execute("SELECT params_json FROM formula_params WHERE version = ?", (FORMULA_VERSION,))
            if cur.fetchone() is None:
                init_hp = default_hyperparams()
                prev_row = conn.execute("SELECT params_json FROM formula_params ORDER BY updated_at DESC LIMIT 1").fetchone()
                if prev_row:
                    try:
                        prev_p = json.loads(prev_row["params_json"])
                        for k, v in prev_p.items():
                            if k in init_hp and not k.startswith("rubric_weight_"):
                                init_hp[k] = float(v)
                    except Exception:
                        pass
                conn.execute(
                    "INSERT INTO formula_params(version, params_json, updated_at) VALUES (?, ?, ?)",
                    (FORMULA_VERSION, json.dumps(init_hp), utc_now_iso()),
                )

    # --- Hyperparameters ---

    def get_hyperparams(self) -> dict[str, float]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT params_json FROM formula_params WHERE version = ?", (FORMULA_VERSION,)
            ).fetchone()
            base = default_hyperparams()
            if row:
                stored = json.loads(row["params_json"])
                base.update({k: float(v) for k, v in stored.items() if k in base})
            return base

    def save_hyperparams(self, params: dict[str, float]) -> dict[str, float]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO formula_params(version, params_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET params_json=excluded.params_json, updated_at=excluded.updated_at
                """,
                (FORMULA_VERSION, json.dumps(params), now),
            )
        return params

    # --- Campaigns & Waves ---

    def create_campaign(self, data: dict[str, Any]) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO campaigns(
                    title, mode, brief_domain, briefs_json, brief_constraints_json, wave_size, max_waves,
                    target_images, checkpoint, planner_model, vlm_model, vram_mode,
                    pinned_loras_json, banned_loras_json, reference_image_path,
                    run_dir, status, forked_from_campaign_id, forked_from_iter_id,
                    run_preset, skip_critic, mutation_guardrails_json, hyperparams_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data.get("title", "Untitled Campaign"),
                    data.get("mode", "batch_wave"),
                    data.get("brief_domain", "general"),
                    json.dumps(data.get("briefs", [])),
                    json.dumps(data.get("brief_constraints") or {}, ensure_ascii=False),
                    int(data.get("wave_size", 10)),
                    int(data.get("max_waves", 5)),
                    int(data.get("target_images", 50)),
                    data.get("checkpoint", ""),
                    data.get("planner_model", ""),
                    data.get("vlm_model", ""),
                    data.get("vram_mode", "ram_warm_ping_pong"),
                    json.dumps(data.get("pinned_loras", [])),
                    json.dumps(data.get("banned_loras", [])),
                    data.get("reference_image_path", ""),
                    data.get("run_dir", ""),
                    data.get("status", "queued"),
                    data.get("forked_from_campaign_id"),
                    data.get("forked_from_iter_id"),
                    str(data.get("run_preset") or ""),
                    1 if data.get("skip_critic") else 0,
                    json.dumps(data.get("mutation_guardrails") or {}),
                    json.dumps(data.get("hyperparams") or self.get_hyperparams()),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def update_campaign(self, campaign_id: int, **fields: Any) -> None:
        if not fields:
            return
        cols = []
        vals = []
        for k, v in fields.items():
            cols.append(f"{k} = ?")
            vals.append(v)
        vals.append(campaign_id)
        with self.connect() as conn:
            conn.execute(f"UPDATE campaigns SET {', '.join(cols)} WHERE id = ?", vals)

    def get_campaign(self, campaign_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
            return self._decode_campaign(row) if row else None

    def list_campaigns(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*,
                       (SELECT COUNT(*) FROM iterations i WHERE i.campaign_id = c.id) AS rendered_count,
                       (SELECT COUNT(*) FROM iterations i WHERE i.campaign_id = c.id AND i.human_rating IS NOT NULL) AS reviewed_count,
                       (SELECT MAX(i.effective_q) FROM iterations i WHERE i.campaign_id = c.id) AS best_q,
                       (SELECT COUNT(*) FROM campaigns ch WHERE ch.forked_from_campaign_id = c.id) AS child_fork_count
                FROM campaigns c
                ORDER BY c.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = self._decode_campaign(r)
                d["rendered_count"] = r["rendered_count"]
                d["reviewed_count"] = r["reviewed_count"]
                d["best_q"] = r["best_q"]
                d["child_fork_count"] = r["child_fork_count"]
                out.append(d)
            return out

    def get_campaign_deletion_impact(self, campaign_ids: Sequence[int]) -> dict[str, Any]:
        cids = sorted({int(c) for c in campaign_ids if int(c) > 0})
        if not cids:
            return {
                "campaign_ids": [],
                "campaigns": [],
                "detached_children": [],
                "affected_checkpoints": [],
                "total_iterations": 0,
                "run_dirs": [],
            }
        ph = ",".join("?" for _ in cids)
        with self.connect() as conn:
            camps = [
                self._decode_campaign(r)
                for r in conn.execute(f"SELECT * FROM campaigns WHERE id IN ({ph})", cids).fetchall()
            ]
            found_ids = [int(c["id"]) for c in camps]
            if not found_ids:
                return {
                    "campaign_ids": [],
                    "campaigns": [],
                    "detached_children": [],
                    "affected_checkpoints": [],
                    "total_iterations": 0,
                    "run_dirs": [],
                }
            ph2 = ",".join("?" for _ in found_ids)
            iter_rows = conn.execute(
                f"SELECT id, checkpoint FROM iterations WHERE campaign_id IN ({ph2})",
                found_ids,
            ).fetchall()
            iter_ids = [int(r["id"]) for r in iter_rows]
            ckpts = {str(r["checkpoint"]) for r in iter_rows if r["checkpoint"]}
            for c in camps:
                if c.get("checkpoint"):
                    ckpts.add(str(c["checkpoint"]))

            detached_rows = conn.execute(
                f"SELECT id, title, forked_from_campaign_id, forked_from_iter_id FROM campaigns "
                f"WHERE forked_from_campaign_id IN ({ph2}) AND id NOT IN ({ph2})",
                found_ids + found_ids,
            ).fetchall()
            detached = [dict(r) for r in detached_rows]
            if iter_ids:
                ph_i = ",".join("?" for _ in iter_ids)
                extra_detached = conn.execute(
                    f"SELECT id, title, forked_from_campaign_id, forked_from_iter_id FROM campaigns "
                    f"WHERE forked_from_iter_id IN ({ph_i}) AND id NOT IN ({ph2})",
                    iter_ids + found_ids,
                ).fetchall()
                seen_det = {int(d["id"]) for d in detached}
                for r in extra_detached:
                    if int(r["id"]) not in seen_det:
                        detached.append(dict(r))
                        seen_det.add(int(r["id"]))

            return {
                "campaign_ids": found_ids,
                "campaigns": camps,
                "detached_children": detached,
                "affected_checkpoints": sorted(ckpts),
                "total_iterations": len(iter_ids),
                "run_dirs": [str(c.get("run_dir") or "") for c in camps if c.get("run_dir")],
            }

    def delete_campaigns(self, campaign_ids: Sequence[int]) -> dict[str, Any]:
        """Safely delete campaigns + cascade waves/jobs/iterations/FTS5 and unlink cross-campaign references."""
        impact = self.get_campaign_deletion_impact(campaign_ids)
        found_ids: list[int] = impact["campaign_ids"]
        if not found_ids:
            return {
                "deleted_ids": [],
                "detached_children": [],
                "affected_checkpoints": [],
                "deleted_iterations": 0,
                "run_dirs": [],
            }
        ph = ",".join("?" for _ in found_ids)
        with self.connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            iter_ids = [
                int(r["id"])
                for r in conn.execute(
                    f"SELECT id FROM iterations WHERE campaign_id IN ({ph})",
                    found_ids,
                ).fetchall()
            ]
            # 1. Detach cross-campaign fork links
            conn.execute(
                f"UPDATE campaigns SET forked_from_campaign_id = NULL, forked_from_iter_id = NULL "
                f"WHERE forked_from_campaign_id IN ({ph}) AND id NOT IN ({ph})",
                found_ids + found_ids,
            )
            if iter_ids:
                ph_i = ",".join("?" for _ in iter_ids)
                conn.execute(
                    f"UPDATE campaigns SET forked_from_iter_id = NULL "
                    f"WHERE forked_from_iter_id IN ({ph_i}) AND id NOT IN ({ph})",
                    iter_ids + found_ids,
                )
                # 2. Detach cross-campaign parent/rollback links on surviving iterations
                conn.execute(
                    f"UPDATE iterations SET parent_iter_id = NULL "
                    f"WHERE parent_iter_id IN ({ph_i}) AND campaign_id NOT IN ({ph})",
                    iter_ids + found_ids,
                )
                conn.execute(
                    f"UPDATE iterations SET rolled_back_from = NULL "
                    f"WHERE rolled_back_from IN ({ph_i}) AND campaign_id NOT IN ({ph})",
                    iter_ids + found_ids,
                )
            # 3. Explicitly remove llm_calls belonging to these campaigns (FK is ON DELETE SET NULL)
            conn.execute(f"DELETE FROM llm_calls WHERE campaign_id IN ({ph})", found_ids)
            # 4. Delete campaigns -> cascades waves, campaign_jobs, iterations (and FTS5 trigger iterations_ad)
            conn.execute(f"DELETE FROM campaigns WHERE id IN ({ph})", found_ids)

        return {
            "deleted_ids": found_ids,
            "detached_children": impact["detached_children"],
            "affected_checkpoints": impact["affected_checkpoints"],
            "deleted_iterations": impact["total_iterations"],
            "run_dirs": impact["run_dirs"],
        }

    def _decode_campaign(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for jk, outk in (
            ("briefs_json", "briefs"),
            ("pinned_loras_json", "pinned_loras"),
            ("banned_loras_json", "banned_loras"),
            ("hyperparams_json", "hyperparams"),
        ):
            try:
                d[outk] = json.loads(d.get(jk) or "{}")
            except Exception:
                d[outk] = [] if outk != "hyperparams" else {}
        d["skip_critic"] = bool(d.get("skip_critic", 0))
        d["run_preset"] = str(d.get("run_preset") or "")
        try:
            mg = json.loads(d.get("mutation_guardrails_json") or "{}")
            d["mutation_guardrails"] = mg if isinstance(mg, dict) else {}
        except Exception:
            d["mutation_guardrails"] = {}
        try:
            bc = json.loads(d.get("brief_constraints_json") or "{}")
            d["brief_constraints"] = bc if isinstance(bc, dict) else {}
        except Exception:
            d["brief_constraints"] = {}
        return d

    def create_wave(self, campaign_id: int, wave_index: int, phase: str = "phase_a_plan") -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO waves(campaign_id, wave_index, phase, swap_count, started_at) VALUES (?, ?, ?, 0, ?)",
                (campaign_id, wave_index, phase, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def get_max_wave_index(self, campaign_id: int) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(wave_index), 0) AS mx FROM waves WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchone()
            return int(row["mx"]) if row else 0

    def update_wave(self, wave_id: int, **fields: Any) -> None:
        if not fields:
            return
        cols = [f"{k} = ?" for k in fields]
        vals = list(fields.values()) + [wave_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE waves SET {', '.join(cols)} WHERE id = ?", vals)

    # --- Iterations ---

    def insert_iteration(self, rec: dict[str, Any]) -> int:
        loras = rec.get("loras") or {}
        tags = rec.get("tags") or []
        now = rec.get("created_at") or utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO iterations(
                    campaign_id, wave_id, lineage_id, iter_index, parent_iter_id, rolled_back_from,
                    brief, brief_domain, prompt_text, sections_json, checkpoint,
                    loras_json, lora_tokens, width, height, steps, cfg, sampler, scheduler,
                    seed, seed_locked, lock_reason, rejected_delta_json, inner_lr,
                    image_path, thumb_path, winner_path,
                    rubric_json, valid_rubric, base_weighted_sum, veto_multiplier,
                    vlm_utility, vlm_adherence, vlm_aesthetic, vlm_critique, vlm_model,
                    human_rating, human_adherence, tags_json, tag_tokens, human_notes, reviewed_at, needs_audit,
                    q_raw, exec_effective_q, effective_q, calibration_version, review_batch_id,
                    retrieval_audit_json, raw_trace_json, embedding_blob, embedding_model, embedding_dim, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    int(rec["campaign_id"]),
                    rec.get("wave_id"),
                    str(rec["lineage_id"]),
                    int(rec.get("iter_index", 1)),
                    rec.get("parent_iter_id"),
                    rec.get("rolled_back_from"),
                    str(rec.get("brief", "")),
                    str(rec.get("brief_domain", "general")),
                    str(rec.get("prompt_text", "")),
                    json.dumps(rec.get("sections") or {}),
                    str(rec.get("checkpoint", "")),
                    json.dumps(loras),
                    _loras_to_tokens(loras),
                    int(rec.get("width", 1536)),
                    int(rec.get("height", 1024)),
                    int(rec.get("steps", 8)),
                    float(rec.get("cfg", 1.0)),
                    str(rec.get("sampler", "euler")),
                    str(rec.get("scheduler", "simple")),
                    int(rec.get("seed", 0)),
                    1 if rec.get("seed_locked") else 0,
                    str(rec.get("lock_reason", "initial")),
                    json.dumps(rec["rejected_delta"]) if rec.get("rejected_delta") is not None else None,
                    float(rec.get("inner_lr", 0.45)),
                    str(rec.get("image_path", "")),
                    str(rec.get("thumb_path", "")),
                    str(rec.get("winner_path", "")),
                    json.dumps(rec.get("rubric") or {}),
                    1 if rec.get("valid_rubric") else 0,
                    float(rec.get("base_weighted_sum", 0.0)),
                    float(rec.get("veto_multiplier", 0.0)),
                    float(rec.get("vlm_utility", 0.0)),
                    rec.get("vlm_adherence"),
                    rec.get("vlm_aesthetic"),
                    str(rec.get("vlm_critique", "")),
                    str(rec.get("vlm_model", "")),
                    rec.get("human_rating"),
                    rec.get("human_adherence"),
                    json.dumps(tags),
                    _tags_to_tokens(tags),
                    str(rec.get("human_notes", "")),
                    rec.get("reviewed_at"),
                    1 if rec.get("needs_audit") else 0,
                    float(rec.get("q_raw", 0.0)),
                    float(rec.get("exec_effective_q", rec.get("effective_q", 0.0))),
                    float(rec.get("effective_q", 0.0)),
                    str(rec.get("calibration_version", FORMULA_VERSION)),
                    rec.get("review_batch_id"),
                    json.dumps(rec.get("retrieval_audit") or {}),
                    json.dumps(rec.get("raw_trace") or {}, ensure_ascii=False),
                    rec.get("embedding_blob"),
                    str(rec.get("embedding_model", "")),
                    int(rec.get("embedding_dim", 0)),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def update_iteration(self, iter_id: int, **fields: Any) -> None:
        if not fields:
            return
        mapped: dict[str, Any] = {}
        for k, v in fields.items():
            if k == "loras":
                mapped["loras_json"] = json.dumps(v)
                mapped["lora_tokens"] = _loras_to_tokens(v)
            elif k == "tags":
                mapped["tags_json"] = json.dumps(v)
                mapped["tag_tokens"] = _tags_to_tokens(v)
            elif k == "rubric":
                mapped["rubric_json"] = json.dumps(v)
            elif k == "sections":
                mapped["sections_json"] = json.dumps(v)
            elif k == "rejected_delta":
                mapped["rejected_delta_json"] = json.dumps(v) if v is not None else None
            elif k == "retrieval_audit":
                mapped["retrieval_audit_json"] = json.dumps(v)
            elif k == "raw_trace":
                mapped["raw_trace_json"] = json.dumps(v or {}, ensure_ascii=False)
            else:
                mapped[k] = v
        cols = [f"{k} = ?" for k in mapped]
        vals = list(mapped.values()) + [iter_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE iterations SET {', '.join(cols)} WHERE id = ?", vals)

    def _decode_iteration(self, row: sqlite3.Row, include_blob: bool = False) -> dict[str, Any]:
        d = dict(row)
        if not include_blob:
            d.pop("embedding_blob", None)
        for jk, outk, default in (
            ("sections_json", "sections", {}),
            ("loras_json", "loras", {}),
            ("rubric_json", "rubric", {}),
            ("tags_json", "tags", []),
            ("rejected_delta_json", "rejected_delta", None),
            ("retrieval_audit_json", "retrieval_audit", {}),
            ("raw_trace_json", "raw_trace", {}),
        ):
            raw = d.get(jk)
            if raw is None:
                d[outk] = default
            else:
                try:
                    d[outk] = json.loads(raw)
                except Exception:
                    d[outk] = default
        d["seed_locked"] = bool(d.get("seed_locked"))
        d["valid_rubric"] = bool(d.get("valid_rubric"))
        d["needs_audit"] = bool(d.get("needs_audit"))
        # Backfill split sub-scores on legacy 5-axis rows if not persisted yet
        rub = d.get("rubric") or {}
        if d["valid_rubric"] and isinstance(rub, dict):
            if d.get("vlm_adherence") is None and all(k in rub for k in ("comp", "pose", "act")):
                adh_vals = [float(rub[k]) for k in ("subj", "comp", "pose", "act") if k in rub]
                d["vlm_adherence"] = round(sum(adh_vals) / max(1, len(adh_vals)), 4)
            if d.get("vlm_aesthetic") is None and all(k in rub for k in ("tech", "style")):
                aes_vals = [float(rub[k]) for k in ("tech", "style", "appeal") if k in rub]
                d["vlm_aesthetic"] = round(sum(aes_vals) / max(1, len(aes_vals)), 4)
        return d

    def get_iteration(self, iter_id: int, include_blob: bool = False) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM iterations WHERE id = ?", (iter_id,)).fetchone()
            return self._decode_iteration(row, include_blob=include_blob) if row else None

    def list_iterations(
        self,
        campaign_id: int | None = None,
        lineage_id: str | None = None,
        only_unreviewed: bool = False,
        only_reviewed: bool = False,
        only_audit: bool = False,
        min_vlm: float | None = None,
        min_human: int | None = None,
        max_human: int | None = None,
        include_blob: bool = False,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        vals: list[Any] = []
        if campaign_id is not None:
            clauses.append("campaign_id = ?")
            vals.append(campaign_id)
        if lineage_id is not None:
            clauses.append("lineage_id = ?")
            vals.append(lineage_id)
        if only_unreviewed:
            clauses.append("human_rating IS NULL")
        if only_reviewed:
            clauses.append("human_rating IS NOT NULL")
        if only_audit:
            clauses.append("needs_audit = 1")
        if min_vlm is not None:
            clauses.append("vlm_utility >= ?")
            vals.append(min_vlm)
        if min_human is not None:
            clauses.append("human_rating >= ?")
            vals.append(min_human)
        if max_human is not None:
            clauses.append("human_rating <= ?")
            vals.append(max_human)
        vals.append(limit)
        sql = f"SELECT * FROM iterations WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?"
        with self.connect() as conn:
            rows = conn.execute(sql, vals).fetchall()
            return [self._decode_iteration(r, include_blob=include_blob) for r in rows]

    def get_lineage(self, lineage_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM iterations WHERE lineage_id = ? ORDER BY iter_index ASC, id ASC",
                (lineage_id,),
            ).fetchall()
            return [self._decode_iteration(r) for r in rows]

    def search_fts_bm25(self, query_text: str, limit: int = 50) -> list[tuple[int, float]]:
        """Sanitize query and run SQLite FTS5 bm25() ascending (lower/more-negative is better)."""
        tokens = [
            "".join(ch for ch in tok if ch.isalnum() or ch in ("_", "-"))
            for tok in (query_text or "").split()
        ]
        tokens = [t for t in tokens if len(t) >= 2][:16]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens)
        with self.connect() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT rowid, bm25(iterations_fts) AS score
                    FROM iterations_fts
                    WHERE iterations_fts MATCH ?
                    ORDER BY score ASC, rowid DESC
                    LIMIT ?
                    """,
                    (fts_query, limit),
                ).fetchall()
                return [(int(r["rowid"]), float(r["score"])) for r in rows]
            except sqlite3.OperationalError:
                return []

    # --- Review Batches & Calibration Snapshots ---

    def insert_review_batch(self, data: dict[str, Any]) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO review_batches(
                    submitted_at, rated_count, mean_human_score,
                    eval_loss_mse_oof, spearman_rho, kendall_tau,
                    post_fusion_mae, calibration_snapshot_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data.get("submitted_at") or utc_now_iso(),
                    int(data.get("rated_count", 0)),
                    data.get("mean_human_score"),
                    data.get("eval_loss_mse_oof"),
                    data.get("spearman_rho"),
                    data.get("kendall_tau"),
                    data.get("post_fusion_mae"),
                    data.get("calibration_snapshot_id"),
                ),
            )
            return int(cur.lastrowid)

    def list_review_batches(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM review_batches ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def insert_calibration_snapshot(self, snap: dict[str, Any], activate: bool = True) -> int:
        with self.connect() as conn:
            if activate:
                conn.execute("UPDATE calibration_snapshots SET is_active = 0 WHERE is_active = 1")
            cur = conn.execute(
                """
                INSERT INTO calibration_snapshots(
                    review_batch_id, formula_version, vlm_noise_sigma,
                    n_human, n_pos, n_neg, n_lineages,
                    a_hat_json, b0, b1, cal_model_json,
                    tau_stop_hat, youden_j_w, cv_mse_hat, cv_mse_default,
                    ci_max_halfwidth, ci_bounds_json, status, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.get("review_batch_id"),
                    snap.get("formula_version", FORMULA_VERSION),
                    float(snap.get("vlm_noise_sigma", 0.025)),
                    int(snap.get("n_human", 0)),
                    int(snap.get("n_pos", 0)),
                    int(snap.get("n_neg", 0)),
                    int(snap.get("n_lineages", 0)),
                    json.dumps(snap.get("a_hat") or {}),
                    float(snap.get("b0", 0.0)),
                    float(snap.get("b1", 1.0)),
                    json.dumps(snap.get("cal_model") or {"kind": "identity"}),
                    float(snap.get("tau_stop_hat", 0.85)),
                    snap.get("youden_j_w"),
                    snap.get("cv_mse_hat"),
                    snap.get("cv_mse_default"),
                    snap.get("ci_max_halfwidth"),
                    json.dumps(snap.get("ci_bounds") or {}),
                    str(snap.get("status", "insufficient_data")),
                    1 if activate else 0,
                    snap.get("created_at") or utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_active_calibration(self) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM calibration_snapshots WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT * FROM calibration_snapshots ORDER BY id DESC LIMIT 1"
                ).fetchone()
            if not row:
                return None
            d = dict(row)
            for jk, outk in (("a_hat_json", "a_hat"), ("cal_model_json", "cal_model"), ("ci_bounds_json", "ci_bounds")):
                try:
                    d[outk] = json.loads(d.get(jk) or "{}")
                except Exception:
                    d[outk] = {}
            return d

    # --- Materialized LoRA Posteriors & Pair Stats ---

    def replace_lora_posteriors(self, checkpoint: str, rows: list[dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("DELETE FROM lora_posteriors WHERE checkpoint = ?", (checkpoint,))
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO lora_posteriors(
                        checkpoint, lora_path, prior_w, w_min, w_max, span,
                        learned_w, spread_s2, c_total, k_conf, k_outer, burn_peak_w,
                        sample_count, ucb_score, defect_rate, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        checkpoint,
                        r["lora_path"],
                        float(r["prior_w"]),
                        float(r["w_min"]),
                        float(r["w_max"]),
                        float(r["span"]),
                        float(r["learned_w"]),
                        float(r["spread_s2"]),
                        float(r["c_total"]),
                        float(r["k_conf"]),
                        float(r["k_outer"]),
                        r.get("burn_peak_w"),
                        int(r.get("sample_count", 0)),
                        float(r.get("ucb_score", 0.5)),
                        float(r.get("defect_rate", 0.2)),
                        now,
                    ),
                )

    def get_lora_posteriors(self, checkpoint: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if checkpoint:
                rows = conn.execute(
                    "SELECT * FROM lora_posteriors WHERE checkpoint = ? ORDER BY ucb_score DESC, lora_path ASC",
                    (checkpoint,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM lora_posteriors ORDER BY ucb_score DESC, lora_path ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def replace_lora_pair_stats(self, checkpoint: str, rows: list[dict[str, Any]]) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute("DELETE FROM lora_pair_stats WHERE checkpoint = ?", (checkpoint,))
            for r in rows:
                a, b = sorted((r["lora_a"], r["lora_b"]))
                conn.execute(
                    """
                    INSERT INTO lora_pair_stats(
                        checkpoint, lora_a, lora_b, weight_regime,
                        pair_runs, psi_raw, psi_shrunk, psi_se, clash_status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        checkpoint,
                        a,
                        b,
                        str(r.get("weight_regime", "all")),
                        int(r.get("pair_runs", 0)),
                        float(r.get("psi_raw", 0.0)),
                        float(r.get("psi_shrunk", 0.0)),
                        float(r.get("psi_se", 0.0)),
                        str(r.get("clash_status", "untested")),
                        now,
                    ),
                )

    def get_lora_pair_stats(self, checkpoint: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if checkpoint:
                rows = conn.execute(
                    "SELECT * FROM lora_pair_stats WHERE checkpoint = ? ORDER BY psi_shrunk ASC, pair_runs DESC",
                    (checkpoint,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM lora_pair_stats ORDER BY psi_shrunk ASC, pair_runs DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Failure-Safe Wire-Level LLM Call Logs (llm_calls) ---

    def insert_llm_call(self, rec: dict[str, Any]) -> int:
        now = rec.get("created_at") or utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO llm_calls(
                    campaign_id, wave_index, iter_id, lineage_id, phase, model, endpoint,
                    status, http_status, finish_reason, elapsed_sec,
                    prompt_tokens, completion_tokens, tok_per_sec,
                    request_json, response_json, raw_reasoning, raw_content,
                    parse_warnings_json, error_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.get("campaign_id"),
                    rec.get("wave_index"),
                    rec.get("iter_id"),
                    str(rec.get("lineage_id") or ""),
                    str(rec.get("phase") or ""),
                    str(rec.get("model") or ""),
                    str(rec.get("endpoint") or ""),
                    str(rec.get("status") or "ok"),
                    rec.get("http_status"),
                    str(rec.get("finish_reason") or ""),
                    float(rec.get("elapsed_sec") or 0.0),
                    rec.get("prompt_tokens"),
                    rec.get("completion_tokens"),
                    rec.get("tok_per_sec"),
                    json.dumps(rec.get("request_json") or {}, ensure_ascii=False),
                    json.dumps(rec.get("response_json") or {}, ensure_ascii=False),
                    str(rec.get("raw_reasoning") or ""),
                    str(rec.get("raw_content") or ""),
                    json.dumps(rec.get("parse_warnings") or [], ensure_ascii=False),
                    str(rec.get("error_text") or ""),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def link_llm_call_iteration(self, call_id: int, iter_id: int) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE llm_calls SET iter_id = ? WHERE id = ?", (int(iter_id), int(call_id)))

    def _decode_llm_call(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for jk, outk, default in (
            ("request_json", "request_payload", {}),
            ("response_json", "response_payload", {}),
            ("parse_warnings_json", "parse_warnings", []),
        ):
            raw = d.get(jk)
            try:
                d[outk] = json.loads(raw) if raw else default
            except Exception:
                d[outk] = default
        return d

    def list_llm_calls(
        self,
        campaign_id: int | None = None,
        phase: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        vals: list[Any] = []
        if campaign_id is not None:
            clauses.append("campaign_id = ?")
            vals.append(int(campaign_id))
        if phase:
            clauses.append("phase = ?")
            vals.append(phase)
        if status:
            clauses.append("status = ?")
            vals.append(status)
        vals.append(limit)
        sql = f"SELECT * FROM llm_calls WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?"
        with self.connect() as conn:
            rows = conn.execute(sql, vals).fetchall()
            return [self._decode_llm_call(r) for r in rows]

    def get_llm_call(self, call_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM llm_calls WHERE id = ?", (int(call_id),)).fetchone()
            return self._decode_llm_call(row) if row else None

    # --- Per-Job Execution Queue (campaign_jobs) ---

    def create_campaign_jobs(self, jobs: list[dict[str, Any]]) -> list[int]:
        now = utc_now_iso()
        ids: list[int] = []
        with self.connect() as conn:
            for j in jobs:
                cur = conn.execute(
                    """
                    INSERT INTO campaign_jobs(
                        campaign_id, wave_index, seq_index, phase, title, target_label,
                        lineage_id, iter_id, llm_call_id, status, detail, error_text,
                        started_at, finished_at, duration_sec, est_duration_sec, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(j["campaign_id"]),
                        int(j.get("wave_index", 1)),
                        int(j.get("seq_index", 0)),
                        str(j.get("phase") or ""),
                        str(j.get("title") or ""),
                        str(j.get("target_label") or ""),
                        str(j.get("lineage_id") or ""),
                        j.get("iter_id"),
                        j.get("llm_call_id"),
                        str(j.get("status") or "queued"),
                        str(j.get("detail") or ""),
                        str(j.get("error_text") or ""),
                        j.get("started_at"),
                        j.get("finished_at"),
                        j.get("duration_sec"),
                        j.get("est_duration_sec"),
                        now,
                    ),
                )
                ids.append(int(cur.lastrowid))
        return ids

    def update_campaign_job(self, job_id: int, **fields: Any) -> None:
        if not fields:
            return
        cols = [f"{k} = ?" for k in fields]
        vals = list(fields.values()) + [int(job_id)]
        with self.connect() as conn:
            conn.execute(f"UPDATE campaign_jobs SET {', '.join(cols)} WHERE id = ?", vals)

    def list_campaign_jobs(self, campaign_id: int, limit: int = 500) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM campaign_jobs
                WHERE campaign_id = ?
                ORDER BY wave_index ASC, seq_index ASC, id ASC
                LIMIT ?
                """,
                (int(campaign_id), limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_remaining_jobs(
        self,
        campaign_id: int,
        from_statuses: tuple[str, ...] = ("queued", "running"),
        new_status: str = "cancelled",
        detail: str = "",
    ) -> None:
        if not from_statuses:
            return
        ph = ", ".join("?" for _ in from_statuses)
        now = utc_now_iso()
        with self.connect() as conn:
            if detail:
                conn.execute(
                    f"UPDATE campaign_jobs SET status = ?, detail = ?, finished_at = COALESCE(finished_at, ?) WHERE campaign_id = ? AND status IN ({ph})",
                    (new_status, detail, now, int(campaign_id), *from_statuses),
                )
            else:
                conn.execute(
                    f"UPDATE campaign_jobs SET status = ?, finished_at = COALESCE(finished_at, ?) WHERE campaign_id = ? AND status IN ({ph})",
                    (new_status, now, int(campaign_id), *from_statuses),
                )
