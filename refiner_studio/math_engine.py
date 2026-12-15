"""Pure functional self-improvement math engine (Eq 1 through Eq 7).

Strict architectural boundary: imports ONLY Python standard library + numpy + scipy.
Zero database, filesystem, or HTTP I/O.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.stats import kendalltau, spearmanr

FORMULA_VERSION = "2.1.0"
AXES: tuple[str, ...] = ("subj", "comp", "pose", "act", "tech", "style", "appeal")
LEGACY_AXES_5: tuple[str, ...] = ("comp", "pose", "act", "tech", "style")
ADHERENCE_AXES: tuple[str, ...] = ("subj", "comp", "pose", "act")
AESTHETIC_AXES: tuple[str, ...] = ("tech", "style", "appeal")
DEFAULT_WEIGHTS_7: tuple[float, ...] = (0.16, 0.11, 0.20, 0.21, 0.12, 0.08, 0.12)
DEFAULT_WEIGHTS_5: tuple[float, ...] = (0.18, 0.27, 0.25, 0.18, 0.12)

TAG_SEVERITY: dict[str, float] = {
    "wrong-subject": 1.0,
    "ugly-face": 1.0,
    "extra-limbs": 1.0,
    "missing-fingers": 1.0,
    "missing-limbs": 1.0,
    "wrong-action": 1.0,
    "overcooked-lora": 1.0,
    "plastic-skin": 0.5,
    "great-pose": 0.0,
    "off-prompt-good": 0.0,
    "keep-seed-refine": 0.0,
}


# ---------------------------------------------------------------------------
# Typed Return Payloads (for Engine + Tab 4 Live Formula Audit)
# ---------------------------------------------------------------------------

@dataclass
class UtilityResult:
    valid_rubric: bool
    base_weighted_sum: float
    veto_multiplier: float
    u_vlm: float
    rubric_vec: list[float]
    weights_norm: list[float]
    u_adherence: float = 0.0
    u_aesthetic: float = 0.0
    rubric_axes: list[str] = field(default_factory=lambda: list(AXES))
    formula_version: str = FORMULA_VERSION
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EffectiveUtilityResult:
    u_tilde: float
    y_human: float | None
    defect_severity_sum: float
    defect_penalty: float
    q_raw: float
    effective_q: float
    y_human_adherence: float | None = None
    formula_version: str = FORMULA_VERSION
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AlignmentMetrics:
    n_rated: int
    eval_loss_mse: float | None
    cv_mse_oof: float | None
    spearman_rho: float | None
    kendall_tau: float | None
    post_fusion_mae: float | None
    formula_version: str = FORMULA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationResult:
    status: str  # "ready" | "low_confidence_preview" | "preview_gated" | "insufficient_data" | "single_class"
    a_hat: dict[str, float]
    b0: float
    b1: float
    tau_stop_hat: float
    youden_j_w: float | None
    cv_mse_hat: float | None
    cv_mse_default: float | None
    ci_max_halfwidth: float | None
    ci_bounds: dict[str, list[float]]
    cal_model: dict[str, Any]
    n_human: int
    n_pos: int
    n_neg: int
    n_lineages: int
    formula_version: str = FORMULA_VERSION
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SeedPolicyDecision:
    action: str  # stop_winner | stop_budget_or_patience | lock_human_override | reroll_human_reject | reroll_geometry_fail | rollback_and_lock | lock_hill_climb
    seed_locked: bool
    lock_reason: str
    anchor_iter_id: int | None
    parent_iter_id: int | None
    rolled_back_from: int | None
    target_seed: int | None
    inner_lr: float
    rejected_delta: dict[str, Any] | None
    weakest_axis: str
    needs_incumbent_rescore: bool = False
    formula_version: str = FORMULA_VERSION
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalBundle:
    positive_exemplars: list[dict[str, Any]]
    explore_exemplar: dict[str, Any] | None
    contrastive_fix_pair: dict[str, Any] | None
    anti_pattern: dict[str, Any] | None
    fallback_mode: str
    formula_version: str = FORMULA_VERSION
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoraPosterior:
    lora_path: str
    prior_w: float
    w_min: float
    w_max: float
    span: float
    learned_w: float
    spread_s2: float
    c_total: float
    k_conf: float
    k_outer: float
    burn_peak_w: float | None
    sample_count: int
    k_step_series: list[float] = field(default_factory=list)
    formula_version: str = FORMULA_VERSION
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _valid_unit_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        return None
    return v


def _extract_rubric_with_mode(
    rubric: dict[str, Any] | Sequence[Any] | None,
) -> tuple[list[float], tuple[str, ...], str] | None:
    """Parse either 7-axis v2.1 rubric or legacy 5-axis v2.0 rubric (fail-closed on NaN/missing/OOB)."""
    if rubric is None:
        return None
    if isinstance(rubric, dict):
        has_7 = all(ax in rubric and rubric[ax] is not None for ax in AXES)
        if has_7:
            vals: list[float] = []
            for ax in AXES:
                v = _valid_unit_float(rubric[ax])
                if v is None:
                    return None
                vals.append(v)
            return vals, AXES, "v2_7axis"
        has_5 = all(ax in rubric and rubric[ax] is not None for ax in LEGACY_AXES_5)
        if has_5:
            vals5: list[float] = []
            for ax in LEGACY_AXES_5:
                v = _valid_unit_float(rubric[ax])
                if v is None:
                    return None
                vals5.append(v)
            return vals5, LEGACY_AXES_5, "legacy_5axis"
        return None
    if isinstance(rubric, (list, tuple, np.ndarray)):
        if len(rubric) == 7:
            vals7: list[float] = []
            for raw in rubric:
                v = _valid_unit_float(raw)
                if v is None:
                    return None
                vals7.append(v)
            return vals7, AXES, "v2_7axis"
        if len(rubric) == 5:
            vals5_seq: list[float] = []
            for raw in rubric:
                v = _valid_unit_float(raw)
                if v is None:
                    return None
                vals5_seq.append(v)
            return vals5_seq, LEGACY_AXES_5, "legacy_5axis"
    return None


def _extract_rubric_map(rubric: dict[str, Any] | Sequence[Any] | None) -> dict[str, float] | None:
    """Return a full 7-axis named map for any valid 5-axis or 7-axis rubric."""
    parsed = _extract_rubric_with_mode(rubric)
    if parsed is None:
        return None
    vals, axes_used, mode = parsed
    rm = {ax: vals[i] for i, ax in enumerate(axes_used)}
    if mode == "legacy_5axis":
        rm["subj"] = rm["comp"]
        rm["appeal"] = 0.5 * (rm["tech"] + rm["style"])
    return rm


def _extract_rubric_vec(
    rubric: dict[str, Any] | Sequence[Any] | None,
    target_axes: tuple[str, ...] = AXES,
) -> list[float] | None:
    rm = _extract_rubric_map(rubric)
    if rm is None:
        return None
    return [rm[ax] for ax in target_axes]


def _normalize_weights(
    a: Sequence[float] | dict[str, float] | None,
    target_axes: tuple[str, ...] = AXES,
) -> list[float]:
    defaults = DEFAULT_WEIGHTS_7 if len(target_axes) == 7 else DEFAULT_WEIGHTS_5
    if a is None:
        raw = list(defaults)
    elif isinstance(a, dict):
        def_map = {ax: defaults[i] for i, ax in enumerate(target_axes)}
        raw = [max(0.0, float(a.get(ax, def_map[ax]))) for ax in target_axes]
    else:
        seq = [max(0.0, float(x)) for x in a]
        if len(seq) == len(target_axes):
            raw = seq
        elif len(seq) == 7 and len(target_axes) == 5:
            # Project 7-axis weights onto legacy 5 axes (comp, pose, act, tech, style)
            raw = [seq[1], seq[2], seq[3], seq[4], seq[5]]
        elif len(seq) == 5 and len(target_axes) == 7:
            # Expand 5-axis weights onto 7 axes preserving ratio
            raw = [0.55 * seq[0], 0.45 * seq[0], seq[1], seq[2], seq[3], 0.50 * seq[4], 0.50 * seq[4]]
        else:
            raw = list(defaults)
    s = sum(raw)
    if s <= 0.0 or not math.isfinite(s):
        return list(defaults)
    return [x / s for x in raw]


def _extract_taus_map(taus: dict[str, float] | Sequence[float] | None) -> dict[str, float]:
    base = {"subj": 0.70, "pose": 0.70, "act": 0.75, "tech": 0.70}
    if taus is None:
        return base
    if isinstance(taus, dict):
        return {k: float(taus.get(k, v)) for k, v in base.items()}
    seq = [float(x) for x in taus]
    if len(seq) == 4:
        return {"subj": seq[0], "pose": seq[1], "act": seq[2], "tech": seq[3]}
    if len(seq) == 3:
        return {"subj": 0.70, "pose": seq[0], "act": seq[1], "tech": seq[2]}
    if len(seq) == 7:
        return {"subj": seq[0], "pose": seq[2], "act": seq[3], "tech": seq[4]}
    if len(seq) == 5:
        return {"subj": 0.70, "pose": seq[1], "act": seq[2], "tech": seq[3]}
    return base


def _softmin_veto(ratios: Sequence[float], gamma: float, beta_veto: float) -> tuple[float, float]:
    if not ratios:
        return 1.0, 1.0
    beta = max(1.0, float(beta_veto))
    v_min = min(ratios)
    mean_exp = sum(math.exp(-beta * (v - v_min)) for v in ratios) / float(len(ratios))
    softmin_v = _clip01(v_min - math.log(mean_exp) / beta)
    veto_mult = _clip01(softmin_v ** float(gamma))
    return softmin_v, veto_mult


def _clip01(val: float) -> float:
    return min(1.0, max(0.0, float(val)))


def _project_simplex_bounded(v: np.ndarray, low: float = 0.02, high: float = 0.80) -> np.ndarray:
    arr = np.clip(np.asarray(v, dtype=float), low, high)
    for _ in range(30):
        diff = 1.0 - float(arr.sum())
        if abs(diff) < 1e-10:
            break
        free = (arr > low + 1e-12) if diff < 0 else (arr < high - 1e-12)
        if not np.any(free):
            break
        arr[free] = np.clip(arr[free] + diff / float(np.sum(free)), low, high)
    return arr / float(arr.sum())


# ---------------------------------------------------------------------------
# Eq 1. Softmin-Stabilized Soft-Veto VLM Utility (Split Prompt Fit & Aesthetic)
# ---------------------------------------------------------------------------

def compute_soft_veto_utility(
    rubric: dict[str, Any] | Sequence[Any] | None,
    a: Sequence[float] | dict[str, float] | None = None,
    taus: dict[str, float] | Sequence[float] | None = None,
    gamma: float = 1.5,
    beta_veto: float = 20.0,
) -> UtilityResult:
    """Eq 1: Weighted 7-axis (or legacy 5-axis) rubric * smooth softmin veto + split u_adherence & u_aesthetic."""
    parsed = _extract_rubric_with_mode(rubric)
    if parsed is None:
        fallback_axes = AXES
        return UtilityResult(
            valid_rubric=False,
            base_weighted_sum=0.0,
            veto_multiplier=0.0,
            u_vlm=0.0,
            rubric_vec=[0.0] * len(fallback_axes),
            weights_norm=_normalize_weights(a, fallback_axes),
            u_adherence=0.0,
            u_aesthetic=0.0,
            rubric_axes=list(fallback_axes),
            explanation={"reason": "invalid_or_missing_rubric_fail_closed"},
        )

    r, axes_used, mode = parsed
    a_norm = _normalize_weights(a, axes_used)
    rm = {ax: r[i] for i, ax in enumerate(axes_used)}
    wm = {ax: a_norm[i] for i, ax in enumerate(axes_used)}
    tau_map = _extract_taus_map(taus)

    if mode == "v2_7axis":
        crit_keys = ("subj", "pose", "act", "tech")
        adh_keys = ADHERENCE_AXES
        adh_veto_keys = ("subj", "pose", "act")
        aes_keys = AESTHETIC_AXES
    else:
        crit_keys = ("pose", "act", "tech")
        adh_keys = ("comp", "pose", "act")
        adh_veto_keys = ("pose", "act")
        aes_keys = ("tech", "style")

    crit_ratios = {k: min(1.0, rm[k] / max(0.05, tau_map[k])) for k in crit_keys}
    softmin_v, veto_mult = _softmin_veto(list(crit_ratios.values()), gamma=gamma, beta_veto=beta_veto)
    base_sum = _clip01(sum(a_norm[i] * r[i] for i in range(len(axes_used))))
    u_vlm = _clip01(base_sum * veto_mult)

    # Split sub-score 1: Prompt Adherence (subject, comp, pose, action)
    adh_w_sum = sum(wm[k] for k in adh_keys) or 1.0
    adh_base = _clip01(sum((wm[k] / adh_w_sum) * rm[k] for k in adh_keys))
    _, adh_veto = _softmin_veto([min(1.0, rm[k] / max(0.05, tau_map[k])) for k in adh_veto_keys], gamma=gamma, beta_veto=beta_veto)
    u_adherence = _clip01(adh_base * adh_veto)

    # Split sub-score 2: Aesthetic & Craft (tech, style, appeal) — isolated from prompt misses
    aes_w_sum = sum(wm[k] for k in aes_keys) or 1.0
    aes_base = _clip01(sum((wm[k] / aes_w_sum) * rm[k] for k in aes_keys))
    tech_ratio = min(1.0, rm["tech"] / max(0.05, tau_map["tech"]))
    aes_veto = _clip01(tech_ratio ** float(gamma))
    u_aesthetic = _clip01(aes_base * aes_veto)

    return UtilityResult(
        valid_rubric=True,
        base_weighted_sum=round(base_sum, 6),
        veto_multiplier=round(veto_mult, 6),
        u_vlm=round(u_vlm, 6),
        rubric_vec=r,
        weights_norm=a_norm,
        u_adherence=round(u_adherence, 6),
        u_aesthetic=round(u_aesthetic, 6),
        rubric_axes=list(axes_used),
        explanation={
            "rubric_mode": mode,
            "critical_ratios": {k: round(v, 4) for k, v in crit_ratios.items()},
            "softmin_v": round(softmin_v, 6),
            "adherence_base": round(adh_base, 6),
            "adherence_veto": round(adh_veto, 6),
            "aesthetic_base": round(aes_base, 6),
            "aesthetic_veto": round(aes_veto, 6),
            "gamma": float(gamma),
            "beta_veto": max(1.0, float(beta_veto)),
        },
    )


# ---------------------------------------------------------------------------
# Eq 2. Human-Calibrated Fusion Q_i, PAVA Isotonic g_cal, & Critic Alignment
# ---------------------------------------------------------------------------

def _pava_isotonic_increasing(x: np.ndarray, y: np.ndarray) -> tuple[list[float], list[float]]:
    """Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) for 1D non-decreasing isotonic fit."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]

    # Collapse duplicate x values first via mean y and combined weight
    uniq_x: list[float] = []
    block_y: list[float] = []
    block_w: list[float] = []
    for xi, yi in zip(xs, ys):
        fxi, fyi = float(xi), float(yi)
        if uniq_x and abs(fxi - uniq_x[-1]) < 1e-12:
            w = block_w[-1]
            block_y[-1] = (block_y[-1] * w + fyi) / (w + 1.0)
            block_w[-1] = w + 1.0
        else:
            uniq_x.append(fxi)
            block_y.append(fyi)
            block_w.append(1.0)

    # Maintain stack of blocks: [x_min, x_max, mean_y, weight]
    blocks: list[list[float]] = []
    for xi, yi, wi in zip(uniq_x, block_y, block_w):
        blocks.append([xi, xi, yi, wi])
        while len(blocks) >= 2 and blocks[-2][2] > blocks[-1][2]:
            b2 = blocks.pop()
            b1 = blocks.pop()
            w_tot = b1[3] + b2[3]
            y_avg = (b1[2] * b1[3] + b2[2] * b2[3]) / w_tot
            blocks.append([b1[0], b2[1], y_avg, w_tot])

    # Extract piecewise-linear knot pairs preserving monotonicity
    knots_x: list[float] = []
    knots_y: list[float] = []
    for x_lo, x_hi, y_val, _ in blocks:
        yc = _clip01(y_val)
        knots_x.append(x_lo)
        knots_y.append(yc)
        if abs(x_hi - x_lo) > 1e-12:
            knots_x.append(x_hi)
            knots_y.append(yc)
    return knots_x, knots_y


def fit_vlm_calibrator(
    u_vlm_vals: Sequence[float],
    y_h_vals: Sequence[float],
    lambda_cal: float = 0.25,
    min_affine: int = 8,
    min_isotonic: int = 20,
) -> dict[str, Any]:
    """Fit scale-alignment calibrator g_cal(u): identity (<8), affine (8..19), PAVA isotonic (>=20)."""
    pairs = [
        (float(u), float(y))
        for u, y in zip(u_vlm_vals, y_h_vals)
        if math.isfinite(float(u)) and math.isfinite(float(y))
    ]
    n = len(pairs)
    if n < min_affine:
        return {"kind": "identity", "n": n}

    u_arr = np.array([p[0] for p in pairs], dtype=float)
    y_arr = np.array([p[1] for p in pairs], dtype=float)

    if n < min_isotonic:
        # Ridge-shrunk affine toward (a_cal=0.0, b_cal=1.0), constrained b_cal >= 0.25
        def loss_fn(theta: np.ndarray) -> float:
            a_c, b_c = float(theta[0]), float(theta[1])
            pred = a_c + b_c * u_arr
            return float(np.sum((pred - y_arr) ** 2)) + float(lambda_cal) * (a_c ** 2 + (b_c - 1.0) ** 2)

        res = minimize(
            loss_fn,
            x0=np.array([0.0, 1.0]),
            method="L-BFGS-B",
            bounds=[(-0.5, 0.5), (0.25, 2.5)],
        )
        a_cal, b_cal = float(res.x[0]), float(res.x[1])
        return {"kind": "affine", "n": n, "a_cal": round(a_cal, 6), "b_cal": round(b_cal, 6)}

    knots_x, knots_y = _pava_isotonic_increasing(u_arr, y_arr)
    return {"kind": "pava_isotonic", "n": n, "knots_x": knots_x, "knots_y": knots_y}


def apply_vlm_calibrator(u_vlm: float, cal_model: dict[str, Any] | None) -> float:
    u = _clip01(u_vlm)
    if not cal_model:
        return u
    kind = cal_model.get("kind", "identity")
    if kind == "affine":
        a_c = float(cal_model.get("a_cal", 0.0))
        b_c = float(cal_model.get("b_cal", 1.0))
        return _clip01(a_c + b_c * u)
    if kind == "pava_isotonic":
        kx = cal_model.get("knots_x") or []
        ky = cal_model.get("knots_y") or []
        if len(kx) >= 1 and len(kx) == len(ky):
            return _clip01(float(np.interp(u, kx, ky)))
    return u


def compute_defect_severity(tags: Sequence[str] | None) -> float:
    if not tags:
        return 0.0
    # Deduplicate tags so duplicate entries don't inflate penalty
    return float(sum(TAG_SEVERITY.get(t, 0.0) for t in set(tags)))


def compute_effective_utility(
    u_vlm: float,
    human_rating: int | None = None,
    tags: Sequence[str] | None = None,
    cal_model: dict[str, Any] | None = None,
    lambda_h: float = 0.75,
    phi_defect: float = 0.03,
    phi_cap: float = 0.12,
    human_adherence: int | None = None,
    adherence_blend: float = 0.35,
) -> EffectiveUtilityResult:
    """Eq 2: Align U_VLM -> U_tilde via g_cal, fuse with human 1..10 visual + optional 0..2 prompt-fit score, apply capped defect penalty."""
    u_tilde = apply_vlm_calibrator(u_vlm, cal_model)
    s_i = compute_defect_severity(tags)

    y_adh: float | None = None
    if human_adherence is not None:
        a_clamped = max(0, min(2, int(human_adherence)))
        y_adh = a_clamped / 2.0

    if human_rating is not None:
        h_clamped = max(1, min(10, int(human_rating)))
        y_visual = (h_clamped - 1.0) / 9.0
        if y_adh is not None:
            w_adh = _clip01(adherence_blend)
            y_h = _clip01((1.0 - w_adh) * y_visual + w_adh * y_adh)
        else:
            y_h = y_visual
        lam = _clip01(lambda_h)
        q_raw = _clip01((1.0 - lam) * u_tilde + lam * y_h)
        phi_eff = 0.5 * float(phi_defect)
        cap_eff = 0.5 * float(phi_cap)
    else:
        y_h = None
        q_raw = u_tilde
        phi_eff = float(phi_defect)
        cap_eff = float(phi_cap)

    d_pen = min(cap_eff, phi_eff * s_i)
    q_eff = _clip01(q_raw - d_pen)

    return EffectiveUtilityResult(
        u_tilde=round(u_tilde, 6),
        y_human=round(y_h, 6) if y_h is not None else None,
        defect_severity_sum=round(s_i, 4),
        defect_penalty=round(d_pen, 6),
        q_raw=round(q_raw, 6),
        effective_q=round(q_eff, 6),
        y_human_adherence=round(y_adh, 6) if y_adh is not None else None,
        explanation={
            "cal_kind": (cal_model or {}).get("kind", "identity"),
            "lambda_h_applied": float(lambda_h) if human_rating is not None else 0.0,
            "adherence_blend": float(adherence_blend) if (human_rating is not None and y_adh is not None) else 0.0,
            "phi_eff": phi_eff,
            "cap_eff": cap_eff,
        },
    )


def compute_critic_eval_loss(
    records: Sequence[dict[str, Any]],
    cal_model: dict[str, Any] | None = None,
) -> AlignmentMetrics:
    """Eq 2 Alignment Metrics: MSE (L_eval on pre-fusion U_tilde vs y_H), grouped CV MSE, Spearman, Kendall, post-fusion MAE."""
    rated = [
        r for r in records
        if r.get("human_rating") is not None and r.get("valid_rubric", True)
    ]
    n = len(rated)
    if n == 0:
        return AlignmentMetrics(
            n_rated=0,
            eval_loss_mse=None,
            cv_mse_oof=None,
            spearman_rho=None,
            kendall_tau=None,
            post_fusion_mae=None,
        )

    u_raw = np.array([float(r.get("vlm_utility", 0.0)) for r in rated], dtype=float)
    u_tilde = np.array([apply_vlm_calibrator(u, cal_model) for u in u_raw], dtype=float)
    y_h = np.array([(max(1, min(10, int(r["human_rating"]))) - 1.0) / 9.0 for r in rated], dtype=float)
    q_fused = np.array([float(r.get("effective_q", u_tilde[i])) for i, r in enumerate(rated)], dtype=float)

    mse = float(np.mean((u_tilde - y_h) ** 2))
    post_mae = float(np.mean(np.abs(q_fused - y_h)))

    # Grouped-by-lineage OOF CV MSE for g_cal
    lineages = [str(r.get("lineage_id") or f"row_{i}") for i, r in enumerate(rated)]
    uniq_lin = sorted(set(lineages))
    cv_mse_oof: float | None = None
    if len(uniq_lin) >= 2:
        k_folds = min(5, len(uniq_lin))
        lin_to_fold = {lin: idx % k_folds for idx, lin in enumerate(uniq_lin)}
        sq_errs: list[float] = []
        for f in range(k_folds):
            tr_idx = [i for i, lin in enumerate(lineages) if lin_to_fold[lin] != f]
            va_idx = [i for i, lin in enumerate(lineages) if lin_to_fold[lin] == f]
            if not tr_idx or not va_idx:
                continue
            fold_cal = fit_vlm_calibrator(u_raw[tr_idx], y_h[tr_idx])
            for vi in va_idx:
                pred = apply_vlm_calibrator(u_raw[vi], fold_cal)
                sq_errs.append((pred - y_h[vi]) ** 2)
        if sq_errs:
            cv_mse_oof = round(float(np.mean(sq_errs)), 6)

    rho: float | None = None
    tau_b: float | None = None
    if n >= 3 and np.std(u_tilde) > 1e-12 and np.std(y_h) > 1e-12:
        sr = spearmanr(u_tilde, y_h)
        kt = kendalltau(u_tilde, y_h)
        if sr.statistic is not None and math.isfinite(float(sr.statistic)):
            rho = round(float(sr.statistic), 4)
        if kt.statistic is not None and math.isfinite(float(kt.statistic)):
            tau_b = round(float(kt.statistic), 4)

    return AlignmentMetrics(
        n_rated=n,
        eval_loss_mse=round(mse, 6),
        cv_mse_oof=cv_mse_oof,
        spearman_rho=rho,
        kendall_tau=tau_b,
        post_fusion_mae=round(post_mae, 6),
    )


# ---------------------------------------------------------------------------
# Eq 3. Constrained QP Rubric Estimator (SLSQP) & Cost-Weighted Youden J_w
# ---------------------------------------------------------------------------

def _solve_slsqp_qp(
    r_tilde: np.ndarray,
    y_h: np.ndarray,
    a0: np.ndarray,
    nu_eff: float,
    lambda_cal: float,
) -> tuple[np.ndarray, float, float]:
    """Solve exact D-dim constrained QP over a in Delta^D (a_m >= 0.02), b0 in [-0.5,0.5], b1 in [0.25,2.5]."""
    dim = int(len(a0))

    def obj(x: np.ndarray) -> float:
        a = x[:dim]
        b0 = x[dim]
        b1 = x[dim + 1]
        pred = b0 + b1 * (r_tilde @ a)
        resid = pred - y_h
        return float(
            np.dot(resid, resid)
            + nu_eff * np.dot(a - a0, a - a0)
            + lambda_cal * (b0 ** 2 + (b1 - 1.0) ** 2)
        )

    def grad(x: np.ndarray) -> np.ndarray:
        a = x[:dim]
        b0 = x[dim]
        b1 = x[dim + 1]
        ra = r_tilde @ a
        resid = b0 + b1 * ra - y_h
        g_a = 2.0 * b1 * (r_tilde.T @ resid) + 2.0 * nu_eff * (a - a0)
        g_b0 = 2.0 * float(np.sum(resid)) + 2.0 * lambda_cal * b0
        g_b1 = 2.0 * float(np.dot(resid, ra)) + 2.0 * lambda_cal * (b1 - 1.0)
        return np.concatenate([g_a, [g_b0, g_b1]])

    x0 = np.concatenate([a0, [0.0, 1.0]])
    bounds = [(0.02, 0.80)] * dim + [(-0.5, 0.5), (0.25, 2.5)]
    eq_jac = np.array([1.0] * dim + [0.0, 0.0], dtype=float)
    cons = [{"type": "eq", "fun": lambda x: float(np.sum(x[:dim]) - 1.0), "jac": lambda _: eq_jac}]

    res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 200})
    a_hat = _project_simplex_bounded(res.x[:dim], 0.02, 0.80)
    b0 = float(np.clip(res.x[dim], -0.5, 0.5))
    b1 = float(np.clip(res.x[dim + 1], 0.25, 2.5))
    return a_hat, b0, b1


def _compute_youden_threshold(
    scores: np.ndarray,
    h_ratings: np.ndarray,
    w_sens: float = 0.60,
    w_spec: float = 0.40,
    default_tau: float = 0.85,
) -> tuple[float, float | None, int, int]:
    """Cost-weighted Youden J_w separating Stop-Winners (h>=9) from Non-Stop (h<=7), excluding h==8."""
    pos_mask = h_ratings >= 9
    neg_mask = h_ratings <= 7
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        return default_tau, None, n_pos, n_neg

    use_mask = pos_mask | neg_mask
    s_use = scores[use_mask]
    y_bin = (h_ratings[use_mask] >= 9).astype(int)

    uniq = np.sort(np.unique(s_use))
    if len(uniq) == 1:
        candidates = [float(uniq[0])]
    else:
        candidates = [float(0.5 * (uniq[i] + uniq[i + 1])) for i in range(len(uniq) - 1)]
        candidates.extend([float(uniq[0]) - 1e-4, float(uniq[-1]) + 1e-4])

    best_j = -1e9
    best_tau = default_tau
    for tau in candidates:
        pred_pos = s_use >= tau
        tpr = float(np.sum(pred_pos & (y_bin == 1))) / n_pos
        fpr = float(np.sum(pred_pos & (y_bin == 0))) / n_neg
        j_w = w_sens * tpr - w_spec * fpr
        if j_w > best_j + 1e-12 or (abs(j_w - best_j) <= 1e-12 and abs(tau - default_tau) < abs(best_tau - default_tau)):
            best_j = j_w
            best_tau = tau

    tau_clipped = float(np.clip(best_tau, 0.75, 0.95))
    return round(tau_clipped, 4), round(best_j, 4), n_pos, n_neg


def recommend_calibrated_hyperparams(
    records: Sequence[dict[str, Any]],
    a0: Sequence[float] | dict[str, float] | None = None,
    nu: float = 5.0,
    lambda_cal: float = 0.25,
    taus: dict[str, float] | Sequence[float] | None = None,
    gamma: float = 1.5,
    beta_veto: float = 20.0,
    default_tau_stop: float = 0.85,
    w_sens: float = 0.60,
    w_spec: float = 0.40,
    calib_min_full: int = 20,
    calib_min_preview: int = 8,
    calib_min_lineages: int = 4,
    calib_ci_max: float = 0.12,
    bootstrap_resamples: int = 200,
    rng_seed: int = 42,
) -> CalibrationResult:
    """Eq 3: Constrained SLSQP rubric weights + Youden J_w + grouped CV & 90% lineage bootstrap CI.

    Supports both 7-axis (v2.1) and legacy 5-axis (v2.0) rubrics, protects calibration from
    unsplit `off-prompt-good` contradictions, and fits dual diagnostic Aesthetic/Adherence weights
    when `human_adherence` (0/1/2) is present.
    """
    has_any_7 = False
    for rec in records:
        parsed = _extract_rubric_with_mode(rec.get("rubric"))
        if parsed is not None and parsed[2] == "v2_7axis":
            has_any_7 = True
            break

    explicit_7_a0 = (
        (isinstance(a0, dict) and ("subj" in a0 or "appeal" in a0))
        or (isinstance(a0, (list, tuple, np.ndarray)) and len(a0) == 7)
    )
    target_axes: tuple[str, ...] = AXES if (has_any_7 or explicit_7_a0) else LEGACY_AXES_5
    a0_vec = np.array(_normalize_weights(a0, target_axes), dtype=float)
    a0_dict = {ax: round(float(a0_vec[i]), 4) for i, ax in enumerate(target_axes)}

    valid_rows: list[tuple[np.ndarray, float, float, int, str, float]] = []
    dual_adh_rows: list[tuple[np.ndarray, float]] = []
    aes_rows: list[tuple[np.ndarray, float]] = []
    excluded_opg = 0

    for idx, rec in enumerate(records):
        h = rec.get("human_rating")
        if h is None:
            continue
        rm = _extract_rubric_map(rec.get("rubric"))
        if rm is None:
            continue
        r_vec = [rm[ax] for ax in target_axes]
        util = compute_soft_veto_utility(
            {ax: rm[ax] for ax in target_axes},
            a0_vec,
            taus=taus,
            gamma=gamma,
            beta_veto=beta_veto,
        )
        if not util.valid_rubric:
            continue

        h_int = max(1, min(10, int(h)))
        y_visual = (h_int - 1.0) / 9.0
        h_adh = rec.get("human_adherence")
        tags = set(rec.get("tags") or [])

        # Aesthetic diagnostic rows ALWAYS include visual ratings (including off-prompt-good!)
        aes_keys = AESTHETIC_AXES if target_axes == AXES else ("tech", "style")
        aes_rows.append((np.array([rm[k] for k in aes_keys], dtype=float), y_visual))

        if h_adh is not None:
            y_adh = max(0, min(2, int(h_adh))) / 2.0
            y_h = _clip01(0.65 * y_visual + 0.35 * y_adh)
            adh_keys = ADHERENCE_AXES if target_axes == AXES else ("comp", "pose", "act")
            dual_adh_rows.append((np.array([rm[k] for k in adh_keys], dtype=float), y_adh))
        elif "off-prompt-good" in tags:
            # Avoid contradicting prompt-adherence axes with aesthetic-only off-prompt praise
            excluded_opg += 1
            continue
        else:
            y_h = y_visual

        r_arr = np.array(r_vec, dtype=float)
        r_tilde = util.veto_multiplier * r_arr
        lin = str(rec.get("lineage_id") or f"lin_{idx}")
        valid_rows.append((r_tilde, util.veto_multiplier, util.u_vlm, h_int, lin, y_h))

    n_h = len(valid_rows)
    h_arr = np.array([row[3] for row in valid_rows], dtype=int) if n_h else np.array([], dtype=int)
    n_pos = int(np.sum(h_arr >= 9)) if n_h else 0
    n_neg = int(np.sum(h_arr <= 7)) if n_h else 0
    lineages = [row[4] for row in valid_rows]
    uniq_lineages = sorted(set(lineages))
    n_lin = len(uniq_lineages)

    if n_h < calib_min_preview:
        return CalibrationResult(
            status="insufficient_data",
            a_hat=a0_dict,
            b0=0.0,
            b1=1.0,
            tau_stop_hat=default_tau_stop,
            youden_j_w=None,
            cv_mse_hat=None,
            cv_mse_default=None,
            ci_max_halfwidth=None,
            ci_bounds={},
            cal_model={"kind": "identity", "n": n_h},
            n_human=n_h,
            n_pos=n_pos,
            n_neg=n_neg,
            n_lineages=n_lin,
            explanation={
                "reason": f"Need at least {calib_min_preview} rated frames (currently {n_h}).",
                "target_axes": list(target_axes),
                "excluded_off_prompt_good_count": excluded_opg,
                "n_dual_rated": len(dual_adh_rows),
            },
        )

    r_tilde_mat = np.vstack([row[0] for row in valid_rows])
    u_vlm_default = np.array([row[2] for row in valid_rows], dtype=float)
    y_h_arr = np.array([row[5] for row in valid_rows], dtype=float)

    cal_model = fit_vlm_calibrator(u_vlm_default, y_h_arr, lambda_cal=lambda_cal)

    if n_pos == 0 or n_neg == 0:
        return CalibrationResult(
            status="single_class",
            a_hat=a0_dict,
            b0=0.0,
            b1=1.0,
            tau_stop_hat=default_tau_stop,
            youden_j_w=None,
            cv_mse_hat=None,
            cv_mse_default=None,
            ci_max_halfwidth=None,
            ci_bounds={},
            cal_model=cal_model,
            n_human=n_h,
            n_pos=n_pos,
            n_neg=n_neg,
            n_lineages=n_lin,
            explanation={
                "reason": "Need both stop-grade winners (h>=9) and non-winners (h<=7).",
                "target_axes": list(target_axes),
                "excluded_off_prompt_good_count": excluded_opg,
                "n_dual_rated": len(dual_adh_rows),
            },
        )

    feat_var = float(np.mean(np.var(r_tilde_mat, axis=0)))
    nu_eff = float(nu) * max(1e-3, feat_var)
    is_preview_size = n_h < calib_min_full
    solve_nu = (2.0 * nu_eff) if is_preview_size else nu_eff

    a_hat_vec, b0, b1 = _solve_slsqp_qp(r_tilde_mat, y_h_arr, a0_vec, solve_nu, lambda_cal)
    u_hat_raw = np.clip(r_tilde_mat @ a_hat_vec, 0.0, 1.0)
    cal_model_hat = fit_vlm_calibrator(u_hat_raw, y_h_arr, lambda_cal=lambda_cal)
    u_hat_cal = np.array([apply_vlm_calibrator(u, cal_model_hat) for u in u_hat_raw], dtype=float)

    tau_hat, youden_j, _, _ = _compute_youden_threshold(
        u_hat_cal, h_arr, w_sens=w_sens, w_spec=w_spec, default_tau=default_tau_stop
    )

    # Grouped-by-lineage CV MSE (hat vs factory default)
    cv_mse_hat: float | None = None
    cv_mse_default: float | None = None
    if n_lin >= 2:
        k_folds = min(5, n_lin)
        lin_to_fold = {lin: i % k_folds for i, lin in enumerate(uniq_lineages)}
        err_hat: list[float] = []
        err_def: list[float] = []
        for f in range(k_folds):
            tr = [i for i, lin in enumerate(lineages) if lin_to_fold[lin] != f]
            va = [i for i, lin in enumerate(lineages) if lin_to_fold[lin] == f]
            if not tr or not va:
                continue
            r_tr, y_tr = r_tilde_mat[tr], y_h_arr[tr]
            fv = float(np.mean(np.var(r_tr, axis=0)))
            f_nu = float(nu) * max(1e-3, fv) * (2.0 if is_preview_size else 1.0)
            a_f, b0_f, b1_f = _solve_slsqp_qp(r_tr, y_tr, a0_vec, f_nu, lambda_cal)
            cal_def_f = fit_vlm_calibrator(u_vlm_default[tr], y_tr, lambda_cal=lambda_cal)
            for vi in va:
                p_hat = _clip01(b0_f + b1_f * float(r_tilde_mat[vi] @ a_f))
                p_def = apply_vlm_calibrator(u_vlm_default[vi], cal_def_f)
                err_hat.append((p_hat - y_h_arr[vi]) ** 2)
                err_def.append((p_def - y_h_arr[vi]) ** 2)
        if err_hat and err_def:
            cv_mse_hat = round(float(np.mean(err_hat)), 6)
            cv_mse_default = round(float(np.mean(err_def)), 6)

    # Lineage-clustered 90% bootstrap CI
    rng = np.random.default_rng(rng_seed)
    lin_indices: dict[str, list[int]] = {}
    for i, lin in enumerate(lineages):
        lin_indices.setdefault(lin, []).append(i)

    boot_samples: list[np.ndarray] = []
    if n_lin >= 2:
        for _ in range(bootstrap_resamples):
            picked_lins = rng.choice(uniq_lineages, size=n_lin, replace=True)
            idx_sample: list[int] = []
            for pl in picked_lins:
                idx_sample.extend(lin_indices[str(pl)])
            r_b = r_tilde_mat[idx_sample]
            y_b = y_h_arr[idx_sample]
            a_b, _, _ = _solve_slsqp_qp(r_b, y_b, a0_vec, solve_nu, lambda_cal)
            boot_samples.append(a_b)

    ci_bounds: dict[str, list[float]] = {}
    ci_max_hw: float | None = None
    if boot_samples:
        boot_mat = np.vstack(boot_samples)
        lo = np.percentile(boot_mat, 5.0, axis=0)
        hi = np.percentile(boot_mat, 95.0, axis=0)
        hws = 0.5 * (hi - lo)
        ci_max_hw = round(float(np.max(hws)), 4)
        for i, ax in enumerate(target_axes):
            ci_bounds[ax] = [round(float(lo[i]), 4), round(float(hi[i]), 4)]

    # Diagnostic split sub-calibrations (Aesthetic vs Prompt Fit)
    a_hat_aesthetic: dict[str, float] | None = None
    a_hat_adherence: dict[str, float] | None = None
    if len(aes_rows) >= calib_min_preview:
        aes_keys = AESTHETIC_AXES if target_axes == AXES else ("tech", "style")
        aes_mat = np.vstack([x[0] for x in aes_rows])
        aes_y = np.array([x[1] for x in aes_rows], dtype=float)
        aes_prior = np.ones(len(aes_keys), dtype=float) / float(len(aes_keys))
        aes_nu = float(nu) * max(1e-3, float(np.mean(np.var(aes_mat, axis=0))))
        aes_w, _, _ = _solve_slsqp_qp(aes_mat, aes_y, aes_prior, aes_nu, lambda_cal)
        a_hat_aesthetic = {k: round(float(aes_w[i]), 4) for i, k in enumerate(aes_keys)}
    if len(dual_adh_rows) >= calib_min_preview:
        adh_keys = ADHERENCE_AXES if target_axes == AXES else ("comp", "pose", "act")
        adh_mat = np.vstack([x[0] for x in dual_adh_rows])
        adh_y = np.array([x[1] for x in dual_adh_rows], dtype=float)
        adh_prior = np.ones(len(adh_keys), dtype=float) / float(len(adh_keys))
        adh_nu = float(nu) * max(1e-3, float(np.mean(np.var(adh_mat, axis=0))))
        adh_w, _, _ = _solve_slsqp_qp(adh_mat, adh_y, adh_prior, adh_nu, lambda_cal)
        a_hat_adherence = {k: round(float(adh_w[i]), 4) for i, k in enumerate(adh_keys)}

    # Readiness gates
    gate_failures: list[str] = []
    if is_preview_size:
        status = "low_confidence_preview" if (n_pos >= 2 and n_neg >= 2) else "insufficient_data"
        gate_failures.append(f"n_human={n_h} < {calib_min_full}")
    else:
        if n_lin < calib_min_lineages:
            gate_failures.append(f"n_lineages={n_lin} < {calib_min_lineages}")
        if n_pos < 5:
            gate_failures.append(f"n_pos={n_pos} < 5")
        if n_neg < 5:
            gate_failures.append(f"n_neg={n_neg} < 5")
        if cv_mse_hat is None or cv_mse_default is None or cv_mse_hat >= cv_mse_default:
            gate_failures.append(f"cv_mse_hat={cv_mse_hat} not < cv_mse_default={cv_mse_default}")
        if ci_max_hw is None or ci_max_hw > calib_ci_max:
            gate_failures.append(f"ci_max_halfwidth={ci_max_hw} > {calib_ci_max}")
        status = "ready" if not gate_failures else "preview_gated"

    a_hat_dict = {ax: round(float(a_hat_vec[i]), 4) for i, ax in enumerate(target_axes)}
    return CalibrationResult(
        status=status,
        a_hat=a_hat_dict,
        b0=round(b0, 4),
        b1=round(b1, 4),
        tau_stop_hat=tau_hat,
        youden_j_w=youden_j,
        cv_mse_hat=cv_mse_hat,
        cv_mse_default=cv_mse_default,
        ci_max_halfwidth=ci_max_hw,
        ci_bounds=ci_bounds,
        cal_model=cal_model_hat,
        n_human=n_h,
        n_pos=n_pos,
        n_neg=n_neg,
        n_lineages=n_lin,
        explanation={
            "nu_eff": round(solve_nu, 6),
            "gate_failures": gate_failures,
            "excluded_borderline_h8_count": int(np.sum(h_arr == 8)),
            "excluded_off_prompt_good_count": excluded_opg,
            "n_dual_rated": len(dual_adh_rows),
            "target_axes": list(target_axes),
            "a_hat_aesthetic": a_hat_aesthetic,
            "a_hat_adherence": a_hat_adherence,
        },
    )


# ---------------------------------------------------------------------------
# Eq 4. Lexicographic Anchor, Hysteresis Seed Policy, & Trust-Region LR
# ---------------------------------------------------------------------------

def _iter_q(it: dict[str, Any]) -> float:
    if it.get("human_rating") is not None:
        return float(it.get("effective_q", 0.0))
    return float(it.get("exec_effective_q", it.get("effective_q", 0.0)))


def _passes_geometry_gate(
    it: dict[str, Any],
    tau_lock_comp: float = 0.68,
    tau_lock_pose: float = 0.70,
) -> bool:
    tags = set(it.get("tags") or [])
    h = it.get("human_rating")
    if "keep-seed-refine" in tags or (h is not None and 7 <= int(h) <= 10):
        return True
    rm = _extract_rubric_map(it.get("rubric"))
    if rm is None:
        return False
    return rm["comp"] >= tau_lock_comp and rm["pose"] >= tau_lock_pose


def _compute_state_delta(anchor: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    anc_loras = anchor.get("loras") or {}
    cur_loras = current.get("loras") or {}
    all_keys = sorted(set(anc_loras.keys()) | set(cur_loras.keys()))
    lora_deltas: dict[str, float] = {}
    for k in all_keys:
        dv = round(float(cur_loras.get(k, 0.0)) - float(anc_loras.get(k, 0.0)), 4)
        if abs(dv) > 1e-6:
            lora_deltas[k] = dv
    anc_sec = anchor.get("sections") or {}
    cur_sec = current.get("sections") or {}
    edited_sections = sorted(
        k for k in (set(anc_sec.keys()) | set(cur_sec.keys()))
        if str(anc_sec.get(k, "")).strip() != str(cur_sec.get(k, "")).strip()
    )
    return {
        "delta_q": round(_iter_q(current) - _iter_q(anchor), 5),
        "lora_deltas": lora_deltas,
        "edited_sections": edited_sections,
        "steps_delta": int(current.get("steps", 8)) - int(anchor.get("steps", 8)),
        "sampler_changed": current.get("sampler") != anchor.get("sampler"),
        "scheduler_changed": current.get("scheduler") != anchor.get("scheduler"),
    }


def compute_inner_lr(
    q_best: float,
    k_fail: int = 0,
    tau_lock_pose: float = 0.70,
    eta_max: float = 0.45,
    z_min: float = 0.15,
    power: float = 0.85,
    gamma_tr: float = 0.65,
) -> float:
    denom = max(1e-6, 1.0 - float(tau_lock_pose))
    z = min(1.0, max(float(z_min), (1.0 - _clip01(q_best)) / denom))
    return round(float(eta_max) * (z ** float(power)) * (float(gamma_tr) ** max(0, int(k_fail))), 6)


def decide_seed_and_step_policy(
    lineage: Sequence[dict[str, Any]],
    state_x: dict[str, Any] | None = None,
    sigma_u: float = 0.025,
    max_waves: int = 6,
    tau_stop: float = 0.85,
    tau_lock_comp: float = 0.68,
    tau_lock_pose: float = 0.70,
    delta_hyst: float = 0.04,
    rollback_min_margin: float = 0.03,
    max_rollbacks: int = 2,
    patience_iters: int = 3,
    eta_max: float = 0.45,
    z_min: float = 0.15,
    power: float = 0.85,
    gamma_tr: float = 0.65,
    cal_model: dict[str, Any] | None = None,
) -> SeedPolicyDecision:
    """Eq 4: Lexicographic best-so-far anchor, strict 7-tier trigger precedence, hysteresis, noise-scaled rollback."""
    if not lineage:
        return SeedPolicyDecision(
            action="reroll_geometry_fail",
            seed_locked=False,
            lock_reason="initial",
            anchor_iter_id=None,
            parent_iter_id=None,
            rolled_back_from=None,
            target_seed=None,
            inner_lr=eta_max,
            rejected_delta=None,
            weakest_axis="pose",
            explanation={"reason": "empty_lineage_initial_plan"},
        )

    ordered = sorted(lineage, key=lambda x: (int(x.get("iter_index", 1)), int(x.get("id", 0))))
    cur = ordered[-1]
    cur_idx = int(cur.get("iter_index", len(ordered)))
    cur_id = cur.get("id")
    cur_tags = set(cur.get("tags") or [])
    cur_h = cur.get("human_rating")
    cur_rm = _extract_rubric_map(cur.get("rubric")) or {ax: 0.0 for ax in AXES}
    cur_parsed = _extract_rubric_with_mode(cur.get("rubric"))
    cur_axes = cur_parsed[1] if cur_parsed is not None else AXES
    weakest_axis = min(cur_axes, key=lambda ax: cur_rm[ax])

    # Lexicographic anchor t* over ALL frames <= t (gate-passing first, then Q, then latest iter_index, highest id)
    passing = [it for it in ordered if _passes_geometry_gate(it, tau_lock_comp, tau_lock_pose)]
    pool_anchor = passing if passing else ordered
    anchor = max(
        pool_anchor,
        key=lambda it: (_iter_q(it), int(it.get("iter_index", 1)), int(it.get("id", 0))),
    )
    anchor_id = anchor.get("id")
    anchor_q = _iter_q(anchor)
    cur_q = _iter_q(cur)

    # Prior anchor (excluding current) to evaluate rollback & improvement cleanly
    prev_items = ordered[:-1]
    if prev_items:
        prev_passing = [it for it in prev_items if _passes_geometry_gate(it, tau_lock_comp, tau_lock_pose)]
        prev_anchor = max(
            prev_passing if prev_passing else prev_items,
            key=lambda it: (_iter_q(it), int(it.get("iter_index", 1)), int(it.get("id", 0))),
        )
    else:
        prev_anchor = None

    rollbacks = [it for it in ordered if it.get("rolled_back_from") is not None]
    rollback_count = len(rollbacks)
    last_rb_iter = max((int(it.get("iter_index", 0)) for it in rollbacks), default=-99)

    # Consecutive non-improving steps relative to running best
    running_best = -1.0
    consec_no_imp = 0
    for it in ordered:
        q_i = _iter_q(it)
        if running_best < 0.0 or q_i > running_best + 0.5 * float(sigma_u):
            running_best = max(running_best, q_i)
            consec_no_imp = 0
        else:
            consec_no_imp += 1

    # Consecutive locked steps with r_tech < 0.55
    consec_low_tech = 0
    for it in reversed(ordered):
        rm_i = _extract_rubric_map(it.get("rubric")) or {ax: 1.0 for ax in AXES}
        if bool(it.get("seed_locked")) and rm_i["tech"] < 0.55:
            consec_low_tech += 1
        else:
            break

    was_locked = bool(cur.get("seed_locked"))
    u_tilde_cur = apply_vlm_calibrator(float(cur.get("vlm_utility", 0.0)), cal_model)

    inner_lr = compute_inner_lr(
        q_best=anchor_q,
        k_fail=rollback_count,
        tau_lock_pose=tau_lock_pose,
        eta_max=eta_max,
        z_min=z_min,
        power=power,
        gamma_tr=gamma_tr,
    )

    # 1. stop_winner (unless explicit keep-seed-refine override)
    if bool(cur.get("valid_rubric", True)) and u_tilde_cur >= tau_stop and "keep-seed-refine" not in cur_tags:
        if cur_h is None or int(cur_h) >= 9:
            return SeedPolicyDecision(
                action="stop_winner",
                seed_locked=True,
                lock_reason="stop_winner",
                anchor_iter_id=anchor_id,
                parent_iter_id=cur_id,
                rolled_back_from=None,
                target_seed=int(cur.get("seed", 0)),
                inner_lr=inner_lr,
                rejected_delta=None,
                weakest_axis=weakest_axis,
                explanation={"u_tilde": round(u_tilde_cur, 4), "tau_stop": tau_stop},
            )

    # 2. stop_budget_or_patience (skip if human just requested keep-seed-refine on this frame)
    if "keep-seed-refine" not in cur_tags and (cur_idx >= max_waves or consec_no_imp >= patience_iters):
        return SeedPolicyDecision(
            action="stop_budget_or_patience",
            seed_locked=bool(anchor.get("seed_locked", False)),
            lock_reason="budget_or_patience",
            anchor_iter_id=anchor_id,
            parent_iter_id=anchor_id,
            rolled_back_from=None,
            target_seed=int(anchor.get("seed", 0)),
            inner_lr=inner_lr,
            rejected_delta=None,
            weakest_axis=weakest_axis,
            explanation={"iter_index": cur_idx, "max_waves": max_waves, "consec_no_imp": consec_no_imp},
        )

    # 3. lock_human_override
    if "keep-seed-refine" in cur_tags:
        return SeedPolicyDecision(
            action="lock_human_override",
            seed_locked=True,
            lock_reason="explicit_override",
            anchor_iter_id=cur_id,
            parent_iter_id=cur_id,
            rolled_back_from=None,
            target_seed=int(cur.get("seed", 0)),
            inner_lr=inner_lr,
            rejected_delta=None,
            weakest_axis=weakest_axis,
            explanation={"trigger": "keep-seed-refine tag"},
        )
    if cur_h is not None and 7 <= int(cur_h) <= 10:
        return SeedPolicyDecision(
            action="lock_human_override",
            seed_locked=True,
            lock_reason="human_preference_band",
            anchor_iter_id=cur_id,
            parent_iter_id=cur_id,
            rolled_back_from=None,
            target_seed=int(cur.get("seed", 0)),
            inner_lr=inner_lr,
            rejected_delta=None,
            weakest_axis=weakest_axis,
            explanation={"human_rating": int(cur_h)},
        )

    # 4. reroll_human_reject
    if cur_h is not None and int(cur_h) <= 4:
        return SeedPolicyDecision(
            action="reroll_human_reject",
            seed_locked=False,
            lock_reason="human_reject",
            anchor_iter_id=anchor_id,
            parent_iter_id=cur_id,
            rolled_back_from=None,
            target_seed=None,
            inner_lr=eta_max,
            rejected_delta=None,
            weakest_axis=weakest_axis,
            explanation={"human_rating": int(cur_h)},
        )

    # 5. reroll_geometry_fail (with hysteresis & persistent hands/tech unlock)
    geom_fail = False
    geom_reason = ""
    if not was_locked:
        if cur_rm["comp"] < tau_lock_comp or cur_rm["pose"] < tau_lock_pose:
            geom_fail = True
            geom_reason = f"unlocked_geom_below_floor (comp={cur_rm['comp']:.2f}, pose={cur_rm['pose']:.2f})"
    else:
        if cur_rm["comp"] < (tau_lock_comp - delta_hyst) or cur_rm["pose"] < (tau_lock_pose - delta_hyst):
            geom_fail = True
            geom_reason = f"locked_hysteresis_breach (comp={cur_rm['comp']:.2f}, pose={cur_rm['pose']:.2f})"
        elif consec_low_tech >= 2:
            geom_fail = True
            geom_reason = f"persistent_low_tech ({consec_low_tech} locked steps < 0.55)"

    # Only reroll if no strong passing anchor exists to roll back to (or current itself breached lock persistently)
    if geom_fail and (not passing or consec_low_tech >= 2 or not was_locked):
        return SeedPolicyDecision(
            action="reroll_geometry_fail",
            seed_locked=False,
            lock_reason="geometry_fail",
            anchor_iter_id=anchor_id,
            parent_iter_id=cur_id,
            rolled_back_from=None,
            target_seed=None,
            inner_lr=eta_max,
            rejected_delta=None,
            weakest_axis=weakest_axis,
            explanation={"reason": geom_reason},
        )

    # 6. rollback_and_lock (compare against prior anchor when regression exceeds noise margin)
    delta_rb = max(float(rollback_min_margin), 2.0 * float(sigma_u))
    if (
        prev_anchor is not None
        and cur_q < _iter_q(prev_anchor) - delta_rb
        and rollback_count < max_rollbacks
        and (cur_idx - last_rb_iter) >= 1
    ):
        rej = _compute_state_delta(prev_anchor, cur)
        next_lr = compute_inner_lr(
            q_best=_iter_q(prev_anchor),
            k_fail=rollback_count + 1,
            tau_lock_pose=tau_lock_pose,
            eta_max=eta_max,
            z_min=z_min,
            power=power,
            gamma_tr=gamma_tr,
        )
        return SeedPolicyDecision(
            action="rollback_and_lock",
            seed_locked=True,
            lock_reason="rollback_to_anchor",
            anchor_iter_id=prev_anchor.get("id"),
            parent_iter_id=prev_anchor.get("id"),
            rolled_back_from=cur_id,
            target_seed=int(prev_anchor.get("seed", 0)),
            inner_lr=next_lr,
            rejected_delta=rej,
            weakest_axis=weakest_axis,
            needs_incumbent_rescore=True,
            explanation={
                "delta_rb": round(delta_rb, 4),
                "cur_q": round(cur_q, 4),
                "prev_anchor_q": round(_iter_q(prev_anchor), 4),
                "rollback_count_next": rollback_count + 1,
            },
        )

    # 7. lock_hill_climb (default locked refinement from anchor t*)
    return SeedPolicyDecision(
        action="lock_hill_climb",
        seed_locked=True,
        lock_reason="geometry_pass",
        anchor_iter_id=anchor_id,
        parent_iter_id=anchor_id,
        rolled_back_from=None,
        target_seed=int(anchor.get("seed", 0)),
        inner_lr=inner_lr,
        rejected_delta=None,
        weakest_axis=weakest_axis,
        explanation={"anchor_q": round(anchor_q, 4), "cur_q": round(cur_q, 4)},
    )


# ---------------------------------------------------------------------------
# Eq 5. Hybrid BM25 + Vector RRF Retrieval, Version Decay, MMR, & Fix Pairs
# ---------------------------------------------------------------------------

def _decode_vec(blob: bytes | np.ndarray | Sequence[float] | None, dim: int = 0) -> np.ndarray | None:
    if blob is None:
        return None
    if isinstance(blob, np.ndarray):
        arr = blob.astype(np.float32)
    elif isinstance(blob, (bytes, bytearray, memoryview)):
        if len(blob) == 0:
            return None
        arr = np.frombuffer(blob, dtype=np.float32)
    else:
        arr = np.asarray(blob, dtype=np.float32)
    if dim and arr.size != dim:
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not math.isfinite(norm):
        return None
    return arr / norm


def _compute_version_mismatch(
    target_ckpt: str,
    target_loras: set[str],
    doc_ckpt: str,
    doc_loras: set[str],
) -> int:
    if target_ckpt and doc_ckpt and target_ckpt != doc_ckpt:
        return 2
    if not target_loras or not doc_loras:
        return 0
    inter = len(target_loras & doc_loras)
    denom = max(1, len(target_loras | doc_loras))
    return 0 if (inter / denom) >= 0.5 else 1


def _count_changed_params(d_bad: dict[str, Any], d_good: dict[str, Any]) -> int:
    changed = 0
    lb = d_bad.get("loras") or {}
    lg = d_good.get("loras") or {}
    for k in set(lb.keys()) | set(lg.keys()):
        if abs(float(lb.get(k, 0.0)) - float(lg.get(k, 0.0))) > 1e-4:
            changed += 1
    sb = d_bad.get("sections") or {}
    sg = d_good.get("sections") or {}
    for k in set(sb.keys()) | set(sg.keys()):
        if str(sb.get(k, "")).strip() != str(sg.get(k, "")).strip():
            changed += 1
    if int(d_bad.get("steps", 8)) != int(d_good.get("steps", 8)):
        changed += 1
    if d_bad.get("scheduler") != d_good.get("scheduler"):
        changed += 1
    return changed


def retrieve_exemplars_and_fixes(
    query_lex_ranks: dict[int, int],
    query_vec: np.ndarray | Sequence[float] | None,
    pool: Sequence[dict[str, Any]],
    target_checkpoint: str = "",
    target_loras: Sequence[str] | None = None,
    embedding_model: str = "",
    w_lex: float = 0.45,
    w_sem: float = 0.55,
    k_rrf: float = 60.0,
    beta1: float = 1.0,
    beta2: float = 1.5,
    eta_ver: float = 0.25,
    mmr_mu: float = 0.70,
    q_pos: float = 0.82,
    q_explore: float = 0.68,
    q_anti: float = 0.35,
    fix_pair_min_delta: float = 0.15,
    sigma_u: float = 0.025,
    m_pool: int = 24,
) -> RetrievalBundle:
    """Eq 5: Normalized Hybrid BM25 + Nomic Vector RRF, version decay, MMR (2 exploit + 1 explore), fix pair, anti-pattern."""
    if not pool:
        return RetrievalBundle([], None, None, None, "cold_start_empty", explanation={"pool_size": 0})

    q_vec_norm = _decode_vec(query_vec)
    q_dim = int(q_vec_norm.size) if q_vec_norm is not None else 0

    # Compute vector cosine ranks over compatible embeddings
    doc_vecs: dict[int, np.ndarray] = {}
    vec_scores: list[tuple[float, float, int]] = []
    if q_vec_norm is not None:
        for d in pool:
            did = int(d["id"])
            if embedding_model and d.get("embedding_model") and d.get("embedding_model") != embedding_model:
                continue
            dv = _decode_vec(d.get("embedding_blob"), dim=q_dim)
            if dv is not None:
                doc_vecs[did] = dv
                cos_val = float(np.dot(q_vec_norm, dv))
                vec_scores.append((cos_val, float(d.get("effective_q", 0.0)), did))

    vec_scores.sort(key=lambda t: (-t[0], -t[1], -t[2]))
    vec_ranks: dict[int, int] = {did: rank + 1 for rank, (_, _, did) in enumerate(vec_scores)}

    if not vec_ranks:
        eff_w_lex, eff_w_sem = 1.0, 0.0
    else:
        eff_w_lex, eff_w_sem = float(w_lex), float(w_sem)

    # Raw RRF scores
    raw_rel: dict[int, float] = {}
    for d in pool:
        did = int(d["id"])
        s = 0.0
        if did in query_lex_ranks:
            s += eff_w_lex / (float(k_rrf) + float(query_lex_ranks[did]))
        if did in vec_ranks:
            s += eff_w_sem / (float(k_rrf) + float(vec_ranks[did]))
        raw_rel[did] = s

    vals = list(raw_rel.values())
    s_min, s_max = min(vals), max(vals)
    span_s = max(1e-9, s_max - s_min)

    t_loras = set(target_loras or [])
    scored: list[dict[str, Any]] = []
    for d in pool:
        did = int(d["id"])
        s_norm = 0.1 + 0.9 * ((raw_rel[did] - s_min) / span_s) if s_max > 0 else 0.1
        qd = float(d.get("effective_q", 0.0))
        d_loras = set((d.get("loras") or {}).keys())
        mismatch = _compute_version_mismatch(target_checkpoint, t_loras, str(d.get("checkpoint", "")), d_loras)
        ver_decay = math.exp(-float(eta_ver) * mismatch)
        r_score = (s_norm ** float(beta1)) * (max(0.05, qd) ** float(beta2)) * ver_decay
        tags_sev = compute_defect_severity(d.get("tags"))
        anti_score = s_norm * (1.0 - _clip01(qd)) * (1.0 + 0.1 * tags_sev) * ver_decay
        scored.append({
            "doc": d,
            "id": did,
            "s_norm": s_norm,
            "q": qd,
            "mismatch": mismatch,
            "rank_score": r_score,
            "anti_score": anti_score,
        })

    # Top M_pool pool normalization
    scored.sort(key=lambda x: (-x["rank_score"], -x["q"], -x["id"]))
    top_pool = scored[:m_pool]
    rs_vals = [x["rank_score"] for x in top_pool]
    r_min, r_max = min(rs_vals), max(rs_vals)
    for x in top_pool:
        x["rank_score_norm"] = 1.0 if (r_max - r_min) < 1e-12 else (x["rank_score"] - r_min) / (r_max - r_min)

    def _pair_sim(id_a: int, id_b: int) -> float:
        if id_a in doc_vecs and id_b in doc_vecs:
            return float(np.clip(np.dot(doc_vecs[id_a], doc_vecs[id_b]), 0.0, 1.0))
        # Fallback Jaccard token similarity if embeddings missing
        ta = set(str(id_to_doc[id_a].get("prompt_text", "")).lower().split())
        tb = set(str(id_to_doc[id_b].get("prompt_text", "")).lower().split())
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / float(len(ta | tb))

    id_to_doc = {int(d["id"]): d for d in pool}

    def _is_off_prompt_good(item: dict[str, Any]) -> bool:
        return "off-prompt-good" in (item["doc"].get("tags") or [])

    # 2 Exploit exemplars via greedy MMR (exclude off-prompt-good so Phase A never copies mismatched prompt->action recipes)
    fallback_mode = "normal"
    pos_cands = [x for x in top_pool if x["q"] >= q_pos and not _is_off_prompt_good(x)]
    if len(pos_cands) < 2:
        pos_cands = [x for x in top_pool if x["q"] >= 0.72 and not _is_off_prompt_good(x)]
        if pos_cands:
            fallback_mode = "weak_fallback"
        else:
            fallback_mode = "cold_start_no_positives"

    selected_pos: list[dict[str, Any]] = []
    remaining = list(pos_cands)
    while len(selected_pos) < 2 and remaining:
        best_item = None
        best_mmr = -1e9
        for cand in remaining:
            if not selected_pos:
                mmr = cand["rank_score_norm"]
            else:
                max_sim = max(_pair_sim(cand["id"], s["id"]) for s in selected_pos)
                mmr = float(mmr_mu) * cand["rank_score_norm"] - (1.0 - float(mmr_mu)) * max_sim
            key_cur = (mmr, cand["q"], cand["id"])
            if best_item is None or key_cur > (best_mmr, best_item["q"], best_item["id"]):
                best_mmr = mmr
                best_item = cand
        if best_item is None:
            break
        selected_pos.append(best_item)
        remaining = [r for r in remaining if r["id"] != best_item["id"]]

    # 1 Exploration slot from [q_explore, q_pos) (plus high-Q off-prompt-good aesthetic exemplars) minimizing similarity to selected_pos
    explore_cands = [
        x for x in top_pool
        if (
            (q_explore <= x["q"] < q_pos)
            or (_is_off_prompt_good(x) and x["q"] >= q_explore)
        )
        and x["id"] not in {s["id"] for s in selected_pos}
    ]
    explore_pick: dict[str, Any] | None = None
    if explore_cands:
        if selected_pos:
            explore_cands.sort(
                key=lambda c: (
                    max(_pair_sim(c["id"], s["id"]) for s in selected_pos),
                    -c["rank_score_norm"],
                    -c["id"],
                )
            )
        explore_pick = explore_cands[0]

    # Top-1 Strict Contrastive Fix Pair (identical seed, checkpoint, res, sampler, brief, <=3 changes, dQ >= max(0.15, 4*sigma_u))
    min_dq = max(float(fix_pair_min_delta), 4.0 * float(sigma_u))
    by_group: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for x in scored:
        d = x["doc"]
        grp = (
            int(d.get("seed", -1)),
            str(d.get("checkpoint", "")),
            int(d.get("width", 0)),
            int(d.get("height", 0)),
            str(d.get("sampler", "")),
            str(d.get("brief", "")).strip().lower(),
        )
        by_group.setdefault(grp, []).append(x)

    best_fix: dict[str, Any] | None = None
    best_fix_score = -1e9
    for grp_items in by_group.values():
        if len(grp_items) < 2:
            continue
        for i in range(len(grp_items)):
            for j in range(len(grp_items)):
                if i == j:
                    continue
                a_it, b_it = grp_items[i], grp_items[j]
                dq = b_it["q"] - a_it["q"]
                if dq < min_dq:
                    continue
                n_chg = _count_changed_params(a_it["doc"], b_it["doc"])
                if 1 <= n_chg <= 3:
                    f_score = a_it["s_norm"] * dq
                    if f_score > best_fix_score:
                        best_fix_score = f_score
                        best_fix = {
                            "bad_id": a_it["id"],
                            "good_id": b_it["id"],
                            "delta_q": round(dq, 4),
                            "changed_count": n_chg,
                            "delta": _compute_state_delta(a_it["doc"], b_it["doc"]),
                            "bad_critique": a_it["doc"].get("vlm_critique", ""),
                            "good_loras": b_it["doc"].get("loras") or {},
                        }

    # Top-1 Anti-Pattern (Q <= q_anti)
    anti_cands = [x for x in scored if x["q"] <= q_anti]
    anti_pick: dict[str, Any] | None = None
    if anti_cands:
        anti_cands.sort(key=lambda x: (-x["anti_score"], x["q"], -x["id"]))
        ap = anti_cands[0]
        anti_pick = {
            "id": ap["id"],
            "effective_q": round(ap["q"], 4),
            "anti_score": round(ap["anti_score"], 4),
            "tags": ap["doc"].get("tags") or [],
            "loras": ap["doc"].get("loras") or {},
            "critique": ap["doc"].get("vlm_critique", ""),
            "human_notes": str(ap["doc"].get("human_notes") or "").strip(),
        }

    def _pack_exemplar(x: dict[str, Any], slot: str) -> dict[str, Any]:
        d = x["doc"]
        return {
            "id": x["id"],
            "slot": slot,
            "effective_q": round(x["q"], 4),
            "rank_score": round(x["rank_score"], 4),
            "mismatch": x["mismatch"],
            "brief": d.get("brief", ""),
            "prompt_text": d.get("prompt_text", ""),
            "loras": d.get("loras") or {},
            "width": d.get("width", 1536),
            "height": d.get("height", 1024),
            "steps": d.get("steps", 8),
            "sampler": d.get("sampler", "euler"),
            "scheduler": d.get("scheduler", "simple"),
            "tags": list(d.get("tags") or []),
            "human_notes": str(d.get("human_notes") or "").strip(),
            "fallback": fallback_mode if slot == "exploit" else "explore",
        }

    return RetrievalBundle(
        positive_exemplars=[_pack_exemplar(x, "exploit") for x in selected_pos],
        explore_exemplar=_pack_exemplar(explore_pick, "explore") if explore_pick else None,
        contrastive_fix_pair=best_fix,
        anti_pattern=anti_pick,
        fallback_mode=fallback_mode,
        explanation={
            "used_vectors": bool(vec_ranks),
            "eff_w_lex": eff_w_lex,
            "eff_w_sem": eff_w_sem,
            "pool_evaluated": len(pool),
        },
    )


# ---------------------------------------------------------------------------
# Eq 6. Precision-Weighted LoRA Shrinkage Estimator & Concave Burn Guard
# ---------------------------------------------------------------------------

def _fit_concave_burn_peak(
    weights: np.ndarray,
    q_residuals: np.ndarray,
    w_min: float,
    w_max: float,
    span: float,
    min_n: int = 6,
) -> float | None:
    """Fit Q_res ~ c0 + c1*w + c2*w^2 with c2 <= -1e-4 via scipy.optimize.lsq_linear."""
    if len(weights) < min_n:
        return None
    if float(np.max(weights) - np.min(weights)) < 0.25 * max(0.4, span):
        return None
    X = np.column_stack([np.ones_like(weights), weights, weights ** 2])
    res = lsq_linear(
        X,
        q_residuals,
        bounds=([-np.inf, -np.inf, -np.inf], [np.inf, np.inf, -1e-4]),
    )
    c0, c1, c2 = float(res.x[0]), float(res.x[1]), float(res.x[2])
    if c2 >= -1e-4:
        return None
    w_peak = -c1 / (2.0 * c2)
    # Only engage burn guard if peak lies within observed weight range and high weights actually dropped
    w_lo, w_hi = float(np.min(weights)), float(np.max(weights))
    if not (w_lo <= w_peak <= w_hi):
        return None
    pred_peak = c0 + c1 * w_peak + c2 * (w_peak ** 2)
    pred_hi = c0 + c1 * w_hi + c2 * (w_hi ** 2)
    if pred_peak - pred_hi < 0.04:
        return None
    return round(float(np.clip(w_peak, w_min, w_max)), 4)


def compute_lora_posteriors(
    records: Sequence[dict[str, Any]],
    catalog_specs: dict[str, dict[str, float]],
    kappa: float = 2.5,
    q_base: float = 0.65,
    burn_min_n: int = 6,
) -> dict[str, LoraPosterior]:
    """Eq 6: Precision-weighted shrinkage estimator with 1/sqrt(k_i) attribution, K_conf, K_outer, and burn guard."""
    # Order deterministically by (created_at ASC, id ASC) for k_step_series
    ordered = sorted(records, key=lambda r: (str(r.get("created_at", "")), int(r.get("id", 0))))

    # Domain baselines for residualized burn guard
    domain_qs: dict[str, list[float]] = {}
    for rec in ordered:
        dom = str(rec.get("brief_domain", "general"))
        domain_qs.setdefault(dom, []).append(float(rec.get("effective_q", 0.0)))
    domain_means = {dom: float(np.mean(qs)) for dom, qs in domain_qs.items() if qs}

    # Accumulate per-LoRA observations
    per_lora_obs: dict[str, list[tuple[float, float, float, float]]] = {}  # (w, q_tilde, q_res, q_eff)
    denom_q = max(1e-6, 1.0 - float(q_base))

    for rec in ordered:
        loras = rec.get("loras") or {}
        if not loras:
            continue
        k_i = max(1, len(loras))
        a_li = 1.0 / math.sqrt(k_i)
        q_eff = float(rec.get("effective_q", 0.0))
        dom = str(rec.get("brief_domain", "general"))
        q_res = q_eff - domain_means.get(dom, 0.5)
        excess = max(0.0, q_eff - float(q_base)) / denom_q
        q_tilde = a_li * (excess ** 2)
        for lp, w_val in loras.items():
            try:
                wf = float(w_val)
            except (TypeError, ValueError):
                continue
            per_lora_obs.setdefault(lp, []).append((wf, q_tilde, q_res, q_eff))

    all_paths = sorted(set(catalog_specs.keys()) | set(per_lora_obs.keys()))
    out: dict[str, LoraPosterior] = {}
    kap = max(0.1, float(kappa))

    for lp in all_paths:
        spec = catalog_specs.get(lp) or {}
        w0 = float(spec.get("prior_w", 0.8))
        w_min = float(spec.get("w_min", 0.0))
        w_max = float(spec.get("w_max", 1.2))
        span = max(0.4, float(spec.get("span", w_max - w_min)))
        s0_sq = (0.15 * span) ** 2

        obs = per_lora_obs.get(lp, [])
        c_total = 0.0
        weighted_sum = kap * w0
        k_steps: list[float] = []

        for wf, qt, _, _ in obs:
            weighted_sum += qt * wf
            c_total += qt
            if qt > 0.0:
                k_steps.append(round(qt / (kap + c_total), 6))

        w_hat = float(np.clip(weighted_sum / (kap + c_total), w_min, w_max))
        # Exact weighted variance around w_hat
        var_num = kap * s0_sq + sum(qt * ((wf - w_hat) ** 2) for wf, qt, _, _ in obs)
        s2 = var_num / (kap + c_total)

        k_conf = c_total / (kap + c_total)
        k_outer = kap / (kap + c_total)

        burn_peak: float | None = None
        if len(obs) >= burn_min_n:
            w_arr = np.array([o[0] for o in obs], dtype=float)
            qr_arr = np.array([o[2] for o in obs], dtype=float)
            burn_peak = _fit_concave_burn_peak(w_arr, qr_arr, w_min, w_max, span, min_n=burn_min_n)
            if burn_peak is not None and w_hat > burn_peak:
                w_hat = burn_peak

        out[lp] = LoraPosterior(
            lora_path=lp,
            prior_w=round(w0, 4),
            w_min=round(w_min, 4),
            w_max=round(w_max, 4),
            span=round(span, 4),
            learned_w=round(w_hat, 4),
            spread_s2=round(s2, 6),
            c_total=round(c_total, 6),
            k_conf=round(k_conf, 6),
            k_outer=round(k_outer, 6),
            burn_peak_w=burn_peak,
            sample_count=len(obs),
            k_step_series=k_steps,
            explanation={"kappa": kap, "q_base": q_base, "burn_clamped": burn_peak is not None},
        )
    return out


# ---------------------------------------------------------------------------
# Eq 7. Stratified UCB Exploration & Disjoint 2x2 Clash Matrix Psi
# ---------------------------------------------------------------------------

def compute_ucb_and_synergy_matrix(
    records: Sequence[dict[str, Any]],
    candidate_loras: Sequence[dict[str, Any]],
    checkpoint: str = "",
    brief_domain: str = "general",
    a_ucb: float = 1.5,
    b_ucb: float = 1.5,
    c_ucb: float = 0.65,
    rho: float = 0.20,
    m_pair: float = 5.0,
    clash_min_runs: int = 5,
    clash_thresh: float = -0.12,
    synergy_thresh: float = 0.10,
    clash_z_thresh: float = 2.0,
    sigma_u: float = 0.025,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Eq 7: Context-stratified UCB ranking (excluding system LoRAs) & disjoint 2x2 depth-residualized Psi."""
    # Filter context records for UCB
    ctx_recs = [
        r for r in records
        if (not checkpoint or r.get("checkpoint") == checkpoint)
        and (not brief_domain or brief_domain == "all" or r.get("brief_domain") == brief_domain)
    ]
    n_ctx = len(ctx_recs)

    # Per-LoRA UCB stats (unpenalized q_raw!)
    lora_q_sums: dict[str, float] = {}
    lora_counts: dict[str, int] = {}
    lora_defects: dict[str, float] = {}
    lora_rev_counts: dict[str, int] = {}

    for rec in ctx_recs:
        q_raw = float(rec.get("q_raw", rec.get("effective_q", 0.0)))
        tags = rec.get("tags") or []
        has_defect = 1.0 if compute_defect_severity(tags) > 0.0 else 0.0
        is_rev = rec.get("human_rating") is not None or bool(tags)
        for lp in (rec.get("loras") or {}).keys():
            lora_q_sums[lp] = lora_q_sums.get(lp, 0.0) + q_raw
            lora_counts[lp] = lora_counts.get(lp, 0) + 1
            if is_rev:
                lora_rev_counts[lp] = lora_rev_counts.get(lp, 0) + 1
                lora_defects[lp] = lora_defects.get(lp, 0.0) + has_defect

    ucb_rows: list[dict[str, Any]] = []
    for item in candidate_loras:
        lp = str(item.get("lora_path") or item.get("comfy_path") or "")
        cat = str(item.get("category", "general")).lower()
        if not lp or cat == "system":
            continue
        cnt = lora_counts.get(lp, 0)
        q_sum = lora_q_sums.get(lp, 0.0)
        mean_q = (float(a_ucb) + q_sum) / (float(a_ucb) + float(b_ucb) + cnt)
        explore = float(c_ucb) * math.sqrt(math.log(1.0 + n_ctx) / (1.0 + cnt))
        p_def = (1.0 + lora_defects.get(lp, 0.0)) / (5.0 + lora_rev_counts.get(lp, 0.0))
        ucb = mean_q + explore - float(rho) * p_def
        ucb_rows.append({
            "lora_path": lp,
            "category": cat,
            "sample_count": cnt,
            "mean_q": round(mean_q, 4),
            "explore_bonus": round(explore, 4),
            "defect_rate": round(p_def, 4),
            "ucb_score": round(ucb, 4),
        })

    # Deterministic tie-break: (ucb_score DESC, mean_q DESC, lora_path ASC)
    ucb_rows.sort(key=lambda r: (-r["ucb_score"], -r["mean_q"], r["lora_path"]))

    # Disjoint 2x2 depth-residualized Psi on checkpoint
    ckpt_recs = [r for r in records if not checkpoint or r.get("checkpoint") == checkpoint]
    depth_qs: dict[int, list[float]] = {}
    for rec in ckpt_recs:
        di = int(rec.get("iter_index", 1))
        depth_qs.setdefault(di, []).append(float(rec.get("q_raw", rec.get("effective_q", 0.0))))
    depth_means = {di: float(np.mean(vs)) for di, vs in depth_qs.items() if vs}

    # Precompute residuals & active LoRA sets
    resid_rows: list[tuple[float, set[str]]] = []
    observed_loras: set[str] = set()
    for rec in ckpt_recs:
        di = int(rec.get("iter_index", 1))
        q_raw = float(rec.get("q_raw", rec.get("effective_q", 0.0)))
        e_i = q_raw - depth_means.get(di, q_raw)
        lset = set((rec.get("loras") or {}).keys())
        observed_loras.update(lset)
        resid_rows.append((e_i, lset))

    sorted_obs = sorted(observed_loras)
    pair_rows: list[dict[str, Any]] = []
    eff_clash_thresh = -max(abs(float(clash_thresh)), 2.5 * float(sigma_u))

    for i in range(len(sorted_obs)):
        for j in range(i + 1, len(sorted_obs)):
            la, lb = sorted_obs[i], sorted_obs[j]
            e_ab: list[float] = []
            e_a_only: list[float] = []
            e_b_only: list[float] = []
            e_neither: list[float] = []
            for e_val, lset in resid_rows:
                has_a = la in lset
                has_b = lb in lset
                if has_a and has_b:
                    e_ab.append(e_val)
                elif has_a:
                    e_a_only.append(e_val)
                elif has_b:
                    e_b_only.append(e_val)
                else:
                    e_neither.append(e_val)

            n_ab = len(e_ab)
            if n_ab == 0:
                pair_rows.append({
                    "lora_a": la,
                    "lora_b": lb,
                    "weight_regime": "all",
                    "pair_runs": 0,
                    "psi_raw": 0.0,
                    "psi_shrunk": 0.0,
                    "psi_se": 0.0,
                    "clash_status": "untested",
                })
                continue

            m_ab = float(np.mean(e_ab))
            m_a = float(np.mean(e_a_only)) if e_a_only else 0.0
            m_b = float(np.mean(e_b_only)) if e_b_only else 0.0
            if e_neither:
                m_0 = float(np.mean(e_neither))
                psi_raw = (m_ab - m_a) - (m_b - m_0)
            else:
                psi_raw = m_ab - 0.5 * (m_a + m_b)

            shrink = n_ab / (n_ab + float(m_pair))
            psi_shrunk = shrink * psi_raw

            # Conservative standard error of the 2x2 contrast
            def _var_term(xs: list[float]) -> float:
                if len(xs) <= 1:
                    return 0.01  # fallback variance floor when single sample
                return float(np.var(xs, ddof=1)) / len(xs)

            se_raw = math.sqrt(
                _var_term(e_ab)
                + (_var_term(e_a_only) if e_a_only else 0.0)
                + (_var_term(e_b_only) if e_b_only else 0.0)
                + (_var_term(e_neither) if e_neither else 0.0)
            )
            psi_se = shrink * se_raw

            if n_ab < 2:
                status = "insufficient"
            elif n_ab < clash_min_runs:
                status = "provisional_clash" if psi_shrunk < float(clash_thresh) else "insufficient"
            else:
                if psi_shrunk < eff_clash_thresh and (psi_shrunk + float(clash_z_thresh) * psi_se) < 0.0:
                    status = "confirmed_clash"
                elif psi_shrunk > float(synergy_thresh):
                    status = "synergy"
                else:
                    status = "neutral"

            pair_rows.append({
                "lora_a": la,
                "lora_b": lb,
                "weight_regime": "all",
                "pair_runs": n_ab,
                "psi_raw": round(psi_raw, 4),
                "psi_shrunk": round(psi_shrunk, 4),
                "psi_se": round(psi_se, 4),
                "clash_status": status,
            })

    pair_rows.sort(key=lambda p: (p["psi_shrunk"], -p["pair_runs"], p["lora_a"], p["lora_b"]))
    return ucb_rows, pair_rows


# ---------------------------------------------------------------------------
# Learning Curve & Telemetry Series Builders
# ---------------------------------------------------------------------------

def build_learning_curves(
    iterations: Sequence[dict[str, Any]],
    review_batches: Sequence[dict[str, Any]],
    lora_posteriors: dict[str, LoraPosterior],
    tau_stop: float = 0.85,
) -> dict[str, Any]:
    """Construct time-series arrays for Tab 3 Learning Curves."""
    ordered = sorted(iterations, key=lambda x: (str(x.get("created_at", "")), int(x.get("id", 0))))
    by_lineage: dict[str, list[dict[str, Any]]] = {}
    for it in ordered:
        by_lineage.setdefault(str(it["lineage_id"]), []).append(it)

    iter1_loss: list[dict[str, Any]] = []
    best_loss: list[dict[str, Any]] = []
    steps_to_target: list[dict[str, Any]] = []
    inner_lr_curve: list[dict[str, Any]] = []

    for lin_idx, (lin_id, items) in enumerate(by_lineage.items(), start=1):
        items.sort(key=lambda x: (int(x.get("iter_index", 1)), int(x.get("id", 0))))
        q1 = float(items[0].get("effective_q", 0.0))
        q_best = max(float(it.get("effective_q", 0.0)) for it in items)
        iter1_loss.append({"x": lin_idx, "lineage_id": lin_id, "loss": round(1.0 - q1, 4), "q": round(q1, 4)})
        best_loss.append({"x": lin_idx, "lineage_id": lin_id, "loss": round(1.0 - q_best, 4), "q": round(q_best, 4)})

        hit_step = next((int(it.get("iter_index", i + 1)) for i, it in enumerate(items) if float(it.get("effective_q", 0.0)) >= tau_stop), None)
        steps_to_target.append({
            "x": lin_idx,
            "lineage_id": lin_id,
            "steps": hit_step if hit_step is not None else len(items),
            "reached": hit_step is not None,
        })

    for idx, it in enumerate(ordered[-60:], start=1):
        inner_lr_curve.append({
            "x": idx,
            "iter_id": it.get("id"),
            "inner_lr": round(float(it.get("inner_lr", 0.45)), 4),
            "q": round(float(it.get("effective_q", 0.0)), 4),
            "seed_locked": bool(it.get("seed_locked")),
        })

    eval_loss_curve = [
        {
            "batch_id": b.get("id"),
            "submitted_at": b.get("submitted_at"),
            "rated_count": b.get("rated_count", 0),
            "mse_oof": b.get("eval_loss_mse_oof"),
            "spearman_rho": b.get("spearman_rho"),
            "kendall_tau": b.get("kendall_tau"),
            "post_fusion_mae": b.get("post_fusion_mae"),
        }
        for b in review_batches
    ]

    outer_lr_series = [
        {
            "lora_path": lp,
            "sample_count": post.sample_count,
            "k_conf": post.k_conf,
            "k_outer": post.k_outer,
            "prior_w": post.prior_w,
            "learned_w": post.learned_w,
        }
        for lp, post in sorted(lora_posteriors.items(), key=lambda kv: (-kv[1].sample_count, kv[0]))
        if post.sample_count > 0
    ][:20]

    # Reference analytical eta_inner(Q) curve for Formula Audit widget
    eta_analytical = [
        {"q": round(q_val, 2), "eta_k0": compute_inner_lr(q_val, k_fail=0), "eta_k1": compute_inner_lr(q_val, k_fail=1)}
        for q_val in np.linspace(0.50, 0.98, 25)
    ]

    return {
        "iter1_loss": iter1_loss,
        "best_loss": best_loss,
        "steps_to_target": steps_to_target,
        "eval_loss_curve": eval_loss_curve,
        "inner_lr_curve": inner_lr_curve,
        "outer_lr_series": outer_lr_series,
        "eta_analytical": eta_analytical,
    }
