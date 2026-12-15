import { apiJson, showToast } from "./main.js";

let sliderSpecs = [];
let sliderDraft = {};
let latestCalibration = null;

function formatCalibStatus(st) {
  const map = {
    insufficient_data: "Needs Data",
    single_class: "Needs Both Classes",
    low_confidence_preview: "Preview (Low N)",
    preview_gated: "Gated (CI/CV)",
    ready: "Ready",
  };
  return map[st] || st || "Needs Data";
}

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderSvgLineChart(container, seriesList, { yMin = 0, yMax = 1, emptyText = "No data yet — complete a wave or review batch." } = {}) {
  if (!container) return;
  const nonEmpty = seriesList.filter((s) => s.points && s.points.length > 0);
  if (!nonEmpty.length) {
    container.innerHTML = `<span class="subtitle">${esc(emptyText)}</span>`;
    return;
  }

  const W = 520;
  const H = 190;
  const pad = { l: 42, r: 16, t: 22, b: 28 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const allX = nonEmpty.flatMap((s) => s.points.map((p) => p.x));
  const xMin = Math.min(...allX);
  const xMax = Math.max(...allX, xMin + 1);

  const sx = (x) => pad.l + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
  const sy = (y) => pad.t + ph - ((Math.max(yMin, Math.min(yMax, y)) - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

  const gridLines = [0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
    const val = yMin + frac * (yMax - yMin);
    const y = sy(val);
    return `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#232d40" stroke-width="1"/>
            <text x="${pad.l - 6}" y="${y + 4}" fill="#8b9bb4" font-size="10" text-anchor="end" font-family="monospace">${val.toFixed(2)}</text>`;
  });

  const paths = nonEmpty.map((s) => {
    const d = s.points.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    const dots = s.points
      .map((p) => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3" fill="${s.color}"><title>${esc(s.label)}: ${p.y.toFixed(3)}</title></circle>`)
      .join("");
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" />${dots}`;
  });

  const legend = nonEmpty
    .map((s, idx) => `<g transform="translate(${pad.l + idx * 145}, 12)"><rect width="10" height="4" fill="${s.color}" y="-4"/><text x="14" y="0" fill="#cbd5e1" font-size="10" font-family="monospace">${esc(s.label)}</text></g>`)
    .join("");

  container.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="100%">${gridLines.join("")}${paths.join("")}${legend}</svg>`;
}

export async function refreshTelemetry() {
  const data = await apiJson("/api/telemetry/curves");
  const totals = data.totals || {};
  const calib = data.active_calibration || {};

  document.getElementById("telemetry-kpis").innerHTML = `
    <div class="kpi-card"><div class="subtitle">Total Rendered Iterations</div><div class="kpi-val">${totals.iterations ?? 0}</div></div>
    <div class="kpi-card"><div class="subtitle">Human Rated (1–10)</div><div class="kpi-val">${totals.reviewed ?? 0}</div></div>
    <div class="kpi-card"><div class="subtitle">Winners (&ge;9 or &ge;&tau;)</div><div class="kpi-val">${totals.winners ?? 0}</div></div>
    <div class="kpi-card"><div class="subtitle">Calibration Status</div><div class="kpi-val" style="font-size:15px">${esc(formatCalibStatus(calib.status))}</div></div>
  `;

  const c = data.curves || {};
  renderSvgLineChart(document.getElementById("chart-iter-loss"), [
    { label: "Iter-1 Loss (1-Q1)", color: "#f59e0b", points: (c.iter1_loss || []).map((p) => ({ x: p.x, y: p.loss })) },
    { label: "Best Loss (1-Q*)", color: "#10b981", points: (c.best_loss || []).map((p) => ({ x: p.x, y: p.loss })) },
  ]);

  renderSvgLineChart(document.getElementById("chart-eval-loss"), [
    { label: "Eval MSE (OOF)", color: "#ef4444", points: (c.eval_loss_curve || []).filter((p) => p.mse_oof != null).map((p, i) => ({ x: i + 1, y: p.mse_oof })) },
    { label: "Spearman rho", color: "#4f8cff", points: (c.eval_loss_curve || []).filter((p) => p.spearman_rho != null).map((p, i) => ({ x: i + 1, y: Math.max(0, p.spearman_rho) })) },
  ], { emptyText: "Submit your first 1–10 Batch Review to plot Critic Eval Loss." });

  renderSvgLineChart(document.getElementById("chart-inner-lr"), [
    { label: "Inner LR (eta_inner)", color: "#a78bfa", points: (c.inner_lr_curve || []).map((p) => ({ x: p.x, y: p.inner_lr })) },
  ], { yMin: 0, yMax: 0.6 });

  renderSvgLineChart(document.getElementById("chart-outer-lr"), [
    { label: "Outer LR K_outer", color: "#38bdf8", points: (c.outer_lr_series || []).map((p, i) => ({ x: i + 1, y: p.k_outer })) },
    { label: "Confidence K_conf", color: "#10b981", points: (c.outer_lr_series || []).map((p, i) => ({ x: i + 1, y: p.k_conf })) },
  ]);

  // LoRA Leaderboard
  const posts = data.lora_posteriors || [];
  const lb = document.getElementById("lora-leaderboard");
  lb.innerHTML = posts.length
    ? `<table><thead><tr><th>LoRA</th><th>Prior</th><th>Learned</th><th>K_conf</th><th>n</th><th>UCB</th><th>Burn Peak</th></tr></thead><tbody>` +
      posts
        .slice(0, 40)
        .map((p) => `<tr>
          <td>${esc(p.lora_path.split("/").pop())}</td>
          <td>${Number(p.prior_w).toFixed(2)}</td>
          <td><strong>${Number(p.learned_w).toFixed(2)}</strong></td>
          <td>${Number(p.k_conf).toFixed(2)}</td>
          <td>${p.sample_count}</td>
          <td>${Number(p.ucb_score).toFixed(2)}</td>
          <td>${p.burn_peak_w != null ? Number(p.burn_peak_w).toFixed(2) : "--"}</td>
        </tr>`)
        .join("") + `</tbody></table>`
    : `<div class="ab-empty">No empirical LoRA telemetry recorded yet.</div>`;

  // Synergy / Clash Matrix
  const pairs = data.lora_pair_stats || [];
  const sm = document.getElementById("synergy-clash-matrix");
  sm.innerHTML = pairs.length
    ? `<table><thead><tr><th>LoRA A</th><th>LoRA B</th><th>Runs</th><th>Psi (shrunk)</th><th>SE</th><th>Status</th></tr></thead><tbody>` +
      pairs
        .slice(0, 40)
        .map((p) => `<tr>
          <td>${esc(p.lora_a.split("/").pop())}</td>
          <td>${esc(p.lora_b.split("/").pop())}</td>
          <td>${p.pair_runs}</td>
          <td>${Number(p.psi_shrunk).toFixed(3)}</td>
          <td>${Number(p.psi_se).toFixed(3)}</td>
          <td><span class="chip ${p.clash_status.includes("clash") ? "clash" : p.clash_status === "synergy" ? "synergy" : ""}">${esc(p.clash_status)}</span></td>
        </tr>`)
        .join("") + `</tbody></table>`
    : `<div class="ab-empty">No co-occurring LoRA pair stats yet.</div>`;
}

function renderPolicySliders() {
  const wrap = document.getElementById("policy-sliders");
  const calib = latestCalibration || {};
  const status = calib.status || "insufficient_data";

  const statusPill = document.getElementById("calib-status-pill");
  statusPill.textContent = `Calibration: ${formatCalibStatus(status)} (N=${calib.n_human ?? 0})`;
  statusPill.className = `status-pill ${status === "ready" ? "online" : ""}`;

  const applyBtn = document.getElementById("btn-apply-rec");
  applyBtn.disabled = status !== "ready";

  wrap.innerHTML = sliderSpecs
    .map((s) => {
      const curVal = sliderDraft[s.key] ?? s.current;
      const rec = s.recommended;
      const axKey = s.key.startsWith("rubric_weight_") ? s.key.replace("rubric_weight_", "") : null;
      const ci = axKey && calib.ci_bounds?.[axKey] ? `[${calib.ci_bounds[axKey][0].toFixed(2)}, ${calib.ci_bounds[axKey][1].toFixed(2)}]` : "";
      return `
        <div class="slider-card">
          <div class="slider-top">
            <strong>${esc(s.label)} <span class="subtitle">(${esc(s.formula)})</span></strong>
            <span class="mono-line" id="val-${s.key}" style="margin:0;color:#fff">${Number(curVal).toFixed(3)}</span>
          </div>
          <input type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${curVal}" data-key="${s.key}" />
          <div class="slider-badges">
            <span>Default: ${Number(s.default).toFixed(3)}</span>
            ${rec != null ? `<span class="rec-badge" id="badge-rec-${s.key}">Rec (${esc(status)}): ${Number(rec).toFixed(3)}</span>` : ""}
            ${ci ? `<span class="ci-badge" id="ci-pill-${s.key}">90% CI ${ci}</span>` : ""}
          </div>
        </div>`;
    })
    .join("");

  wrap.querySelectorAll('input[type="range"]').forEach((inp) => {
    inp.addEventListener("input", () => {
      const key = inp.dataset.key;
      const val = Number(inp.value);
      sliderDraft[key] = val;
      if (key.startsWith("rubric_weight_")) {
        // Auto-renormalize all 7 rubric weights visually AND keep slider DOM .value synced
        const keys = sliderSpecs.filter((s) => s.key.startsWith("rubric_weight_")).map((s) => s.key);
        const fallback = 1 / Math.max(1, keys.length);
        const sum = keys.reduce((acc, k) => acc + Number(sliderDraft[k] ?? fallback), 0) || 1;
        keys.forEach((k) => {
          const norm = Number(sliderDraft[k] ?? fallback) / sum;
          sliderDraft[k] = Number(norm.toFixed(4));
          const lbl = document.getElementById(`val-${k}`);
          if (lbl) lbl.textContent = sliderDraft[k].toFixed(3);
          const rngEl = wrap.querySelector(`input[type="range"][data-key="${k}"]`);
          if (rngEl && k !== key) rngEl.value = String(sliderDraft[k]);
        });
      } else {
        const lbl = document.getElementById(`val-${key}`);
        if (lbl) lbl.textContent = val.toFixed(3);
      }
    });
  });
}

function renderFormulaCards(audit) {
  const container = document.getElementById("formula-cards");
  const formulas = audit.formulas || [];
  container.innerHTML = formulas
    .map((f, idx) => `
      <div class="formula-card">
        <div class="panel-head">
          <strong>${esc(f.id)} — ${esc(f.name)}</strong>
          <span class="formula-ref">${esc(f.code_ref)}</span>
        </div>
        <div class="formula-math" id="katex-eq-${idx}"></div>
        <p class="formula-gloss">${esc(f.gloss)}</p>
      </div>`)
    .join("");

  formulas.forEach((f, idx) => {
    const el = document.getElementById(`katex-eq-${idx}`);
    if (!el) return;
    if (window.katex && typeof window.katex.render === "function") {
      try {
        window.katex.render(f.latex, el, { displayMode: true, throwOnError: false });
        return;
      } catch {
        // fallback below
      }
    }
    el.textContent = f.latex;
  });

  document.getElementById("audit-live-json").textContent = JSON.stringify(
    {
      formula_version: audit.formula_version,
      eq1_live_sample: audit.eq1_live_sample,
      calibration_status: audit.calibration?.status || "insufficient_data",
    },
    null,
    2
  );
}

export async function refreshPolicyAndAudit() {
  const [hpData, audit, telem] = await Promise.all([
    apiJson("/api/config/hyperparams"),
    apiJson("/api/math/audit"),
    apiJson("/api/telemetry/curves"),
  ]);
  sliderSpecs = hpData.specs || [];
  latestCalibration = hpData.calibration || {};
  sliderDraft = Object.fromEntries(sliderSpecs.map((s) => [s.key, s.current]));

  renderPolicySliders();
  renderFormulaCards(audit);

  const eta = telem.curves?.eta_analytical || [];
  renderSvgLineChart(
    document.getElementById("chart-eta-analytical"),
    [
      { label: "eta_inner (k_fail=0)", color: "#4f8cff", points: eta.map((p) => ({ x: p.q, y: p.eta_k0 })) },
      { label: "eta_inner (k_fail=1)", color: "#f59e0b", points: eta.map((p) => ({ x: p.q, y: p.eta_k1 })) },
    ],
    { yMin: 0, yMax: 0.5 }
  );
}

export async function initTelemetryAndPolicy() {
  document.getElementById("btn-save-hp").addEventListener("click", async () => {
    const res = await apiJson("/api/config/hyperparams", {
      method: "PUT",
      body: JSON.stringify({ params: sliderDraft }),
    });
    showToast(`Saved policy hyperparameters (v${res.formula_version}).`);
    await refreshPolicyAndAudit();
  });

  document.getElementById("btn-reset-hp").addEventListener("click", async () => {
    await apiJson("/api/config/hyperparams/reset", { method: "POST" });
    showToast("Reset all hyperparameters to factory defaults.");
    await refreshPolicyAndAudit();
  });

  document.getElementById("btn-apply-rec").addEventListener("click", async () => {
    const updates = {};
    sliderSpecs.forEach((s) => {
      if (s.recommended != null) updates[s.key] = s.recommended;
    });
    if (!Object.keys(updates).length) return;
    await apiJson("/api/config/hyperparams", {
      method: "PUT",
      body: JSON.stringify({ params: updates }),
    });
    showToast("Applied human-calibrated Recommended parameters.");
    await refreshPolicyAndAudit();
  });

  document.getElementById("btn-refresh-audit").addEventListener("click", refreshPolicyAndAudit);

  document.getElementById("btn-export-lora-notes").addEventListener("click", async () => {
    const res = await apiJson("/api/catalog/export-notes", { method: "POST" });
    showToast(`Exported ${res.exported_count} proven LoRA notes -> ${res.path}`);
  });

  await refreshTelemetry();
  await refreshPolicyAndAudit();
}
