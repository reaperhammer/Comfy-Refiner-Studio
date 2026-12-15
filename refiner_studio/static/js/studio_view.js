import { apiJson, appState, refreshLiveStatus, showToast, stopCampaignById } from "./main.js";
import { openSkillLearnModal } from "./skill_learn_modal.js";
import { openLoraCatalogModal } from "./lora_catalog_modal.js";

const pinnedLoras = new Set();
const bannedLoras = new Set();
let currentMode = "batch_wave";
let activeCampaignId = null;
let activeCampaignObj = null;
let currentIterations = [];
let selectedIterId = null;
let activeRawTab = "skill";
let cachedSkillInfo = {};
let cachedRawTraces = null;
let forkSourceIterId = null;
let runPresets = [];
let activePresetId = "standard_run";
let campStatusFilter = "all";
const selectedCampaignIds = new Set();
let abSliderEnabled = false;
let briefMode = "structured"; // "structured" | "text"

const STRUCTURED_FIELD_DEFS = [
  { key: "subject", label: "Subject", defImp: 10, placeholder: "Who is in frame? Describe hair, age, skin, build, likeness visually (e.g. Elsa from Frozen: platinum-blonde braid, pale porcelain skin, ice-blue eyes)" },
  { key: "outfit", label: "Outfit", defImp: 7, placeholder: "Exact garments/state or 'completely nude'" },
  { key: "pose", label: "Pose", defImp: 8, placeholder: "Body posture, weight support, left/right arm & leg placement" },
  { key: "action", label: "Action", defImp: 9, placeholder: "Core requested interaction / focal activity" },
  { key: "scenery", label: "Scenery", defImp: 6, placeholder: "Environment, props, surfaces, background details" },
  { key: "camera", label: "Camera", defImp: 6, placeholder: "Framing, camera angle, focal length, distance" },
  { key: "lighting", label: "Lighting", defImp: 5, placeholder: "Light source, direction, mood, shadows" },
  { key: "expression", label: "Expression", defImp: 6, placeholder: "Gaze direction, facial expression, emotion" },
  { key: "style", label: "Style", defImp: 7, placeholder: "Photorealistic candid, cinematic 35mm, anime, etc." },
];

const briefFieldState = Object.fromEntries(
  STRUCTURED_FIELD_DEFS.map((f) => [f.key, { text: "", importance: f.defImp }])
);

function getImportanceTier(imp) {
  const n = Number(imp || 6);
  if (n >= 9) return { cls: "tier-lock", label: `i=${n} LOCK` };
  if (n >= 5) return { cls: "tier-high", label: `i=${n} HIGH` };
  return { cls: "tier-flex", label: `i=${n} FLEX` };
}

function renderStructuredBriefFields() {
  const wrap = document.getElementById("structured-brief-fields");
  if (!wrap) return;
  wrap.innerHTML = STRUCTURED_FIELD_DEFS.map((f) => {
    const st = briefFieldState[f.key] || { text: "", importance: f.defImp };
    const tier = getImportanceTier(st.importance);
    return `
      <div class="bfield-card ${tier.cls}" data-bfield="${f.key}">
        <div class="bfield-head">
          <span class="bfield-name">${esc(f.label)} <span class="bfield-req-dot" title="Required field (use Auto if you want the planner to decide)">*</span></span>
          <div class="bfield-controls">
            <button type="button" class="btn-ghost btn-xs btn-bfield-auto" data-bfield="${f.key}" title="Set to auto (planner decides) at Flex importance">Auto</button>
            <input type="range" class="bfield-slider" min="1" max="10" step="1" value="${st.importance}" data-bfield="${f.key}" title="Importance weight (1=Flex, 5-8=High, 9-10=Locked Anchor)" />
            <span class="bfield-imp-pill ${tier.cls}" id="bfield-pill-${f.key}">${tier.label}</span>
          </div>
        </div>
        <textarea class="bfield-input" rows="1" data-bfield="${f.key}" placeholder="${esc(f.placeholder)}">${esc(st.text)}</textarea>
      </div>`;
  }).join("");

  wrap.querySelectorAll(".bfield-input").forEach((ta) => {
    ta.addEventListener("input", () => {
      const k = ta.dataset.bfield;
      briefFieldState[k].text = ta.value;
      ta.closest(".bfield-card")?.classList.remove("missing-req");
    });
  });

  wrap.querySelectorAll(".bfield-slider").forEach((rng) => {
    rng.addEventListener("input", () => {
      const k = rng.dataset.bfield;
      const val = Math.max(1, Math.min(10, Number(rng.value || 6)));
      briefFieldState[k].importance = val;
      const tier = getImportanceTier(val);
      const card = rng.closest(".bfield-card");
      const pill = document.getElementById(`bfield-pill-${k}`);
      if (card) {
        card.classList.remove("tier-lock", "tier-high", "tier-flex");
        card.classList.add(tier.cls);
      }
      if (pill) {
        pill.className = `bfield-imp-pill ${tier.cls}`;
        pill.textContent = tier.label;
      }
    });
  });

  wrap.querySelectorAll(".btn-bfield-auto").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.bfield;
      briefFieldState[k].text = "auto (planner decides)";
      briefFieldState[k].importance = 2;
      renderStructuredBriefFields();
    });
  });
}

function setBriefMode(mode) {
  briefMode = mode === "text" ? "text" : "structured";
  document.querySelectorAll("#brief-mode-switch .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.bmode === briefMode);
  });
  document.getElementById("brief-structured-wrap")?.classList.toggle("hidden", briefMode !== "structured");
  document.getElementById("brief-quick-text-wrap")?.classList.toggle("hidden", briefMode !== "text");
}

function collectStructuredBriefConstraints() {
  const missing = [];
  const constraints = {};
  for (const f of STRUCTURED_FIELD_DEFS) {
    const st = briefFieldState[f.key] || { text: "", importance: f.defImp };
    const txt = String(st.text || "").trim();
    const card = document.querySelector(`.bfield-card[data-bfield="${f.key}"]`);
    if (!txt) {
      missing.push(f.label);
      card?.classList.add("missing-req");
    } else {
      card?.classList.remove("missing-req");
      constraints[f.key] = { text: txt, importance: Number(st.importance || f.defImp) };
    }
  }
  return { missing, constraints };
}

function populateStructuredFieldsFromConstraints(constraintsObj) {
  if (!constraintsObj || typeof constraintsObj !== "object") return;
  let anySet = false;
  for (const f of STRUCTURED_FIELD_DEFS) {
    const item = constraintsObj[f.key];
    if (!item) continue;
    if (typeof item === "string") {
      briefFieldState[f.key].text = item;
      anySet = true;
    } else if (typeof item === "object") {
      briefFieldState[f.key].text = String(item.text || "");
      briefFieldState[f.key].importance = Math.max(1, Math.min(10, Number(item.importance ?? f.defImp)));
      anySet = true;
    }
  }
  if (anySet) renderStructuredBriefFields();
}

function formatBytes(bytes) {
  const b = Number(bytes || 0);
  if (b <= 0) return "0 KB";
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(0)} KB`;
  if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function matchesCampaignFilter(c) {
  if (campStatusFilter === "completed") return c.status === "completed";
  if (campStatusFilter === "failed") return c.status === "error" || c.status === "cancelled";
  if (campStatusFilter === "empty") return Number(c.rendered_count || 0) === 0;
  return true;
}

function updateBulkDeleteControls(visibleCamps = []) {
  const bulkBtn = document.getElementById("btn-camp-bulk-delete");
  const selAllChk = document.getElementById("chk-camp-select-all");
  const n = selectedCampaignIds.size;
  if (bulkBtn) {
    bulkBtn.textContent = `Delete (${n})`;
    bulkBtn.disabled = n === 0;
  }
  if (selAllChk) {
    const selectable = visibleCamps.filter((c) => !c.is_live);
    selAllChk.checked = selectable.length > 0 && selectable.every((c) => selectedCampaignIds.has(c.id));
  }
}

async function confirmAndDeleteCampaigns(ids, label = "campaign") {
  if (!ids.length) return;
  try {
    const prev = await apiJson("/api/campaigns/delete-preview", {
      method: "POST",
      body: JSON.stringify({ campaign_ids: ids, delete_files: true }),
    });
    if (prev.blocked_live_ids?.length) {
      showToast(`Stop live campaign(s) #${prev.blocked_live_ids.join(", #")} before deleting.`, 5000);
      return;
    }
    const det = prev.detached_children || [];
    const detMsg = det.length
      ? `\n• Forked child campaigns to be detached (kept intact): ${det.map((d) => `#${d.id} ${d.title}`).slice(0, 5).join(", ")}${det.length > 5 ? "…" : ""}`
      : "";
    const msg =
      `Delete ${prev.count} ${label}(s) (${prev.total_iterations} iterations)?\n` +
      `• Estimated disk freed: ${formatBytes(prev.estimated_freed_bytes)}\n` +
      `• Winners (refiner_data/winners/) and original Train Import source PNGs are preserved.${detMsg}`;
    if (!window.confirm(msg)) return;

    const res = await apiJson("/api/campaigns/bulk-delete", {
      method: "POST",
      body: JSON.stringify({ campaign_ids: ids, delete_files: true }),
    });
    for (const id of res.deleted_ids || []) {
      selectedCampaignIds.delete(id);
      if (activeCampaignId === id) {
        activeCampaignId = null;
        activeCampaignObj = null;
        selectedIterId = null;
      }
    }
    showToast(
      `Deleted ${res.deleted_ids.length} campaign(s) · freed ${formatBytes(res.freed_bytes)}` +
        (res.detached_children?.length ? ` · detached ${res.detached_children.length} fork(s)` : ""),
      5000
    );
    await refreshStudioView();
  } catch (err) {
    showToast(`Delete failed: ${err.message}`, 5000);
  }
}

async function pruneEmptyAndFailedCampaigns() {
  try {
    const prev = await apiJson("/api/campaigns/prune-empty", {
      method: "POST",
      body: JSON.stringify({ include_failed: true, include_cancelled: true, delete_files: true, dry_run: true }),
    });
    if (!prev.count) {
      showToast("No empty (0 imgs) or failed campaigns to prune.");
      return;
    }
    const det = prev.detached_children || [];
    const detMsg = det.length
      ? `\n• Forked child campaigns to be detached (kept intact): ${det.map((d) => `#${d.id}`).join(", ")}`
      : "";
    const msg =
      `Prune ${prev.count} empty/failed campaign(s) (${prev.total_iterations} iterations)?\n` +
      `• Estimated disk freed: ${formatBytes(prev.estimated_freed_bytes)}\n` +
      `• Winners and external archive source files are untouched.${detMsg}`;
    if (!window.confirm(msg)) return;

    const res = await apiJson("/api/campaigns/prune-empty", {
      method: "POST",
      body: JSON.stringify({ include_failed: true, include_cancelled: true, delete_files: true, dry_run: false }),
    });
    for (const id of res.deleted_ids || []) {
      selectedCampaignIds.delete(id);
      if (activeCampaignId === id) {
        activeCampaignId = null;
        activeCampaignObj = null;
        selectedIterId = null;
      }
    }
    showToast(`Pruned ${res.deleted_ids.length} campaign(s) · freed ${formatBytes(res.freed_bytes)}.`, 5000);
    await refreshStudioView();
  } catch (err) {
    showToast(`Prune error: ${err.message}`, 5000);
  }
}

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function renderRubricBars(container, rubric) {
  if (!container) return;
  const has7 = rubric && (rubric.subj != null || rubric.appeal != null);
  const renderRows = (pairs) =>
    pairs
      .map(([k, lbl]) => {
        const val = Number(rubric?.[k] ?? 0);
        const pct = Math.round(Math.max(0, Math.min(1, val)) * 100);
        const cls = val < 0.7 ? "low" : val >= 0.85 ? "good" : "";
        return `
          <div class="rbar-row">
            <span>${lbl}</span>
            <div class="rbar-track"><div class="rbar-fill ${cls}" style="width:${pct}%"></div></div>
            <span>${val.toFixed(2)}</span>
          </div>`;
      })
      .join("");

  if (has7) {
    container.innerHTML =
      `<div class="rbar-group-hdr">Prompt Fit</div>` +
      renderRows([
        ["subj", "Subject"],
        ["comp", "Comp"],
        ["pose", "Pose"],
        ["act", "Action"],
      ]) +
      `<div class="rbar-group-hdr">Aesthetic &amp; Craft</div>` +
      renderRows([
        ["tech", "Surface"],
        ["style", "Style"],
        ["appeal", "Appeal"],
      ]);
  } else {
    container.innerHTML =
      `<div class="rbar-group-hdr">Prompt Fit (Legacy 5-Axis)</div>` +
      renderRows([
        ["comp", "Comp"],
        ["pose", "Pose"],
        ["act", "Action"],
      ]) +
      `<div class="rbar-group-hdr">Aesthetic &amp; Craft</div>` +
      renderRows([
        ["tech", "Surface"],
        ["style", "Style"],
      ]);
  }
}

function updatePinCounts() {
  document.getElementById("pinned-count").textContent = String(pinnedLoras.size);
  document.getElementById("banned-count").textContent = String(bannedLoras.size);
  updateLoraToggleLabels();
}

function updateLoraToggleLabels() {
  const grid = document.getElementById("studio-grid");
  const btn = document.getElementById("btn-toggle-loras");
  const inlineBtn = document.getElementById("btn-open-loras-inline");
  if (!grid || !btn) return;
  const hidden = grid.classList.contains("loras-hidden");
  const countSuffix = (pinnedLoras.size || bannedLoras.size) ? ` (P:${pinnedLoras.size} B:${bannedLoras.size})` : "";
  btn.textContent = hidden ? `Show LoRAs${countSuffix}` : "Hide LoRAs";
  if (inlineBtn) inlineBtn.textContent = hidden ? "Show LoRA Drawer" : "Hide LoRA Drawer";
}

function setLorasHidden(hidden) {
  const grid = document.getElementById("studio-grid");
  if (!grid) return;
  grid.classList.toggle("loras-hidden", Boolean(hidden));
  try {
    localStorage.setItem("refiner_loras_hidden", hidden ? "1" : "0");
  } catch {
    // ignore storage errors
  }
  updateLoraToggleLabels();
}

function updateAdvancedRuntimeSummary() {
  const el = document.getElementById("advanced-runtime-summary");
  if (!el) return;
  const prof = appState.health?.settings?.active_profile || "default";
  const vramMode = document.getElementById("sel-vram-mode")?.value || "ram_warm_ping_pong";
  const vlmSel = document.getElementById("sel-vlm-model");
  const vlmName = (vlmSel?.value || "").split(/[\\/]/).pop()?.replace(/\.gguf$/i, "") || "VLM";
  const shortVlm = vlmName.length > 22 ? `${vlmName.slice(0, 22)}…` : vlmName;
  el.textContent = `${prof} · ${shortVlm} · ${vramMode === "ram_warm_ping_pong" ? "RAM-Warm" : vramMode}`;
}

function renderLoraDrawer() {
  const container = document.getElementById("lora-catalog-drawer");
  const q = (document.getElementById("inp-lora-search").value || "").toLowerCase();
  const catFilter = document.getElementById("sel-lora-cat").value;
  const loras = appState.catalog?.loras || [];

  const filtered = loras.filter((l) => {
    if (catFilter !== "all" && l.category !== catFilter) return false;
    if (!q) return true;
    const hay = `${l.lora_path} ${l.category} ${(l.triggers || []).join(" ")} ${l.notes || ""}`.toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    container.innerHTML = `<div class="ab-empty">No matching LoRAs found.</div>`;
    return;
  }

  container.innerHTML = filtered
    .slice(0, 80)
    .map((l) => {
      const isPin = pinnedLoras.has(l.lora_path);
      const isBan = bannedLoras.has(l.lora_path);
      const clashBadges = (l.clashes || [])
        .slice(0, 2)
        .map((c) => `<span class="chip ${c.status === "synergy" ? "synergy" : "clash"}">${esc(c.status)}: ${esc(c.other.split("/").pop())}</span>`)
        .join("");
      const trigs = (l.triggers || []).slice(0, 4).join(", ");
      return `
        <div class="lora-card ${isPin ? "pinned" : ""} ${isBan ? "banned" : ""}">
          <div class="lora-name" title="${esc(l.lora_path)}">${esc(l.lora_path.split("/").pop())}</div>
          <div class="subtitle" style="font-family:var(--mono);font-size:10.5px">${esc(l.lora_path.split("/").slice(0, -1).join("/") || "root")}</div>
          <div class="lora-stats">
            <span>cat:${esc(l.category)}</span>
            <span>prior:${Number(l.prior_w).toFixed(2)}</span>
            <span>learned:${Number(l.learned_w ?? l.prior_w).toFixed(2)}</span>
            <span>n:${l.sample_count || 0}</span>
            <span>UCB:${Number(l.ucb_score ?? 0.5).toFixed(2)}</span>
          </div>
          ${trigs ? `<div class="subtitle">Triggers: ${esc(trigs)}</div>` : ""}
          ${clashBadges ? `<div class="chip-wrap">${clashBadges}</div>` : ""}
          <div class="btn-row">
            <button type="button" class="btn-ghost btn-xs btn-pin-lora" data-path="${esc(l.lora_path)}">${isPin ? "Unpin" : "Pin"}</button>
            <button type="button" class="btn-ghost btn-xs btn-ban-lora" data-path="${esc(l.lora_path)}">${isBan ? "Unban" : "Ban"}</button>
            <button type="button" class="btn-ghost btn-xs btn-edit-lora" data-path="${esc(l.lora_path)}">Edit</button>
          </div>
        </div>`;
    })
    .join("");

  container.querySelectorAll(".btn-pin-lora").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.path;
      if (pinnedLoras.has(p)) pinnedLoras.delete(p);
      else { pinnedLoras.add(p); bannedLoras.delete(p); }
      updatePinCounts();
      renderLoraDrawer();
    });
  });

  container.querySelectorAll(".btn-ban-lora").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.path;
      if (bannedLoras.has(p)) bannedLoras.delete(p);
      else { bannedLoras.add(p); pinnedLoras.delete(p); }
      updatePinCounts();
      renderLoraDrawer();
    });
  });
  container.querySelectorAll(".btn-edit-lora").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      openLoraCatalogModal(btn.dataset.path);
    });
  });
}

function populateModelSelects(localModels = null) {
  const models = localModels || appState.health?.local_models || [];
  const defPlanner = appState.health?.settings?.planner_model || "";
  const defVlm = appState.health?.settings?.vlm_model || "";
  const defVramMode = appState.health?.settings?.vram_mode || "wave_ping_pong";
  const selPlanner = document.getElementById("sel-planner-model");
  const selVlm = document.getElementById("sel-vlm-model");
  const selVram = document.getElementById("sel-vram-mode");
  if (selVram && defVramMode) selVram.value = defVramMode;

  if (selPlanner) {
    const plannerList = [...models];
    if (defPlanner && !plannerList.some((m) => m.path === defPlanner)) {
      const fname = defPlanner.split(/[\\/]/).pop() || defPlanner;
      plannerList.unshift({ path: defPlanner, name: `${fname} (profile)`, size_gb: "?", vision: false });
    }
    selPlanner.innerHTML = plannerList
      .map((m) => `<option value="${esc(m.path)}" ${m.path === defPlanner ? "selected" : ""}>${esc(m.name)} (${m.size_gb} GB${m.vision ? " · VL" : ""})</option>`)
      .join("");
  }

  if (selVlm) {
    const vlms = models.filter((m) => m.vision);
    if (defVlm && !vlms.some((m) => m.path === defVlm)) {
      const fname = defVlm.split(/[\\/]/).pop() || defVlm;
      vlms.unshift({ path: defVlm, name: `${fname} (profile)`, size_gb: "?", vision: true });
    }
    selVlm.innerHTML = vlms
      .map((m) => `<option value="${esc(m.path)}" ${m.path === defVlm ? "selected" : ""}>${esc(m.name)} (${m.size_gb} GB · mmproj)</option>`)
      .join("");
  }
  updateAdvancedRuntimeSummary();
}

export async function loadCatalog(probeComfy = false) {
  try {
    const cat = await apiJson(`/api/catalog?probe_comfy=${probeComfy ? "true" : "false"}`);
    appState.catalog = cat;
    const ckptSel = document.getElementById("sel-checkpoint");
    const preferred = appState.health?.settings?.default_checkpoint || "Krea2/krea2TurboOfficialComfy_krea2TurboMxfp8.safetensors";
    ckptSel.innerHTML = (cat.checkpoints || [])
      .map((c) => `<option value="${esc(c)}" ${c === preferred ? "selected" : ""}>${esc(c)}</option>`)
      .join("");
    renderLoraDrawer();
    if (probeComfy) {
      showToast(cat.comfy_live ? `Synced ${cat.loras.length} live ComfyUI LoRAs.` : `ComfyUI offline — loaded ${cat.loras.length} cached catalog LoRAs.`);
    }
  } catch (err) {
    showToast(`Catalog sync error: ${err.message}`);
  }
}

function syncAbSliderUi(iter = null) {
  const btn = document.getElementById("btn-toggle-ab-slider");
  const beforeWrap = document.getElementById("ab-before-wrap");
  const imgBefore = document.getElementById("ab-img-before");
  const slider = document.getElementById("ab-slider");
  const labels = document.getElementById("ab-labels");
  if (btn) {
    btn.textContent = abSliderEnabled ? "A/B Slider: On" : "A/B Slider: Off";
    btn.setAttribute("aria-pressed", abSliderEnabled ? "true" : "false");
    btn.className = abSliderEnabled ? "btn-accent btn-xs" : "btn-ghost btn-xs";
  }
  const parent = iter ? currentIterations.find((x) => x.id === iter.parent_iter_id) : null;
  const canCompare = Boolean(abSliderEnabled && iter && (iter.thumb_path || iter.image_path) && parent && (parent.thumb_path || parent.image_path));
  if (canCompare) {
    if (imgBefore) imgBefore.src = `/api/media/${parent.id}/thumb`;
    beforeWrap?.classList.remove("hidden");
    slider?.classList.remove("hidden");
    labels?.classList.remove("hidden");
    if (slider) slider.value = "50";
    if (beforeWrap) beforeWrap.style.clipPath = "inset(0 50% 0 0)";
  } else {
    beforeWrap?.classList.add("hidden");
    slider?.classList.add("hidden");
    labels?.classList.add("hidden");
  }
}

function syncStudioExtendButtonLabel() {
  const btn = document.getElementById("btn-steer-continue");
  if (!btn) return;
  const v = Math.max(1, Math.min(10, Number(document.getElementById("inp-steer-variants")?.value || 1)));
  const w = Math.max(1, Math.min(20, Number(document.getElementById("inp-steer-waves")?.value || 1)));
  btn.textContent = v === 1 && w === 1 ? "Extend Same Campaign (+1)" : `Extend Same Campaign (${v}×${w})`;
}

function clearFrameInspector() {
  selectedIterId = null;
  document.getElementById("frame-score-badge").textContent = "Q --";
  const vetoEl = document.getElementById("veto-pill");
  vetoEl.textContent = "Veto --";
  vetoEl.className = "veto-pill";
  document.getElementById("lineage-badge").textContent = "Lineage --";
  document.getElementById("ab-empty").classList.remove("hidden");
  document.getElementById("ab-img-after").classList.add("hidden");
  document.getElementById("ab-before-wrap").classList.add("hidden");
  document.getElementById("ab-slider").classList.add("hidden");
  document.getElementById("ab-labels").classList.add("hidden");
  document.getElementById("rubric-bars").innerHTML = `<div class="subtitle">No frame selected yet.</div>`;
  document.getElementById("inspector-critique").textContent = "Awaiting rendered frames.";
  document.getElementById("inspector-loras").innerHTML = `<span class="chip">None</span>`;
  document.getElementById("inspector-prompt").textContent = "";
  document.getElementById("retrieved-recipes-json").textContent = "{}";
  document.getElementById("mutation-diff-card")?.classList.add("hidden");
  renderRawInspector();
}

function renderLlmTraceBlock(label, trace) {
  if (!trace || !Object.keys(trace).length) {
    return `<div class="subtitle">No ${esc(label)} raw trace recorded for this frame yet.</div>`;
  }
  const warns = trace.parse_warnings || [];
  const dropped = trace.dropped_tags || [];
  const allWarns = [...warns, ...dropped.map((t) => `dropped_tag: ${t}`)];
  const usage = trace.usage || {};
  const timings = trace.timings || {};
  const tokPerSec = timings.predicted_per_second ? `${Number(timings.predicted_per_second).toFixed(1)} t/s` : "--";
  const sysPrompt = trace.system_prompt || "";
  const userPrompt = typeof trace.user_prompt === "string" ? trace.user_prompt : JSON.stringify(trace.user_prompt || "", null, 2);

  return `
    <div class="chip-wrap">
      <span class="chip">Model: ${esc(trace.model || "--")}</span>
      <span class="chip">Elapsed: ${trace.elapsed_sec ?? "--"}s</span>
      <span class="chip">Speed: ${esc(tokPerSec)}</span>
      <span class="chip">Finish: ${esc(trace.finish_reason || "--")}</span>
      <span class="chip">Tokens: prompt=${usage.prompt_tokens ?? "?"} comp=${usage.completion_tokens ?? "?"}</span>
    </div>
    ${trace.error ? `<div class="warn-box">Error: ${esc(trace.error)}</div>` : ""}
    ${allWarns.length ? `<div class="warn-box">Warnings: ${esc(allWarns.join(" · "))}</div>` : `<div class="ok-box">Clean JSON parse (no fallback or tag drops)</div>`}
    ${trace.raw_reasoning ? `<div><h4>Raw Reasoning (&lt;think&gt; / reasoning_content)</h4><pre class="mono-pre">${esc(trace.raw_reasoning)}</pre></div>` : ""}
    <div><h4>Raw Unprocessed Output (content before JSON extraction)</h4><pre class="mono-pre">${esc(trace.raw_content || JSON.stringify(trace, null, 2))}</pre></div>
    ${trace.parsed_json ? `<details><summary class="subtitle" style="cursor:pointer">Parsed JSON Object</summary><pre class="mono-pre">${esc(JSON.stringify(trace.parsed_json, null, 2))}</pre></details>` : ""}
    ${sysPrompt ? `<details><summary class="subtitle" style="cursor:pointer">Exact System Prompt Sent to llama.cpp (${sysPrompt.length} chars)</summary><pre class="mono-pre tall">${esc(sysPrompt)}</pre></details>` : ""}
    ${userPrompt ? `<details><summary class="subtitle" style="cursor:pointer">Exact User Prompt Sent to llama.cpp (${userPrompt.length} chars)</summary><pre class="mono-pre">${esc(userPrompt)}</pre></details>` : ""}
  `;
}

async function renderRawInspector() {
  const body = document.getElementById("raw-inspector-body");
  if (!body) return;
  const drawer = document.getElementById("raw-inspector-drawer");
  if (drawer && !drawer.open) return;

  const iter = currentIterations.find((x) => x.id === selectedIterId) || null;
  const rawTrace = iter?.raw_trace || {};

  if (activeRawTab === "skill") {
    const domain = activeCampaignObj?.brief_domain || document.getElementById("sel-domain")?.value || "general";
    if (!cachedSkillInfo[domain]) {
      body.innerHTML = `<div class="subtitle">Loading Krea 2 prompting skill metadata...</div>`;
      try {
        cachedSkillInfo[domain] = await apiJson(`/api/system/prompt-skill?brief_domain=${encodeURIComponent(domain)}`);
      } catch (err) {
        body.innerHTML = `<div class="warn-box">Prompt-skill inspection endpoint unavailable (${esc(err.message)}). Restart studio after the current run finishes to enable live server-side inspection.</div>`;
        return;
      }
    }
    const sk = cachedSkillInfo[domain];
    const filesHtml = (sk.injected_files || [])
      .map((f) => `<span class="chip">${esc(f.role)}: ${esc(f.path.split(/[\\/]/).slice(-2).join("/"))} (${f.injected_chars}/${f.total_chars} chars${f.truncated ? " TRUNCATED" : ""})</span>`)
      .join("");
    body.innerHTML = `
      <div class="ok-box">${esc(sk.pipeline_usage || "")}</div>
      <div class="chip-wrap">${filesHtml}</div>
      <div class="subtitle">Skill Dir: <code>${esc(sk.skill_dir)}</code> · LoRA Menu Cap: Phase A=${sk.lora_catalog_summary?.phase_a_menu_cap ?? 32}, Phase C=${sk.lora_catalog_summary?.phase_c_menu_cap ?? 24} (of ${sk.lora_catalog_summary?.total_loras ?? 0} total)</div>
      <details open>
        <summary class="subtitle" style="cursor:pointer">Injected Krea 2 Prompting Excerpt (${(sk.excerpt_text || "").length} chars)</summary>
        <pre class="mono-pre tall">${esc(sk.excerpt_text || "")}</pre>
      </details>
      <details>
        <summary class="subtitle" style="cursor:pointer">Sample Compact LoRA Menu Injected into System Prompt</summary>
        <pre class="mono-pre">${esc(sk.lora_catalog_summary?.sample_menu_preview || "")}</pre>
      </details>
    `;
    return;
  }

  if (activeRawTab === "phase_a") {
    body.innerHTML = renderLlmTraceBlock("Phase A Planner", rawTrace.phase_a_planner);
    return;
  }

  if (activeRawTab === "phase_b") {
    const patcher = rawTrace.workflow_patcher || {};
    const comfy = rawTrace.phase_b_comfy || {};
    const warnings = patcher.warnings || iter?.warnings || [];
    body.innerHTML = `
      <div class="chip-wrap">
        <span class="chip">Comfy prompt_id: ${esc(comfy.prompt_id || "--")}</span>
        <span class="chip">Render Time: ${comfy.render_elapsed_sec ?? "--"}s</span>
        <span class="chip">Output: ${esc(comfy.image_info?.filename || "--")}</span>
      </div>
      ${warnings.length ? `<div class="warn-box">Workflow Patcher Guardrail Warnings:\n- ${esc(warnings.join("\n- "))}</div>` : `<div class="ok-box">Workflow Patcher: 0 guardrail warnings</div>`}
      <details>
        <summary class="subtitle" style="cursor:pointer">Patched ComfyUI API Workflow JSON</summary>
        <pre class="mono-pre tall">${esc(JSON.stringify(patcher.patched_graph || {}, null, 2))}</pre>
      </details>
    `;
    return;
  }

  if (activeRawTab === "phase_c") {
    const dec = rawTrace.policy_decision;
    body.innerHTML =
      renderLlmTraceBlock("Phase C Vision Critic", rawTrace.phase_c_critic) +
      (dec ? `<div><h4>Eq 4 Policy Decision</h4><pre class="mono-pre">${esc(JSON.stringify(dec, null, 2))}</pre></div>` : "");
    return;
  }

  if (activeRawTab === "live_wave") {
    if (!activeCampaignId) {
      body.innerHTML = `<div class="subtitle">Select a campaign first.</div>`;
      return;
    }
    try {
      cachedRawTraces = await apiJson(`/api/campaigns/${activeCampaignId}/raw-traces`);
      const liveList = cachedRawTraces.live_traces || [];
      const iterList = cachedRawTraces.iteration_traces || [];
      const rows = liveList.length ? liveList : iterList.map((x) => ({ iter_id: x.iter_id, ...x.raw_trace }));
      if (!rows.length) {
        body.innerHTML = `<div class="subtitle">No live or persisted traces captured for Campaign #${activeCampaignId} yet.</div>`;
        return;
      }
      body.innerHTML = rows
        .slice(-8)
        .reverse()
        .map((tr) => {
          const pa = tr.phase_a_planner || {};
          const pc = tr.phase_c_critic || {};
          const warns = tr.workflow_patcher?.warnings || [];
          return `
            <details class="subcard">
              <summary style="cursor:pointer;font-family:var(--mono);font-size:11.5px">
                ${esc(tr.trace_key || `Iter #${tr.iter_id}`)} · A:${esc(pa.elapsed_sec ?? "--")}s · B:${esc(tr.phase_b_comfy?.render_elapsed_sec ?? "--")}s · C:${esc(pc.elapsed_sec ?? "--")}s · warns=${warns.length}
              </summary>
              <pre class="mono-pre tall">${esc(JSON.stringify(tr, null, 2))}</pre>
            </details>`;
        })
        .join("");
    } catch (err) {
      body.innerHTML = `<div class="warn-box">Live traces unavailable (${esc(err.message)}).</div>`;
    }
  }
}

function selectIteration(iter) {
  selectedIterId = iter.id;
  const empty = document.getElementById("ab-empty");
  const imgAfter = document.getElementById("ab-img-after");
  const beforeWrap = document.getElementById("ab-before-wrap");
  const imgBefore = document.getElementById("ab-img-before");
  const slider = document.getElementById("ab-slider");
  const labels = document.getElementById("ab-labels");

  document.getElementById("frame-score-badge").textContent =
    `Q ${(Number(iter.effective_q || 0) * 100).toFixed(0)}% (Base ${(Number(iter.base_weighted_sum || 0) * 100).toFixed(0)}%)`;

  const adhBadge = document.getElementById("frame-adh-badge");
  const aesBadge = document.getElementById("frame-aes-badge");
  if (adhBadge) {
    adhBadge.textContent = iter.vlm_adherence != null ? `Fit ${Math.round(Number(iter.vlm_adherence) * 100)}%` : "Fit --";
  }
  if (aesBadge) {
    aesBadge.textContent = iter.vlm_aesthetic != null ? `Aesthetic ${Math.round(Number(iter.vlm_aesthetic) * 100)}%` : "Aesthetic --";
  }

  const vetoEl = document.getElementById("veto-pill");
  const vetoVal = Number(iter.veto_multiplier ?? 1);
  vetoEl.textContent = `Veto ×${vetoVal.toFixed(2)}`;
  vetoEl.className = `veto-pill ${vetoVal < 0.99 ? "warn" : "ok"}`;

  document.getElementById("lineage-badge").textContent =
    `${iter.lineage_id} · i${iter.iter_index} · ${iter.seed_locked ? "LOCKED" : "REROLL"} (${iter.lock_reason})`;

  if (iter.thumb_path || iter.image_path) {
    empty.classList.add("hidden");
    imgAfter.src = `/api/media/${iter.id}/thumb`;
    imgAfter.classList.remove("hidden");
    syncAbSliderUi(iter);
  } else {
    empty.classList.remove("hidden");
    imgAfter.classList.add("hidden");
    syncAbSliderUi(null);
  }

  renderRubricBars(document.getElementById("rubric-bars"), iter.rubric);
  document.getElementById("inspector-critique").textContent = iter.vlm_critique || "Awaiting VLM critique.";
  document.getElementById("inspector-prompt").textContent = iter.prompt_text || "";

  const lorasWrap = document.getElementById("inspector-loras");
  const loras = iter.loras || {};
  const entries = Object.entries(loras);
  lorasWrap.innerHTML = entries.length
    ? entries.map(([k, v]) => `<span class="chip">${esc(k.split("/").pop())}: ${Number(v).toFixed(2)}</span>`).join("")
    : `<span class="chip">No LoRAs</span>`;

function renderMutationDiff(iter) {
  const card = document.getElementById("mutation-diff-card");
  const badgesEl = document.getElementById("mutation-diff-badges");
  const bodyEl = document.getElementById("mutation-diff-body");
  if (!card || !badgesEl || !bodyEl) return;
  const diff = iter?.mutation_diff;
  if (!diff) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  const badges = [
    `<span class="chip">Parent #${diff.parent_iter_id}</span>`,
    `<span class="chip ${diff.seed_same ? "synergy" : ""}">${diff.seed_same ? "Same Seed" : "New Seed"}${diff.seed_locked ? " (Locked)" : ""}</span>`,
  ];
  if (diff.steps_change) badges.push(`<span class="chip clash">Steps ${esc(diff.steps_change)}</span>`);
  if (diff.sampler_change) badges.push(`<span class="chip clash">Sampler ${esc(diff.sampler_change)}</span>`);
  badgesEl.innerHTML = badges.join("");

  const lines = [];
  const secList = diff.changed_sections || [];
  if (secList.length) {
    lines.push(
      `<div><strong>Prompt sections changed (${secList.length}):</strong> ${secList.map((s) => `<span class="mut-sec-pill">${esc(s)}</span>`).join("")}</div>`
    );
  } else {
    lines.push(`<div><strong>Prompt sections:</strong> unchanged</div>`);
  }

  const loraChips = [];
  for (const [k, w] of Object.entries(diff.loras_added || {})) {
    loraChips.push(`<span class="chip synergy">+ ${esc(k.split("/").pop())} @ ${Number(w).toFixed(2)}</span>`);
  }
  for (const k of diff.loras_removed || []) {
    loraChips.push(`<span class="chip clash">- ${esc(k.split("/").pop())}</span>`);
  }
  for (const [k, d] of Object.entries(diff.loras_weight_deltas || {})) {
    const sign = d.delta > 0 ? "+" : "";
    loraChips.push(`<span class="chip">${esc(k.split("/").pop())}: ${Number(d.from).toFixed(2)}→${Number(d.to).toFixed(2)} (${sign}${Number(d.delta).toFixed(2)})</span>`);
  }
  if (loraChips.length) {
    lines.push(`<div class="chip-wrap"><strong>LoRA changes:</strong> ${loraChips.join("")}</div>`);
  }
  if (diff.mutation_reason) {
    lines.push(`<div><strong>SLM Reason:</strong> ${esc(diff.mutation_reason)}</div>`);
  }
  if ((diff.guardrail_notes || []).length) {
    lines.push(`<div class="mut-clamp-note"><strong>Guardrails Applied:</strong> ${esc(diff.guardrail_notes.join(" · "))}</div>`);
  }
  bodyEl.innerHTML = lines.join("");
}

  document.getElementById("retrieved-recipes-json").textContent = JSON.stringify(iter.retrieval_audit || {}, null, 2);
  renderMutationDiff(iter);

  document.querySelectorAll(".film-thumb").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.id) === iter.id);
  });

  renderRawInspector();
}

function renderCampaignSummary(camp) {
  const bar = document.getElementById("campaign-summary-bar");
  if (!bar || !camp) return;
  bar.classList.remove("hidden");
  const plannerName = (camp.planner_model || "").split(/[\\/]/).pop() || "--";
  const vlmName = (camp.vlm_model || "").split(/[\\/]/).pop() || "--";
  const forkBadge = camp.forked_from_campaign_id
    ? `<span class="chip synergy">Forked from #${camp.forked_from_campaign_id}${camp.forked_from_iter_id ? ` · Frame #${camp.forked_from_iter_id}` : ""}</span>`
    : "";
  const liveBadge = camp.is_live
    ? `<span class="chip synergy">LIVE</span>`
    : `<span class="chip">${esc(camp.status)}</span>`;

  bar.innerHTML = `
    <div class="chip-wrap">
      ${liveBadge}
      ${forkBadge}
      <span class="chip">Domain: ${esc(camp.brief_domain)}</span>
      <span class="chip">Wave B=${camp.wave_size} × ${camp.max_waves} (target ${camp.target_images})</span>
      <span class="chip">Planner: ${esc(plannerName)}</span>
      <span class="chip">Critic: ${esc(vlmName)}</span>
    </div>
    ${camp.status_detail ? `<span class="subtitle">${esc(camp.status_detail)}</span>` : ""}
  `;
}

export async function loadCampaignIterations(campaignId) {
  const switching = activeCampaignId !== campaignId;
  activeCampaignId = campaignId;
  if (switching) selectedIterId = null;

  const sel = document.getElementById("sel-active-campaign");
  if (sel) sel.value = String(campaignId);
  document.querySelectorAll(".camp-item").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.id) === campaignId);
  });

  const data = await apiJson(`/api/campaigns/${campaignId}/iterations`);
  activeCampaignObj = data.campaign;
  currentIterations = data.iterations || [];
  document.getElementById("active-campaign-title").textContent = `${data.campaign.title} (#${campaignId} · ${data.campaign.status})`;
  renderCampaignSummary(data.campaign);
  renderPromoteBar(data.campaign);

  const stopBtn = document.getElementById("btn-campaign-stop");
  const pauseBtn = document.getElementById("btn-campaign-pause");
  const resumeBtn = document.getElementById("btn-campaign-resume");
  const isLiveCamp = Boolean(data.campaign.is_live);
  const canResumeDead = !isLiveCamp && data.campaign.mode !== "training_import" && currentIterations.length < Number(data.campaign.target_images || 0);
  if (stopBtn) {
    stopBtn.disabled = !["running", "paused", "queued"].includes(data.campaign.status) && !data.campaign.is_live;
  }
  if (pauseBtn) {
    pauseBtn.disabled = !isLiveCamp || data.campaign.status === "paused";
  }
  if (resumeBtn) {
    resumeBtn.disabled = !( (isLiveCamp && data.campaign.status === "paused") || canResumeDead );
    resumeBtn.title = canResumeDead
      ? `Restart this campaign from its last saved state (${currentIterations.length}/${data.campaign.target_images} rendered)`
      : "Resume a paused campaign";
  }
  const nudgeBtn = document.getElementById("btn-send-nudge");
  const steerBtn = document.getElementById("btn-steer-continue");
  const lockLbl = document.getElementById("lbl-steer-lock-seed");
  const varLbl = document.getElementById("lbl-steer-variants");
  const waveLbl = document.getElementById("lbl-steer-waves");
  if (nudgeBtn) {
    nudgeBtn.disabled = !isLiveCamp;
    nudgeBtn.classList.toggle("hidden", !isLiveCamp);
  }
  if (steerBtn) {
    steerBtn.disabled = isLiveCamp || !currentIterations.length;
    steerBtn.classList.toggle("hidden", isLiveCamp);
  }
  if (lockLbl) lockLbl.classList.toggle("hidden", isLiveCamp);
  if (varLbl) varLbl.classList.toggle("hidden", isLiveCamp);
  if (waveLbl) waveLbl.classList.toggle("hidden", isLiveCamp);
  syncStudioExtendButtonLabel();

  const strip = document.getElementById("lineage-filmstrip");
  await refreshJobBoard(campaignId);
  if (!currentIterations.length) {
    strip.innerHTML = `<div class="subtitle">No rendered frames yet for Campaign #${campaignId}.</div>`;
    clearFrameInspector();
    return;
  }

  strip.innerHTML = currentIterations
    .map((it) => `
      <div class="film-thumb ${it.id === selectedIterId ? "active" : ""}" data-id="${it.id}">
        <img src="/api/media/${it.id}/thumb" alt="iter ${it.id}" onerror="this.style.display='none'" />
        <span>#${it.id} Q${Math.round(Number(it.effective_q || 0) * 100)}</span>
      </div>`)
    .join("");

  strip.querySelectorAll(".film-thumb").forEach((el) => {
    el.addEventListener("click", () => {
      const found = currentIterations.find((x) => x.id === Number(el.dataset.id));
      if (found) selectIteration(found);
    });
  });

  const target = currentIterations.find((x) => x.id === selectedIterId) || currentIterations[currentIterations.length - 1];
  if (target) selectIteration(target);
}

async function refreshJobBoard(campaignId) {
  const card = document.getElementById("job-board-card");
  const sumEl = document.getElementById("job-board-summary");
  const stepperEl = document.getElementById("job-stage-stepper");
  const tbody = document.getElementById("job-queue-tbody");
  if (!card || !campaignId) return;

  try {
    const data = await apiJson(`/api/campaigns/${campaignId}/jobs`);
    const summary = data.summary || {};
    const jobs = data.jobs || [];
    const stages = data.stage_stepper || [];
    if (!jobs.length && summary.total === 0) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    if (sumEl) {
      sumEl.textContent = `${summary.done || 0}/${summary.total || 0} jobs · ${summary.pct_complete || 0}% · ETA ${summary.total_eta_human || "--"}`;
    }
    if (stepperEl) {
      stepperEl.innerHTML = stages
        .map((st) => `
          <div class="stage-step ${esc(st.status)}">
            <span>W${st.wave_index} · ${esc(st.label)}</span>
            <strong>${esc(st.count_label)}</strong>
          </div>`)
        .join("");
    }
    if (tbody) {
      tbody.innerHTML = jobs
        .map((j, idx) => {
          const durStr = j.elapsed_sec != null ? `${Number(j.elapsed_sec).toFixed(1)}s` : `~${Number(j.est_duration_sec || 0).toFixed(0)}s`;
          const etaStr = j.status === "done" ? "done" : (j.status === "running" || j.status === "queued" ? `${j.job_eta_human} (cum ${j.cumulative_eta_human})` : "--");
          const rawBtn = j.llm_call_id ? `<button type="button" class="btn-ghost btn-xs btn-job-raw" data-call-id="${j.llm_call_id}">Raw #${j.llm_call_id}</button>` : "";
          const frmBtn = j.iter_id ? `<button type="button" class="btn-ghost btn-xs btn-job-frame" data-iter-id="${j.iter_id}">Frame #${j.iter_id}</button>` : "";
          const errTitle = j.error_text ? `title="${esc(j.error_text)}"` : "";
          return `
            <tr ${errTitle}>
              <td>${idx + 1}</td>
              <td>W${j.wave_index}</td>
              <td>${esc(j.phase)}</td>
              <td><strong>${esc(j.title)}</strong> <span class="subtitle">${esc(j.target_label || "")}</span>${j.detail ? `<div class="subtitle">${esc(j.detail)}</div>` : ""}</td>
              <td><span class="job-status-pill ${esc(j.status)}">${esc(j.status)}</span></td>
              <td>${durStr}</td>
              <td>${esc(etaStr)}</td>
              <td><div class="btn-row">${rawBtn}${frmBtn}</div></td>
            </tr>`;
        })
        .join("");

      tbody.querySelectorAll(".btn-job-raw").forEach((btn) => {
        btn.addEventListener("click", () => {
          window.dispatchEvent(new CustomEvent("refiner:open-raw-call", { detail: { callId: Number(btn.dataset.callId) } }));
        });
      });
      tbody.querySelectorAll(".btn-job-frame").forEach((btn) => {
        btn.addEventListener("click", () => {
          const found = currentIterations.find((x) => x.id === Number(btn.dataset.iterId));
          if (found) selectIteration(found);
        });
      });
    }
  } catch {
    card.classList.add("hidden");
  }
}

function openForkModal(camp, iter = null) {
  if (!camp) {
    showToast("Select a campaign to fork first.");
    return;
  }
  forkSourceIterId = iter ? iter.id : null;
  document.getElementById("fork-source-info").textContent = iter
    ? `Forking Campaign #${camp.id} ("${camp.title}") branching from Frame #${iter.id} (${iter.lineage_id})`
    : `Cloning settings & brief(s) from Campaign #${camp.id} ("${camp.title}")`;
  document.getElementById("fork-title").value = iter
    ? `${camp.title} (Fork #${camp.id}·#${iter.id})`
    : `${camp.title} (Fork #${camp.id})`;
  document.getElementById("fork-briefs").value = iter?.brief ? iter.brief : (camp.briefs || []).join("\n");
  document.getElementById("fork-domain").value = camp.brief_domain || "general";
  document.getElementById("fork-mode").value = camp.mode || "batch_wave";
  document.getElementById("fork-wave-size").value = String(camp.wave_size || 10);
  document.getElementById("fork-max-waves").value = String(camp.max_waves || 2);
  document.getElementById("fork-target-images").value = String(camp.target_images || 10);

  const iterWrap = document.getElementById("fork-iter-options");
  if (iter) {
    iterWrap.classList.remove("hidden");
    document.getElementById("fork-iter-label").textContent =
      `Source Frame #${iter.id} · Seed=${iter.seed} · Q=${Math.round(Number(iter.effective_q || 0) * 100)}%`;
    document.getElementById("chk-fork-lock-seed").checked = true;
  } else {
    iterWrap.classList.add("hidden");
  }
  document.getElementById("fork-modal").classList.remove("hidden");
}

function resetNewCampaignForm() {
  document.getElementById("inp-title").value = "Krea 2 Refinement Run";
  document.getElementById("inp-briefs").value = "";
  for (const f of STRUCTURED_FIELD_DEFS) {
    briefFieldState[f.key] = { text: "", importance: f.defImp };
  }
  renderStructuredBriefFields();
  document.getElementById("inp-title").focus();
  showToast("Ready to configure a new campaign on the left panel.");
}

export async function refreshStudioView() {
  const data = await apiJson("/api/campaigns");
  const listEl = document.getElementById("campaign-list");
  const selEl = document.getElementById("sel-active-campaign");
  const camps = data.campaigns || [];
  appState.campaignsCache = camps;

  if (selEl) {
    selEl.innerHTML = camps.length
      ? camps
          .map((c) => {
            const best = c.best_q != null ? `${Math.round(c.best_q * 100)}%` : "--";
            const liveTag = c.is_live ? "[LIVE] " : "";
            const forkTag = c.forked_from_campaign_id ? ` [Fork #${c.forked_from_campaign_id}]` : "";
            return `<option value="${c.id}" ${c.id === activeCampaignId ? "selected" : ""}>${liveTag}#${c.id} ${esc(c.title)} (${esc(c.status)} · ${c.rendered_count}/${c.target_images} · best ${best})${forkTag}</option>`;
          })
          .join("")
      : `<option value="">No campaigns yet</option>`;
  }

  // Drop stale selections for deleted campaigns
  const validIds = new Set(camps.map((c) => c.id));
  for (const id of Array.from(selectedCampaignIds)) {
    if (!validIds.has(id)) selectedCampaignIds.delete(id);
  }

  if (!camps.length) {
    updateBulkDeleteControls([]);
    listEl.innerHTML = `<div class="subtitle">No campaigns yet. Enter a brief above and click Start Campaign.</div>`;
    clearFrameInspector();
    return;
  }

  const visibleCamps = camps.filter(matchesCampaignFilter);
  updateBulkDeleteControls(visibleCamps);

  if (!visibleCamps.length) {
    listEl.innerHTML = `<div class="subtitle">No campaigns match this filter (${camps.length} total).</div>`;
  } else {
    listEl.innerHTML = visibleCamps
      .map((c) => {
        const checked = selectedCampaignIds.has(c.id) ? "checked" : "";
        const diskBadge = formatBytes(c.disk_bytes || 0);
        return `
      <div class="camp-item ${c.id === activeCampaignId ? "active" : ""}" data-id="${c.id}">
        <div class="camp-item-top">
          <label class="camp-sel-wrap" title="Select for bulk delete">
            <input type="checkbox" class="chk-camp-sel" data-id="${c.id}" ${checked} ${c.is_live ? "disabled" : ""} />
            <strong>#${c.id} ${esc(c.title)}</strong>
          </label>
          <span class="chip ${c.is_live ? "synergy" : ""}">${esc(c.is_live ? "LIVE" : c.status)}</span>
        </div>
        <div class="camp-meta">
          <span>${esc(c.mode)} · ${esc(c.brief_domain)} · <span class="mono">${esc(diskBadge)}</span></span>
          <span>${c.rendered_count}/${c.target_images} imgs · best ${c.best_q != null ? Math.round(c.best_q * 100) + "%" : "--"}</span>
        </div>
        ${c.forked_from_campaign_id ? `<div class="subtitle">Forked from #${c.forked_from_campaign_id}${c.forked_from_iter_id ? ` (Frame #${c.forked_from_iter_id})` : ""}</div>` : ""}
        ${c.child_fork_count ? `<div class="subtitle">${c.child_fork_count} child fork(s)</div>` : ""}
        ${c.status_detail ? `<div class="subtitle">${esc(c.status_detail)}</div>` : ""}
        ${c.last_error ? `<div class="subtitle" style="color:#fca5a5">${esc(c.last_error)}</div>` : ""}
        <div class="camp-actions">
          <button type="button" class="btn-ghost btn-xs btn-card-fork" data-id="${c.id}">Fork</button>
          ${c.status === "running" || c.is_live ? `<button type="button" class="btn-danger btn-xs btn-card-stop" data-id="${c.id}">Stop</button>` : `<button type="button" class="btn-ghost btn-xs btn-card-delete" data-id="${c.id}" title="Delete campaign & run folder (keeps winners)">Delete</button>`}
        </div>
      </div>`;
      })
      .join("");
  }

  listEl.querySelectorAll(".camp-item").forEach((el) => {
    el.addEventListener("click", (e) => {
      if (e.target.closest("button") || e.target.closest("input") || e.target.closest("label.camp-sel-wrap")) return;
      loadCampaignIterations(Number(el.dataset.id));
    });
  });

  listEl.querySelectorAll(".chk-camp-sel").forEach((chk) => {
    chk.addEventListener("change", (e) => {
      e.stopPropagation();
      const cid = Number(chk.dataset.id);
      if (chk.checked) selectedCampaignIds.add(cid);
      else selectedCampaignIds.delete(cid);
      updateBulkDeleteControls(visibleCamps);
    });
  });

  listEl.querySelectorAll(".btn-card-fork").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const camp = camps.find((x) => x.id === Number(btn.dataset.id));
      openForkModal(camp, null);
    });
  });

  listEl.querySelectorAll(".btn-card-stop").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await stopCampaignById(Number(btn.dataset.id));
    });
  });

  listEl.querySelectorAll(".btn-card-delete").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await confirmAndDeleteCampaigns([Number(btn.dataset.id)], "campaign");
    });
  });

  if (activeCampaignId && camps.some((c) => c.id === activeCampaignId)) {
    await loadCampaignIterations(activeCampaignId);
  } else if (camps.length) {
    await loadCampaignIterations(camps[0].id);
  }
}

function inferNextPresetId(camp) {
  const curId = camp?.run_preset || "";
  const curObj = runPresets.find((p) => p.id === curId);
  if (curObj?.next_preset_id && runPresets.some((p) => p.id === curObj.next_preset_id)) {
    return curObj.next_preset_id;
  }
  const tgt = Number(camp?.target_images || 0);
  if (tgt <= 1) return "quick_test";
  if (tgt <= 5) return "standard_run";
  if (tgt <= 15) return "long_refinement";
  return "marathon_run";
}

function renderPromoteBar(camp) {
  const bar = document.getElementById("campaign-promote-bar");
  const nextBtn = document.getElementById("btn-promote-next");
  const sel = document.getElementById("sel-promote-target");
  if (!bar || !nextBtn || !sel) return;
  if (!camp || !runPresets.length) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  const nextId = inferNextPresetId(camp);
  const nextPreset = runPresets.find((p) => p.id === nextId) || runPresets[runPresets.length - 1];
  nextBtn.dataset.presetId = nextPreset.id;
  nextBtn.textContent = `Escalate → ${nextPreset.label}`;
  nextBtn.title = `Promote Campaign #${camp.id} (${selectedIterId ? `from Frame #${selectedIterId}` : "best frame"}) into ${nextPreset.label}`;

  sel.innerHTML = runPresets
    .map((p) => `<option value="${esc(p.id)}" ${p.id === nextPreset.id ? "selected" : ""}>${esc(p.label)} (${p.wave_size}x${p.max_waves}=${p.target_images}${p.skip_critic ? " · Fast" : ""})</option>`)
    .join("");
}

async function promoteActiveCampaign(targetPresetId) {
  if (!activeCampaignObj || !targetPresetId) return;
  const lockSeed = Boolean(document.getElementById("chk-promote-lock-seed")?.checked);
  const pinFrameLoras = Boolean(document.getElementById("chk-promote-pin-loras")?.checked);
  try {
    const res = await apiJson(`/api/campaigns/${activeCampaignObj.id}/promote`, {
      method: "POST",
      body: JSON.stringify({
        target_preset_id: targetPresetId,
        from_iter_id: selectedIterId || null,
        lock_seed: lockSeed,
        pin_frame_loras: pinFrameLoras,
        auto_start: true,
      }),
    });
    activeCampaignId = res.campaign_id;
    showToast(`Escalated to ${res.target_preset?.label || targetPresetId} as Campaign #${res.campaign_id}!`);
    await refreshStudioView();
    await refreshLiveStatus();
  } catch (err) {
    showToast(`Promote failed: ${err.message}`, 5000);
  }
}

function applyRunPreset(preset, silent = false) {
  if (!preset) return;
  activePresetId = preset.id;
  currentMode = preset.mode === "interactive" ? "interactive" : "batch_wave";
  document.querySelectorAll("#mode-switch .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === currentMode);
  });
  document.getElementById("inp-wave-size").value = String(preset.wave_size ?? 5);
  document.getElementById("inp-max-waves").value = String(preset.max_waves ?? 2);
  document.getElementById("inp-target-images").value = String(preset.target_images ?? 10);
  const vramSel = document.getElementById("sel-vram-mode");
  if (vramSel && preset.vram_mode) vramSel.value = preset.vram_mode;
  const skipChk = document.getElementById("chk-skip-critic");
  if (skipChk) skipChk.checked = Boolean(preset.skip_critic);
  const descEl = document.getElementById("run-preset-desc");
  if (descEl) {
    const modeTag = preset.mode === "interactive" ? "Live B=1" : `Batch ${preset.wave_size}x${preset.max_waves}`;
    const critTag = preset.skip_critic ? " · No Phase C (Fast)" : " · Full VLM Critic";
    descEl.textContent = `${preset.label} [${modeTag} = ${preset.target_images} img${critTag}] — ${preset.description || "Custom preset"}`;
  }
  document.querySelectorAll("#run-presets-pills .preset-pill").forEach((el) => {
    el.classList.toggle("active", el.dataset.presetId === activePresetId);
  });
  if (!silent) showToast(`Applied preset: ${preset.label}`, 2200);
}

function renderRunPresetsBar() {
  const wrap = document.getElementById("run-presets-pills");
  if (!wrap) return;
  wrap.innerHTML = runPresets
    .map((p) => {
      const delHtml = p.builtin ? "" : `<span class="preset-del" data-del-id="${esc(p.id)}" title="Delete custom preset">&times;</span>`;
      return `<button type="button" class="preset-pill ${p.id === activePresetId ? "active" : ""}" data-preset-id="${esc(p.id)}" title="${esc(p.description || p.label)}">${esc(p.label)}${delHtml}</button>`;
    })
    .join("");

  wrap.querySelectorAll(".preset-pill").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const delEl = e.target.closest?.(".preset-del");
      if (delEl) return;
      const found = runPresets.find((p) => p.id === btn.dataset.presetId);
      if (found) applyRunPreset(found);
    });
  });

  wrap.querySelectorAll(".preset-del").forEach((delBtn) => {
    delBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const pid = delBtn.dataset.delId;
      try {
        const res = await apiJson(`/api/run-presets/${encodeURIComponent(pid)}`, { method: "DELETE" });
        runPresets = res.run_presets || [];
        if (activePresetId === pid) activePresetId = runPresets[0]?.id || "";
        renderRunPresetsBar();
        if (activeCampaignObj) renderPromoteBar(activeCampaignObj);
        showToast(`Deleted custom preset "${pid}".`);
      } catch (err) {
        showToast(`Delete failed: ${err.message}`, 4500);
      }
    });
  });
}

async function loadRunPresets(applyDefault = false) {
  try {
    const res = await apiJson("/api/run-presets");
    runPresets = res.run_presets || [];
  } catch {
    runPresets = appState.health?.meta?.run_presets || [];
  }
  renderRunPresetsBar();
  if (applyDefault && runPresets.length) {
    const def = runPresets.find((p) => p.id === "standard_run") || runPresets[0];
    applyRunPreset(def, true);
  }
  if (activeCampaignObj) renderPromoteBar(activeCampaignObj);
}

export async function initStudioView() {
  const segBtns = document.querySelectorAll("#mode-switch .seg-btn");
  segBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentMode = btn.dataset.mode;
      activePresetId = "";
      segBtns.forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("inp-wave-size").value = currentMode === "interactive" ? "1" : "5";
      document.getElementById("inp-max-waves").value = currentMode === "interactive" ? "1" : "2";
      document.getElementById("inp-target-images").value = currentMode === "interactive" ? "1" : "10";
      renderRunPresetsBar();
    });
  });

  document.getElementById("btn-save-run-preset")?.addEventListener("click", async () => {
    const label = window.prompt("Name for this Run Preset (saved to active Settings Profile):", "My Custom Run");
    if (!label || !label.trim()) return;
    try {
      const res = await apiJson("/api/run-presets", {
        method: "POST",
        body: JSON.stringify({
          label: label.trim(),
          description: `Saved ${currentMode === "interactive" ? "Live" : "Batch"} preset`,
          mode: currentMode,
          wave_size: Number(document.getElementById("inp-wave-size").value || 5),
          max_waves: Number(document.getElementById("inp-max-waves").value || 2),
          target_images: Number(document.getElementById("inp-target-images").value || 10),
          vram_mode: document.getElementById("sel-vram-mode").value || "wave_ping_pong",
          skip_critic: Boolean(document.getElementById("chk-skip-critic")?.checked),
        }),
      });
      runPresets = res.run_presets || [];
      activePresetId = res.saved_preset?.id || activePresetId;
      renderRunPresetsBar();
      if (activeCampaignObj) renderPromoteBar(activeCampaignObj);
      showToast(`Saved run preset "${res.saved_preset?.label}" into profile "${res.active_profile}".`);
    } catch (err) {
      showToast(`Save preset failed: ${err.message}`, 4500);
    }
  });

  // Section 12: Collapsible LoRA Catalog Drawer & Brief Expand
  try {
    if (localStorage.getItem("refiner_loras_hidden") === "1") {
      setLorasHidden(true);
    } else {
      updateLoraToggleLabels();
    }
  } catch {
    updateLoraToggleLabels();
  }
  const toggleLoras = () => {
    const grid = document.getElementById("studio-grid");
    if (grid) setLorasHidden(!grid.classList.contains("loras-hidden"));
  };
  document.getElementById("btn-toggle-loras")?.addEventListener("click", toggleLoras);
  document.getElementById("btn-collapse-loras")?.addEventListener("click", () => setLorasHidden(true));
  document.getElementById("btn-open-loras-inline")?.addEventListener("click", toggleLoras);
  document.getElementById("btn-expand-brief")?.addEventListener("click", () => {
    const ta = document.getElementById("inp-briefs");
    const btn = document.getElementById("btn-expand-brief");
    if (!ta || !btn) return;
    const expanded = Number(ta.rows) >= 10;
    ta.rows = expanded ? 6 : 12;
    btn.textContent = expanded ? "Expand" : "Compact";
  });
  document.getElementById("sel-vram-mode")?.addEventListener("change", updateAdvancedRuntimeSummary);
  document.getElementById("sel-vlm-model")?.addEventListener("change", updateAdvancedRuntimeSummary);

  document.getElementById("btn-promote-next")?.addEventListener("click", () => {
    const pid = document.getElementById("btn-promote-next")?.dataset.presetId;
    if (pid) promoteActiveCampaign(pid);
  });
  document.getElementById("btn-promote-custom")?.addEventListener("click", () => {
    const pid = document.getElementById("sel-promote-target")?.value;
    if (pid) promoteActiveCampaign(pid);
  });

  const abSlider = document.getElementById("ab-slider");
  abSlider.addEventListener("input", () => {
    const pct = 100 - Number(abSlider.value);
    document.getElementById("ab-before-wrap").style.clipPath = `inset(0 ${pct}% 0 0)`;
  });
  document.getElementById("btn-toggle-ab-slider")?.addEventListener("click", () => {
    abSliderEnabled = !abSliderEnabled;
    const cur = currentIterations.find((x) => x.id === selectedIterId) || null;
    syncAbSliderUi(cur);
    if (abSliderEnabled && cur && !currentIterations.find((x) => x.id === cur.parent_iter_id)) {
      showToast("A/B Slider enabled (select a child frame with a parent to compare).");
    }
  });
  syncAbSliderUi(null);

  document.getElementById("inp-lora-search").addEventListener("input", renderLoraDrawer);
  document.getElementById("sel-lora-cat").addEventListener("change", renderLoraDrawer);
  document.getElementById("btn-sync-catalog").addEventListener("click", () => loadCatalog(true));
  document.getElementById("btn-refresh-campaigns").addEventListener("click", refreshStudioView);

  // Campaign switcher & New / Fork / Stop buttons
  document.getElementById("sel-active-campaign")?.addEventListener("change", (e) => {
    const cid = Number(e.target.value);
    if (cid) loadCampaignIterations(cid);
  });
  document.getElementById("btn-new-campaign")?.addEventListener("click", resetNewCampaignForm);
  document.getElementById("btn-new-campaign-top")?.addEventListener("click", resetNewCampaignForm);
  document.getElementById("btn-fork-campaign")?.addEventListener("click", () => openForkModal(activeCampaignObj, null));
  document.getElementById("btn-fork-iter")?.addEventListener("click", () => {
    const iter = currentIterations.find((x) => x.id === selectedIterId) || null;
    openForkModal(activeCampaignObj, iter);
  });
  document.getElementById("btn-campaign-stop")?.addEventListener("click", async () => {
    await stopCampaignById(activeCampaignId);
  });
  document.getElementById("btn-frame-learn")?.addEventListener("click", () => {
    const it = currentIterations.find((x) => x.id === selectedIterId);
    const hint = it ? `Feedback on Frame #${it.id} (${it.lineage_id}): ` : "";
    openSkillLearnModal({
      campaignId: activeCampaignId,
      iterIds: selectedIterId ? [selectedIterId] : [],
      defaultFeedback: hint,
    });
  });

  // Section 15: Campaign Trends & Send to Learn Skill
  let lastTrendsReport = null;
  document.getElementById("btn-close-trends")?.addEventListener("click", () => {
    document.getElementById("trends-card")?.classList.add("hidden");
  });
  document.getElementById("btn-trends-to-learn")?.addEventListener("click", () => {
    if (!lastTrendsReport) return;
    const evIds = [...(lastTrendsReport.good_iter_ids || []), ...(lastTrendsReport.bad_iter_ids || [])];
    openSkillLearnModal({
      campaignId: activeCampaignId,
      iterIds: evIds,
      defaultFeedback: lastTrendsReport.suggested_skill_feedback || "",
    });
  });
  document.getElementById("btn-campaign-trends")?.addEventListener("click", async () => {
    if (!activeCampaignId) return;
    const card = document.getElementById("trends-card");
    const pill = document.getElementById("trends-summary-pill");
    const body = document.getElementById("trends-body");
    if (!card || !body) return;
    try {
      const rep = await apiJson(`/api/campaigns/${activeCampaignId}/trends`);
      lastTrendsReport = rep;
      card.classList.remove("hidden");
      if (pill) pill.textContent = `${rep.total_frames} frames · ${rep.good_count} strong · ${rep.bad_count} weak`;
      const parts = [];
      if ((rep.burn_alerts || []).length) {
        parts.push(
          `<div class="mut-clamp-note"><strong>Burn / Overcook Alerts:</strong> ${rep.burn_alerts
            .map((b) => `${esc(b.short_name)} (good ~${b.avg_w_good ?? "?"} vs bad ~${b.avg_w_bad ?? "?"}, defect ${Math.round((b.defect_rate || 0) * 100)}%)`)
            .join(" · ")}</div>`
        );
      }
      if ((rep.top_defect_tags || []).length) {
        parts.push(
          `<div class="chip-wrap"><strong>Top Defects:</strong> ${rep.top_defect_tags
            .map((d) => `<span class="chip clash">${esc(d.tag)} (${d.count}x)</span>`)
            .join("")}</div>`
        );
      }
      if ((rep.lora_trends || []).length) {
        parts.push(
          `<div class="chip-wrap"><strong>LoRA Performance:</strong> ${rep.lora_trends
            .slice(0, 8)
            .map((l) => `<span class="chip ${l.burn_alert ? "clash" : l.avg_q >= 0.78 ? "synergy" : ""}">${esc(l.short_name)} Q=${Math.round(l.avg_q * 100)}% (n=${l.runs})</span>`)
            .join("")}</div>`
        );
      }
      parts.push(`<pre class="mono-pre" style="margin:4px 0 0">${esc(rep.suggested_skill_feedback || "")}</pre>`);
      body.innerHTML = parts.join("");
    } catch (err) {
      showToast(`Trends analysis failed: ${err.message}`, 4500);
    }
  });

  // Section 15: Training-Only Historical ComfyUI Archive Import Modal
  const trainModal = document.getElementById("training-import-modal");
  const closeTrainModal = () => trainModal?.classList.add("hidden");
  document.getElementById("btn-open-training-modal")?.addEventListener("click", () => {
    trainModal?.classList.remove("hidden");
  });
  document.getElementById("btn-close-training-modal")?.addEventListener("click", closeTrainModal);
  document.getElementById("btn-cancel-training")?.addEventListener("click", closeTrainModal);
  document.getElementById("btn-scan-training")?.addEventListener("click", async () => {
    const folder = document.getElementById("inp-train-folder")?.value.trim();
    const out = document.getElementById("training-scan-output");
    if (!folder) {
      showToast("Enter a ComfyUI PNG folder path first.");
      return;
    }
    if (out) {
      out.classList.remove("hidden");
      out.innerHTML = `<div class="subtitle">Scanning PNG metadata…</div>`;
    }
    try {
      const res = await apiJson("/api/training/scan", {
        method: "POST",
        body: JSON.stringify({
          folder,
          checkpoint_filter: document.getElementById("inp-train-ckpt-filter")?.value.trim() || "",
          recursive: Boolean(document.getElementById("chk-train-recursive")?.checked),
          max_images: Number(document.getElementById("inp-train-max")?.value || 50),
        }),
      });
      if (out) {
        const ckpts = Object.entries(res.checkpoint_counts || {})
          .map(([k, v]) => `<span class="chip">${esc(k.split("/").pop())}: ${v}</span>`)
          .join("");
        out.innerHTML = `
          <div><strong>Matched ${res.matched_count}</strong> of ${res.total_pngs_found} PNGs
            <span class="subtitle">(skipped: ${res.skipped_checkpoint_mismatch} other checkpoint, ${res.skipped_duplicate} duplicate, ${res.skipped_no_metadata} no metadata)</span>
          </div>
          ${ckpts ? `<div class="chip-wrap" style="margin-top:6px">${ckpts}</div>` : ""}
        `;
      }
    } catch (err) {
      if (out) out.innerHTML = `<div class="warn-box">${esc(err.message)}</div>`;
    }
  });
  document.getElementById("training-import-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const folder = document.getElementById("inp-train-folder")?.value.trim();
    if (!folder) return;
    try {
      const res = await apiJson("/api/training/import", {
        method: "POST",
        body: JSON.stringify({
          folder,
          brief_domain: document.getElementById("sel-train-domain")?.value || "general",
          checkpoint_filter: document.getElementById("inp-train-ckpt-filter")?.value.trim() || "",
          recursive: Boolean(document.getElementById("chk-train-recursive")?.checked),
          max_images: Number(document.getElementById("inp-train-max")?.value || 50),
          run_vlm_scoring: Boolean(document.getElementById("chk-train-score")?.checked),
          auto_start: true,
        }),
      });
      closeTrainModal();
      activeCampaignId = res.campaign_id;
      showToast(`Started Training Analysis #${res.campaign_id} (${res.matched_count} archive PNGs, 0 ComfyUI renders)!`);
      await refreshStudioView();
      await refreshLiveStatus();
    } catch (err) {
      showToast(`Training import failed: ${err.message}`, 5000);
    }
  });
  document.getElementById("btn-toggle-job-table")?.addEventListener("click", () => {
    const wrap = document.getElementById("job-queue-wrap");
    const btn = document.getElementById("btn-toggle-job-table");
    if (!wrap || !btn) return;
    wrap.classList.toggle("hidden");
    btn.textContent = wrap.classList.contains("hidden") ? "Show Jobs" : "Hide Jobs";
  });
  window.addEventListener("refiner:job-update", (ev) => {
    if (!ev.detail?.campaign_id || ev.detail.campaign_id === activeCampaignId) {
      refreshJobBoard(activeCampaignId);
    }
  });

  // Raw Inspector tabs & drawer toggle
  document.querySelectorAll("#raw-inspector-tabs .raw-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeRawTab = btn.dataset.rawTab;
      document.querySelectorAll("#raw-inspector-tabs .raw-tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      const drawer = document.getElementById("raw-inspector-drawer");
      if (drawer && !drawer.open) drawer.open = true;
      renderRawInspector();
    });
  });
  document.getElementById("raw-inspector-drawer")?.addEventListener("toggle", () => {
    renderRawInspector();
  });
  window.addEventListener("refiner:raw-trace-update", (ev) => {
    if (ev.detail?.campaign_id === activeCampaignId && activeRawTab === "live_wave") {
      renderRawInspector();
    }
  });

  // Fork modal handlers
  const forkModal = document.getElementById("fork-modal");
  document.getElementById("btn-close-fork-modal")?.addEventListener("click", () => forkModal.classList.add("hidden"));
  document.getElementById("btn-cancel-fork")?.addEventListener("click", () => forkModal.classList.add("hidden"));
  document.getElementById("fork-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!activeCampaignObj) return;
    const briefs = document.getElementById("fork-briefs").value.split("\n").map((s) => s.trim()).filter(Boolean);
    const payload = {
      title: document.getElementById("fork-title").value.trim(),
      briefs,
      brief_domain: document.getElementById("fork-domain").value,
      mode: document.getElementById("fork-mode").value,
      wave_size: Number(document.getElementById("fork-wave-size").value),
      max_waves: Number(document.getElementById("fork-max-waves").value),
      target_images: Number(document.getElementById("fork-target-images").value),
      from_iter_id: forkSourceIterId,
      lock_seed: Boolean(forkSourceIterId && document.getElementById("chk-fork-lock-seed").checked),
      auto_start: true,
    };
    try {
      const res = await apiJson(`/api/campaigns/${activeCampaignObj.id}/fork`, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      forkModal.classList.add("hidden");
      activeCampaignId = res.campaign_id;
      showToast(`Forked Campaign #${res.campaign_id} started!`);
      await refreshStudioView();
      await refreshLiveStatus();
    } catch (err) {
      if (String(err.message || "").startsWith("404:")) {
        // Fallback if older backend is still running prior to restart
        forkModal.classList.add("hidden");
        document.getElementById("inp-title").value = payload.title;
        document.getElementById("inp-briefs").value = briefs.join("\n");
        document.getElementById("sel-domain").value = payload.brief_domain;
        document.getElementById("inp-wave-size").value = String(payload.wave_size);
        document.getElementById("inp-max-waves").value = String(payload.max_waves);
        document.getElementById("inp-target-images").value = String(payload.target_images);
        showToast("Backend /fork unavailable until restart — pre-filled launcher form for you.", 4500);
      } else {
        showToast(`Fork failed: ${err.message}`, 5000);
      }
    }
  });

  // Populate Planner & Native Vision Critic GGUF dropdowns
  populateModelSelects();
  window.addEventListener("refiner:profile-activated", async (ev) => {
    populateModelSelects(ev.detail?.local_models || null);
    cachedSkillInfo = {};
    await loadRunPresets(false);
    await loadCatalog(false);
    renderRawInspector();
  });
  window.addEventListener("refiner:catalog-saved", async () => {
    await loadCatalog(false);
  });

  window.addEventListener("refiner:select-campaign", async (ev) => {
    const cid = Number(ev.detail?.campaignId || 0);
    if (!cid) return;
    activeCampaignId = cid;
    await refreshStudioView();
  });

  // Section 20: Campaign Manager filters, bulk delete & prune empty/failed
  document.querySelectorAll("#camp-status-filters .filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      campStatusFilter = btn.dataset.cfilter || "all";
      document.querySelectorAll("#camp-status-filters .filter-pill").forEach((b) => b.classList.toggle("active", b === btn));
      refreshStudioView();
    });
  });

  document.getElementById("chk-camp-select-all")?.addEventListener("change", (e) => {
    const camps = (appState.campaignsCache || []).filter(matchesCampaignFilter).filter((c) => !c.is_live);
    if (e.target.checked) camps.forEach((c) => selectedCampaignIds.add(c.id));
    else camps.forEach((c) => selectedCampaignIds.delete(c.id));
    refreshStudioView();
  });

  document.getElementById("btn-camp-bulk-delete")?.addEventListener("click", async () => {
    await confirmAndDeleteCampaigns(Array.from(selectedCampaignIds), "selected campaign");
  });

  document.getElementById("btn-camp-prune")?.addEventListener("click", async () => {
    await pruneEmptyAndFailedCampaigns();
  });

  document.getElementById("btn-campaign-pause").addEventListener("click", async () => {
    if (!activeCampaignId) return;
    try {
      await apiJson(`/api/campaigns/${activeCampaignId}/pause`, { method: "POST" });
      showToast(`Paused campaign #${activeCampaignId}.`);
      await refreshStudioView();
      await refreshLiveStatus();
    } catch (err) {
      showToast(`Pause failed: ${err.message}`, 4500);
    }
  });

  document.getElementById("btn-campaign-resume").addEventListener("click", async () => {
    if (!activeCampaignId) return;
    try {
      const res = await apiJson(`/api/campaigns/${activeCampaignId}/resume`, { method: "POST" });
      if (res.action === "restarted") {
        showToast(
          `Resumed campaign #${activeCampaignId} from Wave ${res.wave_index} (${res.rendered_count}/${res.target_images} rendered).`,
          5000
        );
      } else if (res.action === "already_running") {
        showToast(`Campaign #${activeCampaignId} is already running live.`);
      } else {
        showToast(`Resumed campaign #${activeCampaignId}.`);
      }
      await refreshStudioView();
      await refreshLiveStatus();
    } catch (err) {
      showToast(`Resume failed: ${err.message}`, 5000);
    }
  });

  document.getElementById("btn-send-nudge").addEventListener("click", async () => {
    const inp = document.getElementById("inp-nudge");
    if (!activeCampaignId || !inp.value.trim()) return;
    await apiJson(`/api/campaigns/${activeCampaignId}/nudge`, {
      method: "POST",
      body: JSON.stringify({ instruction: inp.value.trim() }),
    });
    inp.value = "";
    showToast("Steering nudge queued — next wave will apply it directly.");
  });

  async function triggerSteerContinue() {
    const inp = document.getElementById("inp-nudge");
    const steerBtn = document.getElementById("btn-steer-continue");
    const text = (inp?.value || "").trim();
    if (!activeCampaignId) {
      showToast("Select a campaign first.");
      return;
    }
    const lockSeed = Boolean(document.getElementById("chk-steer-lock-seed")?.checked ?? true);
    const variants = Math.max(1, Math.min(10, Number(document.getElementById("inp-steer-variants")?.value || 1)));
    const waves = Math.max(1, Math.min(20, Number(document.getElementById("inp-steer-waves")?.value || 1)));
    if (steerBtn) steerBtn.disabled = true;
    try {
      const res = await apiJson(`/api/campaigns/${activeCampaignId}/steer-continue`, {
        method: "POST",
        body: JSON.stringify({
          instruction: text,
          from_iter_id: selectedIterId || null,
          variants,
          waves,
          lock_seed: lockSeed,
          auto_start: true,
        }),
      });
      if (inp) inp.value = "";
      const span = res.waves > 1 ? `Waves ${res.wave_index}–${res.wave_index + res.waves - 1}` : `Wave ${res.wave_index}`;
      showToast(
        `Extending Campaign #${res.campaign_id} (${res.variants}×${res.waves} · ${span}) from Frame #${res.from_iter_id} (${res.seed_locked ? "Seed Locked" : "Reroll Seed"})!`,
        5000
      );
      await refreshStudioView();
      await refreshLiveStatus();
    } catch (err) {
      showToast(`Extend campaign error: ${err.message}`, 5000);
    } finally {
      if (steerBtn) steerBtn.disabled = false;
    }
  }

  document.getElementById("inp-steer-variants")?.addEventListener("input", syncStudioExtendButtonLabel);
  document.getElementById("inp-steer-variants")?.addEventListener("change", syncStudioExtendButtonLabel);
  document.getElementById("inp-steer-waves")?.addEventListener("input", syncStudioExtendButtonLabel);
  document.getElementById("inp-steer-waves")?.addEventListener("change", syncStudioExtendButtonLabel);
  syncStudioExtendButtonLabel();
  document.getElementById("btn-steer-continue")?.addEventListener("click", triggerSteerContinue);
  document.getElementById("inp-nudge")?.addEventListener("keydown", async (e) => {
    if (e.key !== "Enter") return;
    e.preventDefault();
    const steerBtn = document.getElementById("btn-steer-continue");
    const nudgeBtn = document.getElementById("btn-send-nudge");
    if (steerBtn && !steerBtn.classList.contains("hidden") && !steerBtn.disabled) {
      await triggerSteerContinue();
    } else if (nudgeBtn && !nudgeBtn.classList.contains("hidden") && !nudgeBtn.disabled) {
      nudgeBtn.click();
    }
  });

  document.getElementById("btn-promote-winner").addEventListener("click", async () => {
    if (!selectedIterId) return;
    try {
      const res = await apiJson(`/api/iterations/${selectedIterId}/promote`, { method: "POST" });
      showToast(`Promoted to winners: ${res.winner_path}`);
    } catch (err) {
      showToast(`Promote error: ${err.message}`);
    }
  });

  // Structured Field-Box Brief Composer controls
  renderStructuredBriefFields();
  document.querySelectorAll("#brief-mode-switch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setBriefMode(btn.dataset.bmode));
  });
  document.getElementById("btn-fields-fill-auto")?.addEventListener("click", () => {
    let filled = 0;
    for (const f of STRUCTURED_FIELD_DEFS) {
      if (!String(briefFieldState[f.key]?.text || "").trim()) {
        briefFieldState[f.key].text = "auto (planner decides)";
        briefFieldState[f.key].importance = 2;
        filled += 1;
      }
    }
    renderStructuredBriefFields();
    showToast(filled ? `Filled ${filled} blank field(s) with Auto (Flex i=2).` : "All fields already have text.");
  });
  document.getElementById("btn-fields-clear")?.addEventListener("click", () => {
    for (const f of STRUCTURED_FIELD_DEFS) {
      briefFieldState[f.key] = { text: "", importance: f.defImp };
    }
    renderStructuredBriefFields();
  });
  document.getElementById("btn-fields-from-frame")?.addEventListener("click", () => {
    const cur = currentIterations.find((x) => x.id === selectedIterId) || currentIterations[currentIterations.length - 1];
    if (!cur) {
      showToast("Select a rendered frame first.");
      return;
    }
    const sec = cur.sections || {};
    let copied = 0;
    for (const f of STRUCTURED_FIELD_DEFS) {
      const val = String(sec[f.key] || "").trim();
      if (val) {
        briefFieldState[f.key].text = val;
        copied += 1;
      } else {
        briefFieldState[f.key].text = "auto (planner decides)";
        briefFieldState[f.key].importance = 2;
      }
    }
    if (activeCampaignObj?.brief_constraints) {
      for (const f of STRUCTURED_FIELD_DEFS) {
        const imp = activeCampaignObj.brief_constraints[f.key]?.importance;
        if (imp != null && briefFieldState[f.key].text !== "auto (planner decides)") {
          briefFieldState[f.key].importance = Number(imp);
        }
      }
    }
    setBriefMode("structured");
    renderStructuredBriefFields();
    showToast(`Loaded ${copied} section(s) from Frame #${cur.id} into structured brief fields.`);
  });

  document.getElementById("campaign-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    let rawBriefs = [];
    let briefConstraints = {};
    if (briefMode === "structured") {
      const { missing, constraints } = collectStructuredBriefConstraints();
      if (missing.length) {
        showToast(`Fill all required fields (${missing.slice(0, 4).join(", ")}${missing.length > 4 ? "…" : ""}) or click 'Blanks → Auto'.`, 5000);
        const firstMissing = document.querySelector(".bfield-card.missing-req .bfield-input");
        firstMissing?.scrollIntoView({ behavior: "smooth", block: "center" });
        firstMissing?.focus();
        return;
      }
      briefConstraints = constraints;
    } else {
      rawBriefs = document.getElementById("inp-briefs").value.split("\n").map((s) => s.trim()).filter(Boolean);
      if (!rawBriefs.length) {
        showToast("Enter at least one scene brief first.");
        return;
      }
    }
    const submitBtn = e.target.querySelector('button[type="submit"]');
    if (submitBtn) submitBtn.disabled = true;
    try {
      const res = await apiJson("/api/campaigns", {
        method: "POST",
        body: JSON.stringify({
          title: document.getElementById("inp-title").value.trim() || "Refinement Run",
          mode: currentMode,
          brief_domain: document.getElementById("sel-domain").value,
          briefs: rawBriefs,
          brief_constraints: briefConstraints,
          wave_size: Number(document.getElementById("inp-wave-size").value),
          max_waves: Number(document.getElementById("inp-max-waves").value),
          target_images: Number(document.getElementById("inp-target-images").value),
          checkpoint: document.getElementById("sel-checkpoint").value,
          planner_model: document.getElementById("sel-planner-model").value,
          vlm_model: document.getElementById("sel-vlm-model").value,
          vram_mode: document.getElementById("sel-vram-mode").value,
          pinned_loras: Array.from(pinnedLoras),
          banned_loras: Array.from(bannedLoras),
          run_preset: activePresetId || "",
          skip_critic: Boolean(document.getElementById("chk-skip-critic")?.checked),
          mutation_guardrails: {
            lock_sampler_steps: Boolean(document.getElementById("chk-mut-lock-sampler")?.checked ?? true),
            bound_lora_deltas: Boolean(document.getElementById("chk-mut-bound-loras")?.checked ?? true),
            surgical_prompt_when_locked: Boolean(document.getElementById("chk-mut-surgical-prompt")?.checked ?? true),
          },
          auto_start: true,
        }),
      });
      activeCampaignId = res.campaign_id;
      showToast(`Launched Campaign #${res.campaign_id} -> ${res.run_dir}`);
      await refreshStudioView();
      await refreshLiveStatus();
    } catch (err) {
      showToast(`Launch failed: ${err.message}`, 5000);
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  await loadRunPresets(true);
  await loadCatalog(true);
  await refreshStudioView();
}
