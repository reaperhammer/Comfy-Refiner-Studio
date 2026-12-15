import { initStudioView, refreshStudioView } from "./studio_view.js";
import { initReviewView, refreshReviewQueue } from "./review_culling.js";
import { initTelemetryAndPolicy, refreshTelemetry, refreshPolicyAndAudit } from "./telemetry_math.js";
import { initProfilesModal, syncQuickProfileBar } from "./profiles_modal.js";
import { initRawIoView, refreshRawIoView } from "./raw_io_view.js";
import { initSkillLearnModal } from "./skill_learn_modal.js";
import { initLoraCatalogModal } from "./lora_catalog_modal.js";

export const appState = {
  health: null,
  catalog: null,
  activeTab: "studio",
  liveCampaignId: null,
  campaignsCache: [],
};

const liveState = {
  activeCampaignId: null,
  activityLog: [],
  liveEndpointSupported: true,
};

export function formatDuration(seconds) {
  if (seconds == null || Number.isNaN(Number(seconds))) return "--";
  const s = Math.max(0, Math.round(Number(seconds)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
}

export function showToast(msg, ms = 3200) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), ms);
}

export async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt.slice(0, 240)}`);
  }
  return res.json();
}

export async function stopCampaignById(cid) {
  if (!cid) return;
  const liveBtn = document.getElementById("btn-live-stop");
  const campBtn = document.getElementById("btn-campaign-stop");
  if (liveBtn) liveBtn.disabled = true;
  if (campBtn) campBtn.disabled = true;
  try {
    const res = await apiJson(`/api/campaigns/${cid}/cancel`, { method: "POST" });
    showToast(`Stop requested for Campaign #${cid} (${res.status || "cancelled"}).`, 4500);
    await refreshLiveStatus();
    await refreshStudioView();
    await refreshHealth();
  } catch (err) {
    showToast(`Stop error: ${err.message}`, 5000);
  } finally {
    if (liveBtn) liveBtn.disabled = false;
    if (campBtn) campBtn.disabled = false;
  }
}

function renderActivityDrawer(etaBreakdownText = "") {
  const countBtn = document.getElementById("btn-toggle-activity-log");
  const itemsEl = document.getElementById("live-activity-items");
  const brkEl = document.getElementById("live-eta-breakdown");
  if (countBtn) countBtn.textContent = `Activity Log (${liveState.activityLog.length})`;
  if (brkEl) brkEl.textContent = etaBreakdownText;
  if (!itemsEl) return;

  if (!liveState.activityLog.length) {
    itemsEl.innerHTML = `<div class="subtitle">No live events recorded yet for this session.</div>`;
    return;
  }
  itemsEl.innerHTML = liveState.activityLog
    .slice(-40)
    .reverse()
    .map((entry) => {
      const ts = String(entry.ts || "").replace("T", " ").replace("Z", "");
      const cls = entry.level === "error" ? "error" : entry.level === "warn" ? "warn" : "";
      const msg = String(entry.message || "").replace(/</g, "&lt;");
      return `<div class="activity-row ${cls}"><span class="activity-ts">[${ts}]</span><span>${msg}</span></div>`;
    })
    .join("");
}

function applyLiveBanner(snap) {
  const banner = document.getElementById("live-banner");
  const badgeEl = document.getElementById("live-campaign-badge");
  const procEl = document.getElementById("live-process-pill");
  const countersEl = document.getElementById("live-counters");
  const fillEl = document.getElementById("live-progress-fill");
  const drawer = document.getElementById("live-activity-log");

  if (!snap) {
    liveState.activeCampaignId = null;
    appState.liveCampaignId = null;
    banner?.classList.add("hidden");
    drawer?.classList.add("hidden");
    const actBtn = document.getElementById("btn-toggle-activity-log");
    if (actBtn) {
      actBtn.classList.remove("active");
      actBtn.setAttribute("aria-expanded", "false");
    }
    return;
  }

  liveState.activeCampaignId = Number(snap.campaign_id);
  appState.liveCampaignId = liveState.activeCampaignId;
  banner?.classList.remove("hidden");
  if (badgeEl) badgeEl.textContent = `#${snap.campaign_id} ${snap.title || ""}`.trim();
  if (procEl) procEl.textContent = snap.active_process || snap.phase || "Running";
  const waveStr = `Wave ${snap.wave_index || 1}/${snap.max_waves || "?"}`;
  const imgStr = `Img ${snap.rendered_total ?? 0}/${snap.target_images ?? "?"}`;
  const elapsedStr = `Elapsed ${formatDuration(snap.elapsed_seconds)}`;
  const etaStr = `ETA ${snap.eta_human || "--"}`;
  if (countersEl) countersEl.textContent = `${waveStr} · ${imgStr} · ${elapsedStr} · ${etaStr}`;
  if (fillEl) fillEl.style.width = `${Math.max(2, Math.min(100, Number(snap.overall_progress_pct || 5)))}%`;

  const avgNote = snap.avg_phase_a_sec
    ? `Avg/img: Plan ${snap.avg_phase_a_sec}s · Render ${snap.avg_phase_b_sec}s · Critic ${snap.avg_phase_c_sec}s`
    : "";
  renderActivityDrawer(avgNote);
}

export async function refreshLiveStatus() {
  if (liveState.liveEndpointSupported) {
    try {
      const res = await apiJson("/api/system/live-status");
      const activeIds = res.active_campaign_ids || [];
      if (activeIds.length) {
        const cid = activeIds[0];
        const snap = (res.campaigns || {})[String(cid)];
        liveState.activityLog = res.activity_log || [];
        applyLiveBanner(snap || { campaign_id: cid, active_process: "Running", phase: "running" });
      } else {
        applyLiveBanner(null);
      }
      return;
    } catch (err) {
      if (String(err.message || "").startsWith("404:")) {
        liveState.liveEndpointSupported = false;
      } else {
        return;
      }
    }
  }

  // Fallback for running server prior to restart (derives live banner from /api/campaigns + /api/health)
  try {
    const data = await apiJson("/api/campaigns");
    const camps = data.campaigns || [];
    appState.campaignsCache = camps;
    const running = camps.find((c) => c.status === "running");
    if (!running) {
      applyLiveBanner(null);
      return;
    }
    const createdMs = running.created_at ? Date.parse(running.created_at) : NaN;
    const elapsedSec = Number.isFinite(createdMs) ? Math.max(0, (Date.now() - createdMs) / 1000) : null;
    const llamaInfo = appState.health?.llama || {};
    const procLabel = running.status_detail || (llamaInfo.online ? `llama.cpp: ${llamaInfo.loaded_model}` : "Running");
    const rendered = Number(running.rendered_count || 0);
    const target = Math.max(1, Number(running.target_images || 1));
    const pct = Math.max(5, Math.min(99, Math.round((rendered / target) * 100)));
    liveState.activityLog = [
      {
        ts: new Date().toISOString().slice(0, 19) + "Z",
        level: "info",
        message: `${procLabel} (restart studio after run completes for full Phase/ETA telemetry)`,
      },
    ];
    applyLiveBanner({
      campaign_id: running.id,
      title: running.title,
      active_process: procLabel,
      wave_index: Math.min(running.max_waves || 1, Math.floor(rendered / Math.max(1, running.wave_size || 1)) + 1),
      max_waves: running.max_waves,
      rendered_total: rendered,
      target_images: target,
      elapsed_seconds: elapsedSec,
      eta_human: "avg/wave",
      overall_progress_pct: pct,
    });
  } catch {
    // ignore transient poll errors
  }
}

export async function refreshHealth(includeModels = true) {
  try {
    const h = await apiJson(`/api/health?include_models=${includeModels ? "true" : "false"}`);
    if (!includeModels && appState.health?.local_models && !h.local_models) {
      h.local_models = appState.health.local_models;
    }
    appState.health = h;

    const gpu = h.gpu || {};
    const pillGpu = document.getElementById("pill-gpu");
    if (gpu.available) {
      pillGpu.textContent = `GPU: ${(gpu.used_mb / 1024).toFixed(1)}/${(gpu.total_mb / 1024).toFixed(0)} GB`;
      pillGpu.className = "status-pill online";
    } else {
      pillGpu.textContent = "GPU: --";
    }

    const pillComfy = document.getElementById("pill-comfy");
    pillComfy.textContent = h.comfy?.online ? "ComfyUI :8188 OK" : "ComfyUI :8188 OFF";
    pillComfy.className = `status-pill ${h.comfy?.online ? "online" : "offline"}`;

    const pillLlama = document.getElementById("pill-llama");
    const ll = h.llama || {};
    if (!ll.binary_ok) {
      pillLlama.textContent = "llama.cpp Missing";
      pillLlama.className = "status-pill offline";
    } else if (ll.online) {
      pillLlama.textContent = `llama.cpp Active: ${ll.loaded_model}${ll.with_vision ? " (VL)" : ""}`;
      pillLlama.className = "status-pill online";
    } else {
      pillLlama.textContent = "llama.cpp Standby (0 VRAM)";
      pillLlama.className = "status-pill online";
    }

    const profLbl = document.getElementById("active-profile-label");
    if (profLbl && h.settings?.active_profile) {
      profLbl.textContent = h.settings.active_profile;
    }
  } catch (err) {
    console.warn("Health poll failed:", err);
  }
}

export async function switchToTab(target) {
  appState.activeTab = target;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));

  if (target === "studio") await refreshStudioView();
  if (target === "review") await refreshReviewQueue();
  if (target === "telemetry") await refreshTelemetry();
  if (target === "policy") await refreshPolicyAndAudit();
  if (target === "rawio") await refreshRawIoView();
}

function setupTabs() {
  const btns = document.querySelectorAll(".tab-btn");
  btns.forEach((btn) => {
    btn.addEventListener("click", () => switchToTab(btn.dataset.tab));
  });
}

function setupSSE() {
  const es = new EventSource("/api/events");
  es.onmessage = async (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "live_status") {
        applyLiveBanner(msg);
      } else if (msg.type === "activity_log") {
        liveState.activityLog.push(msg);
        if (liveState.activityLog.length > 80) liveState.activityLog.shift();
        renderActivityDrawer();
      } else if (msg.type === "llm_call_recorded") {
        const badge = document.getElementById("llm-calls-badge");
        if (badge) badge.textContent = String(Number(badge.textContent || 0) + 1);
        if (appState.activeTab === "rawio") await refreshRawIoView();
      } else if (msg.type === "job_update") {
        window.dispatchEvent(new CustomEvent("refiner:job-update", { detail: msg }));
      } else if (msg.type === "wave_phase") {
        applyLiveBanner({
          campaign_id: msg.campaign_id,
          active_process: `Wave ${msg.wave_index} · ${msg.phase}`,
          wave_index: msg.wave_index,
          overall_progress_pct: msg.phase === "phase_a_plan" ? 20 : msg.phase === "phase_b_render" ? 55 : 85,
        });
      } else if (msg.type === "render_progress") {
        const pct = Math.round((msg.step / Math.max(1, msg.max_steps)) * 100);
        const procEl = document.getElementById("live-process-pill");
        const fillEl = document.getElementById("live-progress-fill");
        document.getElementById("live-banner")?.classList.remove("hidden");
        if (procEl) procEl.textContent = `Phase B: Render ${msg.item_index}/${msg.item_total} · Step ${msg.step}/${msg.max_steps}`;
        if (fillEl) fillEl.style.width = `${pct}%`;
      } else if (msg.type === "raw_trace_update") {
        window.dispatchEvent(new CustomEvent("refiner:raw-trace-update", { detail: msg }));
      } else if (msg.type === "iteration_scored" || msg.type === "iteration_rendered" || msg.type === "campaign_started") {
        if (appState.activeTab === "studio") await refreshStudioView();
        if (appState.activeTab === "review") await refreshReviewQueue();
      } else if (msg.type === "campaign_finished") {
        applyLiveBanner(null);
        showToast(`Campaign #${msg.campaign_id} ${msg.status} (${msg.rendered ?? 0} images rendered).`);
        await refreshStudioView();
        await refreshReviewQueue();
      } else if (msg.type === "campaign_error") {
        applyLiveBanner(null);
        showToast(`Campaign #${msg.campaign_id} error: ${msg.error}`, 6000);
        await refreshStudioView();
      }
    } catch {
      // ignore keepalives
    }
  };
}

function setupPngInspectorModal() {
  const modal = document.getElementById("png-modal");
  const dropzone = document.getElementById("png-dropzone");
  const input = document.getElementById("png-file-input");
  const output = document.getElementById("png-inspect-output");

  document.getElementById("btn-inspect-png").addEventListener("click", () => modal.classList.remove("hidden"));
  document.getElementById("btn-close-png-modal").addEventListener("click", () => modal.classList.add("hidden"));
  dropzone.addEventListener("click", () => input.click());

  async function inspectFile(file) {
    if (!file) return;
    output.textContent = "Reading PNG metadata chunks...";
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/inspect-png", { method: "POST", body: fd });
      const data = await res.json();
      output.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      output.textContent = `Error: ${err.message}`;
    }
  }

  input.addEventListener("change", () => inspectFile(input.files?.[0]));
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    inspectFile(e.dataTransfer.files?.[0]);
  });
}

function setupHeaderActions() {
  document.getElementById("btn-free-vram").addEventListener("click", async () => {
    try {
      await apiJson("/api/system/free-vram", { method: "POST" });
      showToast("VRAM unload requested on llama-server & ComfyUI.");
      await refreshHealth();
    } catch (err) {
      showToast(`VRAM free error: ${err.message}`);
    }
  });

  document.getElementById("btn-toggle-activity-log")?.addEventListener("click", () => {
    const drawer = document.getElementById("live-activity-log");
    const btn = document.getElementById("btn-toggle-activity-log");
    if (!drawer) return;
    const isHidden = drawer.classList.toggle("hidden");
    btn?.classList.toggle("active", !isHidden);
    btn?.setAttribute("aria-expanded", String(!isHidden));
  });

  document.getElementById("btn-close-activity-log")?.addEventListener("click", () => {
    const drawer = document.getElementById("live-activity-log");
    const btn = document.getElementById("btn-toggle-activity-log");
    drawer?.classList.add("hidden");
    btn?.classList.remove("active");
    btn?.setAttribute("aria-expanded", "false");
  });

  document.getElementById("btn-live-raw-io")?.addEventListener("click", async () => {
    await switchToTab("rawio");
  });

  document.getElementById("btn-live-stop")?.addEventListener("click", async () => {
    await stopCampaignById(liveState.activeCampaignId);
  });

  window.addEventListener("refiner:switch-tab", async (ev) => {
    const tab = ev.detail?.tab;
    if (tab) await switchToTab(tab);
    if (ev.detail?.campaignId) {
      window.dispatchEvent(new CustomEvent("refiner:select-campaign", { detail: { campaignId: Number(ev.detail.campaignId) } }));
    }
    await refreshLiveStatus();
  });
}

async function boot() {
  if (window.__refinerStudioBooted) return;
  window.__refinerStudioBooted = true;
  setupTabs();
  setupHeaderActions();
  setupPngInspectorModal();
  initProfilesModal();
  initSkillLearnModal();
  initLoraCatalogModal();
  await refreshHealth(true);
  await syncQuickProfileBar();
  await initStudioView();
  await initReviewView();
  await initTelemetryAndPolicy();
  await initRawIoView();
  await refreshLiveStatus();
  setupSSE();
  setInterval(() => refreshHealth(false), 12000);
  setInterval(refreshLiveStatus, 3000);
}

boot();
