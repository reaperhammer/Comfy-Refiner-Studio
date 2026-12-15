import { apiJson, appState, refreshHealth, showToast } from "./main.js";

let profilesData = null;

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function collectFormSettings() {
  const out = {};
  document.querySelectorAll("[data-prof-key]").forEach((el) => {
    const k = el.dataset.profKey;
    if (!k) return;
    out[k] = el.type === "number" ? Number(el.value) : el.value.trim();
  });
  return out;
}

function populateForm(prof) {
  if (!prof) return;
  document.getElementById("prof-name").value = prof.name || "default";
  document.getElementById("prof-desc").value = prof.description || "";
  const settings = prof.settings || {};
  document.querySelectorAll("[data-prof-key]").forEach((el) => {
    const k = el.dataset.profKey;
    if (k in settings && settings[k] != null) {
      el.value = String(settings[k]);
    }
  });
}

function renderValidation(checks = []) {
  const listEl = document.getElementById("profile-validation-list");
  const sumEl = document.getElementById("profile-val-summary");
  if (!listEl) return;

  if (!checks.length) {
    listEl.innerHTML = `<div class="subtitle">Click Validate Paths to check dependencies.</div>`;
    if (sumEl) {
      sumEl.textContent = "--";
      sumEl.className = "status-pill";
    }
    return;
  }

  const errCount = checks.filter((c) => c.severity === "error").length;
  const warnCount = checks.filter((c) => c.severity === "warn").length;
  const okCount = checks.filter((c) => c.severity === "ok").length;
  if (sumEl) {
    sumEl.textContent = errCount ? `${errCount} Error · ${warnCount} Warn` : warnCount ? `${okCount} OK · ${warnCount} Warn` : `All ${okCount} OK`;
    sumEl.className = `status-pill ${errCount ? "offline" : "online"}`;
  }

  listEl.innerHTML = checks
    .map((c) => `
      <div class="val-row ${esc(c.severity)}">
        <div class="val-top">
          <span>${esc(c.label)}</span>
          <span class="chip">${esc(c.category)} · ${esc(c.severity.toUpperCase())}</span>
        </div>
        <div>${esc(c.detail)}</div>
        ${c.path ? `<div class="val-path">${esc(c.path)}</div>` : ""}
      </div>`)
    .join("");
}

function renderProfileDropdown(data) {
  const sel = document.getElementById("sel-profile-list");
  const quickSel = document.getElementById("sel-quick-profile");
  const lbl = document.getElementById("active-profile-label");
  const active = data?.active_profile || "default";
  if (lbl) lbl.textContent = active;

  const list = data?.profiles || [];
  const optsHtml = list
    .map((p) => `<option value="${esc(p.name)}" ${p.name === active ? "selected" : ""}>${p.name === active ? "[ACTIVE] " : ""}${esc(p.display_name || p.name)}${p.description ? " — " + esc(p.description.slice(0, 40)) : ""}</option>`)
    .join("");
  if (sel) sel.innerHTML = optsHtml;
  if (quickSel) {
    quickSel.innerHTML = list.length
      ? list
          .map((p) => `<option value="${esc(p.name)}" ${p.name === active ? "selected" : ""}>${esc(p.display_name || p.name)}${p.name === active ? " (active)" : ""}</option>`)
          .join("")
      : `<option value="default">default</option>`;
  }
}

export async function syncQuickProfileBar(data = null) {
  try {
    const res = data || (await apiJson("/api/profiles?check_comfy=false"));
    profilesData = res;
    renderProfileDropdown(res);
  } catch {
    // Fallback if pre-restart backend is running
    const active = appState.health?.settings?.active_profile || "default";
    renderProfileDropdown({ active_profile: active, profiles: [{ name: active, display_name: active }] });
  }
}

async function activateProfileByName(name, openModalRefresh = true) {
  if (!name) return;
  const res = await apiJson(`/api/profiles/${encodeURIComponent(name)}/activate`, { method: "POST" });
  profilesData = res;
  renderProfileDropdown(res);
  if (openModalRefresh) {
    renderValidation(res.validation || []);
    if (res.activated) populateForm(res.activated);
  }
  await refreshHealth();
  window.dispatchEvent(new CustomEvent("refiner:profile-activated", { detail: res }));
  showToast(`Loaded settings profile "${res.active_profile}".`);
  return res;
}

export async function refreshProfilesModal(selectName = null) {
  try {
    const data = await apiJson("/api/profiles");
    profilesData = data;
    renderProfileDropdown(data);
    renderValidation(data.validation || []);
    const targetName = selectName || data.active_profile;
    const found = (data.profiles || []).find((p) => p.name === targetName) || (data.profiles || [])[0];
    if (found) populateForm(found);
  } catch (err) {
    const listEl = document.getElementById("profile-validation-list");
    if (listEl) {
      listEl.innerHTML = `<div class="warn-box">Profiles endpoint unavailable (${esc(err.message)}). Showing read-only runtime settings until studio restarts.</div>`;
    }
    const s = appState.health?.settings || {};
    populateForm({ name: s.active_profile || "default", description: "Active runtime snapshot", settings: s });
  }
}

async function saveCurrentProfile(activate = true) {
  const name = document.getElementById("prof-name").value.trim() || "default";
  const description = document.getElementById("prof-desc").value.trim();
  const settings = collectFormSettings();
  try {
    const res = await apiJson("/api/profiles", {
      method: "POST",
      body: JSON.stringify({ name, description, settings, activate }),
    });
    profilesData = res;
    renderProfileDropdown(res);
    renderValidation(res.validation || []);
    if (activate) {
      await refreshHealth();
      window.dispatchEvent(new CustomEvent("refiner:profile-activated", { detail: res }));
      showToast(`Saved & activated profile "${res.active_profile}".`);
    } else {
      showToast(`Saved profile "${name}".`);
    }
  } catch (err) {
    showToast(`Save profile failed: ${err.message}`, 5000);
  }
}

export function initProfilesModal() {
  const modal = document.getElementById("profiles-modal");
  if (!modal) return;

  document.getElementById("btn-open-profiles")?.addEventListener("click", async () => {
    modal.classList.remove("hidden");
    await refreshProfilesModal();
  });

  document.getElementById("btn-quick-edit-profile")?.addEventListener("click", async () => {
    const quickName = document.getElementById("sel-quick-profile")?.value || null;
    modal.classList.remove("hidden");
    await refreshProfilesModal(quickName);
  });

  document.getElementById("btn-quick-load-profile")?.addEventListener("click", async () => {
    const name = document.getElementById("sel-quick-profile")?.value;
    if (!name) return;
    try {
      await activateProfileByName(name, false);
    } catch (err) {
      showToast(`Load settings failed: ${err.message}`, 5000);
    }
  });

  document.getElementById("btn-close-profiles-modal")?.addEventListener("click", () => {
    modal.classList.add("hidden");
  });

  document.getElementById("sel-profile-list")?.addEventListener("change", (e) => {
    const p = (profilesData?.profiles || []).find((x) => x.name === e.target.value);
    if (p) populateForm(p);
  });

  document.getElementById("btn-profile-activate")?.addEventListener("click", async () => {
    const name = document.getElementById("sel-profile-list").value;
    if (!name) return;
    try {
      await activateProfileByName(name, true);
    } catch (err) {
      showToast(`Activate failed: ${err.message}`, 5000);
    }
  });

  document.getElementById("btn-profile-save-as")?.addEventListener("click", () => {
    const cur = document.getElementById("prof-name").value.trim() || "profile";
    document.getElementById("prof-name").value = `${cur}-copy`;
    document.getElementById("prof-name").focus();
    showToast("Edit the profile name & paths, then click Save & Activate.");
  });

  document.getElementById("btn-profile-validate")?.addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/profiles/validate", {
        method: "POST",
        body: JSON.stringify({ settings: collectFormSettings(), check_comfy: true }),
      });
      renderValidation(res.validation || []);
      showToast("Dependency paths validated.");
    } catch (err) {
      showToast(`Validation error: ${err.message}`, 5000);
    }
  });

  document.getElementById("btn-profile-save")?.addEventListener("click", () => saveCurrentProfile(false));
  document.getElementById("profile-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    await saveCurrentProfile(true);
  });

  document.getElementById("btn-profile-export")?.addEventListener("click", () => {
    const name = document.getElementById("sel-profile-list").value || document.getElementById("prof-name").value.trim() || "default";
    window.open(`/api/profiles/${encodeURIComponent(name)}/export`, "_blank");
  });

  const impInput = document.getElementById("profile-import-file");
  document.getElementById("btn-profile-import")?.addEventListener("click", () => impInput?.click());
  impInput?.addEventListener("change", async () => {
    const file = impInput.files?.[0];
    if (!file) return;
    try {
      const raw = JSON.parse(await file.text());
      const res = await apiJson("/api/profiles/import", {
        method: "POST",
        body: JSON.stringify({ profile_json: raw, activate: true }),
      });
      profilesData = res;
      renderProfileDropdown(res);
      renderValidation(res.validation || []);
      if (res.saved_profile) populateForm(res.saved_profile);
      await refreshHealth();
      window.dispatchEvent(new CustomEvent("refiner:profile-activated", { detail: res }));
      showToast(`Imported & activated profile "${res.active_profile}".`);
    } catch (err) {
      showToast(`Import failed: ${err.message}`, 5000);
    } finally {
      impInput.value = "";
    }
  });

  document.getElementById("btn-profile-delete")?.addEventListener("click", async () => {
    const name = document.getElementById("sel-profile-list").value;
    if (!name) return;
    try {
      const res = await apiJson(`/api/profiles/${encodeURIComponent(name)}`, { method: "DELETE" });
      profilesData = res;
      renderProfileDropdown(res);
      renderValidation(res.validation || []);
      const found = (res.profiles || []).find((p) => p.name === res.active_profile);
      if (found) populateForm(found);
      await refreshHealth();
      showToast(`Deleted profile "${name}".`);
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, 5000);
    }
  });
}
