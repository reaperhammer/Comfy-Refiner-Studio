import { apiJson, showToast } from "./main.js";

const CATS = ["char", "general", "insta_group", "sfw", "sliders", "system"];

let editorRows = [];
let dirty = new Map();
let selectedPath = "";
let focusPath = "";

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function currentRow(path) {
  const base = editorRows.find((r) => r.lora_path === path);
  if (!base) return null;
  const patch = dirty.get(path) || {};
  return { ...base, ...patch, triggers: patch.triggers ?? base.triggers };
}

function markDirty(path, patch) {
  const prev = dirty.get(path) || {};
  dirty.set(path, { ...prev, ...patch, lora_path: path });
  updateDirtyBadge();
}

function triggersToText(trigs) {
  return (trigs || []).join(", ");
}

function textToTriggers(text) {
  return String(text || "")
    .split(",")
    .map((t) => t.trim())
    .filter((t) => t && t.toLowerCase() !== "none");
}

function updateDirtyBadge() {
  const el = document.getElementById("lora-editor-dirty");
  const btn = document.getElementById("btn-lora-editor-save");
  const n = dirty.size;
  if (el) el.textContent = n ? `${n} unsaved` : "No unsaved changes";
  if (btn) btn.disabled = n === 0;
}

function filteredRows() {
  const q = (document.getElementById("inp-lora-editor-search")?.value || "").toLowerCase();
  const cat = document.getElementById("sel-lora-editor-cat")?.value || "all";
  return editorRows
    .map((r) => currentRow(r.lora_path))
    .filter((r) => {
      if (!r) return false;
      if (cat !== "all" && r.category !== cat) return false;
      if (!q) return true;
      const hay = `${r.lora_path} ${r.category} ${triggersToText(r.triggers)} ${r.notes} ${r.strength_raw}`.toLowerCase();
      return hay.includes(q);
    });
}

function renderTable() {
  const body = document.getElementById("lora-editor-tbody");
  if (!body) return;
  const rows = filteredRows();
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="6" class="subtitle">No matching LoRAs.</td></tr>`;
    return;
  }
  body.innerHTML = rows
    .map((r) => {
      const isSel = r.lora_path === selectedPath;
      const isDirty = dirty.has(r.lora_path);
      const chips = [
        r.has_override ? `<span class="chip">override</span>` : "",
        r.ignore ? `<span class="chip clash">ignored</span>` : "",
        isDirty ? `<span class="chip synergy">edited</span>` : "",
      ].join("");
      return `
        <tr class="lora-editor-row ${isSel ? "selected" : ""} ${isDirty ? "dirty" : ""} ${r.ignore ? "ignored" : ""}" data-path="${esc(r.lora_path)}">
          <td>
            <div class="lora-name">${esc(r.basename)}</div>
            <div class="subtitle" style="font-family:var(--mono);font-size:10.5px">${esc(r.lora_path)}</div>
            <div class="chip-wrap">${chips}</div>
          </td>
          <td>${esc(r.category)}</td>
          <td>${esc(r.strength_raw || "")}</td>
          <td>${esc(triggersToText(r.triggers) || "none")}</td>
          <td title="${esc(r.notes)}">${esc((r.notes || "").slice(0, 90))}${(r.notes || "").length > 90 ? "…" : ""}</td>
          <td>${r.ignore ? "yes" : ""}</td>
        </tr>`;
    })
    .join("");

  body.querySelectorAll(".lora-editor-row").forEach((tr) => {
    tr.addEventListener("click", () => selectRow(tr.dataset.path));
  });
}

function selectRow(path) {
  selectedPath = path;
  renderTable();
  const r = currentRow(path);
  const form = document.getElementById("lora-editor-form");
  const empty = document.getElementById("lora-editor-empty");
  if (!r || !form) return;
  form.classList.remove("hidden");
  empty?.classList.add("hidden");
  document.getElementById("lora-editor-path").textContent = r.lora_path;
  document.getElementById("sel-lora-editor-row-cat").value = CATS.includes(r.category) ? r.category : "general";
  document.getElementById("inp-lora-editor-strength").value = r.strength_raw || "";
  document.getElementById("inp-lora-editor-wmin").value = r.w_min ?? "";
  document.getElementById("inp-lora-editor-wprior").value = r.prior_w ?? "";
  document.getElementById("inp-lora-editor-wmax").value = r.w_max ?? "";
  document.getElementById("inp-lora-editor-triggers").value = triggersToText(r.triggers);
  document.getElementById("inp-lora-editor-notes").value = r.notes || "";
  document.getElementById("chk-lora-editor-ignore").checked = Boolean(r.ignore);
}

function applyFormToDirty() {
  if (!selectedPath) return;
  const cat = document.getElementById("sel-lora-editor-row-cat").value;
  const strength = document.getElementById("inp-lora-editor-strength").value.trim();
  const wMin = Number(document.getElementById("inp-lora-editor-wmin").value);
  const wPrior = Number(document.getElementById("inp-lora-editor-wprior").value);
  const wMax = Number(document.getElementById("inp-lora-editor-wmax").value);
  markDirty(selectedPath, {
    category: cat,
    strength_raw: strength,
    strength,
    triggers: textToTriggers(document.getElementById("inp-lora-editor-triggers").value),
    notes: document.getElementById("inp-lora-editor-notes").value,
    ignore: Boolean(document.getElementById("chk-lora-editor-ignore").checked),
    w_min: Number.isFinite(wMin) ? wMin : undefined,
    prior_w: Number.isFinite(wPrior) ? wPrior : undefined,
    w_max: Number.isFinite(wMax) ? wMax : undefined,
  });
  renderTable();
}

function formatStrengthFromBounds() {
  const cat = document.getElementById("sel-lora-editor-row-cat").value;
  const wMin = Number(document.getElementById("inp-lora-editor-wmin").value);
  const wMax = Number(document.getElementById("inp-lora-editor-wmax").value);
  const wPrior = Number(document.getElementById("inp-lora-editor-wprior").value);
  if (![wMin, wMax].every(Number.isFinite)) return;
  let cell;
  if (Math.abs(wMax - wMin) < 0.05 && Number.isFinite(wPrior)) cell = String(wPrior);
  else if (cat === "sliders") cell = `${wMin} to ${wMax}`;
  else cell = `${wMin}-${wMax}`;
  document.getElementById("inp-lora-editor-strength").value = cell;
  applyFormToDirty();
}

async function loadEditor() {
  const data = await apiJson("/api/catalog/editor");
  editorRows = data.rows || [];
  dirty = new Map();
  const meta = document.getElementById("lora-editor-meta");
  if (meta) {
    meta.innerHTML = `
      <span class="chip">${data.row_count || 0} LoRAs</span>
      <span class="chip">${data.override_count || 0} overrides</span>
      <span class="subtitle" title="${esc(data.md_path)}"><code>my-loras.md</code></span>
      <span class="subtitle" title="${esc(data.notes_path)}"><code>my_lora_notes.json</code></span>`;
  }
  updateDirtyBadge();
  const want = focusPath || selectedPath || editorRows[0]?.lora_path;
  selectedPath = want && editorRows.some((r) => r.lora_path === want) ? want : (editorRows[0]?.lora_path || "");
  renderTable();
  if (selectedPath) selectRow(selectedPath);
}

async function saveEditor() {
  if (!dirty.size) return;
  const edits = [...dirty.values()].map((p) => ({
    lora_path: p.lora_path,
    category: p.category,
    triggers: p.triggers,
    strength: p.strength || p.strength_raw,
    notes: p.notes,
    ignore: p.ignore,
  }));
  const btn = document.getElementById("btn-lora-editor-save");
  if (btn) btn.disabled = true;
  try {
    const res = await apiJson("/api/catalog/editor", {
      method: "PUT",
      body: JSON.stringify({ edits }),
    });
    editorRows = res.rows || [];
    dirty = new Map();
    updateDirtyBadge();
    renderTable();
    if (selectedPath) selectRow(selectedPath);
    showToast(`Saved ${res.saved_count} LoRA override(s) to my_lora_notes.json and rewrote my-loras.md.`);
    window.dispatchEvent(new CustomEvent("refiner:catalog-saved", { detail: res }));
  } catch (err) {
    showToast(`LoRA catalog save failed: ${err.message}`, 5000);
    updateDirtyBadge();
  }
}

export async function openLoraCatalogModal(loraPath = "") {
  const modal = document.getElementById("lora-catalog-modal");
  if (!modal) return;
  focusPath = String(loraPath || "").replace(/\\/g, "/");
  modal.classList.remove("hidden");
  try {
    await loadEditor();
  } catch (err) {
    showToast(`Failed to load LoRA catalog editor: ${err.message}`, 5000);
  }
}

export function initLoraCatalogModal() {
  const modal = document.getElementById("lora-catalog-modal");
  if (!modal) return;
  document.getElementById("btn-open-lora-editor")?.addEventListener("click", () => openLoraCatalogModal());
  document.getElementById("btn-close-lora-editor")?.addEventListener("click", () => modal.classList.add("hidden"));
  document.getElementById("btn-lora-editor-reload")?.addEventListener("click", () => loadEditor().catch((err) => showToast(err.message, 4000)));
  document.getElementById("btn-lora-editor-save")?.addEventListener("click", saveEditor);
  document.getElementById("inp-lora-editor-search")?.addEventListener("input", renderTable);
  document.getElementById("sel-lora-editor-cat")?.addEventListener("change", renderTable);

  ["sel-lora-editor-row-cat", "inp-lora-editor-strength", "inp-lora-editor-triggers", "inp-lora-editor-notes", "chk-lora-editor-ignore"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", applyFormToDirty);
    document.getElementById(id)?.addEventListener("input", applyFormToDirty);
  });
  ["inp-lora-editor-wmin", "inp-lora-editor-wprior", "inp-lora-editor-wmax"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", formatStrengthFromBounds);
  });
  document.getElementById("btn-lora-editor-apply-range")?.addEventListener("click", formatStrengthFromBounds);

  modal.addEventListener("click", (ev) => {
    if (ev.target === modal) modal.classList.add("hidden");
  });
}
