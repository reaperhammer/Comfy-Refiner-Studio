import { apiJson, appState, showToast, switchToTab } from "./main.js";

let callsList = [];
let selectedCallId = null;

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderCallDetail(call) {
  const detail = document.getElementById("rawio-detail-body");
  if (!detail) return;
  if (!call) {
    detail.innerHTML = `<div class="ab-empty">Select any call on the left to inspect the exact wire JSON sent to <code>POST /v1/chat/completions</code>, raw <code>reasoning_content</code>, unprocessed <code>content</code>, and any errors/warnings.</div>`;
    return;
  }

  const warns = call.parse_warnings || [];
  const tokSec = call.tok_per_sec ? `${Number(call.tok_per_sec).toFixed(1)} t/s` : "--";
  const reqPretty = JSON.stringify(call.request_payload || {}, null, 2);
  const respPretty = JSON.stringify(call.response_payload || {}, null, 2);

  detail.innerHTML = `
    <div class="panel-head">
      <div class="head-badges">
        <h3>Call #${call.id} · ${esc(call.phase || "llm")}</h3>
        <span class="job-status-pill ${esc(call.status)}">${esc(call.status)}</span>
        ${call.campaign_id ? `<span class="chip">Campaign #${call.campaign_id}</span>` : ""}
        ${call.iter_id ? `<span class="chip">Frame #${call.iter_id}</span>` : ""}
      </div>
      <div class="btn-row">
        <button id="btn-copy-raw-content" type="button" class="btn-ghost btn-xs">Copy Raw Content</button>
        <a href="/api/llm-calls/${call.id}/download" target="_blank" class="btn-ghost btn-xs" style="text-decoration:none">Download Full JSON</a>
      </div>
    </div>

    <div class="chip-wrap">
      <span class="chip">Model: ${esc(call.model || "--")}</span>
      <span class="chip">HTTP: ${call.http_status ?? "--"}</span>
      <span class="chip">Finish: ${esc(call.finish_reason || "--")}</span>
      <span class="chip">Elapsed: ${Number(call.elapsed_sec || 0).toFixed(2)}s</span>
      <span class="chip">Speed: ${esc(tokSec)}</span>
      <span class="chip">Tokens: prompt=${call.prompt_tokens ?? "?"} comp=${call.completion_tokens ?? "?"}</span>
    </div>

    ${call.error_text ? `<div class="warn-box" style="border-color:var(--danger);color:#fecaca">Error: ${esc(call.error_text)}</div>` : ""}
    ${warns.length ? `<div class="warn-box">Parse Warnings: ${esc(warns.join(" · "))}</div>` : (!call.error_text ? `<div class="ok-box">Clean HTTP 200 &amp; JSON parse</div>` : "")}

    ${call.raw_reasoning ? `<div><h4>Raw Reasoning (<code>reasoning_content</code>)</h4><pre class="mono-pre tall">${esc(call.raw_reasoning)}</pre></div>` : ""}
    <div>
      <h4>Raw Unprocessed Output (<code>choices[0].message.content</code>)</h4>
      <pre class="mono-pre tall">${esc(call.raw_content || "(empty content)")}</pre>
    </div>

    <details open>
      <summary class="subtitle" style="cursor:pointer">Wire Request JSON Sent to <code>${esc(call.endpoint || "POST /v1/chat/completions")}</code></summary>
      <pre class="mono-pre tall">${esc(reqPretty)}</pre>
    </details>

    <details>
      <summary class="subtitle" style="cursor:pointer">Wire Response JSON Returned by <code>llama-server.exe</code></summary>
      <pre class="mono-pre tall">${esc(respPretty)}</pre>
    </details>
  `;

  document.getElementById("btn-copy-raw-content")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(call.raw_content || call.raw_reasoning || "");
      showToast("Copied raw LLM output to clipboard.");
    } catch {
      showToast("Clipboard copy blocked by browser.", 4000);
    }
  });
}

function renderCallList() {
  const listEl = document.getElementById("rawio-call-list");
  if (!listEl) return;
  if (!callsList.length) {
    listEl.innerHTML = `<div class="ab-empty">No recorded <code>llama.cpp</code> calls match this filter yet. Launch a campaign or run <strong>Learn Skill</strong> to inspect live wire I/O.</div>`;
    renderCallDetail(null);
    return;
  }

  listEl.innerHTML = callsList
    .map((c) => {
      const tokSec = c.tok_per_sec ? `${Number(c.tok_per_sec).toFixed(1)}t/s` : "--";
      const active = c.id === selectedCallId ? "active" : "";
      const errSnippet = c.error_text ? `<div class="subtitle" style="color:#fca5a5">${esc(c.error_text.slice(0, 110))}</div>` : "";
      return `
        <div class="rawio-call-item ${esc(c.status)} ${active}" data-call-id="${c.id}">
          <div class="camp-item-top">
            <strong>#${c.id} · ${esc(c.phase || "llm")}</strong>
            <span class="job-status-pill ${esc(c.status)}">${esc(c.status)}</span>
          </div>
          <div class="camp-meta">
            <span>${esc(c.model || "--")}</span>
            <span>${Number(c.elapsed_sec || 0).toFixed(1)}s · ${esc(tokSec)}</span>
          </div>
          <div class="camp-meta">
            <span>${c.campaign_id ? `Camp #${c.campaign_id}` : "Standalone"}${c.iter_id ? ` · Frame #${c.iter_id}` : ""}</span>
            <span>finish=${esc(c.finish_reason || "--")} · tok=${c.completion_tokens ?? "?"}</span>
          </div>
          ${errSnippet}
        </div>`;
    })
    .join("");

  listEl.querySelectorAll(".rawio-call-item").forEach((el) => {
    el.addEventListener("click", () => {
      selectedCallId = Number(el.dataset.callId);
      const found = callsList.find((x) => x.id === selectedCallId) || null;
      renderCallList();
      renderCallDetail(found);
    });
  });
}

async function renderRawIoSkillPanel() {
  const body = document.getElementById("rawio-skill-body");
  const domain = document.getElementById("sel-rawio-skill-domain")?.value || "general";
  if (!body) return;
  try {
    const sk = await apiJson(`/api/system/prompt-skill?brief_domain=${encodeURIComponent(domain)}`);
    const filesHtml = (sk.injected_files || [])
      .map((f) => `<span class="chip">${esc(f.role)}: ${esc(f.path.split(/[\\/]/).slice(-2).join("/"))} (${f.injected_chars}/${f.total_chars} chars${f.truncated ? " TRUNCATED" : ""})</span>`)
      .join("");
    body.innerHTML = `
      <div class="ok-box">${esc(sk.pipeline_usage || "")}</div>
      <div class="chip-wrap">${filesHtml}</div>
      <details>
        <summary class="subtitle" style="cursor:pointer">Exact Combined Excerpt Injected into Phase A System Prompt (${(sk.excerpt_text || "").length} chars)</summary>
        <pre class="mono-pre tall">${esc(sk.excerpt_text || "")}</pre>
      </details>
    `;
  } catch (err) {
    body.innerHTML = `<div class="warn-box">Skill injection info unavailable (${esc(err.message)}).</div>`;
  }
}

export async function refreshRawIoView(selectCallId = null) {
  const campSel = document.getElementById("sel-rawio-campaign");
  if (campSel && appState.campaignsCache) {
    const prev = campSel.value;
    campSel.innerHTML = `<option value="">All Campaigns</option>` + appState.campaignsCache
      .map((c) => `<option value="${c.id}" ${String(c.id) === String(prev) ? "selected" : ""}>#${c.id} ${esc(c.title)}</option>`)
      .join("");
  }

  const cid = document.getElementById("sel-rawio-campaign")?.value || "";
  const phase = document.getElementById("sel-rawio-phase")?.value || "";
  const status = document.getElementById("sel-rawio-status")?.value || "";
  const params = new URLSearchParams({ limit: "120" });
  if (cid) params.set("campaign_id", cid);
  if (phase) params.set("phase", phase);
  if (status) params.set("status", status);

  try {
    const res = await apiJson(`/api/llm-calls?${params.toString()}`);
    callsList = res.calls || [];
    const badge = document.getElementById("llm-calls-badge");
    const pill = document.getElementById("rawio-count-pill");
    if (badge && !cid && !phase && !status) badge.textContent = String(callsList.length);
    if (pill) pill.textContent = `${callsList.length} Calls`;

    if (selectCallId != null) {
      selectedCallId = Number(selectCallId);
    } else if (!callsList.some((x) => x.id === selectedCallId)) {
      selectedCallId = callsList.length ? callsList[0].id : null;
    }
    renderCallList();
    renderCallDetail(callsList.find((x) => x.id === selectedCallId) || null);
  } catch (err) {
    const listEl = document.getElementById("rawio-call-list");
    if (listEl) {
      listEl.innerHTML = `<div class="warn-box">Wire-level <code>/api/llm-calls</code> unavailable (${esc(err.message)}). Restart studio after any active run completes to enable live logging.</div>`;
    }
  }
}

export async function initRawIoView() {
  document.getElementById("sel-rawio-campaign")?.addEventListener("change", () => refreshRawIoView());
  document.getElementById("sel-rawio-phase")?.addEventListener("change", () => refreshRawIoView());
  document.getElementById("sel-rawio-status")?.addEventListener("change", () => refreshRawIoView());
  document.getElementById("btn-rawio-refresh")?.addEventListener("click", () => refreshRawIoView());

  document.getElementById("btn-rawio-toggle-skill")?.addEventListener("click", async () => {
    const panel = document.getElementById("rawio-skill-panel");
    if (!panel) return;
    panel.classList.toggle("hidden");
    if (!panel.classList.contains("hidden")) {
      await renderRawIoSkillPanel();
    }
  });
  document.getElementById("sel-rawio-skill-domain")?.addEventListener("change", renderRawIoSkillPanel);

  window.addEventListener("refiner:open-raw-call", async (ev) => {
    const callId = ev.detail?.callId ?? null;
    await switchToTab("rawio");
    await refreshRawIoView(callId);
  });

  await refreshRawIoView();
}
