import { apiJson, showToast } from "./main.js";

let learnContext = { campaignId: null, iterIds: [] };
let lastProposedCallId = null;

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderDiff(diffText) {
  const pre = document.getElementById("learn-diff-view");
  if (!pre) return;
  const lines = String(diffText || "(No changes)").split("\n");
  pre.innerHTML = lines
    .map((ln) => {
      if (ln.startsWith("+++") || ln.startsWith("---") || ln.startsWith("@@")) {
        return `<span class="diff-line-hdr">${esc(ln)}</span>`;
      }
      if (ln.startsWith("+")) {
        return `<span class="diff-line-add">${esc(ln)}</span>`;
      }
      if (ln.startsWith("-")) {
        return `<span class="diff-line-del">${esc(ln)}</span>`;
      }
      return `<span>${esc(ln)}\n</span>`;
    })
    .join("");
}

function renderValidation(val) {
  const box = document.getElementById("learn-validation-box");
  const applyBtn = document.getElementById("btn-learn-apply");
  if (!box) return;
  const errs = val?.errors || [];
  const warns = val?.warnings || [];
  const parts = [];
  if (errs.length) {
    parts.push(`<div class="warn-box" style="border-color:var(--danger);color:#fecaca">Guardrail Errors (Apply Blocked):\n- ${esc(errs.join("\n- "))}</div>`);
  } else {
    parts.push(`<div class="ok-box">Guardrails Passed · First edit at char ${val?.first_diff_char_offset ?? 0} / ${val?.injection_budget ?? 26000} injected budget (${val?.within_injection_window ? "INSIDE active Phase A window" : "beyond truncation cap"})</div>`);
  }
  if (warns.length) {
    parts.push(`<div class="warn-box">${esc(warns.join(" · "))}</div>`);
  }
  box.innerHTML = parts.join("");
  if (applyBtn) applyBtn.disabled = !val?.valid;
}

function renderBackups(backups = []) {
  const listEl = document.getElementById("learn-backups-list");
  if (!listEl) return;
  if (!backups.length) {
    listEl.innerHTML = `<div class="subtitle">No backups saved yet. A backup is created automatically before every edit.</div>`;
    return;
  }
  listEl.innerHTML = backups
    .map((b) => `
      <div class="val-row ok">
        <div class="val-top">
          <span>${esc(b.target_rel)}</span>
          <button type="button" class="btn-ghost btn-xs btn-revert-skill" data-backup-id="${esc(b.backup_id)}">Revert</button>
        </div>
        <div class="subtitle">${esc(b.created_at)} · ${b.old_chars} &rarr; ${b.new_chars} chars</div>
        ${b.reason ? `<div class="subtitle">${esc(b.reason)}</div>` : ""}
      </div>`)
    .join("");

  listEl.querySelectorAll(".btn-revert-skill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const bid = btn.dataset.backupId;
      try {
        const res = await apiJson("/api/skill/learn/revert", {
          method: "POST",
          body: JSON.stringify({ backup_id: bid }),
        });
        showToast(`Reverted ${res.target_rel} from backup ${res.backup_id}.`);
        await loadSkillFiles();
      } catch (err) {
        showToast(`Revert failed: ${err.message}`, 5000);
      }
    });
  });
}

async function loadSkillFiles() {
  const sel = document.getElementById("sel-learn-file");
  try {
    const data = await apiJson("/api/skill/files");
    const files = data.files || [];
    if (sel) {
      sel.innerHTML = files
        .map((f) => `<option value="${esc(f.rel_path)}">${esc(f.rel_path)} (${f.chars} chars · budget ${f.injection_budget})</option>`)
        .join("");
    }
    renderBackups(data.backups || []);
  } catch (err) {
    if (sel) sel.innerHTML = `<option value="SKILL.md">SKILL.md</option>`;
    const bl = document.getElementById("learn-backups-list");
    if (bl) bl.innerHTML = `<div class="warn-box">Skill files endpoint unavailable (${esc(err.message)}).</div>`;
  }
}

export async function openSkillLearnModal({ campaignId = null, iterIds = [], defaultFeedback = "", targetRel = "SKILL.md" } = {}) {
  learnContext = { campaignId, iterIds };
  const modal = document.getElementById("learn-modal");
  if (!modal) return;
  modal.classList.remove("hidden");
  document.getElementById("learn-proposal-section")?.classList.add("hidden");
  document.getElementById("learn-status-text").textContent = "";
  if (defaultFeedback) {
    document.getElementById("inp-learn-feedback").value = defaultFeedback;
  }
  await loadSkillFiles();
  const sel = document.getElementById("sel-learn-file");
  if (sel && targetRel) {
    for (const opt of sel.options) {
      if (opt.value === targetRel) sel.value = targetRel;
    }
  }
}

export function initSkillLearnModal() {
  const modal = document.getElementById("learn-modal");
  if (!modal) return;

  document.getElementById("btn-close-learn-modal")?.addEventListener("click", () => modal.classList.add("hidden"));
  document.getElementById("btn-open-learn")?.addEventListener("click", () => openSkillLearnModal());

  document.getElementById("btn-learn-propose")?.addEventListener("click", async () => {
    const targetRel = document.getElementById("sel-learn-file").value || "SKILL.md";
    const feedback = document.getElementById("inp-learn-feedback").value.trim();
    if (feedback.length < 2) {
      showToast("Enter your preference or fix instruction first.");
      return;
    }
    const btn = document.getElementById("btn-learn-propose");
    const statusEl = document.getElementById("learn-status-text");
    btn.disabled = true;
    statusEl.textContent = "Asking local SLM (llama-server.exe) to propose a safe rule edit...";
    try {
      const res = await apiJson("/api/skill/learn/propose", {
        method: "POST",
        body: JSON.stringify({
          target_rel: targetRel,
          human_feedback: feedback,
          campaign_id: learnContext.campaignId,
          iter_ids: learnContext.iterIds,
          include_recent_rated: Boolean(document.getElementById("chk-learn-evidence").checked),
        }),
      });
      lastProposedCallId = res.llm_call_id || null;
      document.getElementById("learn-proposal-section")?.classList.remove("hidden");
      document.getElementById("learn-proposal-summary").textContent = res.summary || "Proposed Skill Update";
      document.getElementById("learn-proposal-rationale").textContent = res.rationale || "";
      const callChip = document.getElementById("learn-call-link");
      if (callChip) {
        callChip.textContent = lastProposedCallId ? `Raw Call #${lastProposedCallId}` : "SLM Proposal";
        callChip.style.cursor = lastProposedCallId ? "pointer" : "default";
      }
      renderValidation(res.validation);
      renderDiff(res.diff);
      document.getElementById("learn-proposed-text").value = res.proposed_text || "";
      renderBackups(res.backups || []);
      statusEl.textContent = "Proposal ready for your review.";
    } catch (err) {
      statusEl.textContent = `Proposal failed: ${err.message}`;
      showToast(`Learn propose failed: ${err.message}`, 5000);
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("learn-call-link")?.addEventListener("click", () => {
    if (!lastProposedCallId) return;
    modal.classList.add("hidden");
    window.dispatchEvent(new CustomEvent("refiner:open-raw-call", { detail: { callId: lastProposedCallId } }));
  });

  document.getElementById("btn-learn-apply")?.addEventListener("click", async () => {
    const targetRel = document.getElementById("sel-learn-file").value || "SKILL.md";
    const proposedContent = document.getElementById("learn-proposed-text").value;
    const reason = document.getElementById("learn-proposal-summary").textContent || "Human-approved skill update";
    try {
      const res = await apiJson("/api/skill/learn/apply", {
        method: "POST",
        body: JSON.stringify({
          target_rel: targetRel,
          proposed_content: proposedContent,
          reason,
        }),
      });
      renderBackups(res.backups || []);
      showToast(`Saved ${res.target_rel} (backup: ${res.backup_id}).`);
    } catch (err) {
      showToast(`Apply failed: ${err.message}`, 5000);
    }
  });
}
