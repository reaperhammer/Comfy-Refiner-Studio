import { apiJson, appState, showToast } from "./main.js";
import { renderRubricBars } from "./studio_view.js";
import { openSkillLearnModal } from "./skill_learn_modal.js";

const TAG_ORDER = [
  { key: "wrong-subject", hotkey: "U", label: "Wrong Subject", kind: "defect" },
  { key: "ugly-face", hotkey: "F", label: "Ugly Face", kind: "defect" },
  { key: "extra-limbs", hotkey: "E", label: "Extra Limbs", kind: "defect" },
  { key: "missing-fingers", hotkey: "M", label: "Missing Fingers", kind: "defect" },
  { key: "missing-limbs", hotkey: "X", label: "Missing Limbs", kind: "defect" },
  { key: "wrong-action", hotkey: "W", label: "Wrong Action", kind: "defect" },
  { key: "overcooked-lora", hotkey: "L", label: "Overcooked LoRA", kind: "defect" },
  { key: "plastic-skin", hotkey: "S", label: "Plastic Skin", kind: "defect" },
  { key: "great-pose", hotkey: "P", label: "Great Pose", kind: "praise" },
  { key: "off-prompt-good", hotkey: "O", label: "Off-Prompt Good", kind: "praise" },
  { key: "keep-seed-refine", hotkey: "K", label: "Keep Seed & Refine", kind: "control" },
];

const ADHERENCE_LEVELS = [
  { val: 0, key: "miss", hotkey: "Z", label: "Miss" },
  { val: 1, key: "partial", hotkey: "C", label: "Partial" },
  { val: 2, key: "hit", hotkey: "V", label: "Hit" },
];
const HOTKEY_TO_ADHERENCE = { z: 0, c: 1, v: 2 };
const ADHERENCE_LABELS = { 0: "Miss", 1: "Partial", 2: "Hit" };

const HOTKEY_TO_TAG = Object.fromEntries(TAG_ORDER.map((t) => [t.hotkey.toLowerCase(), t.key]));
const PROMPT_SECTIONS = ["subject", "outfit", "pose", "action", "scenery", "camera", "lighting", "expression", "style"];

let queueItems = [];
let activeFilter = "unreviewed";
let viewMode = "loupe";
let loupeIndex = 0;
let showParentOverlay = false;
let reviewCampaignId = "";
let loupeRenderToken = 0;
let feedbackMode = "critique"; // "critique" | "pivot"
const pivotSectionState = {}; // section -> "" | "keep" | "change"
let pivotLockSeedUserTouched = false;

// Map<iter_id, { human_rating: number|null, human_adherence: number|null, tags: Set<string>, human_notes: string }>
const stagedReviews = new Map();

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function getDraft(item) {
  if (!stagedReviews.has(item.id)) {
    return {
      human_rating: item.human_rating ?? null,
      human_adherence: item.human_adherence ?? null,
      tags: new Set(item.tags || []),
      human_notes: item.human_notes || "",
    };
  }
  return stagedReviews.get(item.id);
}

function ensureStaged(item) {
  if (!stagedReviews.has(item.id)) {
    stagedReviews.set(item.id, {
      human_rating: item.human_rating ?? null,
      human_adherence: item.human_adherence ?? null,
      tags: new Set(item.tags || []),
      human_notes: item.human_notes || "",
    });
  }
  updateStagedBadge();
  return stagedReviews.get(item.id);
}

function updateStagedBadge() {
  const n = stagedReviews.size;
  document.getElementById("pending-review-count").textContent = `${n} Staged`;
  document.getElementById("btn-submit-reviews").disabled = n === 0;
  document.getElementById("btn-launch-next-round").disabled = n === 0;
}

function loadLoupeImage(targetEl, otherEl, url, frameLabel) {
  const loadingEl = document.getElementById("loupe-loading");
  const errorEl = document.getElementById("loupe-error");
  const tok = ++loupeRenderToken;

  otherEl.classList.add("hidden");
  if (errorEl) {
    errorEl.classList.add("hidden");
    errorEl.innerHTML = "";
  }

  if (!url) {
    targetEl.classList.add("hidden");
    loadingEl?.classList.add("hidden");
    if (errorEl) {
      errorEl.textContent = `No image available for ${frameLabel}.`;
      errorEl.classList.remove("hidden");
    }
    return;
  }

  if (targetEl.dataset.loadedUrl === url && targetEl.complete && targetEl.naturalWidth > 0) {
    loadingEl?.classList.add("hidden");
    targetEl.classList.remove("hidden");
    return;
  }

  // Hide previous frame bitmap immediately so prompt and image never visually desync
  targetEl.classList.add("hidden");
  if (loadingEl) {
    loadingEl.textContent = `Loading ${frameLabel}...`;
    loadingEl.classList.remove("hidden");
  }

  targetEl.onload = () => {
    if (tok !== loupeRenderToken) return;
    targetEl.dataset.loadedUrl = url;
    loadingEl?.classList.add("hidden");
    errorEl?.classList.add("hidden");
    targetEl.classList.remove("hidden");
  };
  targetEl.onerror = () => {
    if (tok !== loupeRenderToken) return;
    targetEl.dataset.loadedUrl = "";
    targetEl.classList.add("hidden");
    loadingEl?.classList.add("hidden");
    if (errorEl) {
      errorEl.innerHTML = `<span>Failed to load ${esc(frameLabel)}.</span> <button type="button" class="btn-ghost btn-xs" id="btn-loupe-retry">Retry</button>`;
      errorEl.classList.remove("hidden");
      document.getElementById("btn-loupe-retry")?.addEventListener("click", () => {
        const sep = url.includes("?") ? "&" : "?";
        loadLoupeImage(targetEl, otherEl, `${url}${sep}_r=${Date.now()}`, frameLabel);
      });
    }
  };
  targetEl.src = url;
}

function renderLoupe() {
  const emptyEl = document.getElementById("loupe-empty");
  const loadingEl = document.getElementById("loupe-loading");
  const errorEl = document.getElementById("loupe-error");
  const seqEl = document.getElementById("loupe-seq-strip");
  const imgEl = document.getElementById("loupe-img");
  const parentEl = document.getElementById("loupe-parent-img");
  const counterEl = document.getElementById("loupe-counter");
  const abBtn = document.getElementById("btn-loupe-ab");
  const ratingStatusEl = document.getElementById("loupe-rating-status");

  if (!queueItems.length) {
    loupeRenderToken += 1;
    counterEl.textContent = "0 / 0";
    emptyEl.classList.remove("hidden");
    loadingEl?.classList.add("hidden");
    errorEl?.classList.add("hidden");
    imgEl.classList.add("hidden");
    parentEl.classList.add("hidden");
    if (seqEl) seqEl.innerHTML = "";
    if (abBtn) {
      abBtn.disabled = true;
      abBtn.classList.remove("active");
      abBtn.textContent = "Toggle Parent A/B (Space)";
    }
    if (ratingStatusEl) ratingStatusEl.textContent = "Unrated";
    document.getElementById("loupe-brief-text").textContent = "No frames match this filter.";
    document.getElementById("loupe-full-prompt").textContent = "Select or render a frame to inspect its full 9-section prompt.";
    document.getElementById("loupe-loras-chips").innerHTML = "";
    document.getElementById("loupe-params-line").textContent = "";
    document.getElementById("loupe-critique-text").textContent = "";
    document.getElementById("loupe-rating-strip").innerHTML = "";
    const adhStrip = document.getElementById("loupe-adherence-strip");
    if (adhStrip) adhStrip.innerHTML = "";
    const adhStatus = document.getElementById("loupe-adherence-status");
    if (adhStatus) adhStatus.textContent = "Unset";
    const splitPills = document.getElementById("loupe-split-pills");
    if (splitPills) splitPills.innerHTML = "";
    document.getElementById("loupe-tag-strip").innerHTML = "";
    return;
  }

  loupeIndex = Math.max(0, Math.min(queueItems.length - 1, loupeIndex));
  const item = queueItems[loupeIndex];
  const draft = getDraft(item);

  counterEl.textContent = `${loupeIndex + 1} / ${queueItems.length}  (#${item.id})`;
  emptyEl.classList.add("hidden");

  if (seqEl) {
    seqEl.innerHTML = queueItems
      .map((qItem, idx) => {
        const qDraft = getDraft(qItem);
        const cls = [
          "seq-btn",
          idx === loupeIndex ? "active" : "",
          qDraft.human_rating != null ? "rated" : "",
        ]
          .filter(Boolean)
          .join(" ");
        return `<button type="button" class="${cls}" data-seq-idx="${idx}" title="Frame ${idx + 1} (#${qItem.id} · ${esc(qItem.lineage_id)})">${idx + 1}</button>`;
      })
      .join("");
    seqEl.querySelectorAll(".seq-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        loupeIndex = Number(btn.dataset.seqIdx);
        showParentOverlay = false;
        renderLoupe();
      });
    });
    seqEl.querySelector(".seq-btn.active")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  const hasParent = Boolean(item.parent_thumb_url);
  if (abBtn) {
    abBtn.disabled = !hasParent;
    abBtn.classList.toggle("active", Boolean(showParentOverlay && hasParent));
    abBtn.textContent = showParentOverlay && hasParent ? "Showing Parent (Space)" : "Toggle Parent A/B (Space)";
    abBtn.title = hasParent ? "Compare with parent frame (Space)" : "This frame has no parent frame";
  }

  if (showParentOverlay && hasParent) {
    loadLoupeImage(parentEl, imgEl, item.parent_thumb_url, `Parent of #${item.id}`);
  } else {
    showParentOverlay = false;
    const frameUrl = item.thumb_url || item.image_url || "";
    loadLoupeImage(imgEl, parentEl, frameUrl, `Frame #${item.id}`);
  }

  if (ratingStatusEl) {
    ratingStatusEl.textContent = draft.human_rating != null ? `Rated ${draft.human_rating}/10` : "Unrated";
  }

  // Side-by-side Full 9-Section Prompt & Config (R3)
  document.getElementById("loupe-meta-badge").textContent =
    `${item.lineage_id} · i${item.iter_index} · VLM ${Math.round(Number(item.vlm_utility || 0) * 100)}%`;
  document.getElementById("loupe-brief-text").textContent = item.brief || "";
  document.getElementById("loupe-full-prompt").textContent = item.prompt_text || "(empty prompt)";

  const loras = Object.entries(item.loras || {});
  document.getElementById("loupe-loras-chips").innerHTML = loras.length
    ? loras.map(([k, v]) => `<span class="chip">${esc(k.split("/").pop())}: ${Number(v).toFixed(2)}</span>`).join("")
    : `<span class="chip">No LoRAs</span>`;

  document.getElementById("loupe-params-line").textContent =
    `ckpt: ${(item.checkpoint || "").split("/").pop()} | ${item.width}x${item.height} | steps=${item.steps} cfg=${item.cfg} | ${item.sampler}/${item.scheduler} | seed=${item.seed} (${item.seed_locked ? "LOCKED" : "REROLL"})`;

  renderRubricBars(document.getElementById("loupe-rubric-mini"), item.rubric);
  const splitPillsEl = document.getElementById("loupe-split-pills");
  if (splitPillsEl) {
    const adhPct = item.vlm_adherence != null ? `${Math.round(Number(item.vlm_adherence) * 100)}%` : "--";
    const aesPct = item.vlm_aesthetic != null ? `${Math.round(Number(item.vlm_aesthetic) * 100)}%` : "--";
    splitPillsEl.innerHTML =
      `<span class="split-pill adh" title="VLM Prompt Fit sub-score">Fit ${adhPct}</span>` +
      `<span class="split-pill aes" title="VLM Aesthetic & Craft sub-score">Aesthetic ${aesPct}</span>`;
  }
  document.getElementById("loupe-critique-text").textContent = item.vlm_critique || "No VLM critique recorded.";

  // 1-10 Aesthetic / Visual Rating strip
  const ratingEl = document.getElementById("loupe-rating-strip");
  ratingEl.innerHTML = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    .map((n) => {
      const cls = n >= 9 ? "high" : n <= 4 ? "low" : "";
      const active = draft.human_rating === n ? "active" : "";
      return `<button type="button" class="rate-btn ${cls} ${active}" data-rate="${n}">${n}</button>`;
    })
    .join("");

  ratingEl.querySelectorAll(".rate-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyRating(item, Number(btn.dataset.rate)));
  });

  // Option B: 3-step Prompt Fit strip (Miss / Partial / Hit)
  const adhEl = document.getElementById("loupe-adherence-strip");
  const adhStatusEl = document.getElementById("loupe-adherence-status");
  if (adhStatusEl) {
    adhStatusEl.textContent = draft.human_adherence != null ? `Fit: ${ADHERENCE_LABELS[draft.human_adherence]}` : "Unset (optional)";
  }
  if (adhEl) {
    adhEl.innerHTML = ADHERENCE_LEVELS.map((lv) => {
      const active = draft.human_adherence === lv.val ? "active" : "";
      return `<button type="button" class="adh-btn ${lv.key} ${active}" data-adh="${lv.val}"><kbd>${lv.hotkey}</kbd> ${lv.label}</button>`;
    }).join("");
    adhEl.querySelectorAll(".adh-btn").forEach((btn) => {
      btn.addEventListener("click", () => applyAdherence(item, Number(btn.dataset.adh)));
    });
  }

  // Standardized Tag pills
  const tagEl = document.getElementById("loupe-tag-strip");
  tagEl.innerHTML = TAG_ORDER.map((t) => {
    const active = draft.tags.has(t.key) ? "active" : "";
    return `<button type="button" class="tag-btn ${t.kind} ${active}" data-tag="${t.key}"><kbd>${t.hotkey}</kbd> ${esc(t.label)}</button>`;
  }).join("");

  tagEl.querySelectorAll(".tag-btn").forEach((btn) => {
    btn.addEventListener("click", () => toggleTag(item, btn.dataset.tag));
  });

  const notesInp = document.getElementById("loupe-notes-input");
  notesInp.value = draft.human_notes || "";
  notesInp.oninput = () => {
    const st = ensureStaged(item);
    st.human_notes = notesInp.value;
  };
  populatePivotLoraPicker();
  renderPivotSectionChips();
}

function getKeepAndChangeSections() {
  const keep = [];
  const change = [];
  for (const sec of PROMPT_SECTIONS) {
    if (pivotSectionState[sec] === "keep") keep.push(sec);
    else if (pivotSectionState[sec] === "change") change.push(sec);
  }
  return { keep, change };
}

function syncPivotSeedLockAuto() {
  const chk = document.getElementById("chk-pivot-lock-seed");
  const lbl = document.getElementById("lbl-pivot-lock-seed");
  if (!chk) return;
  const { change } = getKeepAndChangeSections();
  const requestsPoseShift = change.some((s) => s === "pose" || s === "action" || s === "camera");
  if (!pivotLockSeedUserTouched) {
    chk.checked = !requestsPoseShift;
  }
  if (lbl) {
    lbl.textContent = requestsPoseShift
      ? "Lock Seed (auto-unlocked for pose/action/camera pivot)"
      : "Lock Seed (preserve composition/seed)";
  }
}

function renderPivotSectionChips() {
  const wrap = document.getElementById("pivot-section-chips");
  if (!wrap) return;
  wrap.innerHTML = PROMPT_SECTIONS.map((sec) => {
    const st = pivotSectionState[sec] || "";
    const tag = st === "keep" ? "KEEP" : st === "change" ? "CHANGE" : "auto";
    return `<button type="button" class="pivot-sec-chip ${st}" data-sec="${sec}">${sec} <small>${tag}</small></button>`;
  }).join("");
  wrap.querySelectorAll(".pivot-sec-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sec = btn.dataset.sec;
      const cur = pivotSectionState[sec] || "";
      pivotSectionState[sec] = cur === "" ? "keep" : cur === "keep" ? "change" : "";
      pivotLockSeedUserTouched = false;
      renderPivotSectionChips();
      syncPivotSeedLockAuto();
    });
  });
  syncPivotSeedLockAuto();
}

function populatePivotLoraPicker() {
  const sel = document.getElementById("sel-pivot-lora-pick");
  if (!sel) return;
  const loras = appState.catalog?.loras || [];
  if (sel.dataset.count === String(loras.length) && sel.options.length > 0) return;
  sel.dataset.count = String(loras.length);
  sel.innerHTML =
    `<option value="">+ Quick-add LoRA…</option>` +
    loras
      .map((l) => {
        const w = Number(l.learned_w ?? l.prior_w ?? 0.8).toFixed(2);
        const name = l.lora_path.split("/").pop();
        return `<option value="${esc(l.lora_path)}:${w}">${esc(name)} (${w})</option>`;
      })
      .join("");
}

function parsePivotLoraInput() {
  const raw = (document.getElementById("inp-pivot-loras")?.value || "").trim();
  if (!raw) return [];
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

function setFeedbackMode(mode) {
  feedbackMode = mode === "pivot" ? "pivot" : "critique";
  document.querySelectorAll("#loupe-feedback-mode-switch .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.fmode === feedbackMode);
  });
  document.getElementById("loupe-pivot-panel")?.classList.toggle("hidden", feedbackMode !== "pivot");
  const notesInp = document.getElementById("loupe-notes-input");
  if (notesInp) {
    notesInp.placeholder =
      feedbackMode === "pivot"
        ? "Creative direction / pivot (e.g. 'Keep character & background the same, switch to sitting pose looking over shoulder, add neon lighting')..."
        : "Taste / critique note (e.g. 'Background looks unnatural; lighting and skin texture are great — remember this look for Skill/retrieval')...";
  }
  if (feedbackMode === "pivot") {
    populatePivotLoraPicker();
    renderPivotSectionChips();
  }
}

function renderGrid() {
  const grid = document.getElementById("cull-grid");
  if (!queueItems.length) {
    grid.innerHTML = `<div class="ab-empty">No frames match this filter.</div>`;
    return;
  }

  grid.innerHTML = queueItems
    .map((item, idx) => {
      const draft = getDraft(item);
      const isStaged = stagedReviews.has(item.id);
      const tagChips = Array.from(draft.tags)
        .map((t) => `<span class="chip">${esc(t)}</span>`)
        .join("");
      return `
        <div class="cull-card ${isStaged ? "staged" : ""}" data-idx="${idx}">
          <img src="${item.thumb_url || item.image_url}" alt="frame ${item.id}" data-open-loupe="${idx}" />
          <div class="cull-card-body">
            <div class="camp-meta">
              <strong>#${item.id} · VLM ${Math.round(Number(item.vlm_utility || 0) * 100)}%</strong>
              <span>Vis: ${draft.human_rating ?? "--"}/10 · Fit: ${draft.human_adherence != null ? ADHERENCE_LABELS[draft.human_adherence] : "--"}</span>
            </div>
            <div class="cull-prompt-snippet" title="Full prompt sent to ComfyUI">${esc(item.prompt_text || "")}</div>
            <div class="chip-wrap">${tagChips || `<span class="subtitle">Click image for full Loupe &amp; hotkeys</span>`}</div>
            <div class="btn-row">
              ${[3, 6, 8, 10].map((r) => `<button type="button" class="btn-ghost btn-xs grid-rate" data-idx="${idx}" data-rate="${r}">${r}</button>`).join("")}
            </div>
          </div>
        </div>`;
    })
    .join("");

  grid.querySelectorAll("[data-open-loupe]").forEach((img) => {
    img.addEventListener("click", () => {
      loupeIndex = Number(img.dataset.openLoupe);
      setViewMode("loupe");
    });
  });

  grid.querySelectorAll(".grid-rate").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = queueItems[Number(btn.dataset.idx)];
      if (item) applyRating(item, Number(btn.dataset.rate), false);
    });
  });
}

function applyRating(item, score, allowAdvance = true) {
  const st = ensureStaged(item);
  st.human_rating = score;
  if (allowAdvance && viewMode === "loupe" && document.getElementById("chk-auto-advance").checked && loupeIndex < queueItems.length - 1) {
    loupeIndex += 1;
    showParentOverlay = false;
  }
  renderActiveView();
}

function applyAdherence(item, level) {
  const st = ensureStaged(item);
  st.human_adherence = st.human_adherence === level ? null : level;
  renderActiveView();
}

function toggleTag(item, tagKey) {
  const st = ensureStaged(item);
  if (st.tags.has(tagKey)) {
    st.tags.delete(tagKey);
  } else {
    st.tags.add(tagKey);
    // Smart default: tagging off-prompt-good / wrong-action / wrong-subject auto-suggests Prompt Fit = Miss if unset
    if ((tagKey === "off-prompt-good" || tagKey === "wrong-action" || tagKey === "wrong-subject") && st.human_adherence == null) {
      st.human_adherence = 0;
    }
  }
  renderActiveView();
}

function renderActiveView() {
  if (viewMode === "loupe") renderLoupe();
  else renderGrid();
}

function setViewMode(mode) {
  viewMode = mode;
  document.querySelectorAll("#review-view-switch .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === mode));
  document.getElementById("loupe-workspace").classList.toggle("hidden", mode !== "loupe");
  document.getElementById("cull-grid").classList.toggle("hidden", mode !== "grid");
  renderActiveView();
}

export async function refreshReviewQueue() {
  const campSel = document.getElementById("sel-review-campaign");
  if (campSel) {
    try {
      const cData = await apiJson("/api/campaigns");
      const camps = cData.campaigns || [];
      campSel.innerHTML = `<option value="">All Campaigns</option>` + camps
        .map((c) => `<option value="${c.id}" ${String(c.id) === String(reviewCampaignId) ? "selected" : ""}>#${c.id} ${esc(c.title)} (${c.rendered_count} imgs)</option>`)
        .join("");
    } catch {
      // ignore
    }
  }
  const campParam = reviewCampaignId ? `&campaign_id=${encodeURIComponent(reviewCampaignId)}` : "";
  const data = await apiJson(`/api/reviews/queue?filter_mode=${encodeURIComponent(activeFilter)}${campParam}&limit=250`);
  queueItems = data.items || [];
  if (activeFilter === "unreviewed" && !reviewCampaignId) {
    document.getElementById("review-badge").textContent = String(queueItems.length);
  }
  loupeIndex = Math.min(loupeIndex, Math.max(0, queueItems.length - 1));
  renderActiveView();
}

async function submitBatch(launchNextRound = false) {
  if (!stagedReviews.size) {
    showToast("Rate or tag at least one frame first.");
    return;
  }
  const reviews = Array.from(stagedReviews.entries()).map(([iter_id, st]) => ({
    iter_id,
    human_rating: st.human_rating,
    human_adherence: st.human_adherence,
    tags: Array.from(st.tags),
    human_notes: st.human_notes || "",
  }));

  try {
    const res = await apiJson("/api/reviews/submit", {
      method: "POST",
      body: JSON.stringify({ reviews }),
    });
    stagedReviews.clear();
    updateStagedBadge();

    const cal = res.calibration || {};
    showToast(
      `Batch #${res.review_batch_id} saved (${reviews.length} frames) · Eval MSE: ${res.alignment_metrics?.eval_loss_mse ?? "--"} · Calib: ${cal.status}`
    );

    if (launchNextRound) {
      const parents = res.next_round_candidates?.locked_seed_repair_ids || [];
      const fallbackWinners = res.next_round_candidates?.clean_winner_ids || [];
      const seeds = parents.length ? parents : fallbackWinners;
      if (!seeds.length) {
        showToast("Batch saved — no 7-10 or keep-seed-refine frames selected for Round R+1.");
      } else {
        const nxt = await apiJson("/api/reviews/round-next", {
          method: "POST",
          body: JSON.stringify({
            title: `Round R+1 (Batch #${res.review_batch_id})`,
            parent_iter_ids: seeds,
            variants_per_parent: 2,
            fresh_explore_count: 4,
            wave_size: 10,
            max_waves: 3,
            auto_start: true,
          }),
        });
        showToast(`Launched Round R+1 Campaign #${nxt.campaign_id} (${nxt.task_count} evolutionary tasks)!`, 5000);
      }
    }
    updateStagedBadge();
  await refreshReviewQueue();
  } catch (err) {
    showToast(`Submit error: ${err.message}`, 5000);
  }
}

export async function initReviewView() {
  document.querySelectorAll("#review-filters .filter-pill").forEach((btn) => {
    btn.addEventListener("click", async () => {
      activeFilter = btn.dataset.filter;
      document.querySelectorAll("#review-filters .filter-pill").forEach((b) => b.classList.toggle("active", b === btn));
      loupeIndex = 0;
      updateStagedBadge();
  await refreshReviewQueue();
    });
  });

  document.querySelectorAll("#review-view-switch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setViewMode(btn.dataset.view));
  });

  document.getElementById("btn-loupe-prev").addEventListener("click", () => {
    loupeIndex = Math.max(0, loupeIndex - 1);
    showParentOverlay = false;
    renderLoupe();
  });

  document.getElementById("btn-loupe-next").addEventListener("click", () => {
    loupeIndex = Math.min(Math.max(0, queueItems.length - 1), loupeIndex + 1);
    showParentOverlay = false;
    renderLoupe();
  });

  document.getElementById("btn-loupe-ab").addEventListener("click", () => {
    showParentOverlay = !showParentOverlay;
    renderLoupe();
  });

  document.getElementById("btn-submit-reviews").addEventListener("click", () => submitBatch(false));
  document.getElementById("btn-launch-next-round").addEventListener("click", () => submitBatch(true));
  document.getElementById("btn-review-learn")?.addEventListener("click", () => {
    const cur = queueItems[loupeIndex];
    const draft = cur ? getDraft(cur) : null;
    const tagStr = draft ? Array.from(draft.tags).join(", ") : "";
    const prefill = cur
      ? `Based on Frame #${cur.id} (rating: ${draft?.human_rating ?? "unrated"}/10, tags: ${tagStr || "none"}, note: ${draft?.human_notes || "none"}): `
      : "";
    openSkillLearnModal({
      campaignId: reviewCampaignId ? Number(reviewCampaignId) : null,
      iterIds: cur ? [cur.id] : [],
      defaultFeedback: prefill,
    });
  });

  // Section 22: Dual-Mode Steering & Directed Pivot controls
  document.querySelectorAll("#loupe-feedback-mode-switch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setFeedbackMode(btn.dataset.fmode));
  });

  document.getElementById("btn-loupe-distill-skill")?.addEventListener("click", () => {
    document.getElementById("btn-review-learn")?.click();
  });

  document.getElementById("btn-pivot-preset-pose")?.addEventListener("click", () => {
    for (const sec of PROMPT_SECTIONS) pivotSectionState[sec] = "";
    pivotSectionState.subject = "keep";
    pivotSectionState.scenery = "keep";
    pivotSectionState.lighting = "keep";
    pivotSectionState.pose = "change";
    pivotSectionState.action = "change";
    pivotLockSeedUserTouched = false;
    renderPivotSectionChips();
    syncPivotSeedLockAuto();
  });

  document.getElementById("chk-pivot-lock-seed")?.addEventListener("change", () => {
    pivotLockSeedUserTouched = true;
  });

  document.getElementById("sel-pivot-lora-pick")?.addEventListener("change", (e) => {
    const val = e.target.value;
    if (!val) return;
    const inp = document.getElementById("inp-pivot-loras");
    if (inp) {
      const existing = inp.value.trim();
      inp.value = existing ? `${existing}, ${val}` : val;
    }
    e.target.value = "";
  });

  function syncPivotActionButtonLabels() {
    const v = Math.max(1, Math.min(10, Number(document.getElementById("inp-pivot-variants")?.value || 2)));
    const w = Math.max(1, Math.min(20, Number(document.getElementById("inp-pivot-waves")?.value || 2)));
    const forkBtn = document.getElementById("btn-launch-directed-pivot");
    const sameBtn = document.getElementById("btn-pivot-steer-same");
    if (forkBtn) forkBtn.textContent = `Launch Directed Pivot Fork (${v}×${w})`;
    if (sameBtn) sameBtn.textContent = v === 1 && w === 1 ? "Extend Same Campaign (+1)" : `Extend Same Campaign (${v}×${w})`;
  }
  document.getElementById("inp-pivot-variants")?.addEventListener("input", syncPivotActionButtonLabels);
  document.getElementById("inp-pivot-variants")?.addEventListener("change", syncPivotActionButtonLabels);
  document.getElementById("inp-pivot-waves")?.addEventListener("input", syncPivotActionButtonLabels);
  document.getElementById("inp-pivot-waves")?.addEventListener("change", syncPivotActionButtonLabels);
  syncPivotActionButtonLabels();

  document.getElementById("btn-launch-directed-pivot")?.addEventListener("click", async () => {
    const cur = queueItems[loupeIndex];
    if (!cur) return;
    const instruction = (document.getElementById("loupe-notes-input")?.value || "").trim();
    if (!instruction) {
      showToast("Describe your creative direction / pivot in the comment box first.");
      document.getElementById("loupe-notes-input")?.focus();
      return;
    }
    const { keep, change } = getKeepAndChangeSections();
    const injectLoras = parsePivotLoraInput();
    const lockSeed = Boolean(document.getElementById("chk-pivot-lock-seed")?.checked);
    const variants = Number(document.getElementById("inp-pivot-variants")?.value || 2);
    const maxWaves = Number(document.getElementById("inp-pivot-waves")?.value || 2);
    const btn = document.getElementById("btn-launch-directed-pivot");
    if (btn) btn.disabled = true;
    try {
      const res = await apiJson("/api/reviews/directed-pivot", {
        method: "POST",
        body: JSON.stringify({
          from_iter_id: cur.id,
          instruction,
          variants,
          max_waves: maxWaves,
          lock_seed: lockSeed,
          keep_sections: keep,
          change_sections: change,
          inject_loras: injectLoras,
          auto_start: true,
        }),
      });
      showToast(
        `Launched Directed Pivot Campaign #${res.campaign_id} (${res.task_count} variants · ${res.seed_locked ? "Seed Locked" : "Seed Unlocked"})!`,
        5500
      );
      window.dispatchEvent(new CustomEvent("refiner:switch-tab", { detail: { tab: "studio", campaignId: res.campaign_id } }));
    } catch (err) {
      showToast(`Directed pivot failed: ${err.message}`, 5000);
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  document.getElementById("btn-pivot-steer-same")?.addEventListener("click", async () => {
    const cur = queueItems[loupeIndex];
    if (!cur) return;
    const instruction = (document.getElementById("loupe-notes-input")?.value || "").trim();
    const { keep, change } = getKeepAndChangeSections();
    const injectLoras = parsePivotLoraInput();
    const lockSeed = Boolean(document.getElementById("chk-pivot-lock-seed")?.checked);
    const variants = Math.max(1, Math.min(10, Number(document.getElementById("inp-pivot-variants")?.value || 1)));
    const waves = Math.max(1, Math.min(20, Number(document.getElementById("inp-pivot-waves")?.value || 1)));
    const btn = document.getElementById("btn-pivot-steer-same");
    if (btn) btn.disabled = true;
    try {
      const res = await apiJson(`/api/campaigns/${cur.campaign_id}/steer-continue`, {
        method: "POST",
        body: JSON.stringify({
          instruction,
          from_iter_id: cur.id,
          variants,
          waves,
          lock_seed: lockSeed,
          keep_sections: keep,
          change_sections: change,
          inject_loras: injectLoras,
          auto_start: true,
        }),
      });
      const span = res.waves > 1 ? `Waves ${res.wave_index}–${res.wave_index + res.waves - 1}` : `Wave ${res.wave_index}`;
      showToast(`Extending Campaign #${res.campaign_id} (${res.variants}×${res.waves} · ${span}) in-place from Frame #${cur.id}!`, 5500);
      window.dispatchEvent(new CustomEvent("refiner:switch-tab", { detail: { tab: "studio", campaignId: res.campaign_id } }));
    } catch (err) {
      showToast(`Extend same campaign failed: ${err.message}`, 5000);
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  document.getElementById("sel-review-campaign")?.addEventListener("change", async (e) => {
    reviewCampaignId = e.target.value;
    loupeIndex = 0;
    await refreshReviewQueue();
  });

  // Keyboard shortcuts when Review tab is active & user is not typing in an input
  window.addEventListener("keydown", (e) => {
    if (appState.activeTab !== "review" || viewMode !== "loupe" || !queueItems.length) return;
    const tag = (document.activeElement?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    const item = queueItems[loupeIndex];
    if (!item) return;

    if (e.key >= "1" && e.key <= "9") {
      e.preventDefault();
      applyRating(item, Number(e.key));
    } else if (e.key === "0") {
      e.preventDefault();
      applyRating(item, 10);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      loupeIndex = Math.max(0, loupeIndex - 1);
      showParentOverlay = false;
      renderLoupe();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      loupeIndex = Math.min(queueItems.length - 1, loupeIndex + 1);
      showParentOverlay = false;
      renderLoupe();
    } else if (e.key === " ") {
      e.preventDefault();
      showParentOverlay = !showParentOverlay;
      renderLoupe();
    } else if (Object.prototype.hasOwnProperty.call(HOTKEY_TO_ADHERENCE, e.key.toLowerCase())) {
      e.preventDefault();
      applyAdherence(item, HOTKEY_TO_ADHERENCE[e.key.toLowerCase()]);
    } else {
      const tKey = HOTKEY_TO_TAG[e.key.toLowerCase()];
      if (tKey) {
        e.preventDefault();
        toggleTag(item, tKey);
      }
    }
  });

  updateStagedBadge();
  await refreshReviewQueue();
}
