import { createTileElement, tileLabel } from "/static/tiles_svg.js?v=20261206d";
import { soundFX } from "/static/sound.js";

const PHASE_CN = {
  TURN_ACTION: "轮到你出牌",
  CLAIM_RESPONSE: "吃 / 碰 / 杠 / 胡 响应",
  QIANG_RESPONSE: "抢补 / 抢杠胡响应",
  KONG_FLIP_SELF: "开杠翻牌结算",
  KONG_FLIP_PAO: "杠上炮响应",
  HAIDI_ASK: "海底捞月抉择",
  HAIDI_SELF: "海底自摸判定",
  HAIDI_PAO: "海底炮响应",
  GAME_OVER: "本局结束",
};

const SEAT_SHORT = { 0: "你", 1: "下家", 2: "对家", 3: "上家" };

const MATCH_CFG_KEY = "cs_mahjong_match_cfg_v1";

const appState = {
  mode: "sparring",
  sessionId: null,
  gameState: null,
  pendingBlunderAction: null,
  dealer: 0,
  drillCategory: "all",
  currentDrill: null,
  busy: false,
  playingTimeline: false,
  playbackToken: 0,
  latestDiscardSeat: -1,
  chiPreviewTiles: new Set(),
  // Multi-hand series & per-seat opponent AI config
  tiersCatalog: [],
  defaultTier: "master_v3",
  totalHands: 16,
  seatTiers: { 1: "master_v3", 2: "master_v3", 3: "master_v3" },
  // Two-step select-then-discard & table-wide same-tile highlighting
  selectedHandIndex: null,
  selectedTileId: null,
  selectedActId: null,
  drillSelectedIndex: null,
  drillSelectedTileId: null,
};

// DOM references
const tabSparring = document.getElementById("tab-sparring");
const tabDrill = document.getElementById("tab-drill");
const viewSparring = document.getElementById("view-sparring");
const viewDrill = document.getElementById("view-drill");
const sparringControls = document.getElementById("sparring-controls");

const tierSelect = document.getElementById("tier-select");
const speedSelect = document.getElementById("speed-select");
const chkSound = document.getElementById("chk-sound");
const chkIntercept = document.getElementById("chk-intercept");
const chkHint = document.getElementById("chk-hint");
const btnUndo = document.getElementById("btn-undo");
const btnNewGame = document.getElementById("btn-new-game");
const btnMatchSetup = document.getElementById("btn-match-setup");
const btnSeriesReport = document.getElementById("btn-series-report");
const btnToggleCoach = document.getElementById("btn-toggle-coach");
const btnCloseCoach = document.getElementById("btn-close-coach");
const coachPanel = document.getElementById("coach-panel");
const coachBackdrop = document.getElementById("coach-backdrop");
const coachToggleDot = document.getElementById("coach-toggle-dot");
const vfxLayer = document.getElementById("vfx-layer");
const selectionHintPill = document.getElementById("selection-hint-pill");
const drillSelectionHint = document.getElementById("drill-selection-hint");

const modalBlunder = document.getElementById("modal-blunder");
const modalReview = document.getElementById("modal-review");
const modalMatchSetup = document.getElementById("modal-match-setup");
const modalSeriesSummary = document.getElementById("modal-series-summary");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function apiPost(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "请求失败");
  }
  return res.json();
}

function populateTierSelect(selectEl, tiers, selectedId) {
  if (!selectEl) return;
  selectEl.innerHTML = "";
  const groups = new Map();
  for (const t of tiers) {
    const gName = t.group || "AI 模型";
    if (!groups.has(gName)) groups.set(gName, []);
    groups.get(gName).push(t);
  }
  for (const [gName, list] of groups.entries()) {
    const og = document.createElement("optgroup");
    og.label = gName;
    for (const t of list) {
      const opt = document.createElement("option");
      opt.value = t.id;
      opt.textContent = t.ready ? t.label : `${t.label}（未就绪）`;
      opt.disabled = !t.ready;
      if (t.id === selectedId) opt.selected = true;
      og.appendChild(opt);
    }
    selectEl.appendChild(og);
  }
  if (selectedId) selectEl.value = selectedId;
}

function saveMatchConfig() {
  try {
    localStorage.setItem(
      MATCH_CFG_KEY,
      JSON.stringify({
        totalHands: appState.totalHands,
        seatTiers: appState.seatTiers,
      })
    );
  } catch (_e) {}
}

function loadSavedMatchConfig(readySet, fallbackTier) {
  let totalHands = 16;
  let seatTiers = { 1: fallbackTier, 2: fallbackTier, 3: fallbackTier };
  try {
    const raw = localStorage.getItem(MATCH_CFG_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (typeof parsed.totalHands === "number" && [0, 4, 8, 16, 32].includes(parsed.totalHands)) {
        totalHands = parsed.totalHands;
      }
      if (parsed.seatTiers) {
        for (const s of [1, 2, 3]) {
          const v = parsed.seatTiers[s] || parsed.seatTiers[String(s)];
          if (v && readySet.has(v)) seatTiers[s] = v;
        }
      }
    }
  } catch (_e) {}
  appState.totalHands = totalHands;
  appState.seatTiers = seatTiers;
}

function syncTopTierSelectDisplay() {
  const s1 = appState.seatTiers[1];
  const s2 = appState.seatTiers[2];
  const s3 = appState.seatTiers[3];
  if (s1 === s2 && s2 === s3) {
    tierSelect.value = s1;
  }
}

function openMatchSetupModal() {
  for (const s of [1, 2, 3]) {
    const sel = document.getElementById(`setup-seat-${s}`);
    if (sel) sel.value = appState.seatTiers[s] || appState.defaultTier;
  }
  document.querySelectorAll("#setup-hands-group .setup-pill").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.hands) === appState.totalHands);
  });
  modalMatchSetup.classList.remove("view-hidden");
}

// =========================================================================
// Initialization & Controls
// =========================================================================

async function init() {
  const res = await fetch("/api/status");
  const status = await res.json();
  appState.tiersCatalog = status.tiers || [];
  const readySet = new Set(appState.tiersCatalog.filter((t) => t.ready).map((t) => t.id));
  const defTier = status.default_tier || (readySet.has("master_v3") ? "master_v3" : readySet.has("master") ? "master" : "wb_ev");
  appState.defaultTier = defTier;

  loadSavedMatchConfig(readySet, defTier);

  populateTierSelect(tierSelect, appState.tiersCatalog, appState.seatTiers[1]);
  populateTierSelect(document.getElementById("setup-seat-1"), appState.tiersCatalog, appState.seatTiers[1]);
  populateTierSelect(document.getElementById("setup-seat-2"), appState.tiersCatalog, appState.seatTiers[2]);
  populateTierSelect(document.getElementById("setup-seat-3"), appState.tiersCatalog, appState.seatTiers[3]);
  syncTopTierSelectDisplay();

  const neuralLoaded = status.neural_tiers_loaded || [];
  if (neuralLoaded.includes("master_v3")) {
    document.getElementById("neural-tag").textContent = "Lv.6 雀圣 v3 + 白盒解说";
  } else if (neuralLoaded.includes("master")) {
    document.getElementById("neural-tag").textContent = "Lv.5 神经大师 + 白盒解说";
  }

  bindEvents();
  await startNewGame();
}

function setCoachDrawerOpen(open) {
  coachPanel.classList.toggle("coach-open", open);
  coachBackdrop.classList.toggle("coach-open", open);
}

function bindEvents() {
  // Unlock Web Audio cleanly on first touch/pointer (iOS/iPad Safari)
  const unlockOnce = () => {
    soundFX.unlock();
    window.removeEventListener("pointerdown", unlockOnce);
    window.removeEventListener("touchstart", unlockOnce);
  };
  window.addEventListener("pointerdown", unlockOnce, { passive: true });
  window.addEventListener("touchstart", unlockOnce, { passive: true });

  tabSparring.addEventListener("click", () => switchMode("sparring"));
  tabDrill.addEventListener("click", () => switchMode("drill"));

  chkSound.addEventListener("change", () => {
    soundFX.enabled = chkSound.checked;
  });

  // Top bar quick unified model switch
  tierSelect.addEventListener("change", () => {
    const val = tierSelect.value || appState.defaultTier;
    appState.seatTiers = { 1: val, 2: val, 3: val };
    saveMatchConfig();
    appState.dealer = 0;
    startNewGame();
  });

  btnNewGame.addEventListener("click", () => {
    appState.dealer = 0;
    setCoachDrawerOpen(false);
    startNewGame();
  });

  if (btnMatchSetup) {
    btnMatchSetup.addEventListener("click", () => openMatchSetupModal());
  }
  if (btnSeriesReport) {
    btnSeriesReport.addEventListener("click", () => openSeriesSummaryModal());
  }
  const btnCoachDetail = document.getElementById("btn-coach-series-detail");
  if (btnCoachDetail) {
    btnCoachDetail.addEventListener("click", () => openSeriesSummaryModal());
  }

  // Match setup modal controls
  document.getElementById("setup-hands-group").addEventListener("click", (e) => {
    const btn = e.target.closest(".setup-pill");
    if (!btn) return;
    document.querySelectorAll("#setup-hands-group .setup-pill").forEach((el) => el.classList.remove("active"));
    btn.classList.add("active");
  });

  document.querySelectorAll(".setup-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const readySet = new Set(appState.tiersCatalog.filter((t) => t.ready).map((t) => t.id));
      const pick = (...ids) => ids.find((id) => readySet.has(id)) || appState.defaultTier;
      const p = btn.dataset.preset;
      let s1, s2, s3;
      if (p === "all_v3") {
        s1 = s2 = s3 = pick("master_v3", "master", "wb_ev");
      } else if (p === "all_v2") {
        s1 = s2 = s3 = pick("master", "master_v2_90", "wb_ev");
      } else if (p === "generations") {
        s1 = pick("master_v3", "master");
        s2 = pick("master", "master_v2_90");
        s3 = pick("sprint_v1", "rl_v1", "expert");
      } else if (p === "ladder") {
        s1 = pick("expert", "wb_aggressive");
        s2 = pick("medium", "wb_ev");
        s3 = pick("normal", "rookie", "wb_rookie");
      } else {
        s1 = s2 = s3 = "wb_ev";
      }
      document.getElementById("setup-seat-1").value = s1;
      document.getElementById("setup-seat-2").value = s2;
      document.getElementById("setup-seat-3").value = s3;
    });
  });

  document.getElementById("btn-setup-cancel").addEventListener("click", () => {
    modalMatchSetup.classList.add("view-hidden");
  });
  document.getElementById("btn-setup-start").addEventListener("click", () => {
    const activeHandsBtn = document.querySelector("#setup-hands-group .setup-pill.active");
    appState.totalHands = activeHandsBtn ? Number(activeHandsBtn.dataset.hands) : 16;
    appState.seatTiers = {
      1: document.getElementById("setup-seat-1").value || appState.defaultTier,
      2: document.getElementById("setup-seat-2").value || appState.defaultTier,
      3: document.getElementById("setup-seat-3").value || appState.defaultTier,
    };
    saveMatchConfig();
    syncTopTierSelectDisplay();
    modalMatchSetup.classList.add("view-hidden");
    appState.dealer = 0;
    startNewGame();
  });

  // Series summary modal controls
  document.getElementById("btn-series-close").addEventListener("click", () => {
    modalSeriesSummary.classList.add("view-hidden");
  });
  document.getElementById("btn-series-reconfig").addEventListener("click", () => {
    modalSeriesSummary.classList.add("view-hidden");
    openMatchSetupModal();
  });
  document.getElementById("btn-series-restart").addEventListener("click", () => {
    modalSeriesSummary.classList.add("view-hidden");
    appState.dealer = 0;
    startNewGame();
  });

  btnUndo.addEventListener("click", handleUndo);

  // Mobile / iPad Coach Drawer toggle
  if (btnToggleCoach) {
    btnToggleCoach.addEventListener("click", () => {
      setCoachDrawerOpen(!coachPanel.classList.contains("coach-open"));
    });
  }
  if (btnCloseCoach) {
    btnCloseCoach.addEventListener("click", () => setCoachDrawerOpen(false));
  }
  if (coachBackdrop) {
    coachBackdrop.addEventListener("click", () => setCoachDrawerOpen(false));
  }

  // Click/tap empty felt to clear selected tile & same-tile highlight
  const tableEl = document.getElementById("mahjong-table");
  if (tableEl) {
    tableEl.addEventListener("click", (e) => {
      if (e.target.closest("#hand-0, #action-bar, #selection-hint-pill, button")) return;
      if (appState.selectedHandIndex !== null) {
        clearHandSelection();
      }
    });
  }
  const drillBoard = document.querySelector(".drill-board");
  if (drillBoard) {
    drillBoard.addEventListener("click", (e) => {
      if (e.target.closest("#drill-hand, #drill-special-actions, #drill-selection-hint, button")) return;
      if (appState.drillSelectedIndex !== null) {
        clearDrillSelection();
      }
    });
  }

  chkHint.addEventListener("change", async () => {
    if (!appState.sessionId || !appState.gameState) return;
    if (chkHint.checked) {
      const tel = await apiPost("/api/game/hint", {
        session_id: appState.sessionId,
        show_hint: true,
      });
      appState.gameState.telemetry = tel;
    } else {
      appState.gameState.telemetry.top_recommendations = [];
    }
    renderGame(appState.gameState);
  });

  chkIntercept.addEventListener("change", () => {
    if (appState.gameState) {
      appState.gameState.intercept_blunder = chkIntercept.checked;
    }
  });

  // Blunder modal
  document.getElementById("btn-rethink").addEventListener("click", () => {
    appState.pendingBlunderAction = null;
    modalBlunder.classList.add("view-hidden");
  });

  document.getElementById("btn-force-play").addEventListener("click", async () => {
    const act = appState.pendingBlunderAction;
    appState.pendingBlunderAction = null;
    modalBlunder.classList.add("view-hidden");
    if (act !== null) {
      await sendPlayerAction(act, true);
    }
  });

  // Review modal
  document.getElementById("btn-close-review").addEventListener("click", () => {
    modalReview.classList.add("view-hidden");
  });
  document.getElementById("btn-review-series").addEventListener("click", () => {
    modalReview.classList.add("view-hidden");
    openSeriesSummaryModal();
  });
  document.getElementById("btn-review-next").addEventListener("click", () => {
    modalReview.classList.add("view-hidden");
    const ser = appState.gameState?.series;
    if (ser && ser.series_finished) {
      openSeriesSummaryModal();
    } else {
      startNextHand();
    }
  });

  // Drill Studio
  document.getElementById("drill-categories").addEventListener("click", (e) => {
    const btn = e.target.closest(".cat-pill");
    if (!btn) return;
    document.querySelectorAll(".cat-pill").forEach((el) => el.classList.remove("active"));
    btn.classList.add("active");
    appState.drillCategory = btn.dataset.cat;
    loadNextDrill();
  });
  document.getElementById("btn-next-drill").addEventListener("click", loadNextDrill);
  document.getElementById("btn-drill-continue").addEventListener("click", loadNextDrill);
}

function switchMode(mode) {
  appState.mode = mode;
  clearHandSelection();
  clearDrillSelection();
  setCoachDrawerOpen(false);
  tabSparring.classList.toggle("active", mode === "sparring");
  tabDrill.classList.toggle("active", mode === "drill");
  viewSparring.classList.toggle("view-hidden", mode !== "sparring");
  viewDrill.classList.toggle("view-hidden", mode !== "drill");
  sparringControls.classList.toggle("view-hidden", mode !== "sparring");

  if (mode === "drill" && !appState.currentDrill) {
    loadNextDrill();
  }
}

// =========================================================================
// Table-Wide Same-Tile Luminous Highlighting (牌河 & 副露同牌发光定位)
// =========================================================================

function countOwnHandCopies(tileId, scope = "sparring") {
  if (scope === "drill") {
    const tiles = appState.currentDrill?.hand_tiles || [];
    return tiles.filter((x) => x === tileId).length;
  }
  const tiles = appState.gameState?.players?.[0]?.hand_tiles || [];
  return tiles.filter((x) => x === tileId).length;
}

function applySameTileHighlight(tileId, { scope = "sparring", isSelected = false, isPlayable = false } = {}) {
  const selectorScope =
    scope === "drill"
      ? "#drill-opponents .mj-tile, #drill-melds .mj-tile"
      : "#river-0 .mj-tile, #river-1 .mj-tile, #river-2 .mj-tile, #river-3 .mj-tile, #melds-0 .mj-tile, #melds-1 .mj-tile, #melds-2 .mj-tile, #melds-3 .mj-tile, #offered-tiles .mj-tile";

  const hintEl = scope === "drill" ? drillSelectionHint : selectionHintPill;

  document.querySelectorAll(selectorScope).forEach((el) => {
    el.classList.remove("mj-tile--same-match");
  });

  if (tileId === null || tileId === undefined || tileId < 0) {
    if (hintEl) hintEl.classList.add("view-hidden");
    return;
  }

  let seenCount = 0;
  document.querySelectorAll(selectorScope).forEach((el) => {
    if (Number(el.dataset.tileId) === tileId) {
      el.classList.add("mj-tile--same-match");
      seenCount++;
    }
  });

  if (hintEl) {
    const ownCount = countOwnHandCopies(tileId, scope);
    const hiddenLeft = Math.max(0, 4 - seenCount - ownCount);
    const lbl = tileLabel(tileId);
    const seenTag = seenCount > 0 ? `牌面已亮 ${seenCount} 张` : "牌面未现（生张）";
    const actionTip = isSelected && isPlayable ? " · 再点一次打出" : "";
    hintEl.innerHTML = `<span class="hint-dot"></span><strong>${lbl}</strong> · ${seenTag} · 外余 ${hiddenLeft} 张${actionTip}`;
    if (isSelected && isPlayable) {
      const confirmBtn = document.createElement("button");
      confirmBtn.type = "button";
      confirmBtn.className = "pill-discard-btn";
      confirmBtn.textContent = "打出";
      confirmBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (scope === "drill") {
          const actId = appState.drillSelectedActId;
          if (actId !== null && actId !== undefined) {
            clearDrillSelection();
            submitDrillAnswer(actId);
          }
        } else if (appState.selectedActId !== null && appState.selectedActId !== undefined) {
          sendPlayerAction(appState.selectedActId);
        }
      });
      hintEl.appendChild(confirmBtn);
    }
    hintEl.classList.remove("view-hidden");
  }
}

function clearHandSelection() {
  appState.selectedHandIndex = null;
  appState.selectedTileId = null;
  appState.selectedActId = null;
  document.querySelectorAll("#hand-0 .mj-tile--selected").forEach((el) => {
    el.classList.remove("mj-tile--selected");
  });
  applySameTileHighlight(null, { scope: "sparring" });
}

function clearDrillSelection() {
  appState.drillSelectedIndex = null;
  appState.drillSelectedTileId = null;
  appState.drillSelectedActId = null;
  document.querySelectorAll("#drill-hand .mj-tile--selected").forEach((el) => {
    el.classList.remove("mj-tile--selected");
  });
  applySameTileHighlight(null, { scope: "drill" });
}

// =========================================================================
// Restrained Meld Callouts & True Human-Paced AI Timeline Playback
// =========================================================================

function showVfxCallout(text, kind = "meld", seat = -1, subtext = "") {
  const el = document.createElement("div");
  const posClass = seat >= 0 && seat <= 3 && kind !== "hu" ? `vfx-pos-${seat}` : "vfx-pos-center";
  el.className = `vfx-callout vfx-callout--${kind} ${posClass}`;

  if (kind === "meld") {
    // Understated, crisp pill notice for 吃 / 碰
    const who = SEAT_SHORT[seat] || "";
    el.innerHTML = `<span class="meld-pill-who">${who}</span><span>${text}</span>${subtext ? `<span class="meld-pill-tile">${subtext}</span>` : ""}`;
    vfxLayer.appendChild(el);
    setTimeout(() => el.remove(), 1150);
    return;
  }

  el.innerHTML = `${text}${subtext ? `<span class="vfx-sub">${subtext}</span>` : ""}`;
  vfxLayer.appendChild(el);
  setTimeout(() => el.remove(), kind === "hu" ? 1500 : 1200);
}

function getSpeedProfile() {
  const spd = Number(speedSelect.value || 1);
  if (spd <= 0.8) {
    // 慢速观摩
    return { humanSettle: 480, aiThink: 480, aiDiscard: 1280, meld: 1650, kong: 1950, hu: 2200 };
  }
  if (spd >= 1.8) {
    // 快速对弈
    return { humanSettle: 220, aiThink: 150, aiDiscard: 430, meld: 680, kong: 920, hu: 1200 };
  }
  // 真人节奏 (default) — comfortable human pace ~1.25s per opponent turn
  return { humanSettle: 380, aiThink: 340, aiDiscard: 900, meld: 1250, kong: 1600, hu: 1950 };
}

function highlightThinkingSeat(seat, statusText) {
  for (let s = 0; s < 4; s++) {
    const b = document.getElementById(`badge-${s}`);
    if (b) b.classList.toggle("active-seat", s === seat);
    const w = document.getElementById(`wind-${s}`);
    if (w) w.classList.toggle("active-wind", s === seat);
  }
  const pill = document.getElementById("turn-status-pill");
  if (pill && statusText) pill.textContent = statusText;
}

const DICE_GLYPHS = ["", "⚀", "⚁", "⚂", "⚃", "⚄", "⚅"];

function hideKongFloatModal() {
  const modal = document.getElementById("kong-float-modal");
  if (modal) modal.classList.add("view-hidden");
}

function showKongFloatModal(data, actionButtons = []) {
  const modal = document.getElementById("kong-float-modal");
  if (!modal || !data) return;

  const seatName = data.seat_name || SEAT_SHORT[data.seat] || "开杠";
  const isMe = data.seat === 0;
  document.getElementById("kong-float-title").textContent = isMe
    ? "你的开杠翻牌"
    : `${seatName} 开杠翻牌`;

  const meldEl = document.getElementById("kong-float-meld");
  if (data.kong_tile !== null && data.kong_tile !== undefined && data.kong_tile >= 0) {
    meldEl.textContent = `杠 ${tileLabel(data.kong_tile)}`;
    meldEl.classList.remove("view-hidden");
  } else {
    meldEl.classList.add("view-hidden");
  }

  const diceEl = document.getElementById("kong-float-dice");
  diceEl.innerHTML = "";
  const dice = data.dice || [];
  if (dice.length === 2) {
    const sum = dice[0] + dice[1];
    const usedStack = data.used_stack ? ` · 取牌尾第 ${data.used_stack} 叠` : "";
    diceEl.innerHTML = `
      <span class="kong-die">${DICE_GLYPHS[dice[0]] || dice[0]}</span>
      <span class="kong-die-plus">+</span>
      <span class="kong-die">${DICE_GLYPHS[dice[1]] || dice[1]}</span>
      <span class="kong-dice-text">点数 ${sum}${usedStack}</span>
    `;
  }

  const tilesEl = document.getElementById("kong-float-tiles");
  tilesEl.innerHTML = "";
  const flipped = data.flipped_tiles || data.flipped || [];
  if (flipped.length === 0) {
    tilesEl.innerHTML = `<div class="kong-empty-note">牌尾剩余不足，本轮未翻出杠牌</div>`;
  } else {
    flipped.forEach((tid, idx) => {
      const slot = document.createElement("div");
      slot.className = "kong-tile-slot";
      slot.appendChild(createTileElement(tid, { size: "kong", show258: true }));
      const lbl = document.createElement("span");
      lbl.className = "kong-tile-name";
      lbl.textContent = `杠牌${idx + 1} · ${tileLabel(tid)}`;
      slot.appendChild(lbl);
      tilesEl.appendChild(slot);
    });
  }

  const actEl = document.getElementById("kong-float-actions");
  actEl.innerHTML = "";
  for (const sa of actionButtons) {
    const btn = document.createElement("button");
    btn.type = "button";
    let cls = "action-btn action-btn--meld";
    if (sa.action === 85) cls = "action-btn action-btn--hu";
    else if ((sa.action >= 54 && sa.action <= 80) || sa.action === 89) cls = "action-btn action-btn--kong";
    else if (sa.action === 86 || sa.action === 88) cls = "action-btn action-btn--pass";
    btn.className = cls;
    btn.textContent = sa.label;
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      sendPlayerAction(sa.action);
    });
    actEl.appendChild(btn);
  }

  modal.classList.remove("view-hidden");
}

async function playTimelineFrames(frames, finalState) {
  const token = ++appState.playbackToken;
  appState.playingTimeline = true;
  clearHandSelection();
  hideKongFloatModal();
  const timing = getSpeedProfile();

  const actionBar = document.getElementById("action-bar");
  actionBar.innerHTML = "";
  const offeredBox = document.getElementById("offered-box");
  if (offeredBox) offeredBox.classList.add("view-hidden");

  try {
    for (const frame of frames) {
      if (token !== appState.playbackToken) return;

      const snap = frame.snapshot;
      const et = frame.event_type;
      const seat = frame.seat;

      // Give AI opponents a realistic human "thinking / drawing" beat before discarding
      if (et === "discard" && seat !== 0) {
        highlightThinkingSeat(seat, `${SEAT_SHORT[seat] || ""} 思考出牌...`);
        await sleep(timing.aiThink);
        if (token !== appState.playbackToken) return;
      }

      if (et === "discard") {
        appState.latestDiscardSeat = seat;
        soundFX.playTileClack(seat === 0 ? 1.04 : 0.92 + seat * 0.04);
      } else if (et === "hu") {
        soundFX.playHuFanfare();
      } else if (frame.callout) {
        soundFX.playCallout(frame.callout_kind);
      }

      renderBoardSnapshot(snap, {
        latestDiscardSeat: appState.latestDiscardSeat,
        statusText:
          et === "discard"
            ? `${SEAT_SHORT[seat] || ""} 打出 ${tileLabel(frame.tile)}`
            : frame.callout
              ? `${SEAT_SHORT[seat] || ""} ${frame.callout}`
              : "行牌中...",
        allowHumanPlay: false,
        done: false,
      });

      if (frame.log_text) {
        prependFeedLine(frame.log_text);
      }

      if (et === "kong_flip") {
        // Dedicated Floating Center Open-Kong Window showing exact flipped Kong tiles!
        showKongFloatModal({
          seat,
          seat_name: SEAT_SHORT[seat] || "",
          kong_tile: frame.kong_tile,
          dice: frame.dice || [],
          used_stack: frame.used_stack,
          flipped_tiles: frame.flipped || [],
        });
        await sleep(timing.kong + 700);
        if (token !== appState.playbackToken) return;
        hideKongFloatModal();
      } else if (frame.callout) {
        let sub = "";
        if ((et === "qishou_hu" || et === "zhongtu_sixi") && frame.dice && frame.dice.length > 0) {
          sub = `摇骰 ${frame.dice.join("、")} 方位翻倍`;
        } else if (frame.tile !== null && frame.tile !== undefined) {
          sub = tileLabel(frame.tile);
        }
        const kind = frame.callout_kind || "meld";
        showVfxCallout(frame.callout, kind, seat, sub);
        await sleep(kind === "hu" ? timing.hu : kind === "kong" || kind === "gold" ? timing.kong : timing.meld);
      } else if (et === "discard") {
        await sleep(seat === 0 ? timing.humanSettle : timing.aiDiscard);
      } else {
        await sleep(timing.aiDiscard * 0.65);
      }
    }

    if (token !== appState.playbackToken) return;
    appState.playingTimeline = false;
    appState.gameState = finalState;
    renderGame(finalState);

    if (finalState.done) {
      await sleep(400);
      if (token === appState.playbackToken) {
        openReviewModal(finalState.win_summary);
      }
    }
  } finally {
    if (token === appState.playbackToken) {
      appState.playingTimeline = false;
    }
  }
}

function prependFeedLine(text) {
  const feed = document.getElementById("event-feed");
  if (!feed) return;
  const first = feed.firstElementChild;
  if (first && first.dataset.placeholder === "1") {
    feed.innerHTML = "";
  }
  const div = document.createElement("div");
  div.className = "event-item";
  div.textContent = text;
  feed.prepend(div);
  while (feed.children.length > 16) {
    feed.lastElementChild.remove();
  }
}

// =========================================================================
// Mode 1: Live Sparring Table
// =========================================================================

async function startNewGame() {
  if (appState.busy) return;
  appState.busy = true;
  appState.playbackToken++;
  appState.playingTimeline = false;
  appState.latestDiscardSeat = -1;
  clearHandSelection();
  try {
    modalReview.classList.add("view-hidden");
    modalBlunder.classList.add("view-hidden");
    modalSeriesSummary.classList.add("view-hidden");
    const state = await apiPost("/api/game/new", {
      opponent_tier: appState.seatTiers[1] || tierSelect.value || appState.defaultTier,
      seat_tiers: {
        "1": appState.seatTiers[1] || appState.defaultTier,
        "2": appState.seatTiers[2] || appState.defaultTier,
        "3": appState.seatTiers[3] || appState.defaultTier,
      },
      total_hands: appState.totalHands,
      intercept_blunder: chkIntercept.checked,
      show_hint: chkHint.checked,
      dealer: appState.dealer,
    });
    appState.sessionId = state.session_id;
    appState.gameState = state;
    const frames = state.timeline_frames || [];
    if (frames.length > 0) {
      renderSeriesHUD(state);
      renderCoachLastEvalOnly(state, { clearFeed: true });
      appState.busy = false;
      await playTimelineFrames(frames, state);
      return;
    }
    renderGame(state);
    if (state.done) openReviewModal(state.win_summary);
  } catch (err) {
    console.error("startNewGame failed:", err);
  } finally {
    appState.busy = false;
  }
}

async function startNextHand() {
  if (appState.busy || !appState.sessionId) return;
  appState.busy = true;
  appState.playbackToken++;
  appState.playingTimeline = false;
  appState.latestDiscardSeat = -1;
  clearHandSelection();
  try {
    modalReview.classList.add("view-hidden");
    modalBlunder.classList.add("view-hidden");
    modalSeriesSummary.classList.add("view-hidden");
    const state = await apiPost("/api/game/next_hand", {
      session_id: appState.sessionId,
      show_hint: chkHint.checked,
    });
    appState.gameState = state;
    const frames = state.timeline_frames || [];
    if (frames.length > 0) {
      renderSeriesHUD(state);
      renderCoachLastEvalOnly(state, { clearFeed: true });
      appState.busy = false;
      await playTimelineFrames(frames, state);
      return;
    }
    renderGame(state);
    if (state.done) openReviewModal(state.win_summary);
  } catch (err) {
    console.error("startNextHand failed:", err);
  } finally {
    appState.busy = false;
  }
}

async function sendPlayerAction(action, force = false) {
  if (appState.busy || appState.playingTimeline || !appState.sessionId) return;
  appState.busy = true;
  appState.chiPreviewTiles.clear();
  clearHandSelection();
  try {
    const resp = await apiPost("/api/game/action", {
      session_id: appState.sessionId,
      action,
      force: force || !chkIntercept.checked,
      show_hint: chkHint.checked,
    });
    if (resp.intercepted) {
      soundFX.playBlunderAlert();
      appState.pendingBlunderAction = action;
      openBlunderModal(resp.evaluation);
      return;
    }
    const nextState = resp.state;
    const frames = nextState.timeline_frames || [];
    appState.gameState = nextState;

    if (frames.length > 0) {
      // Only show the grade of the discard the user JUST made; never spoil next draw's shanten/recs/logs!
      renderCoachLastEvalOnly(nextState);
      appState.busy = false;
      await playTimelineFrames(frames, nextState);
      return;
    }
    renderGame(nextState);
    if (nextState.done) openReviewModal(nextState.win_summary);
  } catch (err) {
    console.error("sendPlayerAction failed:", err);
  } finally {
    appState.busy = false;
  }
}

async function handleUndo() {
  if (appState.busy || !appState.sessionId) return;
  appState.playbackToken++;
  appState.playingTimeline = false;
  appState.busy = true;
  appState.latestDiscardSeat = -1;
  clearHandSelection();
  try {
    const resp = await apiPost("/api/game/undo", {
      session_id: appState.sessionId,
      show_hint: chkHint.checked,
    });
    appState.gameState = resp.state;
    modalReview.classList.add("view-hidden");
    renderGame(resp.state);
  } finally {
    appState.busy = false;
  }
}

// =========================================================================
// 3D Two-Layer Stacked Physical Tile Wall (真实双层堆叠牌山 + 牌尾余牌可视)
// =========================================================================

function renderPhysicalWall(wallRemaining, stackSizes = [], wallRing = []) {
  // Build exact 54-slot clockwise physical ring (108 Changsha tiles = 54 fixed 2-tile slots).
  // Clockwise ring indices (0 = first dealt -> 53 = final tail stack):
  //   South left (dealt first, R->L): 0..7
  //   West  (B->T):                   8..20  (13 slots)
  //   North (L->R):                   21..34 (14 slots)
  //   East  (T->B):                   35..47 (13 slots)
  //   South right (tail/dead, R->L):  48..53 (6 slots)
  let ring;
  if (Array.isArray(wallRing) && wallRing.length === 54) {
    ring = wallRing;
  } else {
    const sizes =
      stackSizes.length > 0
        ? stackSizes
        : Array.from(
            { length: Math.ceil(wallRemaining / 2) },
            (_, i, arr) => (i === arr.length - 1 && wallRemaining % 2 === 1 ? 1 : 2)
          );
    ring = new Array(54).fill(0);
    const startSlot = Math.max(0, 54 - sizes.length);
    for (let i = 0; i < sizes.length && startSlot + i < 54; i++) {
      ring[startSlot + i] = sizes[i];
    }
  }

  const activeSlots = [];
  for (let s = 0; s < ring.length; s++) {
    if (ring[s] > 0) activeSlots.push(s);
  }
  const totalStacks = activeSlots.length;
  const headSlot = activeSlots.length > 0 ? activeSlots[0] : -1;
  const tailSet = new Set(activeSlots.slice(Math.max(0, activeSlots.length - 4)));

  document.getElementById("wall-remaining").textContent = String(wallRemaining);
  document.getElementById("wall-stacks-label").textContent = `${totalStacks}叠`;

  const tailNote = document.getElementById("wall-tail-note");
  if (tailNote) {
    if (wallRemaining <= 12) {
      tailNote.textContent = `尾局余牌 · 最后 ${wallRemaining} 张 (${totalStacks}叠)`;
      tailNote.classList.add("wall-tail-note--urgent");
    } else {
      let tailTiles = 0;
      for (const s of tailSet) tailTiles += ring[s];
      tailNote.textContent = `双层牌山 · 剩余 ${wallRemaining} 张 · 牌尾金框 ${tailTiles} 张`;
      tailNote.classList.remove("wall-tail-note--urgent");
    }
  }

  // Exact visual DOM slot order for each of the 4 fixed physical wall tracks
  const edges = [
    {
      el: document.getElementById("wall-north"),
      orient: "h",
      // Left -> Right: 21..34
      slots: [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34],
    },
    {
      el: document.getElementById("wall-east"),
      orient: "v",
      // Top -> Bottom: 35..47
      slots: [35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47],
    },
    {
      el: document.getElementById("wall-south"),
      orient: "h",
      // Visual Left -> Right (clockwise R->L): left half 7..0 (dealt first), right half 53..48 (tail)
      slots: [7, 6, 5, 4, 3, 2, 1, 0, 53, 52, 51, 50, 49, 48],
    },
    {
      el: document.getElementById("wall-west"),
      orient: "v",
      // Visual Top -> Bottom (clockwise B->T): top 20 .. bottom 8
      slots: [20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8],
    },
  ];

  for (const edge of edges) {
    if (!edge.el) continue;
    edge.el.innerHTML = "";
    for (const slotId of edge.slots) {
      const sz = ring[slotId] || 0;
      const stk = document.createElement("div");
      if (sz <= 0) {
        stk.className = `wall-stack wall-stack--${edge.orient} wall-slot--empty`;
        stk.setAttribute("aria-hidden", "true");
        edge.el.appendChild(stk);
        continue;
      }
      const isHead = slotId === headSlot;
      const isTail = tailSet.has(slotId);
      const posFromHead = activeSlots.indexOf(slotId) + 1;
      const posFromTail = totalStacks - posFromHead + 1;
      stk.className = `wall-stack wall-stack--${edge.orient} ${sz >= 2 ? "stack-two" : "stack-one"}${isHead ? " wall-stack--head" : ""}${isTail ? " wall-stack--tail" : ""}`;
      stk.title = isHead
        ? `摸牌口（第 1 叠 · ${sz} 张）`
        : isTail
          ? `牌尾区（倒数第 ${posFromTail} 叠 · ${sz} 张）`
          : `牌山第 ${posFromHead} 叠（${sz} 张）`;
      stk.innerHTML = `
        <span class="w3d-shadow"></span>
        <span class="w3d-front"></span>
        <span class="w3d-left"></span>
        <span class="w3d-right"></span>
        <span class="w3d-top"></span>
      `;
      edge.el.appendChild(stk);
    }
  }
}

// =========================================================================
// Board Rendering (Full State + Intermediate Playback Snapshot)
// =========================================================================

function renderBoardSnapshot(snap, opts = {}) {
  renderPhysicalWall(snap.wall_remaining, snap.wall_stack_sizes || [], snap.wall_ring || []);
  const statusEl = document.getElementById("turn-status-pill");
  if (opts.statusText) {
    statusEl.textContent = opts.statusText;
  }

  for (const p of snap.players) {
    renderSeatBadge(p);
    renderMelds(document.getElementById(`melds-${p.seat}`), p.melds, p.seat === 0 ? "sm" : "xs");
    renderRiver(
      document.getElementById(`river-${p.seat}`),
      p.discards,
      opts.latestDiscardSeat === p.seat
    );
    if (p.seat !== 0) {
      renderOpponentHand(document.getElementById(`hand-${p.seat}`), p, !!opts.done);
    } else if (!opts.allowHumanPlay) {
      const handEl = document.getElementById("hand-0");
      handEl.innerHTML = "";
      for (const t of p.hand_tiles) {
        handEl.appendChild(createTileElement(t, { size: "lg", playable: false }));
      }
    }
  }
}

function renderGame(st, opts = {}) {
  if (!st) return;
  btnUndo.disabled = !st.can_undo || appState.playingTimeline;

  renderPhysicalWall(st.wall_remaining, st.wall_stack_sizes || [], st.wall_ring || []);
  document.getElementById("turn-status-pill").textContent = PHASE_CN[st.phase] || st.phase;

  // Floating Center Kong Popup when awaiting human response on flipped Kong tiles
  const hasKongModal = Boolean(st.kong_overlay && !st.done && !opts.hideHumanControls);
  if (hasKongModal) {
    const specialActs = (st.legal_actions || []).filter((la) => !la.is_discard);
    showKongFloatModal(st.kong_overlay, specialActs);
  } else {
    hideKongFloatModal();
  }

  const offeredBox = document.getElementById("offered-box");
  const offeredTilesEl = document.getElementById("offered-tiles");
  if (!hasKongModal && st.offered_tiles && st.offered_tiles.length > 0 && !st.done && !opts.hideHumanControls) {
    offeredBox.classList.remove("view-hidden");
    offeredTilesEl.innerHTML = "";
    for (const t of st.offered_tiles) {
      offeredTilesEl.appendChild(createTileElement(t, { size: "sm" }));
    }
  } else {
    offeredBox.classList.add("view-hidden");
  }

  for (const p of st.players) {
    renderSeatBadge(p);
    renderMelds(document.getElementById(`melds-${p.seat}`), p.melds, p.seat === 0 ? "sm" : "xs");
    renderRiver(
      document.getElementById(`river-${p.seat}`),
      p.discards,
      appState.latestDiscardSeat === p.seat
    );
    if (p.seat !== 0) {
      renderOpponentHand(document.getElementById(`hand-${p.seat}`), p, st.done);
    }
  }

  renderHumanHandAndActions(st, !!opts.hideHumanControls);
  renderCoachPanel(st);
}

function renderSeatBadge(p) {
  const el = document.getElementById(`badge-${p.seat}`);
  if (el) el.classList.toggle("active-seat", p.is_active);
  const wedge = document.getElementById(`wind-${p.seat}`);
  if (wedge) wedge.classList.toggle("active-wind", p.is_active);
  const scoreVal = p.total_score !== undefined ? p.total_score : p.round_score;
  const scoreClass = scoreVal < 0 ? "seat-score neg" : "seat-score";
  const scoreSign = scoreVal > 0 ? `+${scoreVal}` : `${scoreVal}`;
  const tags = [];
  if (p.ai_label) tags.push(`<span class="badge-tag tag-model">${p.ai_label}</span>`);
  if (p.is_dealer) tags.push(`<span class="badge-tag tag-dealer">庄</span>`);
  if (p.is_kong_locked) tags.push(`<span class="badge-tag tag-kong-lock">杠锁</span>`);
  for (const qh of p.qishou_hits) {
    tags.push(`<span class="badge-tag tag-qishou">${qh}</span>`);
  }
  const shortName = p.seat === 1 || p.seat === 3 ? SEAT_SHORT[p.seat] : p.name;
  if (el) {
    el.innerHTML = `<span>${shortName}</span>${tags.join("")}<span class="${scoreClass}" title="本轮累计总分">${scoreSign}</span>`;
  }
}

function renderMelds(container, melds, size) {
  container.innerHTML = "";
  for (const m of melds) {
    const grp = document.createElement("div");
    grp.className = "meld-group";

    // Authentic Chinese Mahjong Chi display: ALWAYS place the eaten tile in the MIDDLE!
    let orderedTiles = [...m.tiles];
    let middleCalledIdx = -1;

    if (m.type === "CHI" && orderedTiles.length === 3) {
      const ct = m.called_tile;
      if (ct !== undefined && ct !== null && ct >= 0) {
        const pos = orderedTiles.indexOf(ct);
        if (pos !== -1) {
          const partners = orderedTiles.filter((_, i) => i !== pos);
          orderedTiles = [partners[0], ct, partners[1]];
          middleCalledIdx = 1;
        }
      } else {
        middleCalledIdx = 1;
      }
    } else if (m.type === "PENG" && orderedTiles.length === 3) {
      middleCalledIdx = 1;
    }

    orderedTiles.forEach((t, idx) => {
      const isMiddleCalled = idx === middleCalledIdx;
      grp.appendChild(
        createTileElement(t, {
          size,
          show258: false,
          calledHighlight: isMiddleCalled,
          calledBadge: isMiddleCalled && m.type === "CHI" ? "吃" : "",
        })
      );
    });
    container.appendChild(grp);
  }
}

function renderRiver(container, discards, highlightLast = false) {
  container.innerHTML = "";
  discards.forEach((t, idx) => {
    const isLatest = highlightLast && idx === discards.length - 1;
    container.appendChild(
      createTileElement(t, { size: "xs", latestDiscard: isLatest, show258: false })
    );
  });
}

function renderOpponentHand(container, player, revealed) {
  container.innerHTML = "";
  container.classList.toggle("rack-revealed", !!revealed);
  if (revealed) {
    for (const t of player.hand_tiles) {
      container.appendChild(createTileElement(t, { size: "xs", show258: false }));
    }
    return;
  }
  const size = player.seat === 2 ? "stand-north" : "stand-side";
  for (let i = 0; i < player.hand_count; i++) {
    container.appendChild(createTileElement(-1, { size, show258: false }));
  }
}

function selectHumanHandTile(idx, tileId, playable, actId) {
  // 2nd click/tap on already-selected playable tile => discard!
  if (appState.selectedHandIndex === idx && playable && actId !== undefined) {
    sendPlayerAction(actId);
    return;
  }

  // 1st click/tap => lift tile & highlight all matching tiles across rivers & melds!
  soundFX.playSelectTick();
  appState.selectedHandIndex = idx;
  appState.selectedTileId = tileId;
  appState.selectedActId = playable ? actId : null;

  const tiles = document.querySelectorAll("#hand-0 .mj-tile");
  tiles.forEach((el, i) => {
    el.classList.toggle("mj-tile--selected", i === idx);
  });

  applySameTileHighlight(tileId, { scope: "sparring", isSelected: true, isPlayable: playable });
}

function renderHumanHandAndActions(st, hideControls = false) {
  const me = st.players[0];
  const handEl = document.getElementById("hand-0");
  const actionBar = document.getElementById("action-bar");
  handEl.innerHTML = "";
  actionBar.innerHTML = "";
  clearHandSelection();

  const legalDiscardMap = new Map();
  const specialActions = [];
  const hasKongModal = Boolean(st.kong_overlay && !st.done && !hideControls);
  if (!hideControls) {
    for (const la of st.legal_actions) {
      if (la.is_discard) legalDiscardMap.set(la.tile, la.action);
      else if (!hasKongModal) specialActions.push(la);
    }
  }

  let recTile = null;
  const recs = st.telemetry?.top_recommendations || [];
  if (chkHint.checked && recs.length > 0 && recs[0].action < 27) {
    recTile = recs[0].action;
  }

  const dangerMap = chkHint.checked ? st.telemetry?.hand_danger || {} : {};
  const drawnTile = st.last_drawn_tile;
  let separatedDrawn = false;

  const ordered = [...me.hand_tiles];
  if (drawnTile !== null) {
    const idx = ordered.lastIndexOf(drawnTile);
    if (idx !== -1) {
      ordered.splice(idx, 1);
      ordered.push(drawnTile);
      separatedDrawn = true;
    }
  }

  ordered.forEach((t, i) => {
    const isDrawnSlot = separatedDrawn && i === ordered.length - 1;
    const actId = legalDiscardMap.get(t);
    const playable = !st.done && !hideControls && actId !== undefined;
    const tileEl = createTileElement(t, {
      size: "lg",
      playable,
      drawn: isDrawnSlot,
      danger: Number(dangerMap[t] || 0),
      recommended: playable && recTile === t,
      chiPartner: appState.chiPreviewTiles.has(t),
      // Even non-discard turns allow tapping a hand tile to inspect matching tiles on table!
      onClick: !hideControls ? () => selectHumanHandTile(i, t, playable, actId) : null,
      onHoverEnter: !hideControls
        ? () => {
            if (playable) soundFX.playSelectTick();
            applySameTileHighlight(t, {
              scope: "sparring",
              isSelected: appState.selectedHandIndex === i,
              isPlayable: playable,
            });
          }
        : null,
      onHoverLeave: !hideControls
        ? () => {
            if (appState.selectedTileId !== null) {
              applySameTileHighlight(appState.selectedTileId, {
                scope: "sparring",
                isSelected: true,
                isPlayable: appState.selectedActId !== null,
              });
            } else {
              applySameTileHighlight(null, { scope: "sparring" });
            }
          }
        : null,
    });
    handEl.appendChild(tileEl);
  });

  const offered = st.offered_tiles && st.offered_tiles.length > 0 ? st.offered_tiles[0] : null;
  for (const sa of specialActions) {
    const btn = document.createElement("button");
    btn.type = "button";
    let cls = "action-btn action-btn--meld";
    if (sa.action === 85) cls = "action-btn action-btn--hu";
    else if ((sa.action >= 54 && sa.action <= 80) || sa.action === 89) cls = "action-btn action-btn--kong";
    else if (sa.action === 86 || sa.action === 88) cls = "action-btn action-btn--pass";
    btn.className = cls;
    btn.textContent = sa.label;

    if (offered !== null && (sa.action === 81 || sa.action === 82 || sa.action === 83)) {
      const partners =
        sa.action === 81
          ? [offered + 1, offered + 2]
          : sa.action === 82
            ? [offered - 1, offered + 1]
            : [offered - 2, offered - 1];
      btn.title = `用 ${partners.map(tileLabel).join(" + ")} 吃 ${tileLabel(offered)}`;
      btn.addEventListener("pointerenter", (e) => {
        if (e.pointerType === "mouse") {
          appState.chiPreviewTiles = new Set(partners);
          highlightChiInHand();
        }
      });
      btn.addEventListener("pointerleave", () => {
        appState.chiPreviewTiles.clear();
        highlightChiInHand();
      });
    }

    btn.addEventListener("click", () => sendPlayerAction(sa.action));
    actionBar.appendChild(btn);
  }

  if (st.done) {
    const ser = st.series;
    const revBtn = document.createElement("button");
    revBtn.type = "button";
    revBtn.className = "btn btn-ghost";
    revBtn.textContent = "本局复盘";
    revBtn.addEventListener("click", () => openReviewModal(st.win_summary));
    actionBar.appendChild(revBtn);

    const nextBtn = document.createElement("button");
    nextBtn.type = "button";
    nextBtn.className = "btn btn-gold";
    if (ser && ser.series_finished) {
      nextBtn.textContent = "查看本轮终局战绩";
      nextBtn.addEventListener("click", () => openSeriesSummaryModal());
    } else {
      const nextIdx = ser ? ser.hand_index + 1 : 2;
      nextBtn.textContent = ser && ser.total_hands > 0
        ? `下一局（第 ${nextIdx}/${ser.total_hands} 局）`
        : `下一局（第 ${nextIdx} 局）`;
      nextBtn.addEventListener("click", () => startNextHand());
    }
    actionBar.appendChild(nextBtn);
  }
}

function highlightChiInHand() {
  const tiles = document.querySelectorAll("#hand-0 .mj-tile");
  tiles.forEach((el) => {
    const tid = Number(el.dataset.tileId);
    el.classList.toggle("mj-tile--chi-highlight", appState.chiPreviewTiles.has(tid));
  });
}

function renderSeriesHUD(st) {
  const ser = st?.series;
  if (!ser) return;

  const progressText = ser.total_hands > 0
    ? `第 ${ser.hand_index}/${ser.total_hands} 局`
    : `第 ${ser.hand_index} 局 · 自由模式`;

  if (btnSeriesReport) {
    const hs = ser.human_stats || {};
    const scoreStr = hs.total_score >= 0 ? `+${hs.total_score}` : `${hs.total_score}`;
    btnSeriesReport.textContent = ser.hands_completed > 0
      ? `${progressText} · ${scoreStr}分`
      : `${progressText} · 战绩`;
  }

  const titleEl = document.getElementById("coach-series-title");
  if (titleEl) {
    titleEl.textContent = ser.series_finished
      ? `本轮已完赛 · 共 ${ser.hands_completed} 局`
      : `本轮赛况 · ${progressText}`;
  }

  const kpisEl = document.getElementById("coach-series-kpis");
  if (kpisEl) {
    const hs = ser.human_stats || {};
    const sc = hs.total_score ?? 0;
    const scClass = sc > 0 ? "val-pos" : sc < 0 ? "val-neg" : "";
    const scText = sc > 0 ? `+${sc}` : `${sc}`;
    kpisEl.innerHTML = `
      <div class="series-mini-box">
        <div class="series-mini-val ${scClass}">${scText}</div>
        <div class="series-mini-lbl">累计得分</div>
      </div>
      <div class="series-mini-box">
        <div class="series-mini-val">${hs.win_rate ?? 0}%</div>
        <div class="series-mini-lbl">胡牌率 (${hs.wins ?? 0}胜)</div>
      </div>
      <div class="series-mini-box">
        <div class="series-mini-val ${(hs.deal_ins ?? 0) > 0 ? "val-neg" : ""}">${hs.deal_in_rate ?? 0}%</div>
        <div class="series-mini-lbl">放铳率 (${hs.deal_ins ?? 0}次)</div>
      </div>
      <div class="series-mini-box">
        <div class="series-mini-val">${hs.accuracy_rate ?? 100}%</div>
        <div class="series-mini-lbl">好手率 · 恶手${hs.red_count ?? 0}</div>
      </div>
    `;
  }
}

function renderCoachLastEvalOnly(st, opts = {}) {
  const ev = st?.last_eval;
  const badge = document.getElementById("last-grade-badge");
  const expEl = document.getElementById("coach-explanation");
  const tipEl = document.getElementById("coach-tip");
  if (ev) {
    badge.className = `grade-badge grade-${ev.grade}`;
    badge.textContent = `${ev.grade_cn}（EV差 -${ev.ev_loss.toFixed(2)}）`;
    expEl.textContent = ev.explanation;
    tipEl.textContent = ev.coaching_tip;
    if (coachToggleDot) {
      coachToggleDot.className = `coach-dot coach-dot--${ev.grade}`;
    }
  } else {
    badge.className = "grade-badge grade-green";
    badge.textContent = "等待出牌";
    expEl.textContent = "点一下手牌即可选中并高亮全场已打出的相同牌，再点一次打出；电脑和手机/iPad 触屏均可顺滑操作。";
    tipEl.textContent = "提示：牌面右上「将」字标注 2/5/8 将牌；开启「提示」可查看绿框推荐牌与放铳风险条。";
    if (coachToggleDot) {
      coachToggleDot.className = "coach-dot coach-dot--green";
    }
  }

  // Mask future-hand recommendations during AI playback so the Coach never predicts your next draw!
  const recList = document.getElementById("rec-list");
  if (recList) {
    recList.innerHTML = `<div class="rec-meta">等待其他三家行牌，轮到你摸牌后更新推荐...</div>`;
  }

  if (opts.clearFeed) {
    const feed = document.getElementById("event-feed");
    if (feed) {
      feed.innerHTML = `<div class="event-item" data-placeholder="1">发牌完成，正在进行开局行牌...</div>`;
    }
  }
}

function renderCoachPanel(st) {
  renderSeriesHUD(st);

  const sh = st.telemetry?.shanten;
  const grid = document.getElementById("shanten-grid");
  grid.innerHTML = "";
  if (sh) {
    const items = [
      ["258平胡", sh.pinghu_258],
      ["将将胡", sh.jiangjianghu],
      ["七小对", sh.qiduizi],
      ["碰碰胡", sh.pengpenghu],
      ["清一色", sh.qingyise],
    ];
    for (const [name, val] of items) {
      const pill = document.createElement("div");
      pill.className = `shanten-pill${val <= 0 ? " tenpai" : ""}`;
      const txt = val >= 50 ? "—" : val < 0 ? "胡!" : val === 0 ? "听牌" : `${val}向`;
      pill.innerHTML = `<div class="shanten-name">${name}</div><div class="shanten-val">${txt}</div>`;
      grid.appendChild(pill);
    }
  }

  const ev = st.last_eval;
  const badge = document.getElementById("last-grade-badge");
  const expEl = document.getElementById("coach-explanation");
  const tipEl = document.getElementById("coach-tip");
  if (ev) {
    badge.className = `grade-badge grade-${ev.grade}`;
    badge.textContent = `${ev.grade_cn}（EV差 -${ev.ev_loss.toFixed(2)}）`;
    expEl.textContent = ev.explanation;
    tipEl.textContent = ev.coaching_tip;
    if (coachToggleDot) {
      coachToggleDot.className = `coach-dot coach-dot--${ev.grade}`;
    }
  } else {
    badge.className = "grade-badge grade-green";
    badge.textContent = "等待出牌";
    expEl.textContent = "点一下手牌即可选中并高亮全场已打出的相同牌，再点一次打出；电脑和手机/iPad 触屏均可顺滑操作。";
    tipEl.textContent = "提示：牌面右上「将」字标注 2/5/8 将牌；开启「提示」可查看绿框推荐牌与放铳风险条。";
    if (coachToggleDot) {
      coachToggleDot.className = "coach-dot coach-dot--green";
    }
  }

  const recList = document.getElementById("rec-list");
  const hintSec = document.getElementById("hint-section");
  const recs = st.telemetry?.top_recommendations || [];
  hintSec.classList.toggle("view-hidden", !chkHint.checked);
  renderRecommendationList(recList, recs);

  const feed = document.getElementById("event-feed");
  feed.innerHTML = "";
  const logs = [...(st.recent_logs || [])].reverse();
  if (logs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "event-item";
    empty.dataset.placeholder = "1";
    empty.textContent = "发牌完成，等待本局第 1 手出牌...";
    feed.appendChild(empty);
  } else {
    for (const line of logs) {
      const div = document.createElement("div");
      div.className = "event-item";
      div.textContent = line;
      feed.appendChild(div);
    }
  }
}

function renderRecommendationList(container, recs) {
  container.innerHTML = "";
  if (!recs || recs.length === 0) {
    container.innerHTML = `<div class="rec-meta">当前无可评估动作或提示已关闭</div>`;
    return;
  }
  recs.forEach((r, idx) => {
    const row = document.createElement("div");
    row.className = `rec-row${idx === 0 ? " top-1" : ""}`;
    row.innerHTML = `
      <div class="rec-main">
        <span>#${idx + 1} ${r.label} · ${r.best_path}</span>
        <span class="rec-meta">${r.best_shanten}向听 · 进张 ${r.ukeire} 张 · 攻 ${r.offensive_ev.toFixed(2)} / 险 -${r.danger_cost.toFixed(2)}</span>
      </div>
      <span class="rec-ev">EV ${r.total_ev >= 0 ? "+" : ""}${r.total_ev.toFixed(2)}</span>
    `;
    container.appendChild(row);
  });
}

// =========================================================================
// Modals: Blunder Intercept, Single-Hand Review & Full Series Summary
// =========================================================================

function openBlunderModal(ev) {
  document.getElementById("blunder-summary").textContent = ev.explanation;
  document.getElementById("blunder-tip").textContent = ev.coaching_tip;
  renderRecommendationList(document.getElementById("blunder-top3"), ev.top_recommendations);
  modalBlunder.classList.remove("view-hidden");
}

function openReviewModal(summary) {
  if (!summary) return;
  const ser = appState.gameState?.series;
  const titleEl = document.getElementById("review-title");
  if (titleEl && ser) {
    const tag = ser.total_hands > 0 ? `第 ${ser.hand_index}/${ser.total_hands} 局` : `第 ${ser.hand_index} 局`;
    titleEl.textContent = `${tag} · 结算与 AI 全盘复盘`;
  }

  const banner = document.getElementById("review-win-banner");
  if (summary.winners.length === 0) {
    banner.textContent = "本局荒庄（流局）。";
  } else {
    const parts = summary.winners.map((w, idx) => {
      const det = summary.details[String(w)];
      const dahuTxt = det.dahu_names.length > 0 ? det.dahu_names.join(" + ") : "258 平胡";
      return `${summary.winner_names[idx]}【${dahuTxt}，基础 ${det.base_score} 分】`;
    });
    const mode = summary.loser_name ? `${summary.loser_name} 点炮` : "自摸";
    banner.textContent = `${mode}：${parts.join("；")} | 四家本局净分：[${summary.round_scores.join(", ")}]`;
  }

  const niaoEl = document.getElementById("review-niao");
  if (summary.niao_tiles && summary.niao_tiles.length > 0) {
    niaoEl.classList.remove("view-hidden");
    niaoEl.innerHTML = `<strong>本局鸟牌（方位指数翻倍）：</strong>`;
    for (const nt of summary.niao_tiles) {
      niaoEl.appendChild(createTileElement(nt, { size: "sm" }));
    }
  } else {
    niaoEl.classList.add("view-hidden");
  }

  // Live 4-seat cumulative standings strip inside review modal
  const stripEl = document.getElementById("review-series-strip");
  if (stripEl) {
    stripEl.innerHTML = "";
    if (ser && Array.isArray(ser.rankings)) {
      ser.rankings.forEach((r, idx) => {
        const chip = document.createElement("div");
        chip.className = `standing-chip${r.seat === 0 ? " standing-chip--human" : ""}`;
        const sc = r.total_score > 0 ? `+${r.total_score}` : `${r.total_score}`;
        chip.innerHTML = `
          <span class="standing-rank">#${idx + 1}</span>
          <span class="standing-name">${r.name}</span>
          <span class="standing-tag">${r.ai_label}</span>
          <span class="standing-score ${r.total_score > 0 ? "val-pos" : r.total_score < 0 ? "val-neg" : ""}">${sc}</span>
        `;
        stripEl.appendChild(chip);
      });
    }
  }

  const rev = summary.review;
  const kpis = document.getElementById("review-kpis");
  kpis.innerHTML = `
    <div class="kpi-box"><div class="kpi-num">${rev.rating_score}</div><div class="kpi-lbl">本局综合评分</div></div>
    <div class="kpi-box"><div class="kpi-num">${rev.agreement_rate}%</div><div class="kpi-lbl">AI 好手一致率</div></div>
    <div class="kpi-box"><div class="kpi-num" style="color:var(--red-accent)">${rev.red_count}</div><div class="kpi-lbl">红灯恶手</div></div>
    <div class="kpi-box"><div class="kpi-num">-${rev.total_ev_loss.toFixed(1)}</div><div class="kpi-lbl">本局 EV 损失</div></div>
  `;

  document.getElementById("review-weakness").textContent = rev.weakness_summary;

  const blList = document.getElementById("review-blunders");
  blList.innerHTML = "";
  if (rev.key_blunders.length === 0) {
    blList.innerHTML = `<div class="rec-row top-1"><span>本局无明显恶手，表现非常稳健！</span></div>`;
  } else {
    for (const b of rev.key_blunders) {
      const row = document.createElement("div");
      row.className = "rec-row";
      row.style.flexDirection = "column";
      row.style.alignItems = "flex-start";
      row.innerHTML = `
        <div style="display:flex;justify-content:space-between;width:100%;gap:8px;">
          <strong>第 ${b.turn_index} 步（余牌 ${b.wall_remaining}）：你打【${b.chosen_label}】→ 推荐【${b.best_label}】</strong>
          <span class="grade-badge grade-${b.grade}">${b.grade_cn} -${b.ev_loss.toFixed(2)}</span>
        </div>
        <div class="rec-meta" style="color:var(--hud-text);margin-top:4px;">${b.explanation}</div>
      `;
      blList.appendChild(row);
    }
  }

  const nextBtn = document.getElementById("btn-review-next");
  if (nextBtn && ser) {
    if (ser.series_finished) {
      nextBtn.textContent = "查看本轮终局战绩报告";
    } else if (ser.total_hands > 0) {
      nextBtn.textContent = `下一局（第 ${ser.hand_index + 1}/${ser.total_hands} 局）`;
    } else {
      nextBtn.textContent = `下一局（第 ${ser.hand_index + 1} 局）`;
    }
  }

  modalReview.classList.remove("view-hidden");
}

function openSeriesSummaryModal() {
  const ser = appState.gameState?.series;
  if (!ser) return;

  const hs = ser.human_stats || {};
  const titleEl = document.getElementById("series-summary-title");
  if (titleEl) {
    if (ser.series_finished) {
      titleEl.textContent = `本轮训练完赛报告（共 ${ser.hands_completed} 局）`;
    } else if (ser.total_hands > 0) {
      titleEl.textContent = `本轮实时战绩（已完成 ${ser.hands_completed} / ${ser.total_hands} 局）`;
    } else {
      titleEl.textContent = `自由模式实时战绩（已完成 ${ser.hands_completed} 局）`;
    }
  }

  const bannerEl = document.getElementById("series-summary-banner");
  if (bannerEl) {
    const rankIdx = (ser.rankings || []).findIndex((r) => r.seat === 0) + 1;
    const sc = hs.total_score ?? 0;
    const scStr = sc > 0 ? `+${sc}` : `${sc}`;
    if (ser.hands_completed === 0) {
      bannerEl.textContent = "本轮尚未完结任何一局，打完第一局后将自动累计四家积分、胡牌率、放铳率与全轮恶手复盘。";
    } else {
      bannerEl.textContent =
        `当前排名：第 ${rankIdx} 名 | 综合评级：【${hs.grade}】 | 累计净分 ${scStr} 分（场均 ${hs.avg_score >= 0 ? "+" : ""}${hs.avg_score}） | 自摸 ${hs.zimo_count} 次 · 大胡 ${hs.dahu_count} 次`;
    }
  }

  // 4-seat rankings table
  const rankEl = document.getElementById("series-rankings");
  if (rankEl) {
    const rowsHtml = (ser.rankings || [])
      .map((r, idx) => {
        const scClass = r.total_score > 0 ? "val-pos" : r.total_score < 0 ? "val-neg" : "";
        const scText = r.total_score > 0 ? `+${r.total_score}` : `${r.total_score}`;
        return `
          <tr class="${r.seat === 0 ? "rank-row--human" : ""}">
            <td class="rank-num">#${idx + 1}</td>
            <td><strong>${r.name}</strong> <span class="badge-tag tag-model">${r.ai_label}</span></td>
            <td class="rank-score ${scClass}">${scText}</td>
            <td>${r.win_rate}% <span class="rank-sub">(${r.wins}局)</span></td>
            <td>${r.deal_in_rate}% <span class="rank-sub">(${r.deal_ins}次)</span></td>
          </tr>
        `;
      })
      .join("");
    rankEl.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>名次</th>
            <th>座位与 AI 模型</th>
            <th>累计净分</th>
            <th>胡牌率</th>
            <th>放铳率</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
  }

  // Human KPIs
  const kpisEl = document.getElementById("series-kpis");
  if (kpisEl) {
    kpisEl.innerHTML = `
      <div class="kpi-box"><div class="kpi-num">${hs.grade ?? "—"}</div><div class="kpi-lbl">本轮评级</div></div>
      <div class="kpi-box"><div class="kpi-num">${hs.win_rate ?? 0}%</div><div class="kpi-lbl">个人胡牌率</div></div>
      <div class="kpi-box"><div class="kpi-num" style="color:var(--red-accent)">${hs.deal_in_rate ?? 0}%</div><div class="kpi-lbl">个人放铳率</div></div>
      <div class="kpi-box"><div class="kpi-num">${hs.accuracy_rate ?? 100}%</div><div class="kpi-lbl">AI 好手一致率（EV均损 -${(hs.avg_ev_loss ?? 0).toFixed(2)}）</div></div>
    `;
  }

  // Per-hand score ledger chips
  const ledgerEl = document.getElementById("series-ledger");
  if (ledgerEl) {
    ledgerEl.innerHTML = "";
    const hist = ser.hand_history || [];
    if (hist.length === 0) {
      ledgerEl.innerHTML = `<div class="rec-meta">暂无已完结局记录</div>`;
    } else {
      for (const h of hist) {
        const chip = document.createElement("div");
        const sc = h.human_score;
        const cls = sc > 0 ? "ledger-chip--pos" : sc < 0 ? "ledger-chip--neg" : "";
        const tag = h.human_won ? "胡" : h.human_deal_in ? "铳" : "平";
        chip.className = `ledger-chip ${cls}`;
        chip.title = `第 ${h.hand_index} 局：四家净分 [${(h.round_scores || []).join(", ")}]，恶手 ${h.red_count} 次`;
        chip.innerHTML = `<span class="ledger-idx">第${h.hand_index}局·${tag}</span><strong>${sc > 0 ? "+" : ""}${sc}</strong>`;
        ledgerEl.appendChild(chip);
      }
    }
  }

  // Top worst blunders across the entire series
  const blEl = document.getElementById("series-blunders");
  if (blEl) {
    blEl.innerHTML = "";
    const blunders = ser.worst_blunders || [];
    if (blunders.length === 0) {
      blEl.innerHTML = `<div class="rec-row top-1"><span>本轮目前尚无红/黄灯明显失误，继续保持！</span></div>`;
    } else {
      for (const b of blunders) {
        const row = document.createElement("div");
        row.className = "rec-row";
        row.style.flexDirection = "column";
        row.style.alignItems = "flex-start";
        row.innerHTML = `
          <div style="display:flex;justify-content:space-between;width:100%;gap:8px;flex-wrap:wrap;">
            <strong>第 ${b.hand_index} 局 · 第 ${b.turn_index} 步（余牌 ${b.wall_remaining}）：你打【${b.chosen_label}】→ 推荐【${b.best_label}】</strong>
            <span class="grade-badge grade-${b.grade}">${b.grade_cn} -${Number(b.ev_loss).toFixed(2)}</span>
          </div>
          <div class="rec-meta" style="color:var(--hud-text);margin-top:4px;">${b.explanation}</div>
        `;
        blEl.appendChild(row);
      }
    }
  }

  modalSeriesSummary.classList.remove("view-hidden");
}

// =========================================================================
// Mode 2: Heqie Drill Studio (Two-step tap-to-select + same-tile highlight)
// =========================================================================

async function loadNextDrill() {
  clearDrillSelection();
  document.getElementById("drill-title").textContent = "正在生成长沙麻将特训牌局...";
  const q = await apiPost("/api/drill/next", { category: appState.drillCategory });
  appState.currentDrill = q;
  renderDrill(q);
}

function selectDrillHandTile(idx, tileId, actId) {
  if (appState.drillSelectedIndex === idx && actId !== undefined) {
    clearDrillSelection();
    submitDrillAnswer(actId);
    return;
  }

  soundFX.playSelectTick();
  appState.drillSelectedIndex = idx;
  appState.drillSelectedTileId = tileId;
  appState.drillSelectedActId = actId ?? null;

  document.querySelectorAll("#drill-hand .mj-tile").forEach((el, i) => {
    el.classList.toggle("mj-tile--selected", i === idx);
  });
  applySameTileHighlight(tileId, { scope: "drill", isSelected: true, isPlayable: actId !== undefined });
}

function renderDrill(q) {
  clearDrillSelection();
  document.getElementById("drill-title").textContent = `[${q.category_cn}] ${q.title}`;
  document.getElementById("drill-meta").textContent = `剩余牌墙 ${q.wall_remaining} 张`;
  document.getElementById("drill-desc").textContent = q.scenario_desc;
  document.getElementById("drill-result").classList.add("view-hidden");

  const oppWrap = document.getElementById("drill-opponents");
  oppWrap.innerHTML = "";
  for (const opp of q.opponents) {
    const box = document.createElement("div");
    box.className = "drill-opp-box";
    box.innerHTML = `<div class="drill-opp-title">${opp.name}${opp.is_kong_locked ? " · 杠锁听牌" : ""}</div>`;

    if (opp.melds.length > 0) {
      const mRow = document.createElement("div");
      mRow.className = "opp-melds";
      mRow.style.justifyContent = "flex-start";
      renderMelds(mRow, opp.melds, "xs");
      box.appendChild(mRow);
    }
    const rRow = document.createElement("div");
    rRow.className = "river";
    rRow.style.justifyContent = "flex-start";
    renderRiver(rRow, opp.discards, false);
    box.appendChild(rRow);
    oppWrap.appendChild(box);
  }

  renderMelds(document.getElementById("drill-melds"), q.melds, "sm");

  const discardMap = new Map();
  const specials = [];
  for (const la of q.legal_actions) {
    if (la.is_discard) discardMap.set(la.tile, la.action);
    else specials.push(la);
  }

  const spBar = document.getElementById("drill-special-actions");
  spBar.innerHTML = "";
  for (const sa of specials) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = sa.action >= 54 && sa.action <= 80 ? "action-btn action-btn--kong" : "action-btn action-btn--meld";
    btn.textContent = sa.label;
    btn.addEventListener("click", () => submitDrillAnswer(sa.action));
    spBar.appendChild(btn);
  }

  const handEl = document.getElementById("drill-hand");
  handEl.innerHTML = "";
  q.hand_tiles.forEach((t, idx) => {
    const actId = discardMap.get(t);
    const playable = actId !== undefined;
    handEl.appendChild(
      createTileElement(t, {
        size: "lg",
        playable,
        onClick: playable ? () => selectDrillHandTile(idx, t, actId) : null,
        onHoverEnter: () => {
          if (playable) soundFX.playSelectTick();
          applySameTileHighlight(t, {
            scope: "drill",
            isSelected: appState.drillSelectedIndex === idx,
            isPlayable: playable,
          });
        },
        onHoverLeave: () => {
          if (appState.drillSelectedTileId !== null) {
            applySameTileHighlight(appState.drillSelectedTileId, {
              scope: "drill",
              isSelected: true,
              isPlayable: true,
            });
          } else {
            applySameTileHighlight(null, { scope: "drill" });
          }
        },
      })
    );
  });
}

async function submitDrillAnswer(action) {
  if (!appState.currentDrill) return;
  soundFX.playTileClack(1.0);
  const resp = await apiPost("/api/drill/answer", {
    drill_id: appState.currentDrill.drill_id,
    action,
  });
  const ev = resp.evaluation;
  if (ev.grade === "red") soundFX.playBlunderAlert();
  else if (ev.grade === "green") soundFX.playCallout("meld");

  const resCard = document.getElementById("drill-result");
  resCard.classList.remove("view-hidden");
  const badge = document.getElementById("drill-grade-badge");
  badge.className = `grade-badge grade-${ev.grade}`;
  badge.textContent = `${ev.grade_cn}（EV差 -${ev.ev_loss.toFixed(2)}）`;

  document.getElementById("drill-compare-title").textContent =
    `你的选择：${ev.chosen_label}  |  AI 最优解：${ev.best_label}`;
  document.getElementById("drill-explanation").textContent = ev.explanation;
  document.getElementById("drill-tip").textContent = ev.coaching_tip;
  renderRecommendationList(document.getElementById("drill-top3"), ev.top_recommendations);
}

init();
