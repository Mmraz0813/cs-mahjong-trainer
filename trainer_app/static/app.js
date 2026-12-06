import { createTileElement, tileLabel } from "/static/tiles_svg.js";

const PHASE_CN = {
  TURN_ACTION: "轮到你出牌",
  CLAIM_RESPONSE: "吃碰杠胡响应",
  QIANG_RESPONSE: "抢补 / 抢杠响应",
  KONG_FLIP_SELF: "开杠翻牌结算",
  KONG_FLIP_PAO: "杠上炮响应",
  HAIDI_ASK: "海底捞月抉择",
  HAIDI_SELF: "海底自摸判定",
  HAIDI_PAO: "海底炮响应",
  GAME_OVER: "本局结束",
};

const appState = {
  mode: "sparring", // "sparring" | "drill"
  sessionId: null,
  gameState: null,
  pendingBlunderAction: null,
  dealer: 0,
  drillCategory: "all",
  currentDrill: null,
  drillAnswered: false,
  busy: false,
};

// DOM Elements
const tabSparring = document.getElementById("tab-sparring");
const tabDrill = document.getElementById("tab-drill");
const viewSparring = document.getElementById("view-sparring");
const viewDrill = document.getElementById("view-drill");
const sparringControls = document.getElementById("sparring-controls");

const tierSelect = document.getElementById("tier-select");
const chkIntercept = document.getElementById("chk-intercept");
const chkHint = document.getElementById("chk-hint");
const btnUndo = document.getElementById("btn-undo");
const btnNewGame = document.getElementById("btn-new-game");

const modalBlunder = document.getElementById("modal-blunder");
const modalReview = document.getElementById("modal-review");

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

// =========================================================================
// Initialization & Mode Switching
// =========================================================================

async function init() {
  const res = await fetch("/api/status");
  const status = await res.json();
  tierSelect.innerHTML = "";
  for (const t of status.tiers) {
    const opt = document.createElement("option");
    opt.value = t.id;
    opt.textContent = t.ready ? t.label : `${t.label}（待Colab训完）`;
    opt.disabled = !t.ready;
    if (t.id === "wb_ev") opt.selected = true;
    tierSelect.appendChild(opt);
  }
  if (status.neural_tiers_loaded.includes("master")) {
    tierSelect.value = "master";
    document.getElementById("neural-tag").textContent = "Lv.5 大师模型 + 白盒解说";
  }

  bindEvents();
  await startNewGame();
}

function bindEvents() {
  tabSparring.addEventListener("click", () => switchMode("sparring"));
  tabDrill.addEventListener("click", () => switchMode("drill"));

  btnNewGame.addEventListener("click", () => {
    appState.dealer = (appState.dealer + 1) % 4;
    startNewGame();
  });

  btnUndo.addEventListener("click", handleUndo);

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
    renderGame();
  });

  chkIntercept.addEventListener("change", () => {
    // Takes effect on next game or immediate UI flag
    if (appState.gameState) {
      appState.gameState.intercept_blunder = chkIntercept.checked;
    }
  });

  // Blunder modal buttons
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

  // Review modal buttons
  document.getElementById("btn-close-review").addEventListener("click", () => {
    modalReview.classList.add("view-hidden");
  });
  document.getElementById("btn-review-next").addEventListener("click", () => {
    modalReview.classList.add("view-hidden");
    appState.dealer = (appState.dealer + 1) % 4;
    startNewGame();
  });

  // Drill Studio controls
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
// Mode 1: Live Sparring Table
// =========================================================================

async function startNewGame() {
  if (appState.busy) return;
  appState.busy = true;
  try {
    modalReview.classList.add("view-hidden");
    modalBlunder.classList.add("view-hidden");
    const state = await apiPost("/api/game/new", {
      opponent_tier: tierSelect.value || "wb_ev",
      intercept_blunder: chkIntercept.checked,
      show_hint: chkHint.checked,
      dealer: appState.dealer,
    });
    appState.sessionId = state.session_id;
    appState.gameState = state;
    renderGame();
    if (state.done) {
      openReviewModal(state.win_summary);
    }
  } finally {
    appState.busy = false;
  }
}

async function sendPlayerAction(action, force = false) {
  if (appState.busy || !appState.sessionId) return;
  appState.busy = true;
  try {
    const resp = await apiPost("/api/game/action", {
      session_id: appState.sessionId,
      action,
      force: force || !chkIntercept.checked,
      show_hint: chkHint.checked,
    });
    if (resp.intercepted) {
      appState.pendingBlunderAction = action;
      openBlunderModal(resp.evaluation);
      return;
    }
    appState.gameState = resp.state;
    renderGame();
    if (resp.state.done) {
      openReviewModal(resp.state.win_summary);
    }
  } finally {
    appState.busy = false;
  }
}

async function handleUndo() {
  if (appState.busy || !appState.sessionId) return;
  appState.busy = true;
  try {
    const resp = await apiPost("/api/game/undo", {
      session_id: appState.sessionId,
      show_hint: chkHint.checked,
    });
    appState.gameState = resp.state;
    modalReview.classList.add("view-hidden");
    renderGame();
  } finally {
    appState.busy = false;
  }
}

function renderGame() {
  const st = appState.gameState;
  if (!st) return;

  btnUndo.disabled = !st.can_undo;
  document.getElementById("wall-remaining").textContent = String(st.wall_remaining);
  document.getElementById("phase-label").textContent = PHASE_CN[st.phase] || st.phase;

  // Render offered spotlight tiles
  const offeredBox = document.getElementById("offered-box");
  const offeredTilesEl = document.getElementById("offered-tiles");
  if (st.offered_tiles && st.offered_tiles.length > 0 && !st.done) {
    offeredBox.classList.remove("view-hidden");
    offeredTilesEl.innerHTML = "";
    for (const t of st.offered_tiles) {
      offeredTilesEl.appendChild(createTileElement(t, { size: "sm" }));
    }
  } else {
    offeredBox.classList.add("view-hidden");
  }

  // Render all 4 seats
  for (const p of st.players) {
    renderSeatBadge(p);
    renderMelds(document.getElementById(`melds-${p.seat}`), p.melds, p.seat === 0 ? "sm" : "xs");
    renderRiver(document.getElementById(`river-${p.seat}`), p.discards);
    if (p.seat !== 0) {
      renderOpponentHand(document.getElementById(`hand-${p.seat}`), p, st.done);
    }
  }

  renderHumanHandAndActions(st);
  renderCoachPanel(st);
}

function renderSeatBadge(p) {
  const el = document.getElementById(`badge-${p.seat}`);
  el.classList.toggle("active-seat", p.is_active);
  const scoreClass = p.round_score < 0 ? "seat-score neg" : "seat-score";
  const scoreSign = p.round_score > 0 ? `+${p.round_score}` : `${p.round_score}`;
  const tags = [];
  if (p.is_dealer) tags.push(`<span class="badge-tag tag-dealer">庄</span>`);
  if (p.is_kong_locked) tags.push(`<span class="badge-tag tag-kong-lock">杠锁</span>`);
  for (const qh of p.qishou_hits) {
    tags.push(`<span class="badge-tag tag-qishou">${qh}</span>`);
  }
  el.innerHTML = `<span>${p.name}</span>${tags.join("")}<span class="${scoreClass}">${scoreSign}</span>`;
}

function renderMelds(container, melds, size) {
  container.innerHTML = "";
  for (const m of melds) {
    const grp = document.createElement("div");
    grp.className = "meld-group";
    for (const t of m.tiles) {
      grp.appendChild(createTileElement(t, { size }));
    }
    container.appendChild(grp);
  }
}

function renderRiver(container, discards) {
  container.innerHTML = "";
  for (const t of discards) {
    container.appendChild(createTileElement(t, { size: "xs" }));
  }
}

function renderOpponentHand(container, player, revealed) {
  container.innerHTML = "";
  const tiles = revealed ? player.hand_tiles : Array(player.hand_count).fill(-1);
  // Keep side racks compact
  const size = "xs";
  for (const t of tiles) {
    container.appendChild(createTileElement(t, { size }));
  }
}

function renderHumanHandAndActions(st) {
  const me = st.players[0];
  const handEl = document.getElementById("hand-0");
  const actionBar = document.getElementById("action-bar");
  handEl.innerHTML = "";
  actionBar.innerHTML = "";

  // Map discard legal actions
  const legalDiscardMap = new Map();
  const specialActions = [];
  for (const la of st.legal_actions) {
    if (la.is_discard) {
      legalDiscardMap.set(la.tile, la.action);
    } else {
      specialActions.push(la);
    }
  }

  // Highlight AI top recommendation tile if Hint is enabled
  let recTile = null;
  const recs = st.telemetry?.top_recommendations || [];
  if (chkHint.checked && recs.length > 0 && recs[0].action < 27) {
    recTile = recs[0].action;
  }

  const dangerMap = chkHint.checked ? (st.telemetry?.hand_danger || {}) : {};
  const drawnTile = st.last_drawn_tile;
  let separatedDrawn = false;

  // Render sorted hand with drawn tile separated slightly on the right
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
    const playable = !st.done && actId !== undefined;
    const tileEl = createTileElement(t, {
      size: "lg",
      playable,
      drawn: isDrawnSlot,
      danger: Number(dangerMap[t] || 0),
      recommended: playable && recTile === t,
      onClick: playable ? () => sendPlayerAction(actId) : null,
    });
    handEl.appendChild(tileEl);
  });

  // Render non-discard action buttons (胡 / 开杠 / 补张 / 碰 / 吃 / 过 / 海底 / 中途四喜)
  for (const sa of specialActions) {
    const btn = document.createElement("button");
    btn.type = "button";
    let cls = "action-btn action-btn--meld";
    if (sa.action === 85) cls = "action-btn action-btn--hu";
    else if (sa.action >= 54 && sa.action <= 80) cls = "action-btn action-btn--kong";
    else if (sa.action === 86 || sa.action === 88) cls = "action-btn action-btn--pass";
    btn.className = cls;
    btn.textContent = sa.label;
    btn.addEventListener("click", () => sendPlayerAction(sa.action));
    actionBar.appendChild(btn);
  }

  if (st.done) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-gold";
    btn.textContent = "查看本局全盘复盘报告";
    btn.addEventListener("click", () => openReviewModal(st.win_summary));
    actionBar.appendChild(btn);
  }
}

function renderCoachPanel(st) {
  // 1. 5-Path Shanten Grid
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

  // 2. Last move evaluation
  const ev = st.last_eval;
  const badge = document.getElementById("last-grade-badge");
  const expEl = document.getElementById("coach-explanation");
  const tipEl = document.getElementById("coach-tip");
  if (ev) {
    badge.className = `grade-badge grade-${ev.grade}`;
    badge.textContent = `${ev.grade_cn}（EV差 -${ev.ev_loss.toFixed(2)}）`;
    expEl.textContent = ev.explanation;
    tipEl.textContent = ev.coaching_tip;
  } else {
    badge.className = "grade-badge grade-green";
    badge.textContent = "等待出牌";
    expEl.textContent = "点击下方手牌即可出牌；开启「恶手拦截」后，当你打出明显大失误时教练会自动拦下并讲解。";
    tipEl.textContent = "提示：金色右上小点标注的是 2 / 5 / 8 将牌；开启「实时提示」可查看每张牌的放铳风险与 TOP-3 推荐。";
  }

  // 3. Top-3 Recommendations
  const recList = document.getElementById("rec-list");
  const hintSec = document.getElementById("hint-section");
  const recs = st.telemetry?.top_recommendations || [];
  hintSec.classList.toggle("view-hidden", !chkHint.checked);
  renderRecommendationList(recList, recs);

  // 4. Event feed
  const feed = document.getElementById("event-feed");
  feed.innerHTML = "";
  const logs = [...(st.recent_logs || [])].reverse();
  if (logs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "event-item";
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
// Modals: Blunder Intercept & Full Hand Review
// =========================================================================

function openBlunderModal(ev) {
  document.getElementById("blunder-summary").textContent = ev.explanation;
  document.getElementById("blunder-tip").textContent = ev.coaching_tip;
  renderRecommendationList(document.getElementById("blunder-top3"), ev.top_recommendations);
  modalBlunder.classList.remove("view-hidden");
}

function openReviewModal(summary) {
  if (!summary) return;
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

  const rev = summary.review;
  const kpis = document.getElementById("review-kpis");
  kpis.innerHTML = `
    <div class="kpi-box"><div class="kpi-num">${rev.rating_score}</div><div class="kpi-lbl">综合评分</div></div>
    <div class="kpi-box"><div class="kpi-num">${rev.agreement_rate}%</div><div class="kpi-lbl">AI 好手一致率</div></div>
    <div class="kpi-box"><div class="kpi-num" style="color:var(--grade-red)">${rev.red_count}</div><div class="kpi-lbl">红灯恶手</div></div>
    <div class="kpi-box"><div class="kpi-num">-${rev.total_ev_loss.toFixed(1)}</div><div class="kpi-lbl">累计 EV 损失</div></div>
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
        <div style="display:flex;justify-content:space-between;width:100%;">
          <strong>第 ${b.turn_index} 步（余牌 ${b.wall_remaining}）：你打【${b.chosen_label}】→ 推荐【${b.best_label}】</strong>
          <span class="grade-badge grade-${b.grade}">${b.grade_cn} -${b.ev_loss.toFixed(2)}</span>
        </div>
        <div class="rec-meta" style="color:var(--ink-primary);margin-top:4px;">${b.explanation}</div>
      `;
      blList.appendChild(row);
    }
  }

  modalReview.classList.remove("view-hidden");
}

// =========================================================================
// Mode 2: Heqie Drill Studio
// =========================================================================

async function loadNextDrill() {
  const q = await apiPost("/api/drill/next", { category: appState.drillCategory });
  appState.currentDrill = q;
  appState.drillAnswered = false;
  renderDrill(q);
}

function renderDrill(q) {
  document.getElementById("drill-title").textContent = `[${q.category_cn}] ${q.title}`;
  document.getElementById("drill-meta").textContent = `剩余牌墙 ${q.wall_remaining} 张`;
  document.getElementById("drill-desc").textContent = q.scenario_desc;
  document.getElementById("drill-result").classList.add("view-hidden");

  // Opponents melds & discards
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
    renderRiver(rRow, opp.discards);
    box.appendChild(rRow);
    oppWrap.appendChild(box);
  }

  // Own melds
  renderMelds(document.getElementById("drill-melds"), q.melds, "sm");

  // Legal discard tiles & special actions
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
  for (const t of q.hand_tiles) {
    const actId = discardMap.get(t);
    handEl.appendChild(
      createTileElement(t, {
        size: "lg",
        playable: actId !== undefined,
        onClick: actId !== undefined ? () => submitDrillAnswer(actId) : null,
      })
    );
  }
}

async function submitDrillAnswer(action) {
  if (!appState.currentDrill) return;
  const resp = await apiPost("/api/drill/answer", {
    drill_id: appState.currentDrill.drill_id,
    action,
  });
  appState.drillAnswered = true;
  const ev = resp.evaluation;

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
