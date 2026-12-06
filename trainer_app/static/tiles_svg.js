/**
 * High-Resolution Commercial-Grade Chinese 3D Mahjong Tile Renderer (0..26).
 * Uses studio-rendered 3D porcelain & emerald-jade tile shells (`shell_stand.png`)
 * paired with painted high-res Chinese artwork sprites (`face_00.png` .. `face_26.png`):
 *   0..8   : 一萬..九萬 (Sculpted Chinese brush calligraphy)
 *   9..17  : 1筒..9筒  (Cloisonné peony 1-Tong & embossed plum-blossom coins)
 *   18..26 : 1条..9条  (Hand-painted Chinese peacock 幺鸡 & sculpted jade bamboo)
 */

const SUIT_CN = ["万", "筒", "条"];
const ASSET_VER = "v3";

export function is258Tile(tileId) {
  if (tileId < 0 || tileId > 26) return false;
  const r = (tileId % 9) + 1;
  return r === 2 || r === 5 || r === 8;
}

export function tileLabel(tileId) {
  if (tileId < 0 || tileId > 26) return "暗牌";
  return `${(tileId % 9) + 1}${SUIT_CN[Math.floor(tileId / 9)]}`;
}

export function faceImageUrl(tileId) {
  const pad = String(tileId).padStart(2, "0");
  return `/static/assets/tiles/face_${pad}.png?${ASSET_VER}`;
}

export const SHELL_STAND_URL = `/static/assets/tiles/shell_stand.png?${ASSET_VER}`;

// Preload all 27 painted tile faces + 3D tile shell once for instant zero-flicker rendering
(function preloadTileAssets() {
  if (typeof Image === "undefined") return;
  const s = new Image();
  s.src = SHELL_STAND_URL;
  for (let i = 0; i < 27; i++) {
    const img = new Image();
    img.src = faceImageUrl(i);
  }
})();

export function renderTileInnerHTML(tileId, { useStandShell = false, show258 = true, calledBadge = "" } = {}) {
  if (tileId < 0 || tileId > 26) {
    return `<div class="tile-back-inner"></div>`;
  }
  const mark = show258 && is258Tile(tileId) ? `<span class="badge-258" title="258 将牌">将</span>` : "";
  const cTag = calledBadge ? `<span class="badge-called">${calledBadge}</span>` : "";

  if (useStandShell) {
    return `
      <img class="tile-shell-img" src="${SHELL_STAND_URL}" alt="" draggable="false" />
      <img class="tile-face-img tile-face-img--stand" src="${faceImageUrl(tileId)}" alt="${tileLabel(tileId)}" draggable="false" />
      ${mark}${cTag}
    `;
  }

  return `
    <div class="tile-face-gloss"></div>
    <img class="tile-face-img tile-face-img--flat" src="${faceImageUrl(tileId)}" alt="${tileLabel(tileId)}" draggable="false" />
    ${mark}${cTag}
  `;
}

export function createTileElement(tileId, options = {}) {
  const {
    size = "md",       // "xs" | "sm" | "md" | "lg" | "kong" | "stand-north" | "stand-side"
    playable = false,
    drawn = false,
    selected = false,
    danger = 0,
    recommended = false,
    latestDiscard = false,
    chiPartner = false,
    sameMatch = false,
    calledHighlight = false,
    calledBadge = "",
    show258 = true,
    onClick = null,
    onHoverEnter = null,
    onHoverLeave = null,
  } = options;

  const el = document.createElement(playable || onClick ? "button" : "div");
  if (playable || onClick) el.type = "button";

  const useStandShell = tileId >= 0 && (size === "lg" || size === "kong");

  el.className = `mj-tile mj-tile--${size}`;
  if (useStandShell) el.classList.add("mj-tile--shell");
  if (tileId < 0) el.classList.add("mj-tile--back");
  if (playable) el.classList.add("mj-tile--playable");
  if (drawn) el.classList.add("mj-tile--drawn");
  if (selected) el.classList.add("mj-tile--selected");
  if (recommended) el.classList.add("mj-tile--recommended");
  if (latestDiscard) el.classList.add("mj-tile--latest");
  if (chiPartner) el.classList.add("mj-tile--chi-highlight");
  if (sameMatch) el.classList.add("mj-tile--same-match");
  if (calledHighlight) el.classList.add("mj-tile--called-mid");

  el.dataset.tileId = String(tileId);
  el.title = tileLabel(tileId);
  el.setAttribute("aria-label", tileLabel(tileId));

  if (size === "stand-north" || size === "stand-side") {
    el.innerHTML = `
      <span class="c3d-shadow"></span>
      <span class="c3d-front"></span>
      <span class="c3d-left"></span>
      <span class="c3d-right"></span>
      <span class="c3d-top"></span>
    `;
  } else if (size === "xs") {
    const faceHTML = renderTileInnerHTML(tileId, {
      useStandShell: false,
      show258: false,
      calledBadge,
    });
    const beaconHTML = latestDiscard ? `<span class="discard-beacon">▼</span>` : "";
    el.innerHTML = `
      <span class="c3d-shadow"></span>
      <span class="c3d-front"></span>
      <span class="c3d-left"></span>
      <span class="c3d-right"></span>
      <span class="c3d-top">${faceHTML}${beaconHTML}</span>
    `;
  } else {
    el.innerHTML = renderTileInnerHTML(tileId, {
      useStandShell,
      show258: show258 && (size === "lg" || size === "md" || size === "kong"),
      calledBadge,
    });
    if (latestDiscard) {
      const beacon = document.createElement("span");
      beacon.className = "discard-beacon";
      beacon.textContent = "▼";
      el.appendChild(beacon);
    }
  }

  if (danger > 0.35 && playable) {
    const bar = document.createElement("span");
    bar.className = `tile-danger-bar ${danger > 0.65 ? "danger-high" : "danger-mid"}`;
    bar.title = `放铳风险指数 ${(danger * 100).toFixed(0)}%`;
    el.appendChild(bar);
  }

  if (onClick) {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      onClick(e);
    });
  }
  if (onHoverEnter) {
    el.addEventListener("pointerenter", (e) => {
      if (e.pointerType === "mouse") onHoverEnter(e);
    });
  }
  if (onHoverLeave) {
    el.addEventListener("pointerleave", (e) => {
      if (e.pointerType === "mouse") onHoverLeave(e);
    });
  }

  return el;
}
