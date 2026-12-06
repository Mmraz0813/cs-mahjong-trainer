/**
 * Carved Porcelain 3D SVG Tile Renderer for all 27 Changsha Mahjong tiles (0..26).
 * 0..8   : 1万..9万 (Characters / Wan)
 * 9..17  : 1筒..9筒 (Lotus Coins / Tong)
 * 18..26 : 1条..9条 (Carved Bamboo / Tiao)
 */

const CN_NUMERALS = ["一", "二", "三", "四", "五", "六", "七", "八", "九"];
const SUIT_CN = ["万", "筒", "条"];

export function is258Tile(tileId) {
  if (tileId < 0 || tileId > 26) return false;
  const r = (tileId % 9) + 1;
  return r === 2 || r === 5 || r === 8;
}

export function tileLabel(tileId) {
  if (tileId < 0 || tileId > 26) return "暗牌";
  return `${(tileId % 9) + 1}${SUIT_CN[Math.floor(tileId / 9)]}`;
}

function renderWanSVG(rank) {
  const num = CN_NUMERALS[rank - 1];
  return `
    <svg viewBox="0 0 60 80" class="tile-svg" aria-hidden="true">
      <rect x="4" y="4" width="52" height="72" rx="5" fill="none" stroke="rgba(180,152,102,0.24)" stroke-width="1"/>
      <text x="30" y="32" text-anchor="middle" font-size="25" font-weight="900"
            fill="#14233b" font-family="'Kaiti SC','STKaiti','Noto Serif SC',serif">${num}</text>
      <line x1="16" y1="38" x2="44" y2="38" stroke="rgba(184,32,26,0.22)" stroke-width="1"/>
      <text x="30" y="67" text-anchor="middle" font-size="31" font-weight="900"
            fill="#b91d18" font-family="'Kaiti SC','STKaiti','Noto Serif SC',serif">萬</text>
    </svg>`;
}

function lotusCoin(cx, cy, r, outerColor, innerColor = "#fbf7ee") {
  const rMid = (r * 0.66).toFixed(2);
  const rCore = (r * 0.28).toFixed(2);
  const dash = (r * 0.42).toFixed(2);
  return `
    <g>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="${outerColor}" />
      <circle cx="${cx}" cy="${cy}" r="${(r * 0.86).toFixed(2)}" fill="none" stroke="${innerColor}" stroke-width="1.2" opacity="0.9"/>
      <circle cx="${cx}" cy="${cy}" r="${rMid}" fill="none" stroke="${innerColor}" stroke-width="1.5" stroke-dasharray="${dash} ${(r * 0.24).toFixed(2)}"/>
      <circle cx="${cx}" cy="${cy}" r="${rCore}" fill="${innerColor}" />
      <circle cx="${cx}" cy="${cy}" r="${(r * 0.13).toFixed(2)}" fill="${outerColor}" />
    </g>
  `;
}

function renderTongSVG(rank) {
  const G = "#166b46"; // Deep jade
  const R = "#c2241f"; // Lacquer crimson
  const B = "#183966"; // Imperial indigo
  let shapes = "";

  if (rank === 1) {
    // Imperial ornate 1-Tong lotus wheel
    let petals = "";
    for (let i = 0; i < 8; i++) {
      const a = (i * 45 * Math.PI) / 180;
      const px = (30 + Math.cos(a) * 14.5).toFixed(1);
      const py = (40 + Math.sin(a) * 14.5).toFixed(1);
      petals += `<circle cx="${px}" cy="${py}" r="3.2" fill="#f7eed8" stroke="${G}" stroke-width="0.9"/>`;
    }
    shapes = `
      <circle cx="30" cy="40" r="21.5" fill="${G}" />
      <circle cx="30" cy="40" r="19" fill="none" stroke="#e4c273" stroke-width="1.4" />
      ${petals}
      <circle cx="30" cy="40" r="11" fill="${R}" stroke="#fbf7ee" stroke-width="1.5"/>
      <circle cx="30" cy="40" r="6.2" fill="none" stroke="#f7dfb0" stroke-width="1.3" stroke-dasharray="2.5 1.8"/>
      <circle cx="30" cy="40" r="3.4" fill="#fbf7ee" />
      <circle cx="30" cy="40" r="1.6" fill="${B}" />
    `;
  } else if (rank === 2) {
    shapes = lotusCoin(30, 23, 10.5, G) + lotusCoin(30, 57, 10.5, B);
  } else if (rank === 3) {
    shapes = lotusCoin(16, 18, 8.2, B) + lotusCoin(30, 40, 8.2, R) + lotusCoin(44, 62, 8.2, G);
  } else if (rank === 4) {
    shapes =
      lotusCoin(18, 22, 8.6, B) + lotusCoin(42, 22, 8.6, G) +
      lotusCoin(18, 58, 8.6, G) + lotusCoin(42, 58, 8.6, B);
  } else if (rank === 5) {
    shapes =
      lotusCoin(16, 19, 7.6, B) + lotusCoin(44, 19, 7.6, G) +
      lotusCoin(30, 40, 8.0, R) +
      lotusCoin(16, 61, 7.6, G) + lotusCoin(44, 61, 7.6, B);
  } else if (rank === 6) {
    shapes =
      lotusCoin(19, 17, 7.6, G) + lotusCoin(41, 17, 7.6, G) +
      lotusCoin(19, 44, 7.6, R) + lotusCoin(41, 44, 7.6, R) +
      lotusCoin(19, 63, 7.6, R) + lotusCoin(41, 63, 7.6, R);
  } else if (rank === 7) {
    shapes =
      lotusCoin(15, 14, 6.4, G) + lotusCoin(30, 21, 6.4, G) + lotusCoin(45, 28, 6.4, G) +
      lotusCoin(19, 47, 7.0, R) + lotusCoin(41, 47, 7.0, R) +
      lotusCoin(19, 64, 7.0, R) + lotusCoin(41, 64, 7.0, R);
  } else if (rank === 8) {
    const ys = [14, 31.3, 48.6, 66];
    shapes = ys.map((y) => lotusCoin(19, y, 6.6, B) + lotusCoin(41, y, 6.6, B)).join("");
  } else if (rank === 9) {
    const rows = [
      { y: 17, c: B },
      { y: 40, c: R },
      { y: 63, c: G },
    ];
    shapes = rows
      .map((row) => lotusCoin(15, row.y, 6.4, row.c) + lotusCoin(30, row.y, 6.4, row.c) + lotusCoin(45, row.y, 6.4, row.c))
      .join("");
  }

  return `<svg viewBox="0 0 60 80" class="tile-svg" aria-hidden="true">${shapes}</svg>`;
}

function carvedBamboo(x, y, h, color, angle = 0) {
  const cx = x;
  const cy = y + h / 2;
  const rot = angle ? ` transform="rotate(${angle} ${cx} ${cy})"` : "";
  return `
    <g${rot}>
      <rect x="${x - 3.9}" y="${y}" width="7.8" height="${h}" rx="3.4" fill="${color}" />
      <rect x="${x - 4.7}" y="${y + 1.5}" width="9.4" height="2.4" rx="1.2" fill="${color}" />
      <rect x="${x - 4.7}" y="${y + h - 3.9}" width="9.4" height="2.4" rx="1.2" fill="${color}" />
      <rect x="${x - 4.5}" y="${cy - 1.3}" width="9.0" height="2.6" rx="1.2" fill="#fbf7ee" />
      <line x1="${x - 1.3}" y1="${y + 3}" x2="${x - 1.3}" y2="${y + h - 3}" stroke="#ffffff" stroke-width="1.2" opacity="0.48" stroke-linecap="round"/>
    </g>
  `;
}

function renderTiaoSVG(rank) {
  const G = "#166b46";
  const R = "#c2241f";
  const B = "#183966";
  let s = "";

  if (rank === 1) {
    // Exquisite carved jade & crimson sparrow/peacock (幺鸡)
    s = `
      <ellipse cx="30" cy="49" rx="13" ry="15" fill="${G}" />
      <path d="M18 46 Q30 37 42 46 Q30 61 18 46 Z" fill="${R}" />
      <path d="M22 47 Q30 42 38 47 Q30 56 22 47 Z" fill="#e5bf6e" opacity="0.9" />
      <circle cx="30" cy="24" r="8.2" fill="${G}" />
      <path d="M26 16 Q29 9 34 14" stroke="${R}" stroke-width="2.4" fill="none" stroke-linecap="round"/>
      <polygon points="37,21 47,24 37,27" fill="${R}" />
      <circle cx="32.5" cy="22.8" r="2.1" fill="#fbf7ee" />
      <circle cx="33.1" cy="22.8" r="1.0" fill="#111" />
      <path d="M23 63 L18 72 M30 64 L30 73 M37 63 L42 72" stroke="${B}" stroke-width="2.6" stroke-linecap="round" />
      <path d="M16 72 L44 72" stroke="#c9a25e" stroke-width="1.8" stroke-linecap="round" opacity="0.7"/>
    `;
  } else if (rank === 2) {
    s = carvedBamboo(30, 11, 25, B) + carvedBamboo(30, 44, 25, G);
  } else if (rank === 3) {
    s = carvedBamboo(30, 11, 25, B) + carvedBamboo(18, 44, 25, G) + carvedBamboo(42, 44, 25, G);
  } else if (rank === 4) {
    s =
      carvedBamboo(18, 11, 25, B) + carvedBamboo(42, 11, 25, G) +
      carvedBamboo(18, 44, 25, G) + carvedBamboo(42, 44, 25, B);
  } else if (rank === 5) {
    s =
      carvedBamboo(15, 11, 24, G) + carvedBamboo(45, 11, 24, B) +
      carvedBamboo(30, 28, 24, R) +
      carvedBamboo(15, 45, 24, B) + carvedBamboo(45, 45, 24, G);
  } else if (rank === 6) {
    s =
      carvedBamboo(16, 11, 25, G) + carvedBamboo(30, 11, 25, G) + carvedBamboo(44, 11, 25, G) +
      carvedBamboo(16, 44, 25, B) + carvedBamboo(30, 44, 25, B) + carvedBamboo(44, 44, 25, B);
  } else if (rank === 7) {
    s =
      carvedBamboo(30, 7, 19, R) +
      carvedBamboo(16, 30, 20, G) + carvedBamboo(30, 30, 20, B) + carvedBamboo(44, 30, 20, G) +
      carvedBamboo(16, 54, 20, B) + carvedBamboo(30, 54, 20, G) + carvedBamboo(44, 54, 20, B);
  } else if (rank === 8) {
    s =
      carvedBamboo(15, 10, 24, G) + carvedBamboo(30, 11, 22, G, -24) + carvedBamboo(45, 10, 24, G) +
      carvedBamboo(30, 25, 20, B, 24) +
      carvedBamboo(15, 46, 24, B) + carvedBamboo(30, 45, 22, B, 24) + carvedBamboo(45, 46, 24, B) +
      carvedBamboo(30, 35, 20, G, -24);
  } else if (rank === 9) {
    s =
      carvedBamboo(16, 8, 19, R) + carvedBamboo(30, 8, 19, B) + carvedBamboo(44, 8, 19, G) +
      carvedBamboo(16, 30.5, 19, R) + carvedBamboo(30, 30.5, 19, B) + carvedBamboo(44, 30.5, 19, G) +
      carvedBamboo(16, 53, 19, R) + carvedBamboo(30, 53, 19, B) + carvedBamboo(44, 53, 19, G);
  }

  return `<svg viewBox="0 0 60 80" class="tile-svg" aria-hidden="true">${s}</svg>`;
}

export function renderTileInnerHTML(tileId, show258 = true) {
  if (tileId < 0 || tileId > 26) {
    return `<div class="tile-back-inner"></div>`;
  }
  const suit = Math.floor(tileId / 9);
  const rank = (tileId % 9) + 1;
  const svg = suit === 0 ? renderWanSVG(rank) : suit === 1 ? renderTongSVG(rank) : renderTiaoSVG(rank);
  const mark = show258 && is258Tile(tileId) ? `<span class="badge-258" title="258 将牌">将</span>` : "";
  return `<div class="tile-face-gloss"></div>${svg}${mark}`;
}

export function createTileElement(tileId, options = {}) {
  const {
    size = "md",       // "xs" | "sm" | "md" | "lg" | "stand-north" | "stand-side"
    playable = false,
    drawn = false,
    danger = 0,
    recommended = false,
    latestDiscard = false,
    chiPartner = false,
    show258 = true,
    onClick = null,
    onHover = null,
  } = options;

  const el = document.createElement(playable ? "button" : "div");
  if (playable) el.type = "button";

  el.className = `mj-tile mj-tile--${size}`;
  if (tileId < 0) el.classList.add("mj-tile--back");
  if (playable) el.classList.add("mj-tile--playable");
  if (drawn) el.classList.add("mj-tile--drawn");
  if (recommended) el.classList.add("mj-tile--recommended");
  if (latestDiscard) el.classList.add("mj-tile--latest");
  if (chiPartner) el.classList.add("mj-tile--chi-highlight");

  el.dataset.tileId = String(tileId);
  el.title = tileLabel(tileId);
  el.setAttribute("aria-label", tileLabel(tileId));

  if (size === "stand-north" || size === "stand-side") {
    el.innerHTML = `<div class="tile-3d-shell"></div>`;
  } else {
    el.innerHTML = renderTileInnerHTML(tileId, show258 && (size === "lg" || size === "md"));
  }

  if (latestDiscard) {
    const beacon = document.createElement("span");
    beacon.className = "discard-beacon";
    beacon.textContent = "▼";
    el.appendChild(beacon);
  }

  if (danger > 0.35 && playable) {
    const bar = document.createElement("span");
    bar.className = danger > 0.85 ? "tile-danger-bar danger-high" : "tile-danger-bar danger-mid";
    bar.title = `放铳风险指数 ${danger.toFixed(2)}`;
    el.appendChild(bar);
  }

  if (playable) {
    if (typeof onClick === "function") el.addEventListener("click", onClick);
    if (typeof onHover === "function") el.addEventListener("mouseenter", onHover);
  }
  return el;
}
