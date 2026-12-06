/**
 * Handcrafted SVG renderer for all 27 Changsha Mahjong tiles (0..26) + concealed back (-1).
 * 0..8   : 1万..9万 (Wan / Characters)
 * 9..17  : 1筒..9筒 (Tong / Dots)
 * 18..26 : 1条..9条 (Tiao / Bamboos)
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
    <svg viewBox="0 0 44 60" class="tile-svg" aria-hidden="true">
      <text x="22" y="24" text-anchor="middle" font-size="18" font-weight="700"
            fill="#1f2937" font-family="'Noto Serif SC', 'Songti SC', serif">${num}</text>
      <text x="22" y="49" text-anchor="middle" font-size="22" font-weight="800"
            fill="#b82925" font-family="'Noto Serif SC', 'Songti SC', serif">萬</text>
    </svg>`;
}

function dotCircle(cx, cy, r, color) {
  return `
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="${color}" />
    <circle cx="${cx}" cy="${cy}" r="${(r * 0.56).toFixed(2)}" fill="none" stroke="#faf6ec" stroke-width="1.2" />
    <circle cx="${cx}" cy="${cy}" r="${(r * 0.22).toFixed(2)}" fill="#faf6ec" />
  `;
}

function renderTongSVG(rank) {
  const G = "#196f4a"; // Jade green
  const R = "#b82925"; // Vermilion red
  const B = "#1c3b63"; // Deep indigo
  let shapes = "";

  if (rank === 1) {
    shapes = `
      <circle cx="22" cy="30" r="15" fill="${G}" />
      <circle cx="22" cy="30" r="12" fill="none" stroke="#faf6ec" stroke-width="1.5" stroke-dasharray="3 2" />
      <circle cx="22" cy="30" r="8" fill="${R}" />
      <circle cx="22" cy="30" r="4.2" fill="#faf6ec" />
      <circle cx="22" cy="30" r="2.2" fill="${B}" />
    `;
  } else if (rank === 2) {
    shapes = dotCircle(22, 18, 7.2, G) + dotCircle(22, 42, 7.2, B);
  } else if (rank === 3) {
    shapes = dotCircle(12, 14, 5.8, B) + dotCircle(22, 30, 5.8, R) + dotCircle(32, 46, 5.8, G);
  } else if (rank === 4) {
    shapes =
      dotCircle(13, 18, 6.2, B) + dotCircle(31, 18, 6.2, G) +
      dotCircle(13, 42, 6.2, G) + dotCircle(31, 42, 6.2, B);
  } else if (rank === 5) {
    shapes =
      dotCircle(12, 15, 5.4, B) + dotCircle(32, 15, 5.4, G) +
      dotCircle(22, 30, 5.6, R) +
      dotCircle(12, 45, 5.4, G) + dotCircle(32, 45, 5.4, B);
  } else if (rank === 6) {
    shapes =
      dotCircle(14, 14, 5.4, G) + dotCircle(30, 14, 5.4, G) +
      dotCircle(14, 33, 5.4, R) + dotCircle(30, 33, 5.4, R) +
      dotCircle(14, 47, 5.4, R) + dotCircle(30, 47, 5.4, R);
  } else if (rank === 7) {
    shapes =
      dotCircle(11, 12, 4.6, G) + dotCircle(22, 17, 4.6, G) + dotCircle(33, 22, 4.6, G) +
      dotCircle(14, 35, 5.0, R) + dotCircle(30, 35, 5.0, R) +
      dotCircle(14, 48, 5.0, R) + dotCircle(30, 48, 5.0, R);
  } else if (rank === 8) {
    const ys = [11, 23.5, 36.5, 49];
    shapes = ys.map((y) => dotCircle(14, y, 4.7, B) + dotCircle(30, y, 4.7, B)).join("");
  } else if (rank === 9) {
    const rows = [
      { y: 13, c: B },
      { y: 30, c: R },
      { y: 47, c: G },
    ];
    shapes = rows
      .map((row) => dotCircle(11, row.y, 4.5, row.c) + dotCircle(22, row.y, 4.5, row.c) + dotCircle(33, row.y, 4.5, row.c))
      .join("");
  }

  return `<svg viewBox="0 0 44 60" class="tile-svg" aria-hidden="true">${shapes}</svg>`;
}

function bambooStick(x, y, h, color, angle = 0) {
  const cx = x;
  const cy = y + h / 2;
  const rot = angle ? ` transform="rotate(${angle} ${cx} ${cy})"` : "";
  return `
    <g${rot}>
      <rect x="${x - 2.6}" y="${y}" width="5.2" height="${h}" rx="2.4" fill="${color}" />
      <line x1="${x - 2.6}" y1="${cy}" x2="${x + 2.6}" y2="${cy}" stroke="#faf6ec" stroke-width="1.3" />
      <line x1="${x}" y1="${y + 2}" x2="${x}" y2="${y + h - 2}" stroke="#faf6ec" stroke-width="0.8" opacity="0.65" />
    </g>
  `;
}

function renderTiaoSVG(rank) {
  const G = "#196f4a";
  const R = "#b82925";
  const B = "#1c3b63";
  let s = "";

  if (rank === 1) {
    // Stylized jade & crimson sparrow emblem (幺鸡)
    s = `
      <ellipse cx="22" cy="36" rx="9" ry="11" fill="${G}" />
      <circle cx="22" cy="20" r="6" fill="${G}" />
      <polygon points="27,18 34,20 27,22" fill="${R}" />
      <circle cx="24" cy="19" r="1.4" fill="#faf6ec" />
      <path d="M14 34 Q22 28 30 34 Q22 44 14 34 Z" fill="${R}" opacity="0.85" />
      <path d="M17 46 L14 53 M22 47 L22 54 M27 46 L30 53" stroke="${B}" stroke-width="2" stroke-linecap="round" />
    `;
  } else if (rank === 2) {
    s = bambooStick(22, 9, 18, B) + bambooStick(22, 33, 18, G);
  } else if (rank === 3) {
    s = bambooStick(22, 9, 18, B) + bambooStick(14, 33, 18, G) + bambooStick(30, 33, 18, G);
  } else if (rank === 4) {
    s =
      bambooStick(14, 9, 18, B) + bambooStick(30, 9, 18, G) +
      bambooStick(14, 33, 18, G) + bambooStick(30, 33, 18, B);
  } else if (rank === 5) {
    s =
      bambooStick(12, 9, 17, G) + bambooStick(32, 9, 17, B) +
      bambooStick(22, 21, 18, R) +
      bambooStick(12, 34, 17, B) + bambooStick(32, 34, 17, G);
  } else if (rank === 6) {
    s =
      bambooStick(12, 9, 18, G) + bambooStick(22, 9, 18, G) + bambooStick(32, 9, 18, G) +
      bambooStick(12, 33, 18, B) + bambooStick(22, 33, 18, B) + bambooStick(32, 33, 18, B);
  } else if (rank === 7) {
    s =
      bambooStick(22, 6, 13, R) +
      bambooStick(12, 23, 14, G) + bambooStick(22, 23, 14, B) + bambooStick(32, 23, 14, G) +
      bambooStick(12, 41, 14, B) + bambooStick(22, 41, 14, G) + bambooStick(32, 41, 14, B);
  } else if (rank === 8) {
    s =
      bambooStick(12, 8, 17, G) + bambooStick(22, 8, 17, G, -22) + bambooStick(32, 8, 17, G) +
      bambooStick(22, 20, 14, B, 22) +
      bambooStick(12, 35, 17, B) + bambooStick(22, 35, 17, B, 22) + bambooStick(32, 35, 17, B) +
      bambooStick(22, 26, 14, G, -22);
  } else if (rank === 9) {
    s =
      bambooStick(12, 7, 13, R) + bambooStick(22, 7, 13, B) + bambooStick(32, 7, 13, G) +
      bambooStick(12, 23.5, 13, R) + bambooStick(22, 23.5, 13, B) + bambooStick(32, 23.5, 13, G) +
      bambooStick(12, 40, 13, R) + bambooStick(22, 40, 13, B) + bambooStick(32, 40, 13, G);
  }

  return `<svg viewBox="0 0 44 60" class="tile-svg" aria-hidden="true">${s}</svg>`;
}

export function renderTileInnerHTML(tileId) {
  if (tileId < 0 || tileId > 26) {
    return `<div class="tile-back-pattern"></div>`;
  }
  const suit = Math.floor(tileId / 9);
  const rank = (tileId % 9) + 1;
  const svg = suit === 0 ? renderWanSVG(rank) : suit === 1 ? renderTongSVG(rank) : renderTiaoSVG(rank);
  const mark258 = is258Tile(tileId) ? `<span class="mark-258" title="258 将牌"></span>` : "";
  return `${svg}${mark258}`;
}

export function createTileElement(tileId, options = {}) {
  const {
    size = "md",       // "xs" | "sm" | "md" | "lg"
    playable = false,
    drawn = false,
    danger = 0,
    recommended = false,
    onClick = null,
  } = options;

  const el = document.createElement(playable ? "button" : "div");
  if (playable) el.type = "button";

  el.className = `mj-tile mj-tile--${size}`;
  if (tileId < 0) el.classList.add("mj-tile--back");
  if (playable) el.classList.add("mj-tile--playable");
  if (drawn) el.classList.add("mj-tile--drawn");
  if (recommended) el.classList.add("mj-tile--recommended");

  el.title = tileLabel(tileId);
  el.setAttribute("aria-label", tileLabel(tileId));
  el.innerHTML = renderTileInnerHTML(tileId);

  if (danger > 0.35 && playable) {
    const bar = document.createElement("span");
    bar.className = danger > 0.85 ? "tile-danger-bar danger-high" : "tile-danger-bar danger-mid";
    bar.title = `点炮风险指数 ${danger.toFixed(2)}`;
    el.appendChild(bar);
  }

  if (playable && typeof onClick === "function") {
    el.addEventListener("click", onClick);
  }
  return el;
}
