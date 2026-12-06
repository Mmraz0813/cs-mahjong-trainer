/**
 * Authentic Chinese Carved-Ivory 3D Mahjong Tile Renderer (0..26).
 * Crafted in traditional Chinese/Changsha Mahjong proportions & aesthetics:
 *   0..8   : 一萬..九萬 (Bold traditional Chinese brush calligraphy, charcoal + cinnabar)
 *   9..17  : 1筒..9筒  (Embossed Chinese plum-blossom medallions & ornate 1-Tong peony wheel)
 *   18..26 : 1条..9条  (Sculpted waisted jade bamboo stalks & colorful Chinese 幺鸡 peacock)
 *
 * Zero SVG <defs> IDs are used so tiles render reliably across hidden tabs and modals.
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

/**
 * Traditional Chinese Carved Wan (万) Tile:
 * Plump charcoal calligraphy numeral above bold cinnabar-vermilion 萬,
 * with subtle ivory-carving emboss highlight.
 */
function renderWanSVG(rank) {
  const num = CN_NUMERALS[rank - 1];
  const fontStack = "'Kaiti SC','STKaiti','BiauKai','DFKai-SB','Noto Serif SC',serif";
  return `
    <svg viewBox="0 0 64 80" class="tile-svg" aria-hidden="true">
      <rect x="4" y="4" width="56" height="72" rx="6" fill="none" stroke="rgba(186,156,104,0.22)" stroke-width="1.1"/>
      <!-- Emboss ivory highlight for sculpted depth -->
      <text x="32.9" y="34.9" text-anchor="middle" font-size="30" font-weight="900"
            fill="rgba(255,255,255,0.75)" font-family="${fontStack}">${num}</text>
      <text x="32" y="34" text-anchor="middle" font-size="30" font-weight="900"
            fill="#181b20" stroke="#181b20" stroke-width="0.6" font-family="${fontStack}">${num}</text>

      <text x="32.9" y="69.9" text-anchor="middle" font-size="34" font-weight="900"
            fill="rgba(255,255,255,0.72)" font-family="${fontStack}">萬</text>
      <text x="32" y="69" text-anchor="middle" font-size="34" font-weight="900"
            fill="#c61b1b" stroke="#991212" stroke-width="0.5" font-family="${fontStack}">萬</text>
    </svg>`;
}

/**
 * Traditional Chinese Plum-Blossom Coin Medallion (中式梅花筒子).
 */
function chineseMedallion(cx, cy, r, mainColor, accentColor = "#fffdf5") {
  let petals = "";
  const petalR = (r * 0.23).toFixed(2);
  const petalDist = r * 0.42;
  for (let i = 0; i < 5; i++) {
    const a = ((i * 72 - 90) * Math.PI) / 180;
    const px = (cx + Math.cos(a) * petalDist).toFixed(2);
    const py = (cy + Math.sin(a) * petalDist).toFixed(2);
    petals += `<circle cx="${px}" cy="${py}" r="${petalR}" fill="${accentColor}" />`;
  }
  return `
    <g>
      <circle cx="${(cx + 0.6).toFixed(1)}" cy="${(cy + 0.8).toFixed(1)}" r="${r}" fill="rgba(120,96,60,0.18)" />
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="${mainColor}" />
      <circle cx="${cx}" cy="${cy}" r="${(r * 0.83).toFixed(2)}" fill="none" stroke="${accentColor}" stroke-width="${Math.max(1.1, r * 0.12).toFixed(2)}" opacity="0.92" />
      ${petals}
      <circle cx="${cx}" cy="${cy}" r="${(r * 0.22).toFixed(2)}" fill="${mainColor}" stroke="${accentColor}" stroke-width="0.9" />
      <circle cx="${cx}" cy="${cy}" r="${(r * 0.1).toFixed(2)}" fill="${accentColor}" />
    </g>
  `;
}

function renderTongSVG(rank) {
  const G = "#117a4b"; // Rich Chinese jade green
  const R = "#cc1f1f"; // Cinnabar lacquer red
  const B = "#1b4482"; // Ming porcelain cobalt blue
  let shapes = "";

  if (rank === 1) {
    // Classic Chinese Big Peony 1-Tong (大饼 / 牡丹花筒)
    let outerPetals = "";
    let innerPetals = "";
    for (let i = 0; i < 12; i++) {
      const a = (i * 30 * Math.PI) / 180;
      const px = (32 + Math.cos(a) * 18.2).toFixed(1);
      const py = (40 + Math.sin(a) * 18.2).toFixed(1);
      outerPetals += `<circle cx="${px}" cy="${py}" r="3.4" fill="${G}" stroke="#fffcf2" stroke-width="1"/>`;
    }
    for (let i = 0; i < 6; i++) {
      const a = ((i * 60 - 90) * Math.PI) / 180;
      const px = (32 + Math.cos(a) * 8.2).toFixed(1);
      const py = (40 + Math.sin(a) * 8.2).toFixed(1);
      innerPetals += `<circle cx="${px}" cy="${py}" r="3.3" fill="#fffdf5" stroke="${R}" stroke-width="0.8"/>`;
    }
    shapes = `
      <circle cx="32.8" cy="41" r="24" fill="rgba(100,80,50,0.18)" />
      <circle cx="32" cy="40" r="23.5" fill="${G}" />
      <circle cx="32" cy="40" r="21.2" fill="none" stroke="#f0cd79" stroke-width="1.5" />
      ${outerPetals}
      <circle cx="32" cy="40" r="14.2" fill="#fffdf5" stroke="${B}" stroke-width="1.5"/>
      <circle cx="32" cy="40" r="12.2" fill="${R}" />
      ${innerPetals}
      <circle cx="32" cy="40" r="4.6" fill="#f3cf74" stroke="${R}" stroke-width="1.1"/>
      <circle cx="32" cy="40" r="2.1" fill="${B}" />
    `;
  } else if (rank === 2) {
    shapes = chineseMedallion(32, 22, 12.2, G) + chineseMedallion(32, 58, 12.2, B);
  } else if (rank === 3) {
    shapes =
      chineseMedallion(17, 17, 9.2, G) +
      chineseMedallion(32, 40, 9.5, R) +
      chineseMedallion(47, 63, 9.2, B);
  } else if (rank === 4) {
    shapes =
      chineseMedallion(18.5, 22, 9.8, B) + chineseMedallion(45.5, 22, 9.8, G) +
      chineseMedallion(18.5, 58, 9.8, G) + chineseMedallion(45.5, 58, 9.8, B);
  } else if (rank === 5) {
    shapes =
      chineseMedallion(16.5, 18, 8.6, B) + chineseMedallion(47.5, 18, 8.6, G) +
      chineseMedallion(32, 40, 9.0, R) +
      chineseMedallion(16.5, 62, 8.6, G) + chineseMedallion(47.5, 62, 8.6, B);
  } else if (rank === 6) {
    // Classic Chinese 6-Tong: 2 emerald top, 4 cinnabar grouped bottom
    shapes =
      chineseMedallion(19.5, 16.5, 8.6, G) + chineseMedallion(44.5, 16.5, 8.6, G) +
      chineseMedallion(19.5, 44.5, 8.5, R) + chineseMedallion(44.5, 44.5, 8.5, R) +
      chineseMedallion(19.5, 63.5, 8.5, R) + chineseMedallion(44.5, 63.5, 8.5, R);
  } else if (rank === 7) {
    // Classic Chinese 7-Tong: 3 diagonal emerald top, 4 cinnabar bottom
    shapes =
      chineseMedallion(15.5, 14, 7.2, G) + chineseMedallion(32, 20.5, 7.2, G) + chineseMedallion(48.5, 27, 7.2, G) +
      chineseMedallion(19.5, 46.5, 7.9, R) + chineseMedallion(44.5, 46.5, 7.9, R) +
      chineseMedallion(19.5, 64.5, 7.9, R) + chineseMedallion(44.5, 64.5, 7.9, R);
  } else if (rank === 8) {
    const ys = [13.5, 31.2, 48.8, 66.5];
    shapes = ys
      .map((y) => chineseMedallion(20, y, 7.4, B) + chineseMedallion(44, y, 7.4, B))
      .join("");
  } else if (rank === 9) {
    const rows = [
      { y: 16.5, c: B },
      { y: 40, c: R },
      { y: 63.5, c: G },
    ];
    shapes = rows
      .map(
        (row) =>
          chineseMedallion(15, row.y, 7.1, row.c) +
          chineseMedallion(32, row.y, 7.1, row.c) +
          chineseMedallion(49, row.y, 7.1, row.c)
      )
      .join("");
  }

  return `<svg viewBox="0 0 64 80" class="tile-svg" aria-hidden="true">${shapes}</svg>`;
}

/**
 * Sculpted Chinese Waisted Bamboo Segment (中式雕花竹节条子).
 * Organic hourglass silhouette with bulbous ends and carved ivory central node.
 */
function chineseBamboo(cx, y, h, color, angle = 0) {
  const cy = y + h / 2;
  const wEnd = 5.4;
  const wMid = 3.5;
  const rot = angle ? ` transform="rotate(${angle} ${cx} ${cy})"` : "";
  const yTop = y;
  const yBot = y + h;
  const q1 = y + h * 0.25;
  const q3 = y + h * 0.75;

  const d = [
    `M ${(cx - wEnd).toFixed(1)} ${(yTop + 2.4).toFixed(1)}`,
    `Q ${cx} ${(yTop - 1.2).toFixed(1)} ${(cx + wEnd).toFixed(1)} ${(yTop + 2.4).toFixed(1)}`,
    `Q ${(cx + wMid).toFixed(1)} ${q1.toFixed(1)} ${(cx + wMid).toFixed(1)} ${cy.toFixed(1)}`,
    `Q ${(cx + wMid).toFixed(1)} ${q3.toFixed(1)} ${(cx + wEnd).toFixed(1)} ${(yBot - 2.4).toFixed(1)}`,
    `Q ${cx} ${(yBot + 1.2).toFixed(1)} ${(cx - wEnd).toFixed(1)} ${(yBot - 2.4).toFixed(1)}`,
    `Q ${(cx - wMid).toFixed(1)} ${q3.toFixed(1)} ${(cx - wMid).toFixed(1)} ${cy.toFixed(1)}`,
    `Q ${(cx - wMid).toFixed(1)} ${q1.toFixed(1)} ${(cx - wEnd).toFixed(1)} ${(yTop + 2.4).toFixed(1)} Z`,
  ].join(" ");

  return `
    <g${rot}>
      <path d="${d}" fill="rgba(100,80,50,0.16)" transform="translate(0.7,0.9)" />
      <path d="${d}" fill="${color}" />
      <!-- Carved central ivory waist ring -->
      <rect x="${(cx - wEnd + 0.3).toFixed(1)}" y="${(cy - 1.6).toFixed(1)}" width="${((wEnd - 0.3) * 2).toFixed(1)}" height="3.2" rx="1.6" fill="#fffdf5" />
      <rect x="${(cx - wMid + 0.5).toFixed(1)}" y="${(cy - 0.6).toFixed(1)}" width="${((wMid - 0.5) * 2).toFixed(1)}" height="1.2" rx="0.6" fill="${color}" opacity="0.6" />
      <!-- Top & bottom carved highlights -->
      <ellipse cx="${cx}" cy="${(yTop + 2.7).toFixed(1)}" rx="2.6" ry="1.0" fill="#fffdf5" opacity="0.72" />
      <ellipse cx="${cx}" cy="${(yBot - 2.7).toFixed(1)}" rx="2.6" ry="1.0" fill="#fffdf5" opacity="0.72" />
      <line x1="${(cx - 1.5).toFixed(1)}" y1="${(yTop + 4.5).toFixed(1)}" x2="${(cx - 1.5).toFixed(1)}" y2="${(cy - 2.5).toFixed(1)}" stroke="#ffffff" stroke-width="1.3" opacity="0.45" stroke-linecap="round" />
      <line x1="${(cx - 1.5).toFixed(1)}" y1="${(cy + 2.5).toFixed(1)}" x2="${(cx - 1.5).toFixed(1)}" y2="${(yBot - 4.5).toFixed(1)}" stroke="#ffffff" stroke-width="1.3" opacity="0.45" stroke-linecap="round" />
    </g>
  `;
}

function renderTiaoSVG(rank) {
  const G = "#117a4b";
  const R = "#cc1f1f";
  const B = "#1b4482";
  const Y = "#dfa328";
  let s = "";

  if (rank === 1) {
    // Traditional Colorful Chinese 幺鸡 (Jade & Crimson Peacock/Rooster)
    s = `
      <!-- Scalloped tail fan -->
      <path d="M18 58 Q10 68 17 73 Q24 68 25 60 Z" fill="${G}" />
      <path d="M24 61 Q23 73 32 75 Q41 73 40 61 Z" fill="${B}" />
      <path d="M46 58 Q54 68 47 73 Q40 68 39 60 Z" fill="${G}" />
      <circle cx="17" cy="69" r="2.2" fill="${Y}" />
      <circle cx="32" cy="70.5" r="2.6" fill="${Y}" />
      <circle cx="47" cy="69" r="2.2" fill="${Y}" />
      <!-- Plump body & embroidered wings -->
      <ellipse cx="32" cy="46" rx="15" ry="16" fill="${G}" />
      <path d="M18 43 Q32 33 46 43 Q32 61 18 43 Z" fill="${R}" />
      <path d="M22 44 Q32 38 42 44 Q32 55 22 44 Z" fill="${Y}" />
      <path d="M26 45 Q32 41 38 45 Q32 51 26 45 Z" fill="#fffdf5" opacity="0.9" />
      <!-- Proud head, ruby comb & golden beak -->
      <circle cx="31" cy="22" r="8.6" fill="${G}" />
      <path d="M24 15 Q26 8 30 13 Q33 7 37 14" fill="${R}" stroke="${R}" stroke-width="1.6" stroke-linejoin="round"/>
      <polygon points="38,19 50,22.5 38,26" fill="${Y}" stroke="${R}" stroke-width="0.9"/>
      <circle cx="33.5" cy="21" r="2.4" fill="#fffdf5" />
      <circle cx="34.2" cy="21" r="1.2" fill="#111" />
      <!-- Feet -->
      <path d="M26 60 L23 66 M38 60 L41 66" stroke="${R}" stroke-width="2.2" stroke-linecap="round" />
    `;
  } else if (rank === 2) {
    s = chineseBamboo(32, 10, 26, B) + chineseBamboo(32, 44, 26, G);
  } else if (rank === 3) {
    s = chineseBamboo(32, 10, 26, B) + chineseBamboo(18, 44, 26, G) + chineseBamboo(46, 44, 26, G);
  } else if (rank === 4) {
    s =
      chineseBamboo(19, 10, 26, B) + chineseBamboo(45, 10, 26, G) +
      chineseBamboo(19, 44, 26, G) + chineseBamboo(45, 44, 26, B);
  } else if (rank === 5) {
    s =
      chineseBamboo(15.5, 10, 25, G) + chineseBamboo(48.5, 10, 25, B) +
      chineseBamboo(32, 27.5, 25, R) +
      chineseBamboo(15.5, 45, 25, B) + chineseBamboo(48.5, 45, 25, G);
  } else if (rank === 6) {
    s =
      chineseBamboo(16.5, 10, 26, G) + chineseBamboo(32, 10, 26, G) + chineseBamboo(47.5, 10, 26, G) +
      chineseBamboo(16.5, 44, 26, B) + chineseBamboo(32, 44, 26, B) + chineseBamboo(47.5, 44, 26, B);
  } else if (rank === 7) {
    s =
      chineseBamboo(32, 6.5, 20, R) +
      chineseBamboo(16.5, 30, 21, G) + chineseBamboo(32, 30, 21, B) + chineseBamboo(47.5, 30, 21, G) +
      chineseBamboo(16.5, 53.5, 21, B) + chineseBamboo(32, 53.5, 21, G) + chineseBamboo(47.5, 53.5, 21, B);
  } else if (rank === 8) {
    s =
      chineseBamboo(15, 9, 25, G) + chineseBamboo(32, 11, 22, G, -28) + chineseBamboo(49, 9, 25, G) +
      chineseBamboo(32, 25, 21, B, 28) +
      chineseBamboo(15, 46, 25, B) + chineseBamboo(32, 45, 22, B, 28) + chineseBamboo(49, 46, 25, B) +
      chineseBamboo(32, 35, 21, G, -28);
  } else if (rank === 9) {
    s =
      chineseBamboo(16, 7.5, 19.5, R) + chineseBamboo(32, 7.5, 19.5, B) + chineseBamboo(48, 7.5, 19.5, G) +
      chineseBamboo(16, 30.2, 19.5, R) + chineseBamboo(32, 30.2, 19.5, B) + chineseBamboo(48, 30.2, 19.5, G) +
      chineseBamboo(16, 53, 19.5, R) + chineseBamboo(32, 53, 19.5, B) + chineseBamboo(48, 53, 19.5, G);
  }

  return `<svg viewBox="0 0 64 80" class="tile-svg" aria-hidden="true">${s}</svg>`;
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
    selected = false,
    danger = 0,
    recommended = false,
    latestDiscard = false,
    chiPartner = false,
    sameMatch = false,
    show258 = true,
    onClick = null,
    onHoverEnter = null,
    onHoverLeave = null,
  } = options;

  const el = document.createElement(playable || onClick ? "button" : "div");
  if (playable || onClick) el.type = "button";

  el.className = `mj-tile mj-tile--${size}`;
  if (tileId < 0) el.classList.add("mj-tile--back");
  if (playable) el.classList.add("mj-tile--playable");
  if (drawn) el.classList.add("mj-tile--drawn");
  if (selected) el.classList.add("mj-tile--selected");
  if (recommended) el.classList.add("mj-tile--recommended");
  if (latestDiscard) el.classList.add("mj-tile--latest");
  if (chiPartner) el.classList.add("mj-tile--chi-highlight");
  if (sameMatch) el.classList.add("mj-tile--same-match");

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
