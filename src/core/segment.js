/**
 * All-pieces tray scanner + Edge / Corner / Interior & Tab-Blank geometry classifier.
 * Handles:
 *  - Clean digital/white backgrounds (exact crisp edges, zero fusion of 1-2px gaps)
 *  - Unevenly lit real tabletops / green cloth folds / marble glare / cast shadows
 *    via coarse-grid adaptive background estimation
 *  - Cluttered room borders (e.g. white posterboard on a patterned rug/floor)
 *    via dominant flat-surface board auto-isolation
 *  - Automatic working-resolution scaling for fast 4K smartphone photos
 */
import { clamp, gaussianBlurGray, medianOf, resizeBilinear, rgbToHsv, sobelGradients, toGrayscale } from './imgutils.js';

export function estimateBackground(img, samplePt = null) {
  const { width: w, height: h, data } = img;
  const rs = [], gs = [], bs = [];

  if (samplePt) {
    const cx = clamp(Math.round(samplePt.x), 0, w - 1);
    const cy = clamp(Math.round(samplePt.y), 0, h - 1);
    for (let dy = -4; dy <= 4; dy++) {
      const y = clamp(cy + dy, 0, h - 1);
      for (let dx = -4; dx <= 4; dx++) {
        const x = clamp(cx + dx, 0, w - 1);
        const p = (y * w + x) * 4;
        rs.push(data[p]);
        gs.push(data[p + 1]);
        bs.push(data[p + 2]);
      }
    }
    return { r: medianOf(rs), g: medianOf(gs), b: medianOf(bs), consistentRatio: 1, mode: 'sampled' };
  }

  const ring = 6;
  const step = Math.max(1, Math.floor(Math.min(w, h) / 120));
  for (let x = 0; x < w; x += step) {
    for (let y = 0; y < Math.min(ring, h); y++) {
      let p = (y * w + x) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
      p = ((h - 1 - y) * w + x) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
    }
  }
  for (let y = ring; y < h - ring; y += step) {
    for (let x = 0; x < Math.min(ring, w); x++) {
      let p = (y * w + x) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
      p = (y * w + (w - 1 - x)) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
    }
  }

  const br = medianOf(rs);
  const bg = medianOf(gs);
  const bb = medianOf(bs);
  let consistent = 0;
  for (let i = 0; i < rs.length; i++) {
    if (Math.hypot(rs[i] - br, gs[i] - bg, bs[i] - bb) < 34) consistent++;
  }
  const consistentRatio = consistent / Math.max(1, rs.length);
  return { r: br, g: bg, b: bb, consistentRatio, mode: 'border' };
}

/**
 * Finds the dominant flat/low-gradient RGB surface in the entire image.
 * Used when the outer border is cluttered (e.g., posterboard sitting on a rug/floor).
 */
function findDominantFlatSurface(img, edgeMag) {
  const { width: w, height: h, data } = img;
  const bins = new Uint32Array(4096); // 16x16x16 RGB histogram
  const step = Math.max(1, Math.floor(Math.min(w, h) / 260));
  let totalFlat = 0;
  for (let y = 2; y < h - 2; y += step) {
    for (let x = 2; x < w - 2; x += step) {
      const i = y * w + x;
      if (edgeMag[i] > 42) continue;
      const p = i * 4;
      const rBin = data[p] >> 4;
      const gBin = data[p + 1] >> 4;
      const bBin = data[p + 2] >> 4;
      bins[(rBin << 8) | (gBin << 4) | bBin]++;
      totalFlat++;
    }
  }
  if (totalFlat < 50) return null;

  // Score each bin with its 1-neighborhood sum so slight shading doesn't split the peak
  let bestIdx = 0;
  let bestSum = -1;
  for (let rb = 0; rb < 16; rb++) {
    for (let gb = 0; gb < 16; gb++) {
      for (let bb = 0; bb < 16; bb++) {
        const idx = (rb << 8) | (gb << 4) | bb;
        if (bins[idx] === 0) continue;
        let s = 0;
        for (let dr = -1; dr <= 1; dr++) {
          const r2 = rb + dr;
          if (r2 < 0 || r2 > 15) continue;
          for (let dg = -1; dg <= 1; dg++) {
            const g2 = gb + dg;
            if (g2 < 0 || g2 > 15) continue;
            for (let db = -1; db <= 1; db++) {
              const b2 = bb + db;
              if (b2 < 0 || b2 > 15) continue;
              s += bins[(r2 << 8) | (g2 << 4) | b2];
            }
          }
        }
        if (s > bestSum) { bestSum = s; bestIdx = idx; }
      }
    }
  }

  const cr = ((bestIdx >> 8) & 15) * 16 + 8;
  const cg = ((bestIdx >> 4) & 15) * 16 + 8;
  const cb = (bestIdx & 15) * 16 + 8;

  // Refine median RGB from flat pixels near peak bin
  const rs = [], gs = [], bs = [];
  for (let y = 2; y < h - 2; y += step) {
    for (let x = 2; x < w - 2; x += step) {
      const i = y * w + x;
      if (edgeMag[i] > 42) continue;
      const p = i * 4;
      if (Math.hypot(data[p] - cr, data[p + 1] - cg, data[p + 2] - cb) < 44) {
        rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
      }
    }
  }
  if (rs.length < 20) return null;
  return {
    r: medianOf(rs),
    g: medianOf(gs),
    b: medianOf(bs),
    share: bestSum / Math.max(1, totalFlat),
  };
}

/**
 * Builds a smooth coarse-grid adaptive background RGB field so uneven lighting,
 * ceiling lamp glare on marble, and tablecloth folds are subtracted cleanly.
 */
function buildAdaptiveBackgroundField(img, edgeMag, globalBg, gridX = 8, gridY = 6, roiMask = null) {
  const { width: w, height: h, data } = img;
  const tileW = w / gridX;
  const tileH = h / gridY;
  const gR = new Float32Array(gridX * gridY);
  const gG = new Float32Array(gridX * gridY);
  const gB = new Float32Array(gridX * gridY);
  const valid = new Uint8Array(gridX * gridY);

  const gLum = Math.max(1, 0.2126 * globalBg.r + 0.7152 * globalBg.g + 0.0722 * globalBg.b);
  const gnR = globalBg.r / gLum;
  const gnG = globalBg.g / gLum;
  const gnB = globalBg.b / gLum;

  for (let ty = 0; ty < gridY; ty++) {
    const y0 = Math.floor(ty * tileH);
    const y1 = Math.min(h, Math.ceil((ty + 1) * tileH));
    for (let tx = 0; tx < gridX; tx++) {
      const x0 = Math.floor(tx * tileW);
      const x1 = Math.min(w, Math.ceil((tx + 1) * tileW));
      const rs = [], gs = [], bs = [];
      const step = Math.max(1, Math.floor(Math.min(x1 - x0, y1 - y0) / 22));
      for (let y = y0; y < y1; y += step) {
        for (let x = x0; x < x1; x += step) {
          const i = y * w + x;
          if (edgeMag[i] > 50) continue;
          if (roiMask && !roiMask[i]) continue;
          const p = i * 4;
          const r = data[p], g = data[p + 1], b = data[p + 2];
          // Prefer smooth pixels with similar hue/chromaticity to the surface background
          const lum = Math.max(1, 0.2126 * r + 0.7152 * g + 0.0722 * b);
          const chromaErr = Math.hypot(r / lum - gnR, g / lum - gnG, b / lum - gnB);
          const rawDist = Math.hypot(r - globalBg.r, g - globalBg.g, b - globalBg.b);
          if (chromaErr < 0.28 || rawDist < 55) {
            rs.push(r); gs.push(g); bs.push(b);
          }
        }
      }
      const idx = ty * gridX + tx;
      if (rs.length >= 12) {
        gR[idx] = medianOf(rs);
        gG[idx] = medianOf(gs);
        gB[idx] = medianOf(bs);
        valid[idx] = 1;
      } else {
        gR[idx] = globalBg.r;
        gG[idx] = globalBg.g;
        gB[idx] = globalBg.b;
      }
    }
  }

  // Fill any piece-dominated invalid tiles with nearest valid tile color
  for (let ty = 0; ty < gridY; ty++) {
    for (let tx = 0; tx < gridX; tx++) {
      const idx = ty * gridX + tx;
      if (valid[idx]) continue;
      let bestD = Infinity, bestI = -1;
      for (let yy = 0; yy < gridY; yy++) {
        for (let xx = 0; xx < gridX; xx++) {
          const j = yy * gridX + xx;
          if (!valid[j]) continue;
          const d = (xx - tx) * (xx - tx) + (yy - ty) * (yy - ty);
          if (d < bestD) { bestD = d; bestI = j; }
        }
      }
      if (bestI >= 0) {
        gR[idx] = gR[bestI];
        gG[idx] = gG[bestI];
        gB[idx] = gB[bestI];
      }
    }
  }

  return { gridX, gridY, tileW, tileH, gR, gG, gB };
}

function dilateBinary(src, w, h, radius) {
  let curr = new Uint8Array(src);
  for (let pass = 0; pass < radius; pass++) {
    const next = new Uint8Array(curr);
    for (let y = 1; y < h - 1; y++) {
      const r0 = (y - 1) * w;
      const r1 = y * w;
      const r2 = (y + 1) * w;
      for (let x = 1; x < w - 1; x++) {
        if (
          curr[r1 + x] ||
          curr[r1 + x - 1] || curr[r1 + x + 1] ||
          curr[r0 + x] || curr[r2 + x]
        ) {
          next[r1 + x] = 1;
        }
      }
    }
    curr = next;
  }
  return curr;
}

function erodeBinary(src, w, h, radius) {
  let curr = new Uint8Array(src);
  for (let pass = 0; pass < radius; pass++) {
    const next = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      const r0 = (y - 1) * w;
      const r1 = y * w;
      const r2 = (y + 1) * w;
      for (let x = 1; x < w - 1; x++) {
        if (
          curr[r1 + x] &&
          curr[r1 + x - 1] && curr[r1 + x + 1] &&
          curr[r0 + x] && curr[r2 + x]
        ) {
          next[r1 + x] = 1;
        }
      }
    }
    curr = next;
  }
  return curr;
}

function fillInteriorHoles(mask, w, h, maxHoleArea = Infinity) {
  const visited = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  const out = new Uint8Array(mask);

  for (let i = 0; i < w * h; i++) {
    if (out[i] || visited[i]) continue;
    let head = 0;
    let tail = 0;
    visited[i] = 1;
    queue[tail++] = i;
    let touchesBorder = false;

    while (head < tail) {
      const idx = queue[head++];
      const x = idx % w;
      const y = (idx - x) / w;
      if (x === 0 || x === w - 1 || y === 0 || y === h - 1) touchesBorder = true;
      if (x > 0 && !out[idx - 1] && !visited[idx - 1]) { visited[idx - 1] = 1; queue[tail++] = idx - 1; }
      if (x < w - 1 && !out[idx + 1] && !visited[idx + 1]) { visited[idx + 1] = 1; queue[tail++] = idx + 1; }
      if (y > 0 && !out[idx - w] && !visited[idx - w]) { visited[idx - w] = 1; queue[tail++] = idx - w; }
      if (y < h - 1 && !out[idx + w] && !visited[idx + w]) { visited[idx + w] = 1; queue[tail++] = idx + w; }
    }

    if (!touchesBorder && tail <= maxHoleArea) {
      for (let k = 0; k < tail; k++) out[queue[k]] = 1;
    }
  }
  return out;
}

/**
 * Isolates the largest uniform puzzle board region when the photo's outer border
 * is cluttered (e.g. white posterboard on a rug/table, or a tablet screen with bezels).
 * Returns binary roiMask or null.
 */
function isolateBoardROI(img, boardBg, edgeMag) {
  const { width: w, height: h, data } = img;
  const boardPx = new Uint8Array(w * h);
  const gLum = Math.max(1, 0.2126 * boardBg.r + 0.7152 * boardBg.g + 0.0722 * boardBg.b);
  const gnR = boardBg.r / gLum;
  const gnG = boardBg.g / gLum;
  const gnB = boardBg.b / gLum;

  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    const r = data[p], g = data[p + 1], b = data[p + 2];
    const lum = Math.max(1, 0.2126 * r + 0.7152 * g + 0.0722 * b);
    const ce = Math.hypot(r / lum - gnR, g / lum - gnG, b / lum - gnB);
    const d = Math.hypot(r - boardBg.r, g - boardBg.g, b - boardBg.b);
    if ((d < 46 || (d < 68 && ce < 0.16)) && edgeMag[i] < 58) boardPx[i] = 1;
  }

  // Fill gaps inside the board (where the puzzle pieces sit!)
  const closed = dilateBinary(boardPx, w, h, 3);
  const labels = new Int32Array(w * h);
  const queue = new Int32Array(w * h);
  let bestLabel = 0;
  let bestArea = 0;
  let nextLabel = 1;
  const compInfo = [];

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const s = y * w + x;
      if (!closed[s] || labels[s]) continue;
      const lid = nextLabel++;
      let head = 0, tail = 0;
      let minX = x, maxX = x, minY = y, maxY = y;
      labels[s] = lid;
      queue[tail++] = s;
      while (head < tail) {
        const idx = queue[head++];
        const px = idx % w;
        const py = (idx - px) / w;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
        if (px > 0 && closed[idx - 1] && !labels[idx - 1]) { labels[idx - 1] = lid; queue[tail++] = idx - 1; }
        if (px < w - 1 && closed[idx + 1] && !labels[idx + 1]) { labels[idx + 1] = lid; queue[tail++] = idx + 1; }
        if (py > 0 && closed[idx - w] && !labels[idx - w]) { labels[idx - w] = lid; queue[tail++] = idx - w; }
        if (py < h - 1 && closed[idx + w] && !labels[idx + w]) { labels[idx + w] = lid; queue[tail++] = idx + w; }
      }
      if (tail > bestArea) {
        bestArea = tail;
        bestLabel = lid;
      }
      compInfo.push({ lid, area: tail, minX, maxX, minY, maxY });
    }
  }

  if (!bestLabel || bestArea < w * h * 0.14) return null;

  const mainBoard = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) mainBoard[i] = labels[i] === bestLabel ? 1 : 0;

  // Include smaller mat pockets near the main board (e.g. slivers between edge-row pieces)
  const mb = compInfo.find((c) => c.lid === bestLabel);
  if (mb) {
    for (const c of compInfo) {
      if (c.lid === bestLabel || c.area < 120) continue;
      if (
        c.minX >= mb.minX - 30 &&
        c.maxX <= mb.maxX + 30 &&
        c.minY >= mb.minY - 30 &&
        c.maxY <= mb.maxY + 30
      ) {
        for (let y = c.minY; y <= c.maxY; y++) {
          for (let x = c.minX; x <= c.maxX; x++) {
            const idx = y * w + x;
            if (labels[idx] === c.lid) mainBoard[idx] = 1;
          }
        }
      }
    }
  }

  // Bridge piece-wide strips inside the playfield via row/col span intersection
  const rowSpan = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    let l = -1, r = -1;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (mainBoard[row + x]) {
        if (l < 0) l = x;
        r = x;
      }
    }
    if (l >= 0 && r - l > w * 0.2) {
      for (let x = l; x <= r; x++) rowSpan[row + x] = 1;
    }
  }
  const colSpan = new Uint8Array(w * h);
  for (let x = 0; x < w; x++) {
    let t = -1, b = -1;
    for (let y = 0; y < h; y++) {
      if (mainBoard[y * w + x]) {
        if (t < 0) t = y;
        b = y;
      }
    }
    if (t >= 0 && b - t > h * 0.2) {
      for (let y = t; y <= b; y++) colSpan[y * w + x] = 1;
    }
  }
  const merged = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) merged[i] = (mainBoard[i] || (rowSpan[i] && colSpan[i])) ? 1 : 0;

  // Flood-fill holes (pieces sitting inside the board become 1!) and erode slightly to trim border bleed
  const solid = fillInteriorHoles(merged, w, h, w * h);
  return erodeBinary(solid, w, h, 3);
}

/**
 * Moore-Neighbor contour tracer for a single labeled component.
 */
function traceMooreContour(labels, w, h, labelId, startX, startY) {
  const dx = [-1, -1, 0, 1, 1, 1, 0, -1];
  const dy = [0, -1, -1, -1, 0, 1, 1, 1];
  const isComp = (x, y) => x >= 0 && x < w && y >= 0 && y < h && labels[y * w + x] === labelId;

  const contour = [];
  let cx = startX;
  let cy = startY;
  let backDir = 0;
  const maxSteps = Math.min(w * h, 12000);

  for (let step = 0; step < maxSteps; step++) {
    contour.push({ x: cx, y: cy });
    let found = false;
    for (let k = 1; k <= 8; k++) {
      const dir = (backDir + k) & 7;
      const nx = cx + dx[dir];
      const ny = cy + dy[dir];
      if (isComp(nx, ny)) {
        backDir = (dir + 5) & 7;
        cx = nx;
        cy = ny;
        found = true;
        break;
      }
    }
    if (!found) break;
    if (cx === startX && cy === startY && step > 1) break;
  }
  return contour;
}

function resampleClosedContour(contour, N = 160) {
  const m = contour.length;
  if (m < 4) return contour.slice();
  const cum = new Float64Array(m + 1);
  for (let i = 0; i < m; i++) {
    const a = contour[i];
    const b = contour[(i + 1) % m];
    cum[i + 1] = cum[i] + Math.hypot(b.x - a.x, b.y - a.y);
  }
  const perim = cum[m];
  if (perim < 1) return contour.slice();

  const out = new Array(N);
  let j = 0;
  for (let i = 0; i < N; i++) {
    const target = (i / N) * perim;
    while (j < m - 1 && cum[j + 1] < target) j++;
    const segLen = cum[j + 1] - cum[j];
    const t = segLen > 1e-9 ? (target - cum[j]) / segLen : 0;
    const a = contour[j];
    const b = contour[(j + 1) % m];
    out[i] = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
  }
  return out;
}

function convexHull(pts) {
  const sorted = pts.slice().sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function distPointToHull(pt, hull) {
  let minD = Infinity;
  const n = hull.length;
  for (let i = 0; i < n; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % n];
    const vx = b.x - a.x;
    const vy = b.y - a.y;
    const l2 = vx * vx + vy * vy;
    let t = l2 > 1e-9 ? ((pt.x - a.x) * vx + (pt.y - a.y) * vy) / l2 : 0;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const d = Math.hypot(pt.x - (a.x + t * vx), pt.y - (a.y + t * vy));
    if (d < minD) minD = d;
  }
  return minD;
}

function fitLinePCA(pts) {
  const n = pts.length;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += pts[i].x; my += pts[i].y; }
  mx /= n; my /= n;
  let sxx = 0, syy = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = pts[i].x - mx;
    const dy = pts[i].y - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const ux = Math.cos(theta);
  const uy = Math.sin(theta);
  let minProj = Infinity, maxProj = -Infinity, maxPerp = 0;
  for (let i = 0; i < n; i++) {
    const dx = pts[i].x - mx;
    const dy = pts[i].y - my;
    const proj = dx * ux + dy * uy;
    const perp = Math.abs(-dx * uy + dy * ux);
    if (proj < minProj) minProj = proj;
    if (proj > maxProj) maxProj = proj;
    if (perp > maxPerp) maxPerp = perp;
  }
  const p1 = { x: mx + minProj * ux, y: my + minProj * uy };
  const p2 = { x: mx + maxProj * ux, y: my + maxProj * uy };
  return {
    p1,
    p2,
    mx,
    my,
    ux,
    uy,
    len: maxProj - minProj,
    angleRad: theta,
    angleDeg: (((theta * 180) / Math.PI) % 180 + 180) % 180,
    maxPerp,
  };
}

function angleDiff180(a, b) {
  const d = Math.abs(a - b) % 180;
  return d > 90 ? 180 - d : d;
}

function computeOrientationHistogram(pts) {
  const N = pts.length;
  const bins = new Float64Array(90);
  const step = 4;
  for (let i = 0; i < N; i++) {
    const pPrev = pts[(i - step + N) % N];
    const pCurr = pts[i];
    const pNext = pts[(i + step) % N];
    const v1x = pCurr.x - pPrev.x;
    const v1y = pCurr.y - pPrev.y;
    const v2x = pNext.x - pCurr.x;
    const v2y = pNext.y - pCurr.y;
    const l1 = Math.hypot(v1x, v1y);
    const l2 = Math.hypot(v2x, v2y);
    if (l1 < 0.5 || l2 < 0.5) continue;
    const cosA = clamp((v1x * v2x + v1y * v2y) / (l1 * l2), -1, 1);
    const curvature = 1 - cosA;
    const weight = 1 / (1 + 20 * curvature);
    const deg = (Math.atan2(pNext.y - pPrev.y, pNext.x - pPrev.x) * 180) / Math.PI;
    const mod90 = ((deg % 90) + 90) % 90;
    const bIdx = Math.floor(mod90) % 90;
    bins[bIdx] += weight;
  }

  const smoothed = new Float64Array(90);
  for (let b = 0; b < 90; b++) {
    let acc = 0;
    for (let k = -6; k <= 6; k++) {
      const w = Math.exp(-(k * k) / 8);
      acc += bins[(b + k + 90) % 90] * w;
    }
    smoothed[b] = acc;
  }
  let bestBin = 0;
  for (let b = 1; b < 90; b++) {
    if (smoothed[b] > smoothed[bestBin]) bestBin = b;
  }
  return bestBin;
}

export function analyzePieceGeometry(contour, area, pixelCoords, options = {}) {
  const straightnessTol = typeof options.straightnessTol === 'number' ? options.straightnessTol : 0.036;
  const minEdgeRatio = typeof options.minEdgeRatio === 'number' ? options.minEdgeRatio : 0.52;

  const N = 160;
  const pts = resampleClosedContour(contour, N);
  const hull = convexHull(pts);
  const seamContext = options.seamContext || null;
  const isSeam = seamContext ? new Uint8Array(N) : null;
  if (seamContext) {
    const { labels: sLabels, w: sw, h: sh, labelId: selfId } = seamContext;
    for (let i = 0; i < N; i++) {
      const px = Math.round(pts[i].x);
      const py = Math.round(pts[i].y);
      let hit = 0;
      for (let dy = -2; dy <= 2 && !hit; dy++) {
        const ny = py + dy;
        if (ny < 0 || ny >= sh) continue;
        const row = ny * sw;
        for (let dx = -2; dx <= 2; dx++) {
          const nx = px + dx;
          if (nx < 0 || nx >= sw) continue;
          const nl = sLabels[row + nx];
          if (nl > 0 && nl !== selfId) { hit = 1; break; }
        }
      }
      if (hit) isSeam[i] = 1;
    }
  }

  let cx = 0, cy = 0;
  if (pixelCoords && pixelCoords.length > 0) {
    for (let i = 0; i < pixelCoords.length; i += 2) {
      cx += pixelCoords[i];
      cy += pixelCoords[i + 1];
    }
    const cnt = pixelCoords.length / 2;
    cx /= cnt;
    cy /= cnt;
  } else {
    for (const p of pts) { cx += p.x; cy += p.y; }
    cx /= pts.length;
    cy /= pts.length;
  }

  const sEst = Math.sqrt(Math.max(1, area));
  let perim = 0;
  for (let i = 0; i < N; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % N];
    perim += Math.hypot(b.x - a.x, b.y - a.y);
  }
  const winLen = Math.max(14, Math.min(34, Math.round(((0.48 * sEst) / Math.max(1, perim)) * N)));
  const isStraight = new Uint8Array(N);

  for (let i = 0; i < N; i++) {
    const pStart = pts[i];
    const pEnd = pts[(i + winLen) % N];
    const vx = pEnd.x - pStart.x;
    const vy = pEnd.y - pStart.y;
    const chordLen = Math.hypot(vx, vy);
    if (chordLen < 0.25 * sEst) continue;

    const midPt = pts[(i + (winLen >> 1)) % N];
    if (distPointToHull(midPt, hull) > 0.08 * sEst) continue;

    const nx = -vy / chordLen;
    const ny = vx / chordLen;
    let dMax = 0;
    for (let k = 1; k < winLen; k++) {
      const pk = pts[(i + k) % N];
      const d = Math.abs((pk.x - pStart.x) * nx + (pk.y - pStart.y) * ny);
      if (d > dMax) dMax = d;
    }

    if (dMax / chordLen < straightnessTol) {
      for (let k = 0; k <= winLen; k++) {
        isStraight[(i + k) % N] = 1;
      }
    }
  }

  const rawRuns = [];
  let startZero = -1;
  for (let i = 0; i < N; i++) {
    if (!isStraight[i]) { startZero = i; break; }
  }
  if (startZero === -1) {
    rawRuns.push({ indices: Array.from({ length: N }, (_, k) => k) });
  } else {
    let run = [];
    for (let k = 1; k <= N; k++) {
      const idx = (startZero + k) % N;
      if (isStraight[idx]) {
        run.push(idx);
      } else if (run.length > 0) {
        rawRuns.push({ indices: run });
        run = [];
      }
    }
    if (run.length > 0) rawRuns.push({ indices: run });
  }

  let segRuns = rawRuns.filter((r) => r.indices.length >= 6).map((r) => ({
    indices: r.indices.slice(),
    fit: fitLinePCA(r.indices.map((idx) => pts[idx])),
  }));

  let mergedSomething = true;
  while (mergedSomething && segRuns.length > 1) {
    mergedSomething = false;
    for (let i = 0; i < segRuns.length; i++) {
      const a = segRuns[i];
      const bIdx = (i + 1) % segRuns.length;
      if (bIdx === i) continue;
      const b = segRuns[bIdx];
      const aEnd = a.indices[a.indices.length - 1];
      const bStart = b.indices[0];
      const gap = (bStart - aEnd + N) % N;
      if (gap <= 5 && angleDiff180(a.fit.angleDeg, b.fit.angleDeg) < 14) {
        const comb = a.indices.concat(b.indices);
        const fit = fitLinePCA(comb.map((idx) => pts[idx]));
        if (fit.maxPerp / Math.max(1, fit.len) < straightnessTol * 1.45) {
          a.indices = comb;
          a.fit = fit;
          segRuns.splice(bIdx, 1);
          mergedSomething = true;
          break;
        }
      }
    }
  }

  if (isSeam) {
    segRuns = segRuns.filter((r) => {
      let seamHits = 0;
      for (let k = 0; k < r.indices.length; k++) {
        if (isSeam[r.indices[k]]) seamHits++;
      }
      return seamHits / Math.max(1, r.indices.length) < 0.30;
    });
  }

  let straightSegments = segRuns
    .map((r) => r.fit)
    .filter((seg) => {
      if (seg.len < minEdgeRatio * sEst) return false;
      const midDist = distPointToHull({ x: seg.mx, y: seg.my }, hull);
      return midDist < 0.085 * sEst;
    });

  straightSegments.sort((a, b) => b.len - a.len);
  const deduped = [];
  for (const seg of straightSegments) {
    const segAngleCenter = Math.atan2(seg.my - cy, seg.mx - cx);
    let dup = false;
    for (const kept of deduped) {
      const keptAngleCenter = Math.atan2(kept.my - cy, kept.mx - cx);
      let dAng = Math.abs(segAngleCenter - keptAngleCenter);
      if (dAng > Math.PI) dAng = 2 * Math.PI - dAng;
      if (angleDiff180(seg.angleDeg, kept.angleDeg) < 22 && dAng < 0.65) {
        dup = true;
        break;
      }
    }
    if (!dup) deduped.push(seg);
  }
  straightSegments = deduped;

  if (straightSegments.length === 0 || (straightSegments.length === 1 && segRuns.some((r) => r.indices.length > 52))) {
    const extraSegs = [];
    for (const r of segRuns) {
      if (r.indices.length < 28) continue;
      const rPts = r.indices.map((i) => pts[i]);
      const p0 = rPts[0];
      const p1 = rPts[rPts.length - 1];
      const vx = p1.x - p0.x, vy = p1.y - p0.y;
      const cl = Math.hypot(vx, vy);
      if (cl < 1) continue;
      let maxD = 0, splitIdx = -1;
      for (let k = 6; k < rPts.length - 6; k++) {
        const d = Math.abs((rPts[k].x - p0.x) * -vy + (rPts[k].y - p0.y) * vx) / cl;
        if (d > maxD) { maxD = d; splitIdx = k; }
      }
      if (splitIdx > 0 && maxD > 0.18 * sEst) {
        const f1 = fitLinePCA(rPts.slice(0, splitIdx + 1));
        const f2 = fitLinePCA(rPts.slice(splitIdx));
        const perpDiff = Math.abs(angleDiff180(f1.angleDeg, f2.angleDeg) - 90);
        if (perpDiff < 24 && f1.len >= minEdgeRatio * sEst && f2.len >= minEdgeRatio * sEst) {
          extraSegs.push(f1, f2);
        }
      }
    }
    if (extraSegs.length === 2) straightSegments = extraSegs;
  }

  let type = 'interior';
  let chosenSegs = [];
  if (straightSegments.length >= 2) {
    let bestPair = null;
    let bestPairLen = -1;
    for (let i = 0; i < straightSegments.length; i++) {
      for (let j = i + 1; j < straightSegments.length; j++) {
        const diff = angleDiff180(straightSegments[i].angleDeg, straightSegments[j].angleDeg);
        if (diff >= 65 && diff <= 115) {
          const sumLen = straightSegments[i].len + straightSegments[j].len;
          if (sumLen > bestPairLen) {
            bestPairLen = sumLen;
            bestPair = [straightSegments[i], straightSegments[j]];
          }
        }
      }
    }
    if (bestPair) {
      type = 'corner';
      chosenSegs = bestPair;
    } else {
      type = 'edge';
      chosenSegs = [straightSegments[0]];
    }
  } else if (straightSegments.length === 1) {
    type = 'edge';
    chosenSegs = [straightSegments[0]];
  }

  let canonicalAngle = 0;
  if (chosenSegs.length > 0) {
    if (chosenSegs.length === 2) {
      const a0 = ((chosenSegs[0].angleDeg % 90) + 90) % 90;
      let a1 = ((chosenSegs[1].angleDeg % 90) + 90) % 90;
      if (a1 - a0 > 45) a1 -= 90;
      else if (a0 - a1 > 45) a1 += 90;
      canonicalAngle = (((a0 + a1) * 0.5) % 90 + 90) % 90;
    } else {
      canonicalAngle = ((chosenSegs[0].angleDeg % 90) + 90) % 90;
    }
  } else {
    canonicalAngle = computeOrientationHistogram(pts);
  }

  const rad = (-canonicalAngle * Math.PI) / 180;
  const cosR = Math.cos(rad);
  const sinR = Math.sin(rad);

  const rotContour = pts.map((p) => {
    const dx = p.x - cx;
    const dy = p.y - cy;
    return { x: dx * cosR - dy * sinR, y: dx * sinR + dy * cosR };
  });

  let minRX = Infinity, maxRX = -Infinity, minRY = Infinity, maxRY = -Infinity;
  for (const p of rotContour) {
    if (p.x < minRX) minRX = p.x;
    if (p.x > maxRX) maxRX = p.x;
    if (p.y < minRY) minRY = p.y;
    if (p.y > maxRY) maxRY = p.y;
  }

  let coreMinX = minRX, coreMaxX = maxRX, coreMinY = minRY, coreMaxY = maxRY;
  if (pixelCoords && pixelCoords.length > 0) {
    const bx = Math.floor(minRX) - 2;
    const by = Math.floor(minRY) - 2;
    const bw = Math.max(4, Math.ceil(maxRX - minRX) + 5);
    const bh = Math.max(4, Math.ceil(maxRY - minRY) + 5);
    const colCnt = new Int32Array(bw);
    const rowCnt = new Int32Array(bh);
    for (let i = 0; i < pixelCoords.length; i += 2) {
      const dx = pixelCoords[i] - cx;
      const dy = pixelCoords[i + 1] - cy;
      const rx = Math.round(dx * cosR - dy * sinR - bx);
      const ry = Math.round(dx * sinR + dy * cosR - by);
      if (rx >= 0 && rx < bw && ry >= 0 && ry < bh) {
        colCnt[rx]++;
        rowCnt[ry]++;
      }
    }
    let peakX = 0, peakY = 0;
    for (let i = 0; i < bw; i++) if (colCnt[i] > peakX) peakX = colCnt[i];
    for (let i = 0; i < bh; i++) if (rowCnt[i] > peakY) peakY = rowCnt[i];
    const thX = peakX * 0.52;
    const thY = peakY * 0.52;
    let x0 = 0, x1 = bw - 1, y0 = 0, y1 = bh - 1;
    while (x0 < bw - 1 && colCnt[x0] < thX) x0++;
    while (x1 > x0 && colCnt[x1] < thX) x1--;
    while (y0 < bh - 1 && rowCnt[y0] < thY) y0++;
    while (y1 > y0 && rowCnt[y1] < thY) y1--;
    coreMinX = bx + x0;
    coreMaxX = bx + x1;
    coreMinY = by + y0;
    coreMaxY = by + y1;
  }

  const coreW = Math.max(8, coreMaxX - coreMinX);
  const coreH = Math.max(8, coreMaxY - coreMinY);
  const coreSize = 0.5 * (coreW + coreH);

  const flatFlags = [false, false, false, false];
  for (const seg of chosenSegs) {
    const dx = seg.mx - cx;
    const dy = seg.my - cy;
    const rmx = dx * cosR - dy * sinR;
    const rmy = dx * sinR + dy * cosR;
    const nx = (rmx - 0.5 * (coreMinX + coreMaxX)) / (0.5 * coreW);
    const ny = (rmy - 0.5 * (coreMinY + coreMaxY)) / (0.5 * coreH);
    if (Math.abs(ny) >= Math.abs(nx)) {
      if (ny < 0) flatFlags[0] = true;
      else flatFlags[2] = true;
    } else {
      if (nx > 0) flatFlags[1] = true;
      else flatFlags[3] = true;
    }
  }

  const coreCX = 0.5 * (coreMinX + coreMaxX);
  const coreCY = 0.5 * (coreMinY + coreMaxY);
  const topPts = [], rightPts = [], botPts = [], leftPts = [];

  for (const p of rotContour) {
    const ux = (p.x - coreCX) / (0.5 * coreW);
    const uy = (p.y - coreCY) / (0.5 * coreH);
    if (uy < -0.35 && Math.abs(ux) < 0.64) topPts.push(p);
    if (ux > 0.35 && Math.abs(uy) < 0.64) rightPts.push(p);
    if (uy > 0.35 && Math.abs(ux) < 0.64) botPts.push(p);
    if (ux < -0.35 && Math.abs(uy) < 0.64) leftPts.push(p);
  }

  const classifySide = (idx, sPts, axis, sign, edgeCoord) => {
    if (flatFlags[idx]) return 'F';
    let maxOut = 0, maxIn = 0;
    for (const p of sPts) {
      const val = axis === 'y' ? p.y : p.x;
      const excursion = (val - edgeCoord) * sign;
      if (excursion > maxOut) maxOut = excursion;
      if (-excursion > maxIn) maxIn = -excursion;
    }
    if (maxOut > 0.14 * coreSize && maxOut >= maxIn) return 'T';
    if (maxIn > 0.14 * coreSize && maxIn > maxOut) return 'B';
    return maxOut >= maxIn ? 'T' : 'B';
  };

  const sides = [
    classifySide(0, topPts, 'y', -1, coreMinY),
    classifySide(1, rightPts, 'x', +1, coreMaxX),
    classifySide(2, botPts, 'y', +1, coreMaxY),
    classifySide(3, leftPts, 'x', -1, coreMinX),
  ];

  return {
    type,
    sides,
    shapeCode: sides.join('-'),
    centroid: { x: cx, y: cy },
    canonicalAngle: Number(canonicalAngle.toFixed(2)),
    core: {
      minX: coreMinX,
      maxX: coreMaxX,
      minY: coreMinY,
      maxY: coreMaxY,
      cx: coreCX,
      cy: coreCY,
      width: coreW,
      height: coreH,
    },
    flatSegments: chosenSegs.map((s) => ({
      p1: s.p1,
      p2: s.p2,
      mx: s.mx,
      my: s.my,
      len: s.len,
      angleDeg: s.angleDeg,
    })),
    contour: pts,
  };
}

function scalePiece(p, s) {
  return {
    ...p,
    area: Math.round(p.area * s * s),
    bbox: {
      x: Math.round(p.bbox.x * s),
      y: Math.round(p.bbox.y * s),
      w: Math.round(p.bbox.w * s),
      h: Math.round(p.bbox.h * s),
    },
    centroid: { x: p.centroid.x * s, y: p.centroid.y * s },
    core: {
      minX: p.core.minX * s,
      maxX: p.core.maxX * s,
      minY: p.core.minY * s,
      maxY: p.core.maxY * s,
      cx: p.core.cx * s,
      cy: p.core.cy * s,
      width: p.core.width * s,
      height: p.core.height * s,
    },
    flatSegments: p.flatSegments.map((seg) => ({
      ...seg,
      p1: { x: seg.p1.x * s, y: seg.p1.y * s },
      p2: { x: seg.p2.x * s, y: seg.p2.y * s },
      mx: seg.mx * s,
      my: seg.my * s,
      len: seg.len * s,
    })),
    contour: p.contour.map((pt) => ({ x: pt.x * s, y: pt.y * s })),
  };
}

/**
 * Segments all puzzle pieces on a table/tray image and classifies every piece as
 * corner, edge, or interior with straight-edge overlays and dominant color.
 */
export function segmentPieces(origImg, options = {}) {
  const maxWorkDim = 1050;
  const needsScale = Math.max(origImg.width, origImg.height) > maxWorkDim;
  const workScale = needsScale ? maxWorkDim / Math.max(origImg.width, origImg.height) : 1;
  const img = needsScale
    ? resizeBilinear(origImg, Math.round(origImg.width * workScale), Math.round(origImg.height * workScale))
    : origImg;
  const invScale = 1 / workScale;

  const { width: w, height: h, data } = img;
  const sensitivity = typeof options.sensitivity === 'number' ? options.sensitivity : 34;
  const minAreaPct = typeof options.minAreaPct === 'number' ? options.minAreaPct : 0.00035;
  const closeRadius = typeof options.closeRadius === 'number' ? options.closeRadius : 0;
  const bgMode = options.bgMode || 'auto'; // 'auto' | 'global' | 'local'

  const samplePt = options.samplePt
    ? { x: options.samplePt.x * workScale, y: options.samplePt.y * workScale }
    : null;

  const gray = toGrayscale(img);
  const { mag: edgeMag } = sobelGradients(gray, w, h);
  const { mag: smoothEdgeMag } = sobelGradients(gaussianBlurGray(gray, w, h, 1), w, h);
  let bg = estimateBackground(img, samplePt);
  let roiMask = null;
  let useLocalBg = bgMode === 'local';

  if (bgMode === 'auto' && !samplePt) {
    // Check if the outer border is cluttered (e.g. patterned rug around a white puzzle board or tablet bezels)
    if (bg.consistentRatio < 0.72) {
      const dom = findDominantFlatSurface(img, smoothEdgeMag);
      if (dom && dom.share > 0.25) {
        const iso = isolateBoardROI(img, dom, smoothEdgeMag);
        if (iso) {
          bg = { r: dom.r, g: dom.g, b: dom.b, consistentRatio: 1, mode: 'board-auto' };
          roiMask = iso;
          useLocalBg = true;
        } else {
          useLocalBg = true;
        }
      } else {
        useLocalBg = true;
      }
    } else {
      // Even with consistent border color, uneven lighting (glare/cloth folds) may exist inside!
      const fieldProbe = buildAdaptiveBackgroundField(img, smoothEdgeMag, bg, 6, 4, null);
      let maxDrift = 0;
      for (let i = 0; i < fieldProbe.gR.length; i++) {
        const d = Math.hypot(fieldProbe.gR[i] - bg.r, fieldProbe.gG[i] - bg.g, fieldProbe.gB[i] - bg.b);
        if (d > maxDrift) maxDrift = d;
      }
      if (maxDrift > 22) useLocalBg = true;
    }
  }

  const field = useLocalBg ? buildAdaptiveBackgroundField(img, smoothEdgeMag, bg, 8, 6, roiMask) : null;
  const rawMask = new Uint8Array(w * h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (roiMask && !roiMask[i]) continue;

      let br = bg.r, bgr = bg.g, bb = bg.b;
      if (field) {
        const fx = (x + 0.5) / field.tileW - 0.5;
        const fy = (y + 0.5) / field.tileH - 0.5;
        const tx0 = clamp(Math.floor(fx), 0, field.gridX - 1);
        const tx1 = clamp(tx0 + 1, 0, field.gridX - 1);
        const ty0 = clamp(Math.floor(fy), 0, field.gridY - 1);
        const ty1 = clamp(ty0 + 1, 0, field.gridY - 1);
        const wx = clamp(fx - tx0, 0, 1);
        const wy = clamp(fy - ty0, 0, 1);
        const i00 = ty0 * field.gridX + tx0;
        const i10 = ty0 * field.gridX + tx1;
        const i01 = ty1 * field.gridX + tx0;
        const i11 = ty1 * field.gridX + tx1;
        br = (field.gR[i00] * (1 - wx) + field.gR[i10] * wx) * (1 - wy) + (field.gR[i01] * (1 - wx) + field.gR[i11] * wx) * wy;
        bgr = (field.gG[i00] * (1 - wx) + field.gG[i10] * wx) * (1 - wy) + (field.gG[i01] * (1 - wx) + field.gG[i11] * wx) * wy;
        bb = (field.gB[i00] * (1 - wx) + field.gB[i10] * wx) * (1 - wy) + (field.gB[i01] * (1 - wx) + field.gB[i11] * wx) * wy;
      }

      const p = i * 4;
      const r = data[p], g = data[p + 1], b = data[p + 2];
      let dist = Math.hypot(r - br, g - bgr, b - bb);

      // Shadow suppression: cast shadows darken pixels without shifting chromaticity
      const bgLum = 0.2126 * br + 0.7152 * bgr + 0.0722 * bb;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      if (bgLum > 35 && lum < bgLum * 0.96 && lum > bgLum * 0.25) {
        const sc = lum / bgLum;
        const chromaDiff = Math.hypot(r - br * sc, g - bgr * sc, b - bb * sc);
        if (chromaDiff < 18 && dist < sensitivity * 1.85 && edgeMag[i] < 48) {
          dist *= 0.4;
        }
      }

      if (dist > sensitivity) rawMask[i] = 1;
    }
  }

  let mask = closeRadius > 0 ? erodeBinary(dilateBinary(rawMask, w, h, closeRadius), w, h, closeRadius) : rawMask;
  // Area-bounded hole fill so an enclosed table/mat surrounded by pieces or bezels is never flooded solid
  mask = fillInteriorHoles(mask, w, h, Math.max(400, Math.round(w * h * 0.015)));

  // Helper: 2-pass Chamfer (3,4) distance transform on a component's padded bbox
  const computeLocalChamfer = (labelsArr, comp) => {
    const cw = comp.bw + 2;
    const ch = comp.bh + 2;
    const dist = new Int32Array(cw * ch);
    for (let ly = 1; ly <= comp.bh; ly++) {
      const gy = comp.minY + ly - 1;
      const gRow = gy * w;
      const lRow = ly * cw;
      for (let lx = 1; lx <= comp.bw; lx++) {
        if (labelsArr[gRow + comp.minX + lx - 1] !== comp.lid) continue;
        const idx = lRow + lx;
        dist[idx] = Math.min(dist[idx - 1] + 3, dist[idx - cw] + 3, dist[idx - cw - 1] + 4, dist[idx - cw + 1] + 4);
      }
    }
    let maxD = 0;
    for (let ly = comp.bh; ly >= 1; ly--) {
      const lRow = ly * cw;
      for (let lx = comp.bw; lx >= 1; lx--) {
        const idx = lRow + lx;
        if (!dist[idx]) continue;
        const d = Math.min(dist[idx], dist[idx + 1] + 3, dist[idx + cw] + 3, dist[idx + cw + 1] + 4, dist[idx + cw - 1] + 4);
        dist[idx] = d;
        if (d > maxD) maxD = d;
      }
    }
    return { cw, ch, dist, maxD };
  };

  // Pass 1: connected components labeling (BFS)
  const labels = new Int32Array(w * h);
  const minArea = Math.max(80, Math.round(w * h * minAreaPct));
  const maxArea = Math.round(w * h * 0.65);
  const queue = new Int32Array(w * h);
  const comps = [];
  let nextLabel = 1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const startIdx = y * w + x;
      if (!mask[startIdx] || labels[startIdx]) continue;

      const lid = nextLabel++;
      let head = 0, tail = 0;
      labels[startIdx] = lid;
      queue[tail++] = startIdx;

      let minX = x, maxX = x, minY = y, maxY = y;
      while (head < tail) {
        const idx = queue[head++];
        const px = idx % w;
        const py = (idx - px) / w;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;

        if (px > 0 && mask[idx - 1] && !labels[idx - 1]) { labels[idx - 1] = lid; queue[tail++] = idx - 1; }
        if (px < w - 1 && mask[idx + 1] && !labels[idx + 1]) { labels[idx + 1] = lid; queue[tail++] = idx + 1; }
        if (py > 0 && mask[idx - w] && !labels[idx - w]) { labels[idx - w] = lid; queue[tail++] = idx - w; }
        if (py < h - 1 && mask[idx + w] && !labels[idx + w]) { labels[idx + w] = lid; queue[tail++] = idx + w; }
      }

      const area = tail;
      if (area < minArea || area > maxArea) continue;
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const comp = { lid, area, minX, maxX, minY, maxY, bw, bh, maxD: 0, maxR: 0, ratio: 0 };
      const { maxD } = computeLocalChamfer(labels, comp);
      comp.maxD = maxD;
      comp.maxR = maxD / 3;
      comp.ratio = area / Math.max(1, comp.maxR * comp.maxR);
      comps.push(comp);
    }
  }

  // Pass 2: strict cluster-only linear-time bucket-queue watershed splitter
  const medCompArea = comps.length ? medianOf(comps.map((c) => c.area)) : 0;
  const singleComps = comps.filter((c) => c.ratio <= 13.5 && c.area >= 350);
  const refR = singleComps.length >= 4 ? medianOf(singleComps.map((c) => c.maxR)) : 0;

  const finalEntries = []; // { labelId, minX, maxX, minY, maxY, wasSplit }
  let splitClusters = 0;
  let splitPieces = 0;

  for (const c of comps) {
    const isCluster = c.ratio > 22.0 || (medCompArea > 0 && c.area > medCompArea * 1.95 && c.ratio > 13.5);
    let didSplit = false;

    if (isCluster) {
      const { cw, ch, dist, maxD } = computeLocalChamfer(labels, c);
      const targetR = refR > 5 ? refR : Math.min(c.maxR * 0.78, 16);
      const minPeakD = Math.max(18, Math.round(targetR * 3 * 0.58));
      const supR = Math.max(7, Math.round(targetR * 0.85));
      const peaks = [];

      for (let ly = 1; ly <= c.bh; ly++) {
        const lRow = ly * cw;
        for (let lx = 1; lx <= c.bw; lx++) {
          const v = dist[lRow + lx];
          if (v < minPeakD) continue;
          let isMax = true;
          const y0 = Math.max(1, ly - supR);
          const y1 = Math.min(c.bh, ly + supR);
          const x0 = Math.max(1, lx - supR);
          const x1 = Math.min(c.bw, lx + supR);
          for (let yy = y0; yy <= y1 && isMax; yy++) {
            const yyRow = yy * cw;
            for (let xx = x0; xx <= x1; xx++) {
              if (xx === lx && yy === ly) continue;
              const nv = dist[yyRow + xx];
              if (nv > v || (nv === v && (yy < ly || (yy === ly && xx < lx)))) {
                isMax = false;
                break;
              }
            }
          }
          if (isMax) peaks.push({ x: lx, y: ly, d: v });
        }
      }

      peaks.sort((a, b) => b.d - a.d);
      const kept = [];
      const minPeakSep = Math.max(14, targetR * 1.35);
      for (const pk of peaks) {
        let tooClose = false;
        for (const kp of kept) {
          if (Math.hypot(pk.x - kp.x, pk.y - kp.y) < minPeakSep) {
            tooClose = true;
            break;
          }
        }
        if (!tooClose) kept.push(pk);
      }

      if (kept.length >= 2) {
        const subLabels = new Int32Array(cw * ch);
        const inQueue = new Uint8Array(cw * ch);
        const newLids = kept.map(() => nextLabel++);
        const buckets = Array.from({ length: maxD + 1 }, () => []);

        // Stamp 3x3 seeds on pixels belonging to c.lid
        for (let k = 0; k < kept.length; k++) {
          const sk = k + 1;
          const pk = kept[k];
          for (let dy = -1; dy <= 1; dy++) {
            const sy = pk.y + dy;
            if (sy < 1 || sy > c.bh) continue;
            const gy = c.minY + sy - 1;
            for (let dx = -1; dx <= 1; dx++) {
              const sx = pk.x + dx;
              if (sx < 1 || sx > c.bw) continue;
              const gx = c.minX + sx - 1;
              const lidx = sy * cw + sx;
              if (labels[gy * w + gx] === c.lid && !subLabels[lidx]) {
                subLabels[lidx] = sk;
              }
            }
          }
        }

        const pushNeighbors = (lidx, maxBucket) => {
          const lx = lidx % cw;
          const ly = (lidx - lx) / cw;
          const dirs = [-1, 1, -cw, cw];
          for (let di = 0; di < 4; di++) {
            const n = lidx + dirs[di];
            const nlx = n % cw;
            const nly = (n - nlx) / cw;
            if (nlx < 1 || nlx > c.bw || nly < 1 || nly > c.bh) continue;
            if (subLabels[n] || inQueue[n] || dist[n] <= 0) continue;
            inQueue[n] = 1;
            const bIdx = Math.min(maxBucket, dist[n]);
            buckets[bIdx].push(n);
          }
        };

        // Seed initial frontier around all peak stamps
        for (let ly = 1; ly <= c.bh; ly++) {
          const lRow = ly * cw;
          for (let lx = 1; lx <= c.bw; lx++) {
            if (subLabels[lRow + lx]) pushNeighbors(lRow + lx, maxD);
          }
        }

        // Linear-time bucket-queue watershed flood from maxD down to 1
        for (let d = maxD; d >= 1; d--) {
          const b = buckets[d];
          while (b.length > 0) {
            const lidx = b.pop();
            if (subLabels[lidx]) continue;
            // Pick the labeled 4-neighbor with highest distance value
            let bestLab = 0;
            let bestND = -1;
            const nbs = [lidx - 1, lidx + 1, lidx - cw, lidx + cw];
            for (let di = 0; di < 4; di++) {
              const n = nbs[di];
              const sl = subLabels[n];
              if (sl && dist[n] > bestND) {
                bestND = dist[n];
                bestLab = sl;
              }
            }
            if (!bestLab) continue;
            subLabels[lidx] = bestLab;
            pushNeighbors(lidx, d);
          }
        }

        // Clear original cluster label in global labels[]; write back each split piece's main connected region
        for (let gy = c.minY; gy <= c.maxY; gy++) {
          const gRow = gy * w;
          for (let gx = c.minX; gx <= c.maxX; gx++) {
            if (labels[gRow + gx] === c.lid) labels[gRow + gx] = 0;
          }
        }

        const subVisited = new Uint8Array(cw * ch);
        const bfsQ = new Int32Array(c.area + 16);
        let addedForCluster = 0;

        for (let k = 0; k < kept.length; k++) {
          const sk = k + 1;
          const newLid = newLids[k];
          const pk = kept[k];
          let seedIdx = pk.y * cw + pk.x;
          if (subLabels[seedIdx] !== sk) {
            seedIdx = -1;
            for (let dy = -1; dy <= 1 && seedIdx < 0; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                const cand = (pk.y + dy) * cw + (pk.x + dx);
                if (cand >= 0 && cand < cw * ch && subLabels[cand] === sk) {
                  seedIdx = cand;
                  break;
                }
              }
            }
          }
          if (seedIdx < 0 || subVisited[seedIdx]) continue;

          let hd = 0, tl = 0;
          subVisited[seedIdx] = 1;
          bfsQ[tl++] = seedIdx;
          let pMinX = c.maxX, pMaxX = c.minX, pMinY = c.maxY, pMaxY = c.minY;

          while (hd < tl) {
            const lidx = bfsQ[hd++];
            const lx = lidx % cw;
            const ly = (lidx - lx) / cw;
            const gx = c.minX + lx - 1;
            const gy = c.minY + ly - 1;
            labels[gy * w + gx] = newLid;
            if (gx < pMinX) pMinX = gx;
            if (gx > pMaxX) pMaxX = gx;
            if (gy < pMinY) pMinY = gy;
            if (gy > pMaxY) pMaxY = gy;

            if (lx > 1 && subLabels[lidx - 1] === sk && !subVisited[lidx - 1]) { subVisited[lidx - 1] = 1; bfsQ[tl++] = lidx - 1; }
            if (lx < c.bw && subLabels[lidx + 1] === sk && !subVisited[lidx + 1]) { subVisited[lidx + 1] = 1; bfsQ[tl++] = lidx + 1; }
            if (ly > 1 && subLabels[lidx - cw] === sk && !subVisited[lidx - cw]) { subVisited[lidx - cw] = 1; bfsQ[tl++] = lidx - cw; }
            if (ly < c.bh && subLabels[lidx + cw] === sk && !subVisited[lidx + cw]) { subVisited[lidx + cw] = 1; bfsQ[tl++] = lidx + cw; }
          }

          if (tl >= minArea) {
            finalEntries.push({ labelId: newLid, minX: pMinX, maxX: pMaxX, minY: pMinY, maxY: pMaxY, wasSplit: true });
            addedForCluster++;
          } else {
            for (let qi = 0; qi < tl; qi++) {
              const lidx = bfsQ[qi];
              const lx = lidx % cw;
              const ly = (lidx - lx) / cw;
              labels[(c.minY + ly - 1) * w + (c.minX + lx - 1)] = 0;
            }
          }
        }

        if (addedForCluster > 0) {
          didSplit = true;
          splitClusters++;
          splitPieces += addedForCluster;
        }
      }
    }

    if (!didSplit) {
      finalEntries.push({ labelId: c.lid, minX: c.minX, maxX: c.maxX, minY: c.minY, maxY: c.maxY, wasSplit: false });
    }
  }

  // Pass 3: extract contours, apply sliver & glare filters, and analyze piece geometry
  const rawPieces = [];
  for (const entry of finalEntries) {
    const { labelId, minX, maxX, minY, maxY, wasSplit } = entry;
    let startX = -1, startY = -1;
    let area = 0;
    let sumR = 0, sumG = 0, sumB = 0;
    const pixelCoords = [];

    for (let py = minY; py <= maxY; py++) {
      const row = py * w;
      for (let px = minX; px <= maxX; px++) {
        const idx = row + px;
        if (labels[idx] !== labelId) continue;
        if (startX < 0) { startX = px; startY = py; }
        area++;
        const p4 = idx * 4;
        sumR += data[p4];
        sumG += data[p4 + 1];
        sumB += data[p4 + 2];
        pixelCoords.push(px, py);
      }
    }

    if (startX < 0 || area < minArea) continue;

    // Reject thin 1D cloth-fold slivers or tiny noise artifacts
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const aspect = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
    const fillRatio = area / Math.max(1, bw * bh);
    if (aspect > 3.8 || (aspect > 3.0 && fillRatio < 0.35)) continue;

    const contour = traceMooreContour(labels, w, h, labelId, startX, startY);
    if (contour.length < 16) continue;

    const meanR = Math.round(sumR / area);
    const meanG = Math.round(sumG / area);
    const meanB = Math.round(sumB / area);
    const hsv = rgbToHsv(meanR, meanG, meanB);

    // Reject soft, edgeless specular glare spots on glossy surfaces (no physical cardboard cut edge)
    if (useLocalBg && hsv.s < 0.16 && hsv.v > 0.65) {
      let edgeSum = 0;
      const cStep = Math.max(1, Math.floor(contour.length / 40));
      let eCnt = 0;
      for (let ci = 0; ci < contour.length; ci += cStep) {
        const pt = contour[ci];
        edgeSum += edgeMag[pt.y * w + pt.x];
        eCnt++;
      }
      const meanBoundaryEdge = edgeSum / Math.max(1, eCnt);
      if (meanBoundaryEdge < 60) continue;
    }

    const geomOpts = wasSplit
      ? { ...options, seamContext: { labels, w, h, labelId } }
      : options;
    const geom = analyzePieceGeometry(contour, area, pixelCoords, geomOpts);

    rawPieces.push({
      id: rawPieces.length + 1,
      labelId,
      wasSplit,
      area,
      bbox: { x: minX, y: minY, w: bw, h: bh },
      dominantColor: { r: meanR, g: meanG, b: meanB, h: Math.round(hsv.h), s: hsv.s, v: hsv.v },
      ...geom,
    });
  }

  // Relative noise filter: trim tiny specks on dense trays and small trays alike
  let pieces = rawPieces;
  let unsplitClusters = 0;
  if (rawPieces.length >= 25) {
    const medArea = medianOf(rawPieces.map((p) => p.area));
    unsplitClusters = rawPieces.filter((p) => p.area > medArea * 6.0).length;
    pieces = rawPieces.filter((p) => p.area >= medArea * 0.25 && p.area <= medArea * 6.0);
  } else if (rawPieces.length >= 4) {
    const sortedAreas = rawPieces.map((p) => p.area).sort((a, b) => a - b);
    const p75 = sortedAreas[Math.floor(sortedAreas.length * 0.75)];
    pieces = rawPieces.filter((p) => p.area >= p75 * 0.16);
  }

  // Sort pieces reading order (top-to-bottom bands, left-to-right)
  const bandH = Math.max(36, Math.round(h / 10));
  pieces.sort((a, b) => {
    const rowA = Math.round(a.centroid.y / bandH);
    const rowB = Math.round(b.centroid.y / bandH);
    if (rowA !== rowB) return rowA - rowB;
    return a.centroid.x - b.centroid.x;
  });

  const finalPieces = needsScale
    ? pieces.map((p, idx) => ({ ...scalePiece(p, invScale), id: idx + 1, wasSplit: p.wasSplit }))
    : pieces.map((p, idx) => ({ ...p, id: idx + 1 }));

  const corners = finalPieces.filter((p) => p.type === 'corner').length;
  const edges = finalPieces.filter((p) => p.type === 'edge').length;
  const interior = finalPieces.filter((p) => p.type === 'interior').length;

  return {
    pieces: finalPieces,
    mask,
    bgColor: { r: bg.r, g: bg.g, b: bg.b },
    bgModeUsed: roiMask ? 'board-auto' : useLocalBg ? 'local-adaptive' : 'global',
    splitClusters,
    splitPieces,
    unsplitClusters,
    counts: { total: finalPieces.length, corners, edges, interior },
  };
}
