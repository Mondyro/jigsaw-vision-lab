/**
 * Perspective homography and 4-corner frame rectification.
 * Used to straighten skewed photos of puzzle boxes and angled captures.
 */
import { clamp, createBuffer, gaussianBlurGray, sampleBilinear, toGrayscale, sobelGradients, medianOf } from './imgutils.js';

/**
 * Solves A * x = b using Gaussian elimination with partial pivoting.
 * A is an array of n row arrays (mutated copy is made internally).
 */
export function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let pivotVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > pivotVal) {
        pivotVal = v;
        pivotRow = r;
      }
    }
    if (pivotVal < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const diag = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= diag;

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (Math.abs(factor) < 1e-15) continue;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = M[i][n];
  return x;
}

/**
 * Computes a 3x3 homography matrix H (9-element Float64Array, row-major, h8 = 1)
 * mapping each 2D point srcPts[i] -> dstPts[i]:
 *   u = (h0*x + h1*y + h2) / (h6*x + h7*y + 1)
 *   v = (h3*x + h4*y + h5) / (h6*x + h7*y + 1)
 */
export function computeHomography(srcPts, dstPts) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const x = srcPts[i].x;
    const y = srcPts[i].y;
    const u = dstPts[i].x;
    const v = dstPts[i].y;
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]);
    b.push(v);
  }
  const h = solveLinearSystem(A, b);
  if (!h) {
    return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  }
  return new Float64Array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1]);
}

export function applyHomography(H, x, y) {
  const denom = H[6] * x + H[7] * y + H[8];
  if (Math.abs(denom) < 1e-10) return { x: 0, y: 0 };
  return {
    x: (H[0] * x + H[1] * y + H[2]) / denom,
    y: (H[3] * x + H[4] * y + H[5]) / denom,
  };
}

/**
 * Rectifies a quadrilateral region quad4 ([TL, TR, BR, BL]) from srcImg
 * into a flat rectangular buffer of dimensions outW x outH.
 * Computes H mapping destination rectangle -> source quad4 for hole-free inverse mapping.
 */
export function warpPerspective(srcImg, quad4, outW, outH) {
  const w = Math.max(8, Math.round(outW));
  const h = Math.max(8, Math.round(outH));
  const dstRect = [
    { x: 0, y: 0 },
    { x: w - 1, y: 0 },
    { x: w - 1, y: h - 1 },
    { x: 0, y: h - 1 },
  ];
  const H = computeHomography(dstRect, quad4);
  const out = createBuffer(w, h);
  const od = out.data;
  const rgba = new Float32Array(4);

  for (let y = 0; y < h; y++) {
    const h1y = H[1] * y + H[2];
    const h4y = H[4] * y + H[5];
    const h7y = H[7] * y + H[8];
    for (let x = 0; x < w; x++) {
      const denom = H[6] * x + h7y;
      const sx = (H[0] * x + h1y) / denom;
      const sy = (H[3] * x + h4y) / denom;
      sampleBilinear(srcImg, sx, sy, rgba);
      const di = (y * w + x) * 4;
      od[di] = Math.round(rgba[0]);
      od[di + 1] = Math.round(rgba[1]);
      od[di + 2] = Math.round(rgba[2]);
      od[di + 3] = 255;
    }
  }
  return out;
}

/**
 * Projects a rectangular source image into a destination quadrilateral quad4
 * (useful for testing perspective distortion and round-trip unwarping).
 */
export function warpIntoQuad(srcImg, quad4, outW, outH) {
  const w = Math.max(8, Math.round(outW));
  const h = Math.max(8, Math.round(outH));
  const srcRect = [
    { x: 0, y: 0 },
    { x: srcImg.width - 1, y: 0 },
    { x: srcImg.width - 1, y: srcImg.height - 1 },
    { x: 0, y: srcImg.height - 1 },
  ];
  const H = computeHomography(quad4, srcRect);
  const out = createBuffer(w, h, 28);
  const od = out.data;
  // Make alpha opaque
  for (let i = 3; i < od.length; i += 4) od[i] = 255;

  const rgba = new Float32Array(4);
  for (let y = 0; y < h; y++) {
    const h1y = H[1] * y + H[2];
    const h4y = H[4] * y + H[5];
    const h7y = H[7] * y + H[8];
    for (let x = 0; x < w; x++) {
      const denom = H[6] * x + h7y;
      if (Math.abs(denom) < 1e-8) continue;
      const sx = (H[0] * x + h1y) / denom;
      const sy = (H[3] * x + h4y) / denom;
      if (sx >= 0 && sx <= srcImg.width - 1 && sy >= 0 && sy <= srcImg.height - 1) {
        sampleBilinear(srcImg, sx, sy, rgba);
        const di = (y * w + x) * 4;
        od[di] = Math.round(rgba[0]);
        od[di + 1] = Math.round(rgba[1]);
        od[di + 2] = Math.round(rgba[2]);
        od[di + 3] = 255;
      }
    }
  }
  return out;
}

function quadArea(q) {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i];
    const b = q[(i + 1) % 4];
    sum += a.x * b.y - b.x * a.y;
  }
  return Math.abs(sum) * 0.5;
}

function isConvexQuad(q) {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i];
    const b = q[(i + 1) % 4];
    const c = q[(i + 2) % 4];
    const cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(cross) < 1e-3) return false;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
  }
  return true;
}

/**
 * Estimates a 4-corner box/card quadrilateral [TL, TR, BR, BL] against the outer border
 * using median border color + Sobel edge energy fallback. Safely returns a 4% inset if
 * the frame fills the photo or no strong rectangle dominates.
 */
export function autoDetectFrame(img) {
  const { width: w, height: h, data } = img;
  const fallback = [
    { x: Math.round(w * 0.04), y: Math.round(h * 0.04) },
    { x: Math.round(w * 0.96), y: Math.round(h * 0.04) },
    { x: Math.round(w * 0.96), y: Math.round(h * 0.96) },
    { x: Math.round(w * 0.04), y: Math.round(h * 0.96) },
  ];

  // Primary detector: small-angle oriented Radon border-line search in the 4 outer bands
  // (ignores inner landscape horizons and loose border pieces along the photo edge)
  const sc = Math.max(1, Math.round(Math.max(w, h) / 480));
  const sw = Math.floor(w / sc);
  const sh = Math.floor(h / sc);
  if (sw >= 48 && sh >= 48) {
    const grayDs = new Float32Array(sw * sh);
    for (let y = 0; y < sh; y++) {
      const sy = y * sc;
      for (let x = 0; x < sw; x++) {
        const p = (sy * w + x * sc) * 4;
        grayDs[y * sw + x] = 0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2];
      }
    }
    const sg = gaussianBlurGray(grayDs, sw, sh, 1);
    const { gx, gy } = sobelGradients(sg, sw, sh);

    const findBestEdgeLine = (isHoriz, bandMin, bandMax) => {
      let bestScore = -1;
      let bestPos = 0;
      let bestSlope = 0;
      const len = isHoriz ? sw : sh;
      const perp = isHoriz ? sh : sw;
      const i0 = Math.max(4, Math.round(bandMin * perp));
      const i1 = Math.min(perp - 5, Math.round(bandMax * perp));
      const span0 = Math.round(len * 0.12);
      const span1 = Math.round(len * 0.88);
      for (let si = -10; si <= 10; si++) {
        const slope = si * 0.02; // ±11.3°
        for (let pos = i0; pos <= i1; pos += 2) {
          let score = 0;
          let support = 0;
          for (let t = span0; t < span1; t += 2) {
            const u = Math.round(pos + slope * (t - len * 0.5));
            if (u < 2 || u >= perp - 2) continue;
            const x = isHoriz ? t : u;
            const y = isHoriz ? u : t;
            const idx = y * sw + x;
            const agx = Math.abs(gx[idx]);
            const agy = Math.abs(gy[idx]);
            const primary = isHoriz ? agy : agx;
            const ortho = isHoriz ? agx : agy;
            if (primary > 20 && primary > ortho * 1.4) {
              score += Math.min(120, primary);
              support++;
            }
          }
          if (support > (span1 - span0) * 0.14 && score > bestScore) {
            bestScore = score;
            bestPos = pos;
            bestSlope = slope;
          }
        }
      }
      return bestScore > 0 ? { pos: bestPos, slope: bestSlope, score: bestScore } : null;
    };

    const topL = findBestEdgeLine(true, 0.04, 0.34);
    const botL = findBestEdgeLine(true, 0.68, 0.96);
    const leftL = findBestEdgeLine(false, 0.04, 0.34);
    const rightL = findBestEdgeLine(false, 0.68, 0.96);

    if (topL && botL && leftL && rightL) {
      const intersect = (hLine, vLine) => {
        const cx = sw * 0.5;
        const cy = sh * 0.5;
        const A = hLine.pos - hLine.slope * cx;
        const B = vLine.pos - vLine.slope * cy;
        const denom = 1 - hLine.slope * vLine.slope;
        if (Math.abs(denom) < 1e-6) return null;
        const x = (B + vLine.slope * A) / denom;
        const y = A + hLine.slope * x;
        return {
          x: clamp(Math.round(x * sc), 0, w - 1),
          y: clamp(Math.round(y * sc), 0, h - 1),
        };
      };
      const tl = intersect(topL, leftL);
      const tr = intersect(topL, rightL);
      const br = intersect(botL, rightL);
      const bl = intersect(botL, leftL);
      if (tl && tr && br && bl) {
        const rQuad = [tl, tr, br, bl];
        const rAreaFrac = quadArea(rQuad) / (w * h);
        if (rAreaFrac >= 0.18 && rAreaFrac <= 0.96 && isConvexQuad(rQuad)) {
          return rQuad;
        }
      }
    }
  }

  // Sample outer border ring median color
  const rs = [], gs = [], bs = [];
  const step = Math.max(1, Math.floor(Math.min(w, h) / 40));
  const ring = Math.max(2, Math.min(6, Math.floor(Math.min(w, h) * 0.02)));
  for (let x = 0; x < w; x += step) {
    for (let y = 0; y < ring; y++) {
      let p = (y * w + x) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
      p = ((h - 1 - y) * w + x) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
    }
  }
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < ring; x++) {
      let p = (y * w + x) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
      p = (y * w + (w - 1 - x)) * 4;
      rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
    }
  }
  const bgR = medianOf(rs);
  const bgG = medianOf(gs);
  const bgB = medianOf(bs);

  // Measure background consistency
  let consistent = 0;
  for (let i = 0; i < rs.length; i++) {
    const d = Math.hypot(rs[i] - bgR, gs[i] - bgG, bs[i] - bgB);
    if (d < 36) consistent++;
  }
  const hasUniformBorder = consistent / Math.max(1, rs.length) > 0.65;

  const stride = Math.max(1, Math.floor(Math.max(w, h) / 220));
  const candidates = [];

  if (hasUniformBorder) {
    for (let y = ring; y < h - ring; y += stride) {
      for (let x = ring; x < w - ring; x += stride) {
        const p = (y * w + x) * 4;
        const d = Math.hypot(data[p] - bgR, data[p + 1] - bgG, data[p + 2] - bgB);
        if (d > 38) candidates.push({ x, y });
      }
    }
  } else {
    const gray = toGrayscale(img);
    const { mag } = sobelGradients(gray, w, h);
    let maxMag = 0;
    for (let i = 0; i < mag.length; i++) if (mag[i] > maxMag) maxMag = mag[i];
    const thresh = Math.max(45, maxMag * 0.25);
    for (let y = 2; y < h - 2; y += stride) {
      for (let x = 2; x < w - 2; x += stride) {
        if (mag[y * w + x] > thresh) candidates.push({ x, y });
      }
    }
  }

  if (candidates.length < 24) return fallback;

  // Extreme corner extraction: TL (min x+y), TR (max x-y), BR (max x+y), BL (min x-y)
  let tl = candidates[0], tr = candidates[0], br = candidates[0], bl = candidates[0];
  let minSum = Infinity, maxSum = -Infinity, maxDiff = -Infinity, minDiff = Infinity;
  for (let i = 0; i < candidates.length; i++) {
    const pt = candidates[i];
    const s = pt.x + pt.y;
    const d = pt.x - pt.y;
    if (s < minSum) { minSum = s; tl = pt; }
    if (s > maxSum) { maxSum = s; br = pt; }
    if (d > maxDiff) { maxDiff = d; tr = pt; }
    if (d < minDiff) { minDiff = d; bl = pt; }
  }

  const quad = [
    { x: Math.round(tl.x), y: Math.round(tl.y) },
    { x: Math.round(tr.x), y: Math.round(tr.y) },
    { x: Math.round(br.x), y: Math.round(br.y) },
    { x: Math.round(bl.x), y: Math.round(bl.y) },
  ];

  const areaFrac = quadArea(quad) / (w * h);
  if (areaFrac < 0.2 || areaFrac > 0.96 || !isConvexQuad(quad)) {
    return fallback;
  }
  return quad;
}

/**
 * Estimates the top 3 likely (cols, rows) grids from a puzzle's nominal piece count
 * (e.g. 500, 1000) and the rectified box artwork's aspect ratio (boxW / boxH).
 */
export function estimateGridDimensions(totalPieces, boxW, boxH) {
  const N = Math.max(4, Math.round(totalPieces || 100));
  const aspect = Math.max(0.25, Math.min(4, (boxW || 4) / Math.max(1, boxH || 3)));
  const cIdeal = Math.sqrt(N * aspect);
  const rIdeal = Math.sqrt(N / aspect);
  const cands = [];
  const seen = new Set();
  const span = Math.max(2, Math.min(8, Math.round(Math.sqrt(N) * 0.25)));

  for (let c = Math.max(2, Math.round(cIdeal) - span); c <= Math.min(80, Math.round(cIdeal) + span); c++) {
    for (let r = Math.max(2, Math.round(rIdeal) - span); r <= Math.min(80, Math.round(rIdeal) + span); r++) {
      const prod = c * r;
      const countErr = Math.abs(prod - N) / N;
      if (countErr > 0.08) continue;
      const key = `${c}x${r}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const cellAspect = ((boxW || 4) / c) / Math.max(1, (boxH || 3) / r);
      const sqErr = Math.abs(Math.log(Math.max(0.2, cellAspect)));
      const cost = sqErr * 1.4 + countErr * 1.2 + (prod === N ? -0.02 : 0);
      cands.push({ cols: c, rows: r, actualPieces: prod, cellAspect: Number(cellAspect.toFixed(2)), cost });
    }
  }

  cands.sort((a, b) => a.cost - b.cost);
  if (!cands.length) {
    const c = Math.max(2, Math.round(cIdeal));
    const r = Math.max(2, Math.round(N / c));
    return [{ cols: c, rows: r, actualPieces: c * r, cellAspect: Number((((boxW || 4) / c) / Math.max(1, (boxH || 3) / r)).toFixed(2)) }];
  }
  return cands.slice(0, 3).map(({ cost, ...rest }) => rest);
}

/**
 * Estimates (cols, rows) from the count of sorted edge + corner border pieces
 * using cols + rows = (borderPieces + 4) / 2 split by the box aspect ratio.
 */
export function estimateGridFromBorderCount(borderPieces, boxW, boxH) {
  const B = Math.max(4, Math.round(borderPieces || 12));
  const halfPerim = Math.max(4, Math.round((B + 4) / 2));
  const aspect = Math.max(0.25, Math.min(4, (boxW || 4) / Math.max(1, boxH || 3)));
  const c = Math.max(2, Math.min(halfPerim - 2, Math.round((halfPerim * aspect) / (1 + aspect))));
  const r = Math.max(2, halfPerim - c);
  const cands = [{ cols: c, rows: r, actualPieces: c * r }];
  if (c + 1 < halfPerim - 1) cands.push({ cols: c + 1, rows: halfPerim - (c + 1), actualPieces: (c + 1) * (halfPerim - (c + 1)) });
  if (c - 1 >= 2) cands.push({ cols: c - 1, rows: halfPerim - (c - 1), actualPieces: (c - 1) * (halfPerim - (c - 1)) });
  return cands.map((x) => ({
    ...x,
    cellAspect: Number((((boxW || 4) / x.cols) / Math.max(1, (boxH || 3) / x.rows)).toFixed(2)),
  }));
}
