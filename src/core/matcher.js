/**
 * Piece-to-Box Matcher using multi-cue scoring (masked RGB ZNCC + Sobel gradient
 * orientation cosine similarity + brightness-normalized chroma proximity) with
 * optional edge/corner/flat-side shape constraints and global greedy assignment.
 */
import { clamp, sampleBilinear, sobelGradients } from './imgutils.js';

/**
 * Extracts a straightened square patch of size (patchSize x patchSize) covering
 * the piece's core rectangle (inset slightly to ignore cardboard edge bevels).
 */
export function extractStraightenedPiece(trayImg, piece, patchSize = 20, insetFrac = 0.06) {
  const rad = (piece.canonicalAngle * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);

  const coreW = Math.max(8, piece.core.width);
  const coreH = Math.max(8, piece.core.height);
  const halfW = coreW * 0.5 * (1 - insetFrac);
  const halfH = coreH * 0.5 * (1 - insetFrac);
  const coreCX = piece.core.cx;
  const coreCY = piece.core.cy;

  const n = patchSize * patchSize;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  const gray = new Float32Array(n);
  const mask = new Uint8Array(n);
  const rgba = new Float32Array(4);

  for (let py = 0; py < patchSize; py++) {
    const uy = ((py + 0.5) / patchSize) * 2 - 1;
    const ry = coreCY + uy * halfH;
    for (let px = 0; px < patchSize; px++) {
      const ux = ((px + 0.5) / patchSize) * 2 - 1;
      const rx = coreCX + ux * halfW;

      // Map rotated canonical coords (rx, ry) back to original tray image coords
      const sx = piece.centroid.x + rx * cosA - ry * sinA;
      const sy = piece.centroid.y + rx * sinA + ry * cosA;
      sampleBilinear(trayImg, sx, sy, rgba);
      const i = py * patchSize + px;
      r[i] = rgba[0];
      g[i] = rgba[1];
      b[i] = rgba[2];
      gray[i] = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2];
      mask[i] = 1;
    }
  }

  // Softly mask out extreme corners of the patch if any side is a blank (innie)
  // so tabletop background peeking inside a blank never corrupts matching
  if (piece.sides) {
    const margin = Math.max(2, Math.floor(patchSize * 0.26));
    const midLo = Math.floor(patchSize * 0.28);
    const midHi = Math.ceil(patchSize * 0.72);
    for (let py = 0; py < patchSize; py++) {
      for (let px = 0; px < patchSize; px++) {
        const i = py * patchSize + px;
        if (piece.sides[0] === 'B' && py < margin && px >= midLo && px <= midHi) mask[i] = 0;
        if (piece.sides[1] === 'B' && px >= patchSize - margin && py >= midLo && py <= midHi) mask[i] = 0;
        if (piece.sides[2] === 'B' && py >= patchSize - margin && px >= midLo && px <= midHi) mask[i] = 0;
        if (piece.sides[3] === 'B' && px < margin && py >= midLo && py <= midHi) mask[i] = 0;
      }
    }
  }

  return { size: patchSize, r, g, b, gray, mask };
}

function rotatePatchCW(patch, rotIdx) {
  const k = ((rotIdx % 4) + 4) % 4;
  if (k === 0) return patch;
  const s = patch.size;
  const n = s * s;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  const gray = new Float32Array(n);
  const mask = new Uint8Array(n);

  for (let y = 0; y < s; y++) {
    for (let x = 0; x < s; x++) {
      let nx = x, ny = y;
      if (k === 1) { nx = s - 1 - y; ny = x; }
      else if (k === 2) { nx = s - 1 - x; ny = s - 1 - y; }
      else { nx = y; ny = s - 1 - x; }
      const si = y * s + x;
      const di = ny * s + nx;
      r[di] = patch.r[si];
      g[di] = patch.g[si];
      b[di] = patch.b[si];
      gray[di] = patch.gray[si];
      mask[di] = patch.mask[si];
    }
  }
  return { size: s, r, g, b, gray, mask };
}

function rotateSidesCW(sides, rotIdx) {
  const k = ((rotIdx % 4) + 4) % 4;
  return [
    sides[(0 - k + 4) % 4],
    sides[(1 - k + 4) % 4],
    sides[(2 - k + 4) % 4],
    sides[(3 - k + 4) % 4],
  ];
}

function sampleBoxPatch(boxImg, x0, y0, cellW, cellH, patchSize) {
  const n = patchSize * patchSize;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  const gray = new Float32Array(n);
  const rgba = new Float32Array(4);
  const inset = 0.06;
  const ix0 = x0 + cellW * inset;
  const iy0 = y0 + cellH * inset;
  const iw = cellW * (1 - 2 * inset);
  const ih = cellH * (1 - 2 * inset);

  for (let py = 0; py < patchSize; py++) {
    const sy = iy0 + ((py + 0.5) / patchSize) * ih;
    for (let px = 0; px < patchSize; px++) {
      const sx = ix0 + ((px + 0.5) / patchSize) * iw;
      sampleBilinear(boxImg, sx, sy, rgba);
      const i = py * patchSize + px;
      r[i] = rgba[0];
      g[i] = rgba[1];
      b[i] = rgba[2];
      gray[i] = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2];
    }
  }
  return { size: patchSize, r, g, b, gray };
}

function computePatchScore(pPatch, pGrad, bPatch, bGrad) {
  const s = pPatch.size;
  const n = s * s;
  const mask = pPatch.mask;

  let cnt = 0;
  let prMean = 0, pgMean = 0, pbMean = 0, pLumMean = 0;
  let brMean = 0, bgMean = 0, bbMean = 0, bLumMean = 0;

  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    prMean += pPatch.r[i]; pgMean += pPatch.g[i]; pbMean += pPatch.b[i]; pLumMean += pPatch.gray[i];
    brMean += bPatch.r[i]; bgMean += bPatch.g[i]; bbMean += bPatch.b[i]; bLumMean += bPatch.gray[i];
    cnt++;
  }
  if (cnt < 20) return 0;

  prMean /= cnt; pgMean /= cnt; pbMean /= cnt; pLumMean /= cnt;
  brMean /= cnt; bgMean /= cnt; bbMean /= cnt; bLumMean /= cnt;

  // Global brightness offset compensation for chromaScore
  const lumShift = pLumMean - bLumMean;

  let rrDot = 0, ggDot = 0, bbDot = 0;
  let prVar = 0, pgVar = 0, pbVar = 0;
  let brVar = 0, bgVar = 0, bbVar = 0;
  let colorDistSum = 0;
  let gDot = 0, gP = 0, gB = 0;

  for (let i = 0; i < n; i++) {
    if (!mask[i]) continue;
    const dpr = pPatch.r[i] - prMean;
    const dpg = pPatch.g[i] - pgMean;
    const dpb = pPatch.b[i] - pbMean;
    const dbr = bPatch.r[i] - brMean;
    const dbg = bPatch.g[i] - bgMean;
    const dbb = bPatch.b[i] - bbMean;

    rrDot += dpr * dbr; prVar += dpr * dpr; brVar += dbr * dbr;
    ggDot += dpg * dbg; pgVar += dpg * dpg; bgVar += dbg * dbg;
    bbDot += dpb * dbb; pbVar += dpb * dpb; bbVar += dbb * dbb;

    colorDistSum += Math.hypot(
      pPatch.r[i] - lumShift - bPatch.r[i],
      pPatch.g[i] - lumShift - bPatch.g[i],
      pPatch.b[i] - lumShift - bPatch.b[i]
    );

    // Ignore 1px outer ring for Sobel gradient comparison
    const x = i % s;
    const y = (i - x) / s;
    if (x > 0 && x < s - 1 && y > 0 && y < s - 1) {
      const pgx = pGrad.gx[i], pgy = pGrad.gy[i];
      const bgx = bGrad.gx[i], bgy = bGrad.gy[i];
      gDot += pgx * bgx + pgy * bgy;
      gP += pgx * pgx + pgy * pgy;
      gB += bgx * bgx + bgy * bgy;
    }
  }

  const znccR = prVar > 25 && brVar > 25 ? rrDot / Math.sqrt(prVar * brVar) : 0;
  const znccG = pgVar > 25 && bgVar > 25 ? ggDot / Math.sqrt(pgVar * bgVar) : 0;
  const znccB = pbVar > 25 && bbVar > 25 ? bbDot / Math.sqrt(pbVar * bbVar) : 0;
  const znccColor = clamp(((znccR + znccG + znccB) / 3 + 1) * 0.5, 0, 1);

  const gradScore = gP > 500 && gB > 500 ? clamp((gDot / Math.sqrt(gP * gB) + 1) * 0.5, 0, 1) : 0.5;
  const chromaScore = Math.exp(-(colorDistSum / cnt) / 55);

  return 0.42 * znccColor + 0.30 * gradScore + 0.28 * chromaScore;
}

function shapeMatchesSlot(rotSides, r, c, rows, cols) {
  const topNeedFlat = r === 0;
  const rightNeedFlat = c === cols - 1;
  const botNeedFlat = r === rows - 1;
  const leftNeedFlat = c === 0;
  return (
    (rotSides[0] === 'F') === topNeedFlat &&
    (rotSides[1] === 'F') === rightNeedFlat &&
    (rotSides[2] === 'F') === botNeedFlat &&
    (rotSides[3] === 'F') === leftNeedFlat
  );
}

/**
 * Finds the top 3 matching grid locations and required clockwise rotation on boxImg
 * for a single segmented piece from trayImg.
 */
export function matchPieceToBox(trayImg, boxImg, piece, options = {}) {
  const cols = Math.max(2, Math.round(options.cols || 4));
  const rows = Math.max(2, Math.round(options.rows || 4));
  const useShape = options.useShapeConstraints !== false;
  const cropPct = clamp(options.cropMarginPct || 0, 0, 20) / 100;
  const patchSize = 20;

  const usableX = boxImg.width * cropPct;
  const usableY = boxImg.height * cropPct;
  const usableW = boxImg.width * (1 - 2 * cropPct);
  const usableH = boxImg.height * (1 - 2 * cropPct);
  const cellW = usableW / cols;
  const cellH = usableH / rows;

  const basePatch = extractStraightenedPiece(trayImg, piece, patchSize, 0.06);

  // Measure patch variance for honesty warning on sky/solid pieces
  let pMean = 0, pCnt = 0;
  for (let i = 0; i < basePatch.gray.length; i++) {
    if (basePatch.mask[i]) { pMean += basePatch.gray[i]; pCnt++; }
  }
  pMean /= Math.max(1, pCnt);
  let pVar = 0;
  for (let i = 0; i < basePatch.gray.length; i++) {
    if (basePatch.mask[i]) {
      const d = basePatch.gray[i] - pMean;
      pVar += d * d;
    }
  }
  const patchStd = Math.sqrt(pVar / Math.max(1, pCnt));

  // Precompute rotated piece patches & Sobel gradients
  const rotPatches = [];
  const rotGrads = [];
  const rotSidesList = [];
  for (let rotIdx = 0; rotIdx < 4; rotIdx++) {
    const rp = rotatePatchCW(basePatch, rotIdx);
    rotPatches.push(rp);
    rotGrads.push(sobelGradients(rp.gray, patchSize, patchSize));
    rotSidesList.push(rotateSidesCW(piece.sides || ['?', '?', '?', '?'], rotIdx));
  }

  // Precompute box cell patches
  const cellPatches = new Array(rows * cols);
  const cellGrads = new Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const bp = sampleBoxPatch(boxImg, usableX + c * cellW, usableY + r * cellH, cellW, cellH, patchSize);
      cellPatches[idx] = bp;
      cellGrads[idx] = sobelGradients(bp.gray, patchSize, patchSize);
    }
  }

  const heatmap = new Float32Array(rows * cols);
  const allCandidates = [];

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      let cellBest = 0;
      let bestRotIdx = 0;
      let bestValid = false;

      for (let rotIdx = 0; rotIdx < 4; rotIdx++) {
        const valid = !useShape || shapeMatchesSlot(rotSidesList[rotIdx], r, c, rows, cols);
        let score = computePatchScore(rotPatches[rotIdx], rotGrads[rotIdx], cellPatches[idx], cellGrads[idx]);
        if (!valid) score -= 0.45;
        if (score > cellBest || rotIdx === 0) {
          cellBest = score;
          bestRotIdx = rotIdx;
          bestValid = valid;
        }
      }

      heatmap[idx] = clamp(cellBest, 0, 1);
      const rotDeg = bestRotIdx * 90;
      // Total clockwise turn needed on the physical piece from its tray orientation
      const totalRotationNeededDeg = ((rotDeg - piece.canonicalAngle) % 360 + 360) % 360;
      allCandidates.push({
        row: r,
        col: c,
        rotIdx: bestRotIdx,
        rotDeg,
        totalRotationNeededDeg: Math.round(totalRotationNeededDeg),
        x: usableX + c * cellW,
        y: usableY + r * cellH,
        w: cellW,
        h: cellH,
        score: cellBest,
        shapeValid: bestValid,
      });
    }
  }

  allCandidates.sort((a, b) => b.score - a.score);

  // Subtle sub-cell refinement (±3px) on top 5 candidates
  const refineCount = Math.min(5, allCandidates.length);
  for (let i = 0; i < refineCount; i++) {
    const cand = allCandidates[i];
    const penalty = cand.shapeValid ? 0 : 0.45;
    for (let dy = -3; dy <= 3; dy += 3) {
      for (let dx = -3; dx <= 3; dx += 3) {
        if (dx === 0 && dy === 0) continue;
        const bp = sampleBoxPatch(boxImg, cand.x + dx, cand.y + dy, cellW, cellH, patchSize);
        const bg = sobelGradients(bp.gray, patchSize, patchSize);
        const s = computePatchScore(rotPatches[cand.rotIdx], rotGrads[cand.rotIdx], bp, bg) - penalty;
        if (s > cand.score) cand.score = s;
      }
    }
  }
  allCandidates.sort((a, b) => b.score - a.score);

  // Convert top scores to calibrated relative confidence %
  const top3 = allCandidates.slice(0, 3);
  const maxS = top3.length ? top3[0].score : 0;
  let expSum = 0;
  const exps = top3.map((c) => {
    const e = Math.exp(10 * (c.score - maxS));
    expSum += e;
    return e;
  });

  const candidates = top3.map((c, idx) => ({
    ...c,
    score: Number(clamp(c.score, 0, 1).toFixed(4)),
    confidencePct: Math.round(clamp((exps[idx] / Math.max(1e-6, expSum)) * 100 * clamp(c.score + 0.15, 0.25, 1), 1, 99)),
  }));

  const margin = candidates.length >= 2 ? candidates[0].score - candidates[1].score : candidates[0]?.score || 0;
  let distinctiveness = 'high';
  if (patchStd < 9 || margin < 0.04) distinctiveness = 'low';
  else if (patchStd < 16 || margin < 0.09) distinctiveness = 'medium';

  return {
    pieceId: piece.id,
    candidates,
    heatmap,
    distinctiveness,
    patchStd: Number(patchStd.toFixed(1)),
    margin: Number(margin.toFixed(3)),
    allCandidates,
  };
}

/**
 * Matches all pieces in the tray against the box and runs greedy global 1-to-1 assignment
 * (highest-score pieces claim their slot first) while retaining each piece's top-3 candidates.
 */
export function matchAllPieces(trayImg, boxImg, pieces, options = {}) {
  const results = pieces.map((piece) => ({
    piece,
    ...matchPieceToBox(trayImg, boxImg, piece, options),
  }));

  // Global greedy unique-slot assignment
  const uniqueAssign = options.uniqueAssignment !== false;
  const assignedMap = new Map();
  if (uniqueAssign) {
    const usedSlots = new Set();
    const pairPool = [];
    for (const res of results) {
      for (const cand of res.allCandidates) {
        pairPool.push({
          pieceId: res.pieceId,
          cand,
        });
      }
    }
    pairPool.sort((a, b) => b.cand.score - a.cand.score);
    for (const item of pairPool) {
      if (assignedMap.has(item.pieceId)) continue;
      const slotKey = `${item.cand.row},${item.cand.col}`;
      if (usedSlots.has(slotKey)) continue;
      usedSlots.add(slotKey);
      assignedMap.set(item.pieceId, item.cand);
      if (assignedMap.size === results.length) break;
    }
  }

  return results.map((res) => {
    const assigned = assignedMap.get(res.pieceId) || res.candidates[0] || null;
    // Ensure assigned candidate is placed at rank #1 if global assignment swapped a tie
    let ranked = res.candidates.slice();
    if (assigned && (ranked.length === 0 || ranked[0].row !== assigned.row || ranked[0].col !== assigned.col)) {
      const rest = ranked.filter((c) => !(c.row === assigned.row && c.col === assigned.col));
      ranked = [
        {
          ...assigned,
          score: Number(clamp(assigned.score, 0, 1).toFixed(4)),
          confidencePct: res.candidates[0]?.confidencePct || 50,
        },
        ...rest,
      ].slice(0, 3);
    }
    return {
      pieceId: res.pieceId,
      piece: res.piece,
      assigned: ranked[0] || null,
      candidates: ranked,
      heatmap: res.heatmap,
      distinctiveness: res.distinctiveness,
      patchStd: res.patchStd,
      margin: res.margin,
    };
  });
}

/**
 * Reverse Box Search: given a target (row, col) cell on boxImg, ranks the best
 * matching pieces across one or more saved tray photos (skipping placed/excluded pieces).
 */
export function findPiecesForBoxSlot(trayEntries, boxImg, targetRow, targetCol, options = {}) {
  const cols = Math.max(2, Math.round(options.cols || 4));
  const rows = Math.max(2, Math.round(options.rows || 4));
  const useShape = options.useShapeConstraints !== false;
  const cropPct = clamp(options.cropMarginPct || 0, 0, 20) / 100;
  const limit = Math.max(1, Math.round(options.limit || 8));
  const patchSize = 20;

  const r = clamp(Math.round(targetRow), 0, rows - 1);
  const c = clamp(Math.round(targetCol), 0, cols - 1);

  const usableX = boxImg.width * cropPct;
  const usableY = boxImg.height * cropPct;
  const usableW = boxImg.width * (1 - 2 * cropPct);
  const usableH = boxImg.height * (1 - 2 * cropPct);
  const cellW = usableW / cols;
  const cellH = usableH / rows;
  const cellRect = {
    x: usableX + c * cellW,
    y: usableY + r * cellH,
    w: cellW,
    h: cellH,
  };

  const bp = sampleBoxPatch(boxImg, cellRect.x, cellRect.y, cellRect.w, cellRect.h, patchSize);
  const bg = sobelGradients(bp.gray, patchSize, patchSize);
  const candidates = [];

  for (const entry of trayEntries || []) {
    if (!entry || !entry.trayImg || !Array.isArray(entry.pieces)) continue;
    for (const piece of entry.pieces) {
      const basePatch = extractStraightenedPiece(entry.trayImg, piece, patchSize, 0.06);
      let bestScore = -Infinity;
      let bestRotIdx = 0;
      let bestValid = false;

      for (let rotIdx = 0; rotIdx < 4; rotIdx++) {
        const rp = rotatePatchCW(basePatch, rotIdx);
        const rg = sobelGradients(rp.gray, patchSize, patchSize);
        const rotSides = rotateSidesCW(piece.sides || ['?', '?', '?', '?'], rotIdx);
        const valid = !useShape || shapeMatchesSlot(rotSides, r, c, rows, cols);
        let score = computePatchScore(rp, rg, bp, bg);
        if (!valid) score -= 0.45;
        if (score > bestScore) {
          bestScore = score;
          bestRotIdx = rotIdx;
          bestValid = valid;
        }
      }

      const rotDeg = bestRotIdx * 90;
      const totalRotationNeededDeg = ((rotDeg - piece.canonicalAngle) % 360 + 360) % 360;
      candidates.push({
        trayId: entry.trayId,
        trayName: entry.trayName || 'Tray',
        trayImg: entry.trayImg,
        pieceId: piece.id,
        piece,
        rotIdx: bestRotIdx,
        rotDeg,
        totalRotationNeededDeg: Math.round(totalRotationNeededDeg),
        score: bestScore,
        shapeValid: bestValid,
      });
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  const top = candidates.slice(0, limit);
  const maxS = top.length ? top[0].score : 0;
  let expSum = 0;
  const exps = top.map((item) => {
    const e = Math.exp(10 * (item.score - maxS));
    expSum += e;
    return e;
  });

  const results = top.map((item, idx) => ({
    ...item,
    score: Number(clamp(item.score, 0, 1).toFixed(4)),
    confidencePct: Math.round(clamp((exps[idx] / Math.max(1e-6, expSum)) * 100 * clamp(item.score + 0.15, 0.25, 1), 1, 99)),
  }));

  return { row: r, col: c, cellRect, results };
}
