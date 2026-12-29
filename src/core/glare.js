/**
 * Multi-angle glare removal inspired by Google PhotoScan soft-minimum fusion.
 * Supports 2, 3, or 4 shots at nominal rotations (0°, 90°, 180°, 270°) with
 * glare-masked gradient alignment and robust median exposure normalization.
 */
import {
  clamp,
  createBuffer,
  cloneBuffer,
  medianOf,
  resizeBilinear,
  rgbToHsv,
  rotate90,
  sampleBilinear,
  sobelGradients,
  toGrayscale,
} from './imgutils.js';

function computeGlareMask(img, lumThresh = 232, satThresh = 0.22) {
  const { width: w, height: h, data } = img;
  const valid = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const { s } = rgbToHsv(r, g, b);
    valid[i] = lum < lumThresh || s > satThresh ? 1 : 0;
  }
  return valid;
}

function measureGlarePct(img, lumThresh = 228, satThresh = 0.22) {
  const { width: w, height: h, data } = img;
  let glare = 0;
  const total = w * h;
  for (let i = 0, p = 0; i < total; i++, p += 4) {
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const { s } = rgbToHsv(r, g, b);
    if (lum > lumThresh && s < satThresh) glare++;
  }
  return total > 0 ? (glare / total) * 100 : 0;
}

/**
 * Evaluates masked normalized cross-correlation (NCC) between refMag and shotMag
 * when shot is transformed by (dx, dy, dThetaRad) relative to ref around image center.
 * Maps ref(x, y) -> shot(xs, ys).
 */
function maskedGradientNCC(refMag, refValid, shotMag, shotValid, w, h, dx, dy, thetaRad, step = 1) {
  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  const cosT = Math.cos(thetaRad);
  const sinT = Math.sin(thetaRad);

  let dot = 0;
  let nRef = 0;
  let nShot = 0;
  let count = 0;

  for (let y = 2; y < h - 2; y += step) {
    const ry = y - cy;
    const rRow = y * w;
    for (let x = 2; x < w - 2; x += step) {
      const ri = rRow + x;
      if (!refValid[ri]) continue;

      const rx = x - cx;
      // ref(x, y) corresponds to shot(sx, sy) after moving shot by (dx, dy, theta)
      const sx = Math.round(cx + (rx - dx) * cosT + (ry - dy) * sinT);
      const sy = Math.round(cy - (rx - dx) * sinT + (ry - dy) * cosT);
      if (sx < 1 || sx >= w - 1 || sy < 1 || sy >= h - 1) continue;
      const si = sy * w + sx;
      if (!shotValid[si]) continue;

      const a = refMag[ri];
      const b = shotMag[si];
      dot += a * b;
      nRef += a * a;
      nShot += b * b;
      count++;
    }
  }

  if (count < 40 || nRef < 1e-4 || nShot < 1e-4) return -1;
  return dot / Math.sqrt(nRef * nShot);
}

/**
 * Inverse-resamples srcImg using transform (dx, dy, thetaDeg) so output aligns with refImg.
 * Matches the convention: output(x, y) reads from srcImg rotated by +thetaDeg and shifted by (dx, dy).
 */
function warpRigid(srcImg, dx, dy, thetaDeg) {
  const { width: w, height: h } = srcImg;
  const out = createBuffer(w, h);
  const od = out.data;
  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  const rad = (thetaDeg * Math.PI) / 180;
  const cosT = Math.cos(rad);
  const sinT = Math.sin(rad);
  const rgba = new Float32Array(4);

  for (let y = 0; y < h; y++) {
    const ry = y - cy - dy;
    for (let x = 0; x < w; x++) {
      const rx = x - cx - dx;
      const sx = cx + rx * cosT + ry * sinT;
      const sy = cy - rx * sinT + ry * cosT;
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
 * Registers shotImg onto refImg given nominal clockwise rotation (0, 90, 180, 270).
 * Uses coarse-to-fine masked Sobel-gradient NCC so specular glare hotspots do not derail alignment.
 */
export function registerShot(refImg, shotImg, nominalDeg = 0, options = {}) {
  const unrotDeg = ((360 - nominalDeg) % 360 + 360) % 360;
  let unrotated = rotate90(shotImg, unrotDeg);
  if (unrotated.width !== refImg.width || unrotated.height !== refImg.height) {
    unrotated = resizeBilinear(unrotated, refImg.width, refImg.height);
  }

  if (options.autoAlign === false) {
    return { aligned: unrotated, dx: 0, dy: 0, dThetaDeg: 0, score: 1 };
  }

  // Stage 1: Coarse proxy (max dim 160px)
  const maxDim1 = 160;
  const scale1 = Math.min(1, maxDim1 / Math.max(refImg.width, refImg.height));
  const pw1 = Math.max(24, Math.round(refImg.width * scale1));
  const ph1 = Math.max(24, Math.round(refImg.height * scale1));
  const refP1 = resizeBilinear(refImg, pw1, ph1);
  const shotP1 = resizeBilinear(unrotated, pw1, ph1);

  const refMag1 = sobelGradients(toGrayscale(refP1), pw1, ph1).mag;
  const shotMag1 = sobelGradients(toGrayscale(shotP1), pw1, ph1).mag;
  const refVal1 = computeGlareMask(refP1);
  const shotVal1 = computeGlareMask(shotP1);

  let bestScore = -2;
  let bestDx = 0;
  let bestDy = 0;
  let bestTheta = 0;

  for (let dy = -16; dy <= 16; dy += 2) {
    for (let dx = -16; dx <= 16; dx += 2) {
      const s = maskedGradientNCC(refMag1, refVal1, shotMag1, shotVal1, pw1, ph1, dx, dy, 0, 2);
      if (s > bestScore) {
        bestScore = s;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  // Fine rotation + translation on proxy 1
  const cDx = bestDx;
  const cDy = bestDy;
  for (let deg = -3.0; deg <= 3.001; deg += 0.5) {
    const rad = (deg * Math.PI) / 180;
    for (let dy = cDy - 3; dy <= cDy + 3; dy += 1) {
      for (let dx = cDx - 3; dx <= cDx + 3; dx += 1) {
        const s = maskedGradientNCC(refMag1, refVal1, shotMag1, shotVal1, pw1, ph1, dx, dy, rad, 1);
        if (s > bestScore) {
          bestScore = s;
          bestDx = dx;
          bestDy = dy;
          bestTheta = deg;
        }
      }
    }
  }

  // Stage 2: Sub-pixel refinement on higher-resolution proxy (max dim 320px)
  const invScale1 = refImg.width / pw1;
  let fullDx = bestDx * invScale1;
  let fullDy = bestDy * invScale1;

  if (Math.max(refImg.width, refImg.height) > maxDim1 + 20) {
    const maxDim2 = 320;
    const scale2 = Math.min(1, maxDim2 / Math.max(refImg.width, refImg.height));
    const pw2 = Math.max(32, Math.round(refImg.width * scale2));
    const ph2 = Math.max(32, Math.round(refImg.height * scale2));
    const refP2 = resizeBilinear(refImg, pw2, ph2);
    const shotP2 = resizeBilinear(unrotated, pw2, ph2);
    const refMag2 = sobelGradients(toGrayscale(refP2), pw2, ph2).mag;
    const shotMag2 = sobelGradients(toGrayscale(shotP2), pw2, ph2).mag;
    const refVal2 = computeGlareMask(refP2);
    const shotVal2 = computeGlareMask(shotP2);

    const estDx2 = fullDx * scale2;
    const estDy2 = fullDy * scale2;
    const estT = bestTheta;
    let best2 = -2;
    let bDx2 = estDx2;
    let bDy2 = estDy2;
    let bT2 = estT;

    for (let deg = estT - 0.6; deg <= estT + 0.601; deg += 0.2) {
      const rad = (deg * Math.PI) / 180;
      for (let dy = estDy2 - 2; dy <= estDy2 + 2.001; dy += 1) {
        for (let dx = estDx2 - 2; dx <= estDx2 + 2.001; dx += 1) {
          const s = maskedGradientNCC(refMag2, refVal2, shotMag2, shotVal2, pw2, ph2, dx, dy, rad, 2);
          if (s > best2) {
            best2 = s;
            bDx2 = dx;
            bDy2 = dy;
            bT2 = deg;
          }
        }
      }
    }

    if (best2 > 0) {
      bestScore = best2;
      fullDx = bDx2 / scale2;
      fullDy = bDy2 / scale2;
      bestTheta = bT2;
    }
  }

  const aligned = warpRigid(unrotated, fullDx, fullDy, bestTheta);
  return {
    aligned,
    dx: Number(fullDx.toFixed(2)),
    dy: Number(fullDy.toFixed(2)),
    dThetaDeg: Number(bestTheta.toFixed(2)),
    score: Number(clamp(bestScore, 0, 1).toFixed(4)),
  };
}

/**
 * Normalizes per-channel exposure of alignedImg to match refImg across overlapping
 * valid non-glare midtone pixels (lum 30..215). Prevents seam lines during fusion.
 */
export function normalizeExposure(refImg, alignedImg) {
  const { width: w, height: h } = refImg;
  const rd = refImg.data;
  const ad = alignedImg.data;
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / 4000)));
  const gainsR = [];
  const gainsG = [];
  const gainsB = [];

  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      const p = (y * w + x) * 4;
      const rr = rd[p], rg = rd[p + 1], rb = rd[p + 2];
      const ar = ad[p], ag = ad[p + 1], ab = ad[p + 2];
      const rLum = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
      const aLum = 0.2126 * ar + 0.7152 * ag + 0.0722 * ab;
      if (rLum < 30 || rLum > 215 || aLum < 30 || aLum > 215) continue;
      if (ar > 15 && rr > 15) gainsR.push(rr / ar);
      if (ag > 15 && rg > 15) gainsG.push(rg / ag);
      if (ab > 15 && rb > 15) gainsB.push(rb / ab);
    }
  }

  const gR = gainsR.length >= 20 ? clamp(medianOf(gainsR), 0.75, 1.35) : 1;
  const gG = gainsG.length >= 20 ? clamp(medianOf(gainsG), 0.75, 1.35) : 1;
  const gB = gainsB.length >= 20 ? clamp(medianOf(gainsB), 0.75, 1.35) : 1;

  const out = createBuffer(w, h);
  const od = out.data;
  for (let p = 0; p < od.length; p += 4) {
    od[p] = clamp(Math.round(ad[p] * gR), 0, 255);
    od[p + 1] = clamp(Math.round(ad[p + 1] * gG), 0, 255);
    od[p + 2] = clamp(Math.round(ad[p + 2] * gB), 0, 255);
    od[p + 3] = 255;
  }
  return { normalized: out, gains: { r: gR, g: gG, b: gB } };
}

/**
 * Merges 2, 3, or 4 shots into a glare-free image.
 * @param {Array<{image: object, nominalDeg: number}>} shots
 * @param {object} options { mode: 'softmin'|'min'|'trimmed'|'glaremap', autoAlign: true, beta: 8, specularWeight: 0.65 }
 */
export function mergeGlareFree(shots, options = {}) {
  if (!shots || shots.length === 0) {
    throw new Error('mergeGlareFree requires at least 1 shot');
  }
  const mode = options.mode || 'softmin';
  const autoAlign = options.autoAlign !== false;
  const beta = typeof options.beta === 'number' ? options.beta : 8;
  const gamma = typeof options.specularWeight === 'number' ? options.specularWeight : 0.65;

  const refShot = shots[0];
  const refImg = rotate90(refShot.image, ((360 - (refShot.nominalDeg || 0)) % 360 + 360) % 360);
  const w = refImg.width;
  const h = refImg.height;
  const nPixels = w * h;

  const alignedFrames = [refImg];
  const alignments = [{ dx: 0, dy: 0, dThetaDeg: 0, score: 1, nominalDeg: refShot.nominalDeg || 0 }];

  for (let i = 1; i < shots.length; i++) {
    const sh = shots[i];
    const reg = registerShot(refImg, sh.image, sh.nominalDeg || 0, { autoAlign });
    const norm = normalizeExposure(refImg, reg.aligned);
    alignedFrames.push(norm.normalized);
    alignments.push({
      dx: reg.dx,
      dy: reg.dy,
      dThetaDeg: reg.dThetaDeg,
      score: reg.score,
      nominalDeg: sh.nominalDeg || 0,
      gains: norm.gains,
    });
  }

  const N = alignedFrames.length;
  const merged = createBuffer(w, h);
  const glareMap = createBuffer(w, h);
  const md = merged.data;
  const gd = glareMap.data;

  // Scratch arrays for per-pixel fusion
  const lums = new Float32Array(N);
  const penalties = new Float32Array(N);
  const weights = new Float32Array(N);
  const indices = new Uint8Array(N);

  // View-dependent glare tracking (no ground truth needed: L > minL + 0.14 across angles)
  let inputExcessGlareSum = 0;
  let outputExcessGlareCount = 0;
  const excessThresh = 0.14;

  for (let i = 0, p = 0; i < nPixels; i++, p += 4) {
    let minL = 2;
    let maxL = -1;
    let minPenalty = Infinity;
    let minIdx = 0;

    for (let k = 0; k < N; k++) {
      const fd = alignedFrames[k].data;
      const r = fd[p];
      const g = fd[p + 1];
      const b = fd[p + 2];
      const L = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const spec = Math.max(0, L - 0.72) * (1 - sat);
      const pen = L + gamma * spec;

      lums[k] = L;
      penalties[k] = pen;
      indices[k] = k;

      if (L < minL) minL = L;
      if (L > maxL) maxL = L;
      if (pen < minPenalty) {
        minPenalty = pen;
        minIdx = k;
      }
    }

    let outR = 0, outG = 0, outB = 0;
    if (mode === 'min') {
      const fd = alignedFrames[minIdx].data;
      outR = fd[p];
      outG = fd[p + 1];
      outB = fd[p + 2];
    } else if (mode === 'trimmed') {
      // Insertion sort indices by ascending penalty
      for (let a = 1; a < N; a++) {
        const key = indices[a];
        const keyVal = penalties[key];
        let b = a - 1;
        while (b >= 0 && penalties[indices[b]] > keyVal) {
          indices[b + 1] = indices[b];
          b--;
        }
        indices[b + 1] = key;
      }
      const keep = N >= 3 ? (penalties[indices[N - 1]] - penalties[indices[0]] > 0.25 ? Math.max(1, N - 2) : N - 1) : 1;
      for (let j = 0; j < keep; j++) {
        const fd = alignedFrames[indices[j]].data;
        outR += fd[p];
        outG += fd[p + 1];
        outB += fd[p + 2];
      }
      outR /= keep;
      outG /= keep;
      outB /= keep;
    } else {
      // Soft-min Boltzmann fusion (PhotoScan-inspired): smooth transitions, no seams
      let wSum = 0;
      for (let k = 0; k < N; k++) {
        const wk = Math.exp(-beta * (penalties[k] - minPenalty));
        weights[k] = wk;
        wSum += wk;
      }
      for (let k = 0; k < N; k++) {
        const wn = weights[k] / wSum;
        const fd = alignedFrames[k].data;
        outR += fd[p] * wn;
        outG += fd[p + 1] * wn;
        outB += fd[p + 2] * wn;
      }
    }

    const mr = clamp(Math.round(outR), 0, 255);
    const mg = clamp(Math.round(outG), 0, 255);
    const mb = clamp(Math.round(outB), 0, 255);
    md[p] = mr;
    md[p + 1] = mg;
    md[p + 2] = mb;
    md[p + 3] = 255;

    for (let k = 0; k < N; k++) {
      if (lums[k] - minL > excessThresh) inputExcessGlareSum++;
    }
    const mergedL = (0.2126 * mr + 0.7152 * mg + 0.0722 * mb) / 255;
    if (mergedL - minL > excessThresh) outputExcessGlareCount++;

    // Diagnostic glare spread heatmap: max(L) - min(L)
    const spread = clamp((maxL - minL) * 2.2, 0, 1);
    const dimR = mr * 0.42;
    const dimG = mg * 0.42;
    const dimB = mb * 0.42;
    if (spread < 0.12) {
      gd[p] = Math.round(dimR);
      gd[p + 1] = Math.round(dimG);
      gd[p + 2] = Math.round(dimB);
    } else {
      // Heat ramp: amber -> coral -> white-hot
      const hr = 255;
      const hg = spread < 0.6 ? Math.round(210 - (spread - 0.12) * 320) : Math.round(56 + (spread - 0.6) * 250);
      const hb = spread < 0.6 ? Math.round(35) : Math.round(35 + (spread - 0.6) * 350);
      gd[p] = clamp(Math.round(dimR * (1 - spread) + hr * spread), 0, 255);
      gd[p + 1] = clamp(Math.round(dimG * (1 - spread) + hg * spread), 0, 255);
      gd[p + 2] = clamp(Math.round(dimB * (1 - spread) + hb * spread), 0, 255);
    }
    gd[p + 3] = 255;
  }

  // Compute view-dependent glare statistics
  const avgInputExcessPct = (inputExcessGlareSum / Math.max(1, N * nPixels)) * 100;
  const outputExcessPct = (outputExcessGlareCount / Math.max(1, nPixels)) * 100;
  let avgInputGlare = 0;
  for (let k = 0; k < N; k++) avgInputGlare += measureGlarePct(alignedFrames[k]);
  avgInputGlare /= N;
  const outputGlare = measureGlarePct(merged);
  const meanGlareReduction = avgInputExcessPct > 0.05
    ? clamp(((avgInputExcessPct - outputExcessPct) / avgInputExcessPct) * 100, 0, 100)
    : (avgInputGlare > 0.01 ? clamp(((avgInputGlare - outputGlare) / avgInputGlare) * 100, 0, 100) : 0);

  let avgScore = 0;
  if (N > 1) {
    for (let k = 1; k < N; k++) avgScore += alignments[k].score;
    avgScore /= N - 1;
  } else {
    avgScore = 1;
  }

  return {
    merged: mode === 'glaremap' ? cloneBuffer(glareMap) : merged,
    glareFree: merged,
    glareMap,
    alignedFrames,
    alignments,
    stats: {
      inputGlarePct: Number(avgInputExcessPct.toFixed(2)),
      outputGlarePct: Number(outputExcessPct.toFixed(2)),
      inputBrightPct: Number(avgInputGlare.toFixed(2)),
      outputBrightPct: Number(outputGlare.toFixed(2)),
      glarePixelsDetectedPct: Number(avgInputExcessPct.toFixed(2)),
      meanGlareReduction: Number(meanGlareReduction.toFixed(1)),
      avgAlignmentScore: Number(avgScore.toFixed(3)),
    },
  };
}
