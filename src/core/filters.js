/**
 * 8 real-time CV inspection filters for puzzle solving:
 * original, canny, sobel, clahe, hueIsolate, glareDetect, adaptiveMask, sharpen.
 */
import {
  clamp,
  cloneBuffer,
  createBuffer,
  gaussianBlurGray,
  gaussianBlurRGBA,
  hsvToRgb,
  rgbToHsv,
  sobelGradients,
  toGrayscale,
} from './imgutils.js';

function applyOriginal(img, params = {}) {
  const gamma = typeof params.gamma === 'number' ? params.gamma : 1.0;
  if (Math.abs(gamma - 1.0) < 0.02) return cloneBuffer(img);
  const out = createBuffer(img.width, img.height);
  const lut = new Uint8ClampedArray(256);
  const inv = 1 / Math.max(0.2, gamma);
  for (let i = 0; i < 256; i++) lut[i] = clamp(Math.round(Math.pow(i / 255, inv) * 255), 0, 255);
  const sd = img.data;
  const od = out.data;
  for (let p = 0; p < sd.length; p += 4) {
    od[p] = lut[sd[p]];
    od[p + 1] = lut[sd[p + 1]];
    od[p + 2] = lut[sd[p + 2]];
    od[p + 3] = 255;
  }
  return out;
}

function applyCanny(img, params = {}) {
  const low = typeof params.low === 'number' ? params.low : 28;
  const high = typeof params.high === 'number' ? params.high : 78;
  const overlay = Boolean(params.overlay);
  const { width: w, height: h, data: sd } = img;
  const gray = gaussianBlurGray(toGrayscale(img), w, h, 2);
  const { mag, angle } = sobelGradients(gray, w, h);

  // Non-maximum suppression (4 directions)
  const nms = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const m = mag[idx];
      if (m < low) continue;
      let deg = (angle[idx] * 180) / Math.PI;
      if (deg < 0) deg += 180;
      let m1 = 0, m2 = 0;
      if (deg < 22.5 || deg >= 157.5) {
        m1 = mag[idx - 1];
        m2 = mag[idx + 1];
      } else if (deg < 67.5) {
        m1 = mag[(y - 1) * w + x + 1];
        m2 = mag[(y + 1) * w + x - 1];
      } else if (deg < 112.5) {
        m1 = mag[(y - 1) * w + x];
        m2 = mag[(y + 1) * w + x];
      } else {
        m1 = mag[(y - 1) * w + x - 1];
        m2 = mag[(y + 1) * w + x + 1];
      }
      if (m >= m1 && m >= m2) nms[idx] = m;
    }
  }

  // Double-threshold hysteresis via BFS queue
  const edge = new Uint8Array(w * h);
  const queue = [];
  for (let i = 0; i < nms.length; i++) {
    if (nms[i] >= high) {
      edge[i] = 2;
      queue.push(i);
    } else if (nms[i] >= low) {
      edge[i] = 1;
    }
  }
  let head = 0;
  while (head < queue.length) {
    const idx = queue[head++];
    const x = idx % w;
    const y = (idx - x) / w;
    for (let dy = -1; dy <= 1; dy++) {
      const ny = y + dy;
      if (ny < 0 || ny >= h) continue;
      for (let dx = -1; dx <= 1; dx++) {
        if (dx === 0 && dy === 0) continue;
        const nx = x + dx;
        if (nx < 0 || nx >= w) continue;
        const ni = ny * w + nx;
        if (edge[ni] === 1) {
          edge[ni] = 2;
          queue.push(ni);
        }
      }
    }
  }

  const out = createBuffer(w, h);
  const od = out.data;
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    if (edge[i] === 2) {
      if (overlay) {
        od[p] = 56;
        od[p + 1] = 232;
        od[p + 2] = 216;
      } else {
        od[p] = 245;
        od[p + 1] = 250;
        od[p + 2] = 252;
      }
    } else if (overlay) {
      od[p] = Math.round(sd[p] * 0.34);
      od[p + 1] = Math.round(sd[p + 1] * 0.34);
      od[p + 2] = Math.round(sd[p + 2] * 0.34);
    } else {
      od[p] = 14;
      od[p + 1] = 18;
      od[p + 2] = 22;
    }
    od[p + 3] = 255;
  }
  return out;
}

function applySobel(img, params = {}) {
  const colorByAngle = params.colorByAngle !== false;
  const gain = typeof params.gain === 'number' ? params.gain : 1.4;
  const { width: w, height: h } = img;
  const gray = gaussianBlurGray(toGrayscale(img), w, h, 1);
  const { mag, angle } = sobelGradients(gray, w, h);

  const out = createBuffer(w, h);
  const od = out.data;
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    const v = clamp((mag[i] / 240) * gain, 0, 1);
    if (colorByAngle) {
      const hue = (((angle[i] * 180) / Math.PI) * 2 + 360) % 360;
      const [r, g, b] = hsvToRgb(hue, 0.88, v);
      od[p] = r;
      od[p + 1] = g;
      od[p + 2] = b;
    } else {
      const gv = Math.round(v * 255);
      od[p] = gv;
      od[p + 1] = gv;
      od[p + 2] = gv;
    }
    od[p + 3] = 255;
  }
  return out;
}

/**
 * Tile-based CLAHE (8x8 tiles) with bilinear CDF interpolation, applied to luminance
 * while preserving RGB chromaticity ratios.
 */
function applyCLAHE(img, params = {}) {
  const clipLimit = typeof params.clipLimit === 'number' ? params.clipLimit : 2.5;
  const tilesX = 8;
  const tilesY = 8;
  const { width: w, height: h, data: sd } = img;
  const gray = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    gray[i] = clamp(Math.round(0.2126 * sd[p] + 0.7152 * sd[p + 1] + 0.0722 * sd[p + 2]), 0, 255);
  }

  const tileW = w / tilesX;
  const tileH = h / tilesY;
  const cdfs = new Array(tilesY);

  for (let ty = 0; ty < tilesY; ty++) {
    cdfs[ty] = new Array(tilesX);
    const y0 = Math.floor(ty * tileH);
    const y1 = Math.min(h, Math.ceil((ty + 1) * tileH));
    for (let tx = 0; tx < tilesX; tx++) {
      const x0 = Math.floor(tx * tileW);
      const x1 = Math.min(w, Math.ceil((tx + 1) * tileW));
      const hist = new Float32Array(256);
      let count = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * w;
        for (let x = x0; x < x1; x++) {
          hist[gray[row + x]]++;
          count++;
        }
      }
      if (count === 0) count = 1;
      const limit = Math.max(1, (clipLimit * count) / 256);
      let excess = 0;
      for (let b = 0; b < 256; b++) {
        if (hist[b] > limit) {
          excess += hist[b] - limit;
          hist[b] = limit;
        }
      }
      const add = excess / 256;
      const cdf = new Float32Array(256);
      let acc = 0;
      for (let b = 0; b < 256; b++) {
        acc += hist[b] + add;
        cdf[b] = (acc / count) * 255;
      }
      cdfs[ty][tx] = cdf;
    }
  }

  const out = createBuffer(w, h);
  const od = out.data;
  for (let y = 0; y < h; y++) {
    const gy = (y + 0.5) / tileH - 0.5;
    const ty0 = clamp(Math.floor(gy), 0, tilesY - 1);
    const ty1 = clamp(ty0 + 1, 0, tilesY - 1);
    const fy = clamp(gy - ty0, 0, 1);

    for (let x = 0; x < w; x++) {
      const gx = (x + 0.5) / tileW - 0.5;
      const tx0 = clamp(Math.floor(gx), 0, tilesX - 1);
      const tx1 = clamp(tx0 + 1, 0, tilesX - 1);
      const fx = clamp(gx - tx0, 0, 1);

      const i = y * w + x;
      const lum = gray[i];
      const v00 = cdfs[ty0][tx0][lum];
      const v10 = cdfs[ty0][tx1][lum];
      const v01 = cdfs[ty1][tx0][lum];
      const v11 = cdfs[ty1][tx1][lum];
      const top = v00 * (1 - fx) + v10 * fx;
      const bot = v01 * (1 - fx) + v11 * fx;
      const newLum = top * (1 - fy) + bot * fy;

      const p = i * 4;
      const r = sd[p], g = sd[p + 1], b = sd[p + 2];
      const ratio = lum > 1 ? clamp(newLum / lum, 0, 4.0) : 1;
      // Blend slightly towards neutral luminance lift for very dark pixels
      if (lum <= 1) {
        const nl = clamp(Math.round(newLum), 0, 255);
        od[p] = nl;
        od[p + 1] = nl;
        od[p + 2] = nl;
      } else {
        od[p] = clamp(Math.round(r * ratio), 0, 255);
        od[p + 1] = clamp(Math.round(g * ratio), 0, 255);
        od[p + 2] = clamp(Math.round(b * ratio), 0, 255);
      }
      od[p + 3] = 255;
    }
  }
  return out;
}

function applyHueIsolate(img, params = {}) {
  const targetHue = typeof params.targetHue === 'number' ? params.targetHue : 200;
  const hueWidth = typeof params.hueWidth === 'number' ? params.hueWidth : 28;
  const minSat = typeof params.minSat === 'number' ? params.minSat : 0.2;
  const { width: w, height: h, data: sd } = img;
  const out = createBuffer(w, h);
  const od = out.data;

  for (let p = 0; p < sd.length; p += 4) {
    const r = sd[p], g = sd[p + 1], b = sd[p + 2];
    const { h: hh, s } = rgbToHsv(r, g, b);
    let diff = Math.abs(hh - targetHue);
    if (diff > 180) diff = 360 - diff;

    if (s >= minSat && diff <= hueWidth) {
      od[p] = r;
      od[p + 1] = g;
      od[p + 2] = b;
    } else {
      const dim = Math.round((0.2126 * r + 0.7152 * g + 0.0722 * b) * 0.25);
      od[p] = dim;
      od[p + 1] = dim;
      od[p + 2] = dim;
    }
    od[p + 3] = 255;
  }
  return out;
}

function applyGlareDetect(img, params = {}) {
  const lumThresh = typeof params.lumThresh === 'number' ? params.lumThresh : 220;
  const satThresh = typeof params.satThresh === 'number' ? params.satThresh : 0.25;
  const { width: w, height: h, data: sd } = img;
  const out = createBuffer(w, h);
  const od = out.data;
  let glareCount = 0;

  for (let p = 0; p < sd.length; p += 4) {
    const r = sd[p], g = sd[p + 1], b = sd[p + 2];
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const { s } = rgbToHsv(r, g, b);
    if (lum > lumThresh && s < satThresh) {
      glareCount++;
      od[p] = 238;
      od[p + 1] = 64;
      od[p + 2] = 128;
    } else {
      od[p] = r;
      od[p + 1] = g;
      od[p + 2] = b;
    }
    od[p + 3] = 255;
  }
  out.meta = { glarePct: Number(((glareCount / Math.max(1, w * h)) * 100).toFixed(2)) };
  return out;
}

function applyAdaptiveMask(img, params = {}) {
  const blockSize = Math.max(7, Math.round(params.blockSize || 25) | 1);
  const cBias = typeof params.cBias === 'number' ? params.cBias : 8;
  const { width: w, height: h } = img;
  const gray = toGrayscale(img);

  // Integral image for O(1) box mean
  const stride = w + 1;
  const integ = new Float64Array((w + 1) * (h + 1));
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    const rPrev = y * stride;
    const rCurr = (y + 1) * stride;
    for (let x = 0; x < w; x++) {
      rowSum += gray[y * w + x];
      integ[rCurr + x + 1] = integ[rPrev + x + 1] + rowSum;
    }
  }

  // Otsu global fallback threshold
  const hist = new Uint32Array(256);
  for (let i = 0; i < gray.length; i++) hist[clamp(Math.round(gray[i]), 0, 255)]++;
  const total = w * h;
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];
  let sumB = 0, wB = 0, varMax = 0, otsu = 127;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > varMax) { varMax = v; otsu = t; }
  }

  const r = blockSize >> 1;
  const out = createBuffer(w, h);
  const od = out.data;
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(h - 1, y + r);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(w - 1, x + r);
      const area = (x1 - x0 + 1) * (y1 - y0 + 1);
      const sum =
        integ[(y1 + 1) * stride + (x1 + 1)] -
        integ[y0 * stride + (x1 + 1)] -
        integ[(y1 + 1) * stride + x0] +
        integ[y0 * stride + x0];
      const localMean = sum / area;
      const gVal = gray[y * w + x];
      const thresh = 0.78 * (localMean - cBias) + 0.22 * otsu;
      const fg = gVal > thresh ? 242 : 20;
      const p = (y * w + x) * 4;
      od[p] = fg;
      od[p + 1] = fg;
      od[p + 2] = fg;
      od[p + 3] = 255;
    }
  }
  return out;
}

function applySharpen(img, params = {}) {
  const amount = typeof params.amount === 'number' ? params.amount : 1.5;
  const blurred = gaussianBlurRGBA(img, 2);
  const out = createBuffer(img.width, img.height);
  const sd = img.data;
  const bd = blurred.data;
  const od = out.data;
  for (let p = 0; p < sd.length; p += 4) {
    od[p] = clamp(Math.round(sd[p] + amount * (sd[p] - bd[p])), 0, 255);
    od[p + 1] = clamp(Math.round(sd[p + 1] + amount * (sd[p + 1] - bd[p + 1])), 0, 255);
    od[p + 2] = clamp(Math.round(sd[p + 2] + amount * (sd[p + 2] - bd[p + 2])), 0, 255);
    od[p + 3] = 255;
  }
  return out;
}

export function applyFilter(img, filterName, params = {}) {
  switch (filterName) {
    case 'original': return applyOriginal(img, params);
    case 'canny': return applyCanny(img, params);
    case 'sobel': return applySobel(img, params);
    case 'clahe': return applyCLAHE(img, params);
    case 'hueIsolate': return applyHueIsolate(img, params);
    case 'glareDetect': return applyGlareDetect(img, params);
    case 'adaptiveMask': return applyAdaptiveMask(img, params);
    case 'sharpen': return applySharpen(img, params);
    default: return cloneBuffer(img);
  }
}
