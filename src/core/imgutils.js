/**
 * Shared pure-JS image buffer utilities.
 * Every image buffer has shape: { width: number, height: number, data: Uint8ClampedArray }.
 * Zero DOM dependencies so these routines run identically in Node.js, Workers, and browsers.
 */

export function createBuffer(width, height, fill = 0) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const data = new Uint8ClampedArray(w * h * 4);
  if (fill !== 0) data.fill(fill);
  return { width: w, height: h, data };
}

export function cloneBuffer(img) {
  return {
    width: img.width,
    height: img.height,
    data: new Uint8ClampedArray(img.data),
  };
}

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function toGrayscale(img) {
  const { width: w, height: h, data } = img;
  const out = new Float32Array(w * h);
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    out[i] = 0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2];
  }
  return out;
}

/**
 * Exact lossless clockwise rotation for 0, 90, 180, 270 degrees.
 */
export function rotate90(img, deg) {
  const norm = (((Math.round(deg / 90) * 90) % 360) + 360) % 360;
  if (norm === 0) return cloneBuffer(img);

  const { width: w, height: h, data } = img;
  if (norm === 180) {
    const out = createBuffer(w, h);
    const od = out.data;
    for (let y = 0; y < h; y++) {
      const dy = h - 1 - y;
      for (let x = 0; x < w; x++) {
        const dx = w - 1 - x;
        const si = (y * w + x) * 4;
        const di = (dy * w + dx) * 4;
        od[di] = data[si];
        od[di + 1] = data[si + 1];
        od[di + 2] = data[si + 2];
        od[di + 3] = data[si + 3];
      }
    }
    return out;
  }

  const out = createBuffer(h, w);
  const od = out.data;
  const ow = out.width;
  if (norm === 90) {
    // Clockwise 90°: (x, y) -> (h - 1 - y, x)
    for (let y = 0; y < h; y++) {
      const dx = h - 1 - y;
      for (let x = 0; x < w; x++) {
        const dy = x;
        const si = (y * w + x) * 4;
        const di = (dy * ow + dx) * 4;
        od[di] = data[si];
        od[di + 1] = data[si + 1];
        od[di + 2] = data[si + 2];
        od[di + 3] = data[si + 3];
      }
    }
  } else {
    // Clockwise 270° (CCW 90°): (x, y) -> (y, w - 1 - x)
    for (let y = 0; y < h; y++) {
      const dx = y;
      for (let x = 0; x < w; x++) {
        const dy = w - 1 - x;
        const si = (y * w + x) * 4;
        const di = (dy * ow + dx) * 4;
        od[di] = data[si];
        od[di + 1] = data[si + 1];
        od[di + 2] = data[si + 2];
        od[di + 3] = data[si + 3];
      }
    }
  }
  return out;
}

/**
 * Clamped bilinear RGBA sampling at floating point (x, y).
 */
export function sampleBilinear(img, x, y, outRGBA) {
  const { width: w, height: h, data } = img;
  const cx = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  const cy = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = x0 < w - 1 ? x0 + 1 : x0;
  const y1 = y0 < h - 1 ? y0 + 1 : y0;
  const fx = cx - x0;
  const fy = cy - y0;
  const fx1 = 1 - fx;
  const fy1 = 1 - fy;

  const w00 = fx1 * fy1;
  const w10 = fx * fy1;
  const w01 = fx1 * fy;
  const w11 = fx * fy;

  const i00 = (y0 * w + x0) * 4;
  const i10 = (y0 * w + x1) * 4;
  const i01 = (y1 * w + x0) * 4;
  const i11 = (y1 * w + x1) * 4;

  outRGBA[0] = data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11;
  outRGBA[1] = data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11;
  outRGBA[2] = data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11;
  outRGBA[3] = data[i00 + 3] * w00 + data[i10 + 3] * w10 + data[i01 + 3] * w01 + data[i11 + 3] * w11;
}

export function resizeBilinear(img, newW, newH) {
  const w = Math.max(1, Math.round(newW));
  const h = Math.max(1, Math.round(newH));
  if (w === img.width && h === img.height) return cloneBuffer(img);
  const out = createBuffer(w, h);
  const od = out.data;
  const tmp = new Float32Array(4);
  const sx = w > 1 ? (img.width - 1) / (w - 1) : 0;
  const sy = h > 1 ? (img.height - 1) / (h - 1) : 0;
  for (let y = 0; y < h; y++) {
    const py = y * sy;
    for (let x = 0; x < w; x++) {
      sampleBilinear(img, x * sx, py, tmp);
      const di = (y * w + x) * 4;
      od[di] = Math.round(tmp[0]);
      od[di + 1] = Math.round(tmp[1]);
      od[di + 2] = Math.round(tmp[2]);
      od[di + 3] = Math.round(tmp[3]);
    }
  }
  return out;
}

export function buildGaussianKernel(radius) {
  const r = Math.max(1, Math.round(radius));
  if (r === 2) {
    return new Float32Array([1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16]);
  }
  const sigma = Math.max(0.8, r * 0.55);
  const size = r * 2 + 1;
  const k = new Float32Array(size);
  let sum = 0;
  for (let i = -r; i <= r; i++) {
    const val = Math.exp(-(i * i) / (2 * sigma * sigma));
    k[i + r] = val;
    sum += val;
  }
  for (let i = 0; i < size; i++) k[i] /= sum;
  return k;
}

export function gaussianBlurGray(gray, w, h, radius = 2) {
  const r = Math.max(1, Math.round(radius));
  const kernel = buildGaussianKernel(r);
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const sx = x + i < 0 ? 0 : x + i >= w ? w - 1 : x + i;
        acc += gray[row + sx] * kernel[i + r];
      }
      tmp[row + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        const sy = y + i < 0 ? 0 : y + i >= h ? h - 1 : y + i;
        acc += tmp[sy * w + x] * kernel[i + r];
      }
      out[row + x] = acc;
    }
  }
  return out;
}

export function gaussianBlurRGBA(img, radius = 2) {
  const { width: w, height: h, data } = img;
  const r = Math.max(1, Math.round(radius));
  const kernel = buildGaussianKernel(r);
  const tmp = new Float32Array(w * h * 3);
  const out = createBuffer(w, h);
  const od = out.data;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let rr = 0, gg = 0, bb = 0;
      for (let i = -r; i <= r; i++) {
        const sx = x + i < 0 ? 0 : x + i >= w ? w - 1 : x + i;
        const p = (row + sx) * 4;
        const kw = kernel[i + r];
        rr += data[p] * kw;
        gg += data[p + 1] * kw;
        bb += data[p + 2] * kw;
      }
      const tp = (row + x) * 3;
      tmp[tp] = rr;
      tmp[tp + 1] = gg;
      tmp[tp + 2] = bb;
    }
  }

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let rr = 0, gg = 0, bb = 0;
      for (let i = -r; i <= r; i++) {
        const sy = y + i < 0 ? 0 : y + i >= h ? h - 1 : y + i;
        const tp = (sy * w + x) * 3;
        const kw = kernel[i + r];
        rr += tmp[tp] * kw;
        gg += tmp[tp + 1] * kw;
        bb += tmp[tp + 2] * kw;
      }
      const p = (row + x) * 4;
      od[p] = clamp(Math.round(rr), 0, 255);
      od[p + 1] = clamp(Math.round(gg), 0, 255);
      od[p + 2] = clamp(Math.round(bb), 0, 255);
      od[p + 3] = data[p + 3];
    }
  }
  return out;
}

export function sobelGradients(gray, w, h) {
  const n = w * h;
  const gx = new Float32Array(n);
  const gy = new Float32Array(n);
  const mag = new Float32Array(n);
  const angle = new Float32Array(n);

  for (let y = 1; y < h - 1; y++) {
    const r0 = (y - 1) * w;
    const r1 = y * w;
    const r2 = (y + 1) * w;
    for (let x = 1; x < w - 1; x++) {
      const a = gray[r0 + x - 1];
      const b = gray[r0 + x];
      const c = gray[r0 + x + 1];
      const d = gray[r1 + x - 1];
      const f = gray[r1 + x + 1];
      const g = gray[r2 + x - 1];
      const hh = gray[r2 + x];
      const ii = gray[r2 + x + 1];

      const dx = -a + c - 2 * d + 2 * f - g + ii;
      const dy = -a - 2 * b - c + g + 2 * hh + ii;
      const idx = r1 + x;
      gx[idx] = dx;
      gy[idx] = dy;
      mag[idx] = Math.hypot(dx, dy);
      angle[idx] = Math.atan2(dy, dx);
    }
  }
  return { gx, gy, mag, angle };
}

export function rgbToHsv(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === rn) {
      h = 60 * (((gn - bn) / d) % 6);
    } else if (max === gn) {
      h = 60 * ((bn - rn) / d + 2);
    } else {
      h = 60 * ((rn - gn) / d + 4);
    }
    if (h < 0) h += 360;
  }
  const s = max <= 1e-6 ? 0 : d / max;
  return { h, s, v: max };
}

export function hsvToRgb(h, s, v) {
  const hh = ((h % 360) + 360) % 360;
  const c = v * s;
  const x = c * (1 - Math.abs(((hh / 60) % 2) - 1));
  const m = v - c;
  let r = 0, g = 0, b = 0;
  if (hh < 60) [r, g, b] = [c, x, 0];
  else if (hh < 120) [r, g, b] = [x, c, 0];
  else if (hh < 180) [r, g, b] = [0, c, x];
  else if (hh < 240) [r, g, b] = [0, x, c];
  else if (hh < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return [
    Math.round((r + m) * 255),
    Math.round((g + m) * 255),
    Math.round((b + m) * 255),
  ];
}

export function medianOf(arr) {
  if (!arr.length) return 0;
  const copy = Float64Array.from(arr);
  copy.sort();
  const mid = copy.length >> 1;
  return copy.length % 2 === 1 ? copy[mid] : 0.5 * (copy[mid - 1] + copy[mid]);
}

export function computePSNR(imgA, imgB) {
  const n = Math.min(imgA.width * imgA.height, imgB.width * imgB.height);
  if (n === 0) return 0;
  let mse = 0;
  const a = imgA.data;
  const b = imgB.data;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const dr = a[p] - b[p];
    const dg = a[p + 1] - b[p + 1];
    const db = a[p + 2] - b[p + 2];
    mse += dr * dr + dg * dg + db * db;
  }
  mse /= n * 3;
  if (mse < 1e-6) return 99;
  return 10 * Math.log10((255 * 255) / mse);
}

/**
 * Extracts a clamped rectangular RGBA sub-region (minimum 8x8) into a new image buffer.
 */
export function cropBuffer(img, x, y, cw, ch) {
  const x0 = clamp(Math.round(x), 0, Math.max(0, img.width - 8));
  const y0 = clamp(Math.round(y), 0, Math.max(0, img.height - 8));
  const w2 = clamp(Math.round(cw), 8, img.width - x0);
  const h2 = clamp(Math.round(ch), 8, img.height - y0);
  const out = createBuffer(w2, h2);
  const src = img.data;
  const dst = out.data;
  const rowBytes = w2 * 4;
  for (let row = 0; row < h2; row++) {
    const srcStart = ((y0 + row) * img.width + x0) * 4;
    dst.set(src.subarray(srcStart, srcStart + rowBytes), row * rowBytes);
  }
  return out;
}
