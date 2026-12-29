/**
 * Zero-asset procedural demo generators for realistic testing in Node.js & browser:
 *  - Rich coastal lighthouse sunset box artwork (high landmark variety across 4x4 grid)
 *  - 4 multi-angle glared shots (0°, 90°, 180°, 270°) with realistic offsets, tilts & exposure drift
 *  - Interlocking 4x4 scattered jigsaw tray with authentic curved tabs/blanks & flat borders
 */
import { clamp, createBuffer, rotate90, sampleBilinear } from './imgutils.js';

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function mixRGB(dst, p, r, g, b, alpha = 1) {
  const a = clamp(alpha, 0, 1);
  if (a >= 0.999) {
    dst[p] = clamp(Math.round(r), 0, 255);
    dst[p + 1] = clamp(Math.round(g), 0, 255);
    dst[p + 2] = clamp(Math.round(b), 0, 255);
    dst[p + 3] = 255;
  } else if (a > 0) {
    dst[p] = clamp(Math.round(dst[p] * (1 - a) + r * a), 0, 255);
    dst[p + 1] = clamp(Math.round(dst[p + 1] * (1 - a) + g * a), 0, 255);
    dst[p + 2] = clamp(Math.round(dst[p + 2] * (1 - a) + b * a), 0, 255);
    dst[p + 3] = 255;
  }
}

function fillCircle(data, w, h, cx, cy, rad, r, g, b, alpha = 1, soft = 0) {
  const x0 = Math.max(0, Math.floor(cx - rad - soft));
  const x1 = Math.min(w - 1, Math.ceil(cx + rad + soft));
  const y0 = Math.max(0, Math.floor(cy - rad - soft));
  const y1 = Math.min(h - 1, Math.ceil(cy + rad + soft));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const d = Math.hypot(x - cx, y - cy);
      if (d <= rad) mixRGB(data, (y * w + x) * 4, r, g, b, alpha);
      else if (soft > 0 && d <= rad + soft) {
        const a = alpha * (1 - (d - rad) / soft);
        mixRGB(data, (y * w + x) * 4, r, g, b, a);
      }
    }
  }
}

function fillRect(data, w, h, x0, y0, rw, rh, r, g, b, alpha = 1) {
  const ix0 = Math.max(0, Math.floor(x0));
  const ix1 = Math.min(w - 1, Math.ceil(x0 + rw));
  const iy0 = Math.max(0, Math.floor(y0));
  const iy1 = Math.min(h - 1, Math.ceil(y0 + rh));
  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      mixRGB(data, (y * w + x) * 4, r, g, b, alpha);
    }
  }
}

function fillTriangle(data, w, h, x1, y1, x2, y2, x3, y3, r, g, b, alpha = 1) {
  const minX = Math.max(0, Math.floor(Math.min(x1, x2, x3)));
  const maxX = Math.min(w - 1, Math.ceil(Math.max(x1, x2, x3)));
  const minY = Math.max(0, Math.floor(Math.min(y1, y2, y3)));
  const maxY = Math.min(h - 1, Math.ceil(Math.max(y1, y2, y3)));
  const s = (ax, ay, bx, by, px, py) => (px - bx) * (ay - by) - (ax - bx) * (py - by);
  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      const d1 = s(x1, y1, x2, y2, x, y);
      const d2 = s(x2, y2, x3, y3, x, y);
      const d3 = s(x3, y3, x1, y1, x, y);
      const hasNeg = d1 < 0 || d2 < 0 || d3 < 0;
      const hasPos = d1 > 0 || d2 > 0 || d3 > 0;
      if (!(hasNeg && hasPos)) mixRGB(data, (y * w + x) * 4, r, g, b, alpha);
    }
  }
}

/**
 * Generates a vibrant, richly detailed coastal sunset scene where every grid region
 * contains distinct color signatures and geometric landmarks for reliable testing.
 */
export function generateDemoBoxArtwork(width = 480, height = 360) {
  const img = createBuffer(width, height);
  const d = img.data;
  const sx = width / 480;
  const sy = height / 360;
  const horizonY = Math.round(height * 0.56);

  // 1. Sunset sky gradient (deep indigo-teal top-left -> coral/gold horizon)
  for (let y = 0; y < horizonY; y++) {
    const t = y / horizonY;
    for (let x = 0; x < width; x++) {
      const u = x / width;
      const r = 28 + 225 * Math.pow(t, 1.15) + 28 * u * (1 - t);
      const g = 52 + 125 * Math.pow(t, 1.35) + 35 * (1 - u) * t;
      const b = 122 - 42 * t + 38 * (1 - u) * (1 - t);
      mixRGB(d, (y * width + x) * 4, r, g, b, 1);
    }
  }

  // Sun disk + warm halo near left-center horizon
  fillCircle(d, width, height, 150 * sx, 168 * sy, 36 * sx, 255, 240, 175, 1, 22 * sx);
  fillCircle(d, width, height, 150 * sx, 168 * sy, 24 * sx, 255, 250, 220, 1, 4 * sx);

  // Distinct clouds across upper cells
  const clouds = [
    [70, 58, 28, 255, 200, 185], [96, 52, 24, 255, 215, 198], [122, 60, 20, 255, 195, 180],
    [225, 48, 30, 255, 225, 210], [255, 42, 25, 255, 232, 216], [282, 54, 20, 255, 210, 190],
    [352, 76, 26, 248, 178, 160], [378, 70, 22, 255, 198, 178],
  ];
  for (const [cx, cy, rad, r, g, b] of clouds) {
    fillCircle(d, width, height, cx * sx, cy * sy, rad * sx, r, g, b, 0.9, 6 * sx);
  }

  // Crescent bird flock (high-contrast edges in upper-right sky)
  const birds = [[310, 42], [326, 36], [344, 48], [412, 42], [430, 52]];
  for (const [bx, by] of birds) {
    fillRect(d, width, height, bx * sx, by * sy, 10 * sx, 2 * sy, 28, 28, 42, 0.9);
    fillRect(d, width, height, (bx + 9) * sx, (by - 2) * sy, 9 * sx, 2 * sy, 28, 28, 42, 0.9);
  }

  // 2. Layered mountains with snow caps
  for (let x = 0; x < width; x++) {
    const u = x / width;
    const hFar =
      horizonY -
      Math.max(
        0,
        (78 * sy) * Math.exp(-Math.pow((u - 0.14) / 0.13, 2)) +
        (106 * sy) * Math.exp(-Math.pow((u - 0.44) / 0.11, 2)) +
        (88 * sy) * Math.exp(-Math.pow((u - 0.69) / 0.12, 2))
      ) +
      Math.sin(x * 0.09) * 3.5 * sy;
    for (let y = Math.max(0, Math.floor(hFar)); y < horizonY; y++) {
      const alt = (horizonY - y) / (95 * sy);
      if (alt > 0.72) {
        mixRGB(d, (y * width + x) * 4, 244, 246, 252, 0.96);
      } else {
        mixRGB(d, (y * width + x) * 4, 62 + 34 * (1 - alt), 74 + 26 * (1 - alt), 110 + 18 * alt, 1);
      }
    }
  }

  // 3. Turquoise ocean with golden sun reflection & white wave crests
  for (let y = horizonY; y < height; y++) {
    const t = (y - horizonY) / (height - horizonY);
    for (let x = 0; x < width; x++) {
      const u = x / width;
      const wave = Math.sin(x * 0.11 + y * 0.35) * 0.5 + 0.5;
      let r = 12 + 10 * (1 - t) + 18 * wave * (1 - t * 0.5);
      let g = 98 + 48 * (1 - t) - 24 * t + 26 * wave;
      let b = 132 + 40 * (1 - t) - 18 * t + 14 * wave;
      // Sun shimmer column
      const sunDist = Math.abs(u - 0.31);
      if (sunDist < 0.08 + t * 0.06 && wave > 0.48) {
        const sAmt = Math.max(0, 1 - sunDist / (0.08 + t * 0.06)) * (0.55 + 0.35 * (1 - t));
        r = r * (1 - sAmt) + 255 * sAmt;
        g = g * (1 - sAmt) + 216 * sAmt;
        b = b * (1 - sAmt) + 120 * sAmt;
      }
      mixRGB(d, (y * width + x) * 4, r, g, b, 1);
    }
  }

  // White surf lines
  for (let i = 0; i < 16; i++) {
    const wx = ((i * 67 + 20) % 440) * sx;
    const wy = (225 + (i % 5) * 26) * sy;
    fillRect(d, width, height, wx, wy, (28 + (i % 3) * 14) * sx, 2.5 * sy, 236, 248, 252, 0.72);
  }

  // 4. Right cliff & red-and-white striped lighthouse
  fillTriangle(d, width, height, 340 * sx, height, 378 * sx, 210 * sy, width, 224 * sy, 68, 62, 58, 1);
  fillRect(d, width, height, 382 * sx, 210 * sy, 100 * sx, 160 * sy, 84, 72, 62, 1);
  // Grass cap
  fillRect(d, width, height, 376 * sx, 206 * sy, 104 * sx, 14 * sy, 52, 134, 64, 1);
  // Lighthouse tower stripes
  const stripes = [
    [186, 24, 210, 44, 42],
    [162, 24, 248, 248, 246],
    [138, 24, 210, 44, 42],
    [114, 24, 248, 248, 246],
    [94, 20, 210, 44, 42],
  ];
  for (const [yy, hh, r, g, b] of stripes) {
    fillRect(d, width, height, 405 * sx, yy * sy, 34 * sx, hh * sy, r, g, b, 1);
  }
  // Lantern room & glow beam
  fillCircle(d, width, height, 422 * sx, 84 * sy, 18 * sx, 255, 242, 140, 0.65, 22 * sx);
  fillRect(d, width, height, 408 * sx, 74 * sy, 28 * sx, 20 * sy, 255, 238, 118, 1);
  fillTriangle(d, width, height, 402 * sx, 74 * sy, 422 * sx, 54 * sy, 442 * sx, 74 * sy, 40, 44, 52, 1);
  // Beacon beam sweeping left-up
  fillTriangle(d, width, height, 408 * sx, 80 * sy, 240 * sx, 38 * sy, 250 * sx, 112 * sy, 255, 248, 188, 0.22);

  // 5. Left rocky shore, cottages, and green pine trees
  fillTriangle(d, width, height, 0, 218 * sy, 178 * sx, height, 0, height, 72, 66, 56, 1);
  fillTriangle(d, width, height, 0, 204 * sy, 138 * sx, 288 * sy, 0, 310 * sy, 54, 128, 62, 1);
  // Pine trees
  const pines = [[28, 214, 18], [58, 226, 20], [92, 244, 18], [18, 272, 22]];
  for (const [px, py, ps] of pines) {
    fillRect(d, width, height, (px - 2) * sx, (py + 12) * sy, 5 * sx, 16 * sy, 92, 58, 32, 1);
    fillTriangle(d, width, height, (px - ps) * sx, (py + 14) * sy, px * sx, (py - ps * 1.4) * sy, (px + ps) * sx, (py + 14) * sy, 24, 96, 46, 1);
    fillTriangle(d, width, height, (px - ps * 0.78) * sx, (py + 2) * sy, px * sx, (py - ps * 1.9) * sy, (px + ps * 0.78) * sx, (py + 2) * sy, 34, 126, 58, 1);
  }
  // Yellow cottage + warm lit window
  fillRect(d, width, height, 48 * sx, 274 * sy, 48 * sx, 38 * sy, 242, 204, 82, 1);
  fillTriangle(d, width, height, 40 * sx, 274 * sy, 72 * sx, 248 * sy, 104 * sx, 274 * sy, 164, 48, 42, 1);
  fillRect(d, width, height, 58 * sx, 288 * sy, 12 * sx, 12 * sy, 255, 244, 168, 1);
  fillRect(d, width, height, 78 * sx, 290 * sy, 10 * sx, 22 * sy, 86, 50, 32, 1);

  // Coral cottage on lower right shore
  fillRect(d, width, height, 366 * sx, 268 * sy, 54 * sx, 44 * sy, 232, 130, 96, 1);
  fillTriangle(d, width, height, 358 * sx, 268 * sy, 393 * sx, 238 * sy, 428 * sx, 268 * sy, 44, 58, 92, 1);
  fillRect(d, width, height, 378 * sx, 282 * sy, 14 * sx, 14 * sy, 255, 236, 140, 1);
  fillRect(d, width, height, 400 * sx, 288 * sy, 10 * sx, 24 * sy, 68, 44, 34, 1);

  // 6. Sailboat in bottom-center turquoise water
  fillTriangle(d, width, height, 200 * sx, 286 * sy, 286 * sx, 286 * sy, 272 * sx, 306 * sy, 118, 46, 32, 1);
  fillTriangle(d, width, height, 200 * sx, 286 * sy, 212 * sx, 306 * sy, 272 * sx, 306 * sy, 118, 46, 32, 1);
  // White stripe on hull
  fillRect(d, width, height, 206 * sx, 290 * sy, 74 * sx, 3.5 * sy, 248, 246, 236, 1);
  // Mast + cream/coral sails
  fillRect(d, width, height, 242 * sx, 202 * sy, 3 * sx, 84 * sy, 62, 42, 32, 1);
  fillTriangle(d, width, height, 245 * sx, 208 * sy, 245 * sx, 280 * sy, 292 * sx, 280 * sy, 252, 244, 224, 1);
  fillTriangle(d, width, height, 240 * sx, 216 * sy, 240 * sx, 280 * sy, 200 * sx, 280 * sy, 238, 92, 68, 1);

  // Sandy golden beach corner bottom-right
  fillTriangle(d, width, height, 345 * sx, height, width, 314 * sy, width, height, 224, 186, 118, 1);

  // Subtle canvas print texture so every patch has micro-variation
  const rng = mulberry32(1337);
  for (let p = 0; p < d.length; p += 4) {
    const n = (rng() - 0.5) * 4;
    d[p] = clamp(Math.round(d[p] + n), 0, 255);
    d[p + 1] = clamp(Math.round(d[p + 1] + n), 0, 255);
    d[p + 2] = clamp(Math.round(d[p + 2] + n), 0, 255);
  }

  return img;
}

/**
 * Generates 2–4 glared camera shots at nominal rotations (0°, 90°, 180°, 270°)
 * with slight handheld offset, tilt, exposure shift, and distinct specular glare streaks.
 */
export function generateGlareShots(cleanImg, count = 4) {
  const specs = [
    { nominalDeg: 0, dx: 0, dy: 0, dTheta: 0, gain: 1.0, gx: 0.28, gy: 0.28, rx: 0.30, ry: 0.14, gAng: -0.45 },
    { nominalDeg: 90, dx: 4.5, dy: -3.5, dTheta: 1.1, gain: 0.94, gx: 0.72, gy: 0.32, rx: 0.28, ry: 0.15, gAng: 0.52 },
    { nominalDeg: 180, dx: -5.0, dy: 4.0, dTheta: -1.0, gain: 1.05, gx: 0.34, gy: 0.72, rx: 0.32, ry: 0.14, gAng: 0.38 },
    { nominalDeg: 270, dx: 3.0, dy: 4.8, dTheta: -0.8, gain: 0.96, gx: 0.70, gy: 0.70, rx: 0.30, ry: 0.15, gAng: -0.36 },
  ].slice(0, clamp(count, 2, 4));

  const w = cleanImg.width;
  const h = cleanImg.height;
  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  const rgba = new Float32Array(4);

  const shots = specs.map((sp, idx) => {
    // First apply slight handheld offset + tilt + exposure gain in upright frame
    const dist = createBuffer(w, h);
    const dd = dist.data;
    const rad = (-sp.dTheta * Math.PI) / 180;
    const cosT = Math.cos(rad);
    const sinT = Math.sin(rad);

    for (let y = 0; y < h; y++) {
      const ry = y - cy;
      for (let x = 0; x < w; x++) {
        const rx = x - cx;
        // Shift & rotate cleanImg inverse: place content at (dx, dy, dTheta)
        const sx = cx + (rx - sp.dx) * cosT + (ry - sp.dy) * sinT;
        const sy = cy - (rx - sp.dx) * sinT + (ry - sp.dy) * cosT;
        sampleBilinear(cleanImg, sx, sy, rgba);
        const p = (y * w + x) * 4;
        let r = rgba[0] * sp.gain;
        let g = rgba[1] * sp.gain;
        let b = rgba[2] * sp.gain;

        // Add broad directional specular glare streak + hot core
        const ux = x / w - sp.gx;
        const uy = y / h - sp.gy;
        const gc = Math.cos(sp.gAng);
        const gs = Math.sin(sp.gAng);
        const lx = (ux * gc + uy * gs) / sp.rx;
        const ly = (-ux * gs + uy * gc) / sp.ry;
        const d2 = lx * lx + ly * ly;
        const glare = Math.exp(-d2 * 2.2) * 0.92;
        if (glare > 0.01) {
          r = r * (1 - glare) + 255 * glare;
          g = g * (1 - glare) + 254 * glare;
          b = b * (1 - glare) + 250 * glare;
        }

        dd[p] = clamp(Math.round(r), 0, 255);
        dd[p + 1] = clamp(Math.round(g), 0, 255);
        dd[p + 2] = clamp(Math.round(b), 0, 255);
        dd[p + 3] = 255;
      }
    }

    // Rotate frame clockwise by nominalDeg so the user sees rotated shots
    const rotated = rotate90(dist, sp.nominalDeg);
    return {
      image: rotated,
      nominalDeg: sp.nominalDeg,
      label: `Shot ${idx + 1} (${sp.nominalDeg}°)`,
      trueOffset: { dx: sp.dx, dy: sp.dy, dThetaDeg: sp.dTheta, gain: sp.gain },
    };
  });

  return { shots, groundTruth: cleanImg };
}

/**
 * Analytic smooth jigsaw tab displacement along normalized edge coordinate t in [0, 1].
 * Returns outward normal offset as fraction of cell size (~0.24 peak).
 */
function tabOffset(t) {
  // Smooth bell-shaped neck + circular bulb centered at t = 0.5
  const u = (t - 0.5) / 0.19;
  const bulb = 0.23 * Math.exp(-u * u * 1.45);
  // Subtle pinch neck near u = ±0.92
  const neckL = -0.045 * Math.exp(-Math.pow((t - 0.35) / 0.055, 2));
  const neckR = -0.045 * Math.exp(-Math.pow((t - 0.65) / 0.055, 2));
  // Taper cleanly to 0 at corners
  const env = Math.sin(Math.PI * clamp(t, 0, 1));
  return (bulb + neckL + neckR) * Math.min(1, env * 4);
}

/**
 * Cuts boxImg into a real interlocking cols x rows jigsaw puzzle and scatters all
 * pieces at arbitrary rotations across a textured dark slate tabletop.
 */
export function generateDemoTray(boxImg, cols = 4, rows = 4, seed = 42) {
  const rng = mulberry32(seed);
  const trayW = 840;
  const trayH = 640;
  const trayImg = createBuffer(trayW, trayH);
  const td = trayImg.data;

  // 1. Dark slate tabletop with gentle vignette and subtle grain
  for (let y = 0; y < trayH; y++) {
    const ny = (y / trayH - 0.5) * 2;
    for (let x = 0; x < trayW; x++) {
      const nx = (x / trayW - 0.5) * 2;
      const vig = 1 - 0.16 * (nx * nx + ny * ny);
      const grain = (rng() - 0.5) * 6;
      const p = (y * trayW + x) * 4;
      td[p] = clamp(Math.round(34 * vig + grain), 0, 255);
      td[p + 1] = clamp(Math.round(42 * vig + grain), 0, 255);
      td[p + 2] = clamp(Math.round(52 * vig + grain), 0, 255);
      td[p + 3] = 255;
    }
  }

  // Deterministic interlocking edge matrix
  // horizEdges[r][c]: edge between (r-1, c) and (r, c), +1 = tab pointing DOWN (into row r)
  const horiz = Array.from({ length: rows + 1 }, (_, r) =>
    Array.from({ length: cols }, (_, c) => (r === 0 || r === rows ? 0 : (r + c) % 2 === 0 ? 1 : -1))
  );
  // vertEdges[r][c]: edge between (r, c-1) and (r, c), +1 = tab pointing RIGHT (into col c)
  const vert = Array.from({ length: rows }, (_, r) =>
    Array.from({ length: cols + 1 }, (_, c) => (c === 0 || c === cols ? 0 : (r + c) % 2 === 0 ? -1 : 1))
  );

  // Target square-ish piece core on tray ~ 92px
  const coreW = 92;
  const coreH = 74;
  const cellW = boxImg.width / cols;
  const cellH = boxImg.height / rows;

  // Non-overlapping shuffled grid slots on the tray
  const slots = [];
  const gxMargin = 104;
  const gyMargin = 86;
  const gxStep = (trayW - 2 * gxMargin) / Math.max(1, cols - 1);
  const gyStep = (trayH - 2 * gyMargin) / Math.max(1, rows - 1);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      slots.push({
        cx: gxMargin + c * gxStep + (rng() - 0.5) * 20,
        cy: gyMargin + r * gyStep + (rng() - 0.5) * 16,
      });
    }
  }
  // Fisher-Yates shuffle
  for (let i = slots.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = slots[i];
    slots[i] = slots[j];
    slots[j] = tmp;
  }

  const groundTruth = [];
  const rgba = new Float32Array(4);
  const pad = Math.ceil(Math.max(coreW, coreH) * 0.42);
  const halfCW = coreW * 0.5;
  const halfCH = coreH * 0.5;

  const isInsidePiece = (lx, ly, signTop, signRight, signBot, signLeft) => {
    const ux = (lx + halfCW) / coreW; // 0..1
    const uy = (ly + halfCH) / coreH; // 0..1
    const topLim = -halfCH - signTop * tabOffset(ux) * coreH;
    const botLim = halfCH + signBot * tabOffset(ux) * coreH;
    const leftLim = -halfCW - signLeft * tabOffset(uy) * coreW;
    const rightLim = halfCW + signRight * tabOffset(uy) * coreW;
    return ly >= topLim && ly <= botLim && lx >= leftLim && lx <= rightLim;
  };

  let slotIdx = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      // Outward signs (+1 = Tab, -1 = Blank, 0 = Flat)
      const signTop = -horiz[r][c];
      const signBot = horiz[r + 1][c];
      const signLeft = -vert[r][c];
      const signRight = vert[r][c + 1];

      const sideChar = (s) => (s === 0 ? 'F' : s > 0 ? 'T' : 'B');
      const sides = [sideChar(signTop), sideChar(signRight), sideChar(signBot), sideChar(signLeft)];
      const flatCount = sides.filter((s) => s === 'F').length;
      const type = flatCount >= 2 ? 'corner' : flatCount === 1 ? 'edge' : 'interior';

      const slot = slots[slotIdx++];
      const angleDeg = Math.round(rng() * 359);
      const rad = (-angleDeg * Math.PI) / 180; // inverse map screen -> local
      const cosR = Math.cos(rad);
      const sinR = Math.sin(rad);

      const boxX0 = c * cellW;
      const boxY0 = r * cellH;
      const maxRad = Math.ceil(Math.hypot(halfCW + pad, halfCH + pad));
      const x0 = Math.max(0, Math.floor(slot.cx - maxRad));
      const x1 = Math.min(trayW - 1, Math.ceil(slot.cx + maxRad));
      const y0 = Math.max(0, Math.floor(slot.cy - maxRad));
      const y1 = Math.min(trayH - 1, Math.ceil(slot.cy + maxRad));

      // First pass: soft drop shadow
      for (let y = y0; y <= y1; y++) {
        const dy = y - (slot.cy + 5);
        for (let x = x0; x <= x1; x++) {
          const dx = x - (slot.cx + 5);
          const lx = dx * cosR - dy * sinR;
          const ly = dx * sinR + dy * cosR;
          if (Math.abs(lx) > halfCW + pad || Math.abs(ly) > halfCH + pad) continue;
          if (isInsidePiece(lx, ly, signTop, signRight, signBot, signLeft)) {
            const p = (y * trayW + x) * 4;
            td[p] = Math.round(td[p] * 0.52);
            td[p + 1] = Math.round(td[p + 1] * 0.52);
            td[p + 2] = Math.round(td[p + 2] * 0.52);
          }
        }
      }

      // Second pass: textured piece pixels sampled directly from boxImg
      for (let y = y0; y <= y1; y++) {
        const dy = y - slot.cy;
        for (let x = x0; x <= x1; x++) {
          const dx = x - slot.cx;
          const lx = dx * cosR - dy * sinR;
          const ly = dx * sinR + dy * cosR;
          if (Math.abs(lx) > halfCW + pad || Math.abs(ly) > halfCH + pad) continue;
          if (isInsidePiece(lx, ly, signTop, signRight, signBot, signLeft)) {
            const bx = boxX0 + ((lx + halfCW) / coreW) * cellW;
            const by = boxY0 + ((ly + halfCH) / coreH) * cellH;
            sampleBilinear(boxImg, bx, by, rgba);
            const p = (y * trayW + x) * 4;
            td[p] = Math.round(rgba[0]);
            td[p + 1] = Math.round(rgba[1]);
            td[p + 2] = Math.round(rgba[2]);
            td[p + 3] = 255;
          }
        }
      }

      groundTruth.push({
        id: r * cols + c + 1,
        row: r,
        col: c,
        angleDeg,
        type,
        sides,
        cx: slot.cx,
        cy: slot.cy,
      });
    }
  }

  return { trayImg, groundTruth, cols, rows };
}
