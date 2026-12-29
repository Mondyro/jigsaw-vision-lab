import { clamp, createBuffer, rgbToHsv, rotate90 } from './core/imgutils.js';
import { autoDetectFrame, warpIntoQuad, warpPerspective } from './core/rectify.js';
import { mergeGlareFree } from './core/glare.js';
import { applyFilter } from './core/filters.js';
import { segmentPieces } from './core/segment.js';
import { extractStraightenedPiece, matchAllPieces, matchPieceToBox } from './core/matcher.js';
import { generateDemoBoxArtwork, generateDemoTray, generateGlareShots } from './core/demo.js';

const $ = (id) => document.getElementById(id);

const state = {
  activeTab: 'glare',
  glareShots: [],
  glareIsDemo: true,
  glareResult: null,
  boxOriginal: null,
  boxImage: null,
  boxQuad: null,
  dragCornerIdx: -1,
  cols: 4,
  rows: 4,
  trayImage: null,
  trayResult: null,
  trayFilter: 'all',
  trayHueFilter: 'all',
  sampleBgActive: false,
  selectedPieceId: null,
  matches: [],
  activeMatchPieceId: null,
  activeFilter: 'canny',
  filterCustomImage: null,
  filterParams: {
    canny: { low: 28, high: 78, overlay: true },
    sobel: { gain: 1.4, colorByAngle: true },
    clahe: { clipLimit: 2.5 },
    hueIsolate: { targetHue: 200, hueWidth: 28, minSat: 0.2 },
    glareDetect: { lumThresh: 220, satThresh: 0.25 },
    adaptiveMask: { blockSize: 25, cBias: 8 },
    sharpen: { amount: 1.5 },
    original: { gamma: 1.0 },
  },
  cameraCallback: null,
  cameraMode: 'single',
  cameraStream: null,
};

function bufferToImageData(buf) {
  return new ImageData(new Uint8ClampedArray(buf.data), buf.width, buf.height);
}

function drawBufferToCanvas(canvas, buf) {
  if (!canvas || !buf) return;
  canvas.width = buf.width;
  canvas.height = buf.height;
  const ctx = canvas.getContext('2d');
  ctx.putImageData(bufferToImageData(buf), 0, 0);
}

async function loadFileToBuffer(file, maxDim = 960) {
  if (!file) throw new Error('No file selected');
  const fitSize = (iw, ih) => {
    let w = iw;
    let h = ih;
    if (maxDim > 0 && Math.max(w, h) > maxDim) {
      const s = maxDim / Math.max(w, h);
      w = Math.max(1, Math.round(w * s));
      h = Math.max(1, Math.round(h * s));
    }
    return { w, h };
  };

  // Prefer createImageBitmap (respects EXIF orientation on Android/iOS photos)
  if (typeof createImageBitmap === 'function') {
    try {
      const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
      const { w, h } = fitSize(bmp.width, bmp.height);
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bmp, 0, 0, w, h);
      if (typeof bmp.close === 'function') bmp.close();
      const id = ctx.getImageData(0, 0, w, h);
      return { width: w, height: h, data: new Uint8ClampedArray(id.data) };
    } catch {
      // Fall back to HTMLImageElement decoding below
    }
  }

  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      const { w, h } = fitSize(img.naturalWidth, img.naturalHeight);
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, w, h);
      const id = ctx.getImageData(0, 0, w, h);
      resolve({ width: w, height: h, data: new Uint8ClampedArray(id.data) });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Could not decode "${file.name || 'image'}". Try JPG, PNG, or WebP.`));
    };
    img.src = url;
  });
}

function getCanvasPoint(canvas, evt) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((evt.clientX - rect.left) / rect.width) * canvas.width,
    y: ((evt.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function colLabel(c) {
  let s = '';
  let n = c;
  while (n >= 0) {
    s = String.fromCharCode(65 + (n % 26)) + s;
    n = Math.floor(n / 26) - 1;
  }
  return s;
}

// --- Tabs & Theme ---
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-panel').forEach((p) => {
    p.classList.toggle('active', p.id === `panel-${tabName}`);
  });
  if (tabName === 'box') renderBoxCanvas();
  if (tabName === 'tray') renderTrayCanvas();
  if (tabName === 'match') renderMatchCanvas();
  if (tabName === 'filters') renderFilterView();
}

function initTheme() {
  $('btn-theme').addEventListener('click', () => {
    const root = document.documentElement;
    const isDark = root.getAttribute('data-theme') === 'dark' ||
      (!root.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
    root.setAttribute('data-theme', isDark ? 'light' : 'dark');
    renderBoxCanvas();
    renderTrayCanvas();
    renderMatchCanvas();
  });
}

// --- Camera Modal ---
function updateCameraLabels() {
  const titleEl = $('camera-title');
  const snapBtn = $('camera-snap');
  const doneBtn = $('camera-done');
  if (state.cameraMode === 'glare') {
    const nextCount = state.glareIsDemo || state.glareShots.length >= 4 ? 1 : state.glareShots.length + 1;
    const nextDeg = ((nextCount - 1) * 90) % 360;
    titleEl.textContent = `Glare Shot ${nextCount}/4 · Rotate tray to ${nextDeg}°`;
    snapBtn.textContent = nextCount < 4 ? 'Snap & Next Angle' : 'Snap Final Shot';
    doneBtn.style.display = !state.glareIsDemo && state.glareShots.length > 0 ? 'inline-flex' : 'none';
  } else {
    titleEl.textContent = 'Capture from Camera';
    snapBtn.textContent = 'Take Snapshot';
    doneBtn.style.display = 'none';
  }
}

function showCameraMsg(text) {
  const msg = $('camera-msg');
  if (!text) {
    msg.textContent = '';
    msg.classList.remove('show');
    return;
  }
  msg.textContent = text;
  msg.classList.add('show');
}

async function openCamera(onCapture, mode = 'single') {
  state.cameraCallback = onCapture;
  state.cameraMode = mode;
  const modal = $('camera-modal');
  const video = $('camera-video');
  const stage = $('camera-stage');
  const snapBtn = $('camera-snap');
  modal.classList.add('open');
  stage.style.display = 'block';
  snapBtn.disabled = false;
  showCameraMsg('');
  updateCameraLabels();

  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
    stage.style.display = 'none';
    snapBtn.disabled = true;
    showCameraMsg(
      'Live camera is blocked here (opening a local file:// page or sandboxed preview disables getUserMedia). Open this app over HTTPS in Chrome on Android for live rear-camera capture — or tap "Open Native Camera / Gallery" below.'
    );
    return;
  }

  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
    } catch {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    state.cameraStream = stream;
    video.srcObject = stream;
  } catch (err) {
    stage.style.display = 'none';
    snapBtn.disabled = true;
    showCameraMsg(
      `Could not start live camera (${err?.name || err?.message || 'permission denied'}). Live camera requires HTTPS and camera permission in Chrome/Android. Use "Open Native Camera / Gallery" below instead.`
    );
  }
}

function closeCamera() {
  $('camera-modal').classList.remove('open');
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((t) => t.stop());
    state.cameraStream = null;
  }
  $('camera-video').srcObject = null;
  showCameraMsg('');
}

// --- Tab 1: Glare Remover ---
function renderGlareStrip() {
  const strip = $('glare-shots-strip');
  strip.innerHTML = '';
  state.glareShots.forEach((sh, i) => {
    const slot = document.createElement('div');
    slot.className = 'shot-slot';
    const cv = document.createElement('canvas');
    drawBufferToCanvas(cv, sh.image);
    const meta = document.createElement('div');
    meta.className = 'shot-meta';
    const lbl = document.createElement('span');
    lbl.textContent = `Shot ${i + 1}`;
    const sel = document.createElement('select');
    [0, 90, 180, 270].forEach((deg) => {
      const opt = document.createElement('option');
      opt.value = String(deg);
      opt.textContent = `${deg}°`;
      if (sh.nominalDeg === deg) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.addEventListener('change', () => {
      sh.nominalDeg = Number(sel.value);
    });
    meta.append(lbl, sel);
    slot.append(cv, meta);
    strip.appendChild(slot);
  });
}

function renderGlareCanvas() {
  const canvas = $('glare-canvas');
  if (!state.glareShots.length) return;
  const before = state.glareResult ? state.glareResult.alignedFrames[0] : rotate90(state.glareShots[0].image, (360 - state.glareShots[0].nominalDeg) % 360);
  const after = state.glareResult ? state.glareResult.merged : before;
  canvas.width = before.width;
  canvas.height = before.height;
  const ctx = canvas.getContext('2d');
  const split = Number($('glare-split').value) / 100;
  const splitX = Math.round(before.width * split);

  ctx.putImageData(bufferToImageData(after), 0, 0);
  if (splitX > 0) {
    const tmp = document.createElement('canvas');
    tmp.width = before.width;
    tmp.height = before.height;
    tmp.getContext('2d').putImageData(bufferToImageData(before), 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, before.height);
    ctx.clip();
    ctx.drawImage(tmp, 0, 0);
    ctx.restore();
  }
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, before.height);
  ctx.stroke();
}

function runGlareMerge() {
  if (state.glareShots.length < 2) {
    $('glare-status').textContent = 'Add at least 2 photos to merge glare-free.';
    return;
  }
  $('glare-status').textContent = 'Registering shots & fusing...';
  const t0 = performance.now();
  const mode = $('glare-mode').value;
  const beta = Number($('glare-beta').value);
  const autoAlign = $('glare-auto-align').checked;
  const res = mergeGlareFree(state.glareShots, { mode, beta, autoAlign });
  const ms = Math.round(performance.now() - t0);
  state.glareResult = res;

  $('glare-stat-red').textContent = `${res.stats.meanGlareReduction}%`;
  $('glare-stat-align').textContent = res.stats.avgAlignmentScore.toFixed(3);
  $('glare-stat-in').textContent = `${res.stats.inputGlarePct}%`;
  $('glare-stat-out').textContent = `${res.stats.outputGlarePct}%`;
  $('glare-status').textContent = `Merged ${state.glareShots.length} shots in ${ms} ms (${mode}).`;
  $('glare-align-summary').textContent = res.alignments.slice(1).map((a, i) => `S${i + 2}(${a.nominalDeg}°): ${a.dx},${a.dy}px`).join(' · ');
  renderGlareCanvas();
}

function loadGlareDemo() {
  const base = state.boxOriginal || generateDemoBoxArtwork(480, 360);
  const { shots } = generateGlareShots(base, 4);
  state.glareShots = shots;
  state.glareIsDemo = true;
  renderGlareStrip();
  runGlareMerge();
}

// --- Tab 2: Box Reference ---
function initDefaultQuad(img) {
  state.boxQuad = [
    { x: Math.round(img.width * 0.03), y: Math.round(img.height * 0.03) },
    { x: Math.round(img.width * 0.97), y: Math.round(img.height * 0.03) },
    { x: Math.round(img.width * 0.97), y: Math.round(img.height * 0.97) },
    { x: Math.round(img.width * 0.03), y: Math.round(img.height * 0.97) },
  ];
}

function renderBoxCanvas() {
  const canvas = $('box-canvas');
  if (!state.boxImage) return;
  drawBufferToCanvas(canvas, state.boxImage);
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  $('box-dims').textContent = `${w}×${h}px · ${state.cols}×${state.rows}`;

  if ($('box-show-grid').checked) {
    const cw = w / state.cols;
    const ch = h / state.rows;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
    ctx.lineWidth = 1;
    for (let c = 1; c < state.cols; c++) {
      ctx.beginPath(); ctx.moveTo(c * cw, 0); ctx.lineTo(c * cw, h); ctx.stroke();
    }
    for (let r = 1; r < state.rows; r++) {
      ctx.beginPath(); ctx.moveTo(0, r * ch); ctx.lineTo(w, r * ch); ctx.stroke();
    }
    if (state.cols <= 12 && state.rows <= 12) {
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let r = 0; r < state.rows; r++) {
        for (let c = 0; c < state.cols; c++) {
          const lx = c * cw + 14;
          const ly = r * ch + 11;
          ctx.fillStyle = 'rgba(15, 23, 42, 0.6)';
          ctx.fillRect(lx - 12, ly - 8, 24, 16);
          ctx.fillStyle = '#fff';
          ctx.fillText(`${colLabel(c)}${r + 1}`, lx, ly);
        }
      }
    }
  }

  if ($('box-edit-quad').checked && state.boxQuad) {
    const q = state.boxQuad;
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(q[0].x, q[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(q[i].x, q[i].y);
    ctx.closePath();
    ctx.stroke();

    const labels = ['TL', 'TR', 'BR', 'BL'];
    q.forEach((pt, i) => {
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 10, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#14171c';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = '#14171c';
      ctx.font = 'bold 9px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(labels[i], pt.x, pt.y);
    });
  }
}

// --- Tab 3: Edge & Tray Scanner ---
function piecePassesFilters(p) {
  const f = state.trayFilter;
  if (f === 'corner' && p.type !== 'corner') return false;
  if (f === 'edge' && p.type !== 'edge') return false;
  if (f === 'borders' && p.type === 'interior') return false;
  if (f === 'interior' && p.type !== 'interior') return false;

  const hf = state.trayHueFilter;
  if (hf !== 'all') {
    const dc = p.dominantColor;
    if (hf === 'neutral') {
      if (dc.s >= 0.24) return false;
    } else {
      const target = Number(hf);
      let d = Math.abs(dc.h - target);
      if (d > 180) d = 360 - d;
      if (dc.s < 0.16 || d > 42) return false;
    }
  }
  return true;
}

function runTrayScan(samplePt = null) {
  if (!state.trayImage) return;
  const sens = Number($('tray-sens').value);
  const straightTol = Number($('tray-straight').value);
  const bgMode = $('tray-bgmode').value;
  const t0 = performance.now();
  const res = segmentPieces(state.trayImage, { sensitivity: sens, straightnessTol: straightTol, bgMode, samplePt });
  const ms = Math.round(performance.now() - t0);
  state.trayResult = res;

  $('tray-stat-total').textContent = String(res.counts.total);
  $('tray-stat-corners').textContent = String(res.counts.corners);
  $('tray-stat-edges').textContent = String(res.counts.edges);
  $('tray-stat-interior').textContent = String(res.counts.interior);
  let splitNote = res.splitClusters > 0 ? `; auto-split ${res.splitPieces} touching` : '';
  if (res.unsplitClusters > 0) {
    splitNote += `; ${res.unsplitClusters} solid touching pile${res.unsplitClusters > 1 ? 's' : ''} skipped`;
  }
  $('tray-status').textContent = `Scanned ${res.counts.total} pieces (${res.counts.corners} corners, ${res.counts.edges} edges${splitNote}) in ${ms} ms.`;
  $('tray-bg-mode').textContent = `bg: ${res.bgModeUsed}`;

  if (res.pieces.length && !res.pieces.some((p) => p.id === state.selectedPieceId)) {
    state.selectedPieceId = res.pieces[0].id;
  }
  renderTrayCanvas();
  renderPieceInspector();
}

function renderTrayCanvas() {
  const canvas = $('tray-canvas');
  if (!state.trayImage) return;
  drawBufferToCanvas(canvas, state.trayImage);
  if (!state.trayResult) return;

  const ctx = canvas.getContext('2d');
  const activeFilter = state.trayFilter !== 'all' || state.trayHueFilter !== 'all';

  for (const p of state.trayResult.pieces) {
    const shown = piecePassesFilters(p);
    const isSel = p.id === state.selectedPieceId;
    const stroke = p.type === 'corner' ? '#f59e0b' : p.type === 'edge' ? '#10b981' : '#94a3b8';

    ctx.save();
    if (!shown && activeFilter) {
      // Dim non-matching pieces so border/color pieces pop right off the screen
      ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
      ctx.beginPath();
      p.contour.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
      continue;
    }

    ctx.strokeStyle = isSel ? '#22d3ee' : stroke;
    ctx.fillStyle = p.type === 'corner' ? 'rgba(245, 158, 11, 0.20)' : p.type === 'edge' ? 'rgba(16, 185, 129, 0.18)' : 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = isSel ? 3.5 : 2;
    ctx.beginPath();
    p.contour.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Draw detected flat border edges in crisp cyan
    if (p.flatSegments?.length) {
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 4;
      ctx.lineCap = 'round';
      for (const seg of p.flatSegments) {
        ctx.beginPath();
        ctx.moveTo(seg.p1.x, seg.p1.y);
        ctx.lineTo(seg.p2.x, seg.p2.y);
        ctx.stroke();
      }
    }

    // Badge
    const tag = p.type === 'corner' ? 'C' : p.type === 'edge' ? 'E' : 'I';
    ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
    ctx.beginPath();
    ctx.arc(p.centroid.x, p.centroid.y, 14, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${p.id}${tag}`, p.centroid.x, p.centroid.y);
    ctx.restore();
  }
}

function renderPieceInspector() {
  const piece = state.trayResult?.pieces.find((p) => p.id === state.selectedPieceId);
  const cvCut = $('insp-cutout');
  const cvCon = $('insp-contour');
  const cCtx = cvCut.getContext('2d');
  const oCtx = cvCon.getContext('2d');
  cCtx.clearRect(0, 0, cvCut.width, cvCut.height);
  oCtx.clearRect(0, 0, cvCon.width, cvCon.height);

  if (!piece || !state.trayImage) {
    $('insp-id').textContent = 'None selected';
    $('insp-type').textContent = '—';
    $('insp-shape').textContent = '—';
    $('insp-find-box').disabled = true;
    return;
  }

  $('insp-id').textContent = `#${piece.id} (${piece.canonicalAngle}°)`;
  $('insp-type').textContent = piece.type.toUpperCase();
  $('insp-shape').textContent = piece.shapeCode;
  $('insp-find-box').disabled = false;

  // Draw straightened cutout
  const patch = extractStraightenedPiece(state.trayImage, piece, 100, -0.05);
  const tmpBuf = createBuffer(100, 100);
  for (let i = 0, p = 0; i < 10000; i++, p += 4) {
    tmpBuf.data[p] = clamp(Math.round(patch.r[i]), 0, 255);
    tmpBuf.data[p + 1] = clamp(Math.round(patch.g[i]), 0, 255);
    tmpBuf.data[p + 2] = clamp(Math.round(patch.b[i]), 0, 255);
    tmpBuf.data[p + 3] = 255;
  }
  const tCanvas = document.createElement('canvas');
  drawBufferToCanvas(tCanvas, tmpBuf);
  cCtx.drawImage(tCanvas, 0, 0, cvCut.width, cvCut.height);

  // Draw contour + detected flat edges
  const pad = 16;
  const maxD = Math.max(piece.bbox.w, piece.bbox.h, 1);
  const sc = (cvCon.width - pad * 2) / maxD;
  const ox = (cvCon.width - piece.bbox.w * sc) * 0.5 - piece.bbox.x * sc;
  const oy = (cvCon.height - piece.bbox.h * sc) * 0.5 - piece.bbox.y * sc;
  oCtx.fillStyle = '#181c22';
  oCtx.fillRect(0, 0, cvCon.width, cvCon.height);
  oCtx.strokeStyle = piece.type === 'corner' ? '#f59e0b' : piece.type === 'edge' ? '#10b981' : '#94a3b8';
  oCtx.lineWidth = 2;
  oCtx.beginPath();
  piece.contour.forEach((pt, i) => {
    const x = pt.x * sc + ox;
    const y = pt.y * sc + oy;
    if (i === 0) oCtx.moveTo(x, y); else oCtx.lineTo(x, y);
  });
  oCtx.closePath();
  oCtx.stroke();

  oCtx.strokeStyle = '#22d3ee';
  oCtx.lineWidth = 3.5;
  for (const seg of piece.flatSegments || []) {
    oCtx.beginPath();
    oCtx.moveTo(seg.p1.x * sc + ox, seg.p1.y * sc + oy);
    oCtx.lineTo(seg.p2.x * sc + ox, seg.p2.y * sc + oy);
    oCtx.stroke();
  }
}

// --- Tab 4: Piece Matcher ---
function runMatchSelected() {
  if (!state.trayImage || !state.boxImage || !state.trayResult?.pieces.length) return;
  const piece = state.trayResult.pieces.find((p) => p.id === state.selectedPieceId) || state.trayResult.pieces[0];
  const t0 = performance.now();
  const res = matchPieceToBox(state.trayImage, state.boxImage, piece, {
    cols: state.cols,
    rows: state.rows,
    useShapeConstraints: $('match-use-shape').checked,
    cropMarginPct: Number($('match-crop').value),
  });
  const ms = Math.round(performance.now() - t0);
  state.matches = [{ pieceId: piece.id, piece, assigned: res.candidates[0], ...res }];
  state.activeMatchPieceId = piece.id;
  $('match-status').textContent = `Matched piece #${piece.id} (${piece.type}).`;
  $('match-runtime').textContent = `${ms} ms`;
  renderMatchList();
  renderMatchCanvas();
}

function runBatchMatch() {
  if (!state.trayImage || !state.boxImage || !state.trayResult?.pieces.length) return;
  const t0 = performance.now();
  const results = matchAllPieces(state.trayImage, state.boxImage, state.trayResult.pieces, {
    cols: state.cols,
    rows: state.rows,
    useShapeConstraints: $('match-use-shape').checked,
    cropMarginPct: Number($('match-crop').value),
  });
  const ms = Math.round(performance.now() - t0);
  state.matches = results;
  state.activeMatchPieceId = results[0]?.pieceId || null;
  const avg = results.reduce((a, m) => a + (m.assigned?.score || 0), 0) / Math.max(1, results.length);
  $('match-status').textContent = `Batch matched ${results.length} pieces (avg score ${avg.toFixed(3)}).`;
  $('match-runtime').textContent = `${ms} ms`;
  renderMatchList();
  renderMatchCanvas();
}

function renderMatchList() {
  const list = $('match-list');
  list.innerHTML = '';
  $('match-list-count').textContent = String(state.matches.length);
  for (const m of state.matches) {
    const row = document.createElement('div');
    row.className = `match-item${m.pieceId === state.activeMatchPieceId ? ' active' : ''}`;
    const slot = m.assigned ? `${colLabel(m.assigned.col)}${m.assigned.row + 1}` : '—';
    const pct = m.assigned ? `${m.assigned.confidencePct}%` : '—';
    row.innerHTML = `<span><strong>#${m.pieceId}</strong> ${m.piece.type} <span class="mono">${m.piece.shapeCode}</span></span><span class="mono">${slot} · ${pct}</span>`;
    row.addEventListener('click', () => {
      state.activeMatchPieceId = m.pieceId;
      state.selectedPieceId = m.pieceId;
      renderMatchList();
      renderMatchCanvas();
    });
    list.appendChild(row);
  }
}

function renderMatchCanvas() {
  const canvas = $('match-canvas');
  if (!state.boxImage) return;
  drawBufferToCanvas(canvas, state.boxImage);
  const ctx = canvas.getContext('2d');
  const cw = canvas.width / state.cols;
  const ch = canvas.height / state.rows;

  const active = state.matches.find((m) => m.pieceId === state.activeMatchPieceId) || state.matches[0];

  // Optional probability heatmap overlay
  if ($('match-show-heat').checked && active?.heatmap) {
    let minV = Infinity, maxV = -Infinity;
    for (let i = 0; i < active.heatmap.length; i++) {
      if (active.heatmap[i] < minV) minV = active.heatmap[i];
      if (active.heatmap[i] > maxV) maxV = active.heatmap[i];
    }
    const span = Math.max(0.01, maxV - minV);
    for (let r = 0; r < state.rows; r++) {
      for (let c = 0; c < state.cols; c++) {
        const norm = (active.heatmap[r * state.cols + c] - minV) / span;
        ctx.fillStyle = `rgba(245, 158, 11, ${(norm * 0.65).toFixed(2)})`;
        ctx.fillRect(c * cw, r * ch, cw, ch);
      }
    }
  }

  // Subtle grid lines
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
  ctx.lineWidth = 1;
  for (let c = 1; c < state.cols; c++) { ctx.beginPath(); ctx.moveTo(c * cw, 0); ctx.lineTo(c * cw, canvas.height); ctx.stroke(); }
  for (let r = 1; r < state.rows; r++) { ctx.beginPath(); ctx.moveTo(0, r * ch); ctx.lineTo(canvas.width, r * ch); ctx.stroke(); }

  // If batch match (>1), draw faint slot numbers for every piece
  if (state.matches.length > 1) {
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const m of state.matches) {
      if (!m.assigned || m.pieceId === active?.pieceId) continue;
      const mx = m.assigned.x + m.assigned.w * 0.5;
      const my = m.assigned.y + m.assigned.h * 0.5;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
      ctx.beginPath(); ctx.arc(mx, my, 12, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.7)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = '#fff';
      ctx.fillText(String(m.pieceId), mx, my);
    }
  }

  // Draw active piece top-3 ranked candidates
  if (active?.candidates?.length) {
    const colors = ['#f59e0b', '#10b981', '#22d3ee'];
    [...active.candidates].reverse().forEach((c, revIdx) => {
      const rank = active.candidates.length - 1 - revIdx;
      ctx.strokeStyle = colors[rank] || '#22d3ee';
      ctx.lineWidth = rank === 0 ? 4 : 2.5;
      ctx.strokeRect(c.x + 2, c.y + 2, c.w - 4, c.h - 4);
      ctx.fillStyle = colors[rank] || '#22d3ee';
      ctx.fillRect(c.x + 2, c.y + 2, 24, 18);
      ctx.fillStyle = '#14171c';
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(`#${rank + 1}`, c.x + 14, c.y + 11);
    });

    const top = active.candidates[0];
    $('match-active-slot').textContent = `${colLabel(top.col)}${top.row + 1} (R${top.row + 1}C${top.col + 1})`;
    $('match-turn-text').textContent = `Turn ${top.totalRotationNeededDeg}° CW`;
    $('match-conf-text').textContent = `Score ${top.score.toFixed(3)} · ${top.confidencePct}% · ${active.distinctiveness}`;
    $('match-compass-needle').setAttribute('transform', `rotate(${top.totalRotationNeededDeg} 20 20)`);

    const warn = $('match-warning');
    if (active.distinctiveness === 'low') {
      warn.style.display = 'block';
      warn.textContent = 'Low distinctiveness (flat sky/water/solid color). Check the #2 and #3 spots and verify physical cut shape.';
    } else {
      warn.style.display = 'none';
    }

    // Side-by-side rotated piece vs matched box crop
    const rotCv = $('match-piece-rot');
    const cropCv = $('match-box-crop');
    const patch = extractStraightenedPiece(state.trayImage, active.piece, 100, 0);
    const pBuf = createBuffer(100, 100);
    for (let i = 0, p = 0; i < 10000; i++, p += 4) {
      pBuf.data[p] = clamp(Math.round(patch.r[i]), 0, 255);
      pBuf.data[p + 1] = clamp(Math.round(patch.g[i]), 0, 255);
      pBuf.data[p + 2] = clamp(Math.round(patch.b[i]), 0, 255);
      pBuf.data[p + 3] = 255;
    }
    const turned = rotate90(pBuf, top.rotDeg);
    drawBufferToCanvas(rotCv, turned);

    const tmpBox = document.createElement('canvas');
    drawBufferToCanvas(tmpBox, state.boxImage);
    const bCtx = cropCv.getContext('2d');
    bCtx.clearRect(0, 0, cropCv.width, cropCv.height);
    bCtx.drawImage(tmpBox, top.x, top.y, top.w, top.h, 0, 0, cropCv.width, cropCv.height);
  }
}

// --- Tab 5: Filter Lab ---
function getFilterSourceImage() {
  const src = $('filter-source').value;
  if (src === 'glare' && state.glareResult) return state.glareResult.glareFree;
  if (src === 'glare1' && state.glareShots.length) return state.glareShots[0].image;
  if (src === 'tray' && state.trayImage) return state.trayImage;
  if (src === 'custom' && state.filterCustomImage) return state.filterCustomImage;
  return state.boxImage;
}

function buildFilterParamUI() {
  const box = $('filter-params-box');
  box.innerHTML = '';
  const f = state.activeFilter;
  const p = state.filterParams[f];

  const addRange = (label, key, min, max, step) => {
    const lbl = document.createElement('label');
    lbl.className = 'control-label';
    const valSpan = document.createElement('span');
    valSpan.className = 'val mono';
    valSpan.textContent = String(p[key]);
    lbl.append(label, valSpan);
    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(p[key]);
    input.addEventListener('input', () => {
      p[key] = Number(input.value);
      valSpan.textContent = String(p[key]);
      renderFilterView();
    });
    box.append(lbl, input);
  };

  const addCheck = (label, key) => {
    const lbl = document.createElement('label');
    lbl.className = 'check-row';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = Boolean(p[key]);
    input.addEventListener('change', () => { p[key] = input.checked; renderFilterView(); });
    lbl.append(input, label);
    box.appendChild(lbl);
  };

  if (f === 'canny') {
    addRange('Low Threshold', 'low', 5, 100, 1);
    addRange('High Threshold', 'high', 20, 200, 1);
    addCheck('Overlay cyan edges on photo', 'overlay');
  } else if (f === 'sobel') {
    addRange('Edge Gain', 'gain', 0.5, 3.5, 0.1);
    addCheck('Color edges by angle', 'colorByAngle');
  } else if (f === 'clahe') {
    addRange('Clip Limit', 'clipLimit', 1.0, 6.0, 0.2);
  } else if (f === 'hueIsolate') {
    addRange('Target Hue (°)', 'targetHue', 0, 359, 1);
    addRange('Hue Tolerance (±°)', 'hueWidth', 8, 90, 1);
    addRange('Min Saturation', 'minSat', 0.05, 0.6, 0.05);
  } else if (f === 'glareDetect') {
    addRange('Luminance Threshold', 'lumThresh', 160, 250, 2);
    addRange('Max Saturation', 'satThresh', 0.05, 0.5, 0.02);
  } else if (f === 'adaptiveMask') {
    addRange('Window Size (px)', 'blockSize', 9, 61, 2);
    addRange('Bias Offset', 'cBias', -15, 25, 1);
  } else if (f === 'sharpen') {
    addRange('Sharpen Amount', 'amount', 0.4, 3.5, 0.1);
  } else if (f === 'original') {
    addRange('Gamma', 'gamma', 0.4, 2.2, 0.1);
  }
}

function renderFilterView() {
  const src = getFilterSourceImage();
  if (!src) return;
  const t0 = performance.now();
  const filtered = applyFilter(src, state.activeFilter, state.filterParams[state.activeFilter]);
  const ms = Math.round(performance.now() - t0);
  $('filter-meta').textContent = filtered.meta?.glarePct !== undefined
    ? `${filtered.meta.glarePct}% glare · ${ms} ms`
    : `${ms} ms`;

  const canvas = $('filter-canvas');
  canvas.width = src.width;
  canvas.height = src.height;
  const ctx = canvas.getContext('2d');
  const split = Number($('filter-split').value) / 100;
  const splitX = Math.round(src.width * split);

  ctx.putImageData(bufferToImageData(src), 0, 0);
  if (splitX > 0) {
    const tmp = document.createElement('canvas');
    drawBufferToCanvas(tmp, filtered);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, src.height);
    ctx.clip();
    ctx.drawImage(tmp, 0, 0);
    ctx.restore();
  }
  if (split > 0 && split < 1) {
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, src.height);
    ctx.stroke();
  }
}

// --- Full Demo Init ---
function loadFullDemo() {
  const box = generateDemoBoxArtwork(480, 360);
  state.boxOriginal = box;
  state.boxImage = box;
  state.cols = 4;
  state.rows = 4;
  $('box-cols').value = '4';
  $('box-rows').value = '4';
  initDefaultQuad(box);

  const { shots } = generateGlareShots(box, 4);
  state.glareShots = shots;
  state.glareIsDemo = true;
  renderGlareStrip();
  runGlareMerge();

  const { trayImg } = generateDemoTray(box, 4, 4, 42);
  state.trayImage = trayImg;
  $('tray-sens').value = '34';
  $('tray-sens-val').textContent = '34';
  runTrayScan();
  runBatchMatch();
  buildFilterParamUI();
  renderFilterView();
  renderBoxCanvas();
}

// --- Shared Photo Helpers ---
function resetGlareStats() {
  $('glare-stat-red').textContent = '—';
  $('glare-stat-align').textContent = '—';
  $('glare-stat-in').textContent = '—';
  $('glare-stat-out').textContent = '—';
  $('glare-align-summary').textContent = '';
}

function appendGlareShot(buf, label = '') {
  if (state.glareIsDemo || state.glareShots.length >= 4) {
    state.glareShots = [];
    state.glareResult = null;
    state.glareIsDemo = false;
    resetGlareStats();
  }
  const deg = (state.glareShots.length * 90) % 360;
  state.glareShots.push({ image: buf, nominalDeg: deg, label: label || `Shot ${state.glareShots.length + 1}` });
  renderGlareStrip();
  if (state.glareShots.length >= 2) {
    runGlareMerge();
  } else {
    renderGlareCanvas();
    $('glare-status').textContent = 'Loaded 1/4 real shots — add or snap 1–3 more angles (90°, 180°, 270°) to merge.';
  }
}

async function handleGlareFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => !f.type || f.type.startsWith('image/')).slice(0, 4);
  if (!files.length) return;
  try {
    if (files.length >= 2) {
      $('glare-status').textContent = `Decoding ${files.length} photos...`;
      const loaded = [];
      for (let i = 0; i < files.length; i++) {
        const buf = await loadFileToBuffer(files[i], 720);
        loaded.push({ image: buf, nominalDeg: (i * 90) % 360, label: files[i].name });
      }
      state.glareShots = loaded;
      state.glareIsDemo = false;
      state.glareResult = null;
      renderGlareStrip();
      runGlareMerge();
    } else {
      $('glare-status').textContent = `Decoding "${files[0].name || 'photo'}"...`;
      const buf = await loadFileToBuffer(files[0], 720);
      appendGlareShot(buf, files[0].name);
    }
  } catch (err) {
    $('glare-status').textContent = `Photo error: ${err?.message || err}`;
  }
}

async function handleBoxFile(file) {
  if (!file) return;
  try {
    const buf = await loadFileToBuffer(file, 960);
    state.boxOriginal = buf;
    state.boxImage = buf;
    initDefaultQuad(buf);
    $('box-status').textContent = `Loaded "${file.name || 'box photo'}" (${buf.width}×${buf.height}px).`;
    renderBoxCanvas();
  } catch (err) {
    $('box-status').textContent = `Photo error: ${err?.message || err}`;
  }
}

async function handleTrayFile(file) {
  if (!file) return;
  try {
    const buf = await loadFileToBuffer(file, 1000);
    state.trayImage = buf;
    runTrayScan();
  } catch (err) {
    $('tray-status').textContent = `Photo error: ${err?.message || err}`;
  }
}

async function handleFilterFile(file) {
  if (!file) return;
  try {
    state.filterCustomImage = await loadFileToBuffer(file, 800);
    $('filter-source').value = 'custom';
    renderFilterView();
  } catch (err) {
    $('filter-meta').textContent = `Error: ${err?.message || err}`;
  }
}

function wireDropzone(elId, onFiles) {
  const el = $(elId);
  if (!el) return;
  el.addEventListener('dragover', (e) => {
    e.preventDefault();
    el.classList.add('drop-active');
  });
  el.addEventListener('dragleave', () => el.classList.remove('drop-active'));
  el.addEventListener('drop', (e) => {
    e.preventDefault();
    el.classList.remove('drop-active');
    if (e.dataTransfer?.files?.length) onFiles(e.dataTransfer.files);
  });
}

function triggerFileInput(inputId) {
  const input = $(inputId);
  if (!input) return;
  input.value = '';
  input.click();
}

// --- Bind Events ---
function bindEvents() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  $('btn-load-demo').addEventListener('click', loadFullDemo);
  $('glare-demo-btn').addEventListener('click', loadGlareDemo);
  $('glare-add-btn').addEventListener('click', () => triggerFileInput('glare-upload'));
  $('glare-clear-btn').addEventListener('click', () => {
    state.glareShots = [];
    state.glareResult = null;
    state.glareIsDemo = false;
    resetGlareStats();
    renderGlareStrip();
    const cv = $('glare-canvas');
    cv.getContext('2d').clearRect(0, 0, cv.width, cv.height);
    $('glare-status').textContent = 'Shots cleared. Add or snap 2–4 photos to merge glare-free.';
  });
  $('glare-merge-btn').addEventListener('click', runGlareMerge);
  $('glare-split').addEventListener('input', renderGlareCanvas);
  $('glare-mode').addEventListener('change', runGlareMerge);
  $('glare-auto-align').addEventListener('change', runGlareMerge);
  $('glare-beta').addEventListener('input', () => {
    $('glare-beta-val').textContent = $('glare-beta').value;
  });
  $('glare-beta').addEventListener('change', runGlareMerge);

  $('glare-upload').addEventListener('change', async (e) => {
    await handleGlareFiles(e.target.files);
    e.target.value = '';
  });

  $('glare-camera-btn').addEventListener('click', () => {
    openCamera((buf) => {
      appendGlareShot(buf);
    }, 'glare');
  });

  $('glare-send-box').addEventListener('click', () => {
    if (!state.glareResult) return;
    state.boxOriginal = state.glareResult.glareFree;
    state.boxImage = state.glareResult.glareFree;
    initDefaultQuad(state.boxImage);
    switchTab('box');
  });

  $('glare-send-tray').addEventListener('click', () => {
    if (!state.glareResult) return;
    state.trayImage = state.glareResult.glareFree;
    switchTab('tray');
    runTrayScan();
  });

  // Box Reference
  $('box-add-btn').addEventListener('click', () => triggerFileInput('box-upload'));
  $('box-upload').addEventListener('change', async (e) => {
    await handleBoxFile(e.target.files?.[0]);
    e.target.value = '';
  });
  $('box-camera-btn').addEventListener('click', () => {
    openCamera((buf) => {
      state.boxOriginal = buf;
      state.boxImage = buf;
      initDefaultQuad(buf);
      $('box-status').textContent = `Captured box photo (${buf.width}×${buf.height}px).`;
      renderBoxCanvas();
    }, 'single');
  });
  $('box-skew-demo-btn').addEventListener('click', () => {
    const base = generateDemoBoxArtwork(360, 270);
    const quad = [{ x: 56, y: 28 }, { x: 422, y: 46 }, { x: 448, y: 320 }, { x: 26, y: 298 }];
    const skewed = warpIntoQuad(base, quad, 480, 360);
    state.boxOriginal = skewed;
    state.boxImage = skewed;
    state.boxQuad = autoDetectFrame(skewed);
    $('box-status').textContent = 'Skewed box loaded with auto-detected corners. Click Apply Unwarp!';
    renderBoxCanvas();
  });
  $('box-autodetect-btn').addEventListener('click', () => {
    if (!state.boxImage) return;
    state.boxQuad = autoDetectFrame(state.boxImage);
    renderBoxCanvas();
  });
  $('box-unwarp-btn').addEventListener('click', () => {
    if (!state.boxImage || !state.boxQuad) return;
    const unw = warpPerspective(state.boxImage, state.boxQuad, 480, Math.round(480 * (state.rows / state.cols)));
    state.boxImage = unw;
    initDefaultQuad(unw);
    $('box-status').textContent = `Perspective rectified to ${unw.width}×${unw.height}px.`;
    renderBoxCanvas();
  });
  $('box-reset-btn').addEventListener('click', () => {
    if (!state.boxOriginal) return;
    state.boxImage = state.boxOriginal;
    initDefaultQuad(state.boxImage);
    renderBoxCanvas();
  });
  $('box-cols').addEventListener('change', () => { state.cols = clamp(Number($('box-cols').value) || 4, 2, 60); renderBoxCanvas(); });
  $('box-rows').addEventListener('change', () => { state.rows = clamp(Number($('box-rows').value) || 4, 2, 60); renderBoxCanvas(); });
  $('box-show-grid').addEventListener('change', renderBoxCanvas);
  $('box-edit-quad').addEventListener('change', renderBoxCanvas);
  document.querySelectorAll('.preset-grid').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.cols = Number(btn.dataset.cols);
      state.rows = Number(btn.dataset.rows);
      $('box-cols').value = String(state.cols);
      $('box-rows').value = String(state.rows);
      renderBoxCanvas();
    });
  });

  // Draggable 4-corner handles
  const boxCv = $('box-canvas');
  boxCv.addEventListener('pointerdown', (e) => {
    if (!$('box-edit-quad').checked || !state.boxQuad) return;
    const pt = getCanvasPoint(boxCv, e);
    let best = -1, bd = 26;
    state.boxQuad.forEach((q, i) => {
      const d = Math.hypot(q.x - pt.x, q.y - pt.y);
      if (d < bd) { bd = d; best = i; }
    });
    if (best >= 0) {
      state.dragCornerIdx = best;
      boxCv.setPointerCapture(e.pointerId);
    }
  });
  boxCv.addEventListener('pointermove', (e) => {
    if (state.dragCornerIdx < 0 || !state.boxQuad) return;
    const pt = getCanvasPoint(boxCv, e);
    state.boxQuad[state.dragCornerIdx] = {
      x: clamp(Math.round(pt.x), 0, boxCv.width - 1),
      y: clamp(Math.round(pt.y), 0, boxCv.height - 1),
    };
    renderBoxCanvas();
  });
  boxCv.addEventListener('pointerup', () => { state.dragCornerIdx = -1; });

  // Tray Scanner
  $('tray-add-btn').addEventListener('click', () => triggerFileInput('tray-upload'));
  $('tray-upload').addEventListener('change', async (e) => {
    await handleTrayFile(e.target.files?.[0]);
    e.target.value = '';
  });
  $('tray-camera-btn').addEventListener('click', () => {
    openCamera((buf) => { state.trayImage = buf; runTrayScan(); }, 'single');
  });
  $('tray-scan-btn').addEventListener('click', () => runTrayScan());
  $('tray-sens').addEventListener('input', () => { $('tray-sens-val').textContent = $('tray-sens').value; });
  $('tray-straight').addEventListener('input', () => { $('tray-straight-val').textContent = Number($('tray-straight').value).toFixed(3); });
  $('tray-bgmode').addEventListener('change', () => runTrayScan());
  $('tray-sample-bg-btn').addEventListener('click', () => {
    state.sampleBgActive = !state.sampleBgActive;
    $('tray-sample-bg-btn').classList.toggle('btn-primary', state.sampleBgActive);
    $('tray-status').textContent = state.sampleBgActive ? 'Tap an empty spot on the table to sample background color.' : 'Background sampling cancelled.';
  });

  document.querySelectorAll('[data-pfilter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-pfilter]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.trayFilter = btn.dataset.pfilter;
      renderTrayCanvas();
    });
  });

  document.querySelectorAll('#tray-color-swatches .swatch-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#tray-color-swatches .swatch-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.trayHueFilter = btn.dataset.hue;
      renderTrayCanvas();
    });
  });

  $('tray-canvas').addEventListener('click', (e) => {
    if (!state.trayImage) return;
    const pt = getCanvasPoint($('tray-canvas'), e);
    if (state.sampleBgActive) {
      state.sampleBgActive = false;
      $('tray-sample-bg-btn').classList.remove('btn-primary');
      runTrayScan(pt);
      return;
    }
    if (!state.trayResult) return;
    let best = null, bd = 60;
    for (const p of state.trayResult.pieces) {
      const d = Math.hypot(p.centroid.x - pt.x, p.centroid.y - pt.y);
      if (d < bd) { bd = d; best = p; }
    }
    if (best) {
      state.selectedPieceId = best.id;
      renderTrayCanvas();
      renderPieceInspector();
    }
  });

  $('insp-find-box').addEventListener('click', () => {
    switchTab('match');
    runMatchSelected();
  });

  // Matcher
  $('match-selected-btn').addEventListener('click', runMatchSelected);
  $('match-all-btn').addEventListener('click', runBatchMatch);
  $('match-single-btn').addEventListener('click', () => triggerFileInput('match-single-upload'));
  $('match-use-shape').addEventListener('change', () => {
    if (state.matches.length > 1) runBatchMatch(); else runMatchSelected();
  });
  $('match-show-heat').addEventListener('change', renderMatchCanvas);
  $('match-crop').addEventListener('input', () => { $('match-crop-val').textContent = `${$('match-crop').value}%`; });
  $('match-crop').addEventListener('change', () => {
    if (state.matches.length > 1) runBatchMatch(); else runMatchSelected();
  });
  $('match-single-upload').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    try {
      state.trayImage = await loadFileToBuffer(f, 800);
      runTrayScan();
      if (state.trayResult?.pieces.length) {
        state.selectedPieceId = state.trayResult.pieces[0].id;
        runMatchSelected();
      }
    } catch (err) {
      $('match-status').textContent = `Photo error: ${err?.message || err}`;
    }
  });

  // Filters
  $('filter-source').addEventListener('change', renderFilterView);
  $('filter-split').addEventListener('input', renderFilterView);
  $('filter-add-btn').addEventListener('click', () => triggerFileInput('filter-upload'));
  $('filter-upload').addEventListener('change', async (e) => {
    await handleFilterFile(e.target.files?.[0]);
    e.target.value = '';
  });
  document.querySelectorAll('#filter-pills .pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#filter-pills .pill').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeFilter = btn.dataset.filter;
      buildFilterParamUI();
      renderFilterView();
    });
  });
  $('filter-canvas').addEventListener('click', (e) => {
    if (state.activeFilter !== 'hueIsolate') return;
    const src = getFilterSourceImage();
    if (!src) return;
    const pt = getCanvasPoint($('filter-canvas'), e);
    const x = clamp(Math.round(pt.x), 0, src.width - 1);
    const y = clamp(Math.round(pt.y), 0, src.height - 1);
    const p = (y * src.width + x) * 4;
    const { h } = rgbToHsv(src.data[p], src.data[p + 1], src.data[p + 2]);
    state.filterParams.hueIsolate.targetHue = Math.round(h);
    buildFilterParamUI();
    renderFilterView();
  });

  // Drag & drop on canvas zones
  wireDropzone('glare-dropzone', handleGlareFiles);
  wireDropzone('box-dropzone', (files) => handleBoxFile(files[0]));
  wireDropzone('tray-dropzone', (files) => handleTrayFile(files[0]));
  wireDropzone('filter-dropzone', (files) => handleFilterFile(files[0]));

  // Global clipboard paste routed to active tab
  window.addEventListener('paste', (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imgItem = items.find((it) => it.type && it.type.startsWith('image/'));
    if (!imgItem) return;
    const file = imgItem.getAsFile();
    if (!file) return;
    if (state.activeTab === 'glare') handleGlareFiles([file]);
    else if (state.activeTab === 'box') handleBoxFile(file);
    else if (state.activeTab === 'tray' || state.activeTab === 'match') handleTrayFile(file);
    else if (state.activeTab === 'filters') handleFilterFile(file);
  });

  // Camera modal
  $('camera-close').addEventListener('click', closeCamera);
  $('camera-done').addEventListener('click', closeCamera);
  $('camera-native-btn').addEventListener('click', () => triggerFileInput('camera-native-input'));
  $('camera-native-input').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    try {
      const buf = await loadFileToBuffer(f, state.cameraMode === 'glare' ? 720 : 1000);
      const cb = state.cameraCallback;
      if (state.cameraMode === 'glare') {
        if (cb) cb(buf);
        updateCameraLabels();
        if (state.glareShots.length >= 4) closeCamera();
      } else {
        closeCamera();
        if (cb) cb(buf);
      }
    } catch (err) {
      showCameraMsg(`Photo error: ${err?.message || err}`);
    }
  });
  $('camera-snap').addEventListener('click', () => {
    const v = $('camera-video');
    if (!v.videoWidth) return;
    const c = document.createElement('canvas');
    const sc = Math.min(1, (state.cameraMode === 'glare' ? 720 : 1000) / Math.max(v.videoWidth, v.videoHeight));
    c.width = Math.round(v.videoWidth * sc);
    c.height = Math.round(v.videoHeight * sc);
    const ctx = c.getContext('2d');
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(v, 0, 0, c.width, c.height);
    const id = ctx.getImageData(0, 0, c.width, c.height);
    const buf = { width: c.width, height: c.height, data: new Uint8ClampedArray(id.data) };
    const cb = state.cameraCallback;
    if (state.cameraMode === 'glare') {
      if (cb) cb(buf);
      updateCameraLabels();
      if (state.glareShots.length >= 4) closeCamera();
    } else {
      closeCamera();
      if (cb) cb(buf);
    }
  });
}

// Register offline service worker (safe on http/https; skipped on file://)
if ('serviceWorker' in navigator && /^https?:/.test(location.protocol)) {
  navigator.serviceWorker.register('./sw.js').catch(() => {});
}

initTheme();
bindEvents();
loadFullDemo();
