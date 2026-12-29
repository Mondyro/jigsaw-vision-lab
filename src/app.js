import { clamp, createBuffer, cropBuffer, rgbToHsv, rotate90 } from './core/imgutils.js';
import {
  autoDetectFrame,
  estimateGridDimensions,
  estimateGridFromBorderCount,
  warpIntoQuad,
  warpPerspective,
} from './core/rectify.js';
import { analyzeGlareRisk, mergeGlareFree } from './core/glare.js';
import { applyFilter } from './core/filters.js';
import { segmentPieces } from './core/segment.js';
import {
  extractStraightenedPiece,
  findPiecesForBoxSlot,
  matchAllPieces,
  matchPieceToBox,
} from './core/matcher.js';
import { generateDemoBoxArtwork, generateDemoTray, generateGlareShots } from './core/demo.js';

const $ = (id) => document.getElementById(id);

const state = {
  activeTab: 'glare',
  glareShots: [],
  glareIsDemo: true,
  glareResult: null,
  glareReturnTarget: null, // null | 'box' | 'tray' | 'new-tray'

  boxOriginal: null,
  boxImage: null,
  boxIsDemo: true,
  boxQuad: null,
  boxGlareRisk: null,
  boxTotalPieces: 16,
  dragCornerIdx: -1,
  cols: 4,
  rows: 4,

  // Multi-shot piece bank (synced into state.trayImage / state.trayResult for active tray)
  trays: [],
  activeTrayId: null,
  nextTrayNum: 1,
  trayImage: null,
  trayResult: null,
  trayFilter: 'all',
  trayHueFilter: 'all',
  hidePlaced: false,
  sampleBgActive: false,
  cropMode: false,
  cropDragStart: null,
  cropDragCurr: null,
  selectedPieceId: null,

  // Matcher state
  matchMode: 'p2b', // 'p2b' | 'b2p'
  matches: [],
  activeMatchPieceId: null,
  singlePieceImg: null,
  singlePieceSeg: null,
  reverseSearch: null,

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
  cameraGlareTimer: null,

  wizardType: null, // null | 'box' | 'tray' | 'finder'
  wizardStep: 1,
  wizardNewTrayName: '',
  wizardAddNewTray: true,
};

// --- Helpers ---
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
      // Fallback to HTMLImageElement decoding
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
    x: ((evt.clientX - rect.left) / Math.max(1, rect.width)) * canvas.width,
    y: ((evt.clientY - rect.top) / Math.max(1, rect.height)) * canvas.height,
  };
}

function colLabel(c) {
  let s = '';
  let n = c;
  do {
    s = String.fromCharCode(65 + (n % 26)) + s;
    n = Math.floor(n / 26) - 1;
  } while (n >= 0);
  return s;
}

function getActiveTray() {
  const tray = state.trays.find((t) => t.id === state.activeTrayId) || state.trays[0] || null;
  if (tray) {
    state.activeTrayId = tray.id;
    state.trayImage = tray.image;
    state.trayResult = tray.result;
  } else {
    state.trayImage = null;
    state.trayResult = null;
  }
  return tray;
}

function getAllActiveTrayEntries() {
  const useAll = $('match-all-trays') ? $('match-all-trays').checked : true;
  const list = useAll ? state.trays : (getActiveTray() ? [getActiveTray()] : []);
  return list
    .filter((t) => t && t.image && t.result && t.result.pieces.length)
    .map((t) => ({
      trayId: t.id,
      trayName: t.name,
      trayImg: t.image,
      pieces: t.result.pieces.filter((p) => !t.placedIds.has(p.id) && !t.excludedIds.has(p.id)),
    }))
    .filter((e) => e.pieces.length > 0);
}

function updateWizardBadges() {
  const boxBadge = $('wiz-badge-box');
  if (boxBadge) {
    boxBadge.textContent = `${state.boxIsDemo ? 'Demo' : 'Box'} · ${state.cols}×${state.rows}`;
  }
  let totalPcs = 0;
  let totalPlaced = 0;
  let totalBorders = 0;
  for (const t of state.trays) {
    if (!t.result) continue;
    for (const p of t.result.pieces) {
      if (t.excludedIds.has(p.id)) continue;
      totalPcs++;
      if (t.placedIds.has(p.id)) totalPlaced++;
      else if (p.type !== 'interior') totalBorders++;
    }
  }
  const traysBadge = $('wiz-badge-trays');
  if (traysBadge) {
    const left = Math.max(0, totalPcs - totalPlaced);
    traysBadge.textContent = `${state.trays.length} tray${state.trays.length === 1 ? '' : 's'} · ${left} pcs`;
  }
  const bBadge = $('wiz-badge-borders');
  if (bBadge) {
    bBadge.textContent = `${totalBorders} C+E left`;
  }
}

// --- Tabs & Theme ---
function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `panel-${tabName}`);
  });
  if (tabName === 'box') renderBoxCanvas();
  if (tabName === 'tray') { renderTrayBankBar(); renderTrayCanvas(); renderPieceInspector(); }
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

// --- Glare Advisor Banners ---
function renderGlareBanner(elId, risk, targetType = null) {
  const el = $(elId);
  if (!el) return;
  if (!risk) {
    el.style.display = 'none';
    el.innerHTML = '';
    return;
  }
  el.style.display = 'flex';
  el.className = `glare-banner level-${risk.level}`;
  el.innerHTML = '';

  const textWrap = document.createElement('div');
  textWrap.className = 'glare-banner-text';
  const strong = document.createElement('strong');
  strong.textContent = risk.headline;
  const sub = document.createElement('span');
  sub.textContent = risk.advice;
  textWrap.append(strong, sub);
  el.appendChild(textWrap);

  if (risk.recommendRotated && targetType) {
    const fixBtn = document.createElement('button');
    fixBtn.type = 'button';
    fixBtn.className = 'btn btn-primary btn-sm';
    fixBtn.textContent = `Fix Glare (Add ${risk.recommendedShots >= 4 ? '3' : '1'} Rotated Shot${risk.recommendedShots >= 4 ? 's' : ''}) →`;
    fixBtn.addEventListener('click', () => startAntiGlareFromTarget(targetType));
    el.appendChild(fixBtn);
  }
}

function startAntiGlareFromTarget(targetType) {
  let srcBuf = null;
  if (targetType === 'box') {
    srcBuf = state.boxOriginal || state.boxImage;
  } else if (targetType === 'tray' || targetType === 'new-tray') {
    const active = getActiveTray();
    srcBuf = active ? active.originalImage : state.trayImage;
  }
  if (!srcBuf) return;

  state.glareShots = [{ image: srcBuf, nominalDeg: 0, label: `${targetType === 'box' ? 'Box' : 'Tray'} 0°` }];
  state.glareIsDemo = false;
  state.glareResult = null;
  state.glareReturnTarget = targetType;
  resetGlareStats();
  renderGlareStrip();
  renderGlareCanvas();
  updateGlareReturnButton();
  $('glare-status').textContent = 'Loaded shot 1/4 (0°). Add or snap 1–3 rotated shots (90°, 180°, 270°) to remove glare.';
  renderGlareBanner('glare-advisor', analyzeGlareRisk(srcBuf), null);
  closeWizard();
  switchTab('glare');
}

function updateGlareReturnButton() {
  const btn = $('glare-return-btn');
  if (!btn) return;
  if (state.glareReturnTarget && state.glareResult) {
    btn.style.display = 'inline-flex';
    btn.textContent = state.glareReturnTarget === 'box'
      ? 'Use Merged Photo in Box Reference →'
      : 'Use Merged Photo in Piece Tray →';
  } else {
    btn.style.display = 'none';
  }
}

// --- Camera Modal + Live Glare Meter ---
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
  } else if (state.cameraMode === 'piece') {
    titleEl.textContent = 'Snap 1 Mystery Piece (Close-Up)';
    snapBtn.textContent = 'Snap & Find on Box';
    doneBtn.style.display = 'none';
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

function stopCameraGlareMeter() {
  if (state.cameraGlareTimer) {
    clearInterval(state.cameraGlareTimer);
    state.cameraGlareTimer = null;
  }
}

function startCameraGlareMeter() {
  stopCameraGlareMeter();
  const badge = $('camera-glare-badge');
  const video = $('camera-video');
  if (!badge || !video) return;
  badge.className = 'camera-glare-badge';
  badge.textContent = 'Checking glare…';

  const scratch = document.createElement('canvas');
  scratch.width = 160;
  scratch.height = 120;
  const sctx = scratch.getContext('2d', { willReadFrequently: true });

  state.cameraGlareTimer = setInterval(() => {
    if (!state.cameraStream || !video.videoWidth || !video.videoHeight) return;
    const sc = 160 / Math.max(video.videoWidth, video.videoHeight);
    const w = Math.max(16, Math.round(video.videoWidth * sc));
    const h = Math.max(16, Math.round(video.videoHeight * sc));
    scratch.width = w;
    scratch.height = h;
    sctx.drawImage(video, 0, 0, w, h);
    const id = sctx.getImageData(0, 0, w, h);
    const risk = analyzeGlareRisk({ width: w, height: h, data: new Uint8ClampedArray(id.data) }, { maxDim: 160 });
    badge.className = `camera-glare-badge level-${risk.level}`;
    if (risk.level === 'high') {
      badge.textContent = `Heavy glare (${risk.glarePct}%) — rotate shot advised`;
    } else if (risk.level === 'moderate') {
      badge.textContent = `Sheen (${risk.glarePct}%) — angle shot helps`;
    } else {
      badge.textContent = 'Clean light — 1 shot OK';
    }
  }, 550);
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
    startCameraGlareMeter();
  } catch (err) {
    stage.style.display = 'none';
    snapBtn.disabled = true;
    showCameraMsg(
      `Could not start live camera (${err?.name || err?.message || 'permission denied'}). Live camera requires HTTPS and camera permission in Chrome/Android. Use "Open Native Camera / Gallery" below instead.`
    );
  }
}

function closeCamera() {
  stopCameraGlareMeter();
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
  const perspective = $('glare-perspective')?.checked ? 'auto' : false;
  const res = mergeGlareFree(state.glareShots, { mode, beta, autoAlign, perspective });
  const ms = Math.round(performance.now() - t0);
  state.glareResult = res;

  $('glare-stat-red').textContent = `${res.stats.meanGlareReduction}%`;
  $('glare-stat-align').textContent = res.stats.avgAlignmentScore.toFixed(3);
  $('glare-stat-in').textContent = `${res.stats.inputGlarePct}%`;
  $('glare-stat-out').textContent = `${res.stats.outputGlarePct}%`;
  $('glare-status').textContent = `Merged ${state.glareShots.length} shots in ${ms} ms (${mode}).`;
  $('glare-align-summary').textContent = res.alignments
    .slice(1)
    .map((a, i) => `S${i + 2}(${a.nominalDeg}°${a.alignType === 'perspective' ? '·P' : ''}): ${a.dx},${a.dy}px`)
    .join(' · ');

  const postRisk = analyzeGlareRisk(res.glareFree);
  if (res.stats.meanGlareReduction >= 40) {
    renderGlareBanner('glare-advisor', {
      level: 'low',
      recommendRotated: false,
      headline: `Glare reduced ${res.stats.meanGlareReduction}%`,
      advice: `Output residual view-dependent glare: ${res.stats.outputGlarePct}%. Ready to send to Box Reference or Piece Tray.`,
    }, null);
  } else {
    renderGlareBanner('glare-advisor', postRisk, null);
  }
  updateGlareReturnButton();
  renderGlareCanvas();
}

function loadGlareDemo() {
  const base = state.boxOriginal || generateDemoBoxArtwork(480, 360);
  const { shots } = generateGlareShots(base, 4);
  state.glareShots = shots;
  state.glareIsDemo = true;
  state.glareReturnTarget = null;
  renderGlareStrip();
  runGlareMerge();
}

// --- Tab 2: Box Reference & Auto Grid Estimator ---
function initDefaultQuad(img) {
  state.boxQuad = [
    { x: Math.round(img.width * 0.03), y: Math.round(img.height * 0.03) },
    { x: Math.round(img.width * 0.97), y: Math.round(img.height * 0.03) },
    { x: Math.round(img.width * 0.97), y: Math.round(img.height * 0.97) },
    { x: Math.round(img.width * 0.03), y: Math.round(img.height * 0.97) },
  ];
}

function getBoxAspectSize() {
  if (state.boxImage) return { w: state.boxImage.width, h: state.boxImage.height };
  return { w: 480, h: 360 };
}

function renderGridSuggestions(cands, applyFirst = false) {
  const row = $('box-grid-suggestions');
  if (!row) return;
  row.innerHTML = '';
  if (!cands || !cands.length) return;

  if (applyFirst) {
    state.cols = cands[0].cols;
    state.rows = cands[0].rows;
    $('box-cols').value = String(state.cols);
    $('box-rows').value = String(state.rows);
    renderBoxCanvas();
    updateWizardBadges();
  }

  cands.forEach((cand) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `pill${cand.cols === state.cols && cand.rows === state.rows ? ' active' : ''}`;
    btn.textContent = `${cand.cols}×${cand.rows} (${cand.actualPieces})`;
    btn.addEventListener('click', () => {
      state.cols = cand.cols;
      state.rows = cand.rows;
      $('box-cols').value = String(state.cols);
      $('box-rows').value = String(state.rows);
      renderGridSuggestions(cands, false);
      renderBoxCanvas();
      updateWizardBadges();
    });
    row.appendChild(btn);
  });
}

function estimateGridFromTotalPieces(total, applyFirst = true) {
  const n = clamp(Math.round(Number(total) || 16), 4, 6000);
  state.boxTotalPieces = n;
  const input = $('box-total-pieces');
  if (input) input.value = String(n);
  const { w, h } = getBoxAspectSize();
  const cands = estimateGridDimensions(n, w, h);
  renderGridSuggestions(cands, applyFirst);
  return cands;
}

function setBoxImage(buf, { isDemo = false, autoDetect = false, statusText = '' } = {}) {
  state.boxOriginal = buf;
  state.boxImage = buf;
  state.boxIsDemo = isDemo;
  state.boxQuad = autoDetect ? autoDetectFrame(buf) : null;
  if (!state.boxQuad) initDefaultQuad(buf);
  state.boxGlareRisk = isDemo ? null : analyzeGlareRisk(buf);
  renderGlareBanner('box-glare-banner', state.boxGlareRisk, 'box');
  if (statusText) $('box-status').textContent = statusText;
  estimateGridFromTotalPieces(state.boxTotalPieces, false);
  renderBoxCanvas();
  updateWizardBadges();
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

function unwarpCurrentBox() {
  if (!state.boxImage || !state.boxQuad) return null;
  const q = state.boxQuad;
  const topW = Math.hypot(q[1].x - q[0].x, q[1].y - q[0].y);
  const botW = Math.hypot(q[2].x - q[3].x, q[2].y - q[3].y);
  const leftH = Math.hypot(q[3].x - q[0].x, q[3].y - q[0].y);
  const rightH = Math.hypot(q[2].x - q[1].x, q[2].y - q[1].y);
  const estAspect = clamp(((topW + botW) * 0.5) / Math.max(1, (leftH + rightH) * 0.5), 0.35, 3.0);
  const outW = 600;
  const outH = Math.max(180, Math.round(outW / estAspect));
  const unw = warpPerspective(state.boxImage, q, outW, outH);
  state.boxImage = unw;
  initDefaultQuad(unw);
  state.boxGlareRisk = state.boxIsDemo ? null : analyzeGlareRisk(unw);
  renderGlareBanner('box-glare-banner', state.boxGlareRisk, 'box');
  // Re-estimate grid aspect suggestions after straightening
  estimateGridFromTotalPieces(state.boxTotalPieces, !state.boxIsDemo);
  $('box-status').textContent = `Perspective rectified to ${unw.width}×${unw.height}px.`;
  renderBoxCanvas();
  return unw;
}

// --- Tab 3: Multi-Shot Piece Bank, Crop, Edge & Tray Scanner ---
function addOrReplaceTray(buf, name = '', { addNew = false, autoSwitch = true, isDemo = false } = {}) {
  const risk = isDemo ? null : analyzeGlareRisk(buf);
  let tray = null;

  if (!addNew && state.trays.length > 0 && state.activeTrayId) {
    tray = state.trays.find((t) => t.id === state.activeTrayId);
  }
  if (!tray || addNew) {
    const id = `tray-${Date.now()}-${state.nextTrayNum}`;
    const label = name || (isDemo ? 'Demo Tray' : `Tray ${state.nextTrayNum}`);
    state.nextTrayNum++;
    tray = {
      id,
      name: label,
      isDemo,
      originalImage: buf,
      image: buf,
      cropRect: null,
      result: null,
      glareRisk: risk,
      placedIds: new Set(),
      excludedIds: new Set(),
    };
    state.trays.push(tray);
  } else {
    tray.name = name || tray.name;
    tray.isDemo = isDemo;
    tray.originalImage = buf;
    tray.image = buf;
    tray.cropRect = null;
    tray.result = null;
    tray.glareRisk = risk;
    tray.placedIds.clear();
    tray.excludedIds.clear();
  }

  if (autoSwitch) {
    state.activeTrayId = tray.id;
    state.trayImage = tray.image;
    state.trayResult = tray.result;
    state.cropMode = false;
    state.cropDragStart = null;
    state.cropDragCurr = null;
    syncCropButtons();
  }

  runTrayScan(null, tray);
  renderTrayBankBar();
  updateWizardBadges();
  return tray;
}

function renderTrayBankBar() {
  const bar = $('tray-bank-bar');
  if (!bar) return;
  bar.innerHTML = '';

  let totalActive = 0;
  for (const t of state.trays) {
    const activeCount = t.result
      ? t.result.pieces.filter((p) => !t.placedIds.has(p.id) && !t.excludedIds.has(p.id)).length
      : 0;
    totalActive += activeCount;

    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = `tray-chip${t.id === state.activeTrayId ? ' active' : ''}`;
    chip.dataset.trayId = t.id;
    const text = document.createElement('span');
    text.textContent = `${t.name} (${activeCount})`;
    chip.appendChild(text);

    if (state.trays.length > 1) {
      const del = document.createElement('span');
      del.className = 'tray-chip-del';
      del.textContent = '×';
      del.title = `Remove ${t.name}`;
      del.addEventListener('click', (e) => {
        e.stopPropagation();
        state.trays = state.trays.filter((x) => x.id !== t.id);
        if (state.activeTrayId === t.id) {
          state.activeTrayId = state.trays[0]?.id || null;
        }
        getActiveTray();
        renderTrayBankBar();
        syncCropButtons();
        renderTrayStatsAndStatus();
        renderTrayCanvas();
        renderPieceInspector();
        updateWizardBadges();
      });
      chip.appendChild(del);
    }

    chip.addEventListener('click', () => {
      state.activeTrayId = t.id;
      state.cropMode = false;
      getActiveTray();
      renderTrayBankBar();
      syncCropButtons();
      renderGlareBanner('tray-glare-banner', t.glareRisk, 'tray');
      renderTrayStatsAndStatus();
      renderTrayCanvas();
      renderPieceInspector();
    });
    bar.appendChild(chip);
  }

  const addBtn = document.createElement('button');
  addBtn.type = 'button';
  addBtn.id = 'tray-bank-add-btn';
  addBtn.className = 'btn btn-sm';
  addBtn.textContent = '+ Add Tray';
  addBtn.addEventListener('click', () => openWizard('tray'));
  bar.appendChild(addBtn);

  const meta = document.createElement('span');
  meta.className = 'tray-bank-meta';
  meta.textContent = `${totalActive} active across ${state.trays.length} tray${state.trays.length === 1 ? '' : 's'}`;
  bar.appendChild(meta);
}

function syncCropButtons() {
  const active = getActiveTray();
  const cropBtn = $('tray-crop-btn');
  const resetBtn = $('tray-crop-reset-btn');
  const wrap = $('tray-dropzone');
  if (cropBtn) cropBtn.classList.toggle('btn-primary', state.cropMode);
  if (resetBtn) resetBtn.style.display = active && active.cropRect ? 'inline-flex' : 'none';
  if (wrap) wrap.classList.toggle('crop-active', state.cropMode);
}

function piecePassesFilters(p, tray) {
  if (tray?.excludedIds.has(p.id)) return false;
  if (state.hidePlaced && tray?.placedIds.has(p.id)) return false;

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

function renderTrayStatsAndStatus(ms = null) {
  const tray = getActiveTray();
  const restoreBtn = $('tray-restore-ignored');
  if (!tray || !tray.result) {
    $('tray-stat-total').textContent = '0';
    $('tray-stat-corners').textContent = '0';
    $('tray-stat-edges').textContent = '0';
    $('tray-stat-interior').textContent = '0';
    if (restoreBtn) restoreBtn.style.display = 'none';
    return;
  }
  const activePieces = tray.result.pieces.filter((p) => !tray.excludedIds.has(p.id));
  const cCount = activePieces.filter((p) => p.type === 'corner').length;
  const eCount = activePieces.filter((p) => p.type === 'edge').length;
  const iCount = activePieces.filter((p) => p.type === 'interior').length;
  $('tray-stat-total').textContent = String(activePieces.length);
  $('tray-stat-corners').textContent = String(cCount);
  $('tray-stat-edges').textContent = String(eCount);
  $('tray-stat-interior').textContent = String(iCount);
  $('tray-bg-mode').textContent = `bg: ${tray.result.bgModeUsed}`;

  if (restoreBtn) {
    restoreBtn.style.display = tray.excludedIds.size > 0 ? 'inline-flex' : 'none';
    restoreBtn.textContent = `Restore ignored (${tray.excludedIds.size})`;
  }

  if (ms !== null) {
    let splitNote = tray.result.splitClusters > 0 ? `; auto-split ${tray.result.splitPieces} touching` : '';
    if (tray.result.unsplitClusters > 0) {
      splitNote += `; ${tray.result.unsplitClusters} solid touching pile${tray.result.unsplitClusters > 1 ? 's' : ''} skipped`;
    }
    $('tray-status').textContent = `Scanned ${activePieces.length} pieces (${cCount} corners, ${eCount} edges${splitNote}) in ${ms} ms.`;
  }
}

function runTrayScan(samplePt = null, targetTray = null) {
  const tray = targetTray || getActiveTray();
  if (!tray || !tray.image) return;
  const sens = Number($('tray-sens').value);
  const straightTol = Number($('tray-straight').value);
  const bgMode = $('tray-bgmode').value;
  const t0 = performance.now();
  const res = segmentPieces(tray.image, { sensitivity: sens, straightnessTol: straightTol, bgMode, samplePt });
  const ms = Math.round(performance.now() - t0);
  tray.result = res;
  tray.placedIds.clear();
  tray.excludedIds.clear();

  if (tray.id === state.activeTrayId) {
    state.trayImage = tray.image;
    state.trayResult = res;
    if (res.pieces.length && !res.pieces.some((p) => p.id === state.selectedPieceId)) {
      state.selectedPieceId = res.pieces[0].id;
    }
    renderGlareBanner('tray-glare-banner', tray.glareRisk, 'tray');
    renderTrayStatsAndStatus(ms);
    renderTrayCanvas();
    renderPieceInspector();
  }
  renderTrayBankBar();
  updateWizardBadges();
}

function renderTrayCanvas() {
  const canvas = $('tray-canvas');
  const tray = getActiveTray();
  if (!tray || !tray.image) return;
  drawBufferToCanvas(canvas, tray.image);

  const ctx = canvas.getContext('2d');
  if (tray.result) {
    const activeFilter = state.trayFilter !== 'all' || state.trayHueFilter !== 'all';

    for (const p of tray.result.pieces) {
      if (tray.excludedIds.has(p.id)) continue;
      const isPlaced = tray.placedIds.has(p.id);
      if (state.hidePlaced && isPlaced) continue;

      const shown = piecePassesFilters(p, tray);
      const isSel = p.id === state.selectedPieceId;
      const stroke = isPlaced ? '#059669' : p.type === 'corner' ? '#f59e0b' : p.type === 'edge' ? '#10b981' : '#94a3b8';

      ctx.save();
      if (!shown && activeFilter) {
        ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
        ctx.beginPath();
        p.contour.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
        ctx.closePath();
        ctx.fill();
        ctx.restore();
        continue;
      }

      if (isPlaced) ctx.globalAlpha = 0.42;

      ctx.strokeStyle = isSel ? '#22d3ee' : stroke;
      ctx.fillStyle = isPlaced
        ? 'rgba(5, 150, 105, 0.16)'
        : p.type === 'corner'
          ? 'rgba(245, 158, 11, 0.20)'
          : p.type === 'edge'
            ? 'rgba(16, 185, 129, 0.18)'
            : 'rgba(148, 163, 184, 0.08)';
      ctx.lineWidth = isSel ? 3.5 : 2;
      ctx.beginPath();
      p.contour.forEach((pt, i) => (i === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      if (p.flatSegments?.length && !isPlaced) {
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

      const tag = isPlaced ? '✓' : p.type === 'corner' ? 'C' : p.type === 'edge' ? 'E' : 'I';
      ctx.fillStyle = isPlaced ? 'rgba(5, 150, 105, 0.92)' : 'rgba(15, 23, 42, 0.86)';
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
      ctx.fillText(isPlaced ? '✓' : `${p.id}${tag}`, p.centroid.x, p.centroid.y);
      ctx.restore();
    }
  }

  // Interactive crop drag overlay
  if (state.cropMode && state.cropDragStart && state.cropDragCurr) {
    const x = Math.min(state.cropDragStart.x, state.cropDragCurr.x);
    const y = Math.min(state.cropDragStart.y, state.cropDragCurr.y);
    const w = Math.abs(state.cropDragCurr.x - state.cropDragStart.x);
    const h = Math.abs(state.cropDragCurr.y - state.cropDragStart.y);
    ctx.save();
    ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
    ctx.fillRect(0, 0, canvas.width, y);
    ctx.fillRect(0, y + h, canvas.width, canvas.height - (y + h));
    ctx.fillRect(0, y, x, h);
    ctx.fillRect(x + w, y, canvas.width - (x + w), h);
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 3;
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }
}

function renderPieceInspector() {
  const tray = getActiveTray();
  const piece = tray?.result?.pieces.find((p) => p.id === state.selectedPieceId && !tray.excludedIds.has(p.id));
  const cvCut = $('insp-cutout');
  const cvCon = $('insp-contour');
  const cCtx = cvCut.getContext('2d');
  const oCtx = cvCon.getContext('2d');
  cCtx.clearRect(0, 0, cvCut.width, cvCut.height);
  oCtx.clearRect(0, 0, cvCon.width, cvCon.height);

  const placedBtn = $('insp-placed-btn');
  const exclBtn = $('insp-exclude-btn');

  if (!piece || !tray?.image) {
    $('insp-id').textContent = 'None selected';
    $('insp-type').textContent = '—';
    $('insp-shape').textContent = '—';
    $('insp-find-box').disabled = true;
    if (placedBtn) { placedBtn.disabled = true; placedBtn.textContent = 'Mark Placed ✓'; }
    if (exclBtn) exclBtn.disabled = true;
    return;
  }

  const isPlaced = tray.placedIds.has(piece.id);
  $('insp-id').textContent = `#${piece.id} (${piece.canonicalAngle}°)`;
  $('insp-type').textContent = isPlaced ? `${piece.type.toUpperCase()} · PLACED` : piece.type.toUpperCase();
  $('insp-shape').textContent = piece.shapeCode;
  $('insp-find-box').disabled = false;
  if (placedBtn) {
    placedBtn.disabled = false;
    placedBtn.textContent = isPlaced ? 'Unmark Placed' : 'Mark Placed ✓';
  }
  if (exclBtn) exclBtn.disabled = false;

  const patch = extractStraightenedPiece(tray.image, piece, 100, -0.05);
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

// --- Tab 4: Piece Matcher & Reverse Box Search ---
function setMatchMode(mode) {
  state.matchMode = mode;
  $('match-mode-p2b')?.classList.toggle('active', mode === 'p2b');
  $('match-mode-b2p')?.classList.toggle('active', mode === 'b2p');
  const revBlock = $('reverse-results-block');
  if (revBlock) revBlock.style.display = mode === 'b2p' ? 'flex' : 'none';
  if (mode === 'b2p') {
    $('match-status').textContent = 'Tap any grid cell on the box to find matching pieces across your trays.';
  }
  renderMatchCanvas();
}

function drawRotatedPieceThumb(canvas, srcImg, piece, rotDeg, size = 48) {
  canvas.width = size;
  canvas.height = size;
  const patch = extractStraightenedPiece(srcImg, piece, size, 0);
  const pBuf = createBuffer(size, size);
  for (let i = 0, p = 0; i < size * size; i++, p += 4) {
    pBuf.data[p] = clamp(Math.round(patch.r[i]), 0, 255);
    pBuf.data[p + 1] = clamp(Math.round(patch.g[i]), 0, 255);
    pBuf.data[p + 2] = clamp(Math.round(patch.b[i]), 0, 255);
    pBuf.data[p + 3] = 255;
  }
  drawBufferToCanvas(canvas, rotate90(pBuf, rotDeg));
}

function runMatchSelected() {
  const tray = getActiveTray();
  if (!tray || !tray.image || !state.boxImage || !tray.result?.pieces.length) return;
  const piece = tray.result.pieces.find((p) => p.id === state.selectedPieceId) || tray.result.pieces[0];
  const t0 = performance.now();
  const res = matchPieceToBox(tray.image, state.boxImage, piece, {
    cols: state.cols,
    rows: state.rows,
    useShapeConstraints: $('match-use-shape').checked,
    cropMarginPct: Number($('match-crop').value),
  });
  const ms = Math.round(performance.now() - t0);
  state.matchMode = 'p2b';
  $('match-mode-p2b')?.classList.add('active');
  $('match-mode-b2p')?.classList.remove('active');
  if ($('reverse-results-block')) $('reverse-results-block').style.display = 'none';
  state.matches = [{ pieceId: piece.id, piece, trayId: tray.id, trayName: tray.name, sourceImg: tray.image, assigned: res.candidates[0], ...res }];
  state.activeMatchPieceId = piece.id;
  $('match-status').textContent = `Matched ${tray.name} #${piece.id} (${piece.type}).`;
  $('match-runtime').textContent = `${ms} ms`;
  renderMatchList();
  renderMatchCanvas();
}

function runBatchMatch() {
  const tray = getActiveTray();
  if (!tray || !tray.image || !state.boxImage || !tray.result?.pieces.length) return;
  const eligible = tray.result.pieces.filter((p) => !tray.placedIds.has(p.id) && !tray.excludedIds.has(p.id));
  if (!eligible.length) {
    $('match-status').textContent = 'No unplaced pieces left in this tray.';
    return;
  }
  const t0 = performance.now();
  const results = matchAllPieces(tray.image, state.boxImage, eligible, {
    cols: state.cols,
    rows: state.rows,
    useShapeConstraints: $('match-use-shape').checked,
    cropMarginPct: Number($('match-crop').value),
  });
  const ms = Math.round(performance.now() - t0);
  state.matches = results.map((r) => ({ ...r, trayId: tray.id, trayName: tray.name, sourceImg: tray.image }));
  state.activeMatchPieceId = results[0]?.pieceId || null;
  const avg = results.reduce((a, m) => a + (m.assigned?.score || 0), 0) / Math.max(1, results.length);
  $('match-status').textContent = `Batch matched ${results.length} pieces in ${tray.name} (avg score ${avg.toFixed(3)}).`;
  $('match-runtime').textContent = `${ms} ms`;
  renderMatchList();
  renderMatchCanvas();
}

function handleSinglePieceBuffer(buf) {
  if (!buf || !state.boxImage) return;
  state.singlePieceImg = buf;
  const t0 = performance.now();
  const seg = segmentPieces(buf, { sensitivity: Number($('tray-sens').value) || 34, bgMode: 'auto' });
  state.singlePieceSeg = seg;
  if (!seg.pieces.length) {
    $('match-status').textContent = 'Could not isolate a piece — place 1 piece centered on a plain contrasting surface.';
    return;
  }
  // Pick the largest centered piece
  const cx = buf.width * 0.5;
  const cy = buf.height * 0.5;
  const piece = [...seg.pieces].sort((a, b) => {
    const da = Math.hypot(a.centroid.x - cx, a.centroid.y - cy) - a.area * 0.02;
    const db = Math.hypot(b.centroid.x - cx, b.centroid.y - cy) - b.area * 0.02;
    return da - db;
  })[0];
  const res = matchPieceToBox(buf, state.boxImage, piece, {
    cols: state.cols,
    rows: state.rows,
    useShapeConstraints: $('match-use-shape').checked,
    cropMarginPct: Number($('match-crop').value),
  });
  const ms = Math.round(performance.now() - t0);
  state.matchMode = 'p2b';
  $('match-mode-p2b')?.classList.add('active');
  $('match-mode-b2p')?.classList.remove('active');
  if ($('reverse-results-block')) $('reverse-results-block').style.display = 'none';
  state.matches = [{ pieceId: piece.id, piece, trayId: null, trayName: '1-Piece Snap', sourceImg: buf, assigned: res.candidates[0], ...res }];
  state.activeMatchPieceId = piece.id;
  switchTab('match');
  $('match-status').textContent = `1-Piece lookup (${piece.type}, ${piece.shapeCode}) — saved trays untouched.`;
  $('match-runtime').textContent = `${ms} ms`;
  renderMatchList();
  renderMatchCanvas();
}

function runReverseBoxSearch(row, col) {
  if (!state.boxImage) return;
  const entries = getAllActiveTrayEntries();
  if (!entries.length) {
    $('match-status').textContent = 'Add at least 1 tray with pieces first to search by box location.';
    return;
  }
  const t0 = performance.now();
  const rev = findPiecesForBoxSlot(entries, state.boxImage, row, col, {
    cols: state.cols,
    rows: state.rows,
    useShapeConstraints: $('match-use-shape').checked,
    cropMarginPct: Number($('match-crop').value),
    limit: 8,
  });
  const ms = Math.round(performance.now() - t0);
  state.reverseSearch = rev;
  const slotStr = `${colLabel(rev.col)}${rev.row + 1}`;
  $('reverse-slot-label').textContent = `${slotStr} (R${rev.row + 1}C${rev.col + 1})`;
  $('match-status').textContent = `Found ${rev.results.length} candidates for ${slotStr} across ${entries.length} tray${entries.length === 1 ? '' : 's'}.`;
  $('match-runtime').textContent = `${ms} ms`;
  renderReverseResults();
  renderMatchCanvas();
}

function renderReverseResults() {
  const list = $('reverse-results');
  if (!list) return;
  list.innerHTML = '';
  const rev = state.reverseSearch;
  if (!rev || !rev.results.length) {
    list.innerHTML = '<div style="font-size:12px;color:var(--muted);">No unplaced candidate pieces found.</div>';
    return;
  }

  for (const item of rev.results) {
    const card = document.createElement('div');
    card.className = 'reverse-card';
    const cv = document.createElement('canvas');
    drawRotatedPieceThumb(cv, item.trayImg, item.piece, item.rotDeg, 48);

    const info = document.createElement('div');
    info.className = 'reverse-card-info';
    info.innerHTML = `<strong>${item.trayName} #${item.pieceId}</strong> · ${item.piece.type}<br/><span class="mono">${item.piece.shapeCode} · Turn ${item.totalRotationNeededDeg}° CW · ${item.confidencePct}%</span>`;

    const actions = document.createElement('div');
    actions.className = 'reverse-card-actions';

    const showBtn = document.createElement('button');
    showBtn.type = 'button';
    showBtn.className = 'btn btn-sm';
    showBtn.textContent = 'Show on Tray';
    showBtn.addEventListener('click', () => {
      state.activeTrayId = item.trayId;
      state.selectedPieceId = item.pieceId;
      state.trayFilter = 'all';
      state.trayHueFilter = 'all';
      document.querySelectorAll('[data-pfilter]').forEach((b) => b.classList.toggle('active', b.dataset.pfilter === 'all'));
      getActiveTray();
      switchTab('tray');
    });

    const placedBtn = document.createElement('button');
    placedBtn.type = 'button';
    placedBtn.className = 'btn btn-subtle btn-sm';
    placedBtn.textContent = 'Placed ✓';
    placedBtn.addEventListener('click', () => {
      const tray = state.trays.find((t) => t.id === item.trayId);
      if (tray) {
        tray.placedIds.add(item.pieceId);
        renderTrayBankBar();
        updateWizardBadges();
        runReverseBoxSearch(rev.row, rev.col);
      }
    });

    actions.append(showBtn, placedBtn);
    card.append(cv, info, actions);
    list.appendChild(card);
  }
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
      if (m.trayId === state.activeTrayId) state.selectedPieceId = m.pieceId;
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

  if (state.matchMode === 'p2b' && $('match-show-heat').checked && active?.heatmap) {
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

  ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
  ctx.lineWidth = 1;
  for (let c = 1; c < state.cols; c++) { ctx.beginPath(); ctx.moveTo(c * cw, 0); ctx.lineTo(c * cw, canvas.height); ctx.stroke(); }
  for (let r = 1; r < state.rows; r++) { ctx.beginPath(); ctx.moveTo(0, r * ch); ctx.lineTo(canvas.width, r * ch); ctx.stroke(); }

  if (state.matchMode === 'b2p' && state.reverseSearch?.cellRect) {
    const cr = state.reverseSearch.cellRect;
    ctx.strokeStyle = '#22d3ee';
    ctx.fillStyle = 'rgba(34, 211, 238, 0.22)';
    ctx.lineWidth = 4;
    ctx.fillRect(cr.x, cr.y, cr.w, cr.h);
    ctx.strokeRect(cr.x + 2, cr.y + 2, cr.w - 4, cr.h - 4);
    return;
  }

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

    const srcImg = active.sourceImg || state.trayImage;
    if (srcImg) {
      drawRotatedPieceThumb($('match-piece-rot'), srcImg, active.piece, top.rotDeg, 120);
    }

    const cropCv = $('match-box-crop');
    const tmpBox = document.createElement('canvas');
    drawBufferToCanvas(tmpBox, state.boxImage);
    const bCtx = cropCv.getContext('2d');
    bCtx.clearRect(0, 0, cropCv.width, cropCv.height);
    bCtx.drawImage(tmpBox, top.x, top.y, top.w, top.h, 0, 0, cropCv.width, cropCv.height);
  }
}

// --- Guided Mini-Wizards ---
function openWizard(type, step = 1) {
  state.wizardType = type;
  state.wizardStep = step;
  if (type === 'tray' && step === 1) {
    state.wizardNewTrayName = `Tray ${state.nextTrayNum}`;
    state.wizardAddNewTray = true;
  }
  $('wizard-modal').classList.add('open');
  renderWizard();
}

function closeWizard() {
  state.wizardType = null;
  $('wizard-modal').classList.remove('open');
}

function renderWizard() {
  const titleEl = $('wizard-title');
  const stepEl = $('wizard-step-label');
  const body = $('wizard-body');
  if (!state.wizardType || !body) return;
  body.innerHTML = '';

  const addGlareNotice = (risk, targetType) => {
    if (!risk) return;
    const div = document.createElement('div');
    div.className = `glare-banner level-${risk.level}`;
    const txt = document.createElement('div');
    txt.className = 'glare-banner-text';
    txt.innerHTML = `<strong>${risk.headline}</strong><span>${risk.advice}</span>`;
    div.appendChild(txt);
    if (risk.recommendRotated) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-primary btn-sm';
      btn.textContent = 'Fix Glare →';
      btn.addEventListener('click', () => startAntiGlareFromTarget(targetType));
      div.appendChild(btn);
    }
    body.appendChild(div);
  };

  if (state.wizardType === 'box') {
    titleEl.textContent = 'Box Setup Wizard';
    stepEl.textContent = `Step ${state.wizardStep} of 3`;

    if (state.wizardStep === 1) {
      const p = document.createElement('p');
      p.textContent = 'Take or upload a clear photo of the puzzle box lid (or finished image). The app will automatically check for glare.';
      body.appendChild(p);
      const btns = document.createElement('div');
      btns.className = 'btn-group';
      const camBtn = document.createElement('button');
      camBtn.type = 'button';
      camBtn.className = 'btn btn-primary';
      camBtn.textContent = 'Take Box Photo (Camera)';
      camBtn.addEventListener('click', () => {
        openCamera((buf) => {
          setBoxImage(buf, { isDemo: false, autoDetect: true, statusText: `Captured box photo (${buf.width}×${buf.height}px).` });
          state.wizardStep = 2;
          renderWizard();
        }, 'single');
      });
      const upBtn = document.createElement('button');
      upBtn.type = 'button';
      upBtn.className = 'btn';
      upBtn.textContent = 'Upload Box Photo';
      const localBoxFile = document.createElement('input');
      localBoxFile.type = 'file';
      localBoxFile.accept = 'image/*';
      localBoxFile.className = 'offscreen-file';
      localBoxFile.addEventListener('change', async (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        try {
          const buf = await loadFileToBuffer(f, 960);
          setBoxImage(buf, { isDemo: false, autoDetect: true, statusText: `Loaded "${f.name || 'box photo'}" (${buf.width}×${buf.height}px) — auto-detected corners.` });
          state.wizardStep = 2;
          renderWizard();
        } catch (err) {
          p.textContent = `Photo error: ${err?.message || err}`;
        }
      });
      upBtn.addEventListener('click', () => { localBoxFile.value = ''; localBoxFile.click(); });
      btns.append(camBtn, upBtn, localBoxFile);
      body.appendChild(btns);
      if (state.boxGlareRisk) addGlareNotice(state.boxGlareRisk, 'box');
      const actions = document.createElement('div');
      actions.className = 'wizard-actions';
      const skip = document.createElement('button');
      skip.type = 'button';
      skip.className = 'btn btn-subtle btn-sm';
      skip.textContent = 'Use current box →';
      skip.addEventListener('click', () => { state.wizardStep = 2; renderWizard(); });
      actions.appendChild(skip);
      body.appendChild(actions);
    } else if (state.wizardStep === 2) {
      const p = document.createElement('p');
      p.textContent = 'Corners were auto-detected. Straighten the box image before estimating the grid, or fine-tune corners on the Box tab.';
      body.appendChild(p);
      addGlareNotice(state.boxGlareRisk, 'box');
      const cv = document.createElement('canvas');
      cv.className = 'wizard-preview-cv';
      if (state.boxImage) {
        drawBufferToCanvas(cv, state.boxImage);
        if (state.boxQuad) {
          const ctx = cv.getContext('2d');
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 4;
          ctx.beginPath();
          ctx.moveTo(state.boxQuad[0].x, state.boxQuad[0].y);
          for (let i = 1; i < 4; i++) ctx.lineTo(state.boxQuad[i].x, state.boxQuad[i].y);
          ctx.closePath();
          ctx.stroke();
        }
      }
      body.appendChild(cv);
      const actions = document.createElement('div');
      actions.className = 'wizard-actions';
      const adjust = document.createElement('button');
      adjust.type = 'button';
      adjust.className = 'btn btn-sm';
      adjust.textContent = 'Drag Corners Manually';
      adjust.addEventListener('click', () => { closeWizard(); switchTab('box'); });
      const unwarp = document.createElement('button');
      unwarp.type = 'button';
      unwarp.className = 'btn btn-primary btn-sm';
      unwarp.textContent = 'Apply Unwarp & Next →';
      unwarp.addEventListener('click', () => {
        unwarpCurrentBox();
        state.wizardStep = 3;
        renderWizard();
      });
      actions.append(adjust, unwarp);
      body.appendChild(actions);
    } else {
      const p = document.createElement('p');
      p.textContent = 'No need to count rows & columns! Tap the total piece count printed on the box — we estimate the grid from your straightened box shape:';
      body.appendChild(p);
      const presets = document.createElement('div');
      presets.className = 'pill-row';
      [16, 100, 300, 500, 1000, 1500].forEach((n) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `pill${state.boxTotalPieces === n ? ' active' : ''}`;
        b.textContent = `${n} pc`;
        b.addEventListener('click', () => {
          estimateGridFromTotalPieces(n, true);
          renderWizard();
        });
        presets.appendChild(b);
      });
      body.appendChild(presets);

      const { w, h } = getBoxAspectSize();
      const cands = estimateGridDimensions(state.boxTotalPieces, w, h);
      const sugLbl = document.createElement('div');
      sugLbl.style.cssText = 'font-size:12px;color:var(--muted);';
      sugLbl.textContent = `Best grids for ${state.boxTotalPieces} pieces (${w}×${h}px box):`;
      body.appendChild(sugLbl);
      const sugRow = document.createElement('div');
      sugRow.className = 'pill-row';
      cands.forEach((c) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `pill${c.cols === state.cols && c.rows === state.rows ? ' active' : ''}`;
        b.textContent = `${c.cols}×${c.rows} (${c.actualPieces})`;
        b.addEventListener('click', () => {
          state.cols = c.cols;
          state.rows = c.rows;
          $('box-cols').value = String(state.cols);
          $('box-rows').value = String(state.rows);
          renderBoxCanvas();
          updateWizardBadges();
          renderWizard();
        });
        sugRow.appendChild(b);
      });
      body.appendChild(sugRow);

      const actions = document.createElement('div');
      actions.className = 'wizard-actions';
      const back = document.createElement('button');
      back.type = 'button';
      back.className = 'btn btn-sm';
      back.textContent = '← Back';
      back.addEventListener('click', () => { state.wizardStep = 2; renderWizard(); });
      const done = document.createElement('button');
      done.type = 'button';
      done.className = 'btn btn-primary btn-sm';
      done.textContent = 'Done → Add Piece Tray';
      done.addEventListener('click', () => openWizard('tray', 1));
      actions.append(back, done);
      body.appendChild(actions);
    }
  } else if (state.wizardType === 'tray') {
    titleEl.textContent = 'Add Piece Tray Wizard';
    stepEl.textContent = `Step ${state.wizardStep} of 3`;

    if (state.wizardStep === 1) {
      const tip = document.createElement('div');
      tip.className = 'tip-note';
      tip.innerHTML = '<strong>Best results:</strong> Spread <strong>20–40 pieces</strong> with small gaps on a solid contrasting mat. You can save as many trays as you like!';
      body.appendChild(tip);

      const nameLbl = document.createElement('label');
      nameLbl.className = 'control-label';
      nameLbl.textContent = 'Tray Name';
      const nameInp = document.createElement('input');
      nameInp.type = 'text';
      nameInp.value = state.wizardNewTrayName || `Tray ${state.nextTrayNum}`;
      nameInp.addEventListener('input', () => { state.wizardNewTrayName = nameInp.value.trim(); });
      body.append(nameLbl, nameInp);

      const btns = document.createElement('div');
      btns.className = 'btn-group';
      const camBtn = document.createElement('button');
      camBtn.type = 'button';
      camBtn.className = 'btn btn-primary';
      camBtn.textContent = 'Snap Tray (Camera)';
      camBtn.addEventListener('click', () => {
        openCamera((buf) => {
          addOrReplaceTray(buf, nameInp.value.trim() || `Tray ${state.nextTrayNum}`, { addNew: true });
          state.wizardStep = 2;
          renderWizard();
        }, 'single');
      });
      const upBtn = document.createElement('button');
      upBtn.type = 'button';
      upBtn.className = 'btn';
      upBtn.textContent = 'Upload Tray Photo';
      const localFile = document.createElement('input');
      localFile.type = 'file';
      localFile.accept = 'image/*';
      localFile.className = 'offscreen-file';
      localFile.addEventListener('change', async (e) => {
        const f = e.target.files?.[0];
        if (!f) return;
        try {
          const buf = await loadFileToBuffer(f, 1000);
          addOrReplaceTray(buf, nameInp.value.trim() || `Tray ${state.nextTrayNum}`, { addNew: true });
          state.wizardStep = 2;
          renderWizard();
        } catch (err) {
          tip.textContent = `Photo error: ${err?.message || err}`;
        }
      });
      upBtn.addEventListener('click', () => { localFile.value = ''; localFile.click(); });
      btns.append(camBtn, upBtn, localFile);
      body.appendChild(btns);
    } else if (state.wizardStep === 2) {
      const tray = getActiveTray();
      addGlareNotice(tray?.glareRisk, 'tray');
      const p = document.createElement('p');
      p.textContent = tray?.result
        ? `Scanned ${tray.result.counts.total} pieces (${tray.result.counts.corners} corners, ${tray.result.counts.edges} edges) in "${tray.name}". If table clutter or bezels are in frame, crop first.`
        : 'Preview your tray photo.';
      body.appendChild(p);
      if (tray?.image) {
        const cv = document.createElement('canvas');
        cv.className = 'wizard-preview-cv';
        drawBufferToCanvas(cv, tray.image);
        body.appendChild(cv);
      }
      const actions = document.createElement('div');
      actions.className = 'wizard-actions';
      const crop = document.createElement('button');
      crop.type = 'button';
      crop.className = 'btn btn-sm';
      crop.textContent = 'Crop Playfield First →';
      crop.addEventListener('click', () => {
        closeWizard();
        switchTab('tray');
        state.cropMode = true;
        syncCropButtons();
        $('tray-status').textContent = 'Drag a rectangle over the puzzle pieces to crop out bezels or clutter.';
      });
      const next = document.createElement('button');
      next.type = 'button';
      next.className = 'btn btn-primary btn-sm';
      next.textContent = 'Looks Good →';
      next.addEventListener('click', () => { state.wizardStep = 3; renderWizard(); });
      actions.append(crop, next);
      body.appendChild(actions);
    } else {
      const tray = getActiveTray();
      const c = tray?.result?.counts || { total: 0, corners: 0, edges: 0, interior: 0 };
      const p = document.createElement('p');
      p.innerHTML = `<strong>${tray?.name || 'Tray'} saved!</strong> Found <strong>${c.total}</strong> pieces — <strong>${c.corners} corners</strong>, <strong>${c.edges} edges</strong>, and ${c.interior} interior.`;
      body.appendChild(p);
      const grid = document.createElement('div');
      grid.className = 'wizard-card-grid';

      const bAnother = document.createElement('button');
      bAnother.type = 'button';
      bAnother.className = 'wizard-choice-card';
      bAnother.innerHTML = '<strong>+ Add Another Tray</strong><span>Shoot the next 20–40 pieces into your bank</span>';
      bAnother.addEventListener('click', () => openWizard('tray', 1));

      const bEdges = document.createElement('button');
      bEdges.type = 'button';
      bEdges.className = 'wizard-choice-card';
      bEdges.innerHTML = '<strong>Show Edges &amp; Corners</strong><span>Highlight flat border pieces in this tray</span>';
      bEdges.addEventListener('click', () => {
        closeWizard();
        state.trayFilter = 'borders';
        document.querySelectorAll('[data-pfilter]').forEach((b) => b.classList.toggle('active', b.dataset.pfilter === 'borders'));
        switchTab('tray');
      });

      const bMatch = document.createElement('button');
      bMatch.type = 'button';
      bMatch.className = 'wizard-choice-card';
      bMatch.innerHTML = '<strong>Tap Box → Find Piece</strong><span>Click any spot on the box to search all trays</span>';
      bMatch.addEventListener('click', () => {
        closeWizard();
        switchTab('match');
        setMatchMode('b2p');
      });

      grid.append(bAnother, bEdges, bMatch);
      body.appendChild(grid);
    }
  } else if (state.wizardType === 'finder') {
    titleEl.textContent = 'Quick Piece Finder';
    stepEl.textContent = 'Pick how you want to search';
    const grid = document.createElement('div');
    grid.className = 'wizard-card-grid';

    const c1 = document.createElement('button');
    c1.type = 'button';
    c1.className = 'wizard-choice-card';
    c1.innerHTML = '<strong>Holding 1 Piece</strong><span>Snap a close-up photo with your camera to find its top 3 spots + rotation on the box.</span>';
    c1.addEventListener('click', () => {
      closeWizard();
      openCamera(handleSinglePieceBuffer, 'piece');
    });

    const c2 = document.createElement('button');
    c2.type = 'button';
    c2.className = 'wizard-choice-card';
    c2.innerHTML = '<strong>Filling a Spot on Box</strong><span>Tap any region of the box photo to rank matching pieces across all your saved trays.</span>';
    c2.addEventListener('click', () => {
      closeWizard();
      switchTab('match');
      setMatchMode('b2p');
    });

    grid.append(c1, c2);
    body.appendChild(grid);

    const uploadRow = document.createElement('div');
    uploadRow.className = 'btn-group';
    const up1 = document.createElement('button');
    up1.type = 'button';
    up1.className = 'btn btn-sm';
    up1.textContent = 'Or upload 1 piece photo from gallery';
    up1.addEventListener('click', () => { closeWizard(); triggerFileInput('match-single-upload'); });
    uploadRow.appendChild(up1);
    body.appendChild(uploadRow);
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
  state.cols = 4;
  state.rows = 4;
  state.boxTotalPieces = 16;
  $('box-cols').value = '4';
  $('box-rows').value = '4';
  $('box-total-pieces').value = '16';
  setBoxImage(box, { isDemo: true, autoDetect: false, statusText: 'Demo 4×4 box loaded. Upload your box photo or open 1. Box Wizard.' });

  const { shots } = generateGlareShots(box, 4);
  state.glareShots = shots;
  state.glareIsDemo = true;
  state.glareReturnTarget = null;
  renderGlareStrip();
  runGlareMerge();

  state.trays = [];
  state.activeTrayId = null;
  state.nextTrayNum = 1;
  state.reverseSearch = null;
  $('tray-sens').value = '34';
  $('tray-sens-val').textContent = '34';
  const { trayImg } = generateDemoTray(box, 4, 4, 42);
  addOrReplaceTray(trayImg, 'Demo Tray', { addNew: true, isDemo: true });

  runBatchMatch();
  buildFilterParamUI();
  renderFilterView();
  updateWizardBadges();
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
    const risk = analyzeGlareRisk(buf);
    renderGlareBanner('glare-advisor', risk, null);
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
    setBoxImage(buf, { isDemo: false, autoDetect: true, statusText: `Loaded "${file.name || 'box photo'}" (${buf.width}×${buf.height}px) — auto-detected corners.` });
  } catch (err) {
    $('box-status').textContent = `Photo error: ${err?.message || err}`;
  }
}

async function handleTrayFile(file, { addNew = false, name = '' } = {}) {
  if (!file) return;
  try {
    const buf = await loadFileToBuffer(file, 1000);
    const active = getActiveTray();
    const shouldAddNew = addNew || Boolean(active?.isDemo);
    addOrReplaceTray(buf, name || (shouldAddNew ? `Tray ${state.nextTrayNum}` : undefined), { addNew: shouldAddNew, isDemo: false });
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

  // Quick-start wizard strip
  $('wiz-open-box').addEventListener('click', () => openWizard('box', 1));
  $('wiz-open-tray').addEventListener('click', () => openWizard('tray', 1));
  $('wiz-open-finder').addEventListener('click', () => openWizard('finder', 1));
  $('wiz-pick-edges').addEventListener('click', () => {
    state.trayFilter = 'borders';
    document.querySelectorAll('[data-pfilter]').forEach((b) => b.classList.toggle('active', b.dataset.pfilter === 'borders'));
    switchTab('tray');
  });
  $('wizard-close').addEventListener('click', closeWizard);

  $('btn-load-demo').addEventListener('click', loadFullDemo);

  // Glare Remover
  $('glare-demo-btn').addEventListener('click', loadGlareDemo);
  $('glare-add-btn').addEventListener('click', () => triggerFileInput('glare-upload'));
  $('glare-clear-btn').addEventListener('click', () => {
    state.glareShots = [];
    state.glareResult = null;
    state.glareIsDemo = false;
    state.glareReturnTarget = null;
    resetGlareStats();
    renderGlareStrip();
    renderGlareBanner('glare-advisor', null);
    updateGlareReturnButton();
    const cv = $('glare-canvas');
    cv.getContext('2d').clearRect(0, 0, cv.width, cv.height);
    $('glare-status').textContent = 'Shots cleared. Add or snap 2–4 photos to merge glare-free.';
  });
  $('glare-merge-btn').addEventListener('click', runGlareMerge);
  $('glare-split').addEventListener('input', renderGlareCanvas);
  $('glare-mode').addEventListener('change', runGlareMerge);
  $('glare-auto-align').addEventListener('change', runGlareMerge);
  $('glare-perspective')?.addEventListener('change', runGlareMerge);
  $('glare-beta').addEventListener('input', () => { $('glare-beta-val').textContent = $('glare-beta').value; });
  $('glare-beta').addEventListener('change', runGlareMerge);
  $('glare-upload').addEventListener('change', async (e) => {
    await handleGlareFiles(e.target.files);
    e.target.value = '';
  });
  $('glare-camera-btn').addEventListener('click', () => {
    openCamera((buf) => { appendGlareShot(buf); }, 'glare');
  });
  $('glare-return-btn').addEventListener('click', () => {
    if (!state.glareResult) return;
    const t = state.glareReturnTarget;
    state.glareReturnTarget = null;
    updateGlareReturnButton();
    if (t === 'box') {
      setBoxImage(state.glareResult.glareFree, { isDemo: false, autoDetect: true, statusText: 'Loaded glare-free box photo.' });
      switchTab('box');
    } else {
      addOrReplaceTray(state.glareResult.glareFree, undefined, { addNew: t === 'new-tray', isDemo: false });
      switchTab('tray');
    }
  });
  $('glare-send-box').addEventListener('click', () => {
    if (!state.glareResult) return;
    setBoxImage(state.glareResult.glareFree, { isDemo: false, autoDetect: false, statusText: 'Loaded glare-free image from Glare Remover.' });
    switchTab('box');
  });
  $('glare-send-tray').addEventListener('click', () => {
    if (!state.glareResult) return;
    addOrReplaceTray(state.glareResult.glareFree, 'Glare-Free Tray', { addNew: true, isDemo: false });
    switchTab('tray');
  });

  // Box Reference
  $('box-add-btn').addEventListener('click', () => triggerFileInput('box-upload'));
  $('box-upload').addEventListener('change', async (e) => {
    await handleBoxFile(e.target.files?.[0]);
    e.target.value = '';
  });
  $('box-camera-btn').addEventListener('click', () => {
    openCamera((buf) => {
      setBoxImage(buf, { isDemo: false, autoDetect: true, statusText: `Captured box photo (${buf.width}×${buf.height}px).` });
    }, 'single');
  });
  $('box-skew-demo-btn').addEventListener('click', () => {
    const base = generateDemoBoxArtwork(360, 270);
    const quad = [{ x: 56, y: 28 }, { x: 422, y: 46 }, { x: 448, y: 320 }, { x: 26, y: 298 }];
    const skewed = warpIntoQuad(base, quad, 480, 360);
    setBoxImage(skewed, { isDemo: true, autoDetect: true, statusText: 'Skewed box loaded with auto-detected corners. Click Apply Unwarp!' });
  });
  $('box-autodetect-btn').addEventListener('click', () => {
    if (!state.boxImage) return;
    state.boxQuad = autoDetectFrame(state.boxImage);
    renderBoxCanvas();
  });
  $('box-unwarp-btn').addEventListener('click', unwarpCurrentBox);
  $('box-reset-btn').addEventListener('click', () => {
    if (!state.boxOriginal) return;
    state.boxImage = state.boxOriginal;
    initDefaultQuad(state.boxImage);
    renderBoxCanvas();
  });

  $('box-total-pieces').addEventListener('change', () => {
    estimateGridFromTotalPieces($('box-total-pieces').value, true);
  });
  document.querySelectorAll('.preset-total').forEach((btn) => {
    btn.addEventListener('click', () => {
      estimateGridFromTotalPieces(Number(btn.dataset.total), true);
    });
  });
  $('box-border-count').addEventListener('change', () => {
    const b = Number($('box-border-count').value);
    if (!b || b < 4) return;
    const { w, h } = getBoxAspectSize();
    const cands = estimateGridFromBorderCount(b, w, h);
    renderGridSuggestions(cands, true);
  });

  $('box-cols').addEventListener('change', () => {
    state.cols = clamp(Number($('box-cols').value) || 4, 2, 80);
    renderBoxCanvas();
    updateWizardBadges();
  });
  $('box-rows').addEventListener('change', () => {
    state.rows = clamp(Number($('box-rows').value) || 4, 2, 80);
    renderBoxCanvas();
    updateWizardBadges();
  });
  $('box-show-grid').addEventListener('change', renderBoxCanvas);
  $('box-edit-quad').addEventListener('change', renderBoxCanvas);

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
    openCamera((buf) => {
      const active = getActiveTray();
      addOrReplaceTray(buf, undefined, { addNew: Boolean(active?.isDemo), isDemo: false });
    }, 'single');
  });
  $('tray-scan-btn').addEventListener('click', () => runTrayScan());
  $('tray-crop-btn').addEventListener('click', () => {
    state.cropMode = !state.cropMode;
    state.cropDragStart = null;
    state.cropDragCurr = null;
    syncCropButtons();
    $('tray-status').textContent = state.cropMode
      ? 'Drag a rectangle over the puzzle pieces to crop out bezels or clutter.'
      : 'Crop cancelled.';
    renderTrayCanvas();
  });
  $('tray-crop-reset-btn').addEventListener('click', () => {
    const tray = getActiveTray();
    if (!tray) return;
    tray.image = tray.originalImage;
    tray.cropRect = null;
    state.cropMode = false;
    syncCropButtons();
    runTrayScan(null, tray);
  });
  $('tray-hide-placed').addEventListener('change', () => {
    state.hidePlaced = $('tray-hide-placed').checked;
    renderTrayCanvas();
  });
  $('tray-restore-ignored').addEventListener('click', () => {
    const tray = getActiveTray();
    if (!tray) return;
    tray.excludedIds.clear();
    renderTrayBankBar();
    renderTrayStatsAndStatus();
    renderTrayCanvas();
    renderPieceInspector();
    updateWizardBadges();
  });
  $('tray-sens').addEventListener('input', () => { $('tray-sens-val').textContent = $('tray-sens').value; });
  $('tray-straight').addEventListener('input', () => { $('tray-straight-val').textContent = Number($('tray-straight').value).toFixed(3); });
  $('tray-bgmode').addEventListener('change', () => runTrayScan());
  $('tray-sample-bg-btn').addEventListener('click', () => {
    state.sampleBgActive = !state.sampleBgActive;
    state.cropMode = false;
    syncCropButtons();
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

  const trayCv = $('tray-canvas');
  trayCv.addEventListener('pointerdown', (e) => {
    if (!state.cropMode) return;
    const pt = getCanvasPoint(trayCv, e);
    state.cropDragStart = pt;
    state.cropDragCurr = pt;
    try { trayCv.setPointerCapture(e.pointerId); } catch {}
    renderTrayCanvas();
  });
  trayCv.addEventListener('pointermove', (e) => {
    if (!state.cropMode || !state.cropDragStart) return;
    state.cropDragCurr = getCanvasPoint(trayCv, e);
    renderTrayCanvas();
  });
  trayCv.addEventListener('pointerup', (e) => {
    if (!state.cropMode || !state.cropDragStart) return;
    const endPt = getCanvasPoint(trayCv, e);
    const x = Math.min(state.cropDragStart.x, endPt.x);
    const y = Math.min(state.cropDragStart.y, endPt.y);
    const cw = Math.abs(endPt.x - state.cropDragStart.x);
    const ch = Math.abs(endPt.y - state.cropDragStart.y);
    state.cropDragStart = null;
    state.cropDragCurr = null;
    if (cw >= 40 && ch >= 40) {
      const tray = getActiveTray();
      if (tray) {
        const base = tray.image;
        const cropped = cropBuffer(base, x, y, cw, ch);
        tray.image = cropped;
        tray.cropRect = { x: Math.round(x), y: Math.round(y), w: Math.round(cw), h: Math.round(ch) };
        state.cropMode = false;
        syncCropButtons();
        runTrayScan(null, tray);
        return;
      }
    }
    state.cropMode = false;
    syncCropButtons();
    renderTrayCanvas();
  });

  trayCv.addEventListener('click', (e) => {
    if (state.cropMode) return;
    const tray = getActiveTray();
    if (!tray || !tray.image) return;
    const pt = getCanvasPoint(trayCv, e);
    if (state.sampleBgActive) {
      state.sampleBgActive = false;
      $('tray-sample-bg-btn').classList.remove('btn-primary');
      runTrayScan(pt, tray);
      return;
    }
    if (!tray.result) return;
    let best = null, bd = 60;
    for (const p of tray.result.pieces) {
      if (tray.excludedIds.has(p.id)) continue;
      if (state.hidePlaced && tray.placedIds.has(p.id)) continue;
      const d = Math.hypot(p.centroid.x - pt.x, p.centroid.y - pt.y);
      if (d < bd) { bd = d; best = p; }
    }
    if (best) {
      state.selectedPieceId = best.id;
      renderTrayCanvas();
      renderPieceInspector();
    }
  });

  $('insp-placed-btn').addEventListener('click', () => {
    const tray = getActiveTray();
    if (!tray || !state.selectedPieceId) return;
    if (tray.placedIds.has(state.selectedPieceId)) tray.placedIds.delete(state.selectedPieceId);
    else tray.placedIds.add(state.selectedPieceId);
    renderTrayBankBar();
    renderTrayCanvas();
    renderPieceInspector();
    updateWizardBadges();
  });
  $('insp-exclude-btn').addEventListener('click', () => {
    const tray = getActiveTray();
    if (!tray || !state.selectedPieceId) return;
    tray.excludedIds.add(state.selectedPieceId);
    const next = tray.result?.pieces.find((p) => !tray.excludedIds.has(p.id));
    state.selectedPieceId = next ? next.id : null;
    renderTrayBankBar();
    renderTrayStatsAndStatus();
    renderTrayCanvas();
    renderPieceInspector();
    updateWizardBadges();
  });
  $('insp-find-box').addEventListener('click', () => {
    switchTab('match');
    runMatchSelected();
  });

  // Matcher
  $('match-mode-p2b').addEventListener('click', () => setMatchMode('p2b'));
  $('match-mode-b2p').addEventListener('click', () => setMatchMode('b2p'));
  $('match-selected-btn').addEventListener('click', runMatchSelected);
  $('match-all-btn').addEventListener('click', runBatchMatch);
  $('match-single-camera-btn').addEventListener('click', () => openCamera(handleSinglePieceBuffer, 'piece'));
  $('match-single-btn').addEventListener('click', () => triggerFileInput('match-single-upload'));
  $('match-use-shape').addEventListener('change', () => {
    if (state.matchMode === 'b2p' && state.reverseSearch) runReverseBoxSearch(state.reverseSearch.row, state.reverseSearch.col);
    else if (state.matches.length > 1) runBatchMatch();
    else runMatchSelected();
  });
  $('match-show-heat').addEventListener('change', renderMatchCanvas);
  $('match-all-trays').addEventListener('change', () => {
    if (state.matchMode === 'b2p' && state.reverseSearch) runReverseBoxSearch(state.reverseSearch.row, state.reverseSearch.col);
  });
  $('match-crop').addEventListener('input', () => { $('match-crop-val').textContent = `${$('match-crop').value}%`; });
  $('match-crop').addEventListener('change', () => {
    if (state.matchMode === 'b2p' && state.reverseSearch) runReverseBoxSearch(state.reverseSearch.row, state.reverseSearch.col);
    else if (state.matches.length > 1) runBatchMatch();
    else runMatchSelected();
  });
  $('match-single-upload').addEventListener('change', async (e) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    try {
      const buf = await loadFileToBuffer(f, 800);
      handleSinglePieceBuffer(buf);
    } catch (err) {
      $('match-status').textContent = `Photo error: ${err?.message || err}`;
    }
  });
  $('match-canvas').addEventListener('click', (e) => {
    if (state.matchMode !== 'b2p' || !state.boxImage) return;
    const pt = getCanvasPoint($('match-canvas'), e);
    const cropPct = clamp(Number($('match-crop').value) || 0, 0, 20) / 100;
    const ux = state.boxImage.width * cropPct;
    const uy = state.boxImage.height * cropPct;
    const uw = state.boxImage.width * (1 - 2 * cropPct);
    const uh = state.boxImage.height * (1 - 2 * cropPct);
    const col = clamp(Math.floor(((pt.x - ux) / Math.max(1, uw)) * state.cols), 0, state.cols - 1);
    const row = clamp(Math.floor(((pt.y - uy) / Math.max(1, uh)) * state.rows), 0, state.rows - 1);
    runReverseBoxSearch(row, col);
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
