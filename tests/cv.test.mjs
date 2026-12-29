import test from 'node:test';
import assert from 'node:assert/strict';

import { computePSNR, rotate90, createBuffer } from '../src/core/imgutils.js';
import { estimateGridDimensions, estimateGridFromBorderCount, warpIntoQuad, warpPerspective } from '../src/core/rectify.js';
import { analyzeGlareRisk, mergeGlareFree } from '../src/core/glare.js';
import { applyFilter } from '../src/core/filters.js';
import { segmentPieces } from '../src/core/segment.js';
import { findPiecesForBoxSlot, matchAllPieces } from '../src/core/matcher.js';
import { generateDemoBoxArtwork, generateGlareShots, generateDemoTray } from '../src/core/demo.js';

function pearsonCorrelation(imgA, imgB) {
  const n = imgA.width * imgA.height;
  let sumA = 0, sumB = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    sumA += imgA.data[p] + imgA.data[p + 1] + imgA.data[p + 2];
    sumB += imgB.data[p] + imgB.data[p + 1] + imgB.data[p + 2];
  }
  const mA = sumA / (n * 3);
  const mB = sumB / (n * 3);
  let num = 0, dA = 0, dB = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    for (let c = 0; c < 3; c++) {
      const a = imgA.data[p + c] - mA;
      const b = imgB.data[p + c] - mB;
      num += a * b;
      dA += a * a;
      dB += b * b;
    }
  }
  return num / Math.sqrt(Math.max(1e-9, dA * dB));
}

function lumStd(img) {
  const n = img.width * img.height;
  let mean = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    mean += 0.2126 * img.data[p] + 0.7152 * img.data[p + 1] + 0.0722 * img.data[p + 2];
  }
  mean /= n;
  let v = 0;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const l = 0.2126 * img.data[p] + 0.7152 * img.data[p + 1] + 0.0722 * img.data[p + 2];
    v += (l - mean) * (l - mean);
  }
  return Math.sqrt(v / n);
}

test('1. Multi-angle glare removal merges 4 rotated glared shots accurately', () => {
  const box = generateDemoBoxArtwork(480, 360);
  const { shots, groundTruth } = generateGlareShots(box, 4);

  const singlePsnrs = shots.map((sh) => {
    const upright = rotate90(sh.image, (360 - sh.nominalDeg) % 360);
    return computePSNR(upright, groundTruth);
  });
  const avgSinglePsnr = singlePsnrs.reduce((a, b) => a + b, 0) / singlePsnrs.length;

  const result = mergeGlareFree(shots, { mode: 'softmin', autoAlign: true, beta: 8, specularWeight: 0.65 });
  const mergedPsnr = computePSNR(result.glareFree, groundTruth);
  const psnrGain = mergedPsnr - avgSinglePsnr;

  console.log(
    `[Glare] avgSinglePSNR=${avgSinglePsnr.toFixed(2)} dB, mergedPSNR=${mergedPsnr.toFixed(2)} dB, gain=+${psnrGain.toFixed(2)} dB, ` +
    `inputGlare=${result.stats.inputGlarePct}%, outputGlare=${result.stats.outputGlarePct}%, reduction=${result.stats.meanGlareReduction}%`
  );
  console.log('[Glare] alignments:', result.alignments.map((a, i) =>
    `#${i + 1} nom=${a.nominalDeg}° dx=${a.dx} (true ${shots[i].trueOffset.dx}) dy=${a.dy} (true ${shots[i].trueOffset.dy}) dT=${a.dThetaDeg}° (true ${shots[i].trueOffset.dThetaDeg}°) score=${a.score}`
  ).join(' | '));

  assert.ok(psnrGain >= 6, `Expected PSNR gain >= 6 dB, got ${psnrGain.toFixed(2)} dB`);
  assert.ok(result.stats.meanGlareReduction > 85, `Expected glare reduction > 85%, got ${result.stats.meanGlareReduction}%`);

  for (let i = 1; i < shots.length; i++) {
    const a = result.alignments[i];
    const t = shots[i].trueOffset;
    // registerShot returns the correction vector applied to align shot back onto ref
    assert.ok(Math.abs(a.dx + t.dx) <= 2.5, `Shot ${i + 1} dx error too large: got ${a.dx}, expected ${-t.dx}`);
    assert.ok(Math.abs(a.dy + t.dy) <= 2.5, `Shot ${i + 1} dy error too large: got ${a.dy}, expected ${-t.dy}`);
    assert.ok(Math.abs(a.dThetaDeg - t.dThetaDeg) <= 0.6, `Shot ${i + 1} dTheta error too large: got ${a.dThetaDeg}, expected ${t.dThetaDeg}`);
  }
});

test('2. Perspective rectification round-trips a skewed trapezoid cleanly', () => {
  const box = generateDemoBoxArtwork(320, 240);
  const quad = [
    { x: 52, y: 28 },
    { x: 356, y: 44 },
    { x: 382, y: 274 },
    { x: 24, y: 256 },
  ];
  const skewed = warpIntoQuad(box, quad, 400, 300);
  const unwarped = warpPerspective(skewed, quad, 320, 240);
  const corr = pearsonCorrelation(unwarped, box);
  console.log(`[Rectify] round-trip Pearson correlation=${corr.toFixed(4)}`);
  assert.ok(corr > 0.95, `Expected correlation > 0.95, got ${corr.toFixed(4)}`);
});

test('3. All 8 CV filters execute cleanly and improve expected image metrics', () => {
  const box = generateDemoBoxArtwork(240, 180);
  const { shots } = generateGlareShots(box, 2);
  const glared = shots[0].image;

  // Create darkened low-contrast version for CLAHE test
  const dark = createBuffer(box.width, box.height);
  for (let p = 0; p < box.data.length; p += 4) {
    dark.data[p] = Math.round(box.data[p] * 0.35 + 20);
    dark.data[p + 1] = Math.round(box.data[p + 1] * 0.35 + 20);
    dark.data[p + 2] = Math.round(box.data[p + 2] * 0.35 + 20);
    dark.data[p + 3] = 255;
  }

  const names = ['original', 'canny', 'sobel', 'clahe', 'hueIsolate', 'glareDetect', 'adaptiveMask', 'sharpen'];
  for (const name of names) {
    const src = name === 'glareDetect' ? glared : name === 'clahe' ? dark : box;
    const out = applyFilter(src, name);
    assert.equal(out.width, src.width, `${name} width mismatch`);
    assert.equal(out.height, src.height, `${name} height mismatch`);
    assert.equal(out.data.length, src.width * src.height * 4, `${name} data length mismatch`);

    if (name === 'canny') {
      let bright = 0;
      for (let p = 0; p < out.data.length; p += 4) if (out.data[p] > 200) bright++;
      console.log(`[Filter:canny] edgePixels=${bright}`);
      assert.ok(bright > 200, `Expected non-zero Canny edges, got ${bright}`);
    } else if (name === 'sobel') {
      let active = 0;
      for (let p = 0; p < out.data.length; p += 4) if (Math.max(out.data[p], out.data[p + 1], out.data[p + 2]) > 50) active++;
      console.log(`[Filter:sobel] activePixels=${active}`);
      assert.ok(active > 500, `Expected non-zero Sobel pixels, got ${active}`);
    } else if (name === 'clahe') {
      const sBefore = lumStd(dark);
      const sAfter = lumStd(out);
      console.log(`[Filter:clahe] stdBefore=${sBefore.toFixed(2)}, stdAfter=${sAfter.toFixed(2)}`);
      assert.ok(sAfter > sBefore * 1.15, `Expected CLAHE std gain, got ${sBefore.toFixed(2)} -> ${sAfter.toFixed(2)}`);
    } else if (name === 'glareDetect') {
      console.log(`[Filter:glareDetect] detected=${out.meta?.glarePct}%`);
      assert.ok(out.meta && out.meta.glarePct > 2, `Expected glareDetect > 2%, got ${out.meta?.glarePct}`);
    }
  }
});

test('4 & 5. Tray segmentation classifies all 16 pieces and Matcher achieves high top-1 & top-3 accuracy', () => {
  const box = generateDemoBoxArtwork(480, 360);
  const { trayImg, groundTruth, cols, rows } = generateDemoTray(box, 4, 4, 42);

  const seg = segmentPieces(trayImg, { sensitivity: 34, minAreaPct: 0.003 });
  console.log(`[Segment] detected=${seg.counts.total} (corners=${seg.counts.corners}, edges=${seg.counts.edges}, interior=${seg.counts.interior})`);

  assert.equal(seg.counts.total, 16, `Expected 16 pieces, got ${seg.counts.total}`);

  // Match each segmented piece to its closest groundTruth piece by centroid
  let typeCorrect = 0;
  const pairMap = new Map();
  for (const p of seg.pieces) {
    let bestGT = null;
    let bestDist = Infinity;
    for (const gt of groundTruth) {
      const d = Math.hypot(p.centroid.x - gt.cx, p.centroid.y - gt.cy);
      if (d < bestDist) { bestDist = d; bestGT = gt; }
    }
    pairMap.set(p.id, bestGT);
    if (p.type === bestGT.type) typeCorrect++;
    else {
      console.log(`  [Mismatch] piece #${p.id} (${p.row},${p.col}) detected=${p.type} sides=${p.shapeCode} ang=${p.canonicalAngle}° vs GT=${bestGT.type} (${bestGT.sides.join('-')}) ang=${bestGT.angleDeg}° flatSegs=${p.flatSegments.length}`);
    }
  }
  console.log(`[Segment] typeAccuracy=${typeCorrect}/16`);
  assert.equal(seg.counts.corners, 4, `Expected 4 corners, got ${seg.counts.corners}`);
  assert.equal(seg.counts.edges, 8, `Expected 8 edges, got ${seg.counts.edges}`);
  assert.equal(seg.counts.interior, 4, `Expected 4 interiors, got ${seg.counts.interior}`);
  assert.equal(typeCorrect, 16, `Expected 16/16 type classification accuracy, got ${typeCorrect}/16`);

  // Run batch piece-to-box matching
  const matches = matchAllPieces(trayImg, box, seg.pieces, { cols, rows, useShapeConstraints: true });
  let top1 = 0;
  let top3 = 0;
  let rotExact = 0;
  for (const m of matches) {
    const gt = pairMap.get(m.pieceId);
    const inTop1 = m.assigned && m.assigned.row === gt.row && m.assigned.col === gt.col;
    const inTop3 = m.candidates.some((c) => c.row === gt.row && c.col === gt.col);
    if (inTop1) {
      top1++;
      // Check rotation error: piece is rotated by gt.angleDeg CW on tray, so turn needed is (360 - gt.angleDeg) % 360
      const expectedTurn = (360 - gt.angleDeg) % 360;
      const err = Math.abs((((m.assigned.totalRotationNeededDeg - expectedTurn) + 540) % 360) - 180);
      if (err <= 10) rotExact++;
      else {
        console.log(`  [RotErr] piece #${m.pieceId} (${gt.row},${gt.col}) gotTurn=${m.assigned.totalRotationNeededDeg}° expected=${expectedTurn}° err=${err}° canon=${m.piece.canonicalAngle}°`);
      }
    } else {
      console.log(`  [MatchMiss] piece #${m.pieceId} (${gt.row},${gt.col}) GT=${gt.type}(${gt.sides.join('-')}) got=(${m.assigned?.row},${m.assigned?.col}) score=${m.assigned?.score} pSides=${m.piece.shapeCode}`);
    }
    if (inTop3) top3++;
  }

  console.log(`[Match] top1=${top1}/16, top3=${top3}/16, rotExact(<=10°)=${rotExact}/${top1}`);
  assert.ok(top1 >= 14, `Expected top-1 accuracy >= 14/16, got ${top1}/16`);
  assert.equal(top3, 16, `Expected top-3 accuracy 16/16, got ${top3}/16`);
});

test('5. Glare advisor distinguishes clean photos & white tabletops from glared shots', () => {
  const box = generateDemoBoxArtwork(480, 360);
  // Exposure-realistic clean camera box (printed white paper/paint ~219 luma, matching real photos)
  const camBox = createBuffer(box.width, box.height);
  for (let p = 0; p < box.data.length; p += 4) {
    camBox.data[p] = Math.round(box.data[p] * 0.86);
    camBox.data[p + 1] = Math.round(box.data[p + 1] * 0.86);
    camBox.data[p + 2] = Math.round(box.data[p + 2] * 0.86);
    camBox.data[p + 3] = 255;
  }
  const cleanRisk = analyzeGlareRisk(camBox);
  console.log(`[GlareAdvisor:clean] glarePct=${cleanRisk.glarePct}%, peakTile=${cleanRisk.peakTilePct}%, level=${cleanRisk.level}`);
  assert.equal(cleanRisk.recommendRotated, false, `Expected clean box to not recommend rotation, got ${JSON.stringify(cleanRisk)}`);

  const { trayImg } = generateDemoTray(box, 4, 4, 42);
  const trayRisk = analyzeGlareRisk(trayImg);
  console.log(`[GlareAdvisor:whiteTray] glarePct=${trayRisk.glarePct}%, peakTile=${trayRisk.peakTilePct}%, level=${trayRisk.level}`);
  assert.equal(trayRisk.recommendRotated, false, `Expected white-table tray to not falsely trigger glare, got ${JSON.stringify(trayRisk)}`);

  const { shots } = generateGlareShots(camBox, 2);
  const glaredRisk = analyzeGlareRisk(shots[0].image);
  console.log(`[GlareAdvisor:glared] glarePct=${glaredRisk.glarePct}%, peakTile=${glaredRisk.peakTilePct}%, zone=${glaredRisk.zone}, level=${glaredRisk.level}`);
  assert.equal(glaredRisk.recommendRotated, true, `Expected glared shot to recommend rotation, got ${JSON.stringify(glaredRisk)}`);
  assert.ok(
    glaredRisk.glarePct >= 1.2 || glaredRisk.peakTilePct >= 14,
    `Expected glarePct >= 1.2 or peakTilePct >= 14, got glarePct=${glaredRisk.glarePct}, peakTilePct=${glaredRisk.peakTilePct}`
  );
});

test('6. Perspective-aware glare alignment handles handheld keystone shift around a fixed table', () => {
  const box = generateDemoBoxArtwork(480, 360);
  const { shots, groundTruth } = generateGlareShots(box, 2);
  const shot1 = shots[0].image;
  const upright2 = rotate90(shots[1].image, (360 - shots[1].nominalDeg) % 360);
  // Subtle ~10px keystone distortion simulating handheld shot moved sideways around a stationary table
  const skewed2 = warpIntoQuad(
    upright2,
    [
      { x: 6, y: 12 },
      { x: 472, y: 2 },
      { x: 468, y: 348 },
      { x: 14, y: 356 },
    ],
    480,
    360
  );

  const singlePsnr = computePSNR(shot1, groundTruth);
  const rigidMerged = mergeGlareFree(
    [
      { image: shot1, nominalDeg: 0 },
      { image: skewed2, nominalDeg: 0 },
    ],
    { mode: 'softmin', autoAlign: true, perspective: false }
  );
  const rigidPsnr = computePSNR(rigidMerged.glareFree, groundTruth);

  const merged = mergeGlareFree(
    [
      { image: shot1, nominalDeg: 0 },
      { image: skewed2, nominalDeg: 0 },
    ],
    { mode: 'softmin', autoAlign: true, perspective: true }
  );
  const mergedPsnr = computePSNR(merged.glareFree, groundTruth);
  const alignType = merged.alignments[1].alignType;
  console.log(`[GlarePersp] alignType=${alignType}, score=${merged.alignments[1].score}, single=${singlePsnr.toFixed(2)} dB, rigid=${rigidPsnr.toFixed(2)} dB, persp=${mergedPsnr.toFixed(2)} dB`);
  assert.equal(alignType, 'perspective', `Expected perspective alignType, got ${alignType}`);
  assert.ok(mergedPsnr > rigidPsnr + 1.5, `Expected perspective merge to beat rigid by >1.5 dB, got rigid=${rigidPsnr.toFixed(2)} persp=${mergedPsnr.toFixed(2)}`);
  assert.ok(mergedPsnr > singlePsnr + 1.0, `Expected perspective merge to beat single shot by >1.0 dB, got single=${singlePsnr.toFixed(2)} persp=${mergedPsnr.toFixed(2)}`);
});

test('7. Reverse box search finds the right piece across multiple separate trays', () => {
  const box = generateDemoBoxArtwork(480, 360);
  const { trayImg, groundTruth, cols, rows } = generateDemoTray(box, 4, 4, 42);
  const seg = segmentPieces(trayImg, { sensitivity: 34, minAreaPct: 0.003 });

  const gtByPieceId = new Map();
  for (const p of seg.pieces) {
    let best = null, bd = Infinity;
    for (const gt of groundTruth) {
      const d = Math.hypot(p.centroid.x - gt.cx, p.centroid.y - gt.cy);
      if (d < bd) { bd = d; best = gt; }
    }
    gtByPieceId.set(p.id, best);
  }

  // Split 16 pieces across 2 trays
  const tray1Pieces = seg.pieces.slice(0, 8);
  const tray2Pieces = seg.pieces.slice(8);
  const entries = [
    { trayId: 't1', trayName: 'Tray 1', trayImg, pieces: tray1Pieces },
    { trayId: 't2', trayName: 'Tray 2', trayImg, pieces: tray2Pieces },
  ];

  for (const [r, c] of [[0, 0], [1, 1]]) {
    const rev = findPiecesForBoxSlot(entries, box, r, c, { cols, rows, useShapeConstraints: true, limit: 5 });
    const top = rev.results[0];
    const gt = gtByPieceId.get(top.pieceId);
    console.log(`[ReverseSearch] slot=(${r},${c}) -> top1=${top.trayName} #${top.pieceId} (true ${gt.row},${gt.col}) score=${top.score}`);
    assert.equal(gt.row, r, `Expected slot (${r},${c}) row ${r}, got ${gt.row}`);
    assert.equal(gt.col, c, `Expected slot (${r},${c}) col ${c}, got ${gt.col}`);
  }
});

test('8. Grid dimension estimator predicts cols x rows from piece count & border count', () => {
  const g1000 = estimateGridDimensions(1000, 700, 500);
  console.log('[GridEst:1000 7:5]', g1000.map((x) => `${x.cols}x${x.rows}(${x.actualPieces})`).join(', '));
  assert.ok(
    (g1000[0].cols === 37 && g1000[0].rows === 27) || (g1000[0].cols === 38 && g1000[0].rows === 27),
    `Expected 37x27 or 38x27 for 1000pc 7:5, got ${g1000[0].cols}x${g1000[0].rows}`
  );

  const g16 = estimateGridDimensions(16, 480, 360);
  console.log('[GridEst:16 4:3]', g16.map((x) => `${x.cols}x${x.rows}(${x.actualPieces})`).join(', '));
  assert.equal(g16[0].cols, 4);
  assert.equal(g16[0].rows, 4);

  const gBorder = estimateGridFromBorderCount(126, 700, 500);
  console.log('[GridEst:border=126 7:5]', gBorder.map((x) => `${x.cols}x${x.rows}(${x.actualPieces})`).join(', '));
  assert.ok(
    (gBorder[0].cols === 38 && gBorder[0].rows === 27) || (gBorder[0].cols === 37 && gBorder[0].rows === 28),
    `Expected 38x27 or 37x28 for border=126 7:5, got ${gBorder[0].cols}x${gBorder[0].rows}`
  );
});
