# Jigsaw Vision Lab

Offline-first, zero-dependency computer vision workbench for physical jigsaw puzzles — built to run entirely in the browser (desktop or Android Chrome).

**Live App (HTTPS / Camera-ready):** <https://mondyro.github.io/jigsaw-vision-lab/>

## What's Inside

1. **Glare Remover (0° / 90° / 180° / 270°)** — Take 2–4 shots of a glossy box or puzzle tray under different rotations (or shift around specular highlights), auto-align offset & tilt, and fuse glare-free pixels using PhotoScan-style soft-min fusion.
2. **Box Reference** — Perspective-rectify an angled box lid photo with draggable corner handles and auto-detect helpers, then overlay a piece grid.
3. **Edge & Tray Scanner** — Photograph a tray of loose pieces on a contrasting mat/table to automatically segment pieces, classify **corners**, **edges**, and **interior** pieces, filter by shape/color family, and inspect individual contours.
4. **Piece Matcher** — Match scanned pieces against the rectified box artwork using shape constraints plus color/texture scoring.
5. **Filter Lab (8 Real-Time Filters)** — Canny Edges, Sobel Orientation, CLAHE Contrast, Hue Isolator, Glare Detector, Adaptive Mask, Micro-Sharpen, and Original with a split before/after slider.

## Using on Android Chrome

- Open <https://mondyro.github.io/jigsaw-vision-lab/> in Chrome on Android.
- **HTTPS** enables the live rear-camera viewfinder (`getUserMedia` with `facingMode: "environment"`) on the **Glare Remover**, **Box Reference**, and **Edge & Tray Scanner** tabs, plus a native camera/gallery fallback (`capture="environment"`).
- **Offline PWA**: Tap Chrome's menu → **Add to Home screen** / **Install app** to cache it locally (service worker uses network-first with offline fallback).
- All image processing stays **100% on-device**; no photos are uploaded anywhere.

## Local Tests

```bash
npm test
```

Runs Node's built-in test runner against `tests/cv.test.mjs` covering glare removal, perspective rectification, all 8 filters, tray segmentation, and piece matching.
