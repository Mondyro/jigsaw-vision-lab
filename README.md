# Jigsaw Vision Lab

Offline-first, zero-dependency computer vision workbench for physical jigsaw puzzles — built to run entirely in the browser (desktop or Android Chrome).

**Live App (HTTPS / Camera-ready):** <https://mondyro.github.io/jigsaw-vision-lab/>

## What's Inside

- **Guided Mini-Wizards**: Quick-start strip for **1. Box Wizard**, **2. Add Tray Wizard**, **3. Quick Piece Finder** (1-piece camera lookup or tap-box search), and **4. Pick Edges & Corners**.
- **Automatic Glare Advisor & Live Camera Meter**: Single-shot glare check runs on Box/Tray uploads and live camera frames, recommending rotated anti-glare shots when specular sheen or hotspots appear — with a 1-tap **Fix Glare →** hand-off and return.
- **Glare Remover (0° / 90° / 180° / 270° + Perspective Warp)**: PhotoScan-style soft-min fusion for 2–4 shots with masked gradient alignment and automatic 2-pass 4-quadrant perspective homography refinement when moving your phone around a stationary table.
- **Box Reference + Auto Grid Estimator**: Perspective-rectifies angled box photos with oriented Radon line auto-detection. Never count rows/columns manually — tap your printed piece count (`100`, `300`, `500`, `1000`, `1500`) or enter your border piece count to auto-estimate `Cols × Rows` from the straightened box's shape.
- **Multi-Shot Piece Bank + Tray Crop**: Accumulate multiple close-up tray shots (`Tray 1`, `Tray 2`, … of 20–40 pieces each), drag a **Crop Playfield** box to exclude bezels/table clutter, filter by **corners / edges / color**, and **Mark Placed ✓** or **Ignore ✕** individual pieces.
- **Piece Matcher & Reverse Box Search**: Run **Piece → Box** matching, snap **1 mystery piece** with the rear camera without overwriting saved trays, or switch to **Tap Box → Find Piece Across All Trays**.
- **Filter Lab (8 Real-Time Filters)**: Canny Edges, Sobel Orientation, CLAHE Contrast, Hue Isolator, Glare Detector, Adaptive Mask, Micro-Sharpen, and Original with a split before/after slider.

## Using on Android Chrome

- Open <https://mondyro.github.io/jigsaw-vision-lab/> in Chrome on Android.
- **HTTPS** enables the live rear-camera viewfinder (`getUserMedia` with `facingMode: "environment"`) and real-time glare indicator, plus a native camera/gallery fallback (`capture="environment"`).
- **Offline PWA**: Tap Chrome's menu → **Add to Home screen** / **Install app** (service worker `v4` uses network-first with offline cache fallback).
- All image processing stays **100% on-device**; no photos are uploaded anywhere.

## Local Tests

```bash
npm test
```

Runs Node's built-in test runner against `tests/cv.test.mjs` (8 tests covering glare fusion, perspective glare alignment, glare advisor, box rectification, grid dimension estimation, all 8 filters, tray segmentation, piece matching, and multi-tray reverse box search).
