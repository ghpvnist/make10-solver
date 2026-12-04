// Client-side Make 10 grid detector, 4-corner perspective unwarper, and photo-resilient digit extractor
'use strict';

(function (global) {
  function median(arr) {
    if (!arr.length) return 0;
    const s = Float32Array.from(arr).sort();
    const m = s.length >> 1;
    return (s.length & 1) ? s[m] : (s[m - 1] + s[m]) * 0.5;
  }

  function percentile(arr, p) {
    if (!arr.length) return 0;
    const s = Float32Array.from(arr).sort();
    const idx = Math.min(s.length - 1, Math.max(0, (p / 100) * (s.length - 1)));
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return lo === hi ? s[lo] : s[lo] + (s[hi] - s[lo]) * (idx - lo);
  }

  // Solve 8x8 linear system for projective homography H mapping src[i]=(u,v) -> dst[i]=(x,y)
  // Returns Float64Array(9): [h0,h1,h2, h3,h4,h5, h6,h7,1]
  function solveHomography(src, dst) {
    const A = Array.from({ length: 8 }, () => new Float64Array(9));
    for (let i = 0; i < 4; i++) {
      const u = src[i][0], v = src[i][1];
      const x = dst[i][0], y = dst[i][1];
      const r1 = i * 2, r2 = i * 2 + 1;
      A[r1][0] = u; A[r1][1] = v; A[r1][2] = 1;
      A[r1][6] = -u * x; A[r1][7] = -v * x; A[r1][8] = x;

      A[r2][3] = u; A[r2][4] = v; A[r2][5] = 1;
      A[r2][6] = -u * y; A[r2][7] = -v * y; A[r2][8] = y;
    }

    // Gaussian elimination with partial pivoting
    for (let col = 0; col < 8; col++) {
      let pivot = col;
      let maxVal = Math.abs(A[col][col]);
      for (let r = col + 1; r < 8; r++) {
        const val = Math.abs(A[r][col]);
        if (val > maxVal) { maxVal = val; pivot = r; }
      }
      if (maxVal < 1e-12) throw new Error('Degenerate corner selection (corners cannot be collinear).');
      if (pivot !== col) {
        const tmp = A[col]; A[col] = A[pivot]; A[pivot] = tmp;
      }
      const div = A[col][col];
      for (let j = col; j <= 8; j++) A[col][j] /= div;
      for (let r = 0; r < 8; r++) {
        if (r === col) continue;
        const f = A[r][col];
        if (f === 0) continue;
        for (let j = col; j <= 8; j++) A[r][j] -= f * A[col][j];
      }
    }

    const H = new Float64Array(9);
    for (let i = 0; i < 8; i++) H[i] = A[i][8];
    H[8] = 1;
    return H;
  }

  function applyHomography(H, u, v) {
    const w = H[6] * u + H[7] * v + H[8];
    return [
      (H[0] * u + H[1] * v + H[2]) / w,
      (H[3] * u + H[4] * v + H[5]) / w,
    ];
  }

  // Bilinear perspective warp of quad corners [TL, TR, BR, BL] (in source image px) into dstW x dstH RGBA buffer
  function warpQuadRGBA(srcRgba, srcW, srcH, corners, dstW, dstH) {
    const H = solveHomography(
      [[0, 0], [dstW, 0], [dstW, dstH], [0, dstH]],
      corners
    );
    const out = new Uint8ClampedArray(dstW * dstH * 4);
    const maxX = srcW - 1, maxY = srcH - 1;

    for (let y = 0; y < dstH; y++) {
      const py = y + 0.5;
      for (let x = 0; x < dstW; x++) {
        const px = x + 0.5;
        const w = H[6] * px + H[7] * py + H[8];
        const sx = (H[0] * px + H[1] * py + H[2]) / w;
        const sy = (H[3] * px + H[4] * py + H[5]) / w;

        const cx = sx < 0 ? 0 : (sx > maxX ? maxX : sx);
        const cy = sy < 0 ? 0 : (sy > maxY ? maxY : sy);
        const x0 = Math.floor(cx), y0 = Math.floor(cy);
        const x1 = x0 < maxX ? x0 + 1 : maxX;
        const y1 = y0 < maxY ? y0 + 1 : maxY;
        const fx = cx - x0, fy = cy - y0;
        const ifx = 1 - fx, ify = 1 - fy;

        const w00 = ifx * ify, w10 = fx * ify, w01 = ifx * fy, w11 = fx * fy;
        const o00 = (y0 * srcW + x0) * 4;
        const o10 = (y0 * srcW + x1) * 4;
        const o01 = (y1 * srcW + x0) * 4;
        const o11 = (y1 * srcW + x1) * 4;
        const dstOff = (y * dstW + x) * 4;

        out[dstOff] = Math.round(srcRgba[o00] * w00 + srcRgba[o10] * w10 + srcRgba[o01] * w01 + srcRgba[o11] * w11);
        out[dstOff + 1] = Math.round(srcRgba[o00 + 1] * w00 + srcRgba[o10 + 1] * w10 + srcRgba[o01 + 1] * w01 + srcRgba[o11 + 1] * w11);
        out[dstOff + 2] = Math.round(srcRgba[o00 + 2] * w00 + srcRgba[o10 + 2] * w10 + srcRgba[o01 + 2] * w01 + srcRgba[o11 + 2] * w11);
        out[dstOff + 3] = 255;
      }
    }
    return out;
  }

  function findSegments(profile, thresh, minLen) {
    const segs = [];
    let start = -1;
    for (let i = 0; i < profile.length; i++) {
      if (profile[i] > thresh) {
        if (start === -1) start = i;
      } else if (start !== -1) {
        if (i - start >= minLen) segs.push([start, i - 1]);
        start = -1;
      }
    }
    if (start !== -1 && profile.length - start >= minLen) {
      segs.push([start, profile.length - 1]);
    }
    return segs;
  }

  function regularizeSegments(segs) {
    if (!segs.length) return [];
    const lens = segs.map(([a, b]) => b - a + 1);
    const medLen = median(lens);
    let good = segs.filter(([a, b]) => {
      const l = b - a + 1;
      return l >= 0.65 * medLen && l <= 1.35 * medLen;
    });
    if (!good.length) return segs;

    if (good.length >= 3) {
      const centers = good.map(([a, b]) => (a + b) * 0.5);
      const diffs = [];
      for (let i = 1; i < centers.length; i++) diffs.push(centers[i] - centers[i - 1]);
      const medPitch = median(diffs);
      let bestRun = [];
      let curRun = [good[0]];
      for (let i = 1; i < good.length; i++) {
        const gap = centers[i] - centers[i - 1];
        if (gap >= 0.8 * medPitch && gap <= 1.25 * medPitch) {
          curRun.push(good[i]);
        } else {
          if (curRun.length > bestRun.length) bestRun = curRun;
          curRun = [good[i]];
        }
      }
      if (curRun.length > bestRun.length) bestRun = curRun;
      good = bestRun;
    }
    return good;
  }

  function detectGridBounds(rgba, W, H) {
    const bR = [], bG = [], bB = [];
    const bh = Math.max(2, Math.floor(H / 40));
    const bw = Math.max(2, Math.floor(W / 40));
    const pushPx = (x, y) => {
      const o = (y * W + x) * 4;
      bR.push(rgba[o]); bG.push(rgba[o + 1]); bB.push(rgba[o + 2]);
    };
    const stepX = Math.max(1, Math.floor(W / 120));
    const stepY = Math.max(1, Math.floor(H / 120));
    for (let y = 0; y < bh; y++) for (let x = 0; x < W; x += stepX) pushPx(x, y);
    for (let y = H - bh; y < H; y++) for (let x = 0; x < W; x += stepX) pushPx(x, y);
    for (let y = 0; y < H; y += stepY) for (let x = 0; x < bw; x++) pushPx(x, y);
    for (let y = 0; y < H; y += stepY) for (let x = W - bw; x < W; x++) pushPx(x, y);

    const bgR = median(bR), bgG = median(bG), bgB = median(bB);
    const bgLum = (bgR + bgG + bgB) / 3;

    const mask1 = new Uint8Array(W * H);
    const mask2 = new Uint8Array(W * H);
    for (let i = 0, p = 0; i < W * H; i++, p += 4) {
      const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
      const lum = (r + g + b) / 3;
      const dr = r - bgR, dg = g - bgG, db = b - bgB;
      const dist = Math.sqrt(dr * dr + dg * dg + db * db);
      if (lum < bgLum - 14 && lum > 45) mask1[i] = 1;
      if (dist > 18 && lum > 35 && lum < 245) mask2[i] = 1;
    }

    let bestRows = [], bestCols = [];
    for (const mask of [mask1, mask2]) {
      const rowProf = new Float32Array(H);
      for (let y = 0; y < H; y++) {
        let s = 0;
        const off = y * W;
        for (let x = 0; x < W; x++) s += mask[off + x];
        rowProf[y] = s / W;
      }

      for (const rTh of [0.45, 0.35, 0.25]) {
        const rSegs = regularizeSegments(findSegments(rowProf, rTh, Math.max(8, Math.floor(H / 30))));
        if (rSegs.length >= 5) {
          const y0 = rSegs[0][0], y1 = rSegs[rSegs.length - 1][1];
          const spanH = y1 - y0 + 1;
          const colProf = new Float32Array(W);
          for (let y = y0; y <= y1; y++) {
            const off = y * W;
            for (let x = 0; x < W; x++) colProf[x] += mask[off + x];
          }
          for (let x = 0; x < W; x++) colProf[x] /= spanH;

          for (const cTh of [0.45, 0.35, 0.25]) {
            const cSegs = regularizeSegments(findSegments(colProf, cTh, Math.max(8, Math.floor(W / 45))));
            if (cSegs.length >= 5) {
              if (rSegs.length * cSegs.length > bestRows.length * bestCols.length) {
                bestRows = rSegs;
                bestCols = cSegs;
              }
              break;
            }
          }
        }
        if (bestRows.length === 9 && bestCols.length === 18) {
          return { rSegs: bestRows, cSegs: bestCols, bgColor: [Math.round(bgR), Math.round(bgG), Math.round(bgB)] };
        }
      }
    }

    if (!bestRows.length || !bestCols.length) {
      throw new Error('Could not detect tile grid automatically. Try Photo Mode to align the 4 corners.');
    }
    return { rSegs: bestRows, cSegs: bestCols, bgColor: [Math.round(bgR), Math.round(bgG), Math.round(bgB)] };
  }

  function resizeBilinear(src, sw, sh, dw, dh) {
    const out = new Float32Array(dw * dh);
    for (let y = 0; y < dh; y++) {
      const fy = ((y + 0.5) * sh) / dh - 0.5;
      const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
      const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
      const wy = Math.max(0, Math.min(1, fy - y0));
      for (let x = 0; x < dw; x++) {
        const fx = ((x + 0.5) * sw) / dw - 0.5;
        const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
        const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
        const wx = Math.max(0, Math.min(1, fx - x0));
        const v00 = src[y0 * sw + x0], v10 = src[y0 * sw + x1];
        const v01 = src[y1 * sw + x0], v11 = src[y1 * sw + x1];
        out[y * dw + x] = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy;
      }
    }
    return out;
  }

  // Separable 3x3 Gaussian blur [1,2,1]/4 to suppress camera moire and high-frequency sensor noise
  function blur3x3(src, w, h) {
    const tmp = new Float32Array(w * h);
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const off = y * w;
      for (let x = 0; x < w; x++) {
        const xm = x > 0 ? x - 1 : 0;
        const xp = x < w - 1 ? x + 1 : w - 1;
        tmp[off + x] = (src[off + xm] + 2 * src[off + x] + src[off + xp]) * 0.25;
      }
    }
    for (let y = 0; y < h; y++) {
      const ym = y > 0 ? y - 1 : 0;
      const yp = y < h - 1 ? y + 1 : h - 1;
      for (let x = 0; x < w; x++) {
        out[y * w + x] = (tmp[ym * w + x] + 2 * tmp[y * w + x] + tmp[yp * w + x]) * 0.25;
      }
    }
    return out;
  }

  function normalizeVec(arr) {
    const n = arr.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += arr[i];
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mean;
      sq += d * d;
    }
    const std = Math.sqrt(sq / n) + 1e-6;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = (arr[i] - mean) / std;
    return out;
  }

  function dotNorm(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s / a.length;
  }

  // Shift a 24x24 normalized glyph by (dx, dy) pixels (edge-padded with background minimum value)
  function shift24(vec, dx, dy) {
    if (dx === 0 && dy === 0) return vec;
    const out = new Float32Array(576);
    let bgVal = vec[0];
    for (let i = 1; i < 576; i++) if (vec[i] < bgVal) bgVal = vec[i];
    for (let y = 0; y < 24; y++) {
      const sy = y - dy;
      for (let x = 0; x < 24; x++) {
        const sx = x - dx;
        out[y * 24 + x] = (sx >= 0 && sx < 24 && sy >= 0 && sy < 24) ? vec[sy * 24 + sx] : bgVal;
      }
    }
    return normalizeVec(out);
  }

  // Shift-tolerant NCC over small (dx, dy) offsets to absorb imperfect manual corner drags or lens distortion
  function bestShiftMatch(vec, templates, maxShift) {
    let bestD = 1, bestS = -999, bestDx = 0, bestDy = 0;
    if (maxShift <= 0) {
      for (let d = 1; d <= 9; d++) {
        if (!templates[d]) continue;
        const s = dotNorm(vec, templates[d]);
        if (s > bestS) { bestS = s; bestD = d; }
      }
      return { digit: bestD, score: bestS, dx: 0, dy: 0, aligned: vec };
    }

    // Two-stage coarse-to-fine search: step=2 across [-maxShift..maxShift], then refine +-1 around best
    let cDx = 0, cDy = 0, cBest = -999;
    const step = maxShift >= 3 ? 2 : 1;
    for (let dy = -maxShift; dy <= maxShift; dy += step) {
      for (let dx = -maxShift; dx <= maxShift; dx += step) {
        const sv = shift24(vec, dx, dy);
        for (let d = 1; d <= 9; d++) {
          if (!templates[d]) continue;
          const s = dotNorm(sv, templates[d]);
          if (s > cBest) { cBest = s; cDx = dx; cDy = dy; bestD = d; bestS = s; bestDx = dx; bestDy = dy; }
        }
      }
    }
    if (step > 1) {
      for (let dy = Math.max(-maxShift, cDy - 1); dy <= Math.min(maxShift, cDy + 1); dy++) {
        for (let dx = Math.max(-maxShift, cDx - 1); dx <= Math.min(maxShift, cDx + 1); dx++) {
          if (dx === cDx && dy === cDy) continue;
          const sv = shift24(vec, dx, dy);
          for (let d = 1; d <= 9; d++) {
            if (!templates[d]) continue;
            const s = dotNorm(sv, templates[d]);
            if (s > bestS) { bestS = s; bestD = d; bestDx = dx; bestDy = dy; }
          }
        }
      }
    }
    return { digit: bestD, score: bestS, dx: bestDx, dy: bestDy, aligned: shift24(vec, bestDx, bestDy) };
  }

  // Suppress bright gap artifacts touching the outer rim of a photo cell (digits stay centered inside the tile)
  function suppressBorderRim(fg, w, h) {
    const visited = new Uint8Array(w * h);
    const queue = new Int32Array(w * h);
    let qh = 0, qt = 0;
    const tryPush = (x, y) => {
      const idx = y * w + x;
      if (!visited[idx] && fg[idx] > 0.16) {
        visited[idx] = 1;
        queue[qt++] = idx;
      }
    };
    for (let x = 0; x < w; x++) { tryPush(x, 0); tryPush(x, h - 1); }
    for (let y = 0; y < h; y++) { tryPush(0, y); tryPush(w - 1, y); }
    while (qh < qt) {
      const idx = queue[qh++];
      const x = idx % w, y = (idx - x) / w;
      if (x > 0) tryPush(x - 1, y);
      if (x < w - 1) tryPush(x + 1, y);
      if (y > 0) tryPush(x, y - 1);
      if (y < h - 1) tryPush(x, y + 1);
    }
    // Erase border-connected bright gap pixels (guard against erasing >50% of cell)
    if (qt < w * h * 0.50) {
      for (let i = 0; i < qt; i++) fg[queue[i]] = 0;
    }
  }

  function extractCellFg(rgba, W, y0, y1, x0, x1, photoMode) {
    const h = y1 - y0 + 1, w = x1 - x0 + 1;
    const padY = Math.max(2, Math.round(h * 0.14));
    const padX = Math.max(2, Math.round(w * 0.14));
    const cy0 = y0 + padY, cy1 = y1 - padY;
    const cx0 = x0 + padX, cx1 = x1 - padX;
    const ch = cy1 - cy0 + 1, cw = cx1 - cx0 + 1;
    if (ch <= 2 || cw <= 2) return { alive: false, fg: null, cw: 0, ch: 0 };

    let cell = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++) {
      const rowOff = ((cy0 + y) * W + cx0) * 4;
      for (let x = 0; x < cw; x++) {
        const p = rowOff + x * 4;
        cell[y * cw + x] = (rgba[p] + rgba[p + 1] + rgba[p + 2]) / 3;
      }
    }

    if (photoMode) {
      cell = blur3x3(cell, cw, ch);
    }

    // Measure local tile background & contrast strictly inside the inner core (immune to outer tile-gap leakage)
    const coreSamples = [];
    const mY = Math.floor(ch * 0.16), mX = Math.floor(cw * 0.16);
    for (let y = mY; y < ch - mY; y++) {
      for (let x = mX; x < cw - mX; x++) {
        coreSamples.push(cell[y * cw + x]);
      }
    }
    const p25 = percentile(coreSamples, 25);
    const p50 = percentile(coreSamples, 50);
    const p99 = percentile(coreSamples, 99);
    const p01 = percentile(coreSamples, 1);

    const brightDiff = p99 - p50;
    const darkDiff = p50 - p01;
    const minContrast = photoMode ? 12 : 20;
    if (Math.max(brightDiff, darkDiff) < minContrast) {
      return { alive: false, fg: null, cw, ch };
    }

    const fg = new Float32Array(cw * ch);
    let mx = 0;
    if (brightDiff >= darkDiff) {
      for (let i = 0; i < cell.length; i++) {
        const v = Math.max(0, cell[i] - p25);
        fg[i] = v;
        if (v > mx) mx = v;
      }
    } else {
      const p75 = percentile(coreSamples, 75);
      for (let i = 0; i < cell.length; i++) {
        const v = Math.max(0, p75 - cell[i]);
        fg[i] = v;
        if (v > mx) mx = v;
      }
    }
    if (mx < 1e-3) return { alive: false, fg: null, cw, ch };
    for (let i = 0; i < fg.length; i++) fg[i] /= mx;

    if (photoMode) {
      suppressBorderRim(fg, cw, ch);
      let mx2 = 0;
      for (let i = 0; i < fg.length; i++) if (fg[i] > mx2) mx2 = fg[i];
      if (mx2 < 0.15) return { alive: false, fg: null, cw, ch };
      for (let i = 0; i < fg.length; i++) fg[i] /= mx2;
    }

    return { alive: true, fg, cw, ch };
  }

  let tesseractPromise = null;
  function loadTesseractCDN() {
    if (global.Tesseract) return Promise.resolve(global.Tesseract);
    if (!tesseractPromise) {
      tesseractPromise = new Promise((resolve, reject) => {
        const s = document.createElement('script');
        s.src = 'https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js';
        s.onload = () => resolve(global.Tesseract);
        s.onerror = () => reject(new Error('Failed to load Tesseract.js CDN fallback'));
        document.head.appendChild(s);
      });
    }
    return tesseractPromise;
  }

  async function ocrWithTesseractFallback(R, C, cells) {
    const Tesseract = await loadTesseractCDN();
    const cellW = 40, cellH = 40, padX = 24, padY = 24;
    const canvas = document.createElement('canvas');
    canvas.width = C * (cellW + padX) + padX;
    canvas.height = R * (cellH + padY) + padY;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = imgData.data;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        const cell = cells[r][c];
        if (!cell.alive) continue;
        const r40 = resizeBilinear(cell.fg, cell.cw, cell.ch, cellW, cellH);
        const yy = padY + r * (cellH + padY);
        const xx = padX + c * (cellW + padX);
        for (let y = 0; y < cellH; y++) {
          for (let x = 0; x < cellW; x++) {
            const v = Math.max(0, Math.min(255, Math.round(255 - r40[y * cellW + x] * 255 * 1.4)));
            const o = ((yy + y) * canvas.width + (xx + x)) * 4;
            data[o] = v; data[o + 1] = v; data[o + 2] = v; data[o + 3] = 255;
          }
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);

    const worker = await Tesseract.createWorker('eng');
    await worker.setParameters({
      tessedit_char_whitelist: '123456789',
      tessedit_pageseg_mode: '6',
    });
    const { data: { text } } = await worker.recognize(canvas);
    await worker.terminate();

    const lines = text.split(/\r?\n/).map((l) => l.replace(/[^1-9]/g, '')).filter(Boolean);
    if (lines.length !== R) return null;
    const grid = Array.from({ length: R }, () => new Array(C).fill(0));
    for (let r = 0; r < R; r++) {
      const aliveCols = [];
      for (let c = 0; c < C; c++) if (cells[r][c].alive) aliveCols.push(c);
      if (lines[r].length !== aliveCols.length) return null;
      for (let i = 0; i < aliveCols.length; i++) {
        grid[r][aliveCols[i]] = parseInt(lines[r][i], 10);
      }
    }
    return grid;
  }

  async function classifyGridCells(rgba, W, rSegs, cSegs, photoMode) {
    const R = rSegs.length, C = cSegs.length;
    const rawTemplates = global.MAKE10_TEMPLATES || {};
    const templates = {};
    for (let d = 1; d <= 9; d++) {
      if (rawTemplates[String(d)]) {
        templates[d] = normalizeVec(Float32Array.from(rawTemplates[String(d)]));
      }
    }

    const maxShift = photoMode ? 3 : 0;
    const cells = Array.from({ length: R }, () => new Array(C));
    const grid = Array.from({ length: R }, () => new Array(C).fill(0));
    let totalBestScore = 0, aliveCount = 0;

    for (let r = 0; r < R; r++) {
      const [y0, y1] = rSegs[r];
      for (let c = 0; c < C; c++) {
        const [x0, x1] = cSegs[c];
        const info = extractCellFg(rgba, W, y0, y1, x0, x1, photoMode);
        if (!info.alive) {
          cells[r][c] = { alive: false, vec: null, aligned: null };
          grid[r][c] = 0;
          continue;
        }
        const v24 = normalizeVec(resizeBilinear(info.fg, info.cw, info.ch, 24, 24));
        const match = bestShiftMatch(v24, templates, maxShift);
        cells[r][c] = { alive: true, fg: info.fg, cw: info.cw, ch: info.ch, vec: v24, aligned: match.aligned };
        grid[r][c] = match.digit;
        totalBestScore += match.score;
        aliveCount++;
      }
    }

    const avgTemplateConf = aliveCount > 0 ? totalBestScore / aliveCount : 0;

    // Fallback to Tesseract.js if the font/skin is completely unfamiliar
    if (avgTemplateConf < (photoMode ? 0.56 : 0.72) && typeof document !== 'undefined') {
      try {
        const tessGrid = await ocrWithTesseractFallback(R, C, cells);
        if (tessGrid) {
          for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) grid[r][c] = tessGrid[r][c];
        }
      } catch (_) {
        // Keep template classification if offline
      }
    }

    // Self-consistency centroid refinement (2 passes in photo mode to adapt to camera blur/font!)
    const refinePasses = photoMode ? 2 : 1;
    let uncertainCells = [];
    for (let pass = 0; pass < refinePasses; pass++) {
      const centroids = {};
      for (let d = 1; d <= 9; d++) {
        const samples = [];
        for (let r = 0; r < R; r++) {
          for (let c = 0; c < C; c++) {
            if (cells[r][c].alive && grid[r][c] === d) samples.push(cells[r][c].aligned);
          }
        }
        if (samples.length >= 2) {
          const meanV = new Float32Array(576);
          for (const s of samples) for (let i = 0; i < 576; i++) meanV[i] += s[i];
          for (let i = 0; i < 576; i++) meanV[i] /= samples.length;
          centroids[d] = normalizeVec(meanV);
        } else if (templates[d]) {
          centroids[d] = templates[d];
        }
      }

      uncertainCells = [];
      for (let r = 0; r < R; r++) {
        for (let c = 0; c < C; c++) {
          if (!cells[r][c].alive) continue;
          const m = bestShiftMatch(cells[r][c].vec, centroids, photoMode ? 3 : 0);
          cells[r][c].aligned = m.aligned;

          const scores = [];
          let curS = -999;
          for (let d = 1; d <= 9; d++) {
            if (!centroids[d]) continue;
            const s = dotNorm(m.aligned, centroids[d]);
            scores.push(s);
            if (d === grid[r][c]) curS = s;
          }
          scores.sort((a, b) => b - a);
          const margin = scores.length > 1 ? scores[0] - scores[1] : 1;
          if (m.digit !== grid[r][c] && m.score - curS > (photoMode ? 0.05 : 0.10)) {
            grid[r][c] = m.digit;
          }
          if (pass === refinePasses - 1 && (m.score < (photoMode ? 0.68 : 0.78) || margin < 0.035)) {
            uncertainCells.push([r, c]);
          }
        }
      }
    }

    return { grid, uncertainCells, avgConfidence: avgTemplateConf };
  }

  async function extractBoardFromImageElement(imgEl) {
    const t0 = performance.now();
    const W = imgEl.naturalWidth || imgEl.width;
    const H = imgEl.naturalHeight || imgEl.height;
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(imgEl, 0, 0, W, H);
    const rgba = ctx.getImageData(0, 0, W, H).data;

    const { rSegs, cSegs, bgColor } = detectGridBounds(rgba, W, H);
    const { grid, uncertainCells, avgConfidence } = await classifyGridCells(rgba, W, rSegs, cSegs, false);

    return {
      rows: rSegs.length,
      cols: cSegs.length,
      grid,
      row_bounds: rSegs,
      col_bounds: cSegs,
      image_width: W,
      image_height: H,
      bg_color: bgColor,
      uncertain_cells: uncertainCells,
      avg_confidence: avgConfidence,
      elapsed_ms: Math.round(performance.now() - t0),
    };
  }

  // Fit best periodic grid lines [start, end] across `count` cells by MINIMIZING along-line roughness.
  // Inter-tile gap lines have near-zero roughness (uniform color), whereas digit centers have huge roughness!
  function fitPeriodicSmoothGaps(roughness, nomStart, nomEnd, count, rad) {
    const n = roughness.length;
    let bestCost = Infinity, bestS = nomStart, bestE = nomEnd;
    const sMin = Math.max(2, nomStart - rad);
    const sMax = Math.min(n - 3, nomStart + rad);
    const eMin = Math.max(2, nomEnd - rad);
    const eMax = Math.min(n - 3, nomEnd + rad);
    for (let s = sMin; s <= sMax; s++) {
      for (let e = eMin; e <= eMax; e++) {
        if (e - s < count * 16) continue;
        let gapSum = 0;
        let midSum = 0;
        const step = (e - s) / count;
        for (let k = 0; k <= count; k++) {
          const idx = Math.round(s + k * step);
          // Interior gap lines (k=1..count-1) are strongest; outer edges (k=0, count) also smooth
          const w = (k === 0 || k === count) ? 0.6 : 1.0;
          gapSum += roughness[idx] * w;
          if (k < count) {
            const mid = Math.round(s + (k + 0.5) * step);
            midSum += roughness[mid];
          }
        }
        // Minimize ratio of gap roughness to tile-interior roughness (+ mild drift regularization)
        const drift = Math.abs(s - nomStart) + Math.abs(e - nomEnd);
        const cost = (gapSum / (midSum + 1e-3)) * (1.0 + drift * 0.008);
        if (cost < bestCost) {
          bestCost = cost;
          bestS = s;
          bestE = e;
        }
      }
    }
    return [bestS, bestE];
  }

  // Refine 4 user-dragged corners [TL, TR, BR, BL] by snapping warped inter-tile gap lines independently on top/bottom/left/right!
  function refineQuadCornersOnce(srcRgba, srcW, srcH, corners, R, C, rad) {
    const tilePx = 44;
    const margin = Math.max(22, rad + 6);
    const dstW = C * tilePx + margin * 2;
    const dstH = R * tilePx + margin * 2;

    const H = solveHomography(
      [[margin, margin], [margin + C * tilePx, margin], [margin + C * tilePx, margin + R * tilePx], [margin, margin + R * tilePx]],
      corners
    );

    const lum = new Float32Array(dstW * dstH);
    const maxX = srcW - 1, maxY = srcH - 1;
    for (let y = 0; y < dstH; y++) {
      const py = y + 0.5;
      for (let x = 0; x < dstW; x++) {
        const px = x + 0.5;
        const w = H[6] * px + H[7] * py + H[8];
        const sx = Math.max(0, Math.min(maxX, (H[0] * px + H[1] * py + H[2]) / w));
        const sy = Math.max(0, Math.min(maxY, (H[3] * px + H[4] * py + H[5]) / w));
        const o = (Math.round(sy) * srcW + Math.round(sx)) * 4;
        lum[y * dstW + x] = (srcRgba[o] + srcRgba[o + 1] + srcRgba[o + 2]) / 3;
      }
    }

    // Use top/bottom 35% bands and left/right 35% bands so large corner shear doesn't blur gap lines!
    const gridH = R * tilePx, gridW = C * tilePx;
    const bandY1 = margin + Math.round(gridH * 0.35);
    const bandY2 = margin + Math.round(gridH * 0.65);
    const bandX1 = margin + Math.round(gridW * 0.35);
    const bandX2 = margin + Math.round(gridW * 0.65);

    const colRoughTop = new Float32Array(dstW);
    const colRoughBot = new Float32Array(dstW);
    for (let x = 0; x < dstW; x++) {
      let st = 0, sb = 0, ct = 0, cb = 0;
      for (let y = margin + 2; y < bandY1 - 2; y++) {
        st += Math.abs(lum[(y + 2) * dstW + x] - lum[(y - 2) * dstW + x]); ct++;
      }
      for (let y = bandY2 + 2; y < margin + gridH - 2; y++) {
        sb += Math.abs(lum[(y + 2) * dstW + x] - lum[(y - 2) * dstW + x]); cb++;
      }
      colRoughTop[x] = ct ? st / ct : 0;
      colRoughBot[x] = cb ? sb / cb : 0;
    }

    const rowRoughLeft = new Float32Array(dstH);
    const rowRoughRight = new Float32Array(dstH);
    for (let y = 0; y < dstH; y++) {
      const rowOff = y * dstW;
      let sl = 0, sr = 0, cl = 0, cr = 0;
      for (let x = margin + 2; x < bandX1 - 2; x++) {
        sl += Math.abs(lum[rowOff + x + 2] - lum[rowOff + x - 2]); cl++;
      }
      for (let x = bandX2 + 2; x < margin + gridW - 2; x++) {
        sr += Math.abs(lum[rowOff + x + 2] - lum[rowOff + x - 2]); cr++;
      }
      rowRoughLeft[y] = cl ? sl / cl : 0;
      rowRoughRight[y] = cr ? sr / cr : 0;
    }

    const [tx0, tx1] = fitPeriodicSmoothGaps(colRoughTop, margin, margin + gridW, C, rad);
    const [bx0, bx1] = fitPeriodicSmoothGaps(colRoughBot, margin, margin + gridW, C, rad);
    const [ly0, ly1] = fitPeriodicSmoothGaps(rowRoughLeft, margin, margin + gridH, R, rad);
    const [ry0, ry1] = fitPeriodicSmoothGaps(rowRoughRight, margin, margin + gridH, R, rad);

    // Band centers are at 0.175 and 0.825 (span = 0.65 -> extrapolate by 0.175/0.65 = 0.269)
    const ext = 0.175 / 0.65;
    const xTL = tx0 - (bx0 - tx0) * ext;
    const xBL = bx0 + (bx0 - tx0) * ext;
    const xTR = tx1 - (bx1 - tx1) * ext;
    const xBR = bx1 + (bx1 - tx1) * ext;

    const yTL = ly0 - (ry0 - ly0) * ext;
    const yTR = ry0 + (ry0 - ly0) * ext;
    const yBL = ly1 - (ry1 - ly1) * ext;
    const yBR = ry1 + (ry1 - ly1) * ext;

    return [
      applyHomography(H, xTL, yTL),
      applyHomography(H, xTR, yTR),
      applyHomography(H, xBR, yBR),
      applyHomography(H, xBL, yBL),
    ];
  }

  function refineQuadCorners(srcRgba, srcW, srcH, corners, R, C) {
    const pass1 = refineQuadCornersOnce(srcRgba, srcW, srcH, corners, R, C, 16);
    return refineQuadCornersOnce(srcRgba, srcW, srcH, pass1, R, C, 8);
  }

  // Photo Mode: warp 4 user-aligned corners [TL, TR, BR, BL] -> auto-snap -> flat R x C board & extract digits
  async function extractBoardFromQuad(imgEl, corners, R, C) {
    const t0 = performance.now();
    const srcW = imgEl.naturalWidth || imgEl.width;
    const srcH = imgEl.naturalHeight || imgEl.height;
    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = srcW;
    srcCanvas.height = srcH;
    const srcCtx = srcCanvas.getContext('2d');
    srcCtx.drawImage(imgEl, 0, 0, srcW, srcH);
    const srcRgba = srcCtx.getImageData(0, 0, srcW, srcH).data;

    // Auto-snap corners onto the exact inter-tile gap grid (absorbs +-10px manual drag imprecision!)
    const snappedCorners = refineQuadCorners(srcRgba, srcW, srcH, corners, R, C);

    const tilePx = 48;
    const dstW = C * tilePx;
    const dstH = R * tilePx;
    const warpedRgba = warpQuadRGBA(srcRgba, srcW, srcH, snappedCorners, dstW, dstH);

    // Exact uniform cell bounds (leaving ~2px inter-tile gap margin)
    const rSegs = [];
    const cSegs = [];
    for (let r = 0; r < R; r++) rSegs.push([r * tilePx + 2, (r + 1) * tilePx - 3]);
    for (let c = 0; c < C; c++) cSegs.push([c * tilePx + 2, (c + 1) * tilePx - 3]);

    // Estimate background color from inter-tile gap lines
    const gR = [], gG = [], gB = [];
    for (let r = 1; r < R; r++) {
      const y = r * tilePx;
      for (let x = 0; x < dstW; x += 6) {
        const o = (y * dstW + x) * 4;
        gR.push(warpedRgba[o]); gG.push(warpedRgba[o + 1]); gB.push(warpedRgba[o + 2]);
      }
    }
    const bgColor = gR.length
      ? [Math.round(median(gR)), Math.round(median(gG)), Math.round(median(gB))]
      : [162, 178, 159];

    const { grid, uncertainCells, avgConfidence } = await classifyGridCells(warpedRgba, dstW, rSegs, cSegs, true);

    // Render rectified photo to a data URL so Screenshot Overlay works seamlessly on warped photos!
    let warpedDataUrl = null;
    if (typeof document !== 'undefined') {
      const outCanvas = document.createElement('canvas');
      outCanvas.width = dstW;
      outCanvas.height = dstH;
      const outCtx = outCanvas.getContext('2d');
      if (outCtx && typeof outCtx.createImageData === 'function') {
        const imgData = outCtx.createImageData(dstW, dstH);
        imgData.data.set(warpedRgba);
        outCtx.putImageData(imgData, 0, 0);
        if (typeof outCanvas.toDataURL === 'function') {
          warpedDataUrl = outCanvas.toDataURL('image/png');
        }
      }
    }

    return {
      rows: R,
      cols: C,
      grid,
      row_bounds: rSegs,
      col_bounds: cSegs,
      image_width: dstW,
      image_height: dstH,
      bg_color: bgColor,
      uncertain_cells: uncertainCells,
      avg_confidence: avgConfidence,
      snapped_corners: snappedCorners,
      warped_data_url: warpedDataUrl,
      elapsed_ms: Math.round(performance.now() - t0),
    };
  }

  global.solveHomography = solveHomography;
  global.applyHomography = applyHomography;
  global.extractBoardFromImageElement = extractBoardFromImageElement;
  global.extractBoardFromQuad = extractBoardFromQuad;
})(typeof window !== 'undefined' ? window : globalThis);
