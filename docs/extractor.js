// Client-side Make 10 grid detector & digit extractor (Canvas 2D + 24x24 NCC + self-consistency + Tesseract.js fallback)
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
    // Sample border pixels for median background RGB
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
      throw new Error('Could not detect tile grid in image. Make sure the full game board is visible.');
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

  function extractCellFg(rgba, W, y0, y1, x0, x1) {
    const h = y1 - y0 + 1, w = x1 - x0 + 1;
    const padY = Math.max(2, Math.round(h * 0.14));
    const padX = Math.max(2, Math.round(w * 0.14));
    const cy0 = y0 + padY, cy1 = y1 - padY;
    const cx0 = x0 + padX, cx1 = x1 - padX;
    const ch = cy1 - cy0 + 1, cw = cx1 - cx0 + 1;
    if (ch <= 2 || cw <= 2) return { alive: false, fg: null, cw: 0, ch: 0 };

    const cell = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++) {
      const rowOff = ((cy0 + y) * W + cx0) * 4;
      for (let x = 0; x < cw; x++) {
        const p = rowOff + x * 4;
        cell[y * cw + x] = (rgba[p] + rgba[p + 1] + rgba[p + 2]) / 3;
      }
    }

    const p25 = percentile(cell, 25);
    const p50 = percentile(cell, 50);
    const p99 = percentile(cell, 99);
    const p01 = percentile(cell, 1);

    const brightDiff = p99 - p50;
    const darkDiff = p50 - p01;
    if (Math.max(brightDiff, darkDiff) < 20) {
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
      const p75 = percentile(cell, 75);
      for (let i = 0; i < cell.length; i++) {
        const v = Math.max(0, p75 - cell[i]);
        fg[i] = v;
        if (v > mx) mx = v;
      }
    }
    if (mx < 1e-3) return { alive: false, fg: null, cw, ch };
    for (let i = 0; i < fg.length; i++) fg[i] /= mx;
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
    const R = rSegs.length, C = cSegs.length;

    // Prepare normalized 24x24 built-in templates
    const rawTemplates = global.MAKE10_TEMPLATES || {};
    const templates = {};
    for (let d = 1; d <= 9; d++) {
      if (rawTemplates[String(d)]) {
        templates[d] = normalizeVec(Float32Array.from(rawTemplates[String(d)]));
      }
    }

    const cells = Array.from({ length: R }, () => new Array(C));
    const grid = Array.from({ length: R }, () => new Array(C).fill(0));
    let totalBestScore = 0, aliveCount = 0;

    for (let r = 0; r < R; r++) {
      const [y0, y1] = rSegs[r];
      for (let c = 0; c < C; c++) {
        const [x0, x1] = cSegs[c];
        const info = extractCellFg(rgba, W, y0, y1, x0, x1);
        if (!info.alive) {
          cells[r][c] = { alive: false, vec: null };
          grid[r][c] = 0;
          continue;
        }
        const v24 = normalizeVec(resizeBilinear(info.fg, info.cw, info.ch, 24, 24));
        cells[r][c] = { alive: true, fg: info.fg, cw: info.cw, ch: info.ch, vec: v24 };

        let bestD = 1, bestS = -999;
        for (let d = 1; d <= 9; d++) {
          if (!templates[d]) continue;
          const s = dotNorm(v24, templates[d]);
          if (s > bestS) { bestS = s; bestD = d; }
        }
        grid[r][c] = bestD;
        totalBestScore += bestS;
        aliveCount++;
      }
    }

    const avgTemplateConf = aliveCount > 0 ? totalBestScore / aliveCount : 0;

    // If screenshot uses an unfamiliar font/theme (low template confidence), automatically try Tesseract.js!
    if (avgTemplateConf < 0.72) {
      try {
        const tessGrid = await ocrWithTesseractFallback(R, C, cells);
        if (tessGrid) {
          for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) grid[r][c] = tessGrid[r][c];
        }
      } catch (_) {
        // Keep template classification if offline
      }
    }

    // Self-consistency centroid refinement using the screenshot's own glyphs
    const centroids = {};
    for (let d = 1; d <= 9; d++) {
      const samples = [];
      for (let r = 0; r < R; r++) {
        for (let c = 0; c < C; c++) {
          if (cells[r][c].alive && grid[r][c] === d) samples.push(cells[r][c].vec);
        }
      }
      if (samples.length >= 2) {
        const meanV = new Float32Array(24 * 24);
        for (const s of samples) for (let i = 0; i < meanV.length; i++) meanV[i] += s[i];
        for (let i = 0; i < meanV.length; i++) meanV[i] /= samples.length;
        centroids[d] = normalizeVec(meanV);
      } else if (templates[d]) {
        centroids[d] = templates[d];
      }
    }

    const uncertainCells = [];
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        if (!cells[r][c].alive) continue;
        const vec = cells[r][c].vec;
        const scores = [];
        let bestD = grid[r][c], bestS = -999, curS = -999;
        for (let d = 1; d <= 9; d++) {
          if (!centroids[d]) continue;
          const s = dotNorm(vec, centroids[d]);
          scores.push(s);
          if (s > bestS) { bestS = s; bestD = d; }
          if (d === grid[r][c]) curS = s;
        }
        scores.sort((a, b) => b - a);
        const margin = scores.length > 1 ? scores[0] - scores[1] : 1;
        if (bestD !== grid[r][c] && bestS - curS > 0.10) {
          grid[r][c] = bestD;
        }
        if (bestS < 0.78 || margin < 0.035) {
          uncertainCells.push([r, c]);
        }
      }
    }

    const elapsedMs = Math.round(performance.now() - t0);
    return {
      rows: R,
      cols: C,
      grid,
      row_bounds: rSegs,
      col_bounds: cSegs,
      image_width: W,
      image_height: H,
      bg_color: bgColor,
      uncertain_cells: uncertainCells,
      elapsed_ms: elapsedMs,
    };
  }

  global.extractBoardFromImageElement = extractBoardFromImageElement;
})(typeof window !== 'undefined' ? window : globalThis);
