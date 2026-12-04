// Ultra-fast Make 10 Solver Web Worker (also importable in Node for benchmarking)
// Uses flat Uint32Array bitmasks (256 bits) + zero-allocation inner loops.

'use strict';

const HEURISTICS = [
  { w_rem: 18, def9: 500, def8: 350, def7: 200, def6: 120, c9: 25, c8: 15, c7:  8, c6: 3, los: 2.5, losH: 4.0, ctr: 0.0, eadj: 0.0, noise:  0 },
  { w_rem: 22, def9: 800, def8: 500, def7: 300, def6: 150, c9: 30, c8: 20, c7: 10, c6: 4, los: 2.0, losH: 5.0, ctr: 1.0, eadj: 0.5, noise:  0 },
  { w_rem: 25, def9:1200, def8: 700, def7: 400, def6: 200, c9: 35, c8: 22, c7: 12, c6: 5, los: 3.0, losH: 6.0, ctr: 0.0, eadj: 0.5, noise:  0 },
  { w_rem: 15, def9: 600, def8: 400, def7: 250, def6: 120, c9: 20, c8: 12, c7:  6, c6: 2, los: 4.0, losH: 6.0, ctr: 2.0, eadj: 0.5, noise:  0 },
  { w_rem: 30, def9:1000, def8: 600, def7: 350, def6: 180, c9: 18, c8: 12, c7:  6, c6: 2, los: 2.0, losH: 3.0, ctr: 1.5, eadj: 0.0, noise:  0 },
  { w_rem: 20, def9: 700, def8: 450, def7: 250, def6: 120, c9: 25, c8: 15, c7:  8, c6: 3, los: 2.5, losH: 4.0, ctr: 0.5, eadj: 0.5, noise: 14 },
  { w_rem: 24, def9: 900, def8: 550, def7: 320, def6: 160, c9: 28, c8: 18, c7: 10, c6: 4, los: 2.0, losH: 5.0, ctr: 1.0, eadj: 0.0, noise: 18 },
  { w_rem: 12, def9: 900, def8: 550, def7: 300, def6: 150, c9: 40, c8: 28, c7: 16, c6: 8, los: 2.0, losH: 5.0, ctr: 1.0, eadj: 1.0, noise: 10 },
  { w_rem: 28, def9: 800, def8: 500, def7: 280, def6: 140, c9: 22, c8: 14, c7:  8, c6: 3, los: 3.0, losH: 5.0, ctr: 2.0, eadj: 0.5, noise: 16 },
];

// Fast deterministic xorshift32 PRNG
function makeRng(seed) {
  let x = (seed | 0) || 123456789;
  return function next() {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return (x >>> 0) / 4294967296;
  };
}

class Make10Engine {
  constructor(grid) {
    this.R = grid.length;
    this.C = grid[0].length;
    this.N = this.R * this.C;
    this.W = (this.N + 31) >>> 5; // number of 32-bit words (6 for 9x18=162)
    this.initFlat = new Uint8Array(this.N);
    this.totalAlive = 0;
    this.totalSum = 0;
    for (let r = 0; r < this.R; r++) {
      for (let c = 0; c < this.C; c++) {
        const v = grid[r][c] | 0;
        this.initFlat[r * this.C + c] = v;
        if (v > 0) {
          this.totalAlive++;
          this.totalSum += v;
        }
      }
    }
    this.rootMask = new Uint32Array(this.W);
    for (let i = 0; i < this.N; i++) {
      if (this.initFlat[i] > 0) {
        this.rootMask[i >>> 5] |= (1 << (i & 31));
      }
    }
    this.theoreticalMax = this.computeTheoreticalMax(this.rootMask);

    // Preallocated scratch buffers (zero allocations in hot loops)
    this.gBuf = new Uint8Array(this.N);
    this.colSum = new Int32Array(this.C);
    this.colCnt = new Int32Array(this.C);
    this.topCnt = new Int32Array(this.C);
    this.botCnt = new Int32Array(this.C);
    this.cntBuf = new Int32Array(10);
    // Moves buffer: packed 5 bytes per move (r1, c1, r2, c2, tiles), max 4096 moves
    this.movesBuf = new Uint8Array(4096 * 5);
    this.tmpMask = new Uint32Array(this.W);
  }

  hashMask(buf, off) {
    let h1 = 2166136261 >>> 0;
    let h2 = 0x9e3779b9 >>> 0;
    const W = this.W;
    for (let i = 0; i < W; i++) {
      const v = buf[off + i] >>> 0;
      h1 = Math.imul(h1 ^ v, 16777619) >>> 0;
      h2 = Math.imul(h2 ^ (v + (i * 0x85ebca6b)), 0xc2b2ae35) >>> 0;
    }
    h1 ^= h1 >>> 16;
    h2 ^= h2 >>> 15;
    // Combine into 53-bit safe integer key for ultra-fast JS Map/Set or numeric sort
    return (h1 >>> 0) * 2097152 + (h2 & 0x1fffff);
  }

  masksEqual(a, offA, b, offB) {
    const W = this.W;
    for (let i = 0; i < W; i++) {
      if (a[offA + i] !== b[offB + i]) return false;
    }
    return true;
  }

  computeTheoreticalMax(mask) {
    const cnt = new Int32Array(10);
    let alive = 0, sum = 0;
    const flat = this.initFlat;
    for (let i = 0; i < this.N; i++) {
      if ((mask[i >>> 5] >>> (i & 31)) & 1) {
        const v = flat[i];
        cnt[v]++;
        alive++;
        sum += v;
      }
    }
    let s1 = cnt[1], s2 = cnt[2], s3 = cnt[3], s4 = cnt[4];
    const un9 = Math.max(0, cnt[9] - s1); s1 = Math.max(0, s1 - cnt[9]);
    const m82 = Math.min(cnt[8], s2); const r8 = cnt[8] - m82; s2 -= m82;
    const m81 = Math.min(r8, s1 >> 1); const un8 = r8 - m81; s1 -= m81 * 2;
    const m73 = Math.min(cnt[7], s3); let r7 = cnt[7] - m73; s3 -= m73;
    const m721 = Math.min(r7, Math.min(s2, s1)); r7 -= m721; s2 -= m721; s1 -= m721;
    const m71 = Math.min(r7, (s1 / 3) | 0); const un7 = r7 - m71; s1 -= m71 * 3;
    const avail6 = s1 + s2 * 2 + s3 * 3 + s4 * 4;
    const un6 = Math.max(0, cnt[6] - ((avail6 / 4) | 0));
    const remFor5 = Math.max(0, avail6 - cnt[6] * 4);
    const un5 = ((cnt[5] & 1) === 1 && remFor5 < 5) ? 1 : 0;

    let minLeft = un9 + un8 + un7 + un6 + un5;
    if (minLeft === 0 && (sum % 10 !== 0)) {
      minLeft = cnt[sum % 10] > 0 ? 1 : 2;
    }
    return Math.max(0, alive - minLeft);
  }

  // Fill this.movesBuf and return number of canonical moves summing to 10
  getMoves(maskBuf, maskOff) {
    const R = this.R, C = this.C, N = this.N;
    const g = this.gBuf;
    const flat = this.initFlat;
    for (let i = 0; i < N; i++) {
      g[i] = ((maskBuf[maskOff + (i >>> 5)] >>> (i & 31)) & 1) ? flat[i] : 0;
    }

    const colSum = this.colSum;
    const colCnt = this.colCnt;
    const topCnt = this.topCnt;
    const botCnt = this.botCnt;
    const moves = this.movesBuf;
    let mCount = 0;

    for (let r1 = 0; r1 < R; r1++) {
      const r1Off = r1 * C;
      for (let c = 0; c < C; c++) {
        colSum[c] = 0;
        colCnt[c] = 0;
        topCnt[c] = g[r1Off + c] > 0 ? 1 : 0;
      }
      for (let r2 = r1; r2 < R; r2++) {
        const r2Off = r2 * C;
        for (let c = 0; c < C; c++) {
          const v = g[r2Off + c];
          if (v > 0) {
            colSum[c] += v;
            colCnt[c]++;
            botCnt[c] = 1;
          } else {
            botCnt[c] = 0;
          }
        }
        let c1 = 0, curSum = 0, curCnt = 0, curTop = 0, curBot = 0;
        for (let c2 = 0; c2 < C; c2++) {
          curSum += colSum[c2];
          curCnt += colCnt[c2];
          curTop += topCnt[c2];
          curBot += botCnt[c2];
          while (curSum > 10 && c1 <= c2) {
            curSum -= colSum[c1];
            curCnt -= colCnt[c1];
            curTop -= topCnt[c1];
            curBot -= botCnt[c1];
            c1++;
          }
          if (curSum === 10 && colCnt[c2] > 0) {
            let tc1 = c1, tTop = curTop, tBot = curBot;
            while (tc1 < c2 && colCnt[tc1] === 0) {
              tTop -= topCnt[tc1];
              tBot -= botCnt[tc1];
              tc1++;
            }
            if (tTop > 0 && tBot > 0 && colCnt[tc1] > 0) {
              const p = mCount * 5;
              moves[p] = r1;
              moves[p + 1] = tc1;
              moves[p + 2] = r2;
              moves[p + 3] = c2;
              moves[p + 4] = curCnt;
              mCount++;
            }
          }
        }
      }
    }
    return mCount;
  }

  evalDepthState(maskBuf, maskOff, cleared, hp, randVal) {
    const R = this.R, C = this.C, N = this.N;
    const g = this.gBuf;
    const flat = this.initFlat;
    const cnt = this.cntBuf;
    cnt.fill(0);

    for (let i = 0; i < N; i++) {
      if ((maskBuf[maskOff + (i >>> 5)] >>> (i & 31)) & 1) {
        const v = flat[i];
        g[i] = v;
        cnt[v]++;
      } else {
        g[i] = 0;
      }
    }

    let s1 = cnt[1], s2 = cnt[2], s3 = cnt[3], s4 = cnt[4];
    const un9 = cnt[9] > s1 ? cnt[9] - s1 : 0; s1 = s1 > cnt[9] ? s1 - cnt[9] : 0;
    const m82 = cnt[8] < s2 ? cnt[8] : s2; const r8 = cnt[8] - m82; s2 -= m82;
    const m81 = r8 < (s1 >> 1) ? r8 : (s1 >> 1); const un8 = r8 - m81; s1 -= m81 * 2;
    const m73 = cnt[7] < s3 ? cnt[7] : s3; let r7 = cnt[7] - m73; s3 -= m73;
    const min21 = s2 < s1 ? s2 : s1;
    const m721 = r7 < min21 ? r7 : min21; r7 -= m721; s2 -= m721; s1 -= m721;
    const s1d3 = (s1 / 3) | 0;
    const m71 = r7 < s1d3 ? r7 : s1d3; const un7 = r7 - m71; s1 -= m71 * 3;
    const avail6 = s1 + (s2 << 1) + s3 * 3 + (s4 << 2);
    const cap6 = avail6 >> 2;
    const un6 = cnt[6] > cap6 ? cnt[6] - cap6 : 0;

    let los = 0, losH = 0;
    for (let r = 0; r < R; r++) {
      let prev = 0;
      const rOff = r * C;
      for (let c = 0; c < C; c++) {
        const v = g[rOff + c];
        if (v) {
          if (prev && prev + v === 10) {
            los++;
            if (prev >= 8 || v >= 8) losH++;
          }
          prev = v;
        }
      }
    }
    for (let c = 0; c < C; c++) {
      let prev = 0;
      for (let r = 0; r < R; r++) {
        const v = g[r * C + c];
        if (v) {
          if (prev && prev + v === 10) {
            los++;
            if (prev >= 8 || v >= 8) losH++;
          }
          prev = v;
        }
      }
    }

    let ctr = 0, eadj = 0;
    if (hp.ctr !== 0 || hp.eadj !== 0) {
      for (let r = 0; r < R; r++) {
        const rOff = r * C;
        for (let c = 0; c < C; c++) {
          if (g[rOff + c] === 0) {
            if (r > 0 && r < R - 1 && c > 0 && c < C - 1) ctr++;
            if (r + 1 < R && g[rOff + C + c] === 0) eadj++;
            if (c + 1 < C && g[rOff + c + 1] === 0) eadj++;
          }
        }
      }
    }

    const rem = this.totalAlive - cleared;
    return hp.w_rem * rem
      - (un9 * hp.def9 + un8 * hp.def8 + un7 * hp.def7 + un6 * hp.def6)
      - (cnt[9] * hp.c9 + cnt[8] * hp.c8 + cnt[7] * hp.c7 + cnt[6] * hp.c6)
      + hp.los * los + hp.losH * losH
      + hp.ctr * ctr + hp.eadj * eadj
      + randVal;
  }

  depthBeamSearch(startMask, startCleared, maxWidth, hp, seed, deadline) {
    const W = this.W, C = this.C;
    const rng = makeRng(seed);
    const target = this.theoreticalMax;
    const estDepth = Math.max(20, this.totalAlive >> 1);

    // Store layers compactly for path reconstruction
    const layerMasks = [];
    const layerParent = [];
    const layerMove = []; // packed uint32: r1 | (c1<<5) | (r2<<10) | (c2<<15) | (tiles<<20)
    const layerCleared = [];

    const m0 = new Uint32Array(W);
    m0.set(startMask);
    layerMasks.push(m0);
    layerParent.push(new Int32Array([-1]));
    layerMove.push(new Uint32Array([0]));
    layerCleared.push(new Uint16Array([startCleared]));

    let bestCleared = startCleared;
    let bestDepth = 0;
    let bestIdx = 0;
    let curWidth = maxWidth;

    const seen = new Map(); // hash -> index in cand list (for O(1) dedup!)

    for (let depth = 0; depth < 130; depth++) {
      const stepStart = performance.now();
      if (stepStart >= deadline) break;

      const curMasks = layerMasks[depth];
      const curCleared = layerCleared[depth];
      const curLen = curCleared.length;
      if (curLen === 0) break;

      // Candidate storage
      const cap = Math.max(256, curLen * 18);
      let candMasks = new Uint32Array(cap * W);
      let candParent = new Int32Array(cap);
      let candMove = new Uint32Array(cap);
      let candCleared = new Uint16Array(cap);
      let candScore = new Float32Array(cap);
      let candLen = 0;
      let candCap = cap;

      seen.clear();
      const tmp = this.tmpMask;

      for (let i = 0; i < curLen; i++) {
        const mOff = i * W;
        const mCount = this.getMoves(curMasks, mOff);
        const moves = this.movesBuf;
        const baseCleared = curCleared[i];

        for (let m = 0; m < mCount; m++) {
          const mp = m * 5;
          const r1 = moves[mp], c1 = moves[mp + 1], r2 = moves[mp + 2], c2 = moves[mp + 3], tiles = moves[mp + 4];
          for (let w = 0; w < W; w++) tmp[w] = curMasks[mOff + w];
          for (let r = r1; r <= r2; r++) {
            const rOff = r * C;
            for (let c = c1; c <= c2; c++) {
              const idx = rOff + c;
              tmp[idx >>> 5] &= ~(1 << (idx & 31));
            }
          }
          const h = this.hashMask(tmp, 0);
          const nc = baseCleared + tiles;
          const randVal = hp.noise > 0 ? (rng() * 2 - 1) * hp.noise : 0;
          const sc = this.evalDepthState(tmp, 0, nc, hp, randVal);

          const existing = seen.get(h);
          if (existing !== undefined) {
            // Confirm mask equality; keep higher score
            if (this.masksEqual(tmp, 0, candMasks, existing * W)) {
              if (sc > candScore[existing]) {
                candScore[existing] = sc;
                candParent[existing] = i;
                candMove[existing] = r1 | (c1 << 5) | (r2 << 10) | (c2 << 15) | (tiles << 20);
                candCleared[existing] = nc;
              }
              continue;
            }
          }

          if (candLen >= candCap) {
            candCap = candCap * 2;
            const nm = new Uint32Array(candCap * W); nm.set(candMasks); candMasks = nm;
            const np = new Int32Array(candCap); np.set(candParent); candParent = np;
            const nv = new Uint32Array(candCap); nv.set(candMove); candMove = nv;
            const ncArr = new Uint16Array(candCap); ncArr.set(candCleared); candCleared = ncArr;
            const ns = new Float32Array(candCap); ns.set(candScore); candScore = ns;
          }

          const dstOff = candLen * W;
          for (let w = 0; w < W; w++) candMasks[dstOff + w] = tmp[w];
          candParent[candLen] = i;
          candMove[candLen] = r1 | (c1 << 5) | (r2 << 10) | (c2 << 15) | (tiles << 20);
          candCleared[candLen] = nc;
          candScore[candLen] = sc;
          if (existing === undefined) seen.set(h, candLen);
          candLen++;
        }
      }

      if (candLen === 0) break;

      // Adaptive beam width to guarantee reaching terminal depth before deadline
      const stepEnd = performance.now();
      const stepMs = stepEnd - stepStart;
      const remMs = deadline - stepEnd;
      const remDepths = Math.max(8, estDepth - depth);
      if (stepMs > 3 && remMs > 1 && curLen >= 48) {
        const ratio = (remMs / remDepths) / stepMs;
        if (ratio < 0.85) {
          curWidth = Math.max(48, Math.floor(curLen * Math.max(0.35, ratio * 0.9)));
        } else if (ratio > 1.5 && curWidth < maxWidth) {
          curWidth = Math.min(maxWidth, Math.floor(curWidth * 1.25));
        }
      }

      // Check if any candidate reached theoreticalMax
      let hitIdx = -1;
      for (let i = 0; i < candLen; i++) {
        if (candCleared[i] >= target) {
          hitIdx = i;
          break;
        }
      }

      let keepCount = candLen;
      let order = null;
      if (hitIdx === -1 && candLen > curWidth) {
        order = new Int32Array(candLen);
        for (let i = 0; i < candLen; i++) order[i] = i;
        order.sort((a, b) => candScore[b] - candScore[a]);
        keepCount = curWidth;
      }

      const nextMasks = new Uint32Array(keepCount * W);
      const nextParent = new Int32Array(keepCount);
      const nextMove = new Uint32Array(keepCount);
      const nextCleared = new Uint16Array(keepCount);

      if (order) {
        for (let k = 0; k < keepCount; k++) {
          const src = order[k];
          const srcOff = src * W;
          const dstOff = k * W;
          for (let w = 0; w < W; w++) nextMasks[dstOff + w] = candMasks[srcOff + w];
          nextParent[k] = candParent[src];
          nextMove[k] = candMove[src];
          nextCleared[k] = candCleared[src];
          if (nextCleared[k] > bestCleared) {
            bestCleared = nextCleared[k];
            bestDepth = depth + 1;
            bestIdx = k;
          }
        }
      } else {
        nextMasks.set(candMasks.subarray(0, keepCount * W));
        nextParent.set(candParent.subarray(0, keepCount));
        nextMove.set(candMove.subarray(0, keepCount));
        nextCleared.set(candCleared.subarray(0, keepCount));
        for (let k = 0; k < keepCount; k++) {
          if (nextCleared[k] > bestCleared) {
            bestCleared = nextCleared[k];
            bestDepth = depth + 1;
            bestIdx = k;
          }
        }
      }

      layerMasks.push(nextMasks);
      layerParent.push(nextParent);
      layerMove.push(nextMove);
      layerCleared.push(nextCleared);

      if (bestCleared >= target) break;
    }

    // Reconstruct move sequence
    const moves = [];
    let d = bestDepth, idx = bestIdx;
    const finalMask = new Uint32Array(W);
    finalMask.set(layerMasks[bestDepth].subarray(bestIdx * W, (bestIdx + 1) * W));
    while (d > 0) {
      const pk = layerMove[d][idx];
      moves.push({
        r1: pk & 31,
        c1: (pk >>> 5) & 31,
        r2: (pk >>> 10) & 31,
        c2: (pk >>> 15) & 31,
        tiles: (pk >>> 20) & 31,
      });
      idx = layerParent[d][idx];
      d--;
    }
    moves.reverse();
    return { cleared: bestCleared, moves, finalMask };
  }

  checkMoveValid(mask, mv) {
    let sum = 0, cnt = 0;
    const C = this.C, flat = this.initFlat;
    for (let r = mv.r1; r <= mv.r2; r++) {
      const rOff = r * C;
      for (let c = mv.c1; c <= mv.c2; c++) {
        const idx = rOff + c;
        if ((mask[idx >>> 5] >>> (idx & 31)) & 1) {
          sum += flat[idx];
          cnt++;
          if (sum > 10) return 0;
        }
      }
    }
    return (sum === 10 && cnt >= 2) ? cnt : 0;
  }

  canonicalizeMove(mask, mv) {
    let r1 = 255, c1 = 255, r2 = 0, c2 = 0, cnt = 0;
    const C = this.C;
    for (let r = mv.r1; r <= mv.r2; r++) {
      const rOff = r * C;
      for (let c = mv.c1; c <= mv.c2; c++) {
        const idx = rOff + c;
        if ((mask[idx >>> 5] >>> (idx & 31)) & 1) {
          if (r < r1) r1 = r;
          if (c < c1) c1 = c;
          if (r > r2) r2 = r;
          if (c > c2) c2 = c;
          cnt++;
        }
      }
    }
    return { r1, c1, r2, c2, tiles: cnt };
  }

  isSmallWaster(mask, mv) {
    let h1 = false, h9 = false, h2 = false, h8 = false;
    const C = this.C, flat = this.initFlat;
    for (let r = mv.r1; r <= mv.r2; r++) {
      const rOff = r * C;
      for (let c = mv.c1; c <= mv.c2; c++) {
        const idx = rOff + c;
        if ((mask[idx >>> 5] >>> (idx & 31)) & 1) {
          const v = flat[idx];
          if (v === 1) h1 = true;
          else if (v === 9) h9 = true;
          else if (v === 2) h2 = true;
          else if (v === 8) h8 = true;
        }
      }
    }
    return (h1 && !h9) || (h2 && !h8);
  }

  applyMove(mask, mv) {
    const C = this.C;
    for (let r = mv.r1; r <= mv.r2; r++) {
      const rOff = r * C;
      for (let c = mv.c1; c <= mv.c2; c++) {
        const idx = rOff + c;
        mask[idx >>> 5] &= ~(1 << (idx & 31));
      }
    }
  }

  formatVerifiedSolution(sol, elapsedMs) {
    const sim = new Uint32Array(this.W);
    sim.set(this.rootMask);
    const C = this.C, flat = this.initFlat;
    const verifiedMoves = [];
    let verifiedCleared = 0;

    for (const rawMv of sol.moves) {
      const mv = this.canonicalizeMove(sim, rawMv);
      let sum = 0;
      const cells = [];
      for (let r = mv.r1; r <= mv.r2; r++) {
        const rOff = r * C;
        for (let c = mv.c1; c <= mv.c2; c++) {
          const idx = rOff + c;
          if ((sim[idx >>> 5] >>> (idx & 31)) & 1) {
            const v = flat[idx];
            sum += v;
            cells.push([r, c, v]);
            sim[idx >>> 5] &= ~(1 << (idx & 31));
          }
        }
      }
      if (sum !== 10 || cells.length < 2) {
        throw new Error(`Invalid move detected: sum=${sum}`);
      }
      verifiedCleared += cells.length;
      verifiedMoves.push({
        r1: mv.r1,
        c1: mv.c1,
        r2: mv.r2,
        c2: mv.c2,
        tiles: cells.length,
        cells,
      });
    }

    const leftover = [];
    for (let r = 0; r < this.R; r++) {
      const rOff = r * C;
      for (let c = 0; c < this.C; c++) {
        const idx = rOff + c;
        if ((sim[idx >>> 5] >>> (idx & 31)) & 1) {
          leftover.push([r, c, flat[idx]]);
        }
      }
    }

    return {
      rows: this.R,
      cols: this.C,
      total: this.totalAlive,
      total_sum: this.totalSum,
      theoretical_max: this.theoreticalMax,
      cleared: verifiedCleared,
      moves: verifiedMoves,
      leftover,
      elapsed_ms: Math.round(elapsedMs),
    };
  }

  solveWorker(workerId, timeBudgetMs, onBest) {
    const t0 = performance.now();
    const totalDeadline = t0 + timeBudgetMs;
    const phase1Deadline = t0 + timeBudgetMs * 0.68;
    const hp = HEURISTICS[workerId % HEURISTICS.length];
    let best = { cleared: 0, moves: [], finalMask: new Uint32Array(this.rootMask) };

    // Worker 0 & 1 run instant narrow-beam warmup (~100-250ms) to solve clearable boards immediately!
    if (workerId < 2) {
      const w0 = this.depthBeamSearch(this.rootMask, 0, 140, hp, 313 + workerId * 71, t0 + Math.min(350, timeBudgetMs * 0.25));
      if (w0.cleared > best.cleared) {
        best = w0;
        if (onBest) onBest(this.formatVerifiedSolution(best, performance.now() - t0));
      }
      if (best.cleared >= this.theoreticalMax) {
        return this.formatVerifiedSolution(best, performance.now() - t0);
      }
    }

    // Phase 1: Adaptive wide beam search
    const p1Width = Math.max(600, Math.min(2800, Math.floor(timeBudgetMs * 0.28)));
    if (performance.now() < phase1Deadline) {
      const s1 = this.depthBeamSearch(this.rootMask, 0, p1Width, hp, 1009 + workerId * 131, phase1Deadline);
      if (s1.cleared > best.cleared || (s1.cleared === best.cleared && s1.moves.length < best.moves.length)) {
        best = s1;
        if (onBest) onBest(this.formatVerifiedSolution(best, performance.now() - t0));
      }
    }

    // Phase 2: Targeted LNS (Ruin & Recreate) until deadline
    const rng = makeRng(918273 + workerId * 2654435761);
    while (best.cleared < this.theoreticalMax && performance.now() < totalDeadline - 120 && best.moves.length >= 6) {
      const L = best.moves.length;
      const strat = Math.floor(rng() * 4);
      const m = new Uint32Array(this.rootMask);
      let cleared = 0;
      const kept = [];

      if (strat === 0) {
        const undo = 10 + Math.floor(rng() * Math.min(34, Math.max(12, L >> 1)));
        const keepK = Math.max(0, L - undo);
        for (let i = 0; i < keepK; i++) {
          const c = this.checkMoveValid(m, best.moves[i]);
          if (c) {
            const cmv = this.canonicalizeMove(m, best.moves[i]);
            this.applyMove(m, cmv);
            cleared += c;
            kept.push(cmv);
          }
        }
      } else if (strat === 1) {
        // Wasted small-digit ruin
        const sim = new Uint32Array(this.rootMask);
        const drop = new Uint8Array(L);
        for (let i = 0; i < L; i++) {
          if (this.isSmallWaster(sim, best.moves[i]) && rng() < 0.8) drop[i] = 1;
          else if (rng() < 0.12) drop[i] = 1;
          this.applyMove(sim, best.moves[i]);
        }
        for (let i = 0; i < L; i++) {
          if (drop[i]) continue;
          const c = this.checkMoveValid(m, best.moves[i]);
          if (c) {
            const cmv = this.canonicalizeMove(m, best.moves[i]);
            this.applyMove(m, cmv);
            cleared += c;
            kept.push(cmv);
          }
        }
      } else if (strat === 2) {
        // Spatial ruin around a leftover tile
        const left = [];
        for (let r = 0; r < this.R; r++) {
          for (let c = 0; c < this.C; c++) {
            const idx = r * this.C + c;
            if ((best.finalMask[idx >>> 5] >>> (idx & 31)) & 1) left.push([r, c]);
          }
        }
        if (left.length === 0) break;
        const [lr, lc] = left[Math.floor(rng() * left.length)];
        const radR = 2 + Math.floor(rng() * 3);
        const radC = 3 + Math.floor(rng() * 5);
        for (let i = 0; i < L; i++) {
          const mv = best.moves[i];
          const near = !(mv.r2 < lr - radR || mv.r1 > lr + radR || mv.c2 < lc - radC || mv.c1 > lc + radC);
          if (near && rng() < 0.75) continue;
          const c = this.checkMoveValid(m, mv);
          if (c) {
            const cmv = this.canonicalizeMove(m, mv);
            this.applyMove(m, cmv);
            cleared += c;
            kept.push(cmv);
          }
        }
      } else {
        const dropProb = 0.15 + rng() * 0.28;
        for (let i = 0; i < L; i++) {
          if (rng() < dropProb) continue;
          const c = this.checkMoveValid(m, best.moves[i]);
          if (c) {
            const cmv = this.canonicalizeMove(m, best.moves[i]);
            this.applyMove(m, cmv);
            cleared += c;
            kept.push(cmv);
          }
        }
      }

      const lnsHp = Object.assign({}, HEURISTICS[Math.floor(rng() * HEURISTICS.length)], {
        noise: 6 + rng() * 22,
      });
      const suffix = this.depthBeamSearch(m, cleared, 420, lnsHp, Math.floor(rng() * 1e9), totalDeadline);
      if (suffix.cleared > best.cleared) {
        best = {
          cleared: suffix.cleared,
          moves: kept.concat(suffix.moves),
          finalMask: suffix.finalMask,
        };
        if (onBest) onBest(this.formatVerifiedSolution(best, performance.now() - t0));
      }
    }

    return this.formatVerifiedSolution(best, performance.now() - t0);
  }
}

// Web Worker message handler
if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof module === 'undefined') {
  self.onmessage = function (e) {
    try {
      const { grid, workerId, timeMs } = e.data;
      const engine = new Make10Engine(grid);
      const sol = engine.solveWorker(workerId || 0, timeMs || 6000, (partial) => {
        self.postMessage({ type: 'best', workerId, solution: partial });
      });
      self.postMessage({ type: 'done', workerId, solution: sol });
    } catch (err) {
      self.postMessage({ type: 'error', error: err.message || String(err) });
    }
  };
}

if (typeof module !== 'undefined') {
  module.exports = { Make10Engine };
}
