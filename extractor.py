#!/usr/bin/env python3
"""Fast, accurate grid & digit extractor for Make 10 / Fruit Box screenshots."""

import io
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def _find_segments(profile: np.ndarray, thresh: float, min_len: int = 6) -> List[Tuple[int, int]]:
    active = profile > thresh
    segs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i, val in enumerate(active):
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= min_len:
                segs.append((start, i - 1))
            start = None
    if start is not None and len(active) - start >= min_len:
        segs.append((start, len(active) - 1))
    return segs


def _regularize_segments(segs: List[Tuple[int, int]], expected_count: Optional[int] = None) -> List[Tuple[int, int]]:
    """Filter outlier header/footer bands and keep the dominant uniform-size grid bands."""
    if not segs:
        return []
    lengths = np.array([b - a + 1 for a, b in segs], dtype=np.float32)
    med_len = float(np.median(lengths))
    # Keep segments whose size is close to median tile size
    good = [s for s in segs if 0.65 * med_len <= (s[1] - s[0] + 1) <= 1.35 * med_len]
    if not good:
        return segs

    # Find longest contiguous run with regular center-to-center pitch
    if len(good) >= 3:
        centers = np.array([(a + b) / 2.0 for a, b in good])
        diffs = np.diff(centers)
        med_pitch = float(np.median(diffs))
        best_run: List[Tuple[int, int]] = []
        cur_run: List[Tuple[int, int]] = [good[0]]
        for i in range(1, len(good)):
            gap = centers[i] - centers[i - 1]
            # Allow 1x pitch (or integer multiple if an entire row/col is cleared mid-game)
            if 0.8 * med_pitch <= gap <= 1.25 * med_pitch:
                cur_run.append(good[i])
            else:
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                cur_run = [good[i]]
        if len(cur_run) > len(best_run):
            best_run = cur_run
        good = best_run

    if expected_count and len(good) != expected_count and len(good) >= 2:
        # Interpolate evenly across bounding span
        span_start = good[0][0]
        span_end = good[-1][1]
        pitch = (span_end - span_start) / expected_count
        tile_w = int(round(med_len))
        interp = []
        for i in range(expected_count):
            a = int(round(span_start + i * pitch))
            b = min(span_end, a + tile_w - 1)
            interp.append((a, b))
        return interp

    return good


def detect_grid_bounds(arr: np.ndarray) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Detect row and column pixel segments [(start, end), ...] for all tiles."""
    H, W, _ = arr.shape
    # Sample border pixels to estimate background color
    border = np.concatenate([
        arr[:max(2, H // 40), :, :].reshape(-1, 3),
        arr[-max(2, H // 40):, :, :].reshape(-1, 3),
        arr[:, :max(2, W // 40), :].reshape(-1, 3),
        arr[:, -max(2, W // 40):, :].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(border, axis=0)
    bg_lum = float(bg_rgb.mean())
    lum = arr.mean(axis=2)
    color_dist = np.linalg.norm(arr - bg_rgb, axis=2)

    # Tiles are distinct from background (typically darker olive/gray/colored squares)
    # Try standard darker-than-background mask first, then general color distance mask
    candidates = [
        (lum < bg_lum - 14.0) & (lum > 45.0),
        (color_dist > 18.0) & (lum > 35.0) & (lum < 245.0),
    ]

    best_rows: List[Tuple[int, int]] = []
    best_cols: List[Tuple[int, int]] = []

    for mask in candidates:
        row_prof = mask.mean(axis=1)
        for r_th in (0.45, 0.35, 0.25):
            r_segs = _regularize_segments(_find_segments(row_prof, r_th, min_len=max(8, H // 30)))
            if len(r_segs) >= 5:
                # Restrict column projection strictly to detected grid Y span!
                y0, y1 = r_segs[0][0], r_segs[-1][1]
                sub_mask = mask[y0:y1 + 1, :]
                col_prof = sub_mask.mean(axis=0)
                for c_th in (0.45, 0.35, 0.25):
                    c_segs = _regularize_segments(_find_segments(col_prof, c_th, min_len=max(8, W // 45)))
                    if len(c_segs) >= 5:
                        if len(r_segs) * len(c_segs) > len(best_rows) * len(best_cols):
                            best_rows, best_cols = r_segs, c_segs
                        break
            if len(best_rows) == 9 and len(best_cols) == 18:
                return best_rows, best_cols

    if not best_rows or not best_cols:
        raise ValueError("Could not detect tile grid in image. Make sure the full game board is visible.")

    return best_rows, best_cols


def _find_tesseract() -> str:
    path = shutil.which("tesseract")
    if path:
        return path
    for cand in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"):
        if os.path.exists(cand):
            return cand
    raise RuntimeError("tesseract binary not found. Please install tesseract (e.g. brew install tesseract).")


def _extract_cell_fg(arr: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> Tuple[np.ndarray, bool]:
    """Return normalized [0..1] foreground digit image for a cell and whether the cell is non-empty."""
    h = y1 - y0 + 1
    w = x1 - x0 + 1
    pad_y = max(2, int(round(h * 0.14)))
    pad_x = max(2, int(round(w * 0.14)))
    cell = arr[y0 + pad_y:y1 - pad_y + 1, x0 + pad_x:x1 - pad_x + 1].mean(axis=2)
    if cell.size == 0:
        return np.zeros((24, 24), dtype=np.float32), False

    # Check if digit is brighter or darker than tile background
    # Use 99th/1st percentile because thin digits like '1' occupy <5% of tile area
    p25 = float(np.percentile(cell, 25))
    p50 = float(np.percentile(cell, 50))
    p99 = float(np.percentile(cell, 99))
    p01 = float(np.percentile(cell, 1))

    bright_diff = p99 - p50
    dark_diff = p50 - p01
    contrast = max(bright_diff, dark_diff)
    if contrast < 20.0:
        # Cleared / empty cell
        return np.zeros((24, 24), dtype=np.float32), False

    if bright_diff >= dark_diff:
        fg = np.clip(cell - p25, 0.0, None)
    else:
        fg = np.clip(float(np.percentile(cell, 75)) - cell, 0.0, None)

    mx = float(fg.max())
    if mx < 1e-3:
        return np.zeros((24, 24), dtype=np.float32), False
    fg = fg / mx
    return fg.astype(np.float32), True


def _ocr_single_cell(fg: np.ndarray, tesseract_bin: str) -> int:
    inv = np.clip(255.0 - fg * 255.0 * 1.45, 0, 255).astype(np.uint8)
    pil_c = Image.fromarray(inv).resize((44, 44), Image.BICUBIC)
    canvas = Image.new("L", (92, 92), 255)
    canvas.paste(pil_c, (24, 24))
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        canvas.save(tmp.name)
        out = subprocess.check_output(
            [tesseract_bin, tmp.name, "stdout", "--psm", "10", "-c", "tessedit_char_whitelist=123456789"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore").strip()
    digits = [ch for ch in out if ch in "123456789"]
    return int(digits[0]) if digits else 0


def extract_board_from_image(image_source: Any) -> Dict[str, Any]:
    """
    Extract the Make 10 number grid and layout coordinates from an image path, bytes, or PIL.Image.
    Returns dict with: rows, cols, grid, row_bounds, col_bounds, image_width, image_height,
    uncertain_cells, elapsed_ms.
    """
    t0 = time.perf_counter()

    if isinstance(image_source, (str, os.PathLike)):
        img = Image.open(image_source).convert("RGB")
    elif isinstance(image_source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_source)).convert("RGB")
    elif isinstance(image_source, Image.Image):
        img = image_source.convert("RGB")
    else:
        raise TypeError("Unsupported image_source type")

    arr = np.array(img, dtype=np.float32)
    H, W, _ = arr.shape
    r_segs, c_segs = detect_grid_bounds(arr)
    R, C = len(r_segs), len(c_segs)

    # Extract per-cell normalized foregrounds and build a clean composite sheet for single-pass Tesseract
    cell_h, cell_w = 40, 40
    pad_x, pad_y = 24, 24
    canvas = np.full((R * (cell_h + pad_y) + pad_y, C * (cell_w + pad_x) + pad_x), 255, dtype=np.uint8)

    fgs: List[List[np.ndarray]] = [[None] * C for _ in range(R)]  # type: ignore
    alive: List[List[bool]] = [[False] * C for _ in range(R)]
    vecs: List[List[np.ndarray]] = [[None] * C for _ in range(R)]  # type: ignore

    for r, (y0, y1) in enumerate(r_segs):
        for c, (x0, x1) in enumerate(c_segs):
            fg, is_alive = _extract_cell_fg(arr, y0, y1, x0, x1)
            fgs[r][c] = fg
            alive[r][c] = is_alive
            if is_alive:
                pil24 = Image.fromarray((fg * 255).astype(np.uint8)).resize((24, 24), Image.BILINEAR)
                v = np.array(pil24, dtype=np.float32).flatten()
                v = (v - v.mean()) / (v.std() + 1e-6)
                vecs[r][c] = v

                inv = np.clip(255.0 - fg * 255.0 * 1.4, 0, 255).astype(np.uint8)
                pil40 = Image.fromarray(inv).resize((cell_w, cell_h), Image.BICUBIC)
                yy = pad_y + r * (cell_h + pad_y)
                xx = pad_x + c * (cell_w + pad_x)
                canvas[yy:yy + cell_h, xx:xx + cell_w] = np.array(pil40)
            else:
                vecs[r][c] = np.zeros(24 * 24, dtype=np.float32)

    tesseract_bin = _find_tesseract()
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        Image.fromarray(canvas).save(tmp.name)
        raw_out = subprocess.check_output(
            [tesseract_bin, tmp.name, "stdout", "--psm", "6", "-c", "tessedit_char_whitelist=123456789"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore")

    lines = ["".join(ch for ch in line if ch in "123456789") for line in raw_out.splitlines()]
    lines = [l for l in lines if l]

    grid = [[0] * C for _ in range(R)]
    row_ocr_ok = [False] * R

    if len(lines) == R:
        for r in range(R):
            alive_cols = [c for c in range(C) if alive[r][c]]
            if len(lines[r]) == len(alive_cols):
                for idx, c in enumerate(alive_cols):
                    grid[r][c] = int(lines[r][idx])
                row_ocr_ok[r] = True

    # Build initial digit centroids from rows where single-pass OCR aligned cleanly
    centroids: Dict[int, np.ndarray] = {}
    for d in range(1, 10):
        samples = [
            vecs[r][c]
            for r in range(R) if row_ocr_ok[r]
            for c in range(C) if alive[r][c] and grid[r][c] == d
        ]
        if samples:
            mean_v = np.mean(samples, axis=0)
            centroids[d] = (mean_v - mean_v.mean()) / (mean_v.std() + 1e-6)

    # For any row that didn't align cleanly, classify via centroids (or fallback to per-cell Tesseract)
    for r in range(R):
        if row_ocr_ok[r]:
            continue
        for c in range(C):
            if not alive[r][c]:
                grid[r][c] = 0
                continue
            if len(centroids) == 9:
                scores = {d: float(np.dot(vecs[r][c], centroids[d]) / len(vecs[r][c])) for d in centroids}
                best_d = max(scores, key=scores.get)
                if scores[best_d] >= 0.80:
                    grid[r][c] = best_d
                else:
                    grid[r][c] = _ocr_single_cell(fgs[r][c], tesseract_bin) or best_d
            else:
                grid[r][c] = _ocr_single_cell(fgs[r][c], tesseract_bin)

    # Rebuild full centroids across all cells & perform self-consistency verification
    for d in range(1, 10):
        samples = [vecs[r][c] for r in range(R) for c in range(C) if alive[r][c] and grid[r][c] == d]
        if samples:
            mean_v = np.mean(samples, axis=0)
            centroids[d] = (mean_v - mean_v.mean()) / (mean_v.std() + 1e-6)

    uncertain_cells: List[List[int]] = []
    if len(centroids) >= 5:
        for r in range(R):
            for c in range(C):
                if not alive[r][c]:
                    continue
                cur = grid[r][c]
                scores = {d: float(np.dot(vecs[r][c], centroids[d]) / len(vecs[r][c])) for d in centroids}
                best_d = max(scores, key=scores.get)
                sorted_s = sorted(scores.values(), reverse=True)
                margin = sorted_s[0] - (sorted_s[1] if len(sorted_s) > 1 else 0.0)
                if cur == 0 or (best_d != cur and scores[best_d] - scores.get(cur, -1.0) > 0.12):
                    grid[r][c] = best_d
                if scores[grid[r][c]] < 0.78 or margin < 0.04:
                    uncertain_cells.append([r, c])

    border = np.concatenate([
        arr[:max(2, H // 40), :, :].reshape(-1, 3),
        arr[-max(2, H // 40):, :, :].reshape(-1, 3),
        arr[:, :max(2, W // 40), :].reshape(-1, 3),
        arr[:, -max(2, W // 40):, :].reshape(-1, 3),
    ], axis=0)
    bg_rgb = [int(round(x)) for x in np.median(border, axis=0)]

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    return {
        "rows": R,
        "cols": C,
        "grid": grid,
        "row_bounds": [[int(a), int(b)] for a, b in r_segs],
        "col_bounds": [[int(a), int(b)] for a, b in c_segs],
        "image_width": W,
        "image_height": H,
        "bg_color": bg_rgb,
        "uncertain_cells": uncertain_cells,
        "elapsed_ms": elapsed_ms,
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: extractor.py <image_path>")
        sys.exit(1)
    res = extract_board_from_image(sys.argv[1])
    print(f"Detected {res['rows']}x{res['cols']} grid in {res['elapsed_ms']}ms (uncertain: {len(res['uncertain_cells'])})")
    for row in res["grid"]:
        print(" ".join(str(x) for x in row))
