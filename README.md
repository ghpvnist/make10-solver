# Make 10 Solver

**Live Web App (GitHub Pages):** https://ghpvnist.github.io/make10-solver/

Extracts the number grid from a Make 10 / Fruit Box screenshot in ~0.07–0.2 seconds and computes a step-by-step sequence of drag boxes summing to 10 in well under 30 seconds (default: ~6 seconds).

## Architecture

- **`docs/` (100% Static GitHub Pages App)** — Runs entirely in your browser with zero backend:
  - `docs/extractor.js` + `docs/templates.js` — Canvas grid detector + 24×24 NCC template matcher + self-consistency refinement (~70ms, with automatic Tesseract.js CDN fallback for unfamiliar fonts).
  - `docs/solver-worker.js` — Zero-GC typed-array solver running across parallel Web Workers (adaptive beam search + targeted LNS).
  - `docs/index.html` — Interactive UI with ⌘V paste, Grid & Screenshot Overlay views, cleared tiles completely erased, and floating sum badges.
- **`extractor.py` + `solver.cpp` + `server.py` + `solve_cli.py`** — Local native C++17 multi-threaded solver & Python CLI/server.

## Quick Start

### 1. Run the Interactive Web App (Recommended)

```bash
./.venv/bin/python server.py
```

Open **http://127.0.0.1:8765** in your browser:
- Paste a screenshot with **⌘V / Ctrl+V** (or click **Load Sample Board** to try the sample screenshot).
- Step through every box with **Space / →** (Next), **←** (Prev), **P** (Auto-play), **V** (Toggle Screenshot Overlay), **R** (Reset).

### 2. Run from the Command Line

```bash
./.venv/bin/python solve_cli.py sample_board.png --time 6000
```

## Recompiling the C++ Solver

`server.py` compiles `solver.cpp` automatically if `./solver` is missing, or you can rebuild manually:

```bash
g++ -O3 -march=native -std=c++17 -pthread solver.cpp -o solver
```
