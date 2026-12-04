#!/usr/bin/env python3
"""Command-line tool to extract a Make 10 board from a screenshot and print step-by-step boxes."""

import argparse
import json
import sys
from pathlib import Path

from extractor import extract_board_from_image
from server import run_solver


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and solve a Make 10 screenshot step by step.")
    parser.add_argument("image", help="Path to Make 10 screenshot image (PNG/JPG)")
    parser.add_argument("--time", type=int, default=6000, help="Solver time budget in ms (default: 6000, max: 28000)")
    parser.add_argument("--json", dest="json_out", help="Optional path to save full JSON output")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: file not found: {img_path}", file=sys.stderr)
        sys.exit(1)

    extracted = extract_board_from_image(str(img_path))
    R, C = extracted["rows"], extracted["cols"]
    print(f"Extracted {R}x{C} grid in {extracted['elapsed_ms']} ms (uncertain cells: {len(extracted['uncertain_cells'])})")
    for row in extracted["grid"]:
        print("  " + " ".join(str(v) for v in row))

    sol = run_solver(extracted["grid"], time_ms=args.time)
    total_ms = extracted["elapsed_ms"] + sol["elapsed_ms"]
    pct = (sol["cleared"] / sol["total"] * 100.0) if sol["total"] else 0.0
    print(
        f"\nSolved in {sol['elapsed_ms']} ms (total {total_ms} ms): "
        f"cleared {sol['cleared']}/{sol['total']} tiles ({pct:.1f}%) in {len(sol['moves'])} moves"
    )
    print(
        f"Board sum: {sol['total_sum']} (mod 10 = {sol['total_sum'] % 10}) | "
        f"Geometry-free theoretical max: {sol['theoretical_max']}/{sol['total']}"
    )

    print("\nStep-by-step drag boxes (1-indexed Row, Col):")
    for idx, mv in enumerate(sol["moves"], 1):
        eq = " + ".join(str(c[2]) for c in mv["cells"])
        print(
            f"  Step {idx:2d}: (R{mv['r1']+1}, C{mv['c1']+1}) -> (R{mv['r2']+1}, C{mv['c2']+1}) "
            f"[{mv['tiles']} tiles: {eq} = 10]"
        )

    if sol["leftover"]:
        rem_str = ", ".join(f"(R{r+1},C{c+1})={v}" for r, c, v in sol["leftover"])
        print(f"\nLeftover ({len(sol['leftover'])} tiles): {rem_str}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps({"extracted": extracted, "solution": sol}, indent=2))
        print(f"\nSaved JSON to {out_path}")


if __name__ == "__main__":
    main()
