#!/usr/bin/env python3
"""Local HTTP server for the Make 10 Solver web UI and API."""

import argparse
import base64
import json
import os
import subprocess
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from extractor import extract_board_from_image

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
SOLVER_BIN = ROOT_DIR / "solver"
SAMPLE_IMG = ROOT_DIR / "sample_board.png"


def ensure_solver_built() -> None:
    if SOLVER_BIN.exists() and os.access(SOLVER_BIN, os.X_OK):
        return
    src = ROOT_DIR / "solver.cpp"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")
    print("Compiling solver.cpp...", file=sys.stderr)
    subprocess.check_call(
        ["g++", "-O3", "-march=native", "-std=c++17", "-pthread", str(src), "-o", str(SOLVER_BIN)]
    )


def run_solver(grid: List[List[int]], time_ms: int = 6000) -> Dict[str, Any]:
    ensure_solver_built()
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        raise ValueError("Empty grid")
    time_ms = max(500, min(28000, int(time_ms)))

    lines = [f"{rows} {cols}"]
    for row in grid:
        if len(row) != cols:
            raise ValueError("Non-rectangular grid")
        lines.append(" ".join(str(max(0, min(9, int(v)))) for v in row))
    payload = ("\n".join(lines) + "\n").encode("utf-8")

    proc = subprocess.run(
        [str(SOLVER_BIN), "--time", str(time_ms)],
        input=payload,
        capture_output=True,
        timeout=max(35, time_ms // 1000 + 10),
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"Solver failed ({proc.returncode}): {err}")
    return json.loads(proc.stdout.decode("utf-8"))


def decode_image_payload(data: Dict[str, Any]) -> bytes:
    img_b64 = data.get("image", "")
    if not img_b64:
        raise ValueError("Missing 'image' field")
    if "," in img_b64:
        img_b64 = img_b64.split(",", 1)[1]
    return base64.b64decode(img_b64)


class FastThreadingHTTPServer(ThreadingHTTPServer):
    """Avoids slow socket.getfqdn() reverse-DNS stall on macOS localhost bind."""

    def server_bind(self) -> None:
        from socketserver import TCPServer

        TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


class Make10Handler(BaseHTTPRequestHandler):
    def address_string(self) -> str:
        return str(self.client_address[0])

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[server] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        raw = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 25 * 1024 * 1024:
            raise ValueError("Invalid request size")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
        elif self.path == "/api/sample":
            if not SAMPLE_IMG.exists():
                self._send_json({"error": "No sample image available"}, HTTPStatus.NOT_FOUND)
                return
            b64 = base64.b64encode(SAMPLE_IMG.read_bytes()).decode("ascii")
            self._send_json({"image": f"data:image/png;base64,{b64}"})
        elif self.path == "/api/health":
            self._send_json({"ok": True})
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        try:
            if self.path == "/api/extract":
                body = self._read_json()
                img_bytes = decode_image_payload(body)
                extracted = extract_board_from_image(img_bytes)
                self._send_json(extracted)
            elif self.path == "/api/solve":
                body = self._read_json()
                grid = body.get("grid")
                time_ms = body.get("time_ms", 6000)
                solution = run_solver(grid, time_ms)
                self._send_json(solution)
            elif self.path == "/api/extract_and_solve":
                body = self._read_json()
                img_bytes = decode_image_payload(body)
                time_ms = body.get("time_ms", 6000)
                extracted = extract_board_from_image(img_bytes)
                solution = run_solver(extracted["grid"], time_ms)
                self._send_json({"extracted": extracted, "solution": solution})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make 10 Solver Web Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    args = parser.parse_args()

    ensure_solver_built()
    server = FastThreadingHTTPServer((args.host, args.port), Make10Handler)
    print(f"Make 10 Solver running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
