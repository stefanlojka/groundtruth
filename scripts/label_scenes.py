"""Check and correct the plane labels of scenes by hand, in the browser.

Opens a page on this computer that shows one scene at a time with its labels: planes
(20 m or longer, which the detector should find) and spots to ignore (smaller planes, and
anything unsure), which training and evaluation leave out. Drag to draw a box, click a box
to switch its kind, right-click it to remove it, and save: the scene's JSON file gets the
new labels and is marked as reviewed, which scripts/planet_import.py then keeps. What else
the file notes on a mark, such as a kind called by eye, stays on every mark left as it was.

    uv run python scripts/label_scenes.py                  # data/planet/train and test
    uv run python scripts/label_scenes.py data/planet/test --unreviewed

Labels follow the importer's convention: lengths are nominal, 30 m for a plane and 0 m
for a spot to ignore. Where a scene has a sharper picture beside it (<name>.1m.jpg, which
scripts/earthview.py writes), the page shows that one, and the boxes stay in the scene's
own pixels. The server listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import threading
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).with_name("label_scenes.html")
PLANE_M, IGNORE_M = 30.0, 0.0


def sharp_picture(json_path: Path) -> Path:
    """Where a scene's sharper picture is, if it has one."""
    return json_path.with_suffix(".1m.jpg")


def scene_files(paths: list[Path], unreviewed: bool = False) -> list[Path]:
    """The scenes' JSON files, from files and folders, each with its PNG beside it."""
    files = []
    for path in paths:
        found = sorted(path.glob("*.json")) if path.is_dir() else [path]
        files += [f.resolve() for f in found if f.with_suffix(".png").exists()]
    if unreviewed:
        files = [f for f in files if not json.loads(f.read_text()).get("reviewed")]
    return files


def summary(index: int, path: Path) -> dict:
    info = json.loads(path.read_text())
    lengths = [p["length_m"] for p in info["planes"]]
    return {
        "index": index,
        "image_id": info["image_id"],
        "split": info.get("split"),
        "reviewed": bool(info.get("reviewed")),
        "planes": sum(length >= 20 for length in lengths),
        "ignored": sum(length < 20 for length in lengths),
    }


def checked_planes(planes, width: int, height: int) -> list[dict]:
    """The labels a page sent, as the scene JSON's ``planes`` list; a ValueError if they
    are not a list of boxes inside the scene, each a plane or a spot to ignore."""
    if not isinstance(planes, list):
        raise ValueError("planes must be a list")
    out = []
    for plane in planes:
        box, length = plane.get("box"), plane.get("length_m")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(isinstance(v, int | float) and math.isfinite(v) for v in box)
        ):
            raise ValueError(f"not a box: {box!r}")
        x0, y0, x1, y1 = box
        if not (-width <= x0 < x1 <= 2 * width and -height <= y0 < y1 <= 2 * height):
            raise ValueError(f"box outside the scene: {box!r}")
        if length not in (PLANE_M, IGNORE_M):
            raise ValueError(f"length_m must be {PLANE_M} or {IGNORE_M}, not {length!r}")
        out.append({"box": [round(float(v), 1) for v in box], "length_m": float(length)})
    return out


def with_notes(planes: list[dict], before: list[dict]) -> list[dict]:
    """``planes`` as the page sent them, each with what else the scene's file notes on that
    mark: a kind called by eye, or when it was added. The page knows boxes and lengths only,
    so a save would drop the rest. A mark keeps its notes while its box and its length stay;
    one that was moved, drawn anew or switched between plane and spot has none."""
    noted = {
        (tuple(round(float(v), 1) for v in mark["box"]), float(mark["length_m"])): mark
        for mark in before
    }
    return [noted.get((tuple(mark["box"]), mark["length_m"]), {}) | mark for mark in planes]


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, files: list[Path], lock: threading.Lock, **kwargs):
        self.files, self.lock = files, lock
        super().__init__(*args, **kwargs)

    def log_message(self, *args):
        pass

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _from_here(self) -> bool:
        """Whether the request names this server as its host, and comes from its own page.

        Listening on 127.0.0.1 doesn't keep other websites out: a page elsewhere can point
        its own name at 127.0.0.1 and then read and write here as that name (DNS rebinding).
        Such a request carries the page's name as Host, not this computer's. A refused
        request is answered with 403."""
        port = self.server.server_address[1]
        names = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in names and origin in {None, *(f"http://{n}" for n in names)}:
            return True
        self._json({"error": "this page only answers requests to 127.0.0.1 or localhost"}, 403)
        return False

    def _json(self, value, status: int = 200) -> None:
        self._send(status, json.dumps(value).encode(), "application/json")

    def _scene(self) -> tuple[int, Path] | None:
        match = re.fullmatch(r"/api/scenes/(\d+)(\.png|\.jpg)?", self.path)
        if not match or int(match[1]) >= len(self.files):
            self._json({"error": "no such scene"}, 404)
            return None
        return int(match[1]), self.files[int(match[1])]

    def do_GET(self):
        if not self._from_here():
            return
        if self.path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/scenes":
            self._json([summary(i, f) for i, f in enumerate(self.files)])
        elif scene := self._scene():
            index, path = scene
            sharp = sharp_picture(path)
            if self.path.endswith(".png"):
                self._send(200, path.with_suffix(".png").read_bytes(), "image/png")
            elif not self.path.endswith(".jpg"):
                self._json(json.loads(path.read_text()) | {"index": index, "sharp": sharp.exists()})
            elif sharp.exists():
                self._send(200, sharp.read_bytes(), "image/jpeg")
            else:
                self._json({"error": "this scene has no sharper picture"}, 404)

    def do_PUT(self):
        if not self._from_here():
            return
        if self.path.endswith((".png", ".jpg")):
            self._json({"error": "images are read-only"}, 405)
            return
        if not (scene := self._scene()):
            return
        index, path = scene
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with self.lock:
                info = json.loads(path.read_text())
                planes = checked_planes(body.get("planes"), info["width"], info["height"])
                info |= {"planes": with_notes(planes, info["planes"]), "reviewed": True}
                partial_path = path.with_suffix(".json.part")
                partial_path.write_text(json.dumps(info, indent=1))
                partial_path.replace(path)
        except (ValueError, AttributeError) as error:
            self._json({"error": str(error)}, 400)
            return
        self._json(summary(index, path))


def serve(files: list[Path], port: int = 0) -> ThreadingHTTPServer:
    """A server for the labeling page on 127.0.0.1, not yet started."""
    handler = partial(Handler, files=files, lock=threading.Lock())
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default = [ROOT / "data" / "planet" / "train", ROOT / "data" / "planet" / "test"]
    parser.add_argument("scenes", type=Path, nargs="*", default=default, help="JSONs or folders")
    parser.add_argument("--unreviewed", action="store_true", help="only scenes not yet reviewed")
    parser.add_argument("--port", type=int, default=8765, help="0 picks a free port")
    parser.add_argument("--no-browser", action="store_true", help="don't open the page")
    args = parser.parse_args(argv)

    files = scene_files(args.scenes, args.unreviewed)
    if not files:
        parser.error("no scenes found (a scene is a JSON file with a PNG beside it)")
    server = serve(files, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"{len(files)} scenes at {url}; Ctrl-C stops", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
