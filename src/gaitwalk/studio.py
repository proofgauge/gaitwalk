"""Local dark-mode web studio served by the standard library."""

from __future__ import annotations

import json
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from gaitwalk import __version__
from gaitwalk.media import write_clip
from gaitwalk.presets import PRESETS, list_presets
from gaitwalk.render import RenderOptions, render_frames, render_still

MAX_BODY = 64 * 1024
_render_lock = threading.Lock()


def presets_payload() -> list[dict]:
    out = []
    for slug in list_presets():
        p = PRESETS[slug]
        out.append({
            "slug": slug,
            "name": p.name,
            "tagline": p.tagline,
            "crowd": p.crowd,
            "lean": round(p.style.lean * 57.29578, 1) if p.motion == "locomotion" else 0.0,
            "cloak": bool(p.look.cloak or p.look.coat_tail or p.look.scarf),
        })
    return out


def _num(req: dict, key: str, default: float) -> float:
    v = req.get(key)
    return default if v is None else float(v)


def parse_request(req: dict) -> tuple[str, RenderOptions]:
    preset = req.get("preset", "casual-stroll")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    speed = _num(req, "speed", 1.0)
    stride = _num(req, "stride", 1.0)
    if not (0.2 <= speed <= 3.0) or not (0.4 <= stride <= 2.0):
        raise ValueError("speed must be 0.2-3.0 and stride 0.4-2.0")
    lean = req.get("lean")
    lean = None if lean is None else float(lean)
    if lean is not None and not -20.0 <= lean <= 40.0:
        raise ValueError("lean must be between -20 and 40 degrees")
    crowd = req.get("crowd")
    crowd = None if crowd is None else int(crowd)
    if crowd is not None and not 1 <= crowd <= 8:
        raise ValueError("crowd must be between 1 and 8")
    cloak = _num(req, "cloak", 1.0)
    if not 0.0 <= cloak <= 3.0:
        raise ValueError("cloak must be between 0 and 3")
    seed = int(req.get("seed", 7))
    return preset, RenderOptions(speed=speed, stride=stride, lean=lean, crowd=crowd, cloak=cloak, seed=seed)


def preview_gif(req: dict) -> bytes:
    preset, opts = parse_request(req)
    w = max(64, min(int(req.get("width", 384)), 640))
    h = max(36, min(int(req.get("height", 216)), 360))
    n = max(6, min(int(req.get("frames", 40)), 90))
    opts.ss = 2
    with _render_lock, tempfile.TemporaryDirectory() as td:
        path = Path(td) / "preview.gif"
        write_clip(render_frames(preset, w, h, n, 20, opts), path, 20)
        return path.read_bytes()


def export_bytes(req: dict) -> tuple[bytes, str, str]:
    preset, opts = parse_request(req)
    fmt = str(req.get("format", "mp4")).lower()
    if fmt not in ("png", "gif", "mp4"):
        raise ValueError("format must be png, gif or mp4")
    w = max(64, min(int(req.get("width", 960)), 1920))
    h = max(36, min(int(req.get("height", 540)), 1920))
    fps = max(1, min(int(req.get("fps", 30)), 60))
    duration = float(req.get("duration", 4.0))
    with _render_lock, tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"gaitwalk.{fmt}"
        if fmt == "png":
            Image.fromarray(render_still(preset, w, h, None, opts), "RGB").save(path, "PNG")
            return path.read_bytes(), "image/png", f"gaitwalk-{preset}.png"
        n = max(2, min(int(round(duration * fps)), fps * 12))
        if fmt == "gif":
            fps = min(fps, 20)
            n = max(2, min(int(round(duration * fps)), fps * 8))
        write_clip(render_frames(preset, w, h, n, fps, opts), path, fps)
        ctype = "image/gif" if fmt == "gif" else "video/mp4"
        return path.read_bytes(), ctype, f"gaitwalk-{preset}.{fmt}"


class Handler(BaseHTTPRequestHandler):
    server_version = "gaitwalk/" + __version__

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/presets":
            self._send(200, json.dumps(presets_payload()).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            req = self._json_body()
            if self.path == "/api/preview":
                self._send(200, preview_gif(req), "image/gif")
            elif self.path == "/api/export":
                body, ctype, name = export_bytes(req)
                self._send(200, body, ctype, {"Content-Disposition": f'attachment; filename="{name}"'})
            else:
                self._send(404, b"not found", "text/plain")
        except (ValueError, KeyError, TypeError, RuntimeError, json.JSONDecodeError) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"gaitwalk studio at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gaitwalk studio</title>
<style>
  :root { --bg:#0b0b0e; --panel:#151519; --line:#2b2a30; --ink:#f0eae2; --muted:#968e88; --accent:#e8a460; }
  * { box-sizing: border-box; }
  body { margin:0; background: radial-gradient(1200px 500px at 50% -10%, #2a211c 0%, var(--bg) 60%);
         color: var(--ink); font: 15px/1.45 "Segoe UI", system-ui, sans-serif; }
  header { display:flex; align-items:baseline; gap:14px; padding:22px 28px 8px; }
  header h1 { margin:0; font-size:26px; letter-spacing:.2px; }
  header span { color: var(--muted); }
  main { display:grid; grid-template-columns: 320px 1fr; gap:22px; padding: 12px 28px 32px; }
  .card { background: var(--panel); border:1px solid var(--line); border-radius:16px; padding:18px; }
  label { display:flex; justify-content:space-between; color: var(--muted); font-size:12px; letter-spacing:.08em;
          text-transform:uppercase; margin: 14px 0 6px; }
  label b { color: var(--ink); font-weight:600; letter-spacing:0; }
  select { width:100%; background:#0e0e11; color:var(--ink); border:1px solid var(--line);
         border-radius:10px; padding:9px 10px; }
  input[type=range] { width:100%; accent-color: var(--accent); }
  .presets { display:grid; gap:8px; }
  .preset { text-align:left; background:#101013; color:var(--ink); border:1px solid var(--line); border-radius:12px;
            padding:10px 12px; cursor:pointer; }
  .preset small { display:block; color:var(--muted); margin-top:2px; }
  .preset.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
  .stage { display:flex; flex-direction:column; align-items:center; gap:14px; }
  .stage img { width:100%; max-width: 960px; aspect-ratio: 16/9; object-fit: contain; border-radius: 14px;
               border:1px solid var(--line); background:#000; }
  .actions { display:flex; gap:10px; flex-wrap:wrap; justify-content:center; }
  button.act { background: var(--accent); color:#1a0e06; border:0; border-radius:999px; padding:10px 16px;
               font-weight:650; cursor:pointer; }
  button.ghost { background: transparent; color: var(--ink); border:1px solid var(--line); }
  #status { color: var(--muted); min-height: 1.2em; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header><h1>gaitwalk</h1><span>studio · human walk, run, march &amp; gesture silhouettes</span></header>
<main>
  <section class="card">
    <label>Preset</label>
    <div class="presets" id="presets"></div>
    <label>Speed <b id="spv"></b></label>
    <input type="range" id="speed" min="0.4" max="2" step="0.05" value="1">
    <label>Stride <b id="stv"></b></label>
    <input type="range" id="stride" min="0.6" max="1.6" step="0.05" value="1">
    <label>Lean (deg) <b id="lnv"></b></label>
    <input type="range" id="lean" min="-10" max="30" step="0.5" value="2">
    <label>Crowd <b id="crv"></b></label>
    <input type="range" id="crowd" min="1" max="6" step="1" value="3">
    <label>Cloak / cloth <b id="clv"></b></label>
    <input type="range" id="cloak" min="0" max="2.5" step="0.05" value="1">
    <label>Export size</label>
    <select id="size">
      <option value="640x360">640 × 360</option>
      <option value="960x540" selected>960 × 540</option>
      <option value="1280x720">1280 × 720</option>
      <option value="1920x1080">1920 × 1080</option>
      <option value="540x960">540 × 960 (vertical)</option>
    </select>
  </section>
  <section class="card stage">
    <img id="view" alt="preview">
    <div id="status">Pick a preset to render a looping preview.</div>
    <div class="actions">
      <button class="act" id="preview">Render preview</button>
      <button class="act ghost" data-fmt="png">Export PNG</button>
      <button class="act ghost" data-fmt="gif">Export GIF</button>
      <button class="act ghost" data-fmt="mp4">Export MP4</button>
    </div>
  </section>
</main>
<script>
let presets = [], current = "casual-stroll", busy = false, leanTouched = false;
const el = (id) => document.getElementById(id);
function vals() {
  const [w, h] = el("size").value.split("x").map(Number);
  return {
    preset: current, speed: Number(el("speed").value), stride: Number(el("stride").value),
    lean: leanTouched ? Number(el("lean").value) : null, crowd: Number(el("crowd").value),
    cloak: Number(el("cloak").value), width: w, height: h, duration: 4, fps: 30
  };
}
function syncLabels() {
  el("spv").textContent = Number(el("speed").value).toFixed(2) + "×";
  el("stv").textContent = Number(el("stride").value).toFixed(2) + "×";
  el("lnv").textContent = leanTouched ? Number(el("lean").value).toFixed(1) + "°" : "preset";
  el("crv").textContent = el("crowd").value;
  el("clv").textContent = Number(el("cloak").value).toFixed(2);
}
function selectPreset(slug) {
  current = slug;
  const p = presets.find(x => x.slug === slug);
  el("crowd").value = p.crowd;
  el("lean").value = p.lean;
  leanTouched = false;
  syncLabels();
  document.querySelectorAll(".preset").forEach(b => b.classList.toggle("active", b.dataset.slug === slug));
  preview();
}
async function preview() {
  if (busy) return;
  busy = true;
  el("status").textContent = "Animating…";
  try {
    const body = vals(); body.width = 384; body.height = 216;
    const res = await fetch("/api/preview", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
    if (!res.ok) { el("status").textContent = "Preview failed"; return; }
    const blob = await res.blob();
    el("view").src = URL.createObjectURL(blob);
    el("status").textContent = current + " · looping preview";
  } finally { busy = false; }
}
async function exportFmt(fmt) {
  el("status").textContent = "Exporting " + fmt.toUpperCase() + "…";
  const body = vals(); body.format = fmt;
  const res = await fetch("/api/export", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
  if (!res.ok) { el("status").textContent = "Export failed"; return; }
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "gaitwalk-" + current + "." + fmt;
  a.click();
  el("status").textContent = "Saved " + a.download;
}
async function boot() {
  presets = await (await fetch("/api/presets")).json();
  const box = el("presets");
  presets.forEach(p => {
    const b = document.createElement("button");
    b.className = "preset"; b.dataset.slug = p.slug;
    const t = document.createElement("b"); t.textContent = p.name;
    const s = document.createElement("small"); s.textContent = p.tagline;
    b.append(t, s);
    b.onclick = () => selectPreset(p.slug);
    box.append(b);
  });
  ["speed","stride","crowd","cloak"].forEach(id => el(id).oninput = syncLabels);
  el("lean").oninput = () => { leanTouched = true; syncLabels(); };
  el("preview").onclick = preview;
  document.querySelectorAll("[data-fmt]").forEach(b => b.onclick = () => exportFmt(b.dataset.fmt));
  selectPreset(current);
}
boot();
<\/script>
</body>
</html>
'''
