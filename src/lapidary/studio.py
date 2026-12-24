"""Local studio: a stdlib HTTP server and a dark-mode preview SPA."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from lapidary.catalog import list_scripts
from lapidary.pipeline import RenderRequest, render_still

HOST_DEFAULT = "127.0.0.1"
PORT_DEFAULT = 8775

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Lapidary Studio</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: Georgia, serif; background: #161410; color: #ece4d4; }
  header { padding: 16px 22px; border-bottom: 1px solid #3a342c; }
  main { display: grid; grid-template-columns: minmax(280px, 360px) 1fr; min-height: calc(100vh - 64px); }
  form { padding: 18px; border-right: 1px solid #3a342c; display: grid; gap: 10px; min-width: 0; }
  input:not([type=checkbox]), select, textarea, button { width: 100%; box-sizing: border-box; }
  label:has(input[type=checkbox]) { grid-template-columns: auto 1fr; align-items: center; }
  #preview { min-width: 0; overflow: auto; }
  label { font-size: 13px; color: #cbbfa8; display: grid; gap: 4px; }
  input, select, textarea, button { background: #221e18; color: #ece4d4; border: 1px solid #4a4338; padding: 8px; }
  button { cursor: pointer; background: #3d3428; }
  #preview { padding: 18px; }
  img { max-width: 100%; background: #0e0c0a; }
  pre { white-space: pre-wrap; background: #100e0c; padding: 12px; border: 1px solid #3a342c; }
</style>
</head>
<body>
<header><strong>Lapidary Studio</strong> — local epigraphic preview</header>
<main>
<form id="controls">
  <label>Script <select name="script" id="script"></select></label>
  <label>Surface
    <select name="surface">
      <option>qumran-scroll</option>
      <option value="qumran-scroll-crop">qumran-scroll-crop (interior view)</option>
      <option>parchment</option><option>papyrus</option>
      <option>limestone</option><option>clay</option><option>bronze</option>
      <option>marble</option><option>sandstone</option>
    </select>
  </label>
  <label>Text / Leiden <textarea name="text" rows="5">חזון ישעיהו</textarea></label>
  <label>Period <input name="period" list="periods" value="hasmonean"/>
    <datalist id="periods">
      <option value="hasmonean"></option>
      <option value="herodian"></option>
      <option value="qumran"></option>
      <option value="masoretic"></option>
      <option value="paleo"></option>
      <option value="uncial-4c"></option>
      <option value="biblical-uncial"></option>
      <option value="classical"></option>
      <option value="estrangela"></option>
    </datalist>
  </label>
  <label>Vocalization
    <select name="vocalization"><option value="none">none</option><option value="pointed">pointed</option></select>
  </label>
  <label>Light azimuth <input name="light" type="range" min="0" max="360" value="140"/></label>
  <label><input name="scale" type="checkbox" checked/> Scale bar</label>
  <label><input name="continua" type="checkbox"/> Scriptio continua</label>
  <button type="submit">Preview</button>
</form>
<section id="preview">
  <img id="plate" alt="preview"/>
  <h3>CLI</h3>
  <pre id="cli"></pre>
  <button id="copy" type="button">Copy CLI</button>
</section>
</main>
<script>
async function loadScripts() {
  const res = await fetch('/api/scripts');
  const data = await res.json();
  const sel = document.getElementById('script');
  data.scripts.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s.id; opt.textContent = s.id + ' — ' + s.name;
    sel.appendChild(opt);
  });
  sel.value = 'qumran-hebrew';
}
function payload() {
  const f = document.getElementById('controls');
  return {
    script: f.script.value,
    surface: f.surface.value,
    text: f.text.value,
    period: f.period.value,
    vocalization: f.vocalization.value,
    light: Number(f.light.value),
    scale_bar_mm: f.scale.checked ? 120 : null,
    scriptio_continua: f.continua.checked,
    leiden: /[\\[\\]⟨⟩{}()]/.test(f.text.value)
  };
}
function cliFor(p) {
  let cmd = `lapidary render --script ${p.script} --text ${JSON.stringify(p.text)}`;
  cmd += ` --surface ${p.surface} --light ${p.light}`;
  if (p.period) cmd += ` --period ${p.period}`;
  if (p.vocalization && p.vocalization !== 'none') cmd += ` --vocalization ${p.vocalization}`;
  if (p.scriptio_continua) cmd += ' --scriptio-continua';
  if (p.scale_bar_mm) cmd += ` --scale-bar-mm ${p.scale_bar_mm}`;
  if (p.leiden) cmd += ' --leiden';
  return cmd + ' --out plate.png';
}
document.getElementById('controls').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  const p = payload();
  document.getElementById('cli').textContent = cliFor(p);
  const res = await fetch('/api/preview', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify(p)
  });
  const blob = await res.blob();
  document.getElementById('plate').src = URL.createObjectURL(blob);
});
document.getElementById('copy').onclick = () => {
  navigator.clipboard.writeText(document.getElementById('cli').textContent);
};
loadScripts();
</script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        if path == "/api/scripts":
            payload = {
                "scripts": [
                    {"id": s.id, "name": s.name, "direction": s.default_direction} for s in list_scripts()
                ]
            }
            self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/preview":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8") or "{}")
        request = RenderRequest(
            script=data.get("script") or "qumran-hebrew",
            text=data.get("text") or None,
            preset=None if data.get("text") else data.get("preset"),
            surface=data.get("surface"),
            width=int(data.get("width") or 720),
            height=int(data.get("height") or 480),
            light_azimuth=float(data.get("light") or 140),
            leiden=bool(data.get("leiden")),
            period=data.get("period"),
            vocalization=None if data.get("vocalization") in {None, "", "none"} else data.get("vocalization"),
            scriptio_continua=bool(data.get("scriptio_continua")),
            scale_bar_mm=data.get("scale_bar_mm"),
        )
        result = render_still(request)
        image = Image.fromarray(np.clip(result.rgb * 255, 0, 255).astype(np.uint8))
        buf = BytesIO()
        image.save(buf, format="PNG")
        self._send(200, buf.getvalue(), "image/png")


def serve_studio(host: str = HOST_DEFAULT, port: int = PORT_DEFAULT, open_browser: bool = True) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), StudioHandler)
    if open_browser:
        webbrowser.open(f"http://{host}:{port}/")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def run_studio(host: str = HOST_DEFAULT, port: int = PORT_DEFAULT, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), StudioHandler)
    print(f"lapidary studio http://{host}:{server.server_address[1]}/")
    if open_browser:
        webbrowser.open(f"http://{host}:{server.server_address[1]}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
