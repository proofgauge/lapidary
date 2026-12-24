"""Self-contained interactive RTI viewer."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from lapidary.pipeline import RenderRequest, render_still
from lapidary.rti import normal_map


def _png_data_uri(rgb: np.ndarray) -> str:
    image = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def write_rti_html(request: RenderRequest, path: str | Path) -> Path:
    result = render_still(request)
    albedo = _png_data_uri(result.rgb)
    normals = _png_data_uri(normal_map(result.height))
    html = _HTML.replace("__ALBEDO__", albedo).replace("__NORMALS__", normals)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Lapidary RTI viewer</title>
<style>
  body { margin: 0; font-family: sans-serif; background: #1c1916; color: #f3efe6; }
  header { padding: 12px 16px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  canvas { display: block; width: min(100vw, 960px); height: auto; cursor: crosshair; background: #111; }
  label { font-size: 13px; }
  button, select { font: inherit; }
</style>
</head>
<body>
<header>
  <strong>Lapidary RTI</strong>
  <label>Mode
    <select id="mode">
      <option value="lit">Lit</option>
      <option value="specular">Specular Enhancement</option>
      <option value="normals">Normals</option>
      <option value="albedo">Albedo</option>
    </select>
  </label>
  <label>Specular <input id="spec" type="range" min="0" max="2" step="0.05" value="0.45"/></label>
  <label>Elevation <input id="elev" type="range" min="4" max="80" step="1" value="22"/></label>
  <button id="snap" type="button">Download PNG</button>
</header>
<canvas id="view"></canvas>
<script>
const albedoSrc = "__ALBEDO__";
const normalSrc = "__NORMALS__";
const canvas = document.getElementById("view");
const gl = canvas.getContext("webgl", { preserveDrawingBuffer: true });
const modeEl = document.getElementById("mode");
const specEl = document.getElementById("spec");
const elevEl = document.getElementById("elev");
let light = { az: 0.9, el: 22 * Math.PI / 180 };
let dragging = false;

function loadImage(src) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.src = src;
  });
}

function compile(type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  return sh;
}

const VS = `
attribute vec2 p;
varying vec2 uv;
void main() {
  uv = vec2(p.x * 0.5 + 0.5, 1.0 - (p.y * 0.5 + 0.5));
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const FS = `
precision mediump float;
varying vec2 uv;
uniform sampler2D albedo;
uniform sampler2D normals;
uniform vec3 lightDir;
uniform float specular;
uniform int mode;
void main() {
  vec3 alb = texture2D(albedo, uv).rgb;
  vec3 n = normalize(texture2D(normals, uv).xyz * 2.0 - 1.0);
  vec3 L = normalize(lightDir);
  vec3 V = vec3(0.0, 0.0, 1.0);
  vec3 H = normalize(L + V);
  float ndotl = max(dot(n, L), 0.0);
  float spec = pow(max(dot(n, H), 0.0), 28.0) * specular;
  vec3 lit = alb * (0.18 + 0.82 * ndotl) + vec3(spec);
  if (mode == 1) lit = vec3(spec * 1.8) + alb * 0.15;
  if (mode == 2) lit = n * 0.5 + 0.5;
  if (mode == 3) lit = alb;
  gl_FragColor = vec4(lit, 1.0);
}`;

function tex(img) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  return t;
}

function draw(albedoTex, normalTex) {
  const modeName = modeEl.value;
  const mode = modeName === "specular" ? 1 : modeName === "normals" ? 2 : modeName === "albedo" ? 3 : 0;
  const el = Number(elevEl.value) * Math.PI / 180;
  light.el = el;
  const L = [Math.cos(el) * Math.cos(light.az), Math.cos(el) * Math.sin(light.az), Math.sin(el)];
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.useProgram(prog);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, albedoTex);
  gl.uniform1i(gl.getUniformLocation(prog, "albedo"), 0);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, normalTex);
  gl.uniform1i(gl.getUniformLocation(prog, "normals"), 1);
  gl.uniform3fv(gl.getUniformLocation(prog, "lightDir"), L);
  gl.uniform1f(gl.getUniformLocation(prog, "specular"), Number(specEl.value));
  gl.uniform1i(gl.getUniformLocation(prog, "mode"), mode);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

let prog, albedoTex, normalTex, albedoImg, normalImg, ctx2d;
function drawCanvas2D() {
  if (!ctx2d || !albedoImg || !normalImg) return;
  const w = canvas.width, h = canvas.height;
  const modeName = modeEl.value;
  const el = Number(elevEl.value) * Math.PI / 180;
  light.el = el;
  const L = [Math.cos(el) * Math.cos(light.az), Math.cos(el) * Math.sin(light.az), Math.sin(el)];
  const specGain = Number(specEl.value);
  const ac = document.createElement("canvas"); ac.width = w; ac.height = h;
  const nc = document.createElement("canvas"); nc.width = w; nc.height = h;
  const actx = ac.getContext("2d"); const nctx = nc.getContext("2d");
  actx.drawImage(albedoImg, 0, 0); nctx.drawImage(normalImg, 0, 0);
  const alb = actx.getImageData(0, 0, w, h);
  const nrm = nctx.getImageData(0, 0, w, h);
  const out = ctx2d.createImageData(w, h);
  for (let i = 0; i < alb.data.length; i += 4) {
    const nx = nrm.data[i] / 127.5 - 1, ny = nrm.data[i+1] / 127.5 - 1, nz = nrm.data[i+2] / 127.5 - 1;
    const inv = 1 / Math.max(1e-5, Math.hypot(nx, ny, nz));
    const ndotl = Math.max(0, (nx * L[0] + ny * L[1] + nz * L[2]) * inv);
    const hx = L[0], hy = L[1], hz = L[2] + 1;
    const hlen = Math.hypot(hx, hy, hz);
    const ndoth = Math.max(0, (nx * hx + ny * hy + nz * hz) * inv / hlen);
    const spec = Math.pow(ndoth, 28) * specGain;
    let r = alb.data[i] / 255, g = alb.data[i+1] / 255, b = alb.data[i+2] / 255;
    if (modeName === "albedo") { /* keep albedo */ }
    else if (modeName === "normals") { r = nx * inv * 0.5 + 0.5; g = ny * inv * 0.5 + 0.5; b = nz * inv * 0.5 + 0.5; }
    else if (modeName === "specular") { r = g = b = Math.min(1, spec * 1.8 + 0.15 * (r+g+b)/3); }
    else {
      r = r * (0.18 + 0.82 * ndotl) + spec;
      g = g * (0.18 + 0.82 * ndotl) + spec;
      b = b * (0.18 + 0.82 * ndotl) + spec;
    }
    out.data[i] = Math.max(0, Math.min(255, r * 255));
    out.data[i+1] = Math.max(0, Math.min(255, g * 255));
    out.data[i+2] = Math.max(0, Math.min(255, b * 255));
    out.data[i+3] = 255;
  }
  ctx2d.putImageData(out, 0, 0);
}
function redraw() {
  if (gl && albedoTex) draw(albedoTex, normalTex);
  else drawCanvas2D();
}
Promise.all([loadImage(albedoSrc), loadImage(normalSrc)]).then(([a, n]) => {
  canvas.width = a.width;
  canvas.height = a.height;
  albedoImg = a;
  normalImg = n;
  if (gl) {
    const vs = compile(gl.VERTEX_SHADER, VS);
    const fs = compile(gl.FRAGMENT_SHADER, FS);
    prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "p");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    albedoTex = tex(a);
    normalTex = tex(n);
    draw(albedoTex, normalTex);
  } else {
    ctx2d = canvas.getContext("2d");
    drawCanvas2D();
  }
});

function setLightFromEvent(ev) {
  const rect = canvas.getBoundingClientRect();
  const src = ev.touches ? ev.touches[0] : ev;
  const x = (src.clientX - rect.left) / rect.width;
  const y = (src.clientY - rect.top) / rect.height;
  light.az = (x - 0.5) * Math.PI * 2.0;
  elevEl.value = String(Math.round(8 + (1 - y) * 60));
  redraw();
}
canvas.addEventListener("mousedown", (ev) => { dragging = true; setLightFromEvent(ev); });
window.addEventListener("mouseup", () => { dragging = false; });
canvas.addEventListener("mousemove", (ev) => { if (dragging) setLightFromEvent(ev); });
canvas.addEventListener("touchstart", (ev) => { ev.preventDefault(); setLightFromEvent(ev); }, { passive: false });
canvas.addEventListener("touchmove", (ev) => { ev.preventDefault(); setLightFromEvent(ev); }, { passive: false });
modeEl.addEventListener("change", () => redraw());
specEl.addEventListener("input", () => redraw());
elevEl.addEventListener("input", () => redraw());
document.getElementById("snap").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = "lapidary-rti.png";
  a.click();
});
</script>
</body>
</html>
"""
