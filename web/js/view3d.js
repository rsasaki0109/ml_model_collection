// 3D view of a metric point map (MoGe-2): a WebGL2 point cloud with orbit controls,
// and a binary PLY export. No library: one shader pair and a few matrices.
//
// Points come in the camera frame of the photo (x right, y down, z forward, metres).
// The view starts at the photo's own camera, so the first frame looks like the photo;
// drag to orbit around the scene, pinch / wheel to zoom, double-click to go back.

const VS = `#version 300 es
in vec3 pos;
in vec3 col;
uniform mat4 mvp;
uniform float pxPerUnit; // point footprint: canvas pixels per image pixel at the original view
uniform vec3 eye;
out vec3 vCol;
void main() {
  gl_Position = mvp * vec4(pos, 1.0);
  // an image pixel covers z * k metres; keep that footprint on screen at the current distance
  float d = max(distance(pos, eye), 1e-3);
  gl_PointSize = clamp(pxPerUnit * (-pos.z) / d * 2.0, 1.0, 48.0);
  vCol = col;
}`;

const FS = `#version 300 es
precision mediump float;
in vec3 vCol;
out vec4 color;
void main() { color = vec4(vCol, 1.0); }`;

function shader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}

function lookAt(e, c, up) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const norm = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
}

function mul(a, b) { // column-major 4x4: a * b
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}

function median(a) {
  if (!a.length) return NaN;
  const s = Float64Array.from(a).sort();
  return s[s.length >> 1];
}

/** Valid points of a depth result, in GL axes (x right, y up, z towards the viewer), plus their colours. */
function cloudOf(res) {
  const n = res.w * res.h;
  let m = 0;
  for (let i = 0; i < n; i++) if (Number.isFinite(res.values[i])) m++;
  const pos = new Float32Array(3 * m), col = new Uint8Array(3 * m);
  const zs = [], tans = [];
  for (let i = 0, j = 0; i < n; i++) {
    if (!Number.isFinite(res.values[i])) continue;
    const x = res.points[3 * i], y = res.points[3 * i + 1], z = res.points[3 * i + 2];
    pos[3 * j] = x; pos[3 * j + 1] = -y; pos[3 * j + 2] = -z;
    col[3 * j] = res.rgb[3 * i]; col[3 * j + 1] = res.rgb[3 * i + 1]; col[3 * j + 2] = res.rgb[3 * i + 2];
    if (j % 37 === 0) {
      zs.push(z);
      // vertical field of view: y / z = tan(fov/2) * v, v in [-1, 1] the pixel row in NDC
      const v = ((Math.floor(i / res.w) + 0.5) / res.h) * 2 - 1;
      if (Math.abs(v) > 0.2) tans.push(y / z / v);
    }
    j++;
  }
  const t = median(tans);
  return { pos, col, count: m, zMed: median(zs) || 1, fovy: 2 * Math.atan(t > 0 ? t : 0.5) };
}

/**
 * Show ``res`` (a depth result with ``points`` and ``rgb``) in a canvas over ``host``.
 * Returns {update(res), close(), stats()}.
 */
export function open3d(host, res, { hint = "", onClose = () => {} } = {}) {
  const wrap = document.createElement("div");
  wrap.className = "view3d";
  const canvas = document.createElement("canvas");
  const close = document.createElement("button");
  close.className = "icon-btn glass view3d-close";
  close.textContent = "✕";
  close.setAttribute("aria-label", "Close 3D view");
  const tip = document.createElement("div");
  tip.className = "view3d-tip";
  tip.textContent = hint;
  wrap.append(canvas, close, tip);
  host.append(wrap);

  const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
  if (!gl) { wrap.remove(); throw new Error("WebGL2 is not available"); }
  const prog = gl.createProgram();
  gl.attachShader(prog, shader(gl, gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, shader(gl, gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const loc = (n) => gl.getUniformLocation(prog, n);
  const u = { mvp: loc("mvp"), pxPerUnit: loc("pxPerUnit"), eye: loc("eye") };
  const vao = gl.createVertexArray();
  const posBuf = gl.createBuffer(), colBuf = gl.createBuffer();
  gl.bindVertexArray(vao);
  const attr = (name, buf, type, normalized) => {
    const l = gl.getAttribLocation(prog, name);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.enableVertexAttribArray(l);
    gl.vertexAttribPointer(l, 3, type, normalized, 0, 0);
  };
  attr("pos", posBuf, gl.FLOAT, false);
  attr("col", colBuf, gl.UNSIGNED_BYTE, true);

  let cloud = null, imgH = 1;
  const view = { yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0, touched: false, t0: performance.now() };
  const reset = () => Object.assign(view, { yaw: 0, pitch: 0, zoom: 1, panX: 0, panY: 0 });

  function load(r) {
    cloud = cloudOf(r);
    imgH = r.h;
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.pos, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.col, gl.STATIC_DRAW);
  }

  let raf = 0;
  function frame() {
    raf = requestAnimationFrame(frame);
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const cw = Math.round(canvas.clientWidth * dpr), ch = Math.round(canvas.clientHeight * dpr);
    if (!cw || !ch) return;
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    // until the first touch, sway a little so it reads as 3D
    const sway = view.touched ? 0 : 0.25 * Math.sin((performance.now() - view.t0) / 1100);
    const { zMed, fovy } = cloud;
    const target = [view.panX * zMed, view.panY * zMed, -zMed];
    const d = zMed * view.zoom, yaw = view.yaw + sway, pitch = view.pitch;
    const eye = [target[0] + d * Math.sin(yaw) * Math.cos(pitch), target[1] + d * Math.sin(pitch),
      target[2] + d * Math.cos(yaw) * Math.cos(pitch)];
    const proj = perspective(fovy, cw / ch, zMed * 0.01, zMed * 100);
    const mvp = mul(proj, lookAt(eye, target, [0, 1, 0]));
    gl.viewport(0, 0, cw, ch);
    gl.clearColor(0.04, 0.05, 0.08, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(prog);
    gl.uniformMatrix4fv(u.mvp, false, mvp);
    // at the original view a point at depth z is one image pixel = ch / imgH canvas pixels wide
    gl.uniform1f(u.pxPerUnit, ch / imgH);
    gl.uniform3fv(u.eye, eye);
    gl.bindVertexArray(vao);
    gl.drawArrays(gl.POINTS, 0, cloud.count);
  }

  // orbit: one pointer rotates (shift or right button pans), two pointers pinch-zoom
  const ptrs = new Map();
  let pinch = 0;
  let lastTap = 0;
  canvas.addEventListener("pointerdown", (e) => {
    // double-click / double-tap: back to the photo's own view
    if (!ptrs.size && e.timeStamp - lastTap < 300) reset();
    lastTap = e.timeStamp;
    canvas.setPointerCapture(e.pointerId);
    ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 });
    view.touched = true;
    tip.classList.add("faded");
  });
  canvas.addEventListener("pointermove", (e) => {
    const p = ptrs.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (ptrs.size === 2) {
      const [a, b] = [...ptrs.values()];
      const dist = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch) view.zoom = Math.min(Math.max(view.zoom * pinch / dist, 0.05), 5);
      pinch = dist;
      return;
    }
    const k = 1 / Math.max(canvas.clientHeight, 1);
    if (p.pan) { view.panX -= dx * k * view.zoom; view.panY += dy * k * view.zoom; return; }
    view.yaw -= dx * k * 1.5;
    view.pitch = Math.min(Math.max(view.pitch + dy * k * 1.5, -1.45), 1.45);
  });
  const up = (e) => { ptrs.delete(e.pointerId); pinch = 0; };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    view.touched = true;
    view.zoom = Math.min(Math.max(view.zoom * Math.exp(e.deltaY * 0.001), 0.05), 5);
  }, { passive: false });

  const api = {
    update(r) { if (r?.points) load(r); },
    close() {
      cancelAnimationFrame(raf);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
      wrap.remove();
      onClose();
    },
    stats: () => ({ points: cloud.count, zMed: cloud.zMed, fovDeg: (cloud.fovy * 180) / Math.PI }),
    view,
    canvas,
  };
  close.onclick = () => api.close();
  load(res);
  frame();
  return api;
}

/** Binary PLY (x y z in metres, camera frame: x right, y down, z forward; 8-bit colour[, class label]) of the valid points. */
export function plyBlob(res) {
  const n = res.w * res.h, idx = [];
  for (let i = 0; i < n; i++) if (Number.isFinite(res.values[i])) idx.push(i);
  // pipeline results carry a class per point (SegFormer, ADE20K): an extra uchar "label" and its names
  const lab = res.labels && res.semantic, stride = lab ? 16 : 15;
  const names = lab ? res.semantic.stats.map((st) => `comment label ${st.id} ${st.name}\n`).join("") : "";
  const header = "ply\nformat binary_little_endian 1.0\n"
    + "comment MoGe-2 point map, ml_model_collection web demo (metres; x right, y down, z forward)\n"
    + names
    + `element vertex ${idx.length}\nproperty float x\nproperty float y\nproperty float z\n`
    + "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    + (lab ? "property uchar label\n" : "") + "end_header\n";
  const body = new DataView(new ArrayBuffer(idx.length * stride));
  idx.forEach((i, j) => {
    const o = j * stride;
    for (let c = 0; c < 3; c++) body.setFloat32(o + 4 * c, res.points[3 * i + c], true);
    for (let c = 0; c < 3; c++) body.setUint8(o + 12 + c, res.rgb[3 * i + c]);
    if (lab) body.setUint8(o + 15, res.labels[i]);
  });
  return new Blob([header, body.buffer], { type: "application/octet-stream" });
}
