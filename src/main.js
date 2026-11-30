import { OrbitCamera, UP_OPTIONS } from './camera.js';
import './style.css';

const SAMPLE_URL = 'https://huggingface.co/cakewalk/splat-data/resolve/main/train.splat';

// ------------------------------------------------------------------ shaders
const vertexShaderSource = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform highp usampler2D u_texture;
uniform mat4 projection, view;
uniform vec2 focal;
uniform vec2 viewport;

in vec2 position;   // quad corner in [-2, 2]
in int index;       // splat index, sorted front-to-back

out vec4 vColor;
out vec2 vPosition;

void main () {
  ivec2 base = ivec2((uint(index) & 0x3ffu) << 1, uint(index) >> 10);
  uvec4 cen = texelFetch(u_texture, base, 0);
  vec4 cam = view * vec4(uintBitsToFloat(cen.xyz), 1.0);
  vec4 pos2d = projection * cam;

  float clip = 1.2 * pos2d.w;
  if (cam.z < 0.01 || pos2d.x < -clip || pos2d.x > clip || pos2d.y < -clip || pos2d.y > clip) {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
    return;
  }

  uvec4 cov = texelFetch(u_texture, base + ivec2(1, 0), 0);
  vec2 u1 = unpackHalf2x16(cov.x), u2 = unpackHalf2x16(cov.y), u3 = unpackHalf2x16(cov.z);
  mat3 Vrk = mat3(u1.x, u1.y, u2.x,
                  u1.y, u2.y, u3.x,
                  u2.x, u3.x, u3.y);

  // Jacobian of the perspective projection, evaluated at the splat center.
  mat3 J = mat3(
    focal.x / cam.z, 0.0, -(focal.x * cam.x) / (cam.z * cam.z),
    0.0, -focal.y / cam.z, (focal.y * cam.y) / (cam.z * cam.z),
    0.0, 0.0, 0.0);

  mat3 T = transpose(mat3(view)) * J;
  mat3 cov2d = transpose(T) * Vrk * T;

  // Eigen-decompose the 2x2 screen-space covariance -> ellipse axes.
  float mid = (cov2d[0][0] + cov2d[1][1]) / 2.0;
  float radius = length(vec2((cov2d[0][0] - cov2d[1][1]) / 2.0, cov2d[0][1]));
  float lambda1 = mid + radius, lambda2 = mid - radius;
  if (lambda2 < 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }

  vec2 diagonalVector = normalize(vec2(cov2d[0][1], lambda1 - cov2d[0][0]));
  vec2 majorAxis = min(sqrt(2.0 * lambda1), 1024.0) * diagonalVector;
  vec2 minorAxis = min(sqrt(2.0 * lambda2), 1024.0) * vec2(diagonalVector.y, -diagonalVector.x);

  vColor = clamp(pos2d.z / pos2d.w + 1.0, 0.0, 1.0) *
           vec4((cov.w) & 0xffu, (cov.w >> 8) & 0xffu, (cov.w >> 16) & 0xffu, (cov.w >> 24) & 0xffu) / 255.0;
  vPosition = position;

  vec2 vCenter = vec2(pos2d) / pos2d.w;
  gl_Position = vec4(vCenter + position.x * majorAxis / viewport + position.y * minorAxis / viewport, 0.0, 1.0);
}
`;

const fragmentShaderSource = /* glsl */ `#version 300 es
precision highp float;

in vec4 vColor;
in vec2 vPosition;
out vec4 fragColor;

void main () {
  float A = -dot(vPosition, vPosition);
  if (A < -4.0) discard;
  float B = exp(A) * vColor.a;
  fragColor = vec4(B * vColor.rgb, B);
}
`;

// ------------------------------------------------------------------ GL setup
const canvas = document.getElementById('canvas');
const statusEl = document.getElementById('status');
const statsEl = document.getElementById('stats');
const fileInput = document.getElementById('file');

const gl = canvas.getContext('webgl2', { antialias: false });
if (!gl) throw new Error('WebGL2 not supported');

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const program = gl.createProgram();
gl.attachShader(program, compile(gl.VERTEX_SHADER, vertexShaderSource));
gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragmentShaderSource));
gl.linkProgram(program);
if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
gl.useProgram(program);

gl.disable(gl.DEPTH_TEST);
gl.enable(gl.BLEND);
// Front-to-back "under" compositing: dst accumulates, src weighted by remaining transmittance.
gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);
gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);

const u = (name) => gl.getUniformLocation(program, name);
const uProjection = u('projection'), uView = u('view'), uFocal = u('focal'), uViewport = u('viewport');
gl.uniform1i(u('u_texture'), 0);

const vao = gl.createVertexArray();
gl.bindVertexArray(vao);

const quad = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, quad);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, 2, 2, -2, 2]), gl.STATIC_DRAW);
const aPosition = gl.getAttribLocation(program, 'position');
gl.enableVertexAttribArray(aPosition);
gl.vertexAttribPointer(aPosition, 2, gl.FLOAT, false, 0, 0);

const indexBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
const aIndex = gl.getAttribLocation(program, 'index');
gl.enableVertexAttribArray(aIndex);
gl.vertexAttribIPointer(aIndex, 1, gl.INT, 0, 0);
gl.vertexAttribDivisor(aIndex, 1);

const texture = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, texture);
for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);

// ------------------------------------------------------------------ state
const camera = new OrbitCamera();
window.viewer = { camera }; // handy from the devtools console
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
let splatCount = 0;   // splats in the loaded scene
let vertexCount = 0;  // splats in the current sorted index buffer
let sortBusy = false;
let lastSortDir = null;
let lastSortMs = 0;

// ------------------------------------------------------------------ URL options
//   url=…       scene to load (.ply / .splat / .csplat)
//   up=-z       world up axis: -y | y | z | -z
//   cam=…       start view: targetX,targetY,targetZ,radius,yaw,pitch  (press C to copy the current one)
//   embed=1     minimal UI for iframes; the wheel scrolls the page until the visitor clicks in
//   spin=1      slow orbit until the visitor interacts
const params = new URLSearchParams(location.search);
const embed = params.get('embed') === '1';
let spinning = params.get('spin') === '1';
let engaged = !embed;
const startCam = parseCam(params.get('cam'));
if (embed) document.body.classList.add('embed');
setUp(params.get('up'));

function setUp(value) {
  if (!value) return;
  const vec = value.split(',').map(Number);
  if (vec.length === 3 && vec.every(Number.isFinite)) { camera.setCustomUp(vec); return; } // up=x,y,z
  let name = value.trim().toUpperCase(); // "+z" arrives as " z" in a query string
  if (!/^[+-]/.test(name)) name = '+' + name;
  const i = UP_OPTIONS.findIndex((o) => o.name === name);
  if (i >= 0) camera.upIndex = i;
}

function parseCam(value) {
  if (!value) return null;
  const n = value.split(',').map(Number);
  return n.length === 6 && n.every(Number.isFinite) ? n : null;
}

function viewString() {
  const r = (x) => +x.toFixed(4);
  const up = camera.customUp
    ? camera.customUp.map(r).join(',')
    : UP_OPTIONS[camera.upIndex].name.replace('+', '').toLowerCase();
  return `up=${up}&cam=${[...camera.target, camera.radius, camera.yaw, camera.pitch].map(r).join(',')}`;
}

function interact() {
  engaged = true;
  spinning = false;
  document.body.classList.add('interacted');
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'loaded') {
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, m.texwidth, m.texheight, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, m.texdata);
    splatCount = m.count;
    vertexCount = 0;
    sortBusy = false;
    lastSortDir = null;
    if (startCam) {
      camera.target = startCam.slice(0, 3);
      [camera.radius, camera.yaw, camera.pitch] = startCam.slice(3);
    } else {
      camera.frame(m.center, m.radius);
    }
    document.body.classList.add('loaded');
    setStatus(`${m.count.toLocaleString()} splats · processed in ${(m.ms / 1000).toFixed(1)}s`);
  } else if (m.type === 'sorted') {
    gl.bindBuffer(gl.ARRAY_BUFFER, indexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, m.depthIndex, gl.DYNAMIC_DRAW);
    vertexCount = m.depthIndex.length;
    lastSortMs = m.ms;
    sortBusy = false;
  } else if (m.type === 'error') {
    sortBusy = false;
    setStatus(`Error: ${m.message}`, true);
  }
};

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle('error', isError);
}

// ------------------------------------------------------------------ loading
async function loadUrl(url) {
  try {
    setStatus(`Downloading ${url.split('/').pop().split('?')[0]}…`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const total = Number(res.headers.get('content-length')) || 0;
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      const mb = (received / 1e6).toFixed(1);
      setStatus(total ? `Downloading… ${Math.round((100 * received) / total)}% (${mb} MB)` : `Downloading… ${mb} MB`);
    }
    const buf = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    sendToWorker(buf.buffer);
  } catch (err) {
    setStatus(`Failed to load: ${err.message}`, true);
  }
}

async function loadFile(file) {
  setStatus(`Reading ${file.name}…`);
  sendToWorker(await file.arrayBuffer());
}

function sendToWorker(buffer) {
  setStatus('Processing splats…');
  worker.postMessage({ type: 'load', buffer }, [buffer]);
}

document.getElementById('load-sample').onclick = () => loadUrl(SAMPLE_URL);
document.getElementById('open-file').onclick = () => fileInput.click();
fileInput.onchange = () => fileInput.files[0] && loadFile(fileInput.files[0]);

window.addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('dragging'); });
window.addEventListener('dragleave', () => document.body.classList.remove('dragging'));
window.addEventListener('drop', (e) => {
  e.preventDefault();
  document.body.classList.remove('dragging');
  const f = e.dataTransfer.files[0];
  if (f) loadFile(f);
});

if (params.get('url')) loadUrl(params.get('url'));

// ------------------------------------------------------------------ input
const keys = new Set();
window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.metaKey || e.ctrlKey) return;
  keys.add(e.code);
  interact();
  if (e.code === 'KeyU') camera.cycleUp();
  // Fine tilt, 0.5° per press (hold to keep going): Z/X roll the horizon, R/F lean.
  const TILT = (0.5 * Math.PI) / 180;
  if (e.code === 'KeyZ') camera.tilt('roll', -TILT);
  if (e.code === 'KeyX') camera.tilt('roll', TILT);
  if (e.code === 'KeyR') camera.tilt('lean', TILT);
  if (e.code === 'KeyF') camera.tilt('lean', -TILT);
  if (e.code === 'KeyC') {
    const view = viewString();
    navigator.clipboard?.writeText(view).catch(() => {});
    console.log(view);
    setStatus(`View copied: ${view}`);
  }
});
window.addEventListener('keyup', (e) => keys.delete(e.code));
window.addEventListener('blur', () => keys.clear());

const pointers = new Map();
let pinchDist = 0;
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  interact();
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button, shift: e.shiftKey });
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
  }
});
canvas.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const dist = Math.hypot(a.x - b.x, a.y - b.y);
    camera.zoom((pinchDist - dist) * 4);
    camera.pan(dx / 2, dy / 2);
    pinchDist = dist;
  } else if (p.button === 2 || p.button === 1 || e.shiftKey) {
    camera.pan(dx, dy);
  } else {
    camera.orbit(dx, dy);
  }
});
const endPointer = (e) => pointers.delete(e.pointerId);
canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);
canvas.addEventListener('wheel', (e) => {
  if (!engaged) return; // let an embedded page keep scrolling
  e.preventDefault();
  spinning = false;
  camera.zoom(e.deltaY);
}, { passive: false });

// ------------------------------------------------------------------ render loop
function projectionMatrix(fx, fy, width, height) {
  const znear = 0.01, zfar = 1000;
  return new Float32Array([
    (2 * fx) / width, 0, 0, 0,
    0, -(2 * fy) / height, 0, 0,
    0, 0, zfar / (zfar - znear), 1,
    0, 0, -(zfar * znear) / (zfar - znear), 0,
  ]);
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

let last = performance.now();
let fpsAccum = 0, fpsFrames = 0, fps = 0;

function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  fpsAccum += dt; fpsFrames++;
  if (fpsAccum > 0.5) { fps = fpsFrames / fpsAccum; fpsAccum = 0; fpsFrames = 0; }

  resize();
  camera.move(keys, dt);
  if (spinning && splatCount) camera.yaw += dt * 0.15;
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);

  if (splatCount) {
    const view = camera.viewMatrix();

    // Re-sort only when the viewing direction changes (order doesn't depend on translation).
    const dir = [view[2], view[6], view[10]];
    const changed = !lastSortDir || Math.abs(dir[0] - lastSortDir[0]) + Math.abs(dir[1] - lastSortDir[1]) + Math.abs(dir[2] - lastSortDir[2]) > 0.002;
    if (!sortBusy && changed) {
      sortBusy = true;
      lastSortDir = dir;
      worker.postMessage({ type: 'sort', view });
    }

    const fy = canvas.height / (2 * Math.tan(camera.fovY / 2));
    const fx = fy;
    gl.uniformMatrix4fv(uProjection, false, projectionMatrix(fx, fy, canvas.width, canvas.height));
    gl.uniformMatrix4fv(uView, false, view);
    gl.uniform2fv(uFocal, [fx, fy]);
    gl.uniform2fv(uViewport, [canvas.width, canvas.height]);

    if (vertexCount) {
      gl.bindVertexArray(vao);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, vertexCount);
    }
    statsEl.textContent = `${fps.toFixed(0)} fps · sort ${lastSortMs.toFixed(0)} ms · up ${UP_OPTIONS[camera.upIndex].name}`;
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
