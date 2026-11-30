// Orbit camera producing OpenCV-convention view matrices (x right, y down, z forward),
// which is the convention COLMAP / 3DGS scenes are trained in.

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a) => scale(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));

// World "up" options, cycled with U. COLMAP scenes are usually -Y up.
export const UP_OPTIONS = [
  { name: '-Y', v: [0, -1, 0] },
  { name: '+Y', v: [0, 1, 0] },
  { name: '+Z', v: [0, 0, 1] },
  { name: '-Z', v: [0, 0, -1] },
];

export class OrbitCamera {
  constructor() {
    this.target = [0, 0, 0];
    this.radius = 5;
    this.yaw = 0;
    this.pitch = 0.3;
    this.upIndex = 0;
    this.customUp = null; // fine-tuned up vector (set by tilt / up=x,y,z), overrides upIndex
    this.fovY = (60 * Math.PI) / 180;
  }

  get up() { return this.customUp || UP_OPTIONS[this.upIndex].v; }

  setCustomUp(v) {
    const n = normalize(v);
    if (!Number.isFinite(n[0] + n[1] + n[2])) return;
    this.customUp = n;
    // Snap the orbit's reference to the nearest axis so the basis stays stable.
    let best = 0;
    UP_OPTIONS.forEach((o, i) => { if (dot(o.v, n) > dot(UP_OPTIONS[best].v, n)) best = i; });
    this.upIndex = best;
  }

  // Rotate the world-up vector by `angle` radians without moving the camera:
  //   'roll' turns it around the view direction (levels a tilted horizon),
  //   'lean' turns it around the camera's right axis (stops a wobbly orbit).
  tilt(kind, angle) {
    const { eye, f, r } = this.axes();
    const k = kind === 'roll' ? f : r;
    const u = this.up;
    const c = Math.cos(angle), s = Math.sin(angle);
    this.customUp = normalize(add(add(scale(u, c), scale(cross(k, u), s)), scale(k, dot(k, u) * (1 - c))));
    // Re-express the eye direction in the new basis so the view doesn't jump.
    const dir = normalize(sub(eye, this.target));
    const { u: nu, a, b } = this.#planeBasis();
    this.pitch = Math.asin(Math.max(-1, Math.min(1, dot(dir, nu))));
    this.yaw = Math.atan2(dot(dir, b), dot(dir, a));
  }

  frame(center, radius) {
    this.target = [...center];
    this.radius = radius;
    this.yaw = 0;
    this.pitch = 0.3;
  }

  cycleUp() {
    this.upIndex = (this.upIndex + 1) % UP_OPTIONS.length;
    this.customUp = null;
  }

  // Two unit vectors spanning the plane perpendicular to up. The reference axis
  // comes from the snapped axis, not the tilted vector, so it never flips mid-tilt.
  #planeBasis() {
    const u = this.up;
    const base = UP_OPTIONS[this.upIndex].v;
    const ref = Math.abs(base[1]) > 0.5 ? [0, 0, 1] : [0, 1, 0];
    const a = normalize(cross(ref, u));
    const b = cross(u, a);
    return { u, a, b };
  }

  eye() {
    const { u, a, b } = this.#planeBasis();
    const cp = Math.cos(this.pitch);
    const dir = add(add(scale(a, cp * Math.cos(this.yaw)), scale(b, cp * Math.sin(this.yaw))), scale(u, Math.sin(this.pitch)));
    return add(this.target, scale(dir, this.radius));
  }

  axes() {
    const eye = this.eye();
    const f = normalize(sub(this.target, eye));
    const r = normalize(cross(f, this.up));
    const d = cross(f, r);
    return { eye, f, r, d };
  }

  // World -> camera, column-major (WebGL layout).
  viewMatrix() {
    const { eye, f, r, d } = this.axes();
    return new Float32Array([
      r[0], d[0], f[0], 0,
      r[1], d[1], f[1], 0,
      r[2], d[2], f[2], 0,
      -dot(r, eye), -dot(d, eye), -dot(f, eye), 1,
    ]);
  }

  orbit(dx, dy) {
    this.yaw -= dx * 0.005;
    this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch + dy * 0.005));
  }

  pan(dx, dy) {
    const { r, d } = this.axes();
    const k = this.radius * 0.0012;
    this.target = sub(this.target, add(scale(r, dx * k), scale(d, dy * k)));
  }

  zoom(delta) {
    this.radius = Math.max(0.01, this.radius * Math.exp(delta * 0.001));
  }

  // WASD = move along view, Q/E = down/up. dt in seconds.
  move(keys, dt) {
    const { f, r } = this.axes();
    const s = this.radius * dt * 0.8;
    let m = [0, 0, 0];
    if (keys.has('KeyW')) m = add(m, f);
    if (keys.has('KeyS')) m = sub(m, f);
    if (keys.has('KeyD')) m = add(m, r);
    if (keys.has('KeyA')) m = sub(m, r);
    if (keys.has('KeyE')) m = add(m, this.up);
    if (keys.has('KeyQ')) m = sub(m, this.up);
    if (m[0] || m[1] || m[2]) {
      this.target = add(this.target, scale(m, s));
      return true;
    }
    return false;
  }
}
