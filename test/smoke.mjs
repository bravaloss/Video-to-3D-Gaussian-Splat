// Smoke test: build a synthetic 3DGS .ply, run it through the parser and the worker
// (texture packing + depth sort), and check the results.
import assert from 'node:assert/strict';
import { parsePly, isPly } from '../src/ply.js';

const N = 5000;
const props = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2',
  ...Array.from({ length: 45 }, (_, i) => `f_rest_${i}`),
  'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
const header = `ply\nformat binary_little_endian 1.0\nelement vertex ${N}\n` +
  props.map((p) => `property float ${p}`).join('\n') + '\nend_header\n';
const headerBytes = new TextEncoder().encode(header);
const body = new Float32Array(N * props.length);
const col = (name) => props.indexOf(name);
for (let i = 0; i < N; i++) {
  const r = body.subarray(i * props.length, (i + 1) * props.length);
  r[col('x')] = Math.random() * 10 - 5;
  r[col('y')] = Math.random() * 10 - 5;
  r[col('z')] = i * 0.01; // depth increases with index
  r[col('f_dc_0')] = 0; r[col('f_dc_1')] = 1; r[col('f_dc_2')] = -1;
  r[col('opacity')] = 0; // sigmoid -> 0.5
  r[col('scale_0')] = Math.log(0.1); r[col('scale_1')] = Math.log(0.2); r[col('scale_2')] = Math.log(0.3);
  r[col('rot_0')] = 2; // un-normalized identity quaternion
}
const file = new Uint8Array(headerBytes.length + body.byteLength);
file.set(headerBytes);
file.set(new Uint8Array(body.buffer), headerBytes.length);

// ---- parser
assert.ok(isPly(file.buffer));
const t0 = performance.now();
const splat = parsePly(file.buffer.slice(0));
assert.equal(splat.byteLength, N * 32);
const f = new Float32Array(splat), u = new Uint8Array(splat);
assert.ok(Math.abs(f[8 * 7 + 2] - 0.07) < 1e-6, 'position');
assert.ok(Math.abs(f[3] - 0.1) < 1e-6 && Math.abs(f[5] - 0.3) < 1e-6, 'scale exp');
assert.equal(u[24], 127); // 0.5*255
assert.equal(u[25], Math.floor((0.5 + 0.28209479177387814) * 255));
assert.equal(u[27], 127); // opacity sigmoid(0)
assert.deepEqual([...u.subarray(28, 32)], [255, 128, 128, 128], 'normalized quaternion');
console.log(`parsePly: ${N} splats in ${(performance.now() - t0).toFixed(1)} ms ✓`);

// ---- worker (texture + sort)
const messages = [];
globalThis.self = { postMessage: (m) => messages.push(m) };
await import('../src/worker.js');
await self.onmessage({ data: { type: 'load', buffer: file.buffer.slice(0) } });
const loaded = messages.shift();
assert.equal(loaded.type, 'loaded', loaded.message);
assert.equal(loaded.count, N);
assert.equal(loaded.texwidth, 2048);
assert.equal(loaded.texheight, Math.ceil((2 * N) / 2048));
const texF = new Float32Array(loaded.texdata.buffer);
assert.ok(Math.abs(texF[8 * 7 + 2] - 0.07) < 1e-6, 'texture position');
console.log(`texture ${loaded.texwidth}x${loaded.texheight}, center ${loaded.center.map((v) => v.toFixed(2))}, radius ${loaded.radius.toFixed(2)} ✓`);

// Camera looking down +z: front-to-back order should follow increasing z (= index).
const lookZ = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
await self.onmessage({ data: { type: 'sort', view: lookZ } });
let order = messages.shift().depthIndex;
assert.equal(order.length, N);
for (let k = 1; k < N; k++) assert.ok(order[k] > order[k - 1], 'ascending depth');
// Looking down -z: reversed.
const lookNegZ = new Float32Array([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);
await self.onmessage({ data: { type: 'sort', view: lookNegZ } });
order = messages.shift().depthIndex;
for (let k = 1; k < N; k++) assert.ok(order[k] < order[k - 1], 'descending depth');
assert.equal(new Set(order).size, N, 'permutation');
console.log('depth sort ✓');

// ---- camera produces orthonormal OpenCV-style view
const { OrbitCamera } = await import('../src/camera.js');
const cam = new OrbitCamera();
cam.frame([1, 2, 3], 4);
cam.orbit(120, -40);
const v = cam.viewMatrix();
const tgt = [1, 2, 3];
const zc = v[2] * tgt[0] + v[6] * tgt[1] + v[10] * tgt[2] + v[14];
const xc = v[0] * tgt[0] + v[4] * tgt[1] + v[8] * tgt[2] + v[12];
assert.ok(Math.abs(zc - 4) < 1e-4 && Math.abs(xc) < 1e-4, 'target is straight ahead at distance radius');
console.log('camera ✓');
// tilt: roll levels the horizon without moving the camera; lean keeps the view identical
{
  const c2 = new OrbitCamera();
  c2.frame([1, 2, 3], 4); c2.orbit(80, -30);
  const before = c2.axes();
  c2.tilt('roll', 0.2);
  const after = c2.axes();
  const d = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  assert.ok(d(before.eye, after.eye) < 1e-6, 'roll keeps the eye in place');
  assert.ok(d(before.f, after.f) < 1e-6, 'roll keeps the view direction');
  const ang = Math.acos(Math.min(1, before.r[0] * after.r[0] + before.r[1] * after.r[1] + before.r[2] * after.r[2]));
  assert.ok(Math.abs(ang - 0.2) < 1e-3, `roll turns the horizon by the angle (${ang})`);
  const b2 = c2.axes();
  c2.tilt('lean', 0.15);
  const a2 = c2.axes();
  assert.ok(d(b2.eye, a2.eye) < 1e-6 && d(b2.r, a2.r) < 1e-6, 'lean keeps the current view');
  const c3 = new OrbitCamera();
  c3.setCustomUp([0.1, 0.05, 0.99]);
  assert.equal(c3.upIndex, 2, 'custom up snaps its basis to +Z');
  c3.cycleUp();
  assert.equal(c3.customUp, null, 'U clears the fine tilt');
}
console.log('camera tilt ✓');

// ---- .csplat: filters + quantization round trip
const { encodeCsplat, decodeCsplat, gunzip, isGzip } = await import('../src/csplat.js');
const { gzipSync } = await import('node:zlib');
const M = 20000;
const src = new ArrayBuffer(M * 32);
const sf = new Float32Array(src), su = new Uint8Array(src);
for (let i = 0; i < M; i++) {
  sf[8 * i] = Math.random() * 2 - 1; sf[8 * i + 1] = Math.random() * 2 - 1; sf[8 * i + 2] = Math.random() * 2 - 1;
  sf[8 * i + 3] = 0.001 + Math.random() * 0.05; sf[8 * i + 4] = 0.002; sf[8 * i + 5] = 0.01;
  su.set([i & 255, (i >> 8) & 255, 200, 128 + (i % 100)], 32 * i + 24); // r,g encode i exactly
  su.set([255, 128, 128, 128], 32 * i + 28);
}
// planted junk: 10 transparent, 10 far away, 10 huge
for (let i = 0; i < 10; i++) su[32 * i + 27] = 1;
for (let i = 10; i < 20; i++) sf[8 * i] = 500;
for (let i = 20; i < 30; i++) sf[8 * i + 3] = 50;

const { bytes, stats } = encodeCsplat(src);
assert.deepEqual([stats.opacity, stats.far, stats.huge, stats.output], [10, 10, 10, M - 30]);
const gz = gzipSync(bytes);
assert.ok(isGzip(gz.buffer.slice(gz.byteOffset, gz.byteOffset + gz.length)));
const decoded = decodeCsplat(await gunzip(gz));
assert.equal(decoded.byteLength, (M - 30) * 32);

// Match decoded splats back to originals via the index stored in r,g.
const df = new Float32Array(decoded), du = new Uint8Array(decoded);
let maxPosErr = 0, maxScaleErr = 0;
const seen = new Set();
for (let j = 0; j < M - 30; j++) {
  const i = du[32 * j + 24] | (du[32 * j + 25] << 8);
  assert.ok(i >= 30 && !seen.has(i), `bad/duplicate splat ${i}`);
  seen.add(i);
  assert.deepEqual([...du.subarray(32 * j + 24, 32 * j + 32)], [...su.subarray(32 * i + 24, 32 * i + 32)], 'color/rotation exact');
  for (let a = 0; a < 3; a++) {
    maxPosErr = Math.max(maxPosErr, Math.abs(df[8 * j + a] - sf[8 * i + a]));
    maxScaleErr = Math.max(maxScaleErr, Math.abs(df[8 * j + 3 + a] / sf[8 * i + 3 + a] - 1));
  }
}
assert.ok(maxPosErr < 1e-3, `position error ${maxPosErr}`);
assert.ok(maxScaleErr < 0.02, `scale error ${maxScaleErr}`);
const capped = encodeCsplat(src, { maxSplats: 1000 });
assert.equal(capped.stats.output, 1000);
console.log(`csplat ✓  (${(gz.length / (M - 30)).toFixed(1)} B/splat, max pos err ${maxPosErr.toExponential(1)}, max scale err ${(maxScaleErr * 100).toFixed(2)}%)`);
console.log('all good');
