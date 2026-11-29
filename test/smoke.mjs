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
self.onmessage({ data: { type: 'load', buffer: file.buffer.slice(0) } });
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
self.onmessage({ data: { type: 'sort', view: lookZ } });
let order = messages.shift().depthIndex;
assert.equal(order.length, N);
for (let k = 1; k < N; k++) assert.ok(order[k] > order[k - 1], 'ascending depth');
// Looking down -z: reversed.
const lookNegZ = new Float32Array([-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);
self.onmessage({ data: { type: 'sort', view: lookNegZ } });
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
console.log('camera ✓\nall good');
