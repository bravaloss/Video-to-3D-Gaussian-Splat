// Cleanup + compact ".csplat" format.
//
// Input/output of this module is the renderer's 32-byte row layout (see ply.js):
//   pos f32x3 | scale f32x3 | rgba u8x4 | rot u8x4
//
// .csplat layout (little-endian, then the whole file is gzipped):
//   header  32 B   "CSPL", version u32, count u32, chunkSize u32, shDegree u32, 3x reserved u32
//   chunks  48 B each, one per 256 splats (Morton-ordered, so chunks are spatially tight):
//           posMin f32x3, posMax f32x3, logScaleMin f32x3, logScaleMax f32x3
//   pos     u16x3 per splat, quantized within its chunk's bounds
//   scale   u8x3  per splat, log-scale quantized within its chunk's range
//   color   u8x4  per splat (RGBA)
//   rot     u8x4  per splat (quaternion w,x,y,z, same encoding as .splat)
// Fields are stored as separate arrays (struct-of-arrays) so gzip finds more redundancy.

export const MAGIC = 'CSPL';
export const VERSION = 1;
export const CHUNK = 256;
const HEADER_BYTES = 32;
const CHUNK_FLOATS = 12;

export const DEFAULTS = {
  minOpacity: 0.02,     // drop splats less opaque than this (0..1)
  maxDistFactor: 3,     // drop splats farther than this x the 95th-percentile distance from the scene center
  maxScaleFactor: 0.5,  // drop splats whose largest axis exceeds this x that same distance
  maxSplats: 0,         // keep only the N most visible splats (0 = no limit)
};

function percentile(sorted, p) {
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
}

// Morton code: interleave the bits of three 10-bit integers.
function part1by2(x) {
  x &= 0x3ff;
  x = (x | (x << 16)) & 0x30000ff;
  x = (x | (x << 8)) & 0x300f00f;
  x = (x | (x << 4)) & 0x30c30c3;
  x = (x | (x << 2)) & 0x9249249;
  return x;
}

/** Filter + reorder + quantize. Returns { bytes (uncompressed .csplat), stats }. */
export function encodeCsplat(rows, options = {}) {
  const opt = { ...DEFAULTS, ...options };
  const n = Math.floor(rows.byteLength / 32);
  const f32 = new Float32Array(rows, 0, n * 8);
  const u8 = new Uint8Array(rows, 0, n * 32);
  const stats = { input: n, opacity: 0, far: 0, huge: 0, invalid: 0, capped: 0 };

  // --- scene center (per-axis median) and extent (95th-percentile distance), from a sample
  const S = Math.min(n, 200000), step = n / S;
  const axis = (a) => Float32Array.from({ length: S }, (_, k) => f32[8 * Math.floor(k * step) + a]).sort();
  const xs = axis(0), ys = axis(1), zs = axis(2);
  const c = [percentile(xs, 0.5), percentile(ys, 0.5), percentile(zs, 0.5)];
  const dists = Float32Array.from({ length: S }, (_, k) => {
    const i = Math.floor(k * step);
    return Math.hypot(f32[8 * i] - c[0], f32[8 * i + 1] - c[1], f32[8 * i + 2] - c[2]);
  }).sort();
  const extent = Math.max(1e-6, percentile(dists, 0.95));
  const maxDist = opt.maxDistFactor * extent;
  const maxScale = opt.maxScaleFactor * extent;
  const minAlpha = Math.round(opt.minOpacity * 255);

  // --- filter
  let kept = [];
  for (let i = 0; i < n; i++) {
    const x = f32[8 * i], y = f32[8 * i + 1], z = f32[8 * i + 2];
    const s0 = f32[8 * i + 3], s1 = f32[8 * i + 4], s2 = f32[8 * i + 5];
    if (!Number.isFinite(x + y + z + s0 + s1 + s2)) { stats.invalid++; continue; }
    if (u8[32 * i + 27] < minAlpha) { stats.opacity++; continue; }
    if (Math.hypot(x - c[0], y - c[1], z - c[2]) > maxDist) { stats.far++; continue; }
    if (Math.max(s0, s1, s2) > maxScale) { stats.huge++; continue; }
    kept.push(i);
  }

  // --- optional cap: keep the most visible (opacity x approximate projected area)
  if (opt.maxSplats > 0 && kept.length > opt.maxSplats) {
    const importance = new Float32Array(n);
    for (const i of kept) {
      const s = [f32[8 * i + 3], f32[8 * i + 4], f32[8 * i + 5]].sort((a, b) => b - a);
      importance[i] = u8[32 * i + 27] * s[0] * s[1];
    }
    kept.sort((a, b) => importance[b] - importance[a]);
    stats.capped = kept.length - opt.maxSplats;
    kept = kept.slice(0, opt.maxSplats);
  }
  const m = kept.length;
  stats.output = m;
  if (!m) throw new Error('every splat was filtered out; loosen the thresholds');

  // --- Morton order so each chunk of 256 is spatially compact
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const i of kept) for (let a = 0; a < 3; a++) {
    const v = f32[8 * i + a];
    if (v < lo[a]) lo[a] = v;
    if (v > hi[a]) hi[a] = v;
  }
  const codes = new Uint32Array(n);
  for (const i of kept) {
    const q = [0, 1, 2].map((a) => (hi[a] > lo[a] ? Math.floor(((f32[8 * i + a] - lo[a]) / (hi[a] - lo[a])) * 1023) : 0));
    codes[i] = ((part1by2(q[0]) | (part1by2(q[1]) << 1) | (part1by2(q[2]) << 2)) >>> 0);
  }
  const order = Uint32Array.from(kept).sort((a, b) => codes[a] - codes[b]);

  // --- write
  const numChunks = Math.ceil(m / CHUNK);
  const posOff = HEADER_BYTES + numChunks * CHUNK_FLOATS * 4;
  const scaleOff = posOff + m * 6;
  const colorOff = scaleOff + m * 3;
  const rotOff = colorOff + m * 4;
  const total = rotOff + m * 4;

  const out = new ArrayBuffer(total);
  const dv = new DataView(out);
  const ob = new Uint8Array(out);
  for (let k = 0; k < 4; k++) ob[k] = MAGIC.charCodeAt(k);
  dv.setUint32(4, VERSION, true);
  dv.setUint32(8, m, true);
  dv.setUint32(12, CHUNK, true);
  dv.setUint32(16, 0, true); // SH degree: color only for now

  const chunkF = new Float32Array(out, HEADER_BYTES, numChunks * CHUNK_FLOATS);
  const pos = new Uint16Array(out, posOff, m * 3);
  const logS = (v) => Math.log(Math.max(v, 1e-8));

  for (let ch = 0; ch < numChunks; ch++) {
    const start = ch * CHUNK, end = Math.min(m, start + CHUNK);
    const pmin = [Infinity, Infinity, Infinity], pmax = [-Infinity, -Infinity, -Infinity];
    const smin = [Infinity, Infinity, Infinity], smax = [-Infinity, -Infinity, -Infinity];
    for (let j = start; j < end; j++) {
      const i = order[j];
      for (let a = 0; a < 3; a++) {
        const p = f32[8 * i + a], s = logS(f32[8 * i + 3 + a]);
        if (p < pmin[a]) pmin[a] = p;
        if (p > pmax[a]) pmax[a] = p;
        if (s < smin[a]) smin[a] = s;
        if (s > smax[a]) smax[a] = s;
      }
    }
    chunkF.set([...pmin, ...pmax, ...smin, ...smax], ch * CHUNK_FLOATS);

    for (let j = start; j < end; j++) {
      const i = order[j];
      for (let a = 0; a < 3; a++) {
        const pr = pmax[a] - pmin[a], sr = smax[a] - smin[a];
        pos[3 * j + a] = pr > 0 ? Math.round(((f32[8 * i + a] - pmin[a]) / pr) * 65535) : 0;
        ob[scaleOff + 3 * j + a] = sr > 0 ? Math.round(((logS(f32[8 * i + 3 + a]) - smin[a]) / sr) * 255) : 0;
      }
      for (let k = 0; k < 4; k++) {
        ob[colorOff + 4 * j + k] = u8[32 * i + 24 + k];
        ob[rotOff + 4 * j + k] = u8[32 * i + 28 + k];
      }
    }
  }
  return { bytes: ob, stats };
}

export function isCsplat(buffer) {
  const b = new Uint8Array(buffer, 0, Math.min(4, buffer.byteLength));
  return String.fromCharCode(...b) === MAGIC;
}

export function isGzip(buffer) {
  const b = new Uint8Array(buffer, 0, Math.min(2, buffer.byteLength));
  return b[0] === 0x1f && b[1] === 0x8b;
}

/** .csplat (uncompressed) -> 32-byte rows for the renderer. */
export function decodeCsplat(buffer) {
  if (!isCsplat(buffer)) throw new Error('not a .csplat file');
  const dv = new DataView(buffer);
  const version = dv.getUint32(4, true);
  if (version !== VERSION) throw new Error(`unsupported .csplat version ${version}`);
  const m = dv.getUint32(8, true);
  const chunk = dv.getUint32(12, true);
  const numChunks = Math.ceil(m / chunk);
  const posOff = HEADER_BYTES + numChunks * CHUNK_FLOATS * 4;
  const scaleOff = posOff + m * 6, colorOff = scaleOff + m * 3, rotOff = colorOff + m * 4;
  if (buffer.byteLength < rotOff + m * 4) throw new Error('.csplat file is truncated');

  const chunkF = new Float32Array(buffer, HEADER_BYTES, numChunks * CHUNK_FLOATS);
  const pos = new Uint16Array(buffer, posOff, m * 3);
  const ib = new Uint8Array(buffer);
  const out = new ArrayBuffer(m * 32);
  const f32 = new Float32Array(out), u8 = new Uint8Array(out);

  for (let j = 0; j < m; j++) {
    const cb = Math.floor(j / chunk) * CHUNK_FLOATS;
    for (let a = 0; a < 3; a++) {
      const pmin = chunkF[cb + a], pmax = chunkF[cb + 3 + a];
      const smin = chunkF[cb + 6 + a], smax = chunkF[cb + 9 + a];
      f32[8 * j + a] = pmin + (pos[3 * j + a] / 65535) * (pmax - pmin);
      f32[8 * j + 3 + a] = Math.exp(smin + (ib[scaleOff + 3 * j + a] / 255) * (smax - smin));
    }
    for (let k = 0; k < 4; k++) {
      u8[32 * j + 24 + k] = ib[colorOff + 4 * j + k];
      u8[32 * j + 28 + k] = ib[rotOff + 4 * j + k];
    }
  }
  return out;
}

/** gunzip using the Web Streams API (browsers, workers, Node 18+). */
export async function gunzip(buffer) {
  const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}
