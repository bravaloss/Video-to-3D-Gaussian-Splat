// Off-main-thread work: PLY conversion, packing splats into a GPU texture, and
// per-view depth sorting (16-bit counting sort, O(n)).
import { isPly, parsePly, ROW_BYTES } from './ply.js';
import { isCsplat, isGzip, decodeCsplat, gunzip } from './csplat.js';

// Any supported file -> 32-byte rows. Format is detected from content, not extension.
async function toRows(buffer) {
  if (isGzip(buffer)) buffer = await gunzip(buffer);
  if (isCsplat(buffer)) return decodeCsplat(buffer);
  if (isPly(buffer)) return parsePly(buffer);
  return buffer; // raw .splat
}

let f32 = null; // splat buffer viewed as float32 (8 floats per splat)
let count = 0;
let sizeList = null;
const counts = new Uint32Array(256 * 256);
const starts = new Uint32Array(256 * 256);

// float32 -> float16 bits
const _f = new Float32Array(1);
const _i = new Int32Array(_f.buffer);
function toHalf(v) {
  _f[0] = v;
  const f = _i[0];
  const sign = (f >> 31) & 0x0001;
  const exp = (f >> 23) & 0x00ff;
  let frac = f & 0x007fffff;
  let newExp;
  if (exp === 0) newExp = 0;
  else if (exp < 113) {
    newExp = 0;
    frac |= 0x00800000;
    frac >>= 113 - exp;
    if (frac & 0x01000000) { newExp = 1; frac = 0; }
  } else if (exp < 142) newExp = exp - 112;
  else { newExp = 31; frac = 0; }
  return (sign << 15) | (newExp << 10) | (frac >> 13);
}
const packHalf2x16 = (x, y) => (toHalf(x) | (toHalf(y) << 16)) >>> 0;

// Texture layout: 2 RGBA32UI texels per splat, 1024 splats per row.
//   texel 0: position xyz (float bits), unused
//   texel 1: 3D covariance (6 halves packed in 3 uints), RGBA8 color
function buildTexture(u8) {
  const texwidth = 1024 * 2;
  const texheight = Math.max(1, Math.ceil((2 * count) / texwidth));
  const texdata = new Uint32Array(texwidth * texheight * 4);
  const texF = new Float32Array(texdata.buffer);
  const texC = new Uint8Array(texdata.buffer);

  for (let i = 0; i < count; i++) {
    texF[8 * i + 0] = f32[8 * i + 0];
    texF[8 * i + 1] = f32[8 * i + 1];
    texF[8 * i + 2] = f32[8 * i + 2];

    texC[4 * (8 * i + 7) + 0] = u8[32 * i + 24 + 0];
    texC[4 * (8 * i + 7) + 1] = u8[32 * i + 24 + 1];
    texC[4 * (8 * i + 7) + 2] = u8[32 * i + 24 + 2];
    texC[4 * (8 * i + 7) + 3] = u8[32 * i + 24 + 3];

    const sx = f32[8 * i + 3], sy = f32[8 * i + 4], sz = f32[8 * i + 5];
    const w = (u8[32 * i + 28] - 128) / 128;
    const x = (u8[32 * i + 29] - 128) / 128;
    const y = (u8[32 * i + 30] - 128) / 128;
    const z = (u8[32 * i + 31] - 128) / 128;

    // M = S * R (rows scaled), Sigma = M^T M = R S^2 R^T
    const M = [
      1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y),
      2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x),
      2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y),
    ];
    for (let k = 0; k < 3; k++) { M[k] *= sx; M[3 + k] *= sy; M[6 + k] *= sz; }

    const s00 = M[0] * M[0] + M[3] * M[3] + M[6] * M[6];
    const s01 = M[0] * M[1] + M[3] * M[4] + M[6] * M[7];
    const s02 = M[0] * M[2] + M[3] * M[5] + M[6] * M[8];
    const s11 = M[1] * M[1] + M[4] * M[4] + M[7] * M[7];
    const s12 = M[1] * M[2] + M[4] * M[5] + M[7] * M[8];
    const s22 = M[2] * M[2] + M[5] * M[5] + M[8] * M[8];

    texdata[8 * i + 4] = packHalf2x16(4 * s00, 4 * s01);
    texdata[8 * i + 5] = packHalf2x16(4 * s02, 4 * s11);
    texdata[8 * i + 6] = packHalf2x16(4 * s12, 4 * s22);
  }
  return { texdata, texwidth, texheight };
}

// Robust scene center (per-axis median) and a radius that frames most splats.
function bounds() {
  const n = Math.min(count, 100000);
  const step = count / n;
  const xs = new Float32Array(n), ys = new Float32Array(n), zs = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    const i = Math.floor(k * step);
    xs[k] = f32[8 * i]; ys[k] = f32[8 * i + 1]; zs[k] = f32[8 * i + 2];
  }
  const med = (a) => a.slice().sort()[a.length >> 1];
  const center = [med(xs), med(ys), med(zs)];
  const d = new Float32Array(n);
  for (let k = 0; k < n; k++) d[k] = Math.hypot(xs[k] - center[0], ys[k] - center[1], zs[k] - center[2]);
  d.sort();
  const radius = Math.max(0.1, 2.0 * d[Math.floor(n * 0.5)]);
  return { center, radius };
}

// Front-to-back order along the camera's forward axis. Only the rotation part of the
// view matrix matters (translation shifts every depth equally).
function sort(view) {
  if (!sizeList || sizeList.length !== count) sizeList = new Int32Array(count);
  let maxD = -Infinity, minD = Infinity;
  const a = view[2], b = view[6], c = view[10];
  for (let i = 0; i < count; i++) {
    const d = ((a * f32[8 * i] + b * f32[8 * i + 1] + c * f32[8 * i + 2]) * 4096) | 0;
    sizeList[i] = d;
    if (d > maxD) maxD = d;
    if (d < minD) minD = d;
  }
  const inv = maxD > minD ? (256 * 256 - 1) / (maxD - minD) : 0;
  counts.fill(0);
  for (let i = 0; i < count; i++) {
    sizeList[i] = ((sizeList[i] - minD) * inv) | 0;
    counts[sizeList[i]]++;
  }
  starts[0] = 0;
  for (let i = 1; i < 256 * 256; i++) starts[i] = starts[i - 1] + counts[i - 1];
  const depthIndex = new Uint32Array(count);
  for (let i = 0; i < count; i++) depthIndex[starts[sizeList[i]]++] = i;
  return depthIndex;
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'load') {
      const t0 = performance.now();
      const buf = await toRows(msg.buffer);
      count = Math.floor(buf.byteLength / ROW_BYTES);
      if (!count) throw new Error('file contains no splats');
      f32 = new Float32Array(buf, 0, count * 8);
      const u8 = new Uint8Array(buf, 0, count * ROW_BYTES);
      const { texdata, texwidth, texheight } = buildTexture(u8);
      const { center, radius } = bounds();
      self.postMessage(
        { type: 'loaded', count, texdata, texwidth, texheight, center, radius, ms: performance.now() - t0 },
        [texdata.buffer],
      );
    } else if (msg.type === 'sort' && f32) {
      const t0 = performance.now();
      const depthIndex = sort(msg.view);
      self.postMessage({ type: 'sorted', depthIndex, ms: performance.now() - t0 }, [depthIndex.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message || String(err) });
  }
};
