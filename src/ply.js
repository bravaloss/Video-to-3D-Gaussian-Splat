// Convert a 3D Gaussian Splatting .ply (as written by 3DGS, gsplat, nerfstudio, Brush)
// into the compact 32-byte-per-splat ".splat" layout used by the renderer:
//
//   bytes  0-11  position   float32 x3
//   bytes 12-23  scale      float32 x3   (already exp()'d)
//   bytes 24-27  color      uint8 RGBA   (SH degree-0 color, sigmoid opacity)
//   bytes 28-31  rotation   uint8 x4     (quaternion w,x,y,z mapped from [-1,1] to [0,255])

export const ROW_BYTES = 32;
const SH_C0 = 0.28209479177387814;

const TYPE_SIZES = {
  char: 1, int8: 1, uchar: 1, uint8: 1,
  short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4,
  float: 4, float32: 4, double: 8, float64: 8,
};

function reader(type) {
  switch (type) {
    case 'char': case 'int8': return (dv, o) => dv.getInt8(o);
    case 'uchar': case 'uint8': return (dv, o) => dv.getUint8(o);
    case 'short': case 'int16': return (dv, o) => dv.getInt16(o, true);
    case 'ushort': case 'uint16': return (dv, o) => dv.getUint16(o, true);
    case 'int': case 'int32': return (dv, o) => dv.getInt32(o, true);
    case 'uint': case 'uint32': return (dv, o) => dv.getUint32(o, true);
    case 'float': case 'float32': return (dv, o) => dv.getFloat32(o, true);
    case 'double': case 'float64': return (dv, o) => dv.getFloat64(o, true);
    default: throw new Error(`unsupported PLY type ${type}`);
  }
}

export function isPly(buffer) {
  const b = new Uint8Array(buffer, 0, Math.min(4, buffer.byteLength));
  return b[0] === 0x70 && b[1] === 0x6c && b[2] === 0x79 && (b[3] === 0x0a || b[3] === 0x0d); // "ply\n"
}

export function parsePly(buffer) {
  const bytes = new Uint8Array(buffer);
  const marker = new TextEncoder().encode('end_header');
  let headerEnd = -1;
  for (let i = 0; i < Math.min(bytes.length, 1 << 16) - marker.length; i++) {
    let ok = true;
    for (let j = 0; j < marker.length; j++) if (bytes[i + j] !== marker[j]) { ok = false; break; }
    if (ok) { headerEnd = i + marker.length; break; }
  }
  if (headerEnd < 0) throw new Error('not a PLY file (no end_header)');
  while (bytes[headerEnd] === 0x0d || bytes[headerEnd] === 0x0a) {
    headerEnd++;
    if (bytes[headerEnd - 1] === 0x0a) break;
  }

  const header = new TextDecoder().decode(bytes.subarray(0, headerEnd));
  if (!/format binary_little_endian/.test(header)) {
    throw new Error('only binary_little_endian PLY files are supported');
  }

  let vertexCount = 0, current = null, seenVertex = false;
  const props = {};
  let stride = 0;
  for (const raw of header.split(/\r?\n/)) {
    const t = raw.trim().split(/\s+/);
    if (t[0] === 'element') {
      current = t[1];
      if (current === 'vertex') { vertexCount = parseInt(t[2], 10); seenVertex = true; }
      else if (!seenVertex && parseInt(t[2], 10) > 0) throw new Error(`PLY element "${current}" before vertex is not supported`);
    } else if (t[0] === 'property' && current === 'vertex') {
      if (t[1] === 'list') throw new Error('list properties on vertex are not supported');
      props[t[2]] = { offset: stride, read: reader(t[1]) };
      stride += TYPE_SIZES[t[1]];
    }
  }
  if (!vertexCount) throw new Error('PLY has no vertices');
  for (const k of ['x', 'y', 'z']) if (!props[k]) throw new Error(`PLY missing property ${k}`);

  const dv = new DataView(buffer, headerEnd);
  const out = new ArrayBuffer(vertexCount * ROW_BYTES);
  const f32 = new Float32Array(out);
  const u8 = new Uint8Array(out);
  const get = (name, base, fallback) => (props[name] ? props[name].read(dv, base + props[name].offset) : fallback);
  const clamp255 = (v) => (v < 0 ? 0 : v > 255 ? 255 : v);

  const hasSH = !!props.f_dc_0;
  const hasScale = !!props.scale_0;
  for (let i = 0; i < vertexCount; i++) {
    const base = i * stride;
    f32[8 * i + 0] = get('x', base);
    f32[8 * i + 1] = get('y', base);
    f32[8 * i + 2] = get('z', base);

    if (hasScale) {
      f32[8 * i + 3] = Math.exp(get('scale_0', base));
      f32[8 * i + 4] = Math.exp(get('scale_1', base));
      f32[8 * i + 5] = Math.exp(get('scale_2', base));
    } else {
      f32[8 * i + 3] = f32[8 * i + 4] = f32[8 * i + 5] = 0.01; // plain point cloud
    }

    const c = 4 * (8 * i + 6);
    if (hasSH) {
      u8[c + 0] = clamp255((0.5 + SH_C0 * get('f_dc_0', base)) * 255);
      u8[c + 1] = clamp255((0.5 + SH_C0 * get('f_dc_1', base)) * 255);
      u8[c + 2] = clamp255((0.5 + SH_C0 * get('f_dc_2', base)) * 255);
    } else {
      u8[c + 0] = get('red', base, 255);
      u8[c + 1] = get('green', base, 255);
      u8[c + 2] = get('blue', base, 255);
    }
    u8[c + 3] = props.opacity ? clamp255(255 / (1 + Math.exp(-get('opacity', base)))) : 255;

    let qw = get('rot_0', base, 1), qx = get('rot_1', base, 0), qy = get('rot_2', base, 0), qz = get('rot_3', base, 0);
    const qn = Math.hypot(qw, qx, qy, qz) || 1;
    const r = 4 * (8 * i + 7);
    u8[r + 0] = clamp255((qw / qn) * 128 + 128);
    u8[r + 1] = clamp255((qx / qn) * 128 + 128);
    u8[r + 2] = clamp255((qy / qn) * 128 + 128);
    u8[r + 3] = clamp255((qz / qn) * 128 + 128);
  }

  // Plain point clouds (e.g. COLMAP export) have arbitrary scale: size points relative
  // to the scene extent (median distance from the median point) instead.
  if (!hasScale) {
    const n = Math.min(vertexCount, 20000), step = vertexCount / n;
    const pick = (axis) => Float32Array.from({ length: n }, (_, k) => f32[8 * Math.floor(k * step) + axis]).sort()[n >> 1];
    const c = [pick(0), pick(1), pick(2)];
    const d = Float32Array.from({ length: n }, (_, k) => {
      const i = Math.floor(k * step);
      return Math.hypot(f32[8 * i] - c[0], f32[8 * i + 1] - c[1], f32[8 * i + 2] - c[2]);
    }).sort();
    const s = Math.max(1e-6, d[n >> 1] * 0.004);
    for (let i = 0; i < vertexCount; i++) f32[8 * i + 3] = f32[8 * i + 4] = f32[8 * i + 5] = s;
  }
  return out;
}
