#!/usr/bin/env node
// Clean up and compress a trained splat for the web.
//
//   node tools/compress.mjs <input.ply|.splat> [output.csplat] [options]
//
// Options:
//   --min-opacity X     drop splats less opaque than X (0..1)            default 0.02
//   --max-dist X        drop splats farther than X * scene extent         default 3
//   --max-scale X       drop splats bigger than X * scene extent          default 0.5
//   --max-splats N      keep only the N most visible splats               default: no limit
//   --splat             also write a plain .splat (32 B/splat, works in other viewers)
import { readFileSync, writeFileSync, statSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { basename, extname, join, dirname } from 'node:path';
import { isPly, parsePly } from '../src/ply.js';
import { encodeCsplat, decodeCsplat, DEFAULTS } from '../src/csplat.js';

const args = process.argv.slice(2);
const usage = () => readFileSync(new URL(import.meta.url), 'utf8').split('\n').slice(1, 12).map((l) => l.replace(/^\/\/ ?/, '')).join('\n');
if (!args.length || args.includes('-h') || args.includes('--help')) {
  console.log(usage());
  process.exit(args.length ? 0 : 1);
}
const positional = [];
const opts = {};
let writeSplat = false;
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  const num = () => {
    const v = Number(args[++i]);
    if (!Number.isFinite(v)) { console.error(`${a} needs a number`); process.exit(1); }
    return v;
  };
  if (a === '--min-opacity') opts.minOpacity = num();
  else if (a === '--max-dist') opts.maxDistFactor = num();
  else if (a === '--max-scale') opts.maxScaleFactor = num();
  else if (a === '--max-splats') opts.maxSplats = Math.floor(num());
  else if (a === '--splat') writeSplat = true;
  else if (a.startsWith('--')) { console.error(`unknown option ${a}`); process.exit(1); }
  else positional.push(a);
}
if (!positional.length) { console.log(usage()); process.exit(1); }

const input = positional[0];
const output = positional[1] || join(dirname(input), basename(input, extname(input)) + '.csplat');
const mb = (b) => `${(b / 1e6).toFixed(1)} MB`;

const t0 = performance.now();
const file = readFileSync(input);
const buf = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
const rows = isPly(buf) ? parsePly(buf) : buf;

const { bytes, stats } = encodeCsplat(rows, opts);
const gz = gzipSync(bytes, { level: 9 });
writeFileSync(output, gz);

const o = { ...DEFAULTS, ...opts };
console.log(`input   ${input}  (${mb(statSync(input).size)}, ${stats.input.toLocaleString()} splats)`);
console.log('removed');
console.log(`  ${stats.opacity.toLocaleString().padStart(10)}  nearly invisible (opacity < ${o.minOpacity})`);
console.log(`  ${stats.far.toLocaleString().padStart(10)}  far away (> ${o.maxDistFactor}x scene extent)`);
console.log(`  ${stats.huge.toLocaleString().padStart(10)}  oversized (> ${o.maxScaleFactor}x scene extent)`);
if (stats.invalid) console.log(`  ${stats.invalid.toLocaleString().padStart(10)}  invalid (NaN/Inf)`);
if (stats.capped) console.log(`  ${stats.capped.toLocaleString().padStart(10)}  least visible (over --max-splats ${o.maxSplats})`);
console.log(`output  ${output}  (${mb(gz.length)}, ${stats.output.toLocaleString()} splats, ${(gz.length / stats.output).toFixed(1)} B/splat)`);

if (writeSplat) {
  const splatPath = output.replace(/\.csplat$/, '') + '.splat';
  writeFileSync(splatPath, new Uint8Array(decodeCsplat(bytes.buffer)));
  console.log(`also    ${splatPath}  (${mb(stats.output * 32)})`);
}
console.log(`done in ${((performance.now() - t0) / 1000).toFixed(1)}s`);
