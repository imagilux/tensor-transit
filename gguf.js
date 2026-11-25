// Read a GGUF model's shape in the browser. Only the header is read (a few MB, even for a 17 GB file), and it is
// described with the same rules as tools/model_shape.py, so a model added here matches one added from the
// command line. No DOM: runs in Node too (tools check it against model_shape.py).

const GGML = {
  0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K',
  12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S',
  20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64',
  29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4',
};
const KV_BYTES = { f16: 2.0, bf16: 2.0, q8_0: 34 / 32, q4_0: 18 / 32, fp8: 1.0 };
// [values per block, bytes per block] of each ggml type: the size a tensor's shape implies, used for the last
// tensor when the file size cannot be trusted (a truncated file, or a size reported modulo 2^32).
const BLOCK = {
  0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20], 6: [32, 22], 7: [32, 24], 8: [32, 34], 9: [32, 36], 10: [256, 84],
  11: [256, 110], 12: [256, 144], 13: [256, 176], 14: [256, 210], 15: [256, 292], 16: [256, 66], 17: [256, 74],
  18: [256, 98], 19: [256, 50], 20: [32, 18], 21: [256, 110], 22: [256, 82], 23: [256, 136], 24: [1, 1], 25: [1, 2],
  26: [1, 4], 27: [1, 8], 28: [1, 8], 29: [256, 56], 30: [1, 2], 34: [256, 54], 35: [256, 66], 39: [32, 17],
};
const shapeBytes = (t) => { const b = BLOCK[t.type]; return b ? (t.dims.reduce((x, d) => x * d, 1) / b[0]) * b[1] : 0; };
const SCALAR_SIZE = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
const td = new TextDecoder('utf-8');

// Parse the header held in `buf`; throws RangeError when the header runs past the end of `buf`.
function parseHeader(buf, fileSize) {
  const v = new DataView(buf);
  let p = 0;
  const need = (n) => { if (p + n > buf.byteLength) throw new RangeError('the header is longer than the part read'); };
  const u32 = () => { need(4); const x = v.getUint32(p, true); p += 4; return x; };
  const u64 = () => { need(8); const x = Number(v.getBigUint64(p, true)); p += 8; return x; };
  const str = () => { const n = u64(); need(n); const s = td.decode(new Uint8Array(buf, p, n)); p += n; return s; };
  const scalar = (t) => {
    need(SCALAR_SIZE[t] || 0);
    let x;
    switch (t) {
      case 0: x = v.getUint8(p); break;
      case 1: x = v.getInt8(p); break;
      case 2: x = v.getUint16(p, true); break;
      case 3: x = v.getInt16(p, true); break;
      case 4: x = v.getUint32(p, true); break;
      case 5: x = v.getInt32(p, true); break;
      case 6: x = v.getFloat32(p, true); break;
      case 7: x = v.getUint8(p) !== 0; break;
      case 10: x = Number(v.getBigUint64(p, true)); break;
      case 11: x = Number(v.getBigInt64(p, true)); break;
      case 12: x = v.getFloat64(p, true); break;
      default: throw new Error(`unknown GGUF value type ${t}`);
    }
    p += SCALAR_SIZE[t];
    return x;
  };
  const value = (t) => {
    if (t === 8) return str();
    if (t !== 9) return scalar(t);
    const et = u32(), n = u64();
    if (n > 4096) { // the tokenizer's arrays: skipped, only their length is kept
      if (et === 8) for (let i = 0; i < n; i++) { const len = u64(); need(len); p += len; }
      else if (SCALAR_SIZE[et]) { need(n * SCALAR_SIZE[et]); p += n * SCALAR_SIZE[et]; }
      else throw new Error('nested GGUF arrays are not supported');
      return { length: n };
    }
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = value(et);
    return out;
  };
  need(4);
  if (td.decode(new Uint8Array(buf, 0, 4)) !== 'GGUF') throw new Error('not a GGUF file (no GGUF magic at the start)');
  p = 4;
  u32(); // version
  const nTensors = u64(), nKv = u64();
  const kv = {};
  for (let i = 0; i < nKv; i++) { const k = str(); kv[k] = value(u32()); }
  const infos = [];
  for (let i = 0; i < nTensors; i++) {
    const name = str();
    const nd = u32();
    const dims = [];
    for (let d = 0; d < nd; d++) dims.push(u64());
    const type = u32();
    infos.push({ name, type, off: u64(), dims });
  }
  const align = kv['general.alignment'] || 32;
  const data = Math.ceil(p / align) * align;
  infos.sort((a, b) => a.off - b.off);
  const tensors = infos.map((t, i) => {
    let bytes = (i + 1 < infos.length ? infos[i + 1].off : fileSize - data) - t.off;
    if (i + 1 === infos.length && (bytes <= 0 || bytes > shapeBytes(t) + 4096)) bytes = shapeBytes(t);
    return { name: t.name, type: GGML[t.type] || String(t.type), dims: t.dims, bytes };
  });
  return { kv, tensors };
}

// Read just enough of the file for its header: 16 MB first, more if the tokenizer makes it longer.
export async function readGgufHeader(blob) {
  for (let size = 16 * 2 ** 20; ; size *= 4) {
    const buf = await blob.slice(0, Math.min(blob.size, size)).arrayBuffer();
    try { return parseHeader(buf, blob.size); } catch (err) {
      if (!(err instanceof RangeError) || size >= blob.size || size >= 2 ** 30) throw err;
    }
  }
}

function bucket(groups, key, t) {
  const g = groups[key] || (groups[key] = { bytes: 0, types: new Map(), tensors: 0 });
  g.bytes += t.bytes;
  g.types.set(t.type, (g.types.get(t.type) || 0) + t.bytes);
  g.tensors += 1;
}
function finish(g) {
  let quant = null, best = -1;
  for (const [type, b] of g.types) if (b > best) { best = b; quant = type; }
  return { bytes: g.bytes, quant, tensors: g.tensors };
}
const finishAll = (groups) => Object.fromEntries(Object.entries(groups).map(([k, g]) => [k, finish(g)]));

export function slug(text) {
  return String(text).toLowerCase().replace(/\.gguf$/, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'model';
}

// The model description (tensor-transit/model/1) for a GGUF file: `blob` is a File or Blob, `fileName` its name.
export async function modelFromGguf(blob, fileName = blob.name || 'model.gguf') {
  const { kv, tensors } = await readGgufHeader(blob);
  const arch = kv['general.architecture'];
  if (!arch) throw new Error('the header has no general.architecture');
  const a = (k, d = null) => (kv[`${arch}.${k}`] !== undefined ? kv[`${arch}.${k}`] : d);
  const nLayer = a('block_count');
  if (!nLayer) throw new Error(`no ${arch}.block_count in the header`);
  const swa = a('attention.sliding_window_pattern');
  const loop = a('loop.count') ? { start: a('loop.start'), end: a('loop.end'), count: a('loop.count') } : null;
  const per = Array.from({ length: nLayer }, () => ({}));
  const glob = {};
  const order = [];
  for (const t of tensors) {
    const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
    if (!m) {
      const key = t.name === 'token_embd.weight' ? 'embed' : t.name === 'output.weight' ? 'head' : 'other';
      bucket(glob, key, t);
      order.push(key);
      continue;
    }
    const i = +m[1], rest = m[2];
    if (i >= nLayer) continue;
    if (rest.includes('_exps')) { bucket(per[i], 'experts', t); order.push(`L${i}.exp`); }
    else if (rest.startsWith('ffn_gate_inp') || rest.startsWith('exp_probs')) { bucket(per[i], 'router', t); order.push(`L${i}.attn`); }
    else if (/^ffn_(gate|up|down)/.test(rest)) { bucket(per[i], 'ffn', t); order.push(`L${i}.ffn`); }
    else if (rest.startsWith('attn') && !rest.includes('norm')) { bucket(per[i], 'attn', t); order.push(`L${i}.attn`); }
    else { bucket(per[i], 'norm', t); order.push(`L${i}.attn`); }
  }
  const headCount = a('attention.head_count');
  const kvHeads = a('attention.head_count_kv');
  const at = (x, i) => (Array.isArray(x) ? x[i] : x);
  const layers = per.map((groups, i) => {
    const hd = a('attention.key_length', Math.floor(a('embedding_length') / at(headCount, i)));
    const isSwa = swa && (Array.isArray(swa) ? swa[i % swa.length] : (i + 1) % swa);
    return { i, attn: isSwa ? 'swa' : 'full', kv_heads: at(kvHeads, i), head_dim: hd, groups: finishAll(groups) };
  });
  const experts = a('expert_count') ? { count: a('expert_count'), used: a('expert_used_count'), ffn: a('expert_feed_forward_length'), shared: a('expert_shared_count', 0) } : null;
  const ffn = a('feed_forward_length');
  const tokens = kv['tokenizer.ggml.tokens'];
  const out = {
    schema: 'tensor-transit/model/1', id: slug(fileName), name: kv['general.name'] || fileName.replace(/\.gguf$/i, ''),
    note: `Read in the browser from the header of ${fileName} (${arch})`, location: '',
    format: 'gguf', arch, file: { name: fileName, bytes: blob.size },
    dims: {
      layers: nLayer, hidden: a('embedding_length'), vocab: a('vocab_size') || (tokens ? tokens.length : null),
      heads: at(headCount, 0), context: a('context_length'), sliding_window: a('attention.sliding_window'),
      ffn: Array.isArray(ffn) ? Math.max(...ffn) : ffn,
    },
    kind: experts ? 'moe' : 'dense', experts, loop, globals: finishAll(glob), layers, tied_embeddings: !('head' in glob),
  };
  const first = [];
  for (const key of order) {
    const pid = key === 'other' ? ('head' in glob ? 'head' : 'embed') : key;
    if (!first.includes(pid)) first.push(pid);
  }
  out.file_order = first;
  return summarize(out);
}

// Totals, the order layers run in (loops repeat), and KV sizes per token: as model_shape.summarize.
export function summarize(m) {
  let weights = 0;
  for (const l of m.layers) for (const g of Object.values(l.groups)) weights += g.bytes;
  for (const g of Object.values(m.globals)) weights += g.bytes;
  m.totals = { weights_bytes: weights };
  let passes = Array.from({ length: m.dims.layers }, (_, i) => i);
  if (m.loop) {
    const { start, end, count } = m.loop;
    passes = [...passes.slice(0, start), ...Array.from({ length: count }, () => passes.slice(start, end)).flat(), ...passes.slice(end)];
  }
  m.passes = passes;
  for (const kind of ['swa', 'full']) {
    const ls = m.layers.filter((l) => l.attn === kind);
    if (ls.length) (m.kv || (m.kv = {}))[kind] = { values_per_token: 2 * ls[0].kv_heads * ls[0].head_dim, passes: passes.filter((p) => m.layers[p].attn === kind).length };
  }
  m.kv_bytes_per_value = KV_BYTES;
  return m;
}

// Is this object a model description the page can show?
export function checkModel(m) {
  if (!m || m.schema !== 'tensor-transit/model/1') return 'not a tensor-transit/model/1 file';
  if (!m.id || !Array.isArray(m.layers) || !m.layers.length || !m.dims || !Array.isArray(m.passes) || !m.totals) return 'the model description is incomplete (id, dims, layers, passes, totals)';
  return null;
}
