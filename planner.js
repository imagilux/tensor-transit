// Placement planner: where each part of a model lives (the first GPU's VRAM, another GPU's, or RAM), whether
// that fits, how fast decoding should be, the llama.cpp / vLLM flags for it, and the scenarios the map plays: one
// decode token, or the whole story (load from disk or page cache, read a prompt, write an answer).
// A place is the id of a memory on the map: `vram` (the first GPU), `vram1`, `vram2`... (the cards after it) or `ram`.
// No DOM here: tools/build_scenarios.mjs runs this file in Node to build the bundled scenarios.

import { figures } from './machine.js';

const GiB = 2 ** 30, MiB = 2 ** 20;
export const KV_BPV = { f16: 2, bf16: 2, q8_0: 34 / 32, q4_0: 18 / 32, fp8: 1 };

// Calibration. Every number says where it comes from.
export const CAL = {
  'inkling-2-mini-iq4nl': {
    machine: 'workstation', runtime: 'llama.cpp', ctx: 131072, kv: 'q8_0',
    base_ms: 23.73,          // fitted: attention, output head and launch/sync time per token at short context
    cpu_pass_ms: 0.472,      // fitted: fixed cost of each expert pass run on the CPU (dispatch, sync, 2 hops)
    ram_bw: 60e9,            // measured: CPU expert decoding reads RAM at about 60 GB/s
    gpu_bw: 512e9,           // model: matrix-vector kernels at 80 % of 640 GB/s
    ctx_a_ms: 0.886, ctx_b_ms_per_1k: 0.0672, ctx_kv: 'q8_0', // fitted: slowdown with depth, 22K-124K tokens
    ctx_fit: [22000, 124000],
    cbuf_bytes: 1834 * MiB,  // measured: three splits agree (VRAM after load minus weights and KV), 128K ctx, ubatch 512
    os_bytes: 6 * GiB, cpubuf_bytes: 300 * MiB,
    // a second GPU holding experts and the vision encoder: measured 2026-11-26 with the experts of layers 0 and
    // 20-23 on it, against the same day's run with them on the CPU
    gpu2: {
      pass_ms: 0.311,          // fitted: one expert pass's round trip to the other card (two copies through host memory, two syncs)
      bw: 179.2e9,             // model: its kernels read VRAM at 80 % of the card's 224 GB/s, the share used for the first GPU
      batch_bw: 50e9,          // fitted: prompts are read as fast as with op-offload copies from RAM, so a batch pass there costs what that copy cost
      cbuf_bytes: 267 * MiB,   // measured: its memory after load minus the experts on it (runtime and compute buffers)
      vision_bytes: 110 * MiB, // measured: what the vision encoder takes there beside its weights
    },
    // loading (llama-server maps the GGUF with MAP_POPULATE: the whole file is read before any upload)
    load: {
      disk_bw: 8.5e9,        // measured 2026-11-27: the whole 16.4 GiB file mapped with MAP_POPULATE from the models drive in 2.07 s (2.0e9 on the drive it loaded from before)
      warm_s: 3.34,          // measured: llama-server "model loaded" 3.34 s after start with a warm page cache
      header_s: 0.15,        // estimate: GGUF header and tensor table
      alloc_s: { kv_full: 0.05, kv_swa: 0.02, cbuf: 0.18, vision: 0.04, cpubuf: 0.06 }, // estimates
      ref_cpu_experts: [0, 20, 21, 22, 23], // the split the warm start was measured with; sets the upload rate
    },
    // prompt reading (prefill) in 512-token batches: ms per token = a + b x depth, fitted on the reference split (experts of layers 0 and 20-23 on the CPU)
    prefill: {
      a_ms: 1.4721, b_ms: 6.4233e-5, ubatch: 512,
      stream_bw: 50e9,       // assumed: llama.cpp copies RAM-held weights to the GPU per batch (op offload) at ~80 % of PCIe 5.0
      attn_share: 0.3,       // assumed: share of a pass's batch time spent in attention at zero depth
    },
    measured: [
      { cpu: [0, 1, 2, 3, 20, 21, 22, 23], tps: 26.9, vram: 14109 },
      { cpu: [0, 1, 20, 21, 22, 23], tps: 28.3, vram: 15205 },
      { cpu: [0, 20, 21, 22, 23], tps: 29.3, vram: 15752 },
      // the two-GPU layout: those experts and the vision encoder on the second GPU. `ref_tps` is the CPU split on
      // the same day and harness (29.3 two days earlier), `prompt` the prompt-reading speed on a 22K prompt
      { cpu: [], gpu2: [0, 20, 21, 22, 23], vision: 'vram1', tps: 34.1, vram: 15723, vram1: 5385, day: '2026-11-26', ref_tps: 29.9, prompt: 484 },
    ],
    sources: [
      'measured 2026-11-24 on build b12720 + #32883: 26.9 / 28.3 / 29.3 tok/s with experts of layers 0-3+20-23 / 0-1+20-23 / 0+20-23 on the CPU',
      'measured: 25.2 / 26.5 / 27.2 tok/s at 22K, 23.6 / 24.7 at 67.6K, 23.0 at 124K tokens of context',
      'fit: 23.73 ms + 0.472 ms per CPU expert pass + bytes at 60 GB/s (RAM) or 512 GB/s (VRAM); within 0.13 ms of the three splits',
      'measured: VRAM after load minus weights and KV is 1,834 MiB in all three splits (compute buffers + ROCm runtime)',
      'measured 2026-11-26 with the experts of layers 0 and 20-23 and the vision encoder on the second GPU: 34.1 tok/s at short context, 31.2 at 22K, 25.5 at 124K; the same day with those experts on the CPU: 29.9, 27.8 and 22.9 (4.2 ms less per token at every depth)',
      'fit: an expert pass on the second GPU costs 0.311 ms (the round trip between the cards) plus its bytes at 179 GB/s (80 % of that card\'s memory bandwidth). On the 2026-11-24 calibration this gives 33.3 tok/s at short context and 25.5 at 124K: the gain is the measured one, the short-context figure sits 2 % under 34.1 because the CPU split itself ran 2 % faster that day',
      'measured: the second GPU holds 4,945 MiB after load with those experts (4,678 MiB) on it, and 5,385 MiB with the vision encoder too; the first GPU 15,723 MiB',
    ],
    lifecycle_sources: [
      'measured 2026-11-27: the models drive, on the CPU\'s own PCIe 5.0 lanes, reads the whole 16.4 GiB file in 2.07 s when it is mapped the way llama-server maps it (8.5 GB/s; 2.0 GB/s on the chipset drive it loaded from before)',
      'measured: llama-server "model loaded" 3.34 s after start with a warm page cache and the experts of layers 0 and 20-23 on the CPU',
      'model: upload rate set so that this warm start matches 3.34 s; header parse and reservation times are estimates',
      'measured 2026-11-27 with those experts and the vision encoder on the second GPU: "model loaded" 4.52 s after a warm start, which the same upload rate gives without any fitting (4.52 s), and 7.40 s after a cold one while two other services were starting (6.63 s modelled). The load itself took 2.16 s longer cold than warm; the model reads the two files in 2.11 s',
      'measured 2026-11-26: prompts are read at the same speed with those experts on the second GPU as on the CPU (484 against 484 tok/s on a 22K prompt, 184 against 183 on 124K), so a batch pass on the second GPU is given the cost of the copy it replaces',
      'fit: prompt reading costs 1.472 ms per token + 0.0642 µs per token of depth (measured 459 tok/s on a 22K prompt and 183 tok/s on 124K; predicts 274 on 67.6K, 271 measured)',
      'assumed: experts kept in RAM are copied to the GPU once per 512-token batch at 50 GB/s (llama.cpp op offload); three splits read prompts at 453-459 tok/s, so these copies cost little',
      'model: per-pass split of batch time (30 % attention, 70 % experts, depth cost in the full-attention passes) is an assumption; batch totals follow the fit',
    ],
  },
  'gemma-4-12b-w4a16': {
    machine: 'workstation', runtime: 'vLLM', ctx: 262144, kv: 'fp8',
    token_ms: 1000 / 55,     // measured: 47-62 tok/s decode; 55 used
    gpu_bw: 512e9, pcie_bw: 50e9, // model; PCIe streaming for --cpu-offload-gb is an assumption (80 % of 63 GB/s)
    util: 0.92, act_bytes: 1 * GiB, os_bytes: 6 * GiB, cpubuf_bytes: 300 * MiB,
    sources: [
      'measured: 47-62 tok/s decode with everything in VRAM (55 tok/s used)',
      'model: weights read at 512 GB/s; RAM-held weights streamed over PCIe at 50 GB/s each token (vLLM --cpu-offload-gb), not measured',
      'assumed: about 1 GiB of activations and CUDA graphs inside the 92 % memory budget',
    ],
  },
};

// The machine the calibration was measured on, in the figures machine.js derives (tools/check_machine.mjs checks
// that the bundled description still gives these).
export const REF = { machine: 'workstation', name: 'Workstation', ram_gbps: 60, gddr_gbps: 640, pcie_gbps: 63, fp32_tflops: 48.7, disk_gbps: 8.5, gddr2_gbps: 224, pcie2_gbps: 7.88 };

// The machine plans are made for. The bundled scenarios, the readout and the map all go through calFor, so
// switching machines here switches every estimate.
let MACHINE = null;
const derivedCal = new Map();
export function useMachine(machine) { MACHINE = machine; derivedCal.clear(); }
export function currentMachine() { return MACHINE; }

function baseCal(model) {
  return CAL[model.id] || {
    machine: REF.machine, runtime: model.format === 'gguf' ? 'llama.cpp' : 'vLLM', ctx: Math.min(model.dims.context || 32768, 131072), kv: model.format === 'gguf' ? 'q8_0' : 'fp8',
    gpu_bw: 512e9, ram_bw: 60e9, pcie_bw: 50e9, cpu_pass_ms: 0.5, util: 0.92, act_bytes: 1 * GiB, cbuf_bytes: 1.5 * GiB,
    gpu2: { pass_ms: 0.311, bw: 179.2e9, batch_bw: 50e9, cbuf_bytes: 267 * MiB, vision_bytes: 110 * MiB },
    os_bytes: 6 * GiB, cpubuf_bytes: 300 * MiB, uncalibrated: true, sources: ['not calibrated: bandwidth model only'],
  };
}

// The GPUs after the first one that a plan may put parts on: the machine has them, and the runtime places tensors
// by device (llama.cpp's --override-tensor; vLLM runs one card). One entry per card, in the machine's order:
//   place     its memory on the map (`vram1`, `vram2`...), which is also what a plan calls it
//   unit      the processor its steps run on (`gpu1`...), `pre` and `cbuf` its region ids (`v1:<part>`, `cbuf1`)
//   pass_ms   the round trip between the first card and this one (two copies through host memory, two syncs)
//   bw, batch_bw   what its kernels read its memory at, per token and per prompt batch
//   bus       the narrowest link between the two cards, at the 80 % used for copies, in bytes per second
//   cap, cbuf_bytes, vision_bytes   its memory, and what its runtime and a vision encoder take there
//   name, tag, label   what scenario steps and the readout call it
// The figures are the ones fitted on the bundled machine's second card (`cal.gpu2`); on any other card the memory
// reads are scaled by that card's own memory bandwidth and the round trip is kept. Only a layout with one other
// card was ever measured: every other card is the same rule applied to it. Without a machine set, the
// calibration's own machine is assumed. `cards.by[place]` finds a card by its place.
const FAR = /^vram\d+$/;
const NO_MACHINE = {};
const cardCache = new WeakMap();
function farCards(cal, machine = MACHINE) {
  const key = machine || NO_MACHINE;
  let per = cardCache.get(cal);
  if (!per) cardCache.set(cal, (per = new WeakMap()));
  if (!per.has(key)) per.set(key, buildCards(cal, machine));
  return per.get(key);
}
function buildCards(cal, machine) {
  let cards = [];
  if (cal.runtime === 'llama.cpp' && cal.gpu2) {
    const ref = cal.gpu2_ref || cal.gpu2;
    const card = (k, unit, place, fit, cap, busGbps, two) => ({
      k, unit, place, pre: `v${k}:`, cbuf: `cbuf${k}`, ...fit, cap, bus: busGbps * 0.8e9,
      name: two ? 'the second GPU' : `GPU ${k + 1}`, tag: two ? 'second GPU' : `GPU ${k + 1}`, label: `VRAM ${k + 1}`,
    });
    if (!machine) cards = [card(1, 'gpu1', 'vram1', cal.gpu2, 0, REF.pcie2_gbps, true)];
    else {
      const nodes = machine.nodes || {}, links = machine.links || [];
      const units = machine.gpus && machine.gpus.length ? machine.gpus : Object.keys(nodes).filter((id) => /^gpu\d*$/.test(id)).sort((a, b) => (+a.slice(3) || 0) - (+b.slice(3) || 0));
      const L = Object.fromEntries(links.map((l) => [l.id, l]));
      cards = units.map((unit, k) => {
        const place = (nodes[unit] && nodes[unit].memory) || (k ? `vram${k}` : 'vram');
        if (!k || !nodes[place]) return null;
        // its memory bandwidth against the card the fit was made on
        const mem = links.find((l) => l.kind === 'gddr' && (l.gpu === unit || l.b === place));
        const r = mem && REF.gddr2_gbps ? mem.gbps / REF.gddr2_gbps : 1;
        const hops = ((machine.routes || {})[`gpu>${unit}`] || []).map((h) => L[h]).filter(Boolean).map((l) => l.gbps);
        const own = L[`pcie-gpu${k}`];
        return card(k, unit, place, { ...ref, bw: ref.bw * r, batch_bw: ref.batch_bw * r }, nodes[place].visible_bytes,
          hops.length ? Math.min(...hops) : own ? own.gbps : REF.pcie2_gbps, units.length === 2);
      }).filter(Boolean);
    }
  }
  cards.by = Object.fromEntries(cards.map((c) => [c.place, c]));
  return cards;
}
// What scenario steps call the first card once another one is in play.
const homeName = (machine) => (machine && (machine.gpus || []).length > 2 ? 'GPU 1' : 'the first GPU');
export function hasGpu2(model, machine = MACHINE) { return farCards(calFor(model), machine).length > 0; }
// The other cards a plan for this model may use on this machine (see farCards), for the planner's page.
export function otherCards(model, machine = MACHINE) { return farCards(calFor(model), machine); }
// What may go to another card: whatever llama.cpp sends to a device by tensor name (--override-tensor): expert or MLP
// layers, attention weights and the output head, plus a vision encoder kept in its own file (--mmproj-device). The KV
// cache stays on the first GPU whatever moves, so a layer whose attention weights sit on another card still attends
// on the first. A tied embedding table stays put: it is the lookup table too.
export function canGpu2(model, p) {
  if (p.fixed) return false;
  if (p.kind === 'vision') return !!(model.vision && model.vision.separate_file);
  if (p.kind === 'head') return p.id === 'head';
  return p.kind === 'exp' || p.kind === 'ffn' || p.kind === 'attn';
}
// One round trip of `n` token states between the first card and card `c`, in seconds: the fixed cost fitted on
// decode (two copies through host memory, two syncs) plus the states over the narrowest link between them, both ways.
const tripS = (c, n, hidden) => c.pass_ms / 1000 + (2 * n * hidden) / c.bus;
// Where a plan puts a part on the machine in use: `vram1`, `vram2`... mean the cards after the first, and fall back
// to the first on a machine without that card (a plan made on another machine).
const placeOf = (plan, id, C) => { const w = plan.place[id]; return FAR.test(w) && !C.by[w] ? 'vram' : w; };
// The names llama.cpp gives the cards (llama-server --list-devices prints them): a machine may state them
// (`gpus[].device`), else they follow the vendor in the card's name. At least two are named.
function deviceNames(machine) {
  const gs = (machine && machine.desc && machine.desc.gpus) || [];
  return Array.from({ length: Math.max(2, gs.length) }, (_, k) => {
    const g = gs[k] || gs[0] || {};
    if (g.device) return g.device;
    const t = g.label || '';
    return `${/radeon|\brx\b|\bamd\b/i.test(t) ? 'ROCm' : /geforce|\brtx\b|\bgtx\b|nvidia|quadro/i.test(t) ? 'CUDA' : /\barc\b|intel/i.test(t) ? 'SYCL' : 'GPU'}${k}`;
  });
}

// The calibration for the machine in use: as measured on its own machine, else derived from it.
export function calFor(model) {
  const cal = baseCal(model);
  if (!MACHINE || MACHINE.id === cal.machine) return cal;
  const key = `${model.id}@${MACHINE.id}`;
  if (!derivedCal.has(key)) derivedCal.set(key, deriveCal(cal, model, MACHINE));
  return derivedCal.get(key);
}

// Another machine: what reads memory scales with that memory's bandwidth (RAM for CPU passes, VRAM for GPU reads
// and the KV cache), what crosses PCIe with the GPU's host link, prompt reading (compute-bound) with FP32
// throughput when both machines state it, and the cold read with the models drive. Fixed costs (kernel launches,
// syncs, CPU dispatch) are kept: they depend on the runtime more than on the hardware. Uploads at load are kept
// too (the measured 4-5 GB/s is the runtime's pace on a 63 GB/s link), capped by a slower link.
function deriveCal(cal, model, machine) {
  const F = figures(machine);
  const r = {
    ram: F.ram_gbps / REF.ram_gbps, gpu: F.gddr_gbps / REF.gddr_gbps, bus: F.pcie_gbps / REF.pcie_gbps,
    flops: F.fp32_tflops && REF.fp32_tflops ? F.fp32_tflops / REF.fp32_tflops : null,
  };
  const out = { ...cal, measured: [], derived: { from: REF.name, machine: machine.name, ...r, disk_gbps: F.disk_gbps, disk_conf: F.disk_conf, ram_conf: F.ram_conf } };
  out.gpu_bw = cal.gpu_bw * r.gpu;
  out.ram_bw = cal.ram_bw * r.ram;
  if (cal.pcie_bw) out.pcie_bw = cal.pcie_bw * r.bus;
  // a second GPU there: reads scale with its own memory bandwidth, the round trip between the cards is kept.
  // `gpu2_ref` keeps the fit as it was made, which farCards scales for each card of this machine
  if (cal.gpu2) out.gpu2_ref = cal.gpu2;
  if (cal.gpu2 && F.gddr2_gbps && REF.gddr2_gbps) {
    const r2 = F.gddr2_gbps / REF.gddr2_gbps;
    out.gpu2 = { ...cal.gpu2, bw: cal.gpu2.bw * r2, batch_bw: cal.gpu2.batch_bw * r2 };
    out.derived.gpu2 = r2;
  }
  // weights the GPU reads every token whatever the split: attention (norms, router) and the output head
  const parts = partsOf(model);
  const always = parts.filter((p) => p.kind === 'attn' || p.kind === 'head').reduce((a, p) => a + p.bytes * Math.max(1, p.passes), 0);
  const perToken = parts.filter((p) => p.kind !== 'vision').reduce((a, p) => a + (p.perToken || p.bytes) * Math.max(1, p.passes), 0);
  if (cal.base_ms != null) { const bw = (always / cal.gpu_bw) * 1000; out.base_ms = cal.base_ms - bw + bw / r.gpu; }
  if (cal.token_ms != null) { const bw = (perToken / cal.gpu_bw) * 1000; out.token_ms = cal.token_ms - bw + bw / r.gpu; }
  if (cal.ctx_a_ms != null) { out.ctx_a_ms = cal.ctx_a_ms / r.gpu; out.ctx_b_ms_per_1k = cal.ctx_b_ms_per_1k / r.gpu; }
  if (cal.prefill) {
    // the fitted per-token batch time holds the measured split's op-offload copies: those scale with the bus,
    // the rest with compute
    const P = cal.prefill, f = r.flops || 1;
    const ref = parts.filter((p) => p.kind === 'exp' && cal.load.ref_cpu_experts.includes(p.layer)).reduce((a, p) => a + p.bytes * p.passes, 0);
    const copy = ((ref / P.stream_bw) * 1000) / P.ubatch;
    out.prefill = { ...P, a_ms: (P.a_ms - copy) / f + copy / r.bus, b_ms: P.b_ms / f, stream_bw: P.stream_bw * r.bus };
  }
  if (cal.load) out.load = { ...cal.load, disk_bw: (F.disk_gbps || REF.disk_gbps) * 1e9, upload_cap: F.pcie_gbps * 0.8e9 };
  const x = (v) => `×${v.toFixed(2)}`;
  const note = `derived for ${machine.name} from ${REF.name}'s measurements, not measured there: RAM reads ${x(r.ram)}${F.ram_conf === 'assumed' ? ' (70 % of its DDR figure, assumed)' : ''}, ` +
    `VRAM reads ${x(r.gpu)}, PCIe ${x(r.bus)}, ${r.flops ? `prompt compute ${x(r.flops)}` : 'prompt compute not scaled (no FP32 figure)'}` +
    `${cal.load ? `, cold read ${(out.load.disk_bw / 1e9).toFixed(1)} GB/s${F.disk_conf === 'assumed' ? ' (half the drive link, assumed)' : ''}` : ''}; launch, sync and dispatch costs kept`;
  out.sources = [note, ...cal.sources.map((t) => `on ${REF.name}: ${t}`)];
  if (cal.lifecycle_sources) out.lifecycle_sources = cal.lifecycle_sources.map((t) => `on ${REF.name}: ${t}`);
  return out;
}

// The movable parts of a model, in layer order.
export function partsOf(model) {
  const parts = [];
  const passCount = {};
  for (const p of model.passes) passCount[p] = (passCount[p] || 0) + 1;
  const moe = model.kind === 'moe';
  for (const l of model.layers) {
    const g = l.groups;
    const attn = (g.attn || { bytes: 0 }).bytes + (g.norm || { bytes: 0 }).bytes + (g.router || { bytes: 0 }).bytes;
    parts.push({ id: `L${l.i}.attn`, layer: l.i, kind: 'attn', bytes: attn, passes: passCount[l.i] || 1, full: l.attn === 'full',
      quant: (g.attn || {}).quant, label: `Layer ${l.i} attention` });
    if (moe) parts.push({ id: `L${l.i}.exp`, layer: l.i, kind: 'exp', bytes: g.experts.bytes, passes: passCount[l.i] || 1,
      perToken: g.experts.bytes * model.experts.used / model.experts.count, quant: g.experts.quant, label: `Layer ${l.i} experts` });
    else parts.push({ id: `L${l.i}.ffn`, layer: l.i, kind: 'ffn', bytes: (g.ffn || { bytes: 0 }).bytes, passes: passCount[l.i] || 1,
      quant: (g.ffn || {}).quant, label: `Layer ${l.i} MLP` });
  }
  const glob = model.globals;
  if (model.tied_embeddings) {
    parts.push({ id: 'embed', kind: 'head', bytes: glob.embed.bytes, passes: 1, quant: glob.embed.quant, label: 'Embeddings = output head (tied)' });
  } else {
    parts.push({ id: 'embed', kind: 'embed', bytes: glob.embed.bytes, passes: 1, quant: glob.embed.quant, label: 'Token embeddings', fixed: baseCal(model).runtime === 'llama.cpp' ? 'ram' : null });
    parts.push({ id: 'head', kind: 'head', bytes: glob.head.bytes + ((glob.other || {}).bytes || 0), passes: 1, quant: glob.head.quant, label: 'Output head' });
  }
  if (model.vision) parts.push({ id: 'vision', kind: 'vision', bytes: model.vision.bytes, passes: 0, label: model.vision.separate_file ? 'Vision projector (mmproj)' : 'Vision tower' });
  return parts;
}

// Start from what a scenario actually loaded, else everything in VRAM.
export function defaultPlan(model, P) {
  const cal = calFor(model);
  const place = {};
  const cards = farCards(cal);
  // the other card that holds a part in this scenario, if one does
  const farOf = (id) => { const c = cards.find((x) => P.regions.has(x.pre + id)); return c ? c.place : null; };
  for (const p of partsOf(model)) {
    let where = p.fixed || 'vram';
    if (P && P.scn.model === model.id) {
      const suffix = p.id === 'vision' ? null : p.id;
      if (suffix && P.regions.has('v:' + suffix)) where = 'vram';
      else if (suffix && farOf(suffix)) where = farOf(suffix);
      else if (suffix && P.regions.has('pc:' + suffix)) where = 'ram';
      if (p.id === 'vision') where = farOf('vision') || (P.regions.has('v:vision') ? 'vram' : P.regions.has('pc:vision') || P.regions.has('mmproj') ? 'ram' : 'vram');
      if (p.fixed) where = p.fixed;
    }
    place[p.id] = where;
  }
  return { model: model.id, ctx: cal.ctx, kv: cal.kv, cbuf: cal.cbuf_bytes || 0, place };
}

export function kvBytes(model, ctx, kv, filter = () => true) {
  const bpv = KV_BPV[kv] || 2;
  let full = 0, swa = 0;
  for (const p of model.passes) {
    const l = model.layers[p];
    if (!filter(l)) continue;
    const vals = 2 * l.kv_heads * l.head_dim;
    if (l.attn === 'full') full += ctx * vals * bpv;
    else swa += Math.min(ctx, model.dims.sliding_window || ctx) * vals * bpv;
  }
  return { full, swa, total: full + swa };
}

export function budget(model, plan, machine) {
  const cal = calFor(model);
  const parts = partsOf(model);
  const vramCap = machine.nodes.vram ? machine.nodes.vram.visible_bytes : 0; // a machine without a GPU fits nothing in VRAM
  const ramCap = machine.nodes.ram.visible_bytes;
  // The KV cache stays in VRAM whatever moves: llama.cpp places each layer's cache by --n-gpu-layers (all here),
  // not by --override-tensor, and vLLM's --cpu-offload-gb moves weights only.
  const kvV = kvBytes(model, plan.ctx, plan.kv);
  const add = (list, label, kind, bytes) => { if (bytes > 0) list.push({ label, kind, bytes }); };
  const C = farCards(cal, machine);
  // bytes held in each place, by kind of part
  const held = {};
  for (const p of parts) { const at = placeOf(plan, p.id, C), h = held[at] || (held[at] = {}); h[p.kind] = (h[p.kind] || 0) + p.bytes; }
  const sum = (where, kind) => (held[where] && held[where][kind]) || 0;
  const vram = [], ram = [];
  const vLLM = cal.runtime === 'vLLM';
  // another GPU holds what is placed on it, plus its own runtime and compute buffers once anything is
  const far = {};
  for (const c of C) {
    const items = [];
    add(items, 'Experts', 'weights.experts', sum(c.place, 'exp'));
    add(items, 'MLP', 'weights.ffn', sum(c.place, 'ffn'));
    add(items, 'Attention', 'weights.attn', sum(c.place, 'attn'));
    add(items, 'Output head', 'weights.head', sum(c.place, 'head'));
    const vis = sum(c.place, 'vision');
    add(items, 'Vision encoder and its buffers', 'vision', vis ? vis + c.vision_bytes : 0);
    if (items.length) add(items, 'Compute buffers + runtime', 'compute', c.cbuf_bytes);
    const used = items.reduce((a, x) => a + x.bytes, 0);
    far[c.place] = { cap: c.cap, items, used, free: c.cap - used, label: c.label };
  }
  add(vram, 'Experts', 'weights.experts', sum('vram', 'exp'));
  add(vram, 'MLP', 'weights.ffn', sum('vram', 'ffn'));
  add(vram, 'Attention', 'weights.attn', sum('vram', 'attn'));
  add(vram, model.tied_embeddings ? 'Embeddings / output head' : 'Output head', 'weights.head', sum('vram', 'head') + sum('vram', 'embed'));
  add(vram, 'KV cache', 'kv', kvV.total);
  add(vram, 'Vision', 'vision', sum('vram', 'vision'));
  add(vram, vLLM ? 'Activations and graphs (assumed)' : 'Compute buffers + runtime', 'compute', vLLM ? cal.act_bytes : plan.cbuf);
  add(ram, 'System and apps (estimate)', 'os', cal.os_bytes);
  add(ram, 'Experts', 'weights.experts', sum('ram', 'exp'));
  add(ram, 'MLP', 'weights.ffn', sum('ram', 'ffn'));
  add(ram, 'Attention', 'weights.attn', sum('ram', 'attn'));
  add(ram, 'Embeddings / output head', 'weights.head', sum('ram', 'head') + sum('ram', 'embed'));
  add(ram, 'Vision', 'vision', sum('ram', 'vision'));
  add(ram, 'CPU buffers (estimate)', 'compute', cal.cpubuf_bytes);
  const vCap = vLLM ? vramCap * cal.util : vramCap;
  const vUsed = vram.reduce((a, x) => a + x.bytes, 0);
  const rUsed = ram.reduce((a, x) => a + x.bytes, 0);
  return {
    vram: { cap: vCap, items: vram, used: vUsed, free: vCap - vUsed, label: vLLM ? `VRAM (vLLM uses ${Math.round(cal.util * 100)} %)` : 'VRAM' },
    // every other card by its place (`vram1`, `vram2`...), listed in `far`; `vram1` is null on a machine with one
    // GPU (or a runtime that uses one)
    vram1: null, ...far, far: C.map((c) => c.place),
    ram: { cap: ramCap, items: ram, used: rUsed, free: ramCap - rUsed, label: 'RAM' },
    fits: vUsed <= vCap && rUsed <= ramCap && C.every((c) => far[c.place].used <= c.cap), kv: { vram: kvV },
  };
}

// Extra decode time per token (ms) when `depth` tokens are already in the context.
function ctxCostAt(cal, model, plan, depth) {
  if (cal.ctx_b_ms_per_1k != null) {
    const scale = (KV_BPV[plan.kv] || 1) / (KV_BPV[cal.ctx_kv] || 1);
    return (cal.ctx_a_ms * Math.min(1, depth / 8192) + cal.ctx_b_ms_per_1k * (depth / 1000)) * scale;
  }
  return (kvBytes(model, depth, plan.kv).total / cal.gpu_bw) * 1000;
}
const ctxCost = (cal, model, plan) => ctxCostAt(cal, model, plan, plan.ctx);

// Decode time (ms) of one token with `depth` tokens before it.
export function decodeMsAt(model, plan, depth) {
  return estimate(model, plan).short_ms + ctxCostAt(calFor(model), model, plan, depth);
}

// Prompt reading (prefill): seconds for `prompt` tokens starting at `depth0`, or null without a calibration.
// Each 512-token batch costs the fitted per-token time, with this plan's op-offload copies in place of the
// measured split's.
export function prefillSeconds(model, plan, prompt, depth0 = 0) {
  const cal = calFor(model);
  const F = cal.prefill;
  if (!F) return null;
  const { aC, stream, fars } = prefillParts(model, plan, cal);
  const kvScale = (KV_BPV[plan.kv] || 1) / (KV_BPV[cal.ctx_kv] || 1);
  const hidden = model.dims.hidden * 4;
  let ms = 0;
  for (let s = depth0; s < depth0 + prompt; s += F.ubatch) {
    const n = Math.min(F.ubatch, depth0 + prompt - s);
    let farMs = 0;
    for (const f of fars) farMs += (f.bytes / f.c.batch_bw) * 1000;
    ms += n * aC + (stream / F.stream_bw) * 1000 + farMs + (F.b_ms * kvScale * n * (2 * s + n - 1)) / 2;
    for (const f of fars) if (f.trips) ms += (f.attnBytes / f.c.batch_bw) * 1000 + f.trips * tripS(f.c, n, hidden) * 1000;
  }
  return ms / 1000;
}
function prefillParts(model, plan, cal) {
  const F = cal.prefill;
  const parts = partsOf(model);
  const C = farCards(cal);
  const ref = parts.filter((p) => p.kind === 'exp' && cal.load.ref_cpu_experts.includes(p.layer)).reduce((a, p) => a + p.bytes * p.passes, 0);
  // op offload copies every RAM-held weight a batch uses, once per pass that uses it
  const stream = parts.filter((p) => ['attn', 'exp', 'ffn'].includes(p.kind) && !p.fixed && placeOf(plan, p.id, C) === 'ram').reduce((a, p) => a + p.bytes * p.passes, 0);
  // per card after the first that the plan uses:
  //   bytes      a batch pass there reads the layer's experts (or MLP) from that card's memory and computes them there
  //   attnBytes, trips   attention weights there (modelled, not measured): their bytes at the same batch rate, and two
  //   round trips of the whole batch per pass (out for Q, K and V, back to attend, out again for the output projection)
  const fars = C.map((c) => {
    const on = (kinds) => parts.filter((p) => kinds.includes(p.kind) && placeOf(plan, p.id, C) === c.place);
    const attn = on(['attn']);
    return { c, bytes: on(['exp', 'ffn']).reduce((a, p) => a + p.bytes * p.passes, 0), attnBytes: attn.reduce((a, p) => a + p.bytes * p.passes, 0), trips: 2 * attn.reduce((a, p) => a + p.passes, 0) };
  }).filter((f) => f.bytes || f.trips);
  return { aC: F.a_ms - ((ref / F.stream_bw) * 1000) / F.ubatch, stream, fars };
}

// Decode time per token (ms) at short context and with the context filled.
export function estimate(model, plan) {
  const cal = calFor(model);
  const parts = partsOf(model);
  const notes = [];
  let ms;
  if (cal.runtime === 'llama.cpp') {
    const C = farCards(cal);
    ms = cal.base_ms != null ? cal.base_ms : 15;
    for (const p of parts) {
      const at = placeOf(plan, p.id, C), onRam = at === 'ram', c = C.by[at];
      if (p.kind === 'exp' || p.kind === 'ffn') {
        const b = p.perToken || p.bytes;
        // on the CPU: dispatch, two hops and RAM reads; on another GPU: the round trip between the cards and that
        // card's own memory; on the first GPU: its memory alone
        ms += p.passes * (onRam ? cal.cpu_pass_ms + (b / cal.ram_bw) * 1000 : c ? c.pass_ms + (b / c.bw) * 1000 : (b / cal.gpu_bw) * 1000);
        if (c && !notes.includes('gpu2')) notes.push('gpu2');
      } else if ((p.kind === 'attn' || p.kind === 'head') && onRam && !p.fixed) {
        // attention: Q/K/V and output projections on the CPU, attention over the KV cache stays on the GPU = 2 CPU trips
        const trips = p.kind === 'attn' ? 2 : 1;
        ms += Math.max(1, p.passes) * (trips * cal.cpu_pass_ms + (p.bytes / cal.ram_bw) * 1000 - (p.bytes / cal.gpu_bw) * 1000);
        if (!notes.includes(p.kind)) notes.push(p.kind);
      } else if ((p.kind === 'attn' || p.kind === 'head') && c) {
        // attention: its projections on the other GPU, attention over the KV cache on the first = 2 round trips
        // between the cards; the output head: the state crosses once, and the scores leave from that card
        const trips = p.kind === 'attn' ? 2 : 0.5;
        ms += Math.max(1, p.passes) * (trips * c.pass_ms + (p.bytes / c.bw) * 1000 - (p.bytes / cal.gpu_bw) * 1000);
        if (!notes.includes(p.kind + '2')) notes.push(p.kind + '2');
      }
    }
  } else {
    let all = 0, gpu = 0, ram = 0;
    for (const p of parts) {
      if (p.kind === 'vision') continue;
      const b = (p.perToken || p.bytes) * Math.max(1, p.passes);
      all += b;
      if (plan.place[p.id] === 'ram') ram += b; else gpu += b;
    }
    const base = cal.token_ms != null ? cal.token_ms - (all / cal.gpu_bw) * 1000 : 2;
    ms = base + (gpu / cal.gpu_bw) * 1000 + (ram / cal.pcie_bw) * 1000;
    if (ram > 0) notes.push('offload');
  }
  if (cal.ctx_fit && (plan.ctx > cal.ctx_fit[1] * 1.1 || plan.kv !== cal.ctx_kv)) notes.push('depth');
  const deep = ms + ctxCost(cal, model, plan);
  return { short_ms: ms, deep_ms: deep, short_tps: 1000 / ms, deep_tps: 1000 / deep, calibrated: !cal.uncalibrated, notes, runtime: cal.runtime };
}

// What a part adds to one decode token (ms) in a place, against the first GPU's VRAM: the terms `estimate` adds for
// it there. The planner's page ranks the places a part may go with this.
export function partCost(model, p, at, machine = MACHINE) {
  const cal = calFor(model);
  if (at === 'vram' || p.fixed || p.kind === 'vision' || p.kind === 'embed') return 0;
  const run = p.kind === 'exp' || p.kind === 'ffn';
  const b = run ? p.perToken || p.bytes : p.bytes, n = run ? p.passes : Math.max(1, p.passes);
  if (cal.runtime !== 'llama.cpp') return at === 'ram' ? n * ((b / cal.pcie_bw) * 1000 - (b / cal.gpu_bw) * 1000) : 0;
  if (at === 'ram') return n * ((run ? 1 : p.kind === 'attn' ? 2 : 1) * cal.cpu_pass_ms + (b / cal.ram_bw) * 1000 - (b / cal.gpu_bw) * 1000);
  const c = farCards(cal, machine).by[at];
  return c ? n * ((run ? 1 : p.kind === 'attn' ? 2 : 0.5) * c.pass_ms + (b / c.bw) * 1000 - (b / cal.gpu_bw) * 1000) : 0;
}

// Where "Auto" sends a part that sits on the first GPU: the place that adds the least time per token among those
// with room for it. Another card has room when it keeps `margin` bytes free after taking the part (and its own
// runtime buffers, when the part is the first thing there); RAM has room when the part fits. Equal costs go to the
// first card in the machine's order, and RAM is the last resort when nothing has room. `B` is the plan's budget,
// when the caller already has it.
export function autoPlace(model, plan, p, machine = MACHINE, { budget: B = null, margin = 256 * MiB } = {}) {
  const cal = calFor(model);
  if (p.fixed) return p.fixed;
  const b = B || budget(model, plan, machine);
  let best = null;
  for (const c of canGpu2(model, p) ? farCards(cal, machine) : []) {
    const mem = b[c.place];
    const takes = p.bytes + (mem.used ? 0 : c.cbuf_bytes) + (p.kind === 'vision' ? c.vision_bytes : 0);
    if (mem.free - takes < margin) continue;
    const cost = partCost(model, p, c.place, machine);
    if (!best || cost < best.cost - 1e-9) best = { place: c.place, cost };
  }
  const ram = partCost(model, p, 'ram', machine);
  if (b.ram.free >= p.bytes && (!best || ram < best.cost - 1e-9)) best = { place: 'ram', cost: ram };
  return best ? best.place : 'ram';
}

// Command-line flags for this plan.
export function flags(model, plan) {
  const cal = calFor(model);
  const parts = partsOf(model);
  const C = farCards(cal);
  const layersAt = (kind, where) => parts.filter((p) => p.kind === kind && placeOf(plan, p.id, C) === where && !p.fixed).map((p) => p.layer).sort((a, b) => a - b);
  const onRam = (kind) => layersAt(kind, 'ram');
  if (cal.runtime === 'llama.cpp') {
    const out = ['--ctx-size', String(plan.ctx), '--cache-type-k', plan.kv, '--cache-type-v', plan.kv, '--n-gpu-layers', 'all'];
    // parts on other GPUs: the first card and every card in use named, every layer (and its KV cache) kept on the
    // first one, then the chosen tensors sent to their card
    const devs = deviceNames(MACHINE);
    const used = C.filter((c) => parts.some((p) => placeOf(plan, p.id, C) === c.place));
    if (used.length) out.push('--device', [devs[0], ...used.map((c) => devs[c.k])].join(','), '--tensor-split', ['1', ...used.map(() => '0')].join(','));
    for (const c of used) {
      const dev = devs[c.k];
      const exp2 = layersAt('exp', c.place);
      if (exp2.length) out.push('--override-tensor', `'blk\\.(${exp2.join('|')})\\.ffn_(gate_up|down)_exps=${dev}'`);
      const ffn2 = layersAt('ffn', c.place);
      if (ffn2.length) out.push('--override-tensor', `'blk\\.(${ffn2.join('|')})\\.ffn_(gate|up|down)\\.weight=${dev}'`);
      const attn2 = layersAt('attn', c.place);
      if (attn2.length) out.push('--override-tensor', `'blk\\.(${attn2.join('|')})\\.attn_.*=${dev}'`);
      if (placeOf(plan, 'head', C) === c.place) out.push('--override-tensor', `'output\\.weight=${dev}'`);
    }
    const exp = onRam('exp');
    if (exp.length) out.push('--override-tensor', `'blk\\.(${exp.join('|')})\\.ffn_(gate_up|down)_exps=CPU'`);
    const ffn = onRam('ffn');
    if (ffn.length) out.push('--override-tensor', `'blk\\.(${ffn.join('|')})\\.ffn_(gate|up|down)\\.weight=CPU'`);
    const attn = onRam('attn');
    if (attn.length) out.push('--override-tensor', `'blk\\.(${attn.join('|')})\\.attn_.*=CPU'`);
    if (plan.place.head === 'ram') out.push('--override-tensor', `'output\\.weight=CPU'`);
    if (model.vision && model.vision.separate_file) {
      const v = placeOf(plan, 'vision', C);
      if (v === 'ram') out.push('--no-mmproj-offload');
      else if (C.by[v]) out.push('--mmproj-device', devs[C.by[v].k]);
    }
    return out;
  }
  const off = parts.filter((p) => plan.place[p.id] === 'ram').reduce((a, p) => a + p.bytes, 0);
  const out = ['--max-model-len', String(plan.ctx), '--kv-cache-dtype', plan.kv === 'bf16' ? 'auto' : plan.kv, '--gpu-memory-utilization', String(cal.util)];
  if (off > 0) out.push('--cpu-offload-gb', String(Math.ceil((off / 2 ** 30) * 100) / 100)); // GiB, fractions allowed
  return out;
}

// Auto-fit: choose which expert (or MLP) layers go to RAM so VRAM keeps a margin free while adding the least
// time per token. A 0/1 covering knapsack in MiB steps (exact under the cost model), ties going to the parts that
// are cheapest per byte, then to the lower layers. Layers that run several passes per token (a loop) cost that many
// times more. Attention, head and vision placement are left as the plan has them.
export function autoFit(model, plan, machine, marginBytes = 256 * MiB) {
  const cal = calFor(model);
  const next = { ...plan, place: { ...plan.place } };
  const parts = partsOf(model).filter((p) => (p.kind === 'exp' || p.kind === 'ffn') && !p.fixed);
  for (const p of parts) next.place[p.id] = 'vram';
  // vLLM streams offloaded weights over PCIe every token (and picks the layers itself, first ones first);
  // llama.cpp runs them on the CPU from RAM.
  const cost = (p) => {
    const b = p.perToken || p.bytes;
    if (cal.runtime === 'vLLM') return (p.passes * b / (cal.pcie_bw || 50e9)) * 1000;
    return p.passes * ((cal.cpu_pass_ms || 0.5) + (b / (cal.ram_bw || 60e9)) * 1000 - (b / cal.gpu_bw) * 1000);
  };
  const order = [...parts].sort((a, b) => cost(a) / a.bytes - cost(b) / b.bytes || a.layer - b.layer);
  const free = () => budget(model, next, machine).vram.free;
  if (free() >= marginBytes) return next;
  const C = farCards(cal, machine);
  if (C.length) return autoFitFar(model, next, machine, marginBytes, parts, cost, C, cal);
  const need = Math.ceil((marginBytes - free()) / MiB);
  const w = order.map((p) => Math.floor(p.bytes / MiB));
  const c = order.map(cost);
  if (w.reduce((a, x) => a + x, 0) >= need) {
    const dp = new Float64Array(need + 1).fill(Infinity);
    dp[0] = 0;
    const take = order.map(() => new Uint8Array(need + 1));
    order.forEach((_, i) => {
      for (let b = need; b > 0; b--) {
        const cand = dp[Math.max(0, b - w[i])] + c[i];
        if (cand < dp[b] - 1e-9) { dp[b] = cand; take[i][b] = 1; }
      }
    });
    for (let i = order.length - 1, b = need; i >= 0 && b > 0; i--) {
      if (take[i][b]) { next.place[order[i].id] = 'ram'; b = Math.max(0, b - w[i]); }
    }
  }
  // whatever rounding left (or when even all of them are not enough): cheapest per byte first
  for (const p of order) {
    if (free() >= marginBytes) break;
    next.place[p.id] = 'ram';
  }
  return next;
}

// Auto-fit on a machine with other GPUs: an expert (or MLP) layer stays on the first GPU, goes to another card (a
// round trip between the cards per pass, and that card's own memory) or to RAM (the CPU runs it). An exact search
// over the bytes freed on the first GPU and the bytes taken on the other cards: the least added time per token that
// leaves the margin free on every card. Sizes are rounded against the plan (freed bytes down, bytes taken up), in
// 16 MiB steps (coarser when a model is too large for the search's table).
// With several other cards, the search runs on the kind that costs least per pass: cards that cost the same count
// as one pool, filled the first card first, layer by layer. What the search sends to RAM then moves to the cards
// of another kind while they have room, the largest saving per byte first. That is exact for cards of one kind
// (unless a layer fits no single card), and a good plan rather than the best one when the cards differ.
function autoFitFar(model, next, machine, marginBytes, parts, costRam, C, cal) {
  const costOn = (c) => (p) => { const b = p.perToken || p.bytes; return p.passes * (c.pass_ms + (b / c.bw) * 1000 - (b / cal.gpu_bw) * 1000); };
  // the cards by what a pass costs there: faster memory first (the round trip is the same for all), then their order
  const ranked = [...C].sort((a, b) => a.pass_ms - b.pass_ms || b.bw - a.bw || a.k - b.k);
  const pool = ranked.filter((c) => c.pass_ms === ranked[0].pass_ms && c.bw === ranked[0].bw).sort((a, b) => a.k - b.k);
  const rest = ranked.filter((c) => !pool.includes(c));
  const costG2 = costOn(pool[0]);
  const order = [...parts].sort((a, b) => costG2(a) / a.bytes - costG2(b) / b.bytes || a.layer - b.layer);
  const B0 = budget(model, next, machine);
  const total = parts.reduce((a, p) => a + p.bytes, 0);
  let U = 16 * MiB, need, rooms, room, wf, wg;
  // room on a card: its memory less the margin, its runtime and buffers, and what the plan already put there
  const roomOf = (c, B = B0) => Math.max(0, Math.floor((B[c.place].cap - marginBytes - (B[c.place].used || c.cbuf_bytes)) / U));
  for (;;) {
    need = Math.max(0, Math.ceil((marginBytes - B0.vram.free) / U));
    rooms = pool.map((c) => roomOf(c));
    wf = order.map((p) => Math.floor(p.bytes / U)); wg = order.map((p) => Math.ceil(p.bytes / U));
    // more room than every layer together is never used: the table stays small on large cards
    room = Math.min(rooms.reduce((a, x) => a + x, 0), wg.reduce((a, x) => a + x, 0));
    if (total / U <= 1024 && (need + 1) * (room + 1) * order.length <= 4e7) break;
    U *= 2;
  }
  const cr = order.map(costRam), cg = order.map(costG2);
  const R = room + 1;
  const far = []; // what the search sends to the pool, as indexes into `order`
  // when every layer together frees too little, there is nothing to search: the loop below moves them all
  if (wf.reduce((a, x) => a + x, 0) >= need) {
    // dp[f * R + g]: the least cost of freeing at least f units with at most g units taken on the other cards
    const dp = new Float64Array((need + 1) * R).fill(Infinity);
    for (let g = 0; g < R; g++) dp[g] = 0;
    const take = order.map(() => new Uint8Array((need + 1) * R));
    order.forEach((_, i) => {
      for (let f = need; f > 0; f--) {
        const src = Math.max(0, f - wf[i]) * R;
        for (let g = room; g >= 0; g--) {
          const at = f * R + g;
          const ram = dp[src + g] + cr[i];
          if (ram < dp[at] - 1e-9) { dp[at] = ram; take[i][at] = 1; }
          if (g >= wg[i]) {
            const other = dp[src + g - wg[i]] + cg[i];
            if (other < dp[at] - 1e-9) { dp[at] = other; take[i][at] = 2; }
          }
        }
      }
    });
    if (Number.isFinite(dp[need * R + room])) {
      for (let i = order.length - 1, f = need, g = room; i >= 0 && f > 0; i--) {
        const t = take[i][f * R + g];
        if (!t) continue;
        if (t === 2) far.push(i); else next.place[order[i].id] = 'ram';
        f = Math.max(0, f - wf[i]);
        if (t === 2) g -= wg[i];
      }
    }
  }
  // the pool's layers go to its cards in layer order, the first card that still has room for one taking it
  const left = [...rooms];
  for (const i of far.sort((a, b) => order[a].layer - order[b].layer)) {
    const j = left.findIndex((r) => r >= wg[i]);
    next.place[order[i].id] = j < 0 ? 'ram' : pool[j].place;
    if (j >= 0) left[j] -= wg[i];
  }
  // cards of another kind take what went to RAM, while that saves time and they have room
  for (const c of rest) {
    const cc = costOn(c);
    let r = roomOf(c, budget(model, next, machine));
    const cand = order.map((p, i) => ({ p, i, save: cr[i] - cc(p) })).filter((x) => next.place[x.p.id] === 'ram' && x.save > 0)
      .sort((a, b) => b.save / b.p.bytes - a.save / a.p.bytes || a.p.layer - b.p.layer);
    for (const x of cand) if (wg[x.i] <= r) { next.place[x.p.id] = c.place; r -= wg[x.i]; }
  }
  // when even that is not enough (or nothing fits the search): cheapest per byte first, to the first of the other
  // cards (the cheapest kind first) that keeps its margin, else to RAM
  for (const p of order) {
    if (budget(model, next, machine).vram.free >= marginBytes) break;
    if (next.place[p.id] !== 'vram') continue;
    next.place[p.id] = 'ram';
    for (const c of [...pool, ...rest]) {
      next.place[p.id] = c.place;
      if (budget(model, next, machine)[c.place].free >= marginBytes) break;
      next.place[p.id] = 'ram';
    }
  }
  return next;
}

// ---------------------------------------------------------------- scenarios
// Same cost model as the readout: per-step times are modelled, and the totals follow the decode estimate, the
// prompt-speed fit and the measured load times. Region ids: 'pc:<part>' page cache (RAM), 'v:<part>' VRAM.

const HOP = 40e-6; // one small GPU<->CPU copy plus its synchronisation (model)
const lower = (t) => t.charAt(0).toLowerCase() + t.slice(1);
const fmtB = (b) => (b >= GiB ? `${(b / GiB).toFixed(1)} GiB` : `${Math.round(b / MiB)} MiB`);

class Builder {
  constructor() { this.regions = []; this.events = []; this.phases = []; this.t = 0; }
  region(r) { this.regions.push(r); }
  has(id) { return this.regions.some((r) => r.id === id); }
  ev(d, op, kw = {}) {
    d = Math.max(0, d);
    this.events.push({ t: +this.t.toFixed(7), d: +d.toFixed(7), op, ...kw });
    this.t += d;
  }
  mark(label) { this.events.push({ t: +this.t.toFixed(7), d: 0, op: 'mark', label }); }
  phase(meta, fn) {
    const start = this.t;
    fn();
    this.phases.push({ ...meta, start: +start.toFixed(7), end: +this.t.toFixed(7) });
  }
}

function scenarioContext(model, plan, machine) {
  const cal = calFor(model);
  const parts = partsOf(model);
  const byId = Object.fromEntries(parts.map((p) => [p.id, p]));
  const bpv = KV_BPV[plan.kv] || 1;
  const win = model.dims.sliding_window || Infinity;
  const loop = model.loop;
  let seed = 7;
  const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  const C = farCards(cal, machine);
  const where = (pid) => (byId[pid] && byId[pid].fixed) || placeOf(plan, pid, C) || 'vram';
  return {
    model, plan, machine, cal, parts, byId, llama: cal.runtime === 'llama.cpp', hidden: model.dims.hidden * 4,
    cards: C, where,
    far: (pid) => C.by[where(pid)] || null, // the other card that holds this part, if one does
    home: homeName(machine), homeTag: homeName(machine).replace(/^the /, ''), // what steps call the first card
    kvTok: (l) => 2 * l.kv_heads * l.head_dim * bpv, // one token's key and value in one pass
    kvSeen: (l, depth) => (l.attn === 'full' ? depth : Math.min(depth, win)),
    kvId: (l) => (l.attn === 'full' ? 'kv:full' : 'kv:swa'),
    picks() {
      const n = model.experts.count, k = model.experts.used, s = new Set();
      while (s.size < k) s.add(Math.floor(rand() * n));
      return [...s].sort((a, b) => a - b);
    },
    tag(pn) {
      const i = model.passes[pn];
      const lap = loop && i >= loop.start && i < loop.end ? Math.floor((pn - loop.start) / (loop.end - loop.start)) + 1 : null;
      return `pass ${pn + 1}/${model.passes.length} · layer ${i}${lap ? ` (loop lap ${lap})` : ''}`;
    },
  };
}

const driveName = (machine, id) => { const n = machine.nodes[id]; return n ? `the ${n.short || n.label} drive` : 'disk'; };

function fileOrder(model, parts) {
  if (!model.file_order) return parts;
  const idx = new Map(model.file_order.map((id, i) => [id, i]));
  const at = (p) => (idx.has(p.id) ? idx.get(p.id) : 1e9);
  return [...parts].sort((a, b) => at(a) - at(b));
}

// The drive the model file loads from: the machine's models drive (the one marked `models`, else its first drive);
// without a machine, the drive the model's location names. Drive ids are per machine (a scan names them as the
// kernel does, and the kernel renumbers drives), so the machine decides, not the model.
function modelDisk(model, machine) {
  const named = (model.location || '').split(':')[0];
  return (machine && machine.modelsDrive) || named || 'nvme0';
}

// Memory regions. A load scenario starts with the file on disk (or in page cache) and nothing on the GPU;
// a decode-only scenario starts loaded, with `depth` tokens already written to the KV cache.
function addRegions(B, X, { lifecycle = false, start = 'disk', depth = 0 } = {}) {
  const { model, plan, machine, cal, parts, where, llama } = X;
  const cached = !lifecycle || start !== 'disk';
  B.region({ id: 'os', on: 'ram', bytes: cal.os_bytes, kind: 'os', label: 'System and apps (estimate)', pre: true });
  const igpu = machine.nodes.ram.igpu_bytes;
  if (igpu) B.region({ id: 'igpu', on: 'ram', bytes: igpu, kind: 'reserved', label: 'iGPU carve-out (desktop display)', pre: true });
  if (lifecycle) {
    B.region({ id: 'file', on: modelDisk(model, machine), bytes: model.file.bytes, kind: 'file', label: model.file.name, pre: true });
    if (model.vision && model.vision.separate_file) B.region({ id: 'mmproj-file', on: modelDisk(model, machine), bytes: model.vision.bytes, kind: 'file', label: model.vision.file, pre: true });
  }
  const KIND = { attn: 'weights.attn', exp: 'weights.experts', ffn: 'weights.ffn', head: 'weights.head', embed: 'weights.embed' };
  const order = fileOrder(model, parts).filter((p) => p.kind !== 'vision');
  for (const p of order) {
    // llama.cpp maps the whole file, so in a load every part passes through the page cache
    if (lifecycle || where(p.id) === 'ram') {
      B.region({ id: 'pc:' + p.id, on: 'ram', bytes: p.bytes, kind: 'pagecache', label: lifecycle ? `Page cache: ${lower(p.label)}` : p.label, layer: p.layer, pre: cached });
    }
  }
  for (const p of order) {
    const c = X.far(p.id);
    if (where(p.id) === 'vram') B.region({ id: 'v:' + p.id, on: 'vram', bytes: p.bytes, kind: KIND[p.kind], label: p.label, layer: p.layer, pre: !lifecycle });
    else if (c) B.region({ id: c.pre + p.id, on: c.place, bytes: p.bytes, kind: KIND[p.kind], label: p.label, layer: p.layer, pre: !lifecycle });
  }
  const v = X.byId.vision;
  if (v) {
    const c = X.far('vision');
    if (where('vision') === 'vram') B.region({ id: 'v:vision', on: 'vram', bytes: v.bytes, kind: 'vision', label: v.label, pre: !lifecycle });
    else if (c) B.region({ id: c.pre + 'vision', on: c.place, bytes: v.bytes, kind: 'vision', label: v.label, pre: !lifecycle });
    else B.region({ id: 'pc:vision', on: 'ram', bytes: v.bytes, kind: 'vision', label: `${v.label}, on the CPU`, pre: !lifecycle });
  }
  // every other GPU's own runtime and compute buffers, once anything lives there
  for (const c of X.cards) {
    if (!parts.some((p) => where(p.id) === c.place)) continue;
    B.region({ id: c.cbuf, on: c.place, bytes: c.cbuf_bytes + (where('vision') === c.place ? c.vision_bytes : 0), kind: 'compute', label: `Compute buffers and runtime (${c.tag})`, pre: !lifecycle });
  }
  // The KV cache is reserved at load (it counts as used VRAM) and fills as tokens are written.
  const kv = budget(model, plan, machine).kv.vram;
  const win = model.dims.sliding_window || plan.ctx;
  const pre = (frac) => (lifecycle ? {} : { pre: true, init: Math.min(1, frac) });
  if (kv.full) B.region({ id: 'kv:full', on: 'vram', bytes: kv.full, kind: 'kv', commit: true, label: `KV cache, full-attention passes (${plan.kv}, ${plan.ctx.toLocaleString('en')} tokens)`, ...pre(depth / plan.ctx) });
  if (kv.swa) B.region({ id: 'kv:swa', on: 'vram', bytes: kv.swa, kind: 'kv', commit: true, label: `KV cache, sliding-window passes (last ${win.toLocaleString('en')} tokens)`, ...pre(Math.min(depth, win) / Math.min(plan.ctx, win)) });
  B.region({ id: 'cbuf', on: 'vram', bytes: llama ? plan.cbuf : cal.act_bytes, kind: 'compute', label: llama ? 'Compute buffers and runtime' : 'Activations and graphs (assumed)', pre: !lifecycle });
  B.region({ id: 'cpubuf', on: 'ram', bytes: cal.cpubuf_bytes, kind: 'compute', label: 'CPU buffers (estimate)', pre: !lifecycle });
}

// Upload rate: the measured warm start minus header and reservations, over the bytes the measured split uploads.
function uploadBw(model, cal) {
  const L = cal.load;
  const bytes = partsOf(model).filter((p) => p.kind !== 'vision' && !p.fixed && !(p.kind === 'exp' && L.ref_cpu_experts.includes(p.layer))).reduce((a, p) => a + p.bytes, 0);
  const allocs = Object.values(L.alloc_s).reduce((a, x) => a + x, 0);
  const bw = bytes / (L.warm_s - L.header_s - allocs);
  return L.upload_cap ? Math.min(bw, L.upload_cap) : bw;
}

function emitLoad(B, X, { start }) {
  const { model, machine, cal, parts, where } = X;
  const L = cal.load;
  const cold = start === 'disk';
  const disk = modelDisk(model, machine);
  const order = fileOrder(model, parts).filter((p) => p.kind !== 'vision');
  B.ev(L.header_s, 'idle', { on: 'cpu', step: 'parse', label: 'Parse the GGUF header and tensor table' });
  if (cold) {
    for (const p of order) B.ev(p.bytes / L.disk_bw, 'xfer', { src: disk, dst: 'ram', bytes: p.bytes, fill: 'pc:' + p.id, label: `Read ${lower(p.label)} from disk` });
    B.mark('Model file in page cache');
  }
  const up = uploadBw(model, cal);
  // the same pace to another GPU, unless a narrower link on the way caps it
  const upTo = (c) => Math.min(up, c.bus);
  for (const p of order) {
    const c = X.far(p.id);
    if (where(p.id) === 'vram') B.ev(p.bytes / up, 'xfer', { src: 'ram', dst: 'vram', bytes: p.bytes, fill: 'v:' + p.id, reads: [['pc:' + p.id, p.bytes]], label: `Upload ${lower(p.label)} to VRAM` });
    else if (c) B.ev(p.bytes / upTo(c), 'xfer', { src: 'ram', dst: c.place, bytes: p.bytes, fill: c.pre + p.id, reads: [['pc:' + p.id, p.bytes]], label: `Upload ${lower(p.label)} to ${c.name}` });
  }
  if (B.has('kv:full')) B.ev(L.alloc_s.kv_full, 'alloc', { reserve: 'kv:full', label: 'Reserve the KV cache: full-attention passes' });
  if (B.has('kv:swa')) B.ev(L.alloc_s.kv_swa, 'alloc', { reserve: 'kv:swa', label: 'Reserve the KV cache: sliding-window passes' });
  // with other GPUs in use, the buffer estimate is shared between the cards (the total is the same): the other
  // cards split a small part of it
  const inUse = X.cards.filter((c) => B.has(c.cbuf));
  const c2 = inUse.length ? Math.min(0.04, L.alloc_s.cbuf / 2) : 0;
  B.ev(L.alloc_s.cbuf - c2, 'alloc', { fill: 'cbuf', label: 'Reserve compute buffers and build the graph' });
  for (const c of inUse) B.ev(c2 / inUse.length, 'alloc', { fill: c.cbuf, label: `Reserve compute buffers on ${c.name}` });
  const v = X.byId.vision;
  if (v) {
    const at = where('vision'), c = X.far('vision'), onGpu = at === 'vram' || !!c;
    if (cold) B.ev(v.bytes / L.disk_bw, 'xfer', { src: disk, dst: 'ram', bytes: v.bytes, ...(onGpu ? {} : { fill: 'pc:vision' }), label: 'Read the vision projector file' });
    if (at === 'vram') B.ev(v.bytes / up, 'xfer', { src: 'ram', dst: 'vram', bytes: v.bytes, fill: 'v:vision', label: 'Upload the vision projector to VRAM' });
    else if (c) B.ev(v.bytes / upTo(c), 'xfer', { src: 'ram', dst: c.place, bytes: v.bytes, fill: c.pre + 'vision', label: `Upload the vision projector to ${c.name}` });
    else if (!cold) B.ev(L.alloc_s.vision, 'alloc', { fill: 'pc:vision', label: 'Load the vision projector on the CPU' });
  }
  B.ev(L.alloc_s.cpubuf, 'alloc', { fill: 'cpubuf', label: 'CPU buffers' });
  B.mark('Model loaded');
}

// Output head and sampling for the last token of a step (decode, or the end of a prompt).
function emitHead(B, X, prefix) {
  const { model, cal, byId, where, llama } = X;
  const head = byId.head || byId.embed;
  const tag = prefix ? ` · ${prefix}` : '';
  const c = X.far(head.id);
  if (where(head.id) === 'ram' && llama) {
    B.ev(HOP, 'xfer', { src: 'gpu', dst: 'cpu', bytes: X.hidden, label: `Hidden state to the CPU${tag}` });
    B.ev(cal.cpu_pass_ms / 1000 + head.bytes / cal.ram_bw, 'compute', { on: 'cpu', kind: 'head', util: 1, reads: [['pc:' + head.id, head.bytes]], label: `Output head on the CPU${tag}` });
  } else if (c) {
    // the output head lives on another GPU: the final state crosses once, and the scores go to the CPU from there
    B.ev(c.pass_ms / 2000, 'xfer', { src: 'gpu', dst: c.unit, bytes: X.hidden, step: 'hop2', part: 'head', label: `Final state to ${c.name}${tag}` });
    B.ev(head.bytes / c.bw, 'compute', { on: c.unit, kind: 'head', util: 0.7, reads: [[c.pre + head.id, head.bytes]], label: `Output head on ${c.name}: ${(model.dims.vocab || 0).toLocaleString('en')} scores${tag}` });
    B.ev(HOP, 'xfer', { src: c.unit, dst: 'cpu', bytes: (model.dims.vocab || 0) * 4, label: `Scores to the CPU${tag}` });
  } else {
    B.ev(head.bytes / cal.gpu_bw, 'compute', { on: 'gpu', kind: 'head', util: 0.7, reads: [['v:' + head.id, head.bytes]], label: `Output head: ${(model.dims.vocab || 0).toLocaleString('en')} scores${tag}` });
    B.ev(HOP, 'xfer', { src: 'gpu', dst: 'cpu', bytes: (model.dims.vocab || 0) * 4, label: `Scores to the CPU${tag}` });
  }
  B.ev(1e-4, 'compute', { on: 'cpu', kind: 'sample', util: 0.1, label: `Sample the next token${tag}` });
}

// One decode token with `depth` tokens before it. `targetMs` is the modelled token time; what the listed steps
// do not use becomes launch-and-sync gaps after each pass.
function emitToken(B, X, { depth, targetMs, prefix = '' }) {
  const { model, cal, byId, where, llama } = X;
  const pre = prefix ? `${prefix} · ` : '';
  const kvRead = (l) => X.kvSeen(l, depth) * X.kvTok(l);
  let raw = 2 * HOP + 2e-4;
  for (const i of model.passes) {
    const l = model.layers[i];
    const a = byId[`L${i}.attn`], ca = X.far(a.id);
    raw += where(a.id) === 'ram' ? 2 * cal.cpu_pass_ms / 1000 + a.bytes / cal.ram_bw + kvRead(l) / cal.gpu_bw
      : ca ? 2 * ca.pass_ms / 1000 + a.bytes / ca.bw + kvRead(l) / cal.gpu_bw
        : (a.bytes + kvRead(l)) / cal.gpu_bw;
    const f = byId[`L${i}.exp`] || byId[`L${i}.ffn`], cf = X.far(f.id);
    const b = f.perToken || f.bytes;
    if (where(f.id) === 'ram') raw += llama ? cal.cpu_pass_ms / 1000 + b / cal.ram_bw : b / cal.pcie_bw + b / cal.gpu_bw;
    else if (cf) raw += cf.pass_ms / 1000 + b / cf.bw;
    else raw += b / cal.gpu_bw;
  }
  const head = byId.head || byId.embed, ch = X.far(head.id);
  raw += where(head.id) === 'ram' && llama ? cal.cpu_pass_ms / 1000 + head.bytes / cal.ram_bw
    : ch ? ch.pass_ms / 2000 + head.bytes / ch.bw : head.bytes / cal.gpu_bw;
  const gap = Math.max(0, (targetMs / 1000 - raw) / model.passes.length);
  if (llama && !model.tied_embeddings) {
    B.ev(1e-4, 'compute', { on: 'cpu', kind: 'embed', util: 0.1, reads: [['pc:embed', byId.embed.bytes / (model.dims.vocab || 1)]], label: `${pre}Look up the token embedding (CPU)` });
    B.ev(HOP, 'xfer', { src: 'cpu', dst: 'gpu', bytes: X.hidden, label: `${pre}Hidden state to the GPU` });
  }
  model.passes.forEach((i, pn) => {
    const l = model.layers[i];
    const tag = `${pre}${X.tag(pn)}`;
    const a = byId[`L${i}.attn`];
    const kind = l.attn === 'full' ? 'Full' : 'Sliding-window';
    const kvId = X.kvId(l);
    const kvW = [[kvId, X.kvTok(l)]];
    if (where(a.id) === 'ram') {
      const qkv = (model.dims.heads || l.kv_heads) * l.head_dim * 4 + 2 * l.kv_heads * l.head_dim * 4;
      B.ev(HOP, 'xfer', { src: 'gpu', dst: 'cpu', bytes: X.hidden, label: `Hidden state to the CPU · ${tag}` });
      B.ev(cal.cpu_pass_ms / 1000 - 2 * HOP + a.bytes / 2 / cal.ram_bw, 'compute', { on: 'cpu', kind: 'attn', step: 'qkv', layer: i, passn: pn, util: 1, reads: [['pc:' + a.id, a.bytes / 2]], label: `Q, K, V projections on the CPU · ${tag}` });
      B.ev(HOP, 'xfer', { src: 'cpu', dst: 'gpu', bytes: qkv, label: `Q, K, V to the GPU · ${tag}` });
      B.ev(kvRead(l) / cal.gpu_bw, 'compute', { on: 'gpu', kind: 'attn', layer: i, passn: pn, util: 0.4, reads: [[kvId, kvRead(l)]], writes: kvW, label: `${kind} attention over the KV cache (GPU) · ${tag}` });
      B.ev(HOP, 'xfer', { src: 'gpu', dst: 'cpu', bytes: X.hidden, label: `Attention output to the CPU · ${tag}` });
      B.ev(cal.cpu_pass_ms / 1000 - 2 * HOP + a.bytes / 2 / cal.ram_bw, 'compute', { on: 'cpu', kind: 'attn', step: 'proj', layer: i, passn: pn, util: 1, reads: [['pc:' + a.id, a.bytes / 2]], label: `Attention output projection on the CPU · ${tag}` });
      B.ev(HOP, 'xfer', { src: 'cpu', dst: 'gpu', bytes: X.hidden, label: `Back to the GPU · ${tag}` });
    } else if (X.far(a.id)) {
      // the layer's attention weights live on another GPU and the KV cache on the first: the state goes out for
      // the query, key and value projections, comes back to attend, and goes out again for the output projection.
      // Each crossing is half the fitted round trip between the cards
      const c = X.far(a.id);
      const qkv = (model.dims.heads || l.kv_heads) * l.head_dim * 4 + 2 * l.kv_heads * l.head_dim * 4;
      const hop = c.pass_ms / 2000, proj = a.bytes / 2 / c.bw;
      B.ev(hop, 'xfer', { src: 'gpu', dst: c.unit, bytes: X.hidden, step: 'hop2', part: 'attn', label: `Hidden state to ${c.name} · ${tag}` });
      B.ev(proj, 'compute', { on: c.unit, kind: 'attn', step: 'qkv', layer: i, passn: pn, util: 0.5, reads: [[c.pre + a.id, a.bytes / 2]], label: `Q, K, V projections on ${c.name} · ${tag}` });
      B.ev(hop, 'xfer', { src: c.unit, dst: 'gpu', bytes: qkv, step: 'hop2', part: 'attn', label: `Q, K, V to ${X.home} · ${tag}` });
      B.ev(kvRead(l) / cal.gpu_bw, 'compute', { on: 'gpu', kind: 'attn', layer: i, passn: pn, util: 0.4, reads: [[kvId, kvRead(l)]], writes: kvW, label: `${kind} attention over the KV cache (${X.homeTag}) · ${tag}` });
      B.ev(hop, 'xfer', { src: 'gpu', dst: c.unit, bytes: X.hidden, step: 'hop2', part: 'attn', label: `Attention output to ${c.name} · ${tag}` });
      B.ev(proj, 'compute', { on: c.unit, kind: 'attn', step: 'proj', layer: i, passn: pn, util: 0.5, reads: [[c.pre + a.id, a.bytes / 2]], label: `Attention output projection on ${c.name} · ${tag}` });
      B.ev(hop, 'xfer', { src: c.unit, dst: 'gpu', bytes: X.hidden, step: 'hop2', part: 'attn', label: `Back to ${X.home} · ${tag}` });
    } else {
      B.ev((a.bytes + kvRead(l)) / cal.gpu_bw, 'compute', { on: 'gpu', kind: 'attn', layer: i, passn: pn, util: 0.55, reads: [['v:' + a.id, a.bytes], [kvId, kvRead(l)]], writes: kvW, label: `${kind} attention · ${tag}` });
    }
    const f = byId[`L${i}.exp`] || byId[`L${i}.ffn`];
    const b = f.perToken || f.bytes;
    const what = f.kind === 'exp' ? `${model.experts.used} of ${model.experts.count} experts` : `MLP (${(model.dims.ffn || 0).toLocaleString('en')} wide)`;
    const extra = f.kind === 'exp' ? { experts: X.picks() } : {};
    const k = f.kind === 'exp' ? 'moe' : 'ffn';
    if (where(f.id) === 'ram' && llama) {
      B.ev(HOP, 'xfer', { src: 'gpu', dst: 'cpu', bytes: X.hidden, label: `Hidden state to the CPU · ${tag}` });
      B.ev(cal.cpu_pass_ms / 1000 - 2 * HOP + b / cal.ram_bw, 'compute', { on: 'cpu', kind: k, layer: i, passn: pn, util: 1, reads: [['pc:' + f.id, b]], label: `${what} on the CPU · ${tag}`, ...extra });
      B.ev(HOP, 'xfer', { src: 'cpu', dst: 'gpu', bytes: X.hidden, label: `Result back to the GPU · ${tag}` });
    } else if (where(f.id) === 'ram') {
      B.ev(b / cal.pcie_bw, 'xfer', { src: 'ram', dst: 'vram', bytes: b, reads: [['pc:' + f.id, b]], step: 'offload', label: `Stream offloaded weights to the GPU · ${tag}` });
      B.ev(b / cal.gpu_bw, 'compute', { on: 'gpu', kind: k, layer: i, passn: pn, util: 0.7, label: `${what} · ${tag}`, ...extra });
    } else if (X.far(f.id)) {
      // the layer's experts live on another GPU: the state goes there and back (through host memory), and that
      // card reads the chosen experts from its own VRAM. The round trip's cost is split between the two hops
      const c = X.far(f.id);
      const hop = c.pass_ms / 2000;
      B.ev(hop, 'xfer', { src: 'gpu', dst: c.unit, bytes: X.hidden, step: 'hop2', label: `Hidden state to ${c.name} · ${tag}` });
      B.ev(b / c.bw, 'compute', { on: c.unit, kind: k, layer: i, passn: pn, util: 0.6, reads: [[c.pre + f.id, b]], label: `${what} on ${c.name} · ${tag}`, ...extra });
      B.ev(hop, 'xfer', { src: c.unit, dst: 'gpu', bytes: X.hidden, step: 'hop2', label: `Result back to ${X.home} · ${tag}` });
    } else {
      B.ev(b / cal.gpu_bw, 'compute', { on: 'gpu', kind: k, layer: i, passn: pn, util: f.kind === 'exp' ? 0.6 : 0.75, reads: [['v:' + f.id, b]], label: `${what} · ${tag}`, ...extra });
    }
    if (gap > 0) B.ev(gap, 'idle', { on: 'gpu', label: `Kernel launches and syncs · ${tag}` });
  });
  emitHead(B, X, prefix);
}

// Prompt reading: 512-token batches through every pass. Weights are read once per batch; experts (and any other
// weights) kept in RAM are copied to the GPU for each pass that uses them (op offload); every token's key and value
// are written to the KV cache.
function emitPrefill(B, X, { prompt, depth0 = 0 }) {
  const { model, plan, cal, byId, where } = X;
  const F = cal.prefill;
  const { aC } = prefillParts(model, plan, cal);
  const kvScale = (KV_BPV[plan.kv] || 1) / (KV_BPV[cal.ctx_kv] || 1);
  const fullPasses = model.passes.filter((i) => model.layers[i].attn === 'full').length || 1;
  const row = byId.embed.bytes / (model.dims.vocab || 1);
  const batches = Math.ceil(prompt / F.ubatch);
  for (let s = depth0, k = 1; s < depth0 + prompt; s += F.ubatch, k++) {
    const n = Math.min(F.ubatch, depth0 + prompt - s);
    const batch = `batch ${k}/${batches}`;
    const depthMs = (F.b_ms * kvScale * n * (2 * s + n - 1)) / 2;
    const perPass = (n * aC) / model.passes.length;
    B.ev(1e-4 + (n * row) / cal.ram_bw, 'compute', { on: 'cpu', kind: 'embed', n, util: 0.3, reads: [['pc:embed', n * row]], label: `Look up ${n} prompt tokens (CPU) · ${batch}` });
    B.ev(HOP + (n * X.hidden) / 50e9, 'xfer', { src: 'cpu', dst: 'gpu', bytes: n * X.hidden, label: `${n} token vectors to the GPU · ${batch}` });
    model.passes.forEach((i, pn) => {
      const l = model.layers[i];
      const tag = `${batch} · ${X.tag(pn)}`;
      const a = byId[`L${i}.attn`];
      const f = byId[`L${i}.exp`] || byId[`L${i}.ffn`];
      const kvId = X.kvId(l);
      const seen = X.kvSeen(l, s);
      let aSrc = 'v:' + a.id;
      if (where(a.id) === 'ram') {
        B.ev(a.bytes / F.stream_bw, 'xfer', { src: 'ram', dst: 'vram', bytes: a.bytes, n, step: 'offload', reads: [['pc:' + a.id, a.bytes]], label: `Copy layer ${i} attention weights to the GPU (op offload) · ${tag}` });
        aSrc = 'cbuf';
      }
      const attnMs = perPass * F.attn_share + (l.attn === 'full' ? depthMs / fullPasses : 0);
      const ca = X.far(a.id), far = !!ca;
      // attention weights on another GPU: the whole batch goes out for the query, key and value projections,
      // comes back to attend over the KV cache, and goes out again for the output projection (modelled)
      const hop2 = far ? ca.pass_ms / 2000 + (n * X.hidden) / ca.bus : 0, proj2 = far ? a.bytes / 2 / ca.batch_bw : 0;
      const cross = (src, dst, label) => B.ev(hop2, 'xfer', { src, dst, bytes: n * X.hidden, n, step: 'hop2', part: 'attn', label: `${label} · ${tag}` });
      const project = (step, label) => B.ev(proj2, 'compute', { on: ca.unit, kind: 'attn', step, layer: i, passn: pn, n, util: 0.9, reads: [[ca.pre + a.id, a.bytes / 2]], label: `${label} · ${tag}` });
      if (far) {
        cross('gpu', ca.unit, `${n} token states to ${ca.name}`);
        project('qkv', `Q, K, V projections for ${n} tokens on ${ca.name}`);
        cross(ca.unit, 'gpu', `Q, K, V for ${n} tokens to ${X.home}`);
      }
      B.ev(attnMs / 1000, 'compute', {
        on: 'gpu', kind: 'attn', layer: i, passn: pn, n, depth: s, util: 0.9,
        reads: [...(far ? [] : [[aSrc, a.bytes]]), ...(seen ? [[kvId, seen * X.kvTok(l)]] : [])], writes: [[kvId, n * X.kvTok(l)]],
        label: `${l.attn === 'full' ? 'Full' : 'Sliding-window'} attention for ${n} tokens${far ? ` over the KV cache (${X.homeTag})` : ''} · ${tag}`,
      });
      if (far) {
        cross('gpu', ca.unit, `Attention output for ${n} tokens to ${ca.name}`);
        project('proj', `Attention output projection for ${n} tokens on ${ca.name}`);
        cross(ca.unit, 'gpu', `Results back to ${X.home}`);
      }
      let fSrc = 'v:' + f.id;
      if (where(f.id) === 'ram') {
        B.ev(f.bytes / F.stream_bw, 'xfer', { src: 'ram', dst: 'vram', bytes: f.bytes, n, step: 'offload', reads: [['pc:' + f.id, f.bytes]], label: `Copy layer ${i} ${f.kind === 'exp' ? 'experts' : 'MLP'} to the GPU (op offload) · ${tag}` });
        fSrc = 'cbuf';
      }
      const fWork = (perPass * (1 - F.attn_share)) / 1000;
      const cf = X.far(f.id);
      if (cf) {
        // the batch's states go to the other GPU, which reads the whole layer from its own memory and computes
        // the batch there; the pass costs what it would on the first GPU plus its bytes at the fitted batch rate
        const hop = HOP + (n * X.hidden) / cf.bus, work = fWork + f.bytes / cf.batch_bw;
        B.ev(hop, 'xfer', { src: 'gpu', dst: cf.unit, bytes: n * X.hidden, n, step: 'hop2', label: `${n} token states to ${cf.name} · ${tag}` });
        B.ev(Math.max(1e-5, work - 2 * hop), 'compute', {
          on: cf.unit, kind: f.kind === 'exp' ? 'moe' : 'ffn', layer: i, passn: pn, n, util: 0.95, reads: [[cf.pre + f.id, f.bytes]],
          label: f.kind === 'exp' ? `Experts for ${n} tokens on ${cf.name} (nearly all ${model.experts.count} in use) · ${tag}` : `MLP for ${n} tokens on ${cf.name} · ${tag}`,
        });
        B.ev(hop, 'xfer', { src: cf.unit, dst: 'gpu', bytes: n * X.hidden, n, step: 'hop2', label: `Results back to ${X.home} · ${tag}` });
        return;
      }
      B.ev(fWork, 'compute', {
        on: 'gpu', kind: f.kind === 'exp' ? 'moe' : 'ffn', layer: i, passn: pn, n, util: 0.95, reads: [[fSrc, f.bytes]],
        label: f.kind === 'exp' ? `Experts for ${n} tokens (nearly all ${model.experts.count} in use) · ${tag}` : `MLP for ${n} tokens · ${tag}`,
      });
    });
  }
  emitHead(B, X, 'last prompt token');
}

function scenarioSources(X, lifecycle) {
  const { cal, parts } = X;
  const far = (kind) => parts.some((p) => p.kind === kind && X.far(p.id));
  // on a machine with two cards the other card is "the second GPU"; with more, each is named in the steps
  const two = X.cards.length === 1, other = two ? 'the second GPU' : 'another GPU';
  // only one layout with another card was measured, on a two-card machine: any card past the second is that rule
  const beyond = parts.some((p) => X.far(p.id) && X.far(p.id).k > 1);
  return [...cal.sources, ...(lifecycle ? cal.lifecycle_sources || [] : []),
    ...(far('attn') ? [`model, not measured: attention weights on ${other} cost two round trips between the cards per pass (the projections run there, attention over the KV cache stays on ${X.home}) plus their bytes at that card's rate`] : []),
    ...(far('head') ? [`model, not measured: the output head on ${other} costs one crossing between the cards per token plus its bytes at that card's rate`] : []),
    ...(beyond ? ['model, not measured: a card after the second costs what the second one does (the same round trip to the first card, its own memory rate): no layout with three or more cards was ever run'] : []),
    "model: expert choices are random stand-ins, not the router's real picks; per-step times are modelled, totals follow the estimates"];
}

// A modelled decode-token scenario for this plan (loaded, `depth` tokens already in the cache).
export function planScenario(model, plan, machine, { id, title, summary, depth = 2048 } = {}) {
  const X = scenarioContext(model, plan, machine);
  const est = estimate(model, plan);
  const B = new Builder();
  addRegions(B, X, { depth });
  B.mark('Token starts');
  emitToken(B, X, { depth, targetMs: est.short_ms });
  B.mark('Token out');
  const B2 = budget(model, plan, machine);
  // the other cards the split uses, each with what it holds
  const others = X.cards.filter((c) => B2[c.place].used).map((c) => `${(B2[c.place].used / GiB).toFixed(2)} of ${(B2[c.place].cap / GiB).toFixed(2)} GiB on ${c.name}`);
  return {
    schema: 'tensor-transit/scenario/1', id: id || `plan-${model.id}`, model: model.id, machine: machine.id,
    title: title || `${model.name} · planned split`,
    summary: summary || `A modelled decode token for this split: ${est.short_tps.toFixed(1)} tok/s at short context, ${est.deep_tps.toFixed(1)} tok/s with ${plan.ctx.toLocaleString('en')} tokens of context. VRAM ${B2.fits ? 'fits' : 'does not fit'} (${(B2.vram.used / GiB).toFixed(2)} of ${(B2.vram.cap / GiB).toFixed(2)} GiB${others.length === 1 ? `, and ${others[0]}` : others.length ? `, ${others.join(', ')}` : ''}).`,
    speed: 0.02, duration: +B.t.toFixed(7), plan, regions: B.regions, events: B.events.sort((x, y) => x.t - y.t),
    sources: scenarioSources(X, false),
  };
}

export const canLifecycle = (model) => { const c = calFor(model); return c.runtime === 'llama.cpp' && !!c.load && !!c.prefill; };

// The whole story for this plan: the model on disk (or in page cache), loaded, a prompt read, an answer written.
// Phases carry their own playback speed. Needs a llama.cpp calibration with load and prefill data.
export function planLifecycle(model, plan, machine, { id, title, summary, start = 'disk', prompt = 1024, answer = 3 } = {}) {
  if (!canLifecycle(model)) return null;
  const X = scenarioContext(model, plan, machine);
  const { cal, parts, where } = X;
  const est = estimate(model, plan);
  if (!machine.nodes.vram) return null;
  const B = new Builder();
  addRegions(B, X, { lifecycle: true, start });
  const gpuBytes = parts.filter((p) => p.kind !== 'vision' && where(p.id) === 'vram').reduce((a, p) => a + p.bytes, 0);
  const farBytes = parts.filter((p) => X.far(p.id)).reduce((a, p) => a + p.bytes, 0);
  const perToken = parts.filter((p) => p.kind !== 'vision' && p.kind !== 'embed').reduce((a, p) => a + (p.perToken || p.bytes) * Math.max(1, p.passes), 0);
  const ppRate = prompt / prefillSeconds(model, plan, prompt);
  // what goes where at load, and what the load was measured against
  const usedCards = X.cards.filter((c) => parts.some((p) => where(p.id) === c.place));
  const two = X.cards.length === 1;
  const copies = farBytes
    ? (two ? `the ${fmtB(gpuBytes)} placed on the first GPU and the ${fmtB(farBytes)} placed on the second to their VRAM, each over its own PCIe link`
      : `the ${fmtB(gpuBytes)} placed on ${X.home} and the ${fmtB(farBytes)} placed on ${usedCards.map((c) => c.name).join(', ').replace(/, ([^,]*)$/, ' and $1')} to their VRAM, each over its own PCIe link`)
    : `the ${fmtB(gpuBytes)} placed on the GPU to VRAM`;
  // the measured two-GPU layout: these experts on the second card, and nothing else on any other card but the vision encoder
  const farLayers = parts.filter((p) => p.kind === 'exp' && where(p.id) === 'vram1').map((p) => p.layer).join(',');
  const farOther = parts.some((p) => X.far(p.id) && (where(p.id) !== 'vram1' || (p.kind !== 'exp' && p.kind !== 'vision')));
  const twoGpu = !cal.derived && !farOther && (cal.measured || []).some((x) => x.gpu2 && x.gpu2.join(',') === farLayers);
  const warmNote = cal.derived ? `Measured on ${cal.derived.from}: 3.3 s to "model loaded"; the upload pace is the runtime's, so it is kept here.`
    : farBytes ? (twoGpu ? 'Measured with this layout: 4.5 s to "model loaded", which the upload pace measured on one GPU gives without any fitting.' : `The upload pace is the one measured to the first GPU; a narrower link to ${two ? 'the second GPU' : 'another card'} would cap it.`)
      : 'Measured with the experts of layers 0 and 20-23 on the CPU: 3.3 s to "model loaded".';
  B.mark(start === 'disk' ? 'Model on disk' : 'Model file in page cache');
  B.phase({
    id: 'load', label: start === 'disk' ? 'Load from disk' : 'Load from page cache', speed: start === 'disk' ? 2 : 1,
    about: start === 'disk'
      ? `The model starts as a ${fmtB(model.file.bytes)} file on ${driveName(machine, modelDisk(model, machine))}. llama-server reads all of it into RAM (the page cache) at about ${(cal.load.disk_bw / 1e9).toFixed(1)} GB/s${cal.derived ? ' (derived)' : ''}, copies ${copies}, then reserves the KV cache and compute buffers. Parts kept in RAM are used from the page cache where they are.`
      : `The file is still in RAM from an earlier run (the page cache), so loading is the copy of ${copies}, plus reservations. ${warmNote}`,
  }, () => emitLoad(B, X, { start }));
  B.phase({
    id: 'prompt', label: `Read the prompt · ${prompt.toLocaleString('en')} tokens`, speed: 0.2,
    about: `Prefill: the ${prompt.toLocaleString('en')} prompt tokens go through all ${model.passes.length} layer passes in batches of ${cal.prefill.ubatch}. Weights are read once per batch instead of once per token, so this runs at hundreds of tokens per second (about ${Math.round(ppRate)} here). Each token's key and value are written into the KV cache, and the last token's scores give the first answer token.`,
  }, () => { emitPrefill(B, X, { prompt }); B.mark('Prompt read: first answer token'); });
  B.phase({
    id: 'answer', label: `Write the answer · ${answer} more token${answer === 1 ? '' : 's'}`, speed: 0.02,
    about: `Decode: one token at a time. Each token reads the active weights again (about ${fmtB(perToken)}) and the KV cache, then writes its own key and value. About ${(1000 / decodeMsAt(model, plan, prompt)).toFixed(1)} tok/s here: memory traffic and launch overhead limit it, not arithmetic.`,
  }, () => {
    for (let k = 0; k < answer; k++) {
      emitToken(B, X, { depth: prompt + k, targetMs: decodeMsAt(model, plan, prompt + k), prefix: `token ${k + 2}` });
      B.mark(`Token ${k + 2} out`);
    }
  });
  const fits = budget(model, plan, machine).fits;
  return {
    schema: 'tensor-transit/scenario/1', id: id || `life-${model.id}`, model: model.id, machine: machine.id,
    title: title || `${model.name} · ${start === 'disk' ? 'from disk' : 'from page cache'} to answer`,
    summary: summary || `The model ${start === 'disk' ? 'starts on disk' : 'starts in page cache'}, loads, reads a ${prompt.toLocaleString('en')}-token prompt and writes ${answer + 1} answer tokens.${fits ? '' : ' This split does not fit in VRAM, so a real server would fail to load it.'}`,
    speed: B.phases[0].speed, duration: +B.t.toFixed(7), plan, lifecycle: { start, prompt, answer },
    phases: B.phases, regions: B.regions, events: B.events.sort((x, y) => x.t - y.t), sources: scenarioSources(X, true),
  };
}
