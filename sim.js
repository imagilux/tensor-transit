// Scenario engine: routes transfers over the machine's links, lays memory regions out as tiles,
// and answers "what is happening at time t" for the scene, the timeline and the inspector.

// What used to be fixed here (memories and their tile sizes, where endpoints sit, the timeline lanes) now comes
// with the machine (machine.js compiles it from the machine's description).

export function fmtBytes(b) {
  if (b == null) return '';
  const a = Math.abs(b);
  if (a >= 2 ** 40) return (b / 2 ** 40).toFixed(2) + ' TiB'; // a server's memory and drives
  if (a >= 2 ** 30) return (b / 2 ** 30).toFixed(a >= 10 * 2 ** 30 ? 1 : 2) + ' GiB';
  if (a >= 2 ** 20) return (b / 2 ** 20).toFixed(a >= 100 * 2 ** 20 ? 0 : 1) + ' MiB';
  if (a >= 2 ** 10) return (b / 2 ** 10).toFixed(1) + ' KiB';
  return Math.round(b) + ' B';
}

export function fmtTime(s, ref = s) {
  const r = Math.abs(ref);
  if (r >= 1) return s.toFixed(r >= 10 ? 2 : 3) + ' s';
  if (r >= 1e-3) return (s * 1e3).toFixed(r >= 0.01 ? 2 : 3) + ' ms';
  return (s * 1e6).toFixed(1) + ' µs';
}

export function fmtRate(bps) {
  if (bps >= 1e9) return (bps / 1e9).toFixed(bps >= 1e10 ? 0 : 1) + ' GB/s';
  if (bps >= 1e6) return (bps / 1e6).toFixed(0) + ' MB/s';
  return (bps / 1e3).toFixed(0) + ' kB/s';
}

export class Sim {
  constructor(machine) {
    this.m = machine;
    this.links = Object.fromEntries(machine.links.map((l) => [l.id, l]));
    this.memories = machine.memories;
    this.lanes = machine.lanes;
    // which lane a processor's steps go on: the CPU, the first GPU, and every further GPU the machine has
    this.unitLane = {};
    for (const lane of this.lanes) for (const u of lane.units || []) this.unitLane[u] = lane.id;
  }
  // The processor a step runs on, as this machine knows it: a scenario made for a machine with more GPUs names
  // units this one lacks, and those steps count as the first GPU's.
  unitOf(e) { return e.on === 'cpu' || this.unitLane[e.on] ? e.on : 'gpu'; }

  // Expand a route token list ("ddr" means every memory channel) into [{id, dir, share}] for src -> dst.
  // A scenario made for another machine may name places this one lacks: those transfers just have no hops.
  route(src, dst) {
    const key = `${src}>${dst}`;
    const tokens = this.m.routes[key];
    if (!tokens) return [];
    const places = this.m.places || {}, aliases = this.m.aliases || {};
    let cur = places[src] || src;
    const hops = [];
    for (const tok of tokens) {
      const ids = tok === 'ddr' ? this.m.ddr : [tok];
      let next = cur;
      for (const id of ids) {
        const l = this.links[id];
        if (!l) continue;
        const a = aliases[l.a] || l.a;
        const b = aliases[l.b] || l.b;
        const dir = a === cur ? 1 : b === cur ? -1 : 1;
        hops.push({ id, dir, share: 1 / ids.length });
        next = dir === 1 ? b : a;
      }
      cur = next;
    }
    return hops;
  }

  // Regions fill from three kinds of events: `fill` (a transfer or allocation writes the whole region, or
  // `bytes` of it), `writes` on a compute step ([[region, bytes]], e.g. new keys and values into the KV cache),
  // and `reserve` (an allocation that makes the region exist, empty, and counts it as used memory).
  prepare(scn) {
    const regions = new Map();
    for (const r of scn.regions || []) regions.set(r.id, { ...r, fills: [], first: r.pre ? -1 : Infinity });
    const events = (scn.events || []).map((e, i) => ({ ...e, i, start: e.t, end: e.t + (e.d || 0) }));
    for (const e of events) {
      e.hops = [];
      if (e.op === 'xfer') {
        const read = e.reads && e.reads[0] && regions.has(e.reads[0][0]) ? e.reads[0][0] : null;
        e.hops = this.route(e.src, e.dst).map((h) => ({ ...h, bytes: (e.bytes || 0) * h.share, ...(read ? { read } : {}) }));
      } else if (e.op === 'compute') {
        for (const [rid, bytes] of e.reads || []) {
          const r = regions.get(rid);
          if (!r) continue;
          for (const h of this.route(r.on, e.on)) e.hops.push({ ...h, bytes: bytes * h.share, read: rid });
        }
        for (const [rid, bytes] of e.writes || []) {
          const r = regions.get(rid);
          if (!r) continue;
          for (const h of this.route(e.on, r.on)) e.hops.push({ ...h, bytes: bytes * h.share, write: rid });
          r.fills.push({ start: e.start, end: e.end, bytes });
          r.first = Math.min(r.first, e.start);
        }
      }
      if (e.fill && regions.has(e.fill)) {
        const r = regions.get(e.fill);
        r.fills.push({ start: e.start, end: e.end, bytes: e.bytes || r.bytes });
        r.first = Math.min(r.first, e.start);
      }
      if (e.reserve && regions.has(e.reserve)) {
        const r = regions.get(e.reserve);
        r.first = Math.min(r.first, e.start);
      }
      e.lanes = this.lanesOf(e);
    }
    // Lay each memory out as tiles, in order of first appearance.
    const layouts = {};
    for (const [mem, spec] of Object.entries(this.memories)) {
      const rs = [...regions.values()].filter((r) => r.on === mem).sort((a, b) => a.first - b.first || 0);
      let cursor = 0;
      for (const r of rs) {
        r.tile0 = cursor;
        r.tiles = Math.max(1, Math.ceil(r.bytes / spec.tile));
        cursor += r.tiles;
      }
      layouts[mem] = { regions: rs, used: cursor };
    }
    const marks = events.filter((e) => e.op === 'mark');
    const boundaries = [...new Set(events.flatMap((e) => [e.start, e.end]))].sort((a, b) => a - b);
    const ordered = [...events].sort((a, b) => a.start - b.start);
    const duration = scn.duration || Math.max(0, ...events.map((e) => e.end));
    const phases = (scn.phases || []).filter((p) => p.end > p.start).map((p, i) => ({ ...p, i }));
    return { scn, regions, events, ordered, layouts, marks, boundaries, duration, phases };
  }

  // The phase t falls in (phases are back to back); the last one that started before t.
  phaseAt(P, t) {
    let hit = null;
    for (const p of P.phases) if (t >= p.start - 1e-12) hit = p;
    return hit;
  }

  lanesOf(e) {
    const out = new Set();
    if (e.op === 'alloc' || e.op === 'free') out.add('mem');
    if (e.op === 'compute' || e.op === 'idle') out.add(this.unitLane[this.unitOf(e)] || (e.on === 'cpu' ? 'cpu' : 'gpu'));
    for (const h of e.hops || []) {
      for (const lane of this.lanes) if (lane.links && lane.links.includes(h.id)) out.add(lane.id);
    }
    return [...out];
  }

  // Everything the views need at time t.
  at(P, t) {
    const active = [];
    for (const e of P.ordered) {
      if (e.start > t) break;
      if (e.op === 'mark') continue;
      if (t < e.end || (e.d === 0 && Math.abs(t - e.start) < 1e-12)) active.push(e);
    }
    const fill = new Map();
    for (const r of P.regions.values()) {
      let done = r.pre ? (r.init != null ? r.init : 1) : 0;
      for (const f of r.fills) {
        if (t <= f.start) continue;
        const p = f.end <= f.start ? 1 : Math.min(1, (t - f.start) / (f.end - f.start));
        done += p * Math.min(1, f.bytes / r.bytes);
      }
      fill.set(r.id, Math.min(1, done));
    }
    // link throughput (bytes/s) and which regions are being read
    const linkRate = new Map();
    const reading = new Set();
    const flows = [];
    for (const e of active) {
      if (!e.hops.length || !(e.d > 0)) continue;
      for (const h of e.hops) {
        const rate = h.bytes / e.d;
        linkRate.set(h.id, (linkRate.get(h.id) || 0) + rate);
        flows.push({ e, link: h.id, dir: h.dir, rate, kind: kindOfEvent(e, h, P) });
        if (h.read) reading.add(h.read);
        if (h.write) reading.add(h.write);
      }
      if (e.fill) reading.add(e.fill);
    }
    // what each processor runs: cpu, gpu, and gpu1, gpu2... on a machine with more than one GPU
    const units = { gpu: null, cpu: null };
    for (const e of active) {
      if (e.op === 'compute' || e.op === 'idle') units[this.unitOf(e)] = e;
    }
    const xfers = active.filter((e) => e.op === 'xfer' || e.op === 'alloc');
    return { t, active, fill, linkRate, reading, flows, units, xfers };
  }

  usage(P, state, mem) {
    const L = P.layouts[mem];
    if (!L) return { byKind: [], used: 0 };
    const byKind = new Map();
    let used = 0;
    for (const r of L.regions) {
      const f = state.fill.get(r.id) || 0;
      // reserved memory (the KV cache) counts as used from its reservation on, written or not
      const b = r.commit && (r.pre || r.first <= state.t) ? r.bytes : r.bytes * f;
      if (b <= 0) continue;
      used += b;
      const k = groupKind(r.kind);
      byKind.set(k, (byKind.get(k) || 0) + b);
    }
    return { byKind: [...byKind.entries()].sort((a, b) => b[1] - a[1]), used };
  }

  nextBoundary(P, t, dir) {
    const B = P.boundaries;
    if (dir > 0) { for (const b of B) if (b > t + 1e-12) return b; return P.duration; }
    for (let i = B.length - 1; i >= 0; i--) if (B[i] < t - 1e-12) return B[i];
    return 0;
  }
}

export function groupKind(kind) {
  if (!kind) return 'other';
  if (kind.startsWith('weights.')) return kind;
  return kind;
}

function kindOfEvent(e, h, P) {
  if (h.read || h.write) {
    const r = P.regions.get(h.read || h.write);
    return r ? r.kind : 'act';
  }
  if (e.fill) {
    const r = P.regions.get(e.fill);
    return r ? r.kind : 'act';
  }
  return 'act';
}

export const KIND_LABEL = {
  'weights.attn': 'Attention weights', 'weights.experts': 'Expert weights', 'weights.ffn': 'MLP weights',
  'weights.head': 'Embeddings / output head', 'weights.embed': 'Token embeddings', kv: 'KV cache', compute: 'Compute buffers',
  pagecache: 'Page cache (model file)', file: 'Files on disk', os: 'System and apps', reserved: 'Reserved', vision: 'Vision',
  act: 'Activations', other: 'Other',
};

export const KIND_TOKEN = {
  'weights.attn': '--k-attn', 'weights.experts': '--k-exp', 'weights.ffn': '--k-ffn', 'weights.head': '--k-head',
  'weights.embed': '--k-head', kv: '--k-kv', compute: '--k-comp', pagecache: '--k-cache', file: '--k-file', os: '--k-os',
  reserved: '--k-res', vision: '--k-vis', act: '--k-act', other: '--k-file',
};
