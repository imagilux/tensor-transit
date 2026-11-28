// Machines. A compact description (tensor-transit/machine/2: CPU dies and cores, memory channels, GPUs with
// their memory and host link, chipsets, drives and slots, and what each hangs off) is compiled into the model
// the map, the engine and the planner use: nodes with positions, links with drawn paths, transfer routes,
// timeline lanes and memory maps. The layout is a template (RAM above the CPU, GPUs to the right, the chipset
// chain under the I/O die, drives under their chipset, a drive on the CPU's own lanes beside the CPU and an empty
// slot on them lower left), so a description needs no coordinates. A machine with two or more CPUs gets the
// server template instead (compileServer, further down): the CPUs side by side, each with its memory bank above
// it and its PCIe switches below, and under each switch a column with the GPUs and drives it carries.
// No DOM: tools run this in Node.

const PCIE_LANE_GBPS = { 1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563 };
const LETTERS = 'ABCDEFGHIJKLMNOP';

// Bytes per tile so a memory map has about `target` tiles, in powers of two (VRAM 16 MiB, RAM 64 MiB and the
// drives 1 GiB on the bundled machine).
function tileFor(bytes, target) {
  let t = 2 ** 20;
  while (bytes / t > target) t *= 2;
  return t;
}

// A PCIe link from its generation and lane count (bandwidth and drawn width follow, unless given).
function pcie(link = {}, role = 'device') {
  if (link.bus === 'sata') return { label: link.label || 'SATA 6 Gb/s', gbps: link.gbps || 0.6, kind: 'sata', w: 3, conf: link.conf || 'spec', ...(link.note ? { note: link.note } : {}) };
  const gen = link.gen || 4, lanes = link.lanes || 4;
  const gbps = link.gbps != null ? link.gbps : +((PCIE_LANE_GBPS[gen] || 1.969) * lanes).toFixed(2);
  const w = link.w || (lanes >= 16 ? 12 : lanes >= 8 ? 9 : lanes >= 4 ? (role === 'uplink' ? 6 : 5) : lanes >= 2 ? 4 : 3);
  const out = { label: link.label || `PCIe ${gen}.0 ×${lanes}`, gbps, kind: `pcie${Math.min(5, Math.max(3, gen))}`, w, conf: link.conf || 'spec', gen, lanes };
  if (link.note) out.note = link.note;
  return out;
}

// Drop repeated points (a drive straight under its chipset has no sideways segment).
function clean(path) {
  return path.filter((p, i) => i === 0 || p[0] !== path[i - 1][0] || p[1] !== path[i - 1][1]);
}

// An entry of a list may copy another one of the same list (`"like": "<id>"`) and state only what differs: eight
// identical GPUs are one description and seven short lines. Resolved before anything reads the description.
function expandLike(list) {
  const byId = Object.fromEntries((list || []).filter((x) => x.id).map((x) => [x.id, x]));
  const seen = new Set();
  const full = (x) => {
    if (!x.like) return x;
    if (seen.has(x.id) || !byId[x.like]) throw new Error(`${x.id || '?'}: "like" names ${x.like}, which is not in the same list${seen.has(x.id) ? ' (or copies in a circle)' : ''}`);
    seen.add(x.id);
    const { like, ...own } = x;
    const out = { ...full(byId[like]), ...own };
    seen.delete(x.id);
    return out;
  };
  return (list || []).map(full);
}
export function expandMachine(d) {
  const out = { ...d };
  for (const k of ['cpus', 'gpus', 'storage', 'slots', 'chipsets', 'switches']) if (d[k]) out[k] = expandLike(d[k]);
  // one CPU written as a list is the plain form
  if (out.cpus && out.cpus.length === 1 && !out.cpu) { const [c] = out.cpus; out.cpu = c; if (c.ram && !out.ram) out.ram = c.ram; delete out.cpus; }
  return out;
}

export function checkMachine(d0) {
  if (!d0 || typeof d0 !== 'object') return 'not a JSON object';
  if (d0.schema !== 'tensor-transit/machine/2') return 'not a tensor-transit/machine/2 file';
  let d;
  try { d = expandMachine(d0); } catch (e) { return e.message; }
  if (d.cpus) return checkServer(d);
  if (!d.id || !d.cpu || !d.ram) return 'a machine needs an id, a cpu and ram';
  if (!d.ram.bytes) return 'ram.bytes is missing';
  for (const g of d.gpus || []) if (!g.memory || !g.memory.bytes) return `GPU ${g.label || g.id}: memory.bytes is missing`;
  for (const s of d.storage || []) if (!s.id || !s.bytes) return `a drive needs an id and bytes (${s.label || s.id || '?'})`;
  const ids = new Set(['cpu', ...(d.chipsets || []).map((c) => c.id)]);
  for (const c of d.chipsets || []) if (!c.id || !c.uplink || !ids.has(c.uplink.to)) return `chipset ${c.id || '?'}: uplink.to must be "cpu" or another chipset`;
  for (const x of [...(d.storage || []), ...(d.slots || [])]) if (x.on && !ids.has(x.on)) return `${x.id}: "on" must be "cpu" or a chipset id`;
  return null;
}

export function compileMachine(d0) {
  const d = expandMachine(d0);
  if (d.cpus) return compileServer(d);
  const nodes = {}, links = [], routes = {};
  // ---- CPU: CCDs left of the I/O die; the I/O die stays put so what hangs off it keeps its place
  const cpuD = d.cpu;
  const ccds = cpuD.ccds && cpuD.ccds.length ? cpuD.ccds : [{ cores: cpuD.cores || 8 }];
  const iodD = cpuD.iod || {};
  const IOD = { x: -215, y: 30, w: 150, h: 190 };
  const iodTop = IOD.y + IOD.h / 2, iodBottom = IOD.y - IOD.h / 2, iodLeft = IOD.x - IOD.w / 2, iodRight = IOD.x + IOD.w / 2;
  const CCD_W = 130;
  const ccdX = (i) => iodLeft - 35 - CCD_W / 2 - i * (CCD_W + 20);
  const left = ccdX(ccds.length - 1) - CCD_W / 2 - 10, right = iodRight + 5;
  const cpuTop = iodTop + 30, cpuBottom = iodBottom - 10 - (ccds.length > 1 ? 8 * ccds.length : 0);
  nodes.cpu = { label: cpuD.label || 'CPU', kind: 'cpu', x: (left + right) / 2, y: (cpuTop + cpuBottom) / 2, w: right - left, h: cpuTop - cpuBottom, specs: cpuD.specs || [] };
  const ccdIds = ccds.map((c, i) => {
    const id = i === 0 ? 'ccd' : `ccd${i}`;
    nodes[id] = { label: c.label || 'CCD', kind: 'ccd', parent: 'cpu', x: ccdX(i), y: IOD.y, w: CCD_W, h: IOD.h, cores: c.cores || 8, l3_mb: c.l3_mb || null,
      detail: c.detail || `${c.label || 'CCD'}: ${c.cores || 8} cores${c.l3_mb ? `, ${c.l3_mb} MB L3` : ''}` };
    return id;
  });
  nodes.iod = { label: iodD.label || 'I/O die', kind: 'iod', parent: 'cpu', ...IOD, detail: iodD.detail || `${iodD.label || 'I/O die'}: memory controllers and PCIe`, igpu: iodD.igpu || null };
  const fab = cpuD.fabric || {};
  ccdIds.forEach((id, i) => {
    const base = { a: id, b: 'iod', label: fab.label || 'Infinity Fabric', gbps: fab.gbps || 64, kind: 'fabric', w: 6, conf: fab.conf || 'assumed', labelFocus: 'cpu' };
    if (fab.note) base.note = fab.note;
    if (i === 0) {
      const x0 = ccdX(0) + CCD_W / 2, x1 = iodLeft;
      links.push({ id: 'if', ...base, path: [[x0, IOD.y], [x1, IOD.y]], labelAt: [Math.trunc((x0 + x1) / 2), IOD.y - 32, 'c'] });
    } else {
      // under the dies nearer the I/O die, then up the gap beside the first one and in from the left; a further
      // die runs lower, rises further right and enters lower, so no two paths cross
      const y = iodBottom - 5 - 7 * (i - 1), xr = iodLeft - 24 + 8 * (i - 1), ye = IOD.y - 50 - 10 * (i - 1);
      links.push({ id: `if${i}`, ...base, path: [[ccdX(i), iodBottom], [ccdX(i), y], [xr, y], [xr, ye], [iodLeft, ye]], labelAt: [Math.trunc((ccdX(i) + xr) / 2), y - 10, 'c'] });
    }
  });
  // ---- RAM: one row per DIMM, above the CPU; one link per channel from the I/O die
  const ramD = d.ram;
  const chans = ramD.channels && ramD.channels.length ? ramD.channels : [{}, {}];
  const rows = [];
  chans.forEach((c, i) => { for (let k = 0; k < (c.dimms || 1); k++) rows.push(c.dimm || `DIMM · channel ${LETTERS[i]}${(c.dimms || 1) > 1 ? ` · ${k + 1}` : ''}`); });
  const ramH = 60 + 30 * rows.length, ramBottom = 270;
  nodes.ram = { label: ramD.label || 'RAM', kind: 'ram', x: nodes.cpu.x, y: ramBottom + ramH / 2, w: nodes.cpu.w, h: ramH, bytes: ramD.bytes,
    visible_bytes: ramD.visible_bytes || ramD.bytes, type: ramD.type || 'RAM', rows, igpu_bytes: ramD.igpu_bytes || 0, specs: ramD.specs || [] };
  const C = chans.length, ram = nodes.ram;
  const step = Math.min(25, (ramBottom - 12 - (iodTop + 75)) / Math.max(1, C - 1));
  const ddrIds = chans.map((c, i) => {
    const ex = IOD.x + (i - (C - 1) / 2) * Math.min(60, (IOD.w - 40) / Math.max(1, C - 1)), ey = iodTop + 75 + i * step;
    const rx = ram.x + (i - (C - 1) / 2) * (C > 2 ? ram.w / (C + 0.5) : 120);
    const mid = (ey + ramBottom) / 2;
    const id = `ddr-${(c.id || LETTERS[i]).toLowerCase()}`;
    const link = { id, a: 'iod', b: 'ram', label: c.label || `${ram.type} ${LETTERS[i]}`, gbps: c.gbps || 25, kind: 'ddr', w: 8, path: [[ex, iodTop], [ex, ey], [rx, ey], [rx, ramBottom]], conf: c.conf || 'spec',
      labelAt: i < C / 2 ? [rx - 12, Math.round(mid) + 1, 'r'] : [rx + 12, Math.round(mid), 'l'] };
    if (c.note) link.note = c.note;
    links.push(link);
    return id;
  });
  // ---- GPUs: cards to the right of the CPU; more GPUs stack upwards (below the first one is where a chipset's
  // drives go), each linked from the I/O die's right edge a little higher than the one before
  const up = Math.min(40, (iodTop - 45) / Math.max(1, (d.gpus || []).length - 1)); // exits on the I/O die's right edge
  const gpus = (d.gpus || []).map((g, k) => {
    const id = k === 0 ? 'gpu' : `gpu${k}`, dieId = k === 0 ? 'die' : `die${k}`, memId = k === 0 ? 'vram' : `vram${k}`;
    const gx = right + 290 + 235, gy = 40 + 380 * k;
    const die = g.die || {}, mem = g.memory;
    nodes[id] = { label: g.label || 'GPU', kind: 'gpu', x: gx, y: gy, w: 470, h: 320, specs: g.specs || [], switch: g.switch || null, memory: memId, die: dieId };
    nodes[dieId] = { label: die.label || 'GPU die', kind: 'die', parent: id, x: gx, y: gy, w: 130, h: 130, cus: die.units || 64, shader_engines: die.groups || 4,
      unit: die.unit || 'CU', group_label: die.group_label || 'SE', detail: die.detail || null, l2: die.l2 || null, cache: die.cache || null,
      fp32_tflops: die.fp32_tflops || null };
    if (die.note) nodes[dieId].note = die.note;
    nodes[memId] = { label: mem.label || 'VRAM', kind: 'vram', parent: id, x: gx, y: gy, w: 470, h: 320, bytes: mem.bytes, visible_bytes: mem.visible_bytes || mem.bytes,
      chips: mem.chips || 8, chip_label: mem.chip_label || `${mem.type || 'VRAM'} chip`, chip_detail: mem.chip_detail || '', type: mem.type || 'VRAM', specs: mem.specs || [] };
    const host = pcie(g.link || { gen: 4, lanes: 16 }, 'device');
    const linkId = k === 0 ? 'pcie-gpu' : `pcie-gpu${k}`;
    const path = k === 0 ? [[iodRight, 40], [gx - 65, 40]]
      : [[iodRight, 40 + up * k], [gx - 275 + 20 * k, 40 + up * k], [gx - 275 + 20 * k, gy], [gx - 65, gy]];
    links.push({ id: linkId, a: 'iod', b: id, ...host, path });
    const ml = mem.link || {};
    const gddr = { id: k === 0 ? 'gddr' : `gddr${k}`, a: dieId, b: memId, label: ml.label || `${mem.type || 'VRAM'}${mem.bus_bits ? ` ${mem.bus_bits}-bit` : ''}`,
      gbps: ml.gbps || mem.gbps || 400, kind: 'gddr', w: 10, internal: true, gpu: id, conf: ml.conf || 'spec' };
    if (ml.note) gddr.note = ml.note;
    links.push(gddr);
    return { id, dieId, memId, linkId, gddrId: gddr.id };
  });
  // ---- chipsets: a chain under the I/O die (depth = hops from the CPU)
  const csD = d.chipsets || [];
  const csById = Object.fromEntries(csD.map((c) => [c.id, c]));
  const depth = (c) => (c.uplink.to === 'cpu' ? 0 : depth(csById[c.uplink.to]) + 1);
  const atDepth = {};
  for (const c of csD) {
    const dp = depth(c), slot = (atDepth[dp] = (atDepth[dp] || 0) + 1) - 1;
    nodes[c.id] = { label: c.label || c.id, kind: 'chipset', x: IOD.x + slot * 260, y: -230 - 140 * dp, w: 220, h: 64, short: c.short || c.label, extras: c.extras || null, specs: c.specs || [] };
  }
  for (const c of csD) {
    const n = nodes[c.id], up = c.uplink.to === 'cpu' ? null : nodes[c.uplink.to];
    let path;
    if (!up) {
      // the first chipset hangs straight under the I/O die; another one on the CPU leaves the die further right
      const slot = Math.round((n.x - IOD.x) / 260), x0 = IOD.x + 30 * slot;
      path = slot ? [[x0, cpuBottom], [x0, -150 + 10 * slot], [n.x, -150 + 10 * slot], [n.x, n.y + n.h / 2]] : [[n.x, cpuBottom], [n.x, n.y + n.h / 2]];
    } else {
      path = [[n.x, up.y - up.h / 2], [n.x, n.y + n.h / 2]];
      if (up.x !== n.x) path = [[up.x, up.y - up.h / 2], [up.x, (up.y - up.h / 2 + n.y + n.h / 2) / 2], [n.x, (up.y - up.h / 2 + n.y + n.h / 2) / 2], [n.x, n.y + n.h / 2]];
    }
    links.push({ id: `pcie-${c.id}`, a: c.uplink.to === 'cpu' ? 'iod' : c.uplink.to, b: c.id, ...pcie(c.uplink, 'uplink'), path: clean(path) });
  }
  // ---- drives and slots: on the CPU's own lanes (a row to the left), under the deepest chipset (a row below it),
  // or on another chipset (a row to its right). Paths are staggered so they never cross.
  const deepest = csD.length ? csD.reduce((a, c) => (depth(c) >= depth(a) ? c : a)).id : null;
  const devs = [...(d.storage || []).map((s) => ({ ...s, _kind: s.type && s.type !== 'nvme' ? 'disk' : 'nvme' })), ...(d.slots || []).map((s) => ({ ...s, _kind: 'slot' }))];
  const groups = {};
  for (const x of devs) { const on = x.on || deepest || 'cpu'; (groups[on] = groups[on] || []).push(x); }
  const cpuChipset = csD.some((c) => c.uplink.to === 'cpu');
  for (const [on, list] of Object.entries(groups)) {
    const n = list.length;
    list.forEach((x, j) => {
      const slot = x._kind === 'slot', w = slot ? 150 : 210, h = slot ? 56 : 70;
      let px, py, path, labelAt = null;
      if (on === 'cpu') {
        const lo = iodLeft + 16, hi = cpuChipset ? IOD.x - 27 : iodRight - 30;
        const drives = list.filter((d) => d._kind !== 'slot'), slots = list.filter((d) => d._kind === 'slot');
        if (slot) {
          // an empty slot keeps the row to the lower left, the nearest first; a further one leaves the I/O die
          // further left and runs higher. With drives on these lanes too, the slots' lines leave to the right of
          // the drives' lines and stay under them
          const i = slots.indexOf(x), m = slots.length, k = drives.length;
          // the lines leave the die's bottom edge evenly spread: the drives' (when they leave from there too) on
          // the left, then the slots', the nearest slot last
          const x0 = k ? lo + ((hi - lo) * (k + m - 1 - i)) / (k + m - 1) : m === 1 ? IOD.x - 47 : hi - ((hi - lo) * i) / (m - 1);
          const ey = k ? -160 + Math.min(12, 25 / Math.max(1, m - 1)) * i : -140 + Math.min(16, 60 / Math.max(1, m - 1)) * i;
          px = IOD.x - 305 - 240 * i; py = -230;
          path = [[x0, cpuBottom], [x0, ey], [px, ey], [px, py + h / 2]];
          labelAt = [Math.trunc((x0 + px) / 2), ey + 12, 'c'];
        } else {
          // a drive sits beside the CPU, level with its top: clear of the lower left corner, where the step card
          // opens over the map
          const i = drives.indexOf(x), k = drives.length, all = k + slots.length;
          px = left - 60 - w / 2 - 240 * i; py = cpuTop - h / 2;
          // its line leaves the I/O die's top edge, left of the memory channels' ports, runs over the CPU and
          // drops into the drive: the whole path stays in the upper half of the map. The nearest drive leaves
          // furthest left and runs lowest; a further one leaves to its right and runs higher, so no two cross
          const ex0 = IOD.x - ((C - 1) / 2) * Math.min(60, (IOD.w - 40) / Math.max(1, C - 1)); // the first channel's port
          const umc = Math.min(34, (IOD.w - 40) / Math.max(1, C - 1) - 4), xa = iodLeft + 14;
          if (k <= 3 && xa + 14 * (k - 1) <= ex0 - umc / 2 - 14) {
            const x0 = xa + 14 * i, ey = cpuTop + 16 + Math.min(10, 24 / Math.max(1, k - 1)) * i;
            path = [[x0, iodTop], [x0, ey], [px, ey], [px, py + h / 2]];
            labelAt = [Math.trunc((px + left) / 2), ey + 12, 'c'];
          } else {
            // no room on the top edge (more memory channels, or more drives): from the bottom edge, under the
            // CPU, and up into the drive. The nearest drive leaves furthest left and runs highest; a further one
            // leaves to its right and runs lower
            const top = cpuBottom - 22, step = Math.min(12, (top + 128) / Math.max(1, k - 1));
            const x0 = all === 1 ? IOD.x - 47 : lo + ((hi - lo) * i) / (all - 1), ey = top - step * i;
            path = [[x0, cpuBottom], [x0, ey], [px, ey], [px, py - h / 2]];
            labelAt = [Math.trunc((x0 + px) / 2), ey - 13, 'c'];
          }
        }
      } else if (on === deepest) {
        // the outer paths turn higher than the inner ones
        const cs = nodes[on], spacing = n === 2 ? 480 : 240, c = (n - 1) / 2;
        px = cs.x + (j - c) * spacing; py = cs.y - 150;
        const x0 = cs.x + (j - c) * Math.min(120, (cs.w - 40) / Math.max(1, n - 1)), ey = cs.y - cs.h / 2 - 38 - 12 * (c - Math.abs(j - c));
        path = [[x0, cs.y - cs.h / 2], [x0, ey], [px, ey], [px, py + h / 2]];
      } else {
        // a column right of the chipset, far enough for the first link's label (names of side-by-side drives ran
        // into each other): the first drive straight across, each next one a row lower, its path leaving the
        // chipset's right edge lower and turning down closer to it than the one before, so none cross. Link labels
        // go under their line: the chipset's name, at the top of its card, can reach past the card
        const cs = nodes[on], edge = cs.x + cs.w / 2;
        px = cs.x + 470; py = cs.y - 95 * j;
        if (j === 0) {
          path = [[edge, py], [px - w / 2, py]];
          labelAt = [Math.trunc((edge + px - w / 2) / 2), py - 13, 'c'];
        } else {
          const ey = cs.y - 10 - 8 * (j - 1), xd = edge + 40 - 12 * (j - 1);
          path = [[edge, ey], [xd, ey], [xd, py], [px - w / 2, py]];
          labelAt = [Math.trunc((xd + px - w / 2) / 2), py - 13, 'c'];
        }
      }
      nodes[x.id] = { label: x.label || x.id, kind: x._kind, x: px, y: py, w, h, short: x.short || x.label || x.id, specs: x.specs || [] };
      if (slot) { nodes[x.id].empty = true; nodes[x.id].detail = x.detail || null; } else { nodes[x.id].bytes = x.bytes; if (x.models) nodes[x.id].models = true; if (x.read_gbps) { nodes[x.id].read_gbps = x.read_gbps; nodes[x.id].read_conf = x.read_conf || 'given'; } }
      const link = { id: `pcie-${x.id}`, a: on === 'cpu' ? 'iod' : on, b: x.id, ...pcie(x.link, 'device'), path: clean(path) };
      if (slot) link.dashed = true;
      if (labelAt) link.labelAt = labelAt;
      links.push(link);
    });
  }
  // ---- transfer routes ("ddr" means every memory channel at once)
  const chainTo = (on) => { const ups = []; let cur = on; while (cur && cur !== 'cpu' && csById[cur]) { ups.push(`pcie-${cur}`); cur = csById[cur].uplink.to; } return ups; };
  for (const s of d.storage || []) {
    routes[`${s.id}>ram`] = [`pcie-${s.id}`, ...chainTo(s.on || deepest || 'cpu'), 'ddr'];
    routes[`ram>${s.id}`] = [...routes[`${s.id}>ram`]].reverse();
  }
  routes['ram>cpu'] = ['ddr', 'if'];
  routes['cpu>ram'] = ['if', 'ddr'];
  if (gpus.length) {
    Object.assign(routes, {
      'ram>vram': ['ddr', 'pcie-gpu', 'gddr'], 'vram>ram': ['gddr', 'pcie-gpu', 'ddr'], 'vram>gpu': ['gddr'], 'gpu>vram': ['gddr'],
      'gpu>cpu': ['pcie-gpu', 'ddr', 'if'], 'cpu>gpu': ['if', 'ddr', 'pcie-gpu'],
    });
    // another GPU has its own host link and memory bus. What goes from one card to the other passes the I/O die:
    // the copy goes through host memory, the cards do not talk to each other directly
    for (const g of gpus.slice(1)) {
      Object.assign(routes, {
        [`ram>${g.memId}`]: ['ddr', g.linkId, g.gddrId], [`${g.memId}>ram`]: [g.gddrId, g.linkId, 'ddr'],
        [`${g.memId}>${g.id}`]: [g.gddrId], [`${g.id}>${g.memId}`]: [g.gddrId],
        [`gpu>${g.id}`]: ['pcie-gpu', g.linkId], [`${g.id}>gpu`]: [g.linkId, 'pcie-gpu'],
        [`${g.id}>cpu`]: [g.linkId, 'ddr', 'if'], [`cpu>${g.id}`]: ['if', 'ddr', g.linkId],
      });
    }
  }
  // ---- what the engine and the timeline need
  const storage = (d.storage || []).map((s) => s.id);
  const memories = { ram: { tile: tileFor(ram.bytes, 1200), label: 'RAM' } };
  if (gpus.length) memories.vram = { tile: tileFor(nodes.vram.bytes, 1200), label: 'VRAM' };
  gpus.slice(1).forEach((g, k) => { memories[g.memId] = { tile: tileFor(nodes[g.memId].bytes, 1200), label: `VRAM ${k + 2}` }; });
  for (const s of d.storage || []) memories[s.id] = { tile: tileFor(s.bytes, 600), label: s.short || s.label || s.id };
  const allNvme = (d.storage || []).every((s) => /nvme/i.test(`${s.id} ${s.label || ''}`) || (s.link && s.link.gen));
  const lanes = [
    storage.length ? { id: 'disk', label: allNvme ? 'NVMe' : 'Drives', links: storage.map((s) => `pcie-${s}`) } : null,
    csD.length ? { id: 'chipset', label: `Chipset ×${pcie(csD[0].uplink).lanes}`, links: csD.map((c) => `pcie-${c.id}`) } : null,
    { id: 'ddr', label: ram.type, links: ddrIds },
    { id: 'cpu', label: 'CPU', units: ['cpu'] },
    gpus.length ? { id: 'pcie', label: links.find((l) => l.id === 'pcie-gpu').label, links: ['pcie-gpu'] } : null,
    gpus.length ? { id: 'gpu', label: 'GPU', units: ['gpu'] } : null,
    gpus.length ? { id: 'gddr', label: nodes.vram.type, links: ['gddr'] } : null,
    // every further GPU: its host link, the card, its memory bus
    ...gpus.slice(1).flatMap((g, k) => [
      { id: `pcie${k + 1}`, label: links.find((l) => l.id === g.linkId).label, links: [g.linkId] },
      { id: g.id, label: `GPU ${k + 2}`, units: [g.id] },
      { id: `gddr${k + 1}`, label: `${nodes[g.memId].type} · ${k + 2}`, links: [g.gddrId] },
    ]),
    { id: 'mem', label: 'Allocations', ops: ['alloc', 'free'] },
  ].filter(Boolean);
  const places = { cpu: 'ccd', ram: 'ram' };
  if (gpus.length) Object.assign(places, { gpu: 'gpu', vram: 'vram' });
  for (const g of gpus.slice(1)) Object.assign(places, { [g.id]: g.id, [g.memId]: g.memId });
  for (const s of storage) places[s] = s;
  const aliases = Object.fromEntries(gpus.map((g) => [g.dieId, g.id]));
  const modelsDrive = ((d.storage || []).find((s) => s.models) || (d.storage || [])[0] || {}).id || null;
  return {
    schema: 'tensor-transit/machine/1', id: d.id, name: d.name || d.id, summary: d.summary || nodes.cpu.label, board: d.board || null, note: d.note || '',
    nodes, links, routes, places, aliases, memories, lanes, ddr: ddrIds, gpus: gpus.map((g) => g.id), storage, chipsets: csD.map((c) => c.id), modelsDrive, desc: d,
  };
}

// ---------------------------------------------------------------- two or more CPUs, PCIe switches
// A server. `cpus` lists the sockets (the first is `cpu`, then `cpu1`...), each with its dies and its own memory
// bank (`ram`: bytes, `channels` as a count or a list, `channel` for what one channel carries, and `read_gbps`
// when a measured or published read figure exists). `switches` are PCIe switches: each hangs off a CPU (`on`)
// through an `uplink`, and GPUs and drives name the switch they sit behind (`on`). A drive may also sit on a
// CPU's own lanes. `interconnect` is the link between the sockets.
//
// What a scenario calls `cpu` and `ram` is the first socket and its memory: an inference server is pinned to one
// socket, the one its first GPU hangs off. Data for a card or from a drive behind the other socket's switches
// crosses the link between the sockets, and its route says so.
function checkServer(d) {
  if (!d.id) return 'a machine needs an id';
  const cpuIds = d.cpus.map((c, i) => c.id || (i ? `cpu${i}` : 'cpu'));
  if (cpuIds[0] !== 'cpu') return 'the first CPU must have the id "cpu"';
  for (const c of d.cpus) if (!c.ram || !c.ram.bytes) return `CPU ${c.label || c.id}: ram.bytes is missing (each CPU of a multi-CPU machine has its own memory bank)`;
  const hubs = d.switches || [];
  if (d.chipsets && d.chipsets.length) return 'a machine with several CPUs takes "switches", not "chipsets"';
  for (const h of hubs) if (!h.id || !cpuIds.includes(h.on) || !h.uplink) return `switch ${h.id || '?'}: needs an id, an uplink and "on" naming a CPU (${cpuIds.join(', ')})`;
  const hubIds = hubs.map((h) => h.id);
  for (const g of d.gpus || []) {
    if (!g.memory || !g.memory.bytes) return `GPU ${g.label || g.id}: memory.bytes is missing`;
    if (!hubIds.includes(g.on)) return `GPU ${g.label || g.id}: "on" must name a PCIe switch (${hubIds.join(', ') || 'none is described'})`;
  }
  for (const s of d.storage || []) {
    if (!s.id || !s.bytes) return `a drive needs an id and bytes (${s.label || s.id || '?'})`;
    if (!hubIds.includes(s.on) && !cpuIds.includes(s.on)) return `${s.id}: "on" must name a PCIe switch or a CPU`;
  }
  if ((d.slots || []).length) return 'empty slots are not drawn on a machine with several CPUs yet: leave "slots" out';
  return null;
}

function compileServer(d) {
  const nodes = {}, links = [], routes = {};
  const cpus = d.cpus.map((c, i) => ({ ...c, id: c.id || (i ? `cpu${i}` : 'cpu') }));
  const hubsD = d.switches || [];
  const sfx = (i) => (i ? String(i) : '');
  const cpuIndex = Object.fromEntries(cpus.map((c, i) => [c.id, i]));
  // ---- columns: one per switch, grouped under their CPU in the order given
  const COLW = 640, SW = { w: 300, h: 64, y: 0 }, GPU = { w: 470, h: 320 }, DRV = { w: 210, h: 70 };
  const cols = [];
  cpus.forEach((c) => { for (const h of hubsD) if (h.on === c.id) cols.push(h); });
  const xCol = (i) => (i - (cols.length - 1) / 2) * COLW;
  const colOf = Object.fromEntries(cols.map((h, i) => [h.id, i]));
  // a CPU sits over the middle of its switches (or where its place in the row puts it, without any)
  const cpuX = cpus.map((c, i) => {
    const mine = cols.map((h, k) => (h.on === c.id ? xCol(k) : null)).filter((x) => x != null);
    return mine.length ? (Math.min(...mine) + Math.max(...mine)) / 2 : (i - (cpus.length - 1) / 2) * 2 * COLW;
  });
  // ---- CPUs: the I/O die in the middle, the core dies stacked on both sides of it (as many rows as it takes),
  // with a wider gap at mid height where the link between the sockets passes
  const IOD_W = 150, CCD_W = 150, CCD_H = 38, GAP = 6, SIDE = 40, PASS = 8;
  const swTop = SW.y + SW.h / 2, swBottom = SW.y - SW.h / 2;
  const cpuBottom = swTop + 96;
  const geo = cpus.map((c, i) => {
    const ccds = c.ccds && c.ccds.length ? c.ccds
      : Array.from({ length: (c.ccd && c.ccd.count) || 1 }, (_, k) => ({ ...(c.ccd || {}), label: `${(c.ccd && c.ccd.label) || 'CCD'} ${k}` }));
    const rows = Math.ceil(ccds.length / 2);
    const stackH = rows * CCD_H + (rows - 1) * GAP + PASS;
    const iodH = Math.max(190, stackH);
    return { ccds, rows, iodH, x: cpuX[i] };
  });
  const iodH = Math.max(...geo.map((g) => g.iodH));
  const iodY = cpuBottom + 14 + iodH / 2, iodTop = iodY + iodH / 2, iodBottom = iodY - iodH / 2;
  const cpuTop = iodTop + 30, cpuW = IOD_W + 2 * (SIDE + CCD_W) + 28, cpuH = cpuTop - cpuBottom;
  // the gap the socket link runs through: under the upper half of the rows
  const passY = (rows) => { const top = iodY + (rows * CCD_H + (rows - 1) * GAP + PASS) / 2, upper = Math.ceil(rows / 2); return top - upper * CCD_H - (upper - 1) * GAP - (GAP + PASS) / 2; };
  const ddrOf = [];
  cpus.forEach((c, i) => {
    const G = geo[i], cx = G.x, id = c.id, iodId = `iod${sfx(i)}`, ramId = `ram${sfx(i)}`;
    nodes[id] = { label: c.label || 'CPU', kind: 'cpu', x: cx, y: (cpuTop + cpuBottom) / 2, w: cpuW, h: cpuH, short: c.short || `CPU ${i}`, fit: true, iod: iodId, ram: ramId, specs: c.specs || [] };
    const iodD = c.iod || {};
    nodes[iodId] = { label: iodD.label || 'I/O die', kind: 'iod', parent: id, x: cx, y: iodY, w: IOD_W, h: iodH, detail: iodD.detail || `${iodD.label || 'I/O die'}: memory controllers and PCIe`, igpu: iodD.igpu || null };
    const iodLeft = cx - IOD_W / 2, iodRight = cx + IOD_W / 2;
    // core dies: the first half down the left side, the second half down the right side
    const top = iodY + (G.rows * CCD_H + (G.rows - 1) * GAP + PASS) / 2, upper = Math.ceil(G.rows / 2);
    const rowY = (r) => top - CCD_H / 2 - r * (CCD_H + GAP) - (r >= upper ? PASS : 0);
    const fab = c.fabric || {};
    G.ccds.forEach((cd, k) => {
      const left = k < G.rows, r = left ? k : k - G.rows;
      const ccdId = i ? `${id}-ccd${k}` : k ? `ccd${k}` : 'ccd';
      const x = left ? iodLeft - SIDE - CCD_W / 2 : iodRight + SIDE + CCD_W / 2, y = rowY(r);
      nodes[ccdId] = { label: cd.label || 'CCD', kind: 'ccd', parent: id, x, y, w: CCD_W, h: CCD_H, cores: cd.cores || 8, l3_mb: cd.l3_mb || null, flat: true,
        detail: cd.detail || `${cd.label || 'CCD'}: ${cd.cores || 8} cores${cd.l3_mb ? `, ${cd.l3_mb} MB L3` : ''}` };
      const link = { id: i ? `${id}-if${k}` : k ? `if${k}` : 'if', a: ccdId, b: iodId, label: fab.label || 'Infinity Fabric', gbps: fab.gbps || 64, kind: 'fabric', w: 3, conf: fab.conf || 'assumed',
        labelFocus: id, path: left ? [[x + CCD_W / 2, y], [iodLeft, y]] : [[x - CCD_W / 2, y], [iodRight, y]] };
      if (fab.note) link.note = fab.note;
      if (k === 0) link.labelAt = [Math.round(cx), Math.round(iodY - 30), 'c']; else link.nolabel = true; // one caption, inside the I/O die
      links.push(link);
    });
    // memory bank above the CPU: one stick per DIMM, one link per channel fanning out from the I/O die's top edge
    const ramD = c.ram;
    const chans = Array.isArray(ramD.channels) ? ramD.channels : Array.from({ length: ramD.channels || 2 }, () => ({ ...(ramD.channel || {}) }));
    const C = chans.length;
    const rows = [];
    chans.forEach((ch, k) => { for (let q = 0; q < (ch.dimms || 1); q++) rows.push(ch.dimm || ramD.dimm || `DIMM · channel ${LETTERS[k] || k}${(ch.dimms || 1) > 1 ? ` · ${q + 1}` : ''}`); });
    const pitch = 34, ramW = Math.max(300, Math.min(cpuW, rows.length * pitch + 40)), ramH = 190;
    const half = Math.ceil(C / 2), fan = 16 + 11 * Math.max(0, half - 1) + 20, ramBottom = cpuTop + fan;
    nodes[ramId] = { label: ramD.label || 'RAM', kind: 'ram', x: cx, y: ramBottom + ramH / 2, w: ramW, h: ramH, bytes: ramD.bytes, visible_bytes: ramD.visible_bytes || ramD.bytes,
      type: ramD.type || 'RAM', rows, sticks: true, short: ramD.short || (cpus.length > 1 ? `RAM ${i}` : 'RAM'), fit: true, igpu_bytes: ramD.igpu_bytes || 0, specs: ramD.specs || [] };
    if (ramD.read_gbps) { nodes[ramId].read_gbps = ramD.read_gbps; nodes[ramId].read_conf = ramD.read_conf || 'spec'; }
    const portStep = Math.min(60, (IOD_W - 40) / Math.max(1, C - 1));
    const ids = chans.map((ch, k) => {
      const ex = cx + (k - (C - 1) / 2) * portStep, rx = cx + (k - (C - 1) / 2) * pitch;
      // the outer channels turn lowest, the inner ones higher: no two cross
      const ey = cpuTop + 16 + 11 * Math.min(k, C - 1 - k);
      const lid = `ddr${i ? i + '-' : '-'}${(ch.id || LETTERS[k] || String(k)).toLowerCase()}`;
      const link = { id: lid, a: iodId, b: ramId, label: ch.label || `${ramD.type || 'RAM'} ${LETTERS[k] || k}`, gbps: ch.gbps || 25, kind: 'ddr', w: C > 4 ? 4 : 8, conf: ch.conf || 'spec',
        path: clean([[ex, iodTop], [ex, ey], [rx, ey], [rx, ramBottom]]) };
      if (ch.note) link.note = ch.note;
      // one caption for the bundle, beside its outermost line
      if (k === 0) { link.labelAt = [Math.round(rx - 12), Math.round((ey + ramBottom) / 2), 'r']; if (C > 2) link.labelText = `${C} × ${link.label.replace(/ [A-P0-9]+$/, '')} · ${fmt(link.gbps)} GB/s each`; link.labelFocus = id; } else link.nolabel = true;
      links.push(link);
      return lid;
    });
    ddrOf.push(ids);
  });
  // ---- the link between the sockets, through the middle gap of the core dies on its way
  const xl = d.interconnect || {};
  const xgmi = [];
  for (let i = 0; i + 1 < cpus.length; i++) {
    const y = passY(Math.max(geo[i].rows, geo[i + 1].rows)), x0 = geo[i].x + IOD_W / 2, x1 = geo[i + 1].x - IOD_W / 2;
    const id = `xgmi${sfx(i)}`;
    const link = { id, a: `iod${sfx(i)}`, b: `iod${sfx(i + 1)}`, label: xl.label || 'xGMI', gbps: xl.gbps || 64, kind: 'fabric', w: 8, conf: xl.conf || 'assumed', path: [[x0, y], [x1, y]],
      labelAt: [Math.round((geo[i].x + geo[i + 1].x) / 2), y + 16, 'c'], labelZoom: 0.45 };
    if (xl.note) link.note = xl.note;
    links.push(link);
    xgmi.push(id);
  }
  // ---- switches: a row under the CPUs; each uplink leaves its CPU's I/O die from the bottom edge
  cpus.forEach((c, i) => {
    const mine = cols.filter((h) => h.on === c.id), cx = geo[i].x;
    mine.forEach((h, j) => {
      const k = colOf[h.id], x = xCol(k);
      nodes[h.id] = { label: h.label || h.id, kind: 'switch', x, y: SW.y, w: SW.w, h: SW.h, short: h.short || h.label || h.id, fit: true, extras: h.extras || null, cpu: c.id, specs: h.specs || [] };
      const x0 = cx + (j - (mine.length - 1) / 2) * 40;
      // on each side of the CPU the outer switch turns higher than the inner one
      const side = mine.filter((o) => Math.sign(xCol(colOf[o.id]) - cx) === Math.sign(x - cx));
      const rank = side.map((o) => Math.abs(xCol(colOf[o.id]) - cx)).sort((a, b) => a - b).indexOf(Math.abs(x - cx));
      const ey = swTop + 26 + 14 * rank;
      links.push({ id: `pcie-${h.id}`, a: `iod${sfx(i)}`, b: h.id, ...pcie(h.uplink, 'uplink'), path: clean([[x0, iodBottom], [x0, ey], [x, ey], [x, swTop]]),
        labelAt: [Math.round(x + (x < cx ? -10 : 10)), Math.round((ey + swTop) / 2) - 1, x < cx ? 'r' : 'l'], labelZoom: 0.45 });
    });
  });
  // ---- GPUs and drives: in their switch's column. GPUs stack downwards, each fed by its own line down the
  // column's left side; the drives sit side by side under the last GPU, the left one fed from the left side and
  // the right one from the right side. A lower target takes a lane further out and turns nearer the switch, so
  // no two lines of a column cross.
  const gpuOrder = (d.gpus || []).map((g, k) => ({ ...g, _k: k, id: g.id || (k ? `gpu${k}` : 'gpu') }));
  const gpuIds = [];
  const gpuY = (r) => swBottom - 60 - GPU.h / 2 - r * (GPU.h + 40);
  const rowsIn = (hid) => gpuOrder.filter((g) => g.on === hid).length;
  const upOf = {}; // links from a device up to the first socket's I/O die
  const chainFrom = (hid) => { const ci = cpuIndex[hubsD.find((h) => h.id === hid).on]; return [`pcie-${hid}`, ...xgmi.slice(0, ci).reverse()]; };
  for (const g of gpuOrder) {
    const k = g._k, id = g.id, dieId = `die${sfx(k)}`, memId = `vram${sfx(k)}`;
    const col = colOf[g.on], x = xCol(col), r = gpuOrder.filter((o) => o.on === g.on && o._k < k).length, y = gpuY(r), n = rowsIn(g.on);
    const die = g.die || {}, mem = g.memory;
    const specs = [...(g.specs || [])];
    if (g.slot != null) specs.push(['Slot', `${g.slot}, behind ${lower(nodes[g.on].label)}`, g.slot_conf || 'spec']);
    nodes[id] = { label: g.label || 'GPU', kind: 'gpu', x, y, w: GPU.w, h: GPU.h, short: g.short || `GPU ${k + 1}`, fit: true, specs, switch: g.switch || null, memory: memId, die: dieId, on: g.on };
    nodes[dieId] = { label: die.label || 'GPU die', kind: 'die', parent: id, x, y, w: 130, h: 130, cus: die.units || 64, shader_engines: die.groups || 4,
      unit: die.unit || 'CU', group_label: die.group_label || 'SE', detail: die.detail || null, l2: die.l2 || null, cache: die.cache || null, fp32_tflops: die.fp32_tflops || null };
    if (die.note) nodes[dieId].note = die.note;
    nodes[memId] = { label: mem.label || 'VRAM', kind: 'vram', parent: id, x, y, w: GPU.w, h: GPU.h, bytes: mem.bytes, visible_bytes: mem.visible_bytes || mem.bytes,
      chips: mem.chips || 8, chip_label: mem.chip_label || `${mem.type || 'VRAM'} chip`, chip_detail: mem.chip_detail || '', type: mem.type || 'VRAM', specs: mem.specs || [] };
    const linkId = `pcie-gpu${sfx(k)}`;
    const sx = x - 50 - 18 * r, ey = swBottom - 14 - 15 * (n - 1 - r), lane = x - GPU.w / 2 - 20 - 17 * r;
    links.push({ id: linkId, a: g.on, b: id, ...pcie(g.link || { gen: 4, lanes: 16 }, 'device'), path: [[sx, swBottom], [sx, ey], [lane, ey], [lane, y], [x - 65, y]],
      labelAt: [Math.round(lane - 9), Math.round(y + 60 - 26 * r), 'r'], labelZoom: 0.55 });
    const ml = mem.link || {};
    const gddr = { id: `gddr${sfx(k)}`, a: dieId, b: memId, label: ml.label || `${mem.type || 'VRAM'}${mem.bus_bits ? ` ${mem.bus_bits}-bit` : ''}`, gbps: ml.gbps || mem.gbps || 400, kind: 'gddr', w: 10,
      internal: true, gpu: id, conf: ml.conf || 'spec' };
    if (ml.note) gddr.note = ml.note;
    links.push(gddr);
    upOf[id] = [linkId, ...chainFrom(g.on)];
    gpuIds.push({ id, dieId, memId, linkId, gddrId: gddr.id });
  }
  const stor = d.storage || [];
  const driveNode = (s, x, y) => {
    nodes[s.id] = { label: s.label || s.id, kind: s.type && s.type !== 'nvme' ? 'disk' : 'nvme', x, y, w: DRV.w, h: DRV.h, short: s.short || s.label || s.id, fit: true, bytes: s.bytes, specs: s.specs || [] };
    if (s.models) nodes[s.id].models = true;
    if (s.read_gbps) { nodes[s.id].read_gbps = s.read_gbps; nodes[s.id].read_conf = s.read_conf || 'given'; }
  };
  for (const h of cols) {
    const x = xCol(colOf[h.id]), n = rowsIn(h.id), mine = stor.filter((s) => s.on === h.id);
    const y0 = (n ? gpuY(n - 1) - GPU.h / 2 : swBottom - 20) - 40 - DRV.h / 2;
    mine.forEach((s, j) => {
      // pairs side by side, a further pair a row lower; within a pair the left drive is fed from the left
      const row = Math.floor(j / 2), left = j % 2 === 0, y = y0 - row * (DRV.h + 26);
      const px = x + (left ? -1 : 1) * (GPU.w / 2 - DRV.w / 2);
      driveNode(s, px, y);
      const depth = n + row, sgn = left ? -1 : 1;
      const sx = x + sgn * (50 + 18 * depth), ey = swBottom - 14 - 15 * Math.max(0, n - 1 - depth) + (depth >= n ? 9 - 5 * (depth - n) : 0);
      const lane = x + sgn * (GPU.w / 2 + 20 + 17 * depth), edge = px + sgn * DRV.w / 2;
      links.push({ id: `pcie-${s.id}`, a: h.id, b: s.id, ...pcie(s.link, 'device'), path: clean([[sx, swBottom], [sx, ey], [lane, ey], [lane, y], [edge, y]]),
        labelAt: [Math.round(lane + sgn * 9), Math.round(y + 14), left ? 'r' : 'l'], labelZoom: 0.55 });
      upOf[s.id] = [`pcie-${s.id}`, ...chainFrom(h.id)];
    });
  }
  // ---- drives on a CPU's own lanes: beside the first CPU on its left, beside the last on its right (in between,
  // on the left too), stacked from the CPU's top down. The top one takes the riser nearest the CPU.
  cpus.forEach((c, i) => {
    const mine = stor.filter((s) => s.on === c.id);
    if (!mine.length) return;
    const cx = geo[i].x, sgn = i === cpus.length - 1 && i > 0 ? 1 : -1, edgeX = cx + sgn * cpuW / 2;
    const gap = 44 + 12 * (mine.length - 1);
    mine.forEach((s, j) => {
      const px = edgeX + sgn * (gap + DRV.w / 2), py = cpuTop - DRV.h / 2 - j * (DRV.h + 16);
      driveNode(s, px, py);
      const x0 = cx + sgn * (IOD_W / 2 - 14 - 12 * (mine.length - 1 - j)), ey = cpuBottom - 12 - 8 * j, riser = edgeX + sgn * (18 + 12 * j);
      links.push({ id: `pcie-${s.id}`, a: `iod${sfx(i)}`, b: s.id, ...pcie(s.link, 'device'), path: clean([[x0, iodBottom], [x0, ey], [riser, ey], [riser, py], [px - sgn * DRV.w / 2, py]]),
        labelAt: [Math.round(px), Math.round(py - DRV.h / 2 - 12), 'c'], labelZoom: 0.45 });
      upOf[s.id] = [`pcie-${s.id}`, ...xgmi.slice(0, i).reverse()];
    });
  });
  // ---- transfer routes. "ddr" is every memory channel of the first socket, which is where `ram` is
  for (const s of stor) {
    routes[`${s.id}>ram`] = [...upOf[s.id], 'ddr'];
    routes[`ram>${s.id}`] = [...routes[`${s.id}>ram`]].reverse();
  }
  routes['ram>cpu'] = ['ddr', 'if'];
  routes['cpu>ram'] = ['if', 'ddr'];
  for (const g of gpuIds) {
    const up = upOf[g.id], down = [...up].reverse();
    Object.assign(routes, {
      [`ram>${g.memId}`]: ['ddr', ...down, g.gddrId], [`${g.memId}>ram`]: [g.gddrId, ...up, 'ddr'],
      [`${g.memId}>${g.id}`]: [g.gddrId], [`${g.id}>${g.memId}`]: [g.gddrId],
      [`${g.id}>cpu`]: [...up, 'ddr', 'if'], [`cpu>${g.id}`]: ['if', 'ddr', ...down],
    });
    // from the first card to another: up to the first socket and down again (the copy goes through host memory)
    if (g.id !== 'gpu' && upOf.gpu) { routes[`gpu>${g.id}`] = [...upOf.gpu, ...down]; routes[`${g.id}>gpu`] = [...up, ...[...upOf.gpu].reverse()]; }
  }
  // ---- what the engine and the timeline need
  const storage = stor.map((s) => s.id);
  const memories = {};
  cpus.forEach((c, i) => { memories[`ram${sfx(i)}`] = { tile: tileFor(nodes[`ram${sfx(i)}`].bytes, 1200), label: cpus.length > 1 ? `RAM · CPU ${i}` : 'RAM' }; });
  gpuIds.forEach((g, k) => { memories[g.memId] = { tile: tileFor(nodes[g.memId].bytes, 1200), label: k ? `VRAM ${k + 1}` : 'VRAM' }; });
  for (const s of stor) memories[s.id] = { tile: tileFor(s.bytes, 600), label: s.short || s.label || s.id };
  const L = Object.fromEntries(links.map((l) => [l.id, l]));
  const lanes = [
    storage.length ? { id: 'disk', label: stor.every((s) => !s.type || s.type === 'nvme') ? 'NVMe' : 'Drives', links: storage.map((s) => `pcie-${s}`) } : null,
    cols.length ? { id: 'switch', label: 'PCIe switches', links: [...cols.map((h) => `pcie-${h.id}`), ...xgmi] } : null,
    { id: 'ddr', label: nodes.ram.type, links: ddrOf[0] },
    { id: 'cpu', label: 'CPU', units: ['cpu'] },
    gpuIds.length ? { id: 'pcie', label: L['pcie-gpu'].label, links: ['pcie-gpu'] } : null,
    gpuIds.length ? { id: 'gpu', label: 'GPU', units: ['gpu'] } : null,
    gpuIds.length ? { id: 'gddr', label: nodes.vram.type, links: ['gddr'] } : null,
    // every further GPU: its host link, the card, its memory bus. With many cards the timeline keeps only the
    // lanes a scenario uses (`optional`)
    ...gpuIds.slice(1).flatMap((g, k) => [
      { id: `pcie${k + 1}`, label: L[g.linkId].label, links: [g.linkId], optional: gpuIds.length > 2 },
      { id: g.id, label: `GPU ${k + 2}`, units: [g.id], optional: gpuIds.length > 2 },
      { id: `gddr${k + 1}`, label: `${nodes[g.memId].type} · ${k + 2}`, links: [g.gddrId], optional: gpuIds.length > 2 },
    ]),
    { id: 'mem', label: 'Allocations', ops: ['alloc', 'free'] },
  ].filter(Boolean);
  const places = { cpu: 'ccd', ram: 'ram' };
  for (const g of gpuIds) Object.assign(places, { [g.id]: g.id, [g.memId]: g.memId });
  for (const s of storage) places[s] = s;
  const aliases = Object.fromEntries(gpuIds.map((g) => [g.dieId, g.id]));
  const modelsDrive = (stor.find((s) => s.models) || stor[0] || {}).id || null;
  return {
    schema: 'tensor-transit/machine/1', id: d.id, name: d.name || d.id, summary: d.summary || nodes.cpu.label, board: d.board || null, note: d.note || '',
    nodes, links, routes, places, aliases, memories, lanes, ddr: ddrOf[0], gpus: gpuIds.map((g) => g.id), storage, chipsets: [], switches: cols.map((h) => h.id),
    cpus: cpus.map((c) => c.id), modelsDrive, desc: d,
  };
}
const lower = (t) => t.charAt(0).toLowerCase() + t.slice(1);
const fmt = (v) => (v >= 10 ? v.toFixed(v % 1 ? 1 : 0) : v.toFixed(1));

// The figures the planner scales its calibration by: effective RAM read bandwidth (a measured channel figure as
// is, a spec figure at 70 %), the first GPU's memory bandwidth and host link, its FP32 rate and the models drive's
// read speed (as given, else half its narrowest link, which is about what the bundled machine's drives reach:
// 2.0 of 3.9 GB/s on a chipset slot, 8.5 of 15.8 GB/s on the CPU's own lanes).
export function figures(m) {
  const L = Object.fromEntries(m.links.map((l) => [l.id, l]));
  const ddr = (m.ddr || []).map((id) => L[id]).filter(Boolean);
  const spec = ddr.reduce((a, l) => a + l.gbps, 0);
  const measured = ddr.length > 0 && ddr.every((l) => l.conf === 'measured');
  const drive = m.modelsDrive ? m.nodes[m.modelsDrive] : null;
  const hops = drive ? (m.routes[`${m.modelsDrive}>ram`] || []).filter((h) => h !== 'ddr' && L[h]).map((h) => L[h].gbps) : [];
  // a memory bank may state what it really delivers to readers (a measurement, or a published one for the same
  // processors); otherwise a measured channel figure as is, and a spec figure at 70 %
  const stated = m.nodes.ram && m.nodes.ram.read_gbps ? m.nodes.ram : null;
  return {
    ram_gbps: stated ? stated.read_gbps : measured ? spec : spec * 0.7, ram_conf: stated ? stated.read_conf || 'spec' : measured ? 'measured' : 'assumed',
    gddr_gbps: L.gddr ? L.gddr.gbps : 0, pcie_gbps: L['pcie-gpu'] ? L['pcie-gpu'].gbps : 0,
    // a second GPU, when there is one: its memory bandwidth and host link
    gddr2_gbps: L.gddr1 ? L.gddr1.gbps : 0, pcie2_gbps: L['pcie-gpu1'] ? L['pcie-gpu1'].gbps : 0,
    fp32_tflops: (m.nodes.die && m.nodes.die.fp32_tflops) || null,
    disk_gbps: drive && drive.read_gbps ? drive.read_gbps : hops.length ? Math.min(...hops) * 0.5 : null,
    disk_conf: drive && drive.read_gbps ? drive.read_conf || 'given' : 'assumed',
  };
}
