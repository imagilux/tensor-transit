// Machines. A compact description (tensor-transit/machine/2: CPU dies and cores, memory channels, GPUs with
// their memory and host link, chipsets, drives and slots, and what each hangs off) is compiled into the model
// the map, the engine and the planner use: nodes with positions, links with drawn paths, transfer routes,
// timeline lanes and memory maps. The layout is a template (RAM above the CPU, GPUs to the right, the chipset
// chain under the I/O die, drives under their chipset, a drive on the CPU's own lanes beside the CPU and an empty
// slot on them lower left), so a description needs no coordinates. No DOM: tools run this in Node.

const PCIE_LANE_GBPS = { 1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563 };
const LETTERS = 'ABCDEFGH';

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

export function checkMachine(d) {
  if (!d || typeof d !== 'object') return 'not a JSON object';
  if (d.schema !== 'tensor-transit/machine/2') return 'not a tensor-transit/machine/2 file';
  if (!d.id || !d.cpu || !d.ram) return 'a machine needs an id, a cpu and ram';
  if (!d.ram.bytes) return 'ram.bytes is missing';
  for (const g of d.gpus || []) if (!g.memory || !g.memory.bytes) return `GPU ${g.label || g.id}: memory.bytes is missing`;
  for (const s of d.storage || []) if (!s.id || !s.bytes) return `a drive needs an id and bytes (${s.label || s.id || '?'})`;
  const ids = new Set(['cpu', ...(d.chipsets || []).map((c) => c.id)]);
  for (const c of d.chipsets || []) if (!c.id || !c.uplink || !ids.has(c.uplink.to)) return `chipset ${c.id || '?'}: uplink.to must be "cpu" or another chipset`;
  for (const x of [...(d.storage || []), ...(d.slots || [])]) if (x.on && !ids.has(x.on)) return `${x.id}: "on" must be "cpu" or a chipset id`;
  return null;
}

export function compileMachine(d) {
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
  return {
    ram_gbps: measured ? spec : spec * 0.7, ram_conf: measured ? 'measured' : 'assumed',
    gddr_gbps: L.gddr ? L.gddr.gbps : 0, pcie_gbps: L['pcie-gpu'] ? L['pcie-gpu'].gbps : 0,
    // a second GPU, when there is one: its memory bandwidth and host link
    gddr2_gbps: L.gddr1 ? L.gddr1.gbps : 0, pcie2_gbps: L['pcie-gpu1'] ? L['pcie-gpu1'].gbps : 0,
    fp32_tflops: (m.nodes.die && m.nodes.die.fp32_tflops) || null,
    disk_gbps: drive && drive.read_gbps ? drive.read_gbps : hops.length ? Math.min(...hops) * 0.5 : null,
    disk_conf: drive && drive.read_gbps ? drive.read_conf || 'given' : 'assumed',
  };
}
