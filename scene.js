// The machine drawn with three.js in 2D (orthographic): cards, buses, die and core detail on zoom,
// memory maps as tiles, and packets riding the buses for every active transfer.
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';
import { KIND_TOKEN, fmtBytes, fmtRate } from './sim.js';

const TAU = Math.PI * 2;
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim() || '#888888';

// A rectangle centred on the origin. Hermes draws square corners, so every shape on the map uses r = 0; a
// radius still rounds the corners if one is ever passed.
function shapeRR(w, h, r = 0) {
  const s = new THREE.Shape();
  const x = -w / 2, y = -h / 2;
  r = Math.max(0, Math.min(r, w / 2, h / 2));
  if (r === 0) { s.moveTo(x, y); s.lineTo(x + w, y); s.lineTo(x + w, y + h); s.lineTo(x, y + h); s.lineTo(x, y); return s; }
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y); s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r); s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h); s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r); s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

function stripGeo(pts, w, caps = true) {
  const pos = [], idx = [], half = w / 2;
  for (let i = 0; i < pts.length - 1; i++) {
    const [x0, y0] = pts[i], [x1, y1] = pts[i + 1];
    const L = Math.hypot(x1 - x0, y1 - y0) || 1;
    const nx = -(y1 - y0) / L * half, ny = (x1 - x0) / L * half;
    const b = pos.length / 3;
    pos.push(x0 + nx, y0 + ny, 0, x0 - nx, y0 - ny, 0, x1 + nx, y1 + ny, 0, x1 - nx, y1 - ny, 0);
    idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2);
  }
  if (caps) {
    for (const [x, y] of pts) {
      const b = pos.length / 3, seg = 14;
      pos.push(x, y, 0);
      for (let k = 0; k <= seg; k++) { const a = (k / seg) * TAU; pos.push(x + Math.cos(a) * half, y + Math.sin(a) * half, 0); }
      for (let k = 1; k <= seg; k++) idx.push(b, b + k, b + k + 1);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  return g;
}

function measure(pts) {
  const acc = [0];
  for (let i = 1; i < pts.length; i++) acc.push(acc[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  return { pts, acc, len: acc[acc.length - 1] || 1 };
}
function pointAt(P, s) {
  const d = Math.max(0, Math.min(1, s)) * P.len;
  let i = 1;
  while (i < P.acc.length - 1 && P.acc[i] < d) i++;
  const a = P.acc[i - 1], b = P.acc[i];
  const f = b > a ? (d - a) / (b - a) : 0;
  const [x0, y0] = P.pts[i - 1], [x1, y1] = P.pts[i];
  return [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f];
}
function dashes(pts, on, off) {
  const P = measure(pts), out = [];
  for (let d = 0; d < P.len; d += on + off) {
    const a = pointAt(P, d / P.len), b = pointAt(P, Math.min(P.len, d + on) / P.len);
    out.push([a, b]);
  }
  return out;
}
function distToPath(pts, x, y) {
  let best = Infinity;
  for (let i = 0; i < pts.length - 1; i++) {
    const [x0, y0] = pts[i], [x1, y1] = pts[i + 1];
    const dx = x1 - x0, dy = y1 - y0, L2 = dx * dx + dy * dy || 1;
    const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / L2));
    best = Math.min(best, Math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)));
  }
  return best;
}

export class Scene {
  constructor({ host, labels, machine, onSelect, onHover }) {
    this.host = host; this.labelsHost = labels; this.m = machine;
    this.onSelect = onSelect; this.onHover = onHover;
    this.nodes = machine.nodes;
    this.links = Object.fromEntries(machine.links.map((l) => [l.id, l]));
    // No multisampling: on the integrated GPU's Mesa driver, multisampled buffers are the likeliest source of
    // blocky garbage flashes. Edges are smoothed by drawing at 1.5x or more instead (supersampling).
    this.renderer = new THREE.WebGLRenderer({ antialias: false });
    this.renderer.setPixelRatio(Math.min(2, Math.max(1.5, window.devicePixelRatio || 1)));
    host.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, -100, 100);
    this.camera.position.z = 10;
    this.view = { x: 15, y: -82, zoom: 0.6 };
    this.tween = null;
    this.vclock = 0; this.dirty = true; this.settling = false; this.camKey = ''; this.stKey = '';
    this.mats = [];
    this.labels = [];
    this.hits = [];
    this.focus = 'system';
    this.picking = false;
    this.order = 0;
    this.layers = { base: new THREE.Group(), links: new THREE.Group(), detail: new THREE.Group(), maps: new THREE.Group(), fx: new THREE.Group() };
    for (const g of Object.values(this.layers)) this.scene.add(g);
    this.paths = {};
    this.glows = {};
    this.maps = {};
    this.bars = {};
    this.dyn = {};
    this.palette = {};
    this.readPalette();
    this.build();
    this.resize();
    new ResizeObserver(() => this.resize()).observe(host);
    this.bindInput();
    this.frameFocus('system', false);
  }

  // ---------- palette ----------
  readPalette() {
    const names = ['--bg', '--card', '--side', '--ink', '--ink-2', '--ink-3', '--line', '--line-2', '--accent', '--accent-2', '--dot', '--ok', '--warn', '--hot',
      '--k-attn', '--k-exp', '--k-ffn', '--k-head', '--k-kv', '--k-comp', '--k-cache', '--k-file', '--k-os', '--k-res', '--k-vis', '--k-act', '--k-free',
      '--l-pcie5', '--l-pcie4', '--l-pcie3', '--l-ddr', '--l-gddr', '--l-fabric'];
    for (const n of names) this.palette[n] = new THREE.Color(css(n));
  }
  col(token) { return this.palette[token] || new THREE.Color('#888'); }
  mat(token, opacity = 1) {
    const m = new THREE.MeshBasicMaterial({ color: this.col(token).clone(), transparent: true, opacity, depthTest: false, depthWrite: false });
    this.mats.push({ m, token });
    return m;
  }
  lmat(token, opacity = 1) {
    const m = new THREE.LineBasicMaterial({ color: this.col(token).clone(), transparent: true, opacity, depthTest: false, depthWrite: false });
    this.mats.push({ m, token });
    return m;
  }
  refreshTheme() {
    this.dirty = true;
    this.readPalette();
    for (const { m, token } of this.mats) m.color.copy(this.col(token));
    this.renderer.setClearColor(this.col('--bg'));
    this.lastTileSig = {};
  }

  // ---------- primitives ----------
  ro(layer) { return { base: 0, links: 100000, detail: 200000, fx: 250000, maps: 300000 }[layer] + this.order++; }
  add(layer, obj) { obj.renderOrder = this.ro(layer); this.layers[layer].add(obj); return obj; }
  rect(layer, x, y, w, h, { r = 0, fill = '--card', stroke = '--line-2', opacity = 1, strokeOpacity = 1 } = {}) {
    const shape = shapeRR(w, h, r);
    const g = new THREE.Group();
    g.position.set(x, y, 0);
    if (fill) { const mesh = new THREE.Mesh(new THREE.ShapeGeometry(shape, 6), this.mat(fill, opacity)); mesh.renderOrder = this.ro(layer); g.add(mesh); g.userData.fill = mesh; }
    if (stroke) {
      const p = shape.getPoints(6);
      const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(p.map((v) => new THREE.Vector3(v.x, v.y, 0))), this.lmat(stroke, strokeOpacity));
      line.renderOrder = this.ro(layer); g.add(line); g.userData.stroke = line;
    }
    this.layers[layer].add(g);
    return g;
  }
  strip(layer, pts, w, token, opacity = 1) {
    return this.add(layer, new THREE.Mesh(stripGeo(pts, w), this.mat(token, opacity)));
  }
  label(text, x, y, cls = '', opts = {}) {
    const el = document.createElement('div');
    el.className = 'lbl ' + cls;
    el.textContent = text;
    this.labelsHost.appendChild(el);
    const L = { el, x, y, align: opts.align || 'c', show: opts.show || (() => true), visible: true, px: null, py: null };
    L.anchor = { l: 'translate(0, -50%)', r: 'translate(-100%, -50%)' }[L.align] || 'translate(-50%, -50%)';
    this.labels.push(L);
    return L;
  }
  hit(id, x, y, w, h, extra = {}) { this.hits.push({ id, x0: x - w / 2, y0: y - h / 2, x1: x + w / 2, y1: y + h / 2, area: w * h, ...extra }); }
  px(nodeId) { const n = this.nodes[nodeId]; return n ? n.w * this.view.zoom : 0; }

  // ---------- build ----------
  // Everything is drawn from the machine model (machine.js): cards and their parts, buses with their paths,
  // memory maps. Nothing here names a particular machine.
  build() {
    this.renderer.setClearColor(this.col('--bg'));
    this.buildGrid();
    const N = this.nodes;
    // cards (top-level)
    for (const [id, n] of Object.entries(N)) {
      if (n.parent) continue;
      if (n.empty) {
        this.rect('base', n.x, n.y, n.w, n.h, { fill: '--bg', stroke: '--ink-3', strokeOpacity: 0.7 });
        this.label(n.label, n.x, n.y + 8, 'small', { show: () => this.px(id) > 110 });
        if (n.detail) this.label(n.detail, n.x, n.y - 9, 'small', { show: () => this.px(id) > 110 });
        this.label(`${n.label.split(' · ')[0]} · empty`, n.x, n.y, 'small', { show: () => this.px(id) > 45 && this.px(id) <= 110 });
      } else {
        this.rect('base', n.x, n.y, n.w, n.h, { fill: '--card', stroke: '--line-2' });
        // the title gives way to the card's memory map, if it has one (a chipset or the CPU keeps it when zoomed)
        const mem = n.memory || id;
        const free = () => !(this.maps[mem] && this.mapVisible(mem));
        if (n.fit) {
          // a machine with many cards: the full name when the card is wide enough for it, else the short one
          const est = (t) => t.length * 6.8 + 14, full = est(n.label), short = n.short && n.short !== n.label ? est(n.short) - 6 : Infinity;
          this.label(n.label, n.x - n.w / 2 + 12, n.y + n.h / 2 - 13, 'node', { align: 'l', show: () => this.px(id) >= full && free() });
          if (short < Infinity) this.label(n.short, n.x - n.w / 2 + 12, n.y + n.h / 2 - 13, 'node', { align: 'l', show: () => this.px(id) < full && this.px(id) >= short && free() });
        } else {
          this.label(n.label, n.x - n.w / 2 + 12, n.y + n.h / 2 - 13, 'node', { align: 'l', show: () => this.px(id) > 80 && free() });
        }
      }
      this.hit(id, n.x, n.y, n.w, n.h, { focus: id, level: 0, label: n.label });
    }
    this.buildCPU();
    this.buildRAM();
    this.gpuDraw = {};
    (this.m.gpus || []).forEach((gid, k) => this.buildGPU(gid, k));
    this.buildChipsets();
    this.buildNVMe();
    this.buildLinks();
    this.buildPackets();
    this.tip = document.createElement('div');
    this.tip.className = 'lbl badge';
    this.tip.style.transform = 'translate(12px, -130%)';
    this.tip.style.opacity = '0';
    this.labelsHost.appendChild(this.tip);
  }

  // Swap the machine shown: everything built for the old one is freed, then the new one is built in the same
  // renderer (one WebGL context for the page's lifetime).
  setMachine(machine) {
    for (const g of Object.values(this.layers)) {
      g.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.isInstancedMesh) o.dispose(); });
      g.clear();
    }
    for (const { m } of this.mats) { if (m.map) m.map.dispose(); m.dispose(); }
    for (const L of this.labels) L.el.remove();
    if (this.tip) this.tip.remove();
    Object.assign(this, { m: machine, nodes: machine.nodes, links: Object.fromEntries(machine.links.map((l) => [l.id, l])),
      mats: [], labels: [], hits: [], paths: {}, glows: {}, maps: {}, bars: {}, dyn: {}, linkFx: {}, gpuFx: null, cpuFx: null, P: null, order: 0, lastTileSig: {} });
    this.build();
    this.frameFocus('system', false);
    this.dirty = true;
  }

  buildGrid() {
    const c = document.createElement('canvas'); c.width = c.height = 32;
    const g = c.getContext('2d'); g.fillStyle = '#fff'; g.beginPath(); g.arc(16, 16, 1.6, 0, TAU); g.fill();
    const tex = new THREE.CanvasTexture(c); tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(240, 240);
    const m = new THREE.MeshBasicMaterial({ map: tex, color: this.col('--dot'), transparent: true, depthTest: false, depthWrite: false });
    this.mats.push({ m, token: '--dot' });
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(7200, 7200), m);
    this.add('base', plane);
  }

  // Every CPU of the machine: its core dies, its I/O die and the blocks on that die where each bus leaves it. The
  // cores that light up with the scenario are the first CPU's (a scenario's `cpu`).
  buildCPU() {
    this.cores = [];
    Object.keys(this.nodes).filter((id) => this.nodes[id].kind === 'cpu').forEach((id, ci) => this.buildOneCPU(id, ci));
  }
  buildOneCPU(cpuId, ci) {
    const iodId = this.nodes[cpuId].iod || 'iod', iod = this.nodes[iodId];
    const ccds = Object.entries(this.nodes).filter(([, n]) => n.kind === 'ccd' && (n.parent || 'cpu') === cpuId);
    const at = (px) => () => this.px(cpuId) > px;
    const flat = ccds.some(([, n]) => n.flat);
    let coreNo = 0;
    for (const [cid, ccd] of ccds) {
      this.rect('base', ccd.x, ccd.y, ccd.w, ccd.h, { fill: '--bg', stroke: '--line-2' });
      this.hit(cid, ccd.x, ccd.y, ccd.w, ccd.h, { focus: cpuId, level: 1, label: ccd.detail });
      if (ccd.flat) {
        // a flat die (a server CPU has many): its cores in two rows over a thin L3 band
        const cols = Math.ceil(ccd.cores / 2), cw = (ccd.w - 12 - 3 * (cols - 1)) / cols, ch = (ccd.h - 17) / 2;
        for (let i = 0; i < ccd.cores; i++) {
          const row = Math.floor(i / cols), col = i % cols;
          const g = this.rect('detail', ccd.x - ccd.w / 2 + 6 + cw / 2 + col * (cw + 3), ccd.y + ccd.h / 2 - 4 - ch / 2 - row * (ch + 3), cw, ch, { fill: '--card', stroke: '--line-2' });
          if (ci === 0) this.cores.push({ g });
        }
        this.rect('detail', ccd.x, ccd.y - ccd.h / 2 + 4.5, ccd.w - 12, 3, { fill: '--line', stroke: null });
        continue;
      }
      this.label(`${ccd.label} · ${ccd.cores} cores`, ccd.x, ccd.y + ccd.h / 2 + 9, 'small', { show: at(260) });
      // cores in columns on both sides of the L3 (one column a side up to 8 cores, then two, then three)
      const perSide = ccd.cores <= 8 ? 1 : ccd.cores <= 24 ? 2 : 3;
      const rows = Math.ceil(ccd.cores / (2 * perSide)), gap = 6;
      const sideW = (ccd.w - 18) / 2 - 9, cw = perSide === 1 ? 44 : (sideW - 4 * (perSide - 1)) / perSide;
      const ch = Math.min(38, (ccd.h - 16 - gap * (rows - 1)) / rows);
      const y0 = ccd.y + ccd.h / 2 - 8;
      for (let i = 0; i < ccd.cores; i++) {
        const side = Math.floor(i / (rows * perSide)), k = i % (rows * perSide), row = k % rows, col = Math.floor(k / rows);
        const x = side === 0 ? ccd.x - ccd.w / 2 + 6 + cw / 2 + col * (cw + 4) : ccd.x + ccd.w / 2 - 6 - cw / 2 - col * (cw + 4);
        const y = y0 - ch / 2 - row * (ch + gap);
        const g = this.rect('detail', x, y, cw, ch, { fill: '--card', stroke: '--line-2' });
        if (ch >= 20) this.rect('detail', x, y - ch / 2 + 7, cw - 8, 7, { fill: '--line', stroke: null });
        this.label(`C${coreNo}`, x, y + (ch >= 20 ? 5 : 0), 'small', { show: at(cw >= 30 ? 520 : 900) });
        if (ci === 0) this.cores.push({ g });
        coreNo++;
      }
      this.rect('detail', ccd.x, ccd.y - 2, 18, ccd.h - 24, { fill: '--line', stroke: null });
      if (ccd.l3_mb) this.label(`L3 ${ccd.l3_mb} MB`, ccd.x, ccd.y - 2, 'small', { show: at(640) });
    }
    this.rect('base', iod.x, iod.y, iod.w, iod.h, { fill: '--bg', stroke: '--line-2' });
    // the die's name: above it, or inside it where memory lines leave its whole top edge
    this.label(iod.label, iod.x, flat ? iod.y + 26 : iod.y + iod.h / 2 + 9, 'small', { show: at(260) });
    this.hit(iodId, iod.x, iod.y, iod.w, iod.h, { focus: cpuId, level: 1, label: iod.detail });
    // I/O die blocks, each where its bus leaves the die: a memory controller per channel, the GPU ports, the iGPU,
    // the chipset uplinks and the ports of devices on the CPU's own lanes
    const top = iod.y + iod.h / 2, bottom = iod.y - iod.h / 2, right = iod.x + iod.w / 2;
    const blocks = [];
    const ddr = this.m.links.filter((l) => l.kind === 'ddr' && l.a === iodId);
    const umcW = Math.min(34, (iod.w - 40) / Math.max(1, ddr.length - 1) - 4);
    for (const l of ddr) blocks.push([`UMC ${l.label.split(' ').pop()}`, l.path[0][0], top - 17, umcW, 18]);
    for (const gid of this.m.gpus || []) {
      const l = this.links[`pcie-${gid}`];
      if (l && l.a === iodId) blocks.push([`PCIe ×${l.lanes || 16}`, right - 18, l.path[0][1], 26, gid === 'gpu' ? 40 : 30]);
    }
    if (iod.igpu) blocks.push([iod.igpu, iod.x - 13, iod.y, 62, 30]);
    // ports of what hangs off the die without being memory or a GPU: on the edge their line leaves from (the
    // bottom one, or the top one for a drive drawn beside the CPU)
    const ports = this.m.links.filter((l) => l.a === iodId && this.nodes[l.b] && !['ram', 'gpu', 'iod'].includes(this.nodes[l.b].kind));
    const onTop = (l) => l.path[0][1] > iod.y;
    for (const edge of [ports.filter((l) => !onTop(l)), ports.filter(onTop)]) {
      const xs = edge.map((l) => l.path[0][0]).sort((a, b) => a - b);
      for (const l of edge) {
        const x = l.path[0][0], i = xs.indexOf(x), up = onTop(l);
        const room = Math.min(i > 0 ? x - xs[i - 1] : 99, i < xs.length - 1 ? xs[i + 1] - x : 99, up ? 30 : 99);
        const dev = this.nodes[l.b], hub = dev.kind === 'chipset' || dev.kind === 'switch';
        const w = Math.min(hub ? 26 : 30, room - 6);
        const name = hub ? `×${l.lanes || 4}` : `×${l.lanes || 4} ${dev.kind === 'slot' ? 'M.2' : 'NVMe'}`;
        blocks.push([w >= 24 ? name : `×${l.lanes || 4}`, x, up ? top - 13 : bottom + 13, w, 16]);
      }
    }
    for (const [name, x, y, w, h] of blocks) {
      this.rect('detail', x, y, w, h, { fill: '--card', stroke: '--line-2' });
      if (w >= 14) this.label(name, x, y, 'small', { show: at(560) });
    }
    const fab = !flat && this.links.if;
    if (fab) this.label('fabric', Math.trunc((fab.path[0][0] + fab.path[1][0]) / 2), iod.y + 14, 'small', { show: at(600) });
  }

  buildRAM() {
    this.dimms = [];
    for (const [id, n] of Object.entries(this.nodes)) if (n.kind === 'ram') this.buildBank(id, n);
  }
  buildBank(id, n) {
    const dw = n.w - 30, top = n.y + n.h / 2;
    if (n.sticks) {
      // a server's bank: one upright stick per DIMM, each over its channel's line
      const pitch = 34, sh = n.h - 66, k0 = (n.rows.length - 1) / 2;
      n.rows.forEach((name, k) => {
        const x = n.x + (k - k0) * pitch;
        const g = this.rect('base', x, n.y - 3, 22, sh, { fill: '--bg', stroke: '--line-2' });
        for (let c = 0; c < 4; c++) this.rect('base', x, n.y - 3 + (1.5 - c) * ((sh - 22) / 4), 14, (sh - 22) / 4 - 5, { fill: '--line', stroke: null });
        this.dimms.push(g);
      });
      this.label(`${n.rows.length} × ${n.rows[0]}`, n.x + n.w / 2 - 12, top - 13, 'small', { align: 'r', show: () => this.px(id) > 300 && !this.mapVisible(id) });
    } else {
      n.rows.forEach((name, k) => {
        const y = top - 34 - 30 * k;
        const g = this.rect('base', n.x, y, dw, 20, { fill: '--bg', stroke: '--line-2' });
        for (let c = 0; c < 8; c++) this.rect('base', n.x - dw / 2 + 22 + (c * 37 * dw) / 300, y, 26, 12, { fill: '--line', stroke: null });
        this.dimms.push(g);
        this.label(name, n.x + n.w / 2 - 70, y + 16, 'small', { show: () => this.px(id) > 380 && !this.mapVisible(id) });
      });
    }
    this.makeBar(id, n.x, n.y - n.h / 2 + 16, n.w - 30, 8);
    this.makeMap(id, n.x, n.y - 6, n.w - 24, n.h - 40);
  }

  buildGPU(gid, k) {
    const card = this.nodes[gid], die = this.nodes[card.die], mem = this.nodes[card.memory], memId = card.memory;
    const px = () => this.px(gid);
    const D = { gddrPaths: [] };
    this.gpuDraw[gid] = D;
    // card edge connector and the card's own PCIe switch, if it has one
    this.rect('base', card.x - card.w / 2 + 3, card.y, 6, 70, { fill: '--k-comp', stroke: null, opacity: 0.7 });
    if (card.switch) {
      const sx = card.x - 185, sid = k ? `pcie-switch${k}` : 'pcie-switch';
      this.rect('detail', sx, card.y, 34, 26, { fill: '--bg', stroke: '--line-2' });
      this.label(card.switch.label || 'switch', sx, card.y, 'small', { show: () => px() > 520 && !this.mapVisible(memId) });
      this.hit(sid, sx, card.y, 34, 26, { focus: gid, level: 2, label: card.switch.detail || "The card's PCIe switch" });
    }
    // memory chips in two rows, above and below the die
    const n = mem.chips || 8, perRow = Math.ceil(n / 2);
    const sp = Math.min(110, (card.w - 100) / Math.max(1, perRow - 1)), chipW = Math.min(70, sp - 8);
    D.chips = [];
    for (let i = 0; i < n; i++) {
      const row = i < perRow ? 0 : 1, col = row ? i - perRow : i;
      const x = card.x + (col - (perRow - 1) / 2) * sp, y = card.y + (row ? -110 : 110);
      const g = this.rect('base', x, y, chipW, 40, { fill: '--bg', stroke: '--line-2' });
      D.chips.push({ x, y, g, col, row });
      if (chipW >= 60) this.label(mem.chip_label, x, y, 'small', { show: () => px() > 700 && this.focus !== memId });
      this.hit(k ? `chip${k}-${i}` : `chip${i}`, x, y, chipW, 40, { focus: memId, level: 2, label: `${mem.type} chip ${i}${mem.chip_detail ? `: ${mem.chip_detail}` : ''}`, node: memId });
    }
    // traces chip -> memory controller on the die edge, and the die itself
    const mcSp = Math.min(30, (die.w - 40) / Math.max(1, perRow - 1)), mcW = Math.min(12, mcSp - 2);
    const mcx = (col) => (col - (perRow - 1) / 2) * mcSp;
    for (const c of D.chips) {
      const top = c.row === 0;
      const mx = die.x + mcx(c.col), my = top ? die.y + die.h / 2 - 4 : die.y - die.h / 2 + 4;
      const pts = [[c.x, top ? c.y - 20 : c.y + 20], [mx, top ? my + 8 : my - 8], [mx, my]];
      this.strip('links', pts, 2.2, '--l-gddr', 0.55);
      D.gddrPaths.push(measure(pts.slice().reverse())); // drawn die -> chip, the link's a -> b
    }
    D.dieGroup = this.rect('base', die.x, die.y, die.w, die.h, { fill: '--bg', stroke: '--line-2' });
    this.hit(card.die, die.x, die.y, die.w, die.h, { focus: gid, level: 1, label: die.detail || die.label });
    this.label(die.label, die.x, die.y - die.h / 2 - 9, 'small', { show: () => px() > 420 && this.focus !== memId });
    // detail: cache ring, L2 band, compute units in their groups (shader engines, GPCs), memory controllers
    const inner = die.w - 18;
    this.rect('detail', die.x, die.y, inner, inner, { fill: '--card', stroke: '--line' });
    this.rect('detail', die.x, die.y, inner - 6, 8, { fill: '--line', stroke: null });
    if (die.l2) this.label(die.l2, die.x, die.y, 'small', { show: () => px() > 900 && this.focus === gid });
    if (die.cache) this.label(die.cache, die.x, die.y - die.h / 2 + 4, 'small', { show: () => px() > 1000 && this.focus === gid });
    const G = Math.max(1, die.shader_engines || 1), U = Math.max(1, die.cus || 1), per = Math.ceil(U / G);
    const gc = Math.ceil(Math.sqrt(G)), gr = Math.ceil(G / gc);
    const seW = (inner - 8 - 6 * (gc - 1)) / gc, seH = (inner - 8 - 14 * (gr - 1)) / gr;
    const cc = Math.ceil(Math.sqrt(per)), cr = Math.ceil(per / cc);
    const cell = Math.min((seW - 6) / cc, (seH - 6) / cr);
    D.cuMesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ depthTest: false, depthWrite: false, transparent: true }), U);
    D.units = U;
    const tmp = new THREE.Object3D();
    let u = 0;
    for (let si = 0; si < G; si++) {
      const r = Math.floor(si / gc), c = si % gc;
      const cx = die.x + (c - (gc - 1) / 2) * (seW + 6), cy = die.y + ((gr - 1) / 2 - r) * (seH + 14);
      const up = r < gr / 2 ? 1 : -1;
      this.rect('detail', cx, cy, seW, seH, { fill: '--bg', stroke: '--line' });
      this.label(`${die.group_label} ${si} · ${Math.min(per, U - si * per)} ${die.unit}`, cx, cy + up * (seH / 2 + 5), 'small', { show: () => px() > 1100 && this.focus === gid });
      for (let q = 0; q < per && u < U; q++, u++) {
        const rr = Math.floor(q / cc), qc = q % cc;
        tmp.position.set(cx - seW / 2 + 3 + cell * (qc + 0.5), cy - seH / 2 + 3 + cell * (rr + 0.5), 0);
        tmp.scale.set(cell - 2, cell - 2, 1);
        tmp.updateMatrix();
        D.cuMesh.setMatrixAt(u, tmp.matrix);
        D.cuMesh.setColorAt(u, this.col('--line'));
      }
    }
    this.add('detail', D.cuMesh);
    for (const c of D.chips) {
      const top = c.row === 0;
      this.rect('detail', die.x + mcx(c.col), top ? die.y + die.h / 2 - 4 : die.y - die.h / 2 + 4, mcW, 5, { fill: '--l-gddr', stroke: null, opacity: 0.8 });
    }
    D.dieBadge = this.label('', die.x, die.y + die.h / 2 + 12, 'badge', { show: () => this.focus !== memId && px() > 300 });
    this.makeBar(memId, card.x, card.y - card.h / 2 + 12, card.w - 40, 7);
    this.makeMap(memId, card.x, card.y - 4, card.w - 30, card.h - 46);
  }

  buildChipsets() {
    for (const [id, n] of Object.entries(this.nodes)) {
      if (n.kind !== 'chipset' && n.kind !== 'switch') continue;
      for (let i = 0; i < 6; i++) this.rect('detail', n.x - 80 + i * 32, n.y - 12, 22, 9, { fill: '--line', stroke: null });
      if (n.extras) this.label(n.extras, n.x, n.y - 22, 'small', { show: () => this.px(id) > 320 });
    }
  }

  buildNVMe() {
    for (const [id, n] of Object.entries(this.nodes)) {
      if (n.kind !== 'nvme' && n.kind !== 'disk') continue;
      this.rect('base', n.x, n.y + 2, n.w - 24, 22, { fill: '--bg', stroke: '--line-2' });
      if (n.kind === 'nvme') {
        // an M.2 drive: controller and flash packages
        this.rect('base', n.x - n.w / 2 + 32, n.y + 2, 24, 14, { fill: '--line-2', stroke: null });
        for (let k = 0; k < 4; k++) this.rect('base', n.x - 30 + k * 30, n.y + 2, 22, 14, { fill: '--line', stroke: null });
      } else {
        // a SATA drive: one long body and its connector
        this.rect('base', n.x + 8, n.y + 2, n.w - 60, 12, { fill: '--line', stroke: null });
        this.rect('base', n.x - n.w / 2 + 22, n.y + 2, 10, 14, { fill: '--line-2', stroke: null });
      }
      if (this.m.memories[id]) {
        this.makeBar(id, n.x, n.y - n.h / 2 + 12, n.w - 24, 6);
        this.makeMap(id, n.x, n.y - 2, n.w - 20, n.h - 26);
      }
    }
  }

  buildLinks() {
    const tok = { pcie5: '--l-pcie5', pcie4: '--l-pcie4', pcie3: '--l-pcie3', ddr: '--l-ddr', gddr: '--l-gddr', fabric: '--l-fabric' };
    for (const l of this.m.links) {
      if (l.internal) { const D = this.gpuDraw[l.gpu || 'gpu']; this.paths[l.id] = D ? D.gddrPaths : []; continue; }
      const token = tok[l.kind] || '--ink-3';
      if (l.dashed) {
        for (const seg of dashes(l.path, 9, 7)) this.strip('links', seg, l.w * 0.6, '--ink-3', 0.55);
      } else {
        this.strip('links', l.path, l.w, token, 0.9);
      }
      const glow = this.strip('links', l.path, l.w * 2.6, token, 0.0);
      this.glows[l.id] = glow;
      this.paths[l.id] = [measure(l.path)];
      this.hits.push({ id: 'link:' + l.id, link: l.id, path: l.path, w: l.w, level: 3, label: l.label });
      if (l.nolabel) continue; // one of a bundle: its neighbour carries the caption
      // label at the middle of the longest segment
      let best = 0, mid = l.path[0];
      for (let i = 0; i < l.path.length - 1; i++) {
        const [x0, y0] = l.path[i], [x1, y1] = l.path[i + 1];
        const L = Math.hypot(x1 - x0, y1 - y0);
        if (L > best) { best = L; mid = [(x0 + x1) / 2, (y0 + y1) / 2]; }
      }
      const vertical = l.path.length === 2 && l.path[0][0] === l.path[1][0];
      const off = vertical ? [l.w / 2 + 8, 0] : [0, l.w / 2 + 9];
      const at = l.labelAt || [mid[0] + off[0], mid[1] + off[1], vertical ? 'l' : 'c'];
      const inside = l.labelFocus;
      // bus labels give way to the RAM and VRAM maps
      const isMap = (f) => this.nodes[f] && (this.nodes[f].kind === 'vram' || this.nodes[f].kind === 'ram');
      const lab = this.label(l.labelText || `${l.label} · ${l.gbps >= 10 ? l.gbps.toFixed(0) : l.gbps.toFixed(1)} GB/s`, at[0], at[1], 'link',
        { align: at[2] || 'c', show: () => (inside ? this.focus === inside : this.view.zoom > (l.labelZoom || 0.45) && !isMap(this.focus)) });
      this.dyn[l.id] = lab;
    }
  }

  buildPackets() {
    const geo = new THREE.CircleGeometry(1, 16);
    this.maxPackets = 900;
    this.packets = new THREE.InstancedMesh(geo, new THREE.MeshBasicMaterial({ depthTest: false, depthWrite: false, transparent: true }), this.maxPackets);
    this.packets.count = 0;
    this.packets.frustumCulled = false; // packets move every frame; bounds computed once would go stale
    this.packets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.add('fx', this.packets);
  }

  makeBar(mem, x, y, w, h) {
    const cells = 96;
    const mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ depthTest: false, depthWrite: false, transparent: true }), cells);
    const tmp = new THREE.Object3D();
    const cw = w / cells;
    for (let i = 0; i < cells; i++) {
      tmp.position.set(x - w / 2 + cw * (i + 0.5), y, 0); tmp.scale.set(cw + 0.05, h, 1); tmp.updateMatrix();
      mesh.setMatrixAt(i, tmp.matrix); mesh.setColorAt(i, this.col('--k-free'));
    }
    this.add('base', mesh);
    const card = this.nodes[mem].parent || mem; // a GPU's memory bar sits on its card
    const lab = this.label('', x + w / 2, y + h / 2 + 9, 'small mono', { align: 'l', show: () => !this.mapVisible(mem) && this.px(card) > 200 });
    lab.anchor = 'translate(-100%, -50%)'; // right-aligned to the bar's end
    this.bars[mem] = { mesh, cells, lab };
  }

  makeMap(mem, x, y, w, h) {
    const spec = this.m.memories[mem];
    const node = this.nodes[mem];
    const cap = node.bytes;
    const n = Math.ceil(cap / spec.tile);
    const cols = Math.max(1, Math.round(Math.sqrt(n * (w / h))));
    const rows = Math.ceil(n / cols);
    const cw = w / cols, ch = h / rows, s = Math.min(cw, ch);
    const group = new THREE.Group();
    const bg = new THREE.Mesh(new THREE.ShapeGeometry(shapeRR(w + 10, h + 10)), this.mat('--card', 1));
    bg.position.set(x, y, 0); bg.renderOrder = this.ro('maps'); group.add(bg);
    const mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ depthTest: false, depthWrite: false, transparent: true }), n);
    const tmp = new THREE.Object3D();
    const x0 = x - (cols * cw) / 2, y0 = y + (rows * ch) / 2;
    for (let i = 0; i < n; i++) {
      const c = i % cols, r = Math.floor(i / cols);
      tmp.position.set(x0 + cw * (c + 0.5), y0 - ch * (r + 0.5), 0);
      tmp.scale.set(cw * 0.84, ch * 0.84, 1);
      tmp.updateMatrix();
      mesh.setMatrixAt(i, tmp.matrix); mesh.setColorAt(i, this.col('--k-free'));
    }
    mesh.renderOrder = this.ro('maps');
    group.add(mesh);
    group.visible = false;
    this.layers.maps.add(group);
    const visibleBytes = node.visible_bytes || cap;
    this.maps[mem] = { group, mesh, n, cols, rows, x0, y0, cw, ch, s, cap, usable: Math.floor(visibleBytes / spec.tile), tile: spec.tile, x, y, w, h };
    const title = this.label('', x - w / 2, y + h / 2 + 12, 'small mono', { align: 'l', show: () => this.mapVisible(mem) });
    this.maps[mem].title = title;
  }

  mapVisible(mem) { return this.focus === mem; }

  // ---------- scenario ----------
  setScenario(P) {
    this.P = P;
    this.dirty = true;
    for (const [mem, map] of Object.entries(this.maps)) {
      const L = P && P.layouts[mem];
      map.regions = L ? L.regions : [];
      map.owner = new Int32Array(map.n).fill(-1);
      map.regions.forEach((r, ri) => { for (let k = 0; k < r.tiles && r.tile0 + k < map.n; k++) map.owner[r.tile0 + k] = ri; });
      map.cFull = map.regions.map(() => new THREE.Color());
      map.cPart = map.regions.map(() => new THREE.Color());
      map.cEmpty = map.regions.map(() => new THREE.Color());
      map.live = new Uint8Array(map.regions.length);
      map.frac = new Float32Array(map.regions.length);
      map.glow = new Float32Array(map.regions.length); // smoothed "being read or written" highlight
      const node = this.nodes[mem];
      map.title.el.textContent = `${this.m.memories[mem].label} · each tile ${fmtBytes(map.tile)} · ${map.n} tiles` +
        (node.kind === 'vram' ? ` · logical map, real data is interleaved over all ${node.chips} chips` : '');
    }
  }

  regionAtTile(mem, i) {
    const map = this.maps[mem];
    if (!map || !map.regions) return null;
    for (const r of map.regions) if (i >= r.tile0 && i < r.tile0 + r.tiles) return r;
    return null;
  }

  // ---------- per-frame ----------
  // Activity indicators (compute units, cores, bus glows, read highlights) follow the scenario through a short
  // smoothing in real time: steps a few ms long at fast playback blend into a glow that rises and fades,
  // instead of strobing on and off many times a second. Paused, they settle on the exact state.
  ease(tau) { return 1 - Math.exp(-this.dt / tau); }

  // The map is drawn only when something visible changes: the scenario moved, the camera moved, the smoothing
  // is still settling, a label waits for its throttled text, or playback runs. Decorative motion (packets, the
  // compute units' rotation, pulses on memory being read) follows a playback clock that stops when paused, so a
  // paused map settles and is not redrawn at all. That spares the GPU driver: this page draws on the integrated
  // GPU, where every repaint is a chance of a garbage flash.
  update(state, nowMs, playing = false) {
    this.dt = this.lastNow == null ? 1 : Math.min(0.25, Math.max(0, (nowMs - this.lastNow) / 1000));
    this.lastNow = nowMs;
    if (playing) this.vclock += this.dt;
    if (this.tween) this.stepTween(nowMs);
    const P = this.P;
    const cam = `${this.view.x},${this.view.y},${this.view.zoom},${this.W},${this.H}`;
    const st = P && state ? `${P.scn.id}@${state.t}` : '-';
    if (!(playing || this.dirty || this.settling || cam !== this.camKey || st !== this.stKey)) return false;
    this.dirty = false; this.settling = false; this.camKey = cam; this.stKey = st;
    if (P && state) {
      this.paintMemories(state, nowMs);
      this.paintLinks(state, nowMs);
      this.paintPackets(state, nowMs);
      this.paintUnits(state, nowMs);
    }
    this.paintVisibility();
    this.renderer.render(this.scene, this.camera);
    this.placeLabels();
    return true;
  }
  invalidate() { this.dirty = true; }

  tileAt(map, i) {
    const ri = map.owner[i];
    if (ri < 0 || !map.live[ri]) return i >= map.usable ? this.col('--k-res') : this.col('--k-free');
    const r = map.regions[ri];
    const frac = map.frac[ri] * r.tiles - (i - r.tile0);
    return frac >= 1 ? map.cFull[ri] : frac > 0 ? map.cPart[ri] : map.cEmpty[ri];
  }

  paintMemories(state, nowMs) {
    const pulse = 0.5 + 0.5 * Math.sin((this.vclock * 1000) / 140);
    const free = this.col('--k-free'), card = this.col('--card');
    const k = this.ease(0.18);
    for (const [mem, map] of Object.entries(this.maps)) {
      if (!map.owner) continue;
      let used = 0;
      map.regions.forEach((r, ri) => {
        const f = state.fill.get(r.id) || 0;
        map.live[ri] = r.pre || r.first <= state.t ? 1 : 0;
        map.frac[ri] = f;
        used += r.commit && map.live[ri] ? r.bytes : r.bytes * f;
        const base = this.col(KIND_TOKEN[r.kind] || '--k-file');
        map.cFull[ri].copy(base);
        map.cPart[ri].copy(base).lerp(free, 0.35);
        map.cEmpty[ri].copy(base).lerp(free, 0.68); // reserved or still filling: a clear tint, lighter than data
        const dg = ((state.reading.has(r.id) ? 1 : 0) - map.glow[ri]) * k;
        map.glow[ri] += dg;
        if (Math.abs(dg) > 0.002) this.settling = true;
        if (map.glow[ri] > 0.01) for (const c of [map.cFull[ri], map.cPart[ri]]) c.lerp(card, map.glow[ri] * (0.2 + 0.3 * pulse));
      });
      if (map.group.visible) {
        for (let i = 0; i < map.n; i++) map.mesh.setColorAt(i, this.tileAt(map, i));
        map.mesh.instanceColor.needsUpdate = true;
      }
      const bar = this.bars[mem];
      if (bar) {
        for (let i = 0; i < bar.cells; i++) bar.mesh.setColorAt(i, this.tileAt(map, Math.min(map.n - 1, Math.floor(((i + 0.5) / bar.cells) * map.n))));
        bar.mesh.instanceColor.needsUpdate = true;
        const cap = this.nodes[mem].visible_bytes || map.cap;
        const text = used > 0 ? `${fmtBytes(used)} of ${fmtBytes(cap)}` : '';
        if (bar.lab.el.textContent !== text) bar.lab.el.textContent = text;
      }
    }
  }

  paintLinks(state, nowMs) {
    const k = this.ease(0.15);
    this.linkFx = this.linkFx || {};
    for (const [id, l] of Object.entries(this.links)) {
      const g = this.glows[id];
      const rate = state.linkRate.get(id) || 0;
      const util = Math.min(1, rate / (l.gbps * 1e9));
      const fx = this.linkFx[id] || (this.linkFx[id] = { glow: 0, textAt: -1e9 });
      const dg = ((rate > 0 ? 0.12 + 0.38 * Math.sqrt(util) : 0) - fx.glow) * k;
      fx.glow += dg;
      if (Math.abs(dg) > 0.002) this.settling = true;
      if (g) g.material.opacity = fx.glow < 0.005 ? 0 : fx.glow;
      const lab = this.dyn[id];
      if (lab) {
        const base = l.labelText || `${l.label} · ${l.gbps >= 10 ? l.gbps.toFixed(0) : l.gbps.toFixed(1)} GB/s`;
        const text = rate > 0 ? `${base} · now ${fmtRate(rate)}` : base;
        // the rate label changes at most twice a second, so it stays readable at fast playback
        if (lab.el.textContent !== text) {
          if (nowMs - fx.textAt > 500) {
            lab.el.textContent = text;
            lab.el.classList.toggle('hot', rate > 0);
            fx.textAt = nowMs;
          } else this.settling = true; // keep drawing until the throttled text lands
        }
      }
    }
  }

  paintPackets(state, nowMs) {
    const tmp = new THREE.Object3D();
    let k = 0;
    const r = Math.max(2.2, 3.4 / Math.sqrt(this.view.zoom));
    const time = this.vclock;
    for (const f of state.flows) {
      const paths = this.paths[f.link];
      if (!paths) continue;
      const l = this.links[f.link];
      const util = Math.min(1, f.rate / (l.gbps * 1e9));
      const per = Math.max(1, Math.round(2 + 6 * Math.sqrt(util)));
      const color = this.col(KIND_TOKEN[f.kind] || '--k-act');
      for (let p = 0; p < paths.length; p++) {
        const P = paths[p];
        const speed = 140 / P.len;
        const n = paths.length > 1 ? Math.max(1, Math.round(per / 2)) : per;
        for (let j = 0; j < n && k < this.maxPackets; j++) {
          let s = (time * speed + j / n + (f.e.i % 7) * 0.13 + p * 0.37) % 1;
          if (f.dir < 0) s = 1 - s;
          const [x, y] = pointAt(P, s);
          tmp.position.set(x, y, 0); tmp.scale.set(r, r, 1); tmp.updateMatrix();
          this.packets.setMatrixAt(k, tmp.matrix);
          this.packets.setColorAt(k, color);
          k++;
        }
      }
    }
    this.packets.count = k;
    this.packets.instanceMatrix.needsUpdate = true;
    if (this.packets.instanceColor) this.packets.instanceColor.needsUpdate = true;
  }

  paintUnits(state, nowMs) {
    const c = state.units.cpu;
    const kindTok = { attn: '--k-attn', moe: '--k-exp', ffn: '--k-ffn', head: '--k-head', embed: '--k-head', sample: '--k-act' };
    const idle = this.col('--line');
    const k = this.ease(0.2);
    // smoothed load (share of units busy) and colour of what they run, per processor
    const smooth = (fx, e) => {
      const busy = e && e.op === 'compute';
      const dl = ((busy ? e.util || 0.5 : 0) - fx.level) * k;
      fx.level += dl;
      if (Math.abs(dl) > 0.002) this.settling = true;
      if (busy) {
        const before = fx.color.getHex();
        fx.color.lerp(this.col(kindTok[e.kind] || '--accent'), fx.seen ? k : 1);
        fx.seen = true;
        if (fx.color.getHex() !== before) this.settling = true;
      }
      return fx;
    };
    this.gpuFx = this.gpuFx || {};
    this.cpuFx = this.cpuFx || { level: 0, color: new THREE.Color(), seen: false };
    const cf = smooth(this.cpuFx, c);
    // every GPU lights up with what it runs (a scenario names the first one `gpu`, the next `gpu1`...); a card
    // the scenario does not use stays idle
    (this.m.gpus || []).forEach((gid, gi) => {
      const D = this.gpuDraw[gid];
      if (!D) return;
      const g = state.units[gid] || null;
      const gf = smooth(this.gpuFx[gid] || (this.gpuFx[gid] = { level: 0, color: new THREE.Color(), seen: false, badgeAt: -1e9 }), g);
      const lit = Math.round(gf.level * D.units);
      const rot = Math.floor((this.vclock * 1000) / 160);
      for (let i = 0; i < D.units; i++) {
        const on = lit > 0 && ((i * 37 + rot) % D.units) < lit;
        D.cuMesh.setColorAt(i, on ? gf.color : idle);
      }
      D.cuMesh.instanceColor.needsUpdate = true;
      const dieFill = D.dieGroup.userData.fill;
      dieFill.material.color.copy(this.col('--bg'));
      if (gf.level > 0.01) dieFill.material.color.lerp(gf.color, 0.18 * Math.min(1, gf.level / 0.6));
      // the badge text changes at most twice a second
      const name = gi ? `GPU ${gi + 1}` : 'GPU';
      const text = g ? (g.op === 'idle' ? `${name} waiting · launch & sync` : `${name} · ${shortKind(g)}`) : '';
      if (D.dieBadge.el.textContent !== text) {
        if (nowMs - gf.badgeAt > 500) {
          D.dieBadge.el.textContent = text;
          D.dieBadge.el.style.visibility = text ? 'visible' : 'hidden';
          gf.badgeAt = nowMs;
        } else this.settling = true;
      }
    });
    const threads = Math.round(cf.level * this.cores.length);
    this.cores.forEach((core, i) => {
      const f = core.g.userData.fill;
      f.material.color.copy(this.col('--card'));
      if (i < threads) f.material.color.lerp(cf.color, 0.55);
    });
  }

  paintVisibility() {
    for (const [mem, map] of Object.entries(this.maps)) map.group.visible = this.mapVisible(mem);
  }

  // Each label is its own small compositor layer, moved by a whole-pixel transform and touched only when it
  // actually moves: a label whose text changes during playback then repaints just itself, never a map-sized
  // overlay (on some GPU drivers, repainting a large overlay flashes garbage tiles across the map).
  placeLabels() {
    const W = this.W, H = this.H;
    for (const L of this.labels) {
      const [sx, sy] = this.toScreen(L.x, L.y);
      const show = L.show() && sx > -60 && sx < W + 60 && sy > -20 && sy < H + 20;
      if (show !== L.visible) { L.el.style.display = show ? '' : 'none'; L.visible = show; }
      if (!show) continue;
      const x = Math.round(sx), y = Math.round(sy);
      if (x !== L.px || y !== L.py) { L.px = x; L.py = y; L.el.style.transform = `translate3d(${x}px, ${y}px, 0) ${L.anchor}`; }
    }
  }

  // ---------- camera ----------
  resize() {
    this.dirty = true; // setting the canvas size clears it, even to the same size
    const w = Math.max(1, this.host.clientWidth), h = Math.max(1, this.host.clientHeight);
    const first = !this.sized && w > 40 && h > 40;
    this.W = w; this.H = h;
    this.renderer.setSize(w, h, false);
    // re-fit when the view still shows a whole focus (a panel opened or closed); keep a view the user moved
    if (first || this.fitted) { this.sized = true; this.tween = null; this.frameFocus(this.focus, false); return; }
    this.applyView();
  }
  applyView() {
    const { x, y, zoom } = this.view;
    const hw = this.W / 2 / zoom, hh = this.H / 2 / zoom;
    Object.assign(this.camera, { left: -hw, right: hw, top: hh, bottom: -hh });
    this.camera.position.x = x; this.camera.position.y = y;
    this.camera.updateProjectionMatrix();
  }
  toScreen(x, y) { return [(x - this.view.x) * this.view.zoom + this.W / 2, this.H / 2 - (y - this.view.y) * this.view.zoom]; }
  toWorld(px, py) { return [(px - this.W / 2) / this.view.zoom + this.view.x, (this.H / 2 - py) / this.view.zoom + this.view.y]; }

  focusRect(id) {
    if (id === 'system') {
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const n of Object.values(this.nodes)) {
        if (n.parent) continue;
        x0 = Math.min(x0, n.x - n.w / 2); x1 = Math.max(x1, n.x + n.w / 2); y0 = Math.min(y0, n.y - n.h / 2); y1 = Math.max(y1, n.y + n.h / 2);
      }
      // a bus label set beside its line can reach past the cards: widen the frame so it stays in view (labels
      // keep their pixel size, so their extent in map units follows the zoom the cards alone would get)
      const zoom = Math.min((this.W * 0.9) / (x1 - x0 + 40), (Math.max(80, this.H - 128) * 0.94) / (y1 - y0 + 40));
      for (const l of this.m.links) {
        if (!l.labelAt || l.labelFocus || l.labelZoom || l.nolabel) continue;
        const w = ((l.label.length + 10) * 6.2 + 8) / zoom, [lx, , al] = l.labelAt;
        const left = al === 'r' ? lx - w : al === 'c' ? lx - w / 2 : lx;
        x0 = Math.min(x0, left - 4); x1 = Math.max(x1, left + w + 4);
      }
      return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0 + 40, h: y1 - y0 + 40 };
    }
    const key = this.nodes[id] && this.nodes[id].kind === 'vram' ? this.nodes[id].parent : id;
    const n = this.nodes[key];
    if (!n) return this.focusRect('system');
    if (n.kind === 'chipset' || n.kind === 'switch') {
      // a chipset or a PCIe switch with what hangs off it: the chip above or below it in the chain, its cards,
      // drives and slots
      const near = [n];
      for (const l of this.m.links) {
        const other = l.a === key ? l.b : l.b === key ? l.a : null, o = other && this.nodes[other];
        if (o && !o.parent && o.kind !== 'cpu' && o.kind !== 'iod') near.push(o);
      }
      const x0 = Math.min(...near.map((o) => o.x - o.w / 2)), x1 = Math.max(...near.map((o) => o.x + o.w / 2));
      const y0 = Math.min(...near.map((o) => o.y - o.h / 2)), y1 = Math.max(...near.map((o) => o.y + o.h / 2));
      return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0 + 60, h: y1 - y0 + 60 };
    }
    return { x: n.x, y: n.y, w: n.w + 30, h: n.h + 30 };
  }

  frameFocus(id, animate = true) {
    this.focus = id;
    this.fitted = true;
    this.dirty = true;
    const r = this.focusRect(id);
    const top = 56, bottom = 72;
    const availH = Math.max(80, this.H - top - bottom);
    const zoom = Math.min((this.W * 0.9) / r.w, (availH * 0.94) / r.h);
    const to = { x: r.x, y: r.y + ((bottom - top) / 2) / zoom, zoom };
    if (!animate) { this.view = to; this.applyView(); return; }
    this.tween = { from: { ...this.view }, to, t0: performance.now(), dur: 480 };
  }
  stepTween(now) {
    const T = this.tween;
    let k = Math.min(1, (now - T.t0) / T.dur);
    const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    const lz = Math.log(T.from.zoom) + (Math.log(T.to.zoom) - Math.log(T.from.zoom)) * e;
    this.view = { x: T.from.x + (T.to.x - T.from.x) * e, y: T.from.y + (T.to.y - T.from.y) * e, zoom: Math.exp(lz) };
    this.applyView();
    if (k >= 1) this.tween = null;
  }

  // ---------- input ----------
  pick(px, py) {
    const [x, y] = this.toWorld(px, py);
    // memory map tiles first when a map is open
    for (const [mem, map] of Object.entries(this.maps)) {
      if (!map.group.visible) continue;
      const c = Math.floor((x - map.x0) / map.cw), r = Math.floor((map.y0 - y) / map.ch);
      if (c >= 0 && c < map.cols && r >= 0 && r < map.rows) {
        const i = r * map.cols + c;
        if (i < map.n) {
          const reg = this.regionAtTile(mem, i);
          return reg ? { type: 'region', id: reg.id, mem, label: reg.label, region: reg } : { type: 'free', mem, id: `${mem}:free`, label: `Free ${this.m.memories[mem].label}` };
        }
      }
    }
    let best = null;
    for (const h of this.hits) {
      if (h.path) {
        const d = distToPath(h.path, x, y);
        if (d < h.w / 2 + 6 / this.view.zoom && (!best || best.level <= h.level)) best = { ...h, type: 'link' };
        continue;
      }
      if (x >= h.x0 && x <= h.x1 && y >= h.y0 && y <= h.y1) {
        if (!best || h.level > best.level || (h.level === best.level && h.area < best.area)) best = { ...h, type: 'node' };
      }
    }
    return best;
  }

  bindInput() {
    const el = this.renderer.domElement;
    const pts = new Map();
    let drag = null, pinch = null;
    el.addEventListener('pointerdown', (ev) => {
      el.setPointerCapture(ev.pointerId);
      pts.set(ev.pointerId, [ev.offsetX, ev.offsetY]);
      if (pts.size === 1) drag = { x: ev.offsetX, y: ev.offsetY, vx: this.view.x, vy: this.view.y, moved: false };
      if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), zoom: this.view.zoom }; drag = null; }
    });
    el.addEventListener('pointermove', (ev) => {
      if (pts.has(ev.pointerId)) pts.set(ev.pointerId, [ev.offsetX, ev.offsetY]);
      if (pinch && pts.size === 2) {
        const [a, b] = [...pts.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        this.zoomAt((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (pinch.zoom * d) / pinch.d / this.view.zoom);
        return;
      }
      if (drag) {
        const dx = ev.offsetX - drag.x, dy = ev.offsetY - drag.y;
        if (Math.hypot(dx, dy) > 4) drag.moved = true;
        if (drag.moved) { this.tween = null; this.fitted = false; this.view.x = drag.vx - dx / this.view.zoom; this.view.y = drag.vy + dy / this.view.zoom; this.applyView(); }
        return;
      }
      const h = this.pick(ev.offsetX, ev.offsetY);
      this.hover(h, ev.offsetX, ev.offsetY);
    });
    const end = (ev) => {
      pts.delete(ev.pointerId);
      if (pts.size < 2) pinch = null;
      if (drag && !drag.moved && ev.type === 'pointerup') {
        const h = this.pick(ev.offsetX, ev.offsetY);
        this.onSelect(h);
      }
      drag = null;
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener('pointerleave', () => this.hover(null));
    el.addEventListener('wheel', (ev) => {
      ev.preventDefault();
      this.tween = null;
      this.zoomAt(ev.offsetX, ev.offsetY, Math.exp(-ev.deltaY * (ev.ctrlKey ? 0.01 : 0.0015)));
    }, { passive: false });
  }

  zoomAt(px, py, factor) {
    this.fitted = false;
    const [wx, wy] = this.toWorld(px, py);
    this.view.zoom = Math.max(0.15, Math.min(14, this.view.zoom * factor));
    const [nx, ny] = this.toWorld(px, py);
    this.view.x += wx - nx; this.view.y += wy - ny;
    this.applyView();
  }

  hover(h, px, py) {
    const tip = this.tip;
    // a click that zooms back out (the app's rule): anywhere on an open memory map, or on the part zoomed in and beside it
    const closing = !this.picking && this.focus !== 'system' && (this.maps[this.focus] || !h || (h.type === 'node' && h.focus === this.focus));
    if (!h) { tip.style.opacity = '0'; this.renderer.domElement.style.cursor = closing ? 'zoom-out' : ''; return; }
    let text = h.label || h.id;
    if (h.type === 'region' && h.region) text = `${h.region.label} · ${fmtBytes(h.region.bytes)}`;
    tip.textContent = text;
    tip.style.left = px + 'px'; tip.style.top = py + 'px'; tip.style.opacity = '1';
    this.renderer.domElement.style.cursor = this.picking ? 'copy' : closing ? 'zoom-out' : 'pointer';
  }

  setPicking(on) { this.picking = on; this.dirty = true; }
}

function shortKind(e) {
  const k = { attn: 'attention', moe: 'experts', ffn: 'MLP', head: 'output head', embed: 'embedding', sample: 'sampling' }[e.kind] || e.kind;
  return e.layer != null ? `${k} · layer ${e.layer}` : k;
}
