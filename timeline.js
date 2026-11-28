// Timeline rail: one lane per resource, events as bars, marks, a playhead you can drag; scroll zooms time.
// Scenarios with phases (load, prompt, answer) get a strip above the ruler; clicking a phase jumps to it.
import { KIND_TOKEN, fmtTime } from './sim.js';

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

export class Timeline {
  constructor(canvas, { onSeek, onHover, onPhase }) {
    // a CPU-drawn canvas: no GPU rasterisation of the timeline (see the note on flashes in scene.js)
    this.c = canvas; this.ctx = canvas.getContext('2d', { willReadFrequently: true });
    this.onSeek = onSeek; this.onHover = onHover; this.onPhase = onPhase;
    this.P = null; this.v0 = 0; this.v1 = 1; this.t = 0;
    this.lanes = []; // the machine's lanes (setLanes)
    this.gutter = 92; this.top = 20; this.band = 0;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    this.bind();
  }

  resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.W = this.c.clientWidth; this.H = this.c.clientHeight;
    this.c.width = Math.max(1, Math.round(this.W * dpr)); this.c.height = Math.max(1, Math.round(this.H * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.dirty = true;
  }

  // One lane per bus group and processor of the machine shown (a machine without a chipset has no chipset lane).
  // A machine with more than the usual eight lanes (a second GPU adds three) gets a taller rail, 12 px a lane, so
  // the bars keep their height; the canvas is resized by its observer, once, when the machine changes.
  // A machine with many cards marks the lanes of all but the first as optional: those show only for a scenario
  // that puts something on them.
  setLanes(lanes) {
    this.all = lanes;
    this.pickLanes();
  }
  pickLanes() {
    const P = this.P, used = (id) => !!(P && P.events.some((e) => e.lanes && e.lanes.includes(id)));
    this.lanes = (this.all || []).filter((l) => !l.optional || used(l.id));
    const extra = `${Math.max(0, this.lanes.length - 8) * 12}px`;
    if (this.c.style.getPropertyValue('--tl-extra') !== extra) this.c.style.setProperty('--tl-extra', extra);
    this.dirty = true;
  }

  setScenario(P) {
    this.P = P;
    this.pickLanes();
    this.band = P && P.phases && P.phases.length ? 15 : 0; // phase strip height
    this.top = 20 + this.band;
    this.fit();
  }
  fit() { const d = this.P ? this.P.duration || 1 : 1; this.v0 = 0; this.v1 = d; this.dirty = true; }
  // Show [a, b] with a small margin (a phase, when playback enters it or its strip is clicked).
  zoomTo(a, b) {
    const d = this.P ? this.P.duration || 1 : 1;
    const pad = (b - a) * 0.015;
    this.v0 = Math.max(0, a - pad); this.v1 = Math.min(d, b + pad);
    this.dirty = true;
  }
  get span() { return this.v1 - this.v0; }
  phaseAtX(x) {
    if (!this.P || !this.P.phases || x < this.gutter) return null;
    const t = this.tOf(x);
    return this.P.phases.find((p) => t >= p.start && t <= p.end) || null;
  }

  xOf(t) { return this.gutter + ((t - this.v0) / (this.v1 - this.v0)) * (this.W - this.gutter - 8); }
  tOf(x) { return this.v0 + ((x - this.gutter) / (this.W - this.gutter - 8)) * (this.v1 - this.v0); }

  laneOf(y) {
    const lh = (this.H - this.top - 4) / this.lanes.length;
    const i = Math.floor((y - this.top) / lh);
    return i >= 0 && i < this.lanes.length ? i : -1;
  }

  colorFor(e) {
    if (e.op === 'idle') return null;
    if (e.op === 'compute') return css({ attn: '--k-attn', moe: '--k-exp', ffn: '--k-ffn', head: '--k-head', embed: '--k-head', sample: '--k-act' }[e.kind] || '--accent');
    const rid = e.fill || (e.reads && e.reads[0] && e.reads[0][0]);
    const r = rid && this.P.regions.get(rid);
    if (r) return css(KIND_TOKEN[r.kind] || '--accent');
    return css('--k-act');
  }

  // Redrawn only when the time, the view or the size changed (or after `dirty`): a paused timeline is left alone.
  draw(t) {
    const key = `${t}|${this.v0}|${this.v1}|${this.W}|${this.H}|${this.top}`;
    if (!this.dirty && key === this.lastKey) return;
    this.dirty = false;
    this.lastKey = key;
    this.t = t;
    const g = this.ctx, W = this.W, H = this.H, P = this.P;
    g.clearRect(0, 0, W, H);
    if (!P) return;
    const ink3 = css('--ink-3'), ink2 = css('--ink-2'), line = css('--line'), accent = css('--accent'), bg = css('--bg');
    const lh = (H - this.top - 4) / this.lanes.length;
    const left = this.gutter;
    g.font = '10.5px ' + css('--font-ui');
    g.textBaseline = 'middle';
    // lane stripes
    this.lanes.forEach((lane, i) => { if (i % 2) { g.fillStyle = bg; g.fillRect(left, this.top + i * lh, W - left, lh); } });
    // Everything placed in time is clipped to the plot, so a bar that starts before the visible window (when
    // zoomed in) never spills over the lane labels.
    g.save();
    g.beginPath(); g.rect(left, 0, W - left, H); g.clip();
    // phase strip
    if (this.band) {
      const soft = css('--accent-soft'), cur = P.phases.find((p) => t >= p.start && t <= p.end);
      for (const p of P.phases) {
        const x0 = Math.max(left, this.xOf(p.start)), x1 = Math.min(W, this.xOf(p.end));
        if (x1 <= x0) continue;
        g.fillStyle = p === cur ? soft : bg;
        g.fillRect(x0, 1, x1 - x0, this.band - 3);
        g.fillStyle = p === cur ? accent : line;
        g.fillRect(x0, 1, 2, this.band - 3);
        g.save();
        g.beginPath(); g.rect(x0 + 2, 0, x1 - x0 - 4, this.band); g.clip();
        g.fillStyle = p === cur ? accent : ink2;
        g.font = `${p === cur ? '600 ' : ''}10.5px ${css('--font-ui')}`;
        g.fillText(p.label, Math.max(x0, left) + 7, this.band / 2);
        g.restore();
      }
      g.font = '10.5px ' + css('--font-ui');
    }
    // ruler
    const span = this.v1 - this.v0;
    const step = niceStep(span / Math.max(2, (W - left) / 90));
    g.strokeStyle = line; g.fillStyle = ink3; g.lineWidth = 1;
    const first = Math.ceil(this.v0 / step) * step;
    const ry = this.band + 8;
    for (let s = first; s <= this.v1 + 1e-12; s += step) {
      const x = Math.round(this.xOf(s)) + 0.5;
      g.beginPath(); g.moveTo(x, this.top - 4); g.lineTo(x, H - 4); g.stroke();
      g.fillText(fmtTick(s, step), x + 3, ry);
    }
    // events (bars far outside the view are cut to it, so deep zooms stay cheap to draw)
    const laneIndex = Object.fromEntries(this.lanes.map((l, i) => [l.id, i]));
    for (const e of P.events) {
      if (e.op === 'mark' || e.end < this.v0 || e.start > this.v1) continue;
      const rx0 = this.xOf(e.start), rx1 = Math.max(rx0 + 1.2, this.xOf(e.end));
      const x0 = Math.max(rx0, left - 2), x1 = Math.min(rx1, W + 2);
      if (x1 <= x0) continue;
      const color = this.colorFor(e);
      for (const lid of e.lanes) {
        const i = laneIndex[lid];
        if (i == null) continue;
        const y = this.top + i * lh + 3, h = lh - 6;
        if (color) { g.fillStyle = color; g.globalAlpha = e.op === 'alloc' ? 0.55 : 0.85; g.fillRect(x0, y, x1 - x0, h); }
        else hatch(g, x0, y, x1 - x0, h, ink3);
        g.globalAlpha = 1;
      }
    }
    // marks
    g.setLineDash([3, 3]);
    for (const m of P.marks) {
      if (m.start < this.v0 || m.start > this.v1) continue;
      const x = Math.round(this.xOf(m.start)) + 0.5;
      g.strokeStyle = ink3; g.beginPath(); g.moveTo(x, this.top); g.lineTo(x, H - 4); g.stroke();
    }
    g.setLineDash([]);
    g.restore();
    // lane labels
    g.fillStyle = ink2;
    this.lanes.forEach((lane, i) => g.fillText(lane.label, 8, this.top + i * lh + lh / 2));
    if (this.band) { g.fillStyle = ink3; g.fillText('Phase', 8, this.band / 2); }
    // playhead
    const px = Math.round(this.xOf(t)) + 0.5;
    if (px >= left - 1 && px <= W) {
      g.strokeStyle = accent; g.lineWidth = 2; g.beginPath(); g.moveTo(px, this.top - 6); g.lineTo(px, H - 2); g.stroke();
      g.fillStyle = accent; g.beginPath(); g.moveTo(px - 5, this.top - 9); g.lineTo(px + 5, this.top - 9); g.lineTo(px, this.top - 3); g.fill();
    }
  }

  eventAt(x, y) {
    if (!this.P || x < this.gutter) return null;
    const lane = this.laneOf(y);
    if (lane < 0) return null;
    const t = this.tOf(x), tol = (this.v1 - this.v0) * (3 / this.W);
    const id = this.lanes[lane].id;
    let best = null;
    for (const e of this.P.events) {
      if (e.op === 'mark' || !e.lanes.includes(id)) continue;
      if (t >= e.start - tol && t <= e.end + tol) { best = e; if (t >= e.start && t <= e.end) break; }
    }
    return best;
  }

  bind() {
    const c = this.c;
    let dragging = false;
    const seekTo = (x) => this.onSeek(Math.max(0, Math.min(this.P ? this.P.duration : 0, this.tOf(Math.max(this.gutter, x)))));
    c.addEventListener('pointerdown', (ev) => {
      if (!this.P) return;
      if (this.band && ev.offsetY < this.band) {
        const p = this.phaseAtX(ev.offsetX);
        if (p && this.onPhase) this.onPhase(p);
        return;
      }
      dragging = true; c.setPointerCapture(ev.pointerId); seekTo(ev.offsetX);
    });
    c.addEventListener('pointermove', (ev) => {
      if (dragging) { seekTo(ev.offsetX); return; }
      if (this.band && ev.offsetY < this.band) {
        const p = this.phaseAtX(ev.offsetX);
        c.title = p ? `${p.label} · ${fmtTime(p.end - p.start)} · click to jump here` : '';
        c.style.cursor = p ? 'pointer' : '';
        return;
      }
      c.style.cursor = '';
      const e = this.eventAt(ev.offsetX, ev.offsetY);
      c.title = e ? `${e.label || e.op} · ${fmtTime(e.d || 0)}` : '';
      if (this.onHover) this.onHover(e);
    });
    const stop = () => { dragging = false; };
    c.addEventListener('pointerup', stop); c.addEventListener('pointercancel', stop);
    c.addEventListener('wheel', (ev) => {
      if (!this.P) return;
      ev.preventDefault();
      const span = this.v1 - this.v0, dur = this.P.duration || 1;
      if (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) {
        const d = ((ev.deltaX || ev.deltaY) / this.W) * span;
        this.v0 = Math.max(0, Math.min(dur - span, this.v0 + d)); this.v1 = this.v0 + span;
      } else {
        const at = this.tOf(ev.offsetX), f = Math.exp(ev.deltaY * 0.002);
        const ns = Math.max(dur / 5000, Math.min(dur, span * f));
        this.v0 = Math.max(0, at - (at - this.v0) * (ns / span)); this.v1 = Math.min(dur, this.v0 + ns);
        if (this.v1 - this.v0 < ns) this.v0 = Math.max(0, this.v1 - ns);
      }
      this.dirty = true;
    }, { passive: false });
    c.addEventListener('dblclick', () => this.fit());
  }

  // keep the playhead in view while playing
  follow(t) {
    const span = this.v1 - this.v0;
    if (t > this.v1 || t < this.v0) { this.v0 = Math.max(0, t - span * 0.1); this.v1 = this.v0 + span; }
  }
}

// Ruler labels: the unit and the decimals follow the tick step ("0.8 ms", "2 ms", "50 µs", "1.5 s").
function fmtTick(s, step) {
  const [k, unit] = step >= 0.1 ? [1, 's'] : step >= 1e-4 ? [1e3, 'ms'] : [1e6, 'µs'];
  const dec = Math.max(0, Math.min(3, -Math.floor(Math.log10(step * k) + 1e-9)));
  return `${(s * k).toFixed(dec)} ${unit}`;
}

function niceStep(x) {
  const p = Math.pow(10, Math.floor(Math.log10(x)));
  const m = x / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

function hatch(g, x, y, w, h, color) {
  g.save();
  g.beginPath(); g.rect(x, y, w, h); g.clip();
  g.strokeStyle = color; g.globalAlpha = 0.45; g.lineWidth = 1;
  for (let xx = Math.floor((x - h) / 5) * 5; xx < x + w; xx += 5) { g.beginPath(); g.moveTo(xx, y + h); g.lineTo(xx + h, y); g.stroke(); }
  g.globalAlpha = 0.18; g.fillStyle = color; g.fillRect(x, y, w, h);
  g.restore();
}
