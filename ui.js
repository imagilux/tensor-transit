// Small DOM helpers and the model diagram (a 2D canvas in the inspector).
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

export function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return e;
}

// Which device holds each layer's FFN / experts in this scenario: the first GPU ('vram'), another GPU ('vram1',
// 'vram2'...: its region is `v1:<part>`, `v2:<part>`...) or RAM. A load scenario passes every part through the page
// cache, so the GPU regions are looked up first.
export function placementOf(model, P) {
  const out = [];
  // the cards after the first that hold a part, from the regions' ids
  const far = new Map();
  if (P) for (const [id, r] of P.regions) { const k = /^v(\d+):(.+)$/.exec(id); if (k) far.set(k[2], r.on || `vram${k[1]}`); }
  for (const l of model.layers) {
    const part = `L${l.i}.${model.kind === 'moe' ? 'exp' : 'ffn'}`;
    out.push(P && P.regions.has(`v:${part}`) ? 'vram' : far.has(part) ? far.get(part) : P && P.regions.has(`pc:${part}`) ? 'ram' : 'vram');
  }
  return out;
}

export function drawModel(canvas, model, place, active) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const moe = model.kind === 'moe';
  const rowH = model.layers.length > 30 ? 8 : 11;
  const W = canvas.clientWidth || 290;
  const H = 22 + model.layers.length * rowH + 6;
  // resize the backing buffer only when the size changes: resetting it on every redraw reallocates GPU memory
  if (canvas.style.height !== H + 'px') canvas.style.height = H + 'px';
  const bw = Math.round(W * dpr), bh = Math.round(H * dpr);
  if (canvas.width !== bw || canvas.height !== bh) { canvas.width = bw; canvas.height = bh; }
  const g = canvas.getContext('2d', { willReadFrequently: true }); // CPU-drawn, like the timeline
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const font = css('--font-mono');
  g.font = `9.5px ${font}`; g.textBaseline = 'middle';
  const ink3 = css('--ink-3'), attnC = css('--k-attn'), vramC = moe ? css('--k-exp') : css('--k-ffn'), ramC = css('--k-cache'), gpu2C = css('--k-gpu2');
  const hot = css('--hot'), soft = css('--accent-soft'), free = css('--k-free');
  const whereC = (w) => (w === 'ram' ? ramC : w !== 'vram' ? gpu2C : vramC); // by where the layer's experts or MLP live (any card after the first shares a colour)
  const xL = 0, xA = 28, wA = 20, xE = xA + wA + 8, right = model.loop ? 30 : 6;
  const wE = W - xE - right;
  g.fillStyle = ink3;
  g.fillText('#', xL + 2, 9);
  g.fillText('attn', xA - 1, 9);
  g.fillText(moe ? `experts · ${model.experts.used} of ${model.experts.count} per token` : `MLP · ${model.dims.ffn.toLocaleString('en')} wide`, xE, 9);
  model.layers.forEach((l, i) => {
    const y = 20 + i * rowH;
    if (active && active.layer === i) { g.fillStyle = soft; g.fillRect(0, y, W, rowH); }
    g.fillStyle = ink3; g.fillText(String(i), xL + 2, y + rowH / 2);
    // attention: filled = full attention, outlined = sliding window
    const full = l.attn === 'full';
    g.fillStyle = full ? attnC : free; g.strokeStyle = attnC; g.lineWidth = 1;
    g.fillRect(xA, y + 2, wA, rowH - 4);
    if (!full) g.strokeRect(xA + 0.5, y + 2.5, wA - 1, rowH - 5);
    if (moe) {
      const n = model.experts.count, per = n / 2, cw = wE / per, ch = (rowH - 3) / 2;
      const picks = active && active.layer === i && active.experts ? new Set(active.experts) : null;
      for (let k = 0; k < n; k++) {
        const cx = xE + (k % per) * cw, cy = y + 1 + Math.floor(k / per) * (ch + 1);
        g.fillStyle = picks && picks.has(k) ? hot : whereC(place[i]);
        g.globalAlpha = picks && picks.has(k) ? 1 : 0.55;
        g.fillRect(cx, cy, Math.max(1, cw - 0.6), ch);
      }
      g.globalAlpha = 1;
    } else {
      const maxB = Math.max(...model.layers.map((x) => (x.groups.ffn || { bytes: 0 }).bytes));
      const w = ((l.groups.ffn || { bytes: 0 }).bytes / maxB) * wE;
      g.fillStyle = whereC(place[i]);
      g.globalAlpha = active && active.layer === i ? 1 : 0.6;
      g.fillRect(xE, y + 2, w, rowH - 4);
      g.globalAlpha = 1;
    }
  });
  if (model.loop) {
    const { start, end, count } = model.loop;
    const y0 = 20 + start * rowH + 1, y1 = 20 + end * rowH - 1, x = W - right + 8;
    g.strokeStyle = ink3; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x - 4, y0); g.lineTo(x, y0); g.lineTo(x, y1); g.lineTo(x - 4, y1); g.stroke();
    g.fillStyle = ink3; g.fillText(`×${count}`, x + 3, (y0 + y1) / 2);
  }
}
