// Tensor Transit: wiring. Data comes in (bundled files + the artifact database), the scene and the timeline
// draw it, and ideas go back to Claude through the same database.
import { Scene } from './scene.js';
import { Sim, fmtBytes, fmtTime, fmtRate, KIND_LABEL, KIND_TOKEN } from './sim.js';
import { compileMachine, checkMachine } from './machine.js';
import { Timeline } from './timeline.js';
import { loadBundled, connect, localIdeas, saveLocalIdea, localGet, localSet } from './channel.js';
import { modelFromGguf, checkModel, slug } from './gguf.js';
import { el, drawModel, placementOf } from './ui.js';
import { partsOf, defaultPlan, budget, estimate, flags, autoFit, autoPlace, partCost, planScenario, planLifecycle, canLifecycle, prefillSeconds, calFor, useMachine, otherCards, canGpu2, REF } from './planner.js';
import { explainStep } from './explain.js';

const $ = (id) => document.getElementById(id);
const PLANS_KEY = 'tensor-transit:plans2'; // plan definitions; their scenarios are rebuilt on load
const OLD_PLANS_KEY = 'tensor-transit:plans'; // version 1 stored whole scenarios
const EXPLAIN_KEY = 'tensor-transit:explain';
const MY_SCENARIOS_KEY = 'tensor-transit:my-scenarios'; // scenarios you added, kept here when the shared store is out
const MY_MODELS_KEY = 'tensor-transit:my-models';
const HIDDEN_KEY = 'tensor-transit:hidden'; // built-ins you removed (mirrors prefs/sidebar in the shared store)
const MACHINE_KEY = 'tensor-transit:machine'; // the machine shown
const MY_MACHINES_KEY = 'tensor-transit:my-machines'; // machines you added, kept here when the shared store is out
const DEFAULT_MACHINE = REF.machine; // the bundled machine, the one the calibration was measured on
// A static copy of the page (GitHub Pages: tools/build_site.py adds <meta name="tensor-transit:mode" content="static">)
// has no channel to Claude: it drops the ideas panel and the "Ask Claude" / "Send to Claude" entries. On claude.ai
// (and in the local preview) they stay.
const STATIC = (document.querySelector('meta[name="tensor-transit:mode"]') || {}).content === 'static';
const unlessStatic = (entry) => (STATIC ? null : entry);
const S = {
  bundledModels: new Map(), dbModels: new Map(), localModels: new Map(), localScenarios: new Map(),
  hidden: { scenarios: new Set(), models: new Set() }, menuAnchor: null, menuKey: null,
  plans: new Map(), planDefs: new Map(), drafts: new Map(), plan: null, planModel: null, lastCell: null, brush: null,
  page: 'details', // the right panel's page: details, plan (the placement planner) or key
  phaseNow: null, speedManual: false, explainOpen: false, explainKey: '', explainAt: 0, simOpts: { start: 'disk', prompt: 1024, answer: 3 },
  bundledMachines: new Map(), dbMachines: new Map(), localMachines: new Map(), derived: new Map(), wantMachine: null,
  machine: null, models: new Map(), bundled: new Map(), pushed: new Map(), pushedModels: new Map(), ideas: [], local: [],
  current: null, P: null, t: 0, playing: false, speed: 1, focus: 'system', sel: null, picking: false, draft: null,
  chan: null, dbState: 'connecting', openIdea: null, lastKey: '', lastLive: 0, sim: null, scene: null, timeline: null, state: null,
};

boot().catch((err) => {
  console.error(err);
  $('now-rows').textContent = `Could not start: ${err.message}`;
});

async function boot() {
  const data = await loadBundled();
  for (const d of data.machines) S.bundledMachines.set(d.id, { ...d, _builtin: true });
  for (const d of localGet(MY_MACHINES_KEY, [])) S.localMachines.set(d.id, { ...d, _local: true });
  for (const m of data.models) S.bundledModels.set(m.id, m);
  for (const s of data.scenarios) S.bundled.set(s.id, s);
  for (const m of localGet(MY_MODELS_KEY, [])) S.localModels.set(m.id, m);
  for (const sc of localGet(MY_SCENARIOS_KEY, [])) S.localScenarios.set(sc.id, { ...sc, _local: true });
  applyHidden(localGet(HIDDEN_KEY, null));
  rebuildModels();
  // the machine: the one a linked scenario was made for, else the one shown last time, else the bundled one
  const want = decodeURIComponent((location.hash || '').slice(1));
  const linked = scenarioById(want);
  S.wantMachine = (linked && linked.machine) || localGet(MACHINE_KEY, null) || DEFAULT_MACHINE;
  setMachineCore(machineDesc(S.wantMachine) ? S.wantMachine : DEFAULT_MACHINE, false); // a machine not loaded yet stays wanted
  try {
    S.scene = new Scene({ host: $('stage'), labels: $('labels'), machine: S.machine, onSelect, onHover: () => {} });
  } catch (err) {
    console.error(err);
    $('nogl').hidden = false;
  }
  S.timeline = new Timeline($('tl'), { onSeek: (t) => { S.t = t; setPlaying(false); }, onPhase: jumpToPhase });
  S.timeline.setLanes(S.machine.lanes);
  if (STATIC) $('ideas-sec').hidden = true;
  wireControls();
  wireDrop();
  S.local = localIdeas();
  loadPlans();
  buildDerived();
  try { setExplain(localStorage.getItem(EXPLAIN_KEY) === '1', false); } catch { /* storage may be blocked */ }
  const pick = scenarioById(want); // plans and the planner's scenarios exist only now
  const first = pick && (pick.machine || DEFAULT_MACHINE) === S.machine.id ? want : scenarioById('inkling-lifecycle') && S.machine.id === DEFAULT_MACHINE ? 'inkling-lifecycle' : (allScenarios()[0] || {}).id;
  if (first) selectScenario(first); else showNoScenario();
  renderCrumbs();
  renderMachineBox();
  renderSide();
  setDbState('connecting');
  connect({
    onScenarios: (docs) => {
      S.pushed = new Map(docs.filter((d) => d.events).map((d) => { const id = d.id || d._id; return [id, { ...d, id, _pushed: true, _mine: d.by === 'you' }]; }));
      renderSide();
      if (S.pushed.has(S.current)) selectScenario(S.current, true);
    },
    onModels: (docs) => {
      S.dbModels = new Map(docs.filter((d) => d.layers).map((d) => { const id = d.id || d._id; return [id, { ...d, id, _db: true, _mine: d.by === 'you' }]; }));
      rebuildModels();
      loadPlans();
      renderSide();
    },
    onMachines: (docs) => {
      S.dbMachines = new Map(docs.filter((d) => d.schema).map((d) => { const id = d.id || d._id; return [id, { ...d, id, _db: true, _mine: d.by === 'you' }]; }));
      // a machine chosen last time may arrive only now; the one shown may have changed or gone
      if (S.wantMachine !== S.machine.id && machineDesc(S.wantMachine)) switchMachine(S.wantMachine, { quiet: true });
      else if (!machineDesc(S.machine.id)) switchMachine(DEFAULT_MACHINE, { quiet: true });
      renderMachineBox();
    },
    onPrefs: (docs) => {
      const d = docs.find((x) => x._id === 'sidebar');
      if (d) { applyHidden(d); localSet(HIDDEN_KEY, hiddenDoc()); renderSide(); }
    },
    onIdeas: (docs) => { S.ideas = docs.sort((a, b) => (b.createdAt || '').localeCompare(a.createdAt || '')); renderSide(); if (S.openIdea) showIdea(S.openIdea); },
    onState: setDbState,
  }).then((ch) => { S.chan = ch; renderSide(); });
  window.addEventListener('hashchange', () => { const id = decodeURIComponent(location.hash.slice(1)); if (scenarioById(id) && id !== S.current) selectScenario(id); });
  const mq = matchMedia('(prefers-color-scheme: dark)');
  mq.addEventListener('change', themeChanged);
  new MutationObserver(themeChanged).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  requestAnimationFrame(frame);
}

function themeChanged() { if (S.scene) S.scene.refreshTheme(); S.timeline.dirty = true; S.lastKey = ''; }

// ---------- machines ----------
// The catalog: the bundled machine, machines in the shared store (Claude's and yours), and yours kept in this
// browser. A machine is a tensor-transit/machine/2 description; machine.js compiles it into the map's model.
function machineDesc(id) { return id && (S.dbMachines.get(id) || S.localMachines.get(id) || S.bundledMachines.get(id)); }
function allMachines() {
  const out = [...S.bundledMachines.values()];
  for (const d of [...S.dbMachines.values()].sort(byNewest)) if (!S.bundledMachines.has(d.id)) out.push(d);
  for (const d of [...S.localMachines.values()].sort(byNewest)) if (!S.bundledMachines.has(d.id) && !S.dbMachines.has(d.id)) out.push(d);
  return out;
}
function machineChip(d) {
  if (d._builtin) return el('span', { class: 'chip', text: 'built-in' });
  if (d._db) return el('span', { class: d._mine ? 'chip' : 'chip claude', text: d._mine ? 'yours' : 'from Claude' });
  return el('span', { class: 'chip', text: 'this browser' });
}
// Make `id` the machine everything works on: the engine, the planner's calibration, the timeline's lanes.
function setMachineCore(id, remember = true) {
  const d = machineDesc(id);
  S.machine = compileMachine(d);
  S.sim = new Sim(S.machine);
  useMachine(S.machine);
  if (remember) { localSet(MACHINE_KEY, id); S.wantMachine = id; }
  $('machine-line').textContent = S.machine.summary;
}
// Switch the view to another machine: the map is rebuilt, scenarios are the ones made for it.
function switchMachine(id, { select = null, quiet = false } = {}) {
  if (!machineDesc(id)) return;
  const was = S.machine && S.machine.id;
  setPlaying(false);
  setMachineCore(id);
  if (S.scene) S.scene.setMachine(S.machine);
  S.timeline.setLanes(S.machine.lanes);
  S.focus = 'system';
  S.sel = S.sel && S.sel.type === 'model' ? S.sel : null;
  S.plans.clear();
  loadPlans();
  buildDerived();
  const next = select || (allScenarios().find((x) => S.P && x.model === S.P.scn.model) || allScenarios()[0] || {}).id;
  if (next) selectScenario(next); else showNoScenario();
  // splits drafted for the other machine do not carry over: an open planner starts from this machine's scenario
  S.drafts.clear();
  if (S.plan && S.planModel) { const m = S.models.get(S.planModel); S.plan = m ? scenarioPlan(m) || defaultPlan(m, null) : null; }
  renderCrumbs();
  renderMachineBox();
  renderSide();
  renderInspector();
  if (!quiet && was !== id) toast(`Showing ${S.machine.name}: ${S.machine.summary}.`);
}
// A machine with nothing to play (no GPU to plan for, and no scenario made for it): the map alone.
function showNoScenario() {
  S.current = null;
  S.P = null;
  S.state = null;
  $('scn-title').textContent = '';
  $('clock').replaceChildren(el('b', { text: '0 ms' }), ' / 0 ms');
  $('now-rows').replaceChildren(el('div', { class: 'row' }, el('span', { class: 'what', text: `No scenario for ${S.machine.name} yet: add one from the sidebar.` })));
  if (S.scene) S.scene.setScenario(null);
  S.timeline.setScenario(null);
}
// Scenarios for a machine that has none measured: one per model, from the planner (auto-fit placement, speeds
// derived from the bundled machine's measurements). Rebuilt on every switch, never stored.
function buildDerived() {
  S.derived.clear();
  if (S.machine.id === DEFAULT_MACHINE || !S.machine.nodes.vram) return;
  // the whole story first (models with a load calibration), then single decode tokens
  for (const m of [...visibleModels()].sort((a, b) => canLifecycle(b) - canLifecycle(a))) {
    try {
      const plan = autoFit(m, defaultPlan(m, null), S.machine);
      const B = budget(m, plan, S.machine);
      const id = `auto-${S.machine.id}-${m.id}`;
      const where = planLabel(m, plan).split(' · ')[0];
      const summary = `Made by the planner for ${S.machine.name}: auto-fit placement (${where === 'all in VRAM' ? 'everything in VRAM' : where}), timings derived from ${REF.name}'s measurements, so read them as estimates.${B.fits ? '' : ' Even with every expert or MLP layer in RAM this does not fit in VRAM.'} Plan your own split with Plan placement.`;
      const scn = canLifecycle(m)
        ? planLifecycle(m, plan, S.machine, { id, title: `${m.name} · from disk to answer`, summary, start: 'disk', prompt: 1024, answer: 3 })
        : planScenario(m, plan, S.machine, { id, title: `${m.name} · one decode token`, summary });
      if (scn) S.derived.set(id, { ...scn, _derived: true });
    } catch (err) { console.error(err); }
  }
}

// ---------- scenarios ----------
// Scenarios, in list order: from the shared store (Claude's and yours), yours kept in this browser, your plans,
// the built-ins you have not removed, then the planner's for a machine without measured ones. Only the ones made
// for the machine shown are listed (no machine named: the bundled one). A hidden built-in still opens from a link.
const byNewest = (a, b) => (b.createdAt || '').localeCompare(a.createdAt || '');
const forMachine = (sc) => (sc.machine || DEFAULT_MACHINE) === S.machine.id;
function allScenarios() {
  const out = [...S.pushed.values()].filter(forMachine).sort(byNewest);
  out.push(...[...S.localScenarios.values()].filter(forMachine).sort(byNewest));
  out.push(...[...S.planDefs.keys()].reverse().map((id) => S.plans.get(id)).filter(Boolean));
  for (const s of S.bundled.values()) if (forMachine(s) && !S.pushed.has(s.id) && !S.localScenarios.has(s.id) && !S.hidden.scenarios.has(s.id)) out.push(s);
  out.push(...S.derived.values());
  return out;
}
function scenarioById(id) { return id && (S.pushed.get(id) || S.localScenarios.get(id) || S.plans.get(id) || S.bundled.get(id) || S.derived.get(id)); }
// Models: built-ins, then yours in this browser, then the shared store's (the later one wins on the same id).
// A removed built-in stays loaded, so the scenarios that use it keep working; it is only left out of the list.
function rebuildModels() { S.models = new Map([...S.bundledModels, ...S.localModels, ...S.dbModels]); }
function visibleModels() {
  return [...S.models.values()].filter((m) => !(S.hidden.models.has(m.id) && !S.dbModels.has(m.id) && !S.localModels.has(m.id)));
}
function applyHidden(doc) {
  S.hidden.scenarios = new Set((doc && doc.scenarios) || []);
  S.hidden.models = new Set((doc && doc.models) || []);
}
function hiddenDoc() { return { scenarios: [...S.hidden.scenarios], models: [...S.hidden.models], updatedAt: new Date().toISOString() }; }
function saveHidden() {
  localSet(HIDDEN_KEY, hiddenDoc());
  if (S.chan) S.chan.savePrefs('sidebar', hiddenDoc()).catch(() => {});
}
const stripDoc = (d) => Object.fromEntries(Object.entries(d).filter(([k]) => !k.startsWith('_')));
function saveLocalScenarios() { localSet(MY_SCENARIOS_KEY, [...S.localScenarios.values()].map(stripDoc)); }
function saveLocalModels() { localSet(MY_MODELS_KEY, [...S.localModels.values()].map(stripDoc)); }

function selectScenario(id, keepTime = false) {
  const scn = scenarioById(id);
  if (!scn) return;
  // a scenario made for another machine of the catalog brings its machine along
  const on = scn.machine || DEFAULT_MACHINE;
  if (S.machine && on !== S.machine.id && machineDesc(on)) { switchMachine(on, { select: id }); return; }
  S.current = id;
  S.P = S.sim.prepare(scn);
  if (!keepTime) { S.t = 0; setPlaying(false); }
  S.phaseNow = S.sim.phaseAt(S.P, S.t);
  S.speedManual = false;
  setSpeed(S.phaseNow ? S.phaseNow.speed : scn.speed || 1);
  S.explainKey = '';
  if (S.scene) S.scene.setScenario(S.P);
  S.timeline.setScenario(S.P);
  renderCrumbs(); // which memory maps the top bar offers can follow the scenario
  $('scn-title').textContent = scn.title || id;
  try { if (location.hash.slice(1) !== id) history.replaceState(null, '', '#' + id); } catch { /* sandboxed frames may refuse */ }
  S.lastKey = '';
  renderSide();
  renderInspector();
}

// ---------- frame loop ----------
let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  const P = S.P;
  if (P && S.playing) {
    S.t += dt * S.speed;
    if (S.t >= P.duration) { S.t = P.duration; setPlaying(false); }
    S.timeline.follow(S.t);
  }
  if (P) trackPhase(S.playing);
  // While playing, the view redraws at most 30 times a second (timing stays exact): half the repaints for the
  // GPU driver. Paused, every frame is checked, and the map and timeline draw only what changed.
  if (!P && S.scene) S.scene.update(null, now, false);
  if (P && (!S.playing || now - (S.drawnAt || 0) >= 32)) {
    S.drawnAt = now;
    S.state = S.sim.at(P, S.t);
    if (S.scene) S.scene.update(S.state, now, S.playing);
    S.timeline.draw(S.t);
    updateClock();
    updateNow(S.state);
    if (now - S.lastLive > 120) { S.lastLive = now; updateLive(S.state); }
  }
  requestAnimationFrame(frame);
}

// Playback speed: the nearest option of the speed menu.
function setSpeed(v) {
  const sel = $('speed');
  let best = sel.options[0];
  for (const o of sel.options) if (Math.abs(Math.log(+o.value / v)) < Math.abs(Math.log(+best.value / v))) best = o;
  sel.value = best.value;
  S.speed = +best.value;
}
// Phases (load, prompt, answer) run at their own speed, and during playback the timeline zooms to the phase
// being played. Scrubbing into a phase sets its speed too. A speed you pick by hand holds until the next phase.
function trackPhase(zoom) {
  const ph = S.sim.phaseAt(S.P, S.t);
  if (ph === S.phaseNow) return;
  S.phaseNow = ph;
  if (!ph) return;
  S.speedManual = false;
  setSpeed(ph.speed);
  if (zoom) S.timeline.zoomTo(ph.start, ph.end);
}
function jumpToPhase(ph) {
  S.t = ph.start;
  S.phaseNow = ph;
  S.speedManual = false;
  setSpeed(ph.speed);
  S.timeline.zoomTo(ph.start, ph.end);
  S.explainKey = '';
}

function setPlaying(on) {
  if (on && S.P && S.t >= S.P.duration - 1e-12) S.t = 0;
  if (on && S.P && S.P.phases.length) {
    const ph = S.sim.phaseAt(S.P, S.t);
    if (ph) {
      if (ph !== S.phaseNow || !S.speedManual) { S.speedManual = false; setSpeed(ph.speed); }
      const tl = S.timeline;
      if (tl.span > (ph.end - ph.start) * 1.5 || S.t < tl.v0 || S.t > tl.v1) tl.zoomTo(ph.start, ph.end);
    }
    S.phaseNow = ph;
  }
  S.playing = on;
  $('app').classList.toggle('playing', on);
  const b = $('b-play');
  b.dataset.playing = on ? 'true' : 'false';
  b.setAttribute('aria-label', on ? 'Pause' : 'Play');
}

function updateClock() {
  const d = S.P.duration;
  const text = `${fmtTime(S.t, d)} / ${fmtTime(d, d)}`;
  const c = $('clock');
  if (c.dataset.v !== text) { c.dataset.v = text; c.replaceChildren(el('b', { text: fmtTime(S.t, d) }), ` / ${fmtTime(d, d)}`); }
}

function updateNow(state) {
  const rows = [];
  const g = state.units.gpu, c = state.units.cpu;
  if (g) rows.push(['GPU', g.op === 'idle' ? `Waiting · ${g.label}` : g.label]);
  otherGpus().forEach((gid, k) => { const u = state.units[gid]; if (u) rows.push([`GPU ${k + 2}`, u.op === 'idle' ? `Waiting · ${u.label}` : u.label]); });
  if (c) rows.push(['CPU', c.op === 'idle' ? `Busy · ${c.label}` : c.label]);
  for (const e of state.xfers.slice(0, 2)) {
    const rate = e.d > 0 && e.bytes ? ` · ${fmtRate(e.bytes / e.d)}` : '';
    rows.push([e.op === 'alloc' ? 'Memory' : 'Bus', `${e.label}${e.bytes ? ' · ' + fmtBytes(e.bytes) : ''}${rate}`]);
  }
  if (!rows.length) {
    const passed = S.P.marks.filter((m) => m.start <= S.t + 1e-12).pop();
    rows.push(['', passed ? `${passed.label} (${fmtTime(passed.start, S.P.duration)})` : 'Nothing is running at this instant']);
  }
  // a whole-story scenario, paused at its first instant: say where things stand before anything moves
  if (!S.playing && S.t <= 1e-12 && S.P.phases.length && S.P.marks[0] && S.P.marks[0].start <= 1e-12) {
    rows.splice(0, rows.length, ['', `${S.P.marks[0].label} · press play to start`]);
  }
  const key = rows.map((r) => r.join('|')).join('/');
  // while playing, the rows change at most ten times a second (paused or stepping, at once)
  const now = performance.now();
  if (key !== S.nowKey && (!S.playing || now - (S.nowAt || 0) > 100)) {
    S.nowKey = key;
    S.nowAt = now;
    $('now-rows').replaceChildren(...rows.map(([who, what]) => el('div', { class: 'row' }, el('span', { class: 'who', text: who }), el('span', { class: 'what', text: what }))));
  }
  updateExplain(state);
}

// ---------- step explanations (the step card, expanded) ----------
function setExplain(on, save = true) {
  S.explainOpen = on;
  const b = $('now-toggle');
  b.setAttribute('aria-expanded', on ? 'true' : 'false');
  b.setAttribute('aria-label', on ? 'Hide the explanation' : 'Explain this step');
  b.title = `${on ? 'Hide the explanation' : 'Explain this step'} (E)`;
  $('now-explain').hidden = !on;
  S.explainKey = '';
  if (save) try { localStorage.setItem(EXPLAIN_KEY, on ? '1' : '0'); } catch { /* storage may be blocked */ }
  if (on && S.state) updateExplain(S.state, true);
}
// The GPUs after the first one (`gpu1`, `gpu2`...), which a scenario may run steps on.
function otherGpus() { return ((S.machine && S.machine.gpus) || []).slice(1); }
// The step the card explains: what a GPU computes (the first one, else another), else the CPU, else the first
// transfer, else who waits.
function primaryStep(state) {
  const g = state.units.gpu, c = state.units.cpu;
  if (g && g.op === 'compute') return g;
  const far = otherGpus().map((gid) => state.units[gid]).find((u) => u && u.op === 'compute');
  if (far) return far;
  if (c && c.op === 'compute') return c;
  if (state.xfers.length) return state.xfers[0];
  return g || c || null;
}
function updateExplain(state, force = false) {
  if (!S.explainOpen || !S.P) return;
  const e = primaryStep(state);
  const ph = S.sim.phaseAt(S.P, state.t);
  const text = e ? explainStep(e, S.P, S.models.get(S.P.scn.model), S.machine) : null;
  const key = `${S.current}|${ph ? ph.i : '-'}|${e ? e.i : '-'}`;
  if (key === S.explainKey) return;
  const now = performance.now();
  // while playing, steps change faster than anyone can read: refresh at most every 1.4 s
  if (!force && S.playing && now - S.explainAt < 1400) return;
  S.explainKey = key;
  S.explainAt = now;
  const kids = [];
  if (ph && ph.about) kids.push(el('div', {}, el('div', { class: 'h' }, 'Phase', el('span', { text: ` · ${ph.label}` })), el('p', { text: ph.about })));
  if (e && text) kids.push(el('div', {}, el('div', { class: 'h' }, 'This step', el('span', { text: ` · ${e.label || e.op}` })), el('p', { text })));
  if (!kids.length) kids.push(el('p', { text: S.P.scn.summary || 'Nothing is running at this instant.' }));
  $('now-explain').replaceChildren(...kids);
}

// ---------- controls ----------
function wireControls() {
  $('b-play').addEventListener('click', () => setPlaying(!S.playing));
  $('b-prev').addEventListener('click', () => { S.t = S.sim.nextBoundary(S.P, S.t, -1); setPlaying(false); });
  $('b-next').addEventListener('click', () => { S.t = S.sim.nextBoundary(S.P, S.t, 1); setPlaying(false); });
  $('speed').addEventListener('change', (e) => { S.speed = +e.target.value; S.speedManual = true; });
  $('now-toggle').addEventListener('click', () => setExplain(!S.explainOpen));
  $('b-fit').addEventListener('click', () => S.timeline.fit());
  $('new-idea').addEventListener('click', () => openComposer());
  $('toggle-side').addEventListener('click', () => toggleSide(true));
  $('toggle-insp').addEventListener('click', () => toggleInsp(true));
  $('close-side').addEventListener('click', () => toggleSide(true));
  restoreLayout();
  for (const mq of [MQ_NARROW, MQ_MEDIUM]) mq.addEventListener('change', syncPanelButtons);
  $('main').addEventListener('pointerdown', (ev) => { if (!ev.target.closest('#side, #toggle-side') && $('app').classList.contains('show-side')) { $('app').classList.remove('show-side'); syncPanelButtons(); } });
  window.addEventListener('keydown', (ev) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement && document.activeElement.tagName);
    if (typing) return;
    if (ev.key === ' ') { ev.preventDefault(); setPlaying(!S.playing); }
    else if (ev.key === 'ArrowRight') { S.t = S.sim.nextBoundary(S.P, S.t, 1); setPlaying(false); }
    else if (ev.key === 'ArrowLeft') { S.t = S.sim.nextBoundary(S.P, S.t, -1); setPlaying(false); }
    else if ((ev.key === 'e' || ev.key === 'E') && !ev.ctrlKey && !ev.metaKey && !ev.altKey) setExplain(!S.explainOpen);
    else if (ev.key === '[' && !ev.ctrlKey && !ev.metaKey && !ev.altKey) toggleSide();
    else if (ev.key === ']' && !ev.ctrlKey && !ev.metaKey && !ev.altKey) toggleInsp();
    else if (ev.key === 'Escape') {
      if (S.menuAnchor) closeMenu();
      else if (S.picking) setPicking(false);
      else if (S.focus !== 'system') setFocus(parentFocus(S.focus));
    }
  });
}

// ---------- side panels ----------
// Wide screens dock both panels and can collapse them; from 1280 px down the sidebar is a drawer, and from
// 980 px down the details panel is one too. An open panel carries its own close button in its outer top corner;
// the top bar's button for a panel shows only while that panel is closed, to bring it back. [ and ] do both.
const MQ_NARROW = matchMedia('(max-width: 980px)');
const MQ_MEDIUM = matchMedia('(max-width: 1280px)');
const LAYOUT_KEY = 'tensor-transit:layout';
const sideDocked = () => !MQ_MEDIUM.matches;
const inspDocked = () => !MQ_NARROW.matches;
function saveLayout() {
  const app = $('app');
  try { localStorage.setItem(LAYOUT_KEY, JSON.stringify({ side: !app.classList.contains('side-collapsed'), insp: !app.classList.contains('insp-collapsed') })); } catch { /* storage may be blocked */ }
}
function restoreLayout() {
  try {
    const l = JSON.parse(localStorage.getItem(LAYOUT_KEY) || '{}');
    $('app').classList.toggle('side-collapsed', l.side === false);
    $('app').classList.toggle('insp-collapsed', l.insp === false);
  } catch { /* storage may be blocked */ }
  syncPanelButtons();
}
const sideOpen = () => (sideDocked() ? !$('app').classList.contains('side-collapsed') : $('app').classList.contains('show-side'));
const inspOpen = () => (inspDocked() ? !$('app').classList.contains('insp-collapsed') : $('app').classList.contains('show-insp'));
// The keyboard focus follows a panel when a button moved it (`byButton`) or when the focus was inside it: to the
// panel's close button once it is open, to the top bar's button once it is closed. The button that was clicked
// is hidden by then, and a focus left on a hidden element is lost.
function followPanel(which, byButton, had) {
  if (!byButton && !had) return;
  const b = $((which === 'side' ? sideOpen() : inspOpen()) ? `close-${which}` : `toggle-${which}`);
  if (b) b.focus({ preventScroll: true });
}
function toggleSide(byButton = false) {
  const app = $('app'), had = $('side').contains(document.activeElement);
  if (sideDocked()) { app.classList.toggle('side-collapsed'); saveLayout(); } else app.classList.toggle('show-side');
  syncPanelButtons();
  followPanel('side', byButton, had);
}
function toggleInsp(byButton = false) {
  const app = $('app'), had = $('insp').contains(document.activeElement);
  if (inspDocked()) { app.classList.toggle('insp-collapsed'); saveLayout(); } else app.classList.toggle('show-insp');
  syncPanelButtons();
  followPanel('insp', byButton, had);
}
function showInsp() {
  const app = $('app');
  if (inspDocked()) { if (app.classList.contains('insp-collapsed')) { app.classList.remove('insp-collapsed'); saveLayout(); } } else app.classList.add('show-insp');
  syncPanelButtons();
}
function syncPanelButtons() {
  const set = (b, open, what, key) => {
    b.hidden = open; // an open panel has its own close button
    b.setAttribute('aria-expanded', open ? 'true' : 'false');
    b.setAttribute('aria-label', `${open ? 'Hide' : 'Show'} ${what}`);
    b.title = `${open ? 'Hide' : 'Show'} ${what} (${key})`;
  };
  set($('toggle-side'), sideOpen(), 'scenarios, models and ideas', '[');
  set($('toggle-insp'), inspOpen(), 'details', ']');
}

// ---------- focus & selection ----------
// What a zoom level is called: the system, the CPU and RAM, each GPU and its memory, then each card's short name.
function focusLabel(id) {
  if (id === 'system' || !id) return 'System';
  const n = S.machine.nodes[id];
  if (!n) return id;
  const k = (S.machine.gpus || []).indexOf(n.kind === 'vram' ? n.parent : id);
  if (n.kind === 'gpu') return k > 0 ? `GPU ${k + 1}` : 'GPU';
  if (n.kind === 'vram') return k > 0 ? `VRAM ${k + 1}` : 'VRAM';
  // a machine with several CPUs names each of them and each memory bank (`short`)
  return ((n.kind === 'cpu' || n.kind === 'ram') && n.short) || { cpu: 'CPU', ram: 'RAM' }[n.kind] || n.short || n.label;
}
const parentFocus = (id) => { const n = S.machine.nodes[id]; return n && n.kind === 'vram' ? n.parent : 'system'; };
function setFocus(id) {
  S.focus = id;
  if (S.scene) S.scene.frameFocus(id);
  S.sel = { type: 'node', id: id === 'system' ? null : id };
  renderCrumbs();
  renderInspector();
}
function renderCrumbs() {
  if (!S.machine) return;
  const N = S.machine.nodes, fn = N[S.focus];
  const chain = S.focus === 'system' || !fn ? ['system'] : fn.kind === 'vram' ? ['system', fn.parent, S.focus] : ['system', S.focus];
  const kids = [];
  chain.forEach((id, i) => {
    if (i) kids.push(el('span', { class: 'sep', text: '›' }));
    kids.push(el('button', { type: 'button', 'aria-current': i === chain.length - 1 ? 'true' : null, onclick: () => setFocus(id), text: focusLabel(id) }));
  });
  const gpuMem = fn && fn.kind === 'gpu' ? fn.memory : null;
  if (gpuMem) kids.push(el('span', { class: 'sep', text: '·' }), el('button', { type: 'button', onclick: () => setFocus(gpuMem), text: `${focusLabel(gpuMem)} map` }));
  if (S.focus === 'system') {
    kids.push(el('span', { class: 'sep', text: '·' }));
    if (N.vram) kids.push(el('button', { type: 'button', onclick: () => setFocus('vram'), text: 'VRAM map' }));
    // a machine with many cards lists only the maps of those the scenario puts something on (the others open
    // from their card)
    const many = otherGpus().length > 2, used = (mem) => !!(S.P && S.P.layouts[mem] && S.P.layouts[mem].regions.length);
    for (const gid of otherGpus()) { const mem = N[gid].memory; if (!many || used(mem)) kids.push(el('button', { type: 'button', onclick: () => setFocus(mem), text: `${focusLabel(mem)} map` })); }
    kids.push(el('button', { type: 'button', onclick: () => setFocus('ram'), text: 'RAM map' }));
  }
  $('crumbs').replaceChildren(...kids);
  $('st-focus').textContent = `View: ${chain.map(focusLabel).join(' › ')}`;
  $('st-hint').textContent = mapOpen() ? 'Point at a tile to see what it holds · click to close the map · scroll to zoom'
    : S.focus !== 'system' ? 'Click it again or beside it to zoom out · scroll to zoom · drag to pan' : 'Click a part to zoom · scroll to zoom · drag to pan';
}

const mapOpen = () => !!(S.scene && S.scene.maps[S.focus]);
// Zooming back out, to the whole system as "System" in the crumbs does: an open memory map (RAM, VRAM, a drive)
// closes on any click, on it or beside it (pointing at a tile still names what it holds); any other part zoomed in
// closes when it is clicked again, or beside it. A click on a part inside it that zooms further (a GPU memory chip)
// or on a bus works as usual.
const zoomsOut = (hit) => S.focus !== 'system' && (mapOpen() || !hit || (hit.type === 'node' && hit.focus === S.focus));
function onSelect(hit) {
  if (S.picking) { if (hit) addTarget(hit); return; }
  if (zoomsOut(hit)) { setFocus('system'); return; }
  if (!hit) return;
  if (hit.type === 'node') {
    if (hit.focus && hit.focus !== S.focus) setFocus(hit.focus);
    S.sel = { type: 'node', id: hit.id };
  } else if (hit.type === 'link') S.sel = { type: 'link', id: hit.link };
  else if (hit.type === 'region') S.sel = { type: 'region', id: hit.id };
  else if (hit.type === 'free') S.sel = { type: 'free', id: hit.mem };
  S.openIdea = null;
  if (S.page === 'plan' && S.plan) S.drafts.set(S.planModel, S.plan);
  S.page = 'details';
  renderInspector();
  $('app').classList.add('show-insp'); // opens the drawer on phones; a collapsed docked panel stays collapsed
  syncPanelButtons();
}

// ---------- sidebar ----------
// A sidebar line: its content sits in an inner .tx, which slides when the line is too short for it.
const line = (cls, ...kids) => el('span', { class: cls }, el('span', { class: 'tx' }, ...kids));
const SLIDE = { onpointerenter: (ev) => slideOn(ev.currentTarget), onpointerleave: (ev) => slideOff(ev.currentTarget),
  onfocus: (ev) => slideOn(ev.currentTarget), onblur: (ev) => slideOff(ev.currentTarget) };

function renderSide() {
  const scns = allScenarios();
  $('scn-count').textContent = scns.length;
  const scnRows = scns.map((sc) => {
    const chip = scenarioChip(sc);
    const what = `scenario “${sc.title || sc.id}”`;
    // the scenario shown carries the travelling arc, visible while it plays (#app.playing)
    const arc = (r) => { if (sc.id === S.current) r.prepend(el('span', { class: 'arc-border', 'aria-hidden': 'true' })); return r; };
    const row = sc._derived ? (item) => arc(el('div', { class: 'row' }, item)) : (item, w, rm) => arc(sideRow(item, w, rm));
    return row(el('button', {
      class: 'item', type: 'button', 'aria-current': sc.id === S.current ? 'true' : null, ...SLIDE,
      onclick: () => { selectScenario(sc.id); $('app').classList.remove('show-side'); syncPanelButtons(); },
      onkeydown: (ev) => { if (ev.key === 'Delete') removeScenario(sc.id); },
    }, line('t', sc.title || sc.id), el('span', { class: 'm mono', text: sc.duration != null ? fmtTime(sc.duration) : '' }),
    line('sub', chip, chip ? ' ' : '', sc.model || '')), what, () => removeScenario(sc.id));
  });
  $('scn-list').replaceChildren(...(scnRows.length ? scnRows : [el('div', { class: 'empty', text: S.machine.id === DEFAULT_MACHINE ? 'No scenarios left.' : `No scenarios for ${S.machine.name} yet.` })]), addRow('Add scenario', scenarioMenu));
  const models = visibleModels();
  $('mdl-count').textContent = models.length;
  $('mdl-list').replaceChildren(...models.map((m) => {
    const chip = modelChip(m);
    return sideRow(el('button', {
      class: 'item', type: 'button', ...SLIDE,
      onclick: () => { S.sel = { type: 'model', id: m.id }; S.openIdea = null; S.page = 'details'; renderInspector(); showInsp(); },
      onkeydown: (ev) => { if (ev.key === 'Delete') removeModel(m.id); },
    }, line('t', m.name), el('span', { class: 'm mono', text: fmtBytes(m.totals.weights_bytes) }),
    line('sub', chip, chip ? ' ' : '', `${m.kind === 'moe' ? `MoE · ${m.experts.count} experts, ${m.experts.used} active` : 'Dense'} · ${m.dims.layers} layers · ${m.format}`)), `model ${m.name}`, () => removeModel(m.id));
  }), addRow('Add model', modelMenu));
  const ideas = [...S.ideas.map((i) => ({ ...i, _where: 'db' })), ...S.local.map((i) => ({ ...i, _where: 'local' }))];
  $('idea-count').textContent = ideas.length || '';
  if (!ideas.length) {
    $('idea-list').replaceChildren(el('div', { class: 'empty', text: 'No ideas yet. Use “New idea” to point at parts of the map and describe what you want to try.' }));
  } else {
    $('idea-list').replaceChildren(...ideas.map((i) => el('button', { class: 'item', type: 'button', ...SLIDE, onclick: () => { showIdea(i._id); showInsp(); } },
      line('t', i.title || '(untitled idea)'), ideaChip(i), line('sub', i.text || ''))));
  }
}
// A sidebar row: the item, and the red X that removes it (shown while the row is hovered or focused).
function sideRow(item, what, onRemove) {
  return el('div', { class: 'row' }, item,
    el('button', { class: 'row-x', type: 'button', title: `Remove ${what}`, 'aria-label': `Remove ${what}`, onclick: (ev) => { ev.stopPropagation(); onRemove(); } }, icon('x')));
}
function addRow(label, open) {
  const key = slug(label);
  return el('button', { class: 'item add', type: 'button', 'aria-haspopup': 'menu', 'aria-expanded': S.menuKey === key ? 'true' : 'false', 'data-menu': key,
    onclick: (ev) => open(ev.currentTarget) }, icon('plus'), el('span', { text: label }));
}
function scenarioChip(sc) {
  if (sc._derived) return el('span', { class: 'chip assumed', title: `Made by the planner for this machine, with timings derived from ${REF.name}'s measurements`, text: 'estimate' });
  if (sc._pushed) return el('span', { class: sc._mine ? 'chip' : 'chip claude', text: sc._mine ? 'yours' : 'from Claude' });
  if (sc._local) return el('span', { class: 'chip', text: 'this browser' });
  if (S.plans.has(sc.id)) return el('span', { class: 'chip', text: 'your plan' });
  return null;
}
function modelChip(m) {
  if (S.dbModels.has(m.id)) return el('span', { class: m._mine ? 'chip' : 'chip claude', text: m._mine ? 'yours' : 'from Claude' });
  if (S.localModels.has(m.id)) return el('span', { class: 'chip', text: 'this browser' });
  return null;
}
// ---------- sliding names ----------
// A line too long for the sidebar slides while its item is hovered or focused: to its end, a pause, back,
// repeat. The distance is the text's own width minus the visible width; the text's width does not change while
// it moves, so measuring again mid-slide cannot make it jump. The slide is a transform (smooth, no re-layout),
// and a leave followed by an enter within 150 ms keeps the running slide instead of restarting it.
const REDUCED_MOTION = matchMedia('(prefers-reduced-motion: reduce)');
function slideOn(item) {
  clearTimeout(item._slideStop);
  if (item._slides || REDUCED_MOTION.matches) return;
  item._slides = [];
  for (const box of item.querySelectorAll('.t, .sub')) {
    const tx = box.firstElementChild;
    if (!tx || !tx.classList.contains('tx')) continue;
    const over = Math.ceil(tx.getBoundingClientRect().width - box.clientWidth);
    if (over <= 2) continue;
    box.classList.add('sliding');
    const end = `translateX(${-(over + 2)}px)`;
    const anim = tx.animate([
      { transform: 'translateX(0)', offset: 0 }, { transform: 'translateX(0)', offset: 0.15 },
      { transform: end, offset: 0.85 }, { transform: end, offset: 1 },
    ], { duration: (0.6 + over / 30) * 1000, delay: 300, iterations: Infinity, direction: 'alternate', easing: 'ease-in-out' });
    item._slides.push([box, anim]);
  }
}
function slideOff(item) {
  clearTimeout(item._slideStop);
  item._slideStop = setTimeout(() => {
    for (const [box, anim] of item._slides || []) { anim.cancel(); box.classList.remove('sliding'); }
    item._slides = null;
  }, 150);
}

function ideaChip(i) {
  if (i._where === 'local') return el('span', { class: 'chip', text: 'this browser' });
  if (i.reply) return el('span', { class: 'chip answered', text: 'answered' });
  if (i.status === 'read') return el('span', { class: 'chip', text: 'seen' });
  return el('span', { class: 'chip new', text: 'sent' });
}

function setDbState(st, err) {
  S.dbState = st;
  const box = $('st-db');
  const text = { live: 'Live: Claude can push scenarios and read your ideas', connecting: 'Connecting to the shared store…', slow: 'The shared store is not answering yet',
    offline: STATIC ? 'Anything you add stays in this browser' : 'Offline: bundled scenarios only, ideas stay in this browser', error: `Shared store error: ${err && err.code ? err.code : 'unavailable'}` }[st] || st;
  box.className = st === 'live' ? 'live' : '';
  box.replaceChildren(el('span', { class: 'dot' }), text);
}

// ---------- the key (a page of the right panel) ----------
// What the colours and labels mean: memory kinds in the scenario shown, the buses of the machine shown, what the
// processors light up with, and the tags on every figure.
function keySection() {
  const row = (style, label, note, cls = 'sw') => [el('i', { class: cls, style }), el('span', {}, label, note ? el('span', { class: 'kn', text: ` · ${note}` }) : null)];
  const P = S.P;
  const kinds = P ? new Set([...P.regions.values()].map((r) => r.kind)) : new Set();
  const order = ['weights.attn', 'weights.experts', 'weights.ffn', 'weights.head', 'weights.embed', 'kv', 'compute', 'pagecache', 'vision', 'file', 'os'];
  const mem = order.filter((k) => kinds.has(k)).flatMap((k) => row(`background: var(${KIND_TOKEN[k]})`, KIND_LABEL[k]));
  if (kinds.has('kv')) mem.push(...row('background: color-mix(in srgb, var(--k-kv) 32%, var(--k-free))', 'Reserved, not written yet', 'pale tiles'));
  mem.push(...row('background: var(--k-free)', 'Free'), ...row('background: var(--k-res)', 'Reserved', 'firmware, the iGPU carve-out'));
  const BUS = [['pcie5', '--l-pcie5', 'PCIe 5.0'], ['pcie4', '--l-pcie4', 'PCIe 4.0'], ['pcie3', '--l-pcie3', 'PCIe 3.0'], ['ddr', '--l-ddr', 'Memory channels (DDR)'],
    ['gddr', '--l-gddr', 'GPU memory (GDDR)'], ['fabric', '--l-fabric', 'Fabric between CPU dies'], ['sata', '--ink-3', 'SATA']];
  const kindsOn = new Set(S.machine.links.map((l) => l.kind));
  const buses = BUS.filter(([k]) => kindsOn.has(k)).flatMap(([, tok, label]) => row(`background: var(${tok})`, label, null, 'sw bus'));
  if (S.machine.links.some((l) => l.dashed)) buses.push(...row('background: repeating-linear-gradient(90deg, var(--ink-3) 0 5px, transparent 5px 9px)', 'Unused slot', null, 'sw bus'));
  const work = [...row('background: var(--k-attn)', 'Attention'), ...row('background: var(--k-exp)', 'Experts'), ...row('background: var(--k-ffn)', 'MLP'),
    ...row('background: var(--k-head)', 'Output head, embeddings'), ...row('background: var(--k-act)', 'Activations', 'the state passed between layers and processors'),
    ...row('background: repeating-linear-gradient(135deg, var(--ink-3) 0 2px, transparent 2px 4px)', 'Waiting', 'kernel launches and syncs, on the timeline')];
  const tag = (cls, text, note) => [el('span', { class: `chip ${cls}`, text }), el('span', { class: 'kn', text: note })];
  return [
    el('section', {}, el('h3', { text: P ? 'Memory tiles · this scenario' : 'Memory tiles' }), el('div', { class: 'key-rows' }, ...mem)),
    el('section', {}, el('h3', { text: 'Buses' }),
      el('p', { class: 'pl-note', style: 'margin-bottom:8px', text: 'Packets ride a bus for every transfer, in the colour of what they carry, and a bus glows with its load.' }),
      el('div', { class: 'key-rows' }, ...buses)),
    el('section', {}, el('h3', { text: 'Processors' }),
      el('p', { class: 'pl-note', style: 'margin-bottom:8px', text: "Each GPU's compute units and the CPU's cores light up in the colour of the work they run." }),
      el('div', { class: 'key-rows' }, ...work)),
    el('section', {}, el('h3', { text: 'Figures' }), el('div', { class: 'key-tags' },
      ...tag('measured', 'measured', 'taken on that machine'), ...tag('spec', 'spec', 'a vendor or reference figure'), ...tag('assumed', 'assumed', 'not confirmed'),
      ...tag('assumed', 'derived', `scaled from ${REF.name}'s measurements`), ...tag('assumed', 'estimate', 'a scenario the planner made for a machine'))),
  ];
}

// ---------- the right panel's pages ----------
const PAGES = {
  details: { label: 'Details', icon: 'details', hint: 'The part you clicked, the scenario, the model, memory in use' },
  plan: { label: 'Plan placement', icon: 'plan', hint: "Move a model's parts between the GPUs' VRAM and RAM: fit, speed, flags" },
  key: { label: 'Key', icon: 'key', hint: 'What the colours and labels mean' },
};
function setPage(page) {
  if (page === 'plan') { openPlanner(S.P ? S.P.scn.model : S.planModel); return; } // the scenario's model, with any split you drafted for it
  if (S.page === 'plan' && S.plan) S.drafts.set(S.planModel, S.plan);
  S.page = page;
  renderInspector();
  $('insp').scrollTop = 0;
  showInsp();
}
function pageMenu(anchor) {
  openMenu(anchor, Object.entries(PAGES).map(([id, p]) => ({ ...p, current: S.page === id, run: () => setPage(id) })));
}
function panelHead() {
  const caret = el('span', { class: 'caret' });
  caret.innerHTML = CARET;
  // the page menu on the left, the panel's close button in its outer corner; the planner's verdict goes on a
  // second line (renderInspector appends it)
  return el('div', { class: 'insp-head' }, el('button', {
    class: 'page-btn', type: 'button', 'aria-haspopup': 'menu', 'aria-expanded': S.menuKey === 'page' ? 'true' : 'false', 'data-menu': 'page', title: 'Show details, the placement planner or the key',
    onclick: (ev) => pageMenu(ev.currentTarget),
  }, el('span', { text: PAGES[S.page].label }), caret),
  el('button', { class: 'btn icon pane-x', id: 'close-insp', type: 'button', 'aria-controls': 'insp', 'aria-label': 'Hide details', title: 'Hide details (])', onclick: () => toggleInsp(true) }, icon('x')));
}

// ---------- inspector ----------
function confChip(conf) { return conf ? el('span', { class: `chip ${conf}`, text: conf }) : null; }

function renderInspector() {
  const box = $('insp');
  if (S.page === 'plan' && !S.plan) S.page = 'details';
  const head = panelHead();
  if (S.page === 'plan') {
    // the planner re-renders on every click: keep the place; its fit and speed sit in the panel's header
    const keep = box.scrollTop;
    const { status, sections } = plannerSection();
    if (status) head.append(status);
    box.replaceChildren(head, ...sections);
    // the "Send to" picker sticks right under the header, which itself sticks at its own (negative) offset
    box.style.setProperty('--send-top', `${head.offsetHeight + (parseFloat(getComputedStyle(head).top) || 0)}px`);
    box.scrollTop = keep;
    return;
  }
  if (S.page === 'key') { box.replaceChildren(head, ...keySection()); return; }
  const parts = [head];
  parts.push(selectionSection());
  if (S.P) {
    const scn = S.P.scn;
    parts.push(el('section', {},
      el('h3', { text: 'Scenario' }),
      el('h2', { text: scn.title || scn.id }),
      el('p', { style: 'margin-top:6px', text: scn.summary || '' }),
      S.P.marks.length ? el('div', { class: 'marks', style: 'margin-top:10px' }, ...S.P.marks.map((m) => el('button', { class: 'btn small', type: 'button', onclick: () => { S.t = m.start; setPlaying(false); }, text: `${m.label} · ${fmtTime(m.start, S.P.duration)}` }))) : null,
      scn.plan && S.models.has(scn.model) ? el('div', { class: 'marks', style: 'margin-top:8px' },
        el('button', { class: 'btn small', type: 'button', onclick: () => openPlanner(scn.model, scn.plan), text: 'Open this split in the planner' }),
        S.plans.has(scn.id) ? el('button', { class: 'btn small', type: 'button', onclick: () => removePlan(scn.id), text: 'Remove this plan' }) : null) : null,
      scn.sources ? el('ul', { class: 'sources' }, ...scn.sources.map((s) => el('li', { text: s }))) : null));
    const model = S.models.get(scn.model);
    if (model) parts.push(modelSection(model));
    parts.push(el('section', { id: 'mem-live' }));
  }
  box.replaceChildren(...parts.filter(Boolean));
  S.lastKey = '';
  if (S.state) updateLive(S.state);
}

function selectionSection() {
  const sel = S.sel;
  if (S.openIdea) return ideaSection(S.openIdea);
  if (!sel || !sel.id) {
    const M = S.machine;
    return el('section', {}, el('h3', { text: `Machine · ${M.name}` }), el('h2', { text: M.summary }),
      M.board ? el('p', { class: 'mono', style: 'margin-top:4px;font-size:11.5px;color:var(--ink-3)', text: M.board }) : null,
      el('p', { style: 'margin-top:6px', text: M.note }),
      M.id !== DEFAULT_MACHINE && M.nodes.vram ? el('p', { style: 'margin-top:8px', text: `Timings on this machine are derived from ${REF.name}'s measurements (scaled by memory and bus bandwidth, and by compute where both machines state it): estimates, not measurements.` }) : null,
      el('p', { style: 'margin-top:8px', text: 'Click a part to zoom in, and click it again (or beside it) to zoom back out. The RAM, VRAM and drive maps show every allocation as tiles: point at a tile to see what it holds, click anywhere to close the map.' }));
  }
  if (sel.type === 'model') return modelSection(S.models.get(sel.id), true);
  if (sel.type === 'link') {
    const l = S.machine.links.find((x) => x.id === sel.id);
    const rate = S.state ? S.state.linkRate.get(l.id) || 0 : 0;
    return el('section', {}, el('h3', { text: 'Bus' }), el('h2', { text: l.label }),
      el('dl', { class: 'kv', style: 'margin-top:8px' },
        el('dt', { text: 'Peak' }), el('dd', {}, `${l.gbps} GB/s per direction`, confChip(l.conf)),
        el('dt', { text: 'Now' }), el('dd', { id: 'link-now', class: 'mono', text: rate ? `${fmtRate(rate)} (${Math.round((rate / (l.gbps * 1e9)) * 100)} %)` : 'idle' }),
        l.note ? el('dt', { text: 'Note' }) : null, l.note ? el('dd', { text: l.note }) : null));
  }
  if (sel.type === 'region') {
    const r = S.P && S.P.regions.get(sel.id);
    if (!r) return null;
    const f = S.state ? S.state.fill.get(r.id) || 0 : 0;
    return el('section', {}, el('h3', { text: `${S.machine.memories[r.on] ? S.machine.memories[r.on].label : r.on} allocation` }), el('h2', { text: r.label }),
      el('dl', { class: 'kv', style: 'margin-top:8px' },
        el('dt', { text: 'Size' }), el('dd', { class: 'mono', text: `${fmtBytes(r.bytes)} · ${r.tiles} tiles` }),
        el('dt', { text: 'Holds' }), el('dd', { text: KIND_LABEL[r.kind] || r.kind }),
        el('dt', { text: 'Filled' }), el('dd', { class: 'mono', text: `${Math.round(f * 100)} % at ${fmtTime(S.t, S.P.duration)}` })));
  }
  if (sel.type === 'free') return el('section', {}, el('h3', { text: (S.machine.memories[sel.id] || { label: sel.id }).label }), el('h2', { text: 'Free space' }), el('p', { text: 'Nothing in this scenario uses these tiles.' }));
  const id = sel.id;
  const { node, mem, chip } = partOf(id);
  if (!node) return null;
  return el('section', {}, el('h3', { text: chip ? `${node.type} chip` : focusLabel(id) || node.kind }), el('h2', { text: node.label }),
    el('dl', { class: 'kv', style: 'margin-top:8px' }, ...(node.specs || []).flatMap(([k, v, c]) => [el('dt', { text: k }), el('dd', {}, v, confChip(c))])),
    mem ? el('div', { id: 'sel-mem', 'data-mem': mem, style: 'margin-top:12px' }) : null);
}

// What a clicked part shows: a CPU die shows the CPU, a GPU die or switch its card, a memory chip the GPU's
// memory; and which memory map goes with it, if any.
function partOf(id) {
  const N = S.machine.nodes, gpus = S.machine.gpus || [];
  const chip = /^chip(?:(\d+)-)?\d+$/.exec(id || '');
  const sw = /^pcie-switch(\d*)$/.exec(id || '');
  let node = N[id], mem = null;
  if (chip) { const g = N[gpus[+(chip[1] || 0)]]; node = g && N[g.memory]; mem = g && g.memory; }
  else if (sw) node = N[gpus[+(sw[1] || 0)]];
  else if (node && (node.kind === 'ccd' || node.kind === 'iod' || node.kind === 'die')) node = N[node.parent];
  if (!mem && node) mem = node.kind === 'gpu' ? node.memory : S.machine.memories[id] ? id : null;
  if (mem && !S.machine.memories[mem]) mem = null;
  return { node, mem, chip: !!chip };
}

function modelSection(m, standalone = false) {
  const canvas = el('canvas', { id: standalone ? 'model-canvas-sel' : 'model-canvas', style: 'width:100%;display:block' });
  const place = placementOf(m, S.P && S.P.scn.model === m.id ? S.P : null);
  const otherGpu = place.some((w) => /^vram\d+$/.test(w)); // some layer's experts or MLP sit on a card after the first
  const sec = el('section', {},
    el('h3', { text: standalone ? 'Model' : 'Model in this scenario' }),
    el('h2', { text: m.name }),
    el('dl', { class: 'kv', style: 'margin-top:8px' },
      el('dt', { text: 'Shape' }), el('dd', { text: m.kind === 'moe' ? `Mixture of experts: ${m.experts.count} per layer, ${m.experts.used} used per token` : 'Dense: every weight is used for every token' }),
      el('dt', { text: 'Layers' }), el('dd', { text: m.loop ? `${m.dims.layers}, layers ${m.loop.start}-${m.loop.end - 1} run ${m.loop.count} times: ${m.passes.length} passes per token` : `${m.dims.layers}` }),
      el('dt', { text: 'Attention' }), el('dd', { text: `${m.layers.filter((l) => l.attn === 'full').length} full, ${m.layers.filter((l) => l.attn !== 'full').length} sliding-window (${(m.dims.sliding_window || 0).toLocaleString('en')} tokens)` }),
      el('dt', { text: 'Weights' }), el('dd', { class: 'mono', text: `${fmtBytes(m.totals.weights_bytes)} · ${m.format.toUpperCase()}` }),
      el('dt', { text: 'Context' }), el('dd', { class: 'mono', text: `${(m.dims.context || 0).toLocaleString('en')} tokens max` }),
      m.note ? el('dt', { text: 'Source' }) : null, m.note ? el('dd', { text: m.note }) : null),
    el('button', { class: 'btn small', type: 'button', style: 'margin-top:10px', onclick: () => openPlanner(m.id), text: 'Plan placement for this model' }),
    el('div', { id: 'modelview', style: 'margin-top:10px' }, canvas),
    el('div', { class: 'legend-rows', style: 'grid-template-columns: auto 1fr' },
      el('i', { style: 'background: var(--k-attn)' }), 'Full attention (outlined: sliding window)',
      el('i', { style: `background: var(${m.kind === 'moe' ? '--k-exp' : '--k-ffn'})` }), m.kind === 'moe' ? 'Experts held in VRAM' : 'MLP in VRAM',
      ...(otherGpu ? [el('i', { style: 'background: var(--k-gpu2)' }), `Held in ${(S.machine.gpus || []).length > 2 ? "another GPU's" : "the second GPU's"} VRAM (run there)`] : []),
      ...(place.includes('ram') || !otherGpu ? [el('i', { style: 'background: var(--k-cache)' }), 'Held in RAM (run on the CPU)'] : []),
      el('i', { style: 'background: var(--hot)' }), 'Chosen by the router at this instant'));
  requestAnimationFrame(() => drawModel(canvas, m, place, null));
  return sec;
}

function memSig(mem, state) {
  const u = S.sim.usage(S.P, state, mem);
  return `${mem}@${fmtTime(state.t, S.P.duration)}:${u.byKind.map(([k, b]) => `${k}=${Math.round(b / 2 ** 20)}`).join(',')};`;
}

function memSection(mem, state) {
  const u = S.sim.usage(S.P, state, mem);
  const n = S.machine.nodes[mem];
  const cap = n.visible_bytes || n.bytes;
  const bar = el('div', { class: 'bar', role: 'img', 'aria-label': `${fmtBytes(u.used)} of ${fmtBytes(cap)} used` },
    ...u.byKind.map(([k, b]) => el('span', { style: `width:${(b / cap) * 100}%;background:var(${KIND_TOKEN[k] || '--k-file'})` })));
  return [el('h3', { text: `${S.machine.memories[mem].label} at ${fmtTime(state.t, S.P.duration)}` }), bar,
    el('div', { class: 'legend-rows' }, ...u.byKind.flatMap(([k, b]) => [el('i', { style: `background:var(${KIND_TOKEN[k] || '--k-file'})` }), KIND_LABEL[k] || k, el('span', { class: 'num', text: fmtBytes(b) })]),
      el('i', { style: 'background:var(--k-free)' }), 'Free', el('span', { class: 'num', text: fmtBytes(Math.max(0, cap - u.used)) }))];
}

function updateLive(state) {
  // model diagram: redraw when the active layer or expert choice changes
  const unit = [state.units.gpu, ...otherGpus().map((gid) => state.units[gid]), state.units.cpu].find((u) => u && u.layer != null) || null;
  const active = unit ? { layer: unit.layer, experts: unit.experts } : null;
  const key = `${S.current}:${active ? active.layer + ':' + (active.experts || []).join(',') : '-'}`;
  const canvas = $('model-canvas');
  if (canvas && key !== S.lastKey) {
    S.lastKey = key;
    const m = S.models.get(S.P.scn.model);
    if (m) drawModel(canvas, m, placementOf(m, S.P), active);
  }
  // the live memory readouts are rebuilt only when what they show changes
  const box = $('mem-live');
  const hasV = !!S.machine.nodes.vram;
  // another GPU's memory is listed when the scenario puts something on it
  const more = otherGpus().map((gid) => S.machine.nodes[gid].memory).filter((mem) => S.P.layouts[mem] && S.P.layouts[mem].regions.length);
  const sig = (hasV ? memSig('vram', state) : '') + more.map((mem) => memSig(mem, state)).join('') + memSig('ram', state);
  if (box && box.dataset.sig !== sig) {
    box.dataset.sig = sig;
    const gap = () => el('div', { style: 'height:12px' });
    box.replaceChildren(...(hasV ? [...memSection('vram', state), gap()] : []), ...more.flatMap((mem) => [...memSection(mem, state), gap()]), ...memSection('ram', state));
  }
  const selMem = $('sel-mem');
  if (selMem) {
    const sig = memSig(selMem.dataset.mem, state);
    if (selMem.dataset.sig !== sig) { selMem.dataset.sig = sig; selMem.replaceChildren(...memSection(selMem.dataset.mem, state)); }
  }
  const ln = $('link-now');
  if (ln && S.sel && S.sel.type === 'link') {
    const l = S.machine.links.find((x) => x.id === S.sel.id);
    const rate = state.linkRate.get(l.id) || 0;
    const text = rate ? `${fmtRate(rate)} (${Math.round((rate / (l.gbps * 1e9)) * 100)} %)` : 'idle';
    if (ln.textContent !== text) ln.textContent = text;
  }
}

// ---------- ideas ----------
function openComposer() {
  S.openIdea = null;
  S.draft = S.draft || { title: '', kind: 'what-if', text: '', targets: [] };
  $('composer').hidden = false;
  renderComposer();
}
function closeComposer() { $('composer').hidden = true; setPicking(false); }
function setPicking(on) {
  S.picking = on;
  if (S.scene) S.scene.setPicking(on);
  $('pickhint').hidden = true;
  if (!$('composer').hidden) renderComposer();
}
function addTarget(hit) {
  const t = hit.type === 'link' ? { type: 'link', id: hit.link, label: hit.label }
    : hit.type === 'region' ? { type: 'region', id: hit.id, label: hit.region ? hit.region.label : hit.label, mem: hit.mem }
      : { type: hit.type || 'node', id: hit.id, label: hit.label || hit.id };
  if (!S.draft.targets.some((x) => x.type === t.type && x.id === t.id)) S.draft.targets.push(t);
  renderComposer();
}
function renderComposer() {
  const d = S.draft;
  const box = $('composer');
  if (!d) return;
  if (S.picking) {
    box.replaceChildren(
      el('div', { style: 'display:flex;align-items:center;gap:8px' },
        el('strong', { style: 'font-size:12.5px', text: 'Click parts of the map' }),
        el('span', { class: 'grow', style: 'flex:1' }),
        el('button', { class: 'btn small primary', id: 'pick-btn', type: 'button', 'aria-pressed': 'true', onclick: () => setPicking(false), text: 'Done' })),
      el('div', { class: 'targets' }, ...(d.targets.length ? d.targets.map((t) => el('span', { class: 'chip', text: t.label })) : [el('span', { class: 'empty', style: 'padding:0', text: 'Nothing picked yet: buses, chips, tiles and cards all work' })])));
    return;
  }
  const title = el('input', { id: 'idea-title', value: d.title, placeholder: 'e.g. Experts of layers 20-23 back in VRAM?' });
  title.addEventListener('input', () => { d.title = title.value; });
  const kind = el('select', { id: 'idea-kind' }, ...[['what-if', 'What if…'], ['question', 'Question'], ['correction', 'This is wrong'], ['request', 'Please build']].map(([v, l]) => el('option', { value: v, selected: v === d.kind ? true : null, text: l })));
  kind.addEventListener('change', () => { d.kind = kind.value; });
  const text = el('textarea', { id: 'idea-text', placeholder: 'Describe the change or the question. The parts you pick and the current moment are attached automatically.' });
  text.value = d.text;
  text.addEventListener('input', () => { d.text = text.value; });
  const ctx = `${S.machine.name} · ${S.P ? S.P.scn.title : ''} · at ${S.P ? fmtTime(S.t, S.P.duration) : '0'} · view ${focusLabel(S.focus)}`;
  box.replaceChildren(
    el('h2', { text: 'New idea for Claude' }),
    el('label', {}, 'Title', title),
    el('label', {}, 'Kind', kind),
    el('label', {}, 'Details', text),
    el('div', {}, el('div', { style: 'display:flex;align-items:center;gap:8px;margin-bottom:6px' },
      el('span', { style: 'font-size:11.5px;color:var(--ink-2)', text: 'Parts' }),
      el('button', { class: 'btn small', id: 'pick-btn', type: 'button', 'aria-pressed': S.picking ? 'true' : 'false', onclick: () => setPicking(!S.picking), text: S.picking ? 'Done picking' : 'Pick on the map' })),
    el('div', { class: 'targets' }, ...(d.targets.length ? d.targets.map((t, i) => el('span', { class: 'chip' }, t.label,
      el('button', { type: 'button', 'aria-label': `Remove ${t.label}`, onclick: () => { d.targets.splice(i, 1); renderComposer(); }, text: '×' })))
      : [el('span', { class: 'empty', style: 'padding:0', text: 'None yet' })]))),
    d.plan ? el('div', { class: 'targets' }, el('span', { class: 'chip claude' }, `Plan: ${d.plan.label} · ${d.plan.est_tps.short} tok/s${d.plan.fits ? '' : ' · does not fit'}`,
      el('button', { type: 'button', 'aria-label': 'Remove the plan', onclick: () => { d.plan = null; renderComposer(); }, text: '×' }))) : null,
    el('p', { class: 'mono', style: 'font-size:11px;color:var(--ink-3);margin:0', text: `Attached: ${ctx}` }),
    el('div', { class: 'row-actions' }, el('span', { class: 'msg', id: 'idea-msg' }),
      el('button', { class: 'btn', type: 'button', onclick: closeComposer, text: 'Cancel' }),
      el('button', { class: 'btn primary', type: 'button', onclick: saveIdea, text: S.chan ? 'Send to Claude' : 'Save idea' })));
}
async function saveIdea() {
  const d = S.draft;
  if (!d.title.trim() && !d.text.trim()) { $('idea-msg').textContent = 'Add a title or some details first.'; return; }
  const id = 'idea-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  const idea = { title: d.title.trim(), kind: d.kind, text: d.text.trim(), targets: d.targets, scenario: S.current, t: S.t, focus: S.focus, machine: S.machine.id,
    plan: d.plan || null, status: 'new', reply: null, createdAt: new Date().toISOString() };
  try {
    if (S.chan) {
      await S.chan.saveIdea(id, idea);
      $('idea-msg').textContent = 'Sent. Tell Claude to read your ideas.';
    } else {
      saveLocalIdea({ ...idea, _id: id });
      S.local = localIdeas();
      $('idea-msg').textContent = 'Saved in this browser. Copy it from the idea to give it to Claude.';
    }
    S.draft = null;
    setPicking(false);
    renderSide();
    setTimeout(() => { $('composer').hidden = true; showIdea(id); }, 700);
  } catch (err) {
    $('idea-msg').textContent = err && err.code === 'invalid_argument' ? 'Your access level cannot write here.' : `Not saved (${err && err.code ? err.code : 'error'}). Try again.`;
  }
}
function findIdea(id) { return S.ideas.find((i) => i._id === id) || S.local.find((i) => i._id === id); }
function showIdea(id) { S.openIdea = id; S.page = 'details'; renderInspector(); }
function ideaSection(id) {
  const i = findIdea(id);
  if (!i) return null;
  const local = !S.ideas.some((x) => x._id === id);
  const json = JSON.stringify({ ...i, _id: undefined }, null, 1);
  return el('section', {},
    el('h3', { text: local ? 'Idea · saved in this browser' : 'Idea · sent to Claude' }),
    el('h2', { text: i.title || '(untitled idea)' }),
    el('p', { style: 'margin-top:6px;white-space:pre-wrap', text: i.text || '' }),
    el('dl', { class: 'kv', style: 'margin-top:10px' },
      el('dt', { text: 'Kind' }), el('dd', { text: i.kind }),
      el('dt', { text: 'Parts' }), el('dd', { text: (i.targets || []).map((t) => t.label).join(', ') || 'none' }),
      el('dt', { text: 'Moment' }), el('dd', {}, el('button', { class: 'btn small', type: 'button', onclick: () => { if (scenarioById(i.scenario)) { selectScenario(i.scenario); S.t = i.t || 0; } if (i.focus) setFocus(i.focus); S.openIdea = id; renderInspector(); }, text: `${i.scenario || ''} · ${fmtTime(i.t || 0)} · ${i.focus && S.machine.nodes[i.focus] ? focusLabel(i.focus) : i.focus || ''}` }))),
    i.plan ? el('div', { style: 'margin-top:10px' }, el('h3', { text: 'Attached plan' }),
      el('dl', { class: 'kv' },
        el('dt', { text: 'Split' }), el('dd', { text: i.plan.label }),
        el('dt', { text: 'Estimate' }), el('dd', { class: 'mono', text: `${i.plan.est_tps.short} tok/s short, ${i.plan.est_tps.deep} deep` }),
        el('dt', { text: 'VRAM' }), el('dd', { class: 'mono', text: `${i.plan.vram_used_mib.toLocaleString('en')} of ${i.plan.vram_cap_mib.toLocaleString('en')} MiB${i.plan.fits ? '' : ', does not fit'}` })),
      S.models.has(i.plan.model) ? el('button', { class: 'btn small', type: 'button', style: 'margin-top:8px', onclick: () => openPlanner(i.plan.model, planFromAttachment(i.plan)), text: 'Open in the planner' }) : null) : null,
    i.reply ? el('div', { style: 'margin-top:10px' }, el('h3', { text: 'Claude’s reply' }), el('div', { class: 'idea-reply', text: i.reply })) : null,
    local ? el('div', { style: 'margin-top:10px;display:flex;flex-direction:column;gap:6px' },
      el('p', { style: 'font-size:12px', text: 'This view has no shared store, so copy the idea and paste it to Claude.' }),
      el('pre', { class: 'json', text: json }),
      el('button', { class: 'btn small', type: 'button', onclick: (ev) => { navigator.clipboard.writeText(json).then(() => { ev.target.textContent = 'Copied'; }, () => { ev.target.textContent = 'Select the text above and copy it'; }); }, text: 'Copy idea' })) : null,
    el('button', { class: 'btn small', type: 'button', style: 'margin-top:10px', onclick: () => { S.openIdea = null; renderInspector(); }, text: 'Close idea' }));
}

// ---------- placement planner ----------
const MiB = 2 ** 20;
const CTX_STEPS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
const KV_CHOICES = { 'llama.cpp': [['f16', 'f16'], ['q8_0', 'q8_0'], ['q4_0', 'q4_0']], vLLM: [['bf16', 'auto (bf16)'], ['fp8', 'fp8']] };
const fmtCtx = (c) => (c >= 1048576 ? `${c / 1048576}M` : `${Math.round(c / 1024)}K`);

function clonePlan(m, plan) {
  const base = defaultPlan(m, null);
  const place = { ...base.place, ...(plan.place || {}) };
  for (const p of partsOf(m)) if (p.fixed) place[p.id] = p.fixed;
  return { ...base, ...plan, model: m.id, place };
}
// The split of the selected scenario when it runs this model, else the first scenario of this model that records one.
function scenarioPlan(m) {
  if (S.P && S.P.scn.model === m.id) return S.P.scn.plan ? clonePlan(m, S.P.scn.plan) : defaultPlan(m, S.P);
  const scn = allScenarios().find((s) => s.model === m.id && s.plan);
  return scn ? clonePlan(m, scn.plan) : null;
}
function samePlan(a, b) {
  return a.ctx === b.ctx && a.kv === b.kv && Math.abs(a.cbuf - b.cbuf) < MiB && Object.keys(a.place).every((k) => a.place[k] === b.place[k]);
}
// The cards after the first that a plan for this model may use on the machine shown (none with one GPU, or with
// a runtime that uses one), each with its place (`vram1`, `vram2`...), its unit on the map and its figures.
const farOf = (m) => otherCards(m, S.machine);
// Where the plan puts a part on the machine shown: a part planned for a card this machine lacks counts as on the
// first one (a plan made on another machine).
function placeOn(m, plan, id) {
  const w = plan.place[id];
  return /^vram\d+$/.test(w) && !farOf(m).by[w] ? 'vram' : w;
}
function layersAt(m, plan, kind, where) {
  return partsOf(m).filter((p) => p.kind === kind && !p.fixed && p.layer != null && placeOn(m, plan, p.id) === where).map((p) => p.layer).sort((a, b) => a - b);
}
const ramLayers = (m, plan, kind) => layersAt(m, plan, kind, 'ram');
// The names of the places: with other GPUs to choose from, the cards' memories are numbered (VRAM 1, VRAM 2...).
function whereNames(m) {
  const far = farOf(m);
  return { vram: far.length ? 'VRAM 1' : 'VRAM', ...Object.fromEntries(far.map((c) => [c.place, c.label])), ram: 'RAM' };
}
function rangeText(ns) {
  const out = [];
  for (let i = 0; i < ns.length;) {
    let j = i;
    while (j + 1 < ns.length && ns[j + 1] === ns[j] + 1) j++;
    out.push(j > i ? `${ns[i]}-${ns[j]}` : `${ns[i]}`);
    i = j + 1;
  }
  return out.join(', ');
}
function planLabel(m, plan) {
  const ffKind = m.kind === 'moe' ? 'exp' : 'ffn', ffName = m.kind === 'moe' ? 'experts' : 'MLP';
  // what sits on each other GPU, then what sits in RAM
  const held = (where) => {
    const bits = [];
    const ff = layersAt(m, plan, ffKind, where);
    if (ff.length) bits.push(`${ffName} ${rangeText(ff)}`);
    const at = layersAt(m, plan, 'attn', where);
    if (at.length) bits.push(`attention ${rangeText(at)}`);
    for (const p of partsOf(m)) if (p.layer == null && !p.fixed && placeOn(m, plan, p.id) === where) bits.push(p.kind === 'vision' ? 'vision' : 'output head');
    return bits;
  };
  const where = [...farOf(m).map((c) => [c.label, held(c.place)]), ['RAM', held('ram')]].filter(([, bits]) => bits.length).map(([name, bits]) => `${name}: ${bits.join('; ')}`).join(' · ');
  return `${where || 'all in VRAM'} · ${fmtCtx(plan.ctx)} ${plan.kv}`;
}
// The measured run this plan reproduces, if any: the same experts on the CPU and on the second GPU, the vision
// encoder where it was, the same context, KV type and buffers.
function measuredMatch(m, plan) {
  const cal = calFor(m);
  if (!cal.measured || plan.ctx !== cal.ctx || plan.kv !== cal.kv || Math.abs(plan.cbuf - (cal.cbuf_bytes || 0)) >= MiB) return null;
  // every measured layout kept attention and the output head on the first GPU, and used two cards at most
  if (partsOf(m).some((p) => (p.kind === 'attn' || p.kind === 'head') && !p.fixed && placeOn(m, plan, p.id) !== 'vram')) return null;
  if (partsOf(m).some((p) => !['vram', 'vram1', 'ram'].includes(placeOn(m, plan, p.id)))) return null;
  const cpu = ramLayers(m, plan, 'exp').join(','), far = layersAt(m, plan, 'exp', 'vram1').join(',');
  return cal.measured.find((x) => x.cpu.join(',') === cpu && (x.gpu2 || []).join(',') === far && (!m.vision || placeOn(m, plan, 'vision') === (x.vision || 'ram'))) || null;
}

function openPlanner(modelId, plan) {
  const m = S.models.get(modelId) || [...S.models.values()][0];
  if (!m) return;
  if (S.plan) S.drafts.set(S.planModel, S.plan);
  S.planModel = m.id;
  S.plan = plan ? clonePlan(m, plan) : S.drafts.get(m.id) || scenarioPlan(m) || defaultPlan(m, null);
  S.lastCell = null;
  S.page = 'plan';
  renderInspector();
  $('insp').scrollTop = 0;
  showInsp();
}
function closePlanner() { setPage('details'); }
function setPlan(next) {
  S.plan = next;
  S.drafts.set(S.planModel, next);
  renderInspector();
}
// What the "Send to" list above the grid is set to (on a machine with more than one GPU): `auto`, where the planner
// picks the place for each part, or a place the next clicks send parts to. Auto unless you choose another.
function brushOf(m) {
  return S.brush && (S.brush === 'vram' || S.brush === 'ram' || farOf(m).by[S.brush]) ? S.brush : 'auto';
}
function setBrush(id) {
  S.brush = id;
  renderInspector();
  const btn = $('insp').querySelector('.send-btn');
  if (btn) btn.focus({ preventScroll: true });
}
// Where a click sends a part. With other GPUs to choose from: to the place the list names, or with Auto to the
// place that slows decoding least among those with room for it (planner.js, autoPlace). A part already off the
// first GPU goes back to its VRAM on Auto, and so does a part already in the named place (a second click undoes
// the first); a part that cannot go to the named place stays put. With one GPU, a click switches between VRAM and
// RAM. `B` is the plan's budget when the caller has it.
function clickTarget(m, p, B = null, plan = S.plan) {
  const at = placeOn(m, plan, p.id);
  if (p.fixed) return at;
  if (!farOf(m).length) return at === 'vram' ? 'ram' : 'vram';
  const to = brushOf(m);
  if (to === 'auto') return at === 'vram' ? autoPlace(m, plan, p, S.machine, { budget: B }) : 'vram';
  if (farOf(m).by[to] && !canGpu2(m, p)) return at;
  return at === to ? 'vram' : to;
}
const cannotWhy = (p) => (p.kind === 'vision' ? 'only a vision encoder kept in its own file can be sent to another card' : 'this table is also the one tokens are looked up in');
function togglePart(p, range) {
  const m = S.models.get(S.planModel);
  const parts = partsOf(m);
  const to = clickTarget(m, p);
  const place = { ...S.plan.place };
  const last = range && S.lastCell ? parts.find((x) => x.id === S.lastCell) : null;
  if (last && last.kind === p.kind && last.layer != null && p.layer != null) {
    const lo = Math.min(last.layer, p.layer), hi = Math.max(last.layer, p.layer);
    // on Auto, a range leaving the first GPU is placed part by part, each where there is still room; parts of the
    // range that already left stay where they are
    const auto = farOf(m).length && brushOf(m) === 'auto' && to !== 'vram';
    for (const x of parts) {
      if (x.kind !== p.kind || x.fixed || x.layer < lo || x.layer > hi) continue;
      if (!auto) place[x.id] = to;
      else if (placeOn(m, { ...S.plan, place }, x.id) === 'vram') place[x.id] = autoPlace(m, { ...S.plan, place }, x, S.machine);
    }
  } else place[p.id] = to;
  S.lastCell = p.id;
  // the readout above the grid gains and loses notes as parts move: keep the clicked cell where the pointer is
  const box = $('insp'), at = (q) => { const b = box.querySelector(`[data-part="${p.id}"]`); return b ? q(b) : null; };
  const y0 = at((b) => b.getBoundingClientRect().top);
  setPlan({ ...S.plan, place });
  at((b) => {
    if (y0 != null) box.scrollTop += b.getBoundingClientRect().top - y0;
    b.focus({ preventScroll: true });
  });
}

function budgetBlock(b) {
  const scale = Math.max(b.cap, b.used);
  const tok = (k) => `var(${KIND_TOKEN[k] || '--k-file'})`;
  const bar = el('div', { class: 'bar', role: 'img', 'aria-label': `${b.label}: ${fmtBytes(b.used)} of ${fmtBytes(b.cap)}` },
    ...b.items.map((x) => el('span', { title: `${x.label}: ${fmtBytes(x.bytes)}`, style: `width:${(x.bytes / scale) * 100}%;background:${tok(x.kind)}` })),
    b.used > b.cap ? el('i', { class: 'over', style: `left:${(b.cap / scale) * 100}%` }) : null);
  // "15.4 of 15.9 GiB" when both amounts share a unit: the heading then fits on one line beside a card's name
  const used = fmtBytes(b.used), cap = fmtBytes(b.cap), unit = cap.replace(/^[^ ]+ /, '');
  const amount = used.endsWith(` ${unit}`) ? `${used.slice(0, -unit.length - 1)} of ${cap}` : `${used} of ${cap}`;
  return [el('div', { class: 'pl-budget-h' }, el('b', { text: b.label }), ` · ${amount}`), bar,
    el('div', { class: 'legend-rows' }, ...b.items.flatMap((x) => [el('i', { style: `background:${tok(x.kind)}` }), x.label, el('span', { class: 'num', text: fmtBytes(x.bytes) })]),
      el('i', { style: b.free >= 0 ? 'background:var(--k-free)' : 'background:var(--bad)' }), b.free >= 0 ? 'Free' : 'Over by', el('span', { class: 'num', text: fmtBytes(Math.abs(b.free)) }))];
}

// One part of the grid. `E` is the plan's estimate and `B` its budget: the tooltip says where a click would send
// the part and what that would cost per token.
function planCell(p, E, B) {
  const m = S.models.get(S.planModel);
  const names = whereNames(m), far = farOf(m), brush = far.length ? brushOf(m) : null;
  const where = placeOn(m, S.plan, p.id), to = clickTarget(m, p, B);
  let hint;
  if (p.fixed) hint = 'llama.cpp always keeps the token embeddings in RAM: one row is looked up per token.';
  else if (to !== where) {
    const d = estimate(m, { ...S.plan, place: { ...S.plan.place, [p.id]: to } }).short_ms - E.short_ms;
    const cost = Math.abs(d) < 0.005 ? 'decode speed unchanged' : `${d > 0 ? '+' : '−'}${Math.abs(d).toFixed(2)} ms per token`;
    // on Auto, say why this place: the least slowdown among the places with room, which is RAM when no card has
    // any (or, on an odd machine, when the CPU is the cheaper place); a part no card can take just goes to RAM
    let why = '';
    if (brush === 'auto' && to !== 'vram' && canGpu2(m, p)) {
      const ramWins = to === 'ram' && far.every((c) => partCost(m, p, 'ram', S.machine) < partCost(m, p, c.place, S.machine));
      why = far.by[to] || ramWins ? ', the least slowdown with room for it' : ', as no other card has room for it';
    }
    hint = `Click to send it to ${names[to]}${why} (${cost}); shift-click sends a range.`;
  } else hint = far.by[brush] && !canGpu2(m, p) ? `It cannot go to ${names[brush]}: ${cannotWhy(p)}.` : `It is already in ${names[where]}.`;
  const card = far.by[where];
  const held = where === 'ram' ? 'RAM, run by the CPU' : card ? `${card.name}'s VRAM, run there` : far.length ? `${far.length > 1 ? 'GPU 1' : 'the first GPU'}'s VRAM` : 'VRAM';
  return el('button', {
    type: 'button', class: `cell ${card ? 'far' : where}`, 'data-part': p.id, 'data-place': where, disabled: p.fixed ? true : null, 'aria-disabled': !p.fixed && to === where ? 'true' : null,
    title: `${p.label}: ${fmtBytes(p.bytes)} in ${held}${p.passes > 1 ? `, used ${p.passes} times per token` : ''}. ${hint}`,
    'aria-label': `${p.label}, ${fmtBytes(p.bytes)}, in ${names[where]}. ${hint}`,
    onclick: (ev) => togglePart(p, ev.shiftKey),
  }, el('span', { text: names[where] }), p.kind === 'attn' ? null : el('span', { class: 'mono', text: fmtBytes(p.bytes) }));
}

// The "Send to" list: where a click on the grid sends a part, on a machine with more than one GPU. Auto first (the
// planner picks), then every card's VRAM and RAM, each with the card it is and what this plan leaves free there.
function sendOptions(m, B) {
  const names = whereNames(m);
  // the card's model; on a machine that has several of the same, its slot first: that is what tells them apart, and
  // the list's button cuts a long line short
  const cardOf = (unit) => {
    const [model, ...rest] = S.machine.nodes[unit].label.replace(/^(AMD|NVIDIA|Intel)\s+/i, '').replace(/^(Radeon|GeForce|Arc)\s+/i, '').split(' · ');
    return [...rest, model].join(' · ');
  };
  return [
    { id: 'auto', name: 'Auto', sub: 'Least slowdown, with room', title: 'The planner picks: a click sends a part to the place that slows decoding least among those with room for it (another card, or RAM when no card has room). A second click brings the part back to VRAM 1.' },
    { id: 'vram', name: names.vram, sub: cardOf('gpu'), b: B.vram, what: S.machine.nodes.gpu.label },
    ...farOf(m).map((c) => ({ id: c.place, name: c.label, sub: cardOf(c.unit), b: B[c.place], what: S.machine.nodes[c.unit].label })),
    { id: 'ram', name: 'RAM', sub: 'The CPU runs it', b: B.ram, what: null },
  ].map((o) => (o.b ? { ...o, title: `Clicks send parts to ${o.name}${o.what ? ` (${o.what})` : ', where the CPU runs them'}. With this plan: ${o.b.free >= 0 ? `${fmtBytes(o.b.free)} free of ${fmtBytes(o.b.cap)}` : `${fmtBytes(-o.b.free)} over its ${fmtBytes(o.b.cap)}`}.` } : o));
}
// What one option shows, in the list's button and in its rows: the place, what it is, and what is free there.
function sendFace(o) {
  return [el('b', { text: o.name }), el('span', { class: 'sub', text: o.sub }),
    o.b ? el('span', { class: 'mono' + (o.b.free < 0 ? ' over' : '') }, fmtBytes(Math.abs(o.b.free)), el('i', { text: o.b.free >= 0 ? ' free' : ' over' })) : null];
}
const placeClass = (id) => (id === 'auto' || id === 'vram' || id === 'ram' ? id : 'far');
function sendPicker(m, B) {
  const cur = sendOptions(m, B).find((o) => o.id === brushOf(m));
  const caret = el('span', { class: 'caret' });
  caret.innerHTML = CARET;
  return el('div', { class: 'pl-send' },
    el('span', { class: 'pl-send-h', id: 'send-h', text: 'Send to' }),
    el('button', {
      type: 'button', class: `send-btn ${placeClass(cur.id)}`, 'aria-haspopup': 'menu', 'aria-expanded': S.menuKey === 'send' ? 'true' : 'false', 'data-menu': 'send',
      'aria-label': `Send to: ${cur.name}. ${cur.title}`, title: `${cur.title} Open the list to choose another place.`, onclick: (ev) => sendMenu(ev.currentTarget),
    }, ...sendFace(cur), caret));
}
function sendMenu(anchor) {
  const m = S.models.get(S.planModel);
  const cur = brushOf(m);
  const rows = sendOptions(m, budget(m, S.plan, S.machine)).map((o) => ({ sep: o.id === 'vram' || o.id === 'ram', el: el('button', {
    type: 'button', class: `opt send-opt ${placeClass(o.id)}`, role: 'menuitemradio', 'aria-checked': o.id === cur ? 'true' : 'false', 'aria-current': o.id === cur ? 'true' : null,
    title: o.title, onclick: () => { closeMenu(); setBrush(o.id); },
  }, ...sendFace(o)) }));
  // Auto, the cards, RAM: three groups
  openMenu(anchor, rows.flatMap((r) => [r.sep ? { el: el('div', { class: 'menu-sep', role: 'separator' }) } : null, r]), { match: true });
}

function plannerSection() {
  const m = S.models.get(S.planModel);
  const plan = S.plan;
  if (!S.machine.nodes.vram) {
    return { status: null, sections: [el('section', {}, el('h3', { text: 'Placement planner' }),
      el('div', { class: 'pl-head' }, el('h2', { text: m.name }), el('button', { class: 'btn small', type: 'button', onclick: closePlanner, text: 'Close' })),
      el('p', { style: 'margin-top:6px', text: `${S.machine.name} has no GPU in its description, so there is nothing to place between VRAM and RAM.` }))] };
  }
  const cal = calFor(m);
  const llama = cal.runtime === 'llama.cpp';
  const B = budget(m, plan, S.machine);
  const E = estimate(m, plan);
  const parts = partsOf(m);
  const byId = Object.fromEntries(parts.map((p) => [p.id, p]));
  const ref = scenarioPlan(m);
  const refE = ref && !samePlan(ref, plan) ? estimate(m, ref) : null;
  const meas = measuredMatch(m, plan);
  // the other GPUs this plan may use (none with one GPU, or a runtime that uses one), and the ones it puts something on
  const far = farOf(m), used = far.filter((c) => B[c.place].used > 0);
  const other = far.length > 1 ? 'another GPU' : 'the second GPU';
  // whether the other cards all cost the same per pass (auto-fit's search is exact then)
  const sameKind = far.every((c) => c.bw === far[0].bw && c.pass_ms === far[0].pass_ms);
  const tight = B.fits && (B.vram.free < 256 * MiB || used.some((c) => B[c.place].free < 256 * MiB));
  const names = whereNames(m), v1 = names.vram;
  // a card's model, without its vendor or the slot a many-card machine adds to tell its cards apart
  const gpuName = (id) => S.machine.nodes[id].label.split(' · ')[0].replace(/^(AMD|NVIDIA|Intel)\s+/i, '').replace(/^(Radeon|GeForce|Arc)\s+/i, '');
  const cards = (S.machine.gpus || []).length;

  // controls
  const ctxOpts = CTX_STEPS.filter((c) => c <= (m.dims.context || 131072));
  if (!ctxOpts.includes(plan.ctx)) { ctxOpts.push(plan.ctx); ctxOpts.sort((a, b) => a - b); }
  const ctxSel = el('select', {}, ...ctxOpts.map((c) => el('option', { value: c, selected: c === plan.ctx ? true : null, text: `${fmtCtx(c)} tokens` })));
  ctxSel.addEventListener('change', () => setPlan({ ...plan, ctx: +ctxSel.value }));
  const kvOpts = KV_CHOICES[cal.runtime] || KV_CHOICES['llama.cpp'];
  const kvSel = el('select', {}, ...kvOpts.map(([v, l]) => el('option', { value: v, selected: v === plan.kv ? true : null, text: l })));
  kvSel.addEventListener('change', () => setPlan({ ...plan, kv: kvSel.value }));
  let cbIn = null;
  if (llama) {
    cbIn = el('input', { type: 'number', min: 0, step: 16, inputmode: 'numeric', value: Math.round(plan.cbuf / MiB) });
    cbIn.addEventListener('change', () => setPlan({ ...plan, cbuf: Math.max(0, Math.round(+cbIn.value || 0)) * MiB }));
  }
  let mSel = null;
  if (visibleModels().length > 1) {
    const list = visibleModels();
    if (!list.includes(m)) list.unshift(m);
    mSel = el('select', {}, ...list.map((x) => el('option', { value: x.id, selected: x.id === m.id ? true : null, text: x.name })));
    mSel.addEventListener('change', () => openPlanner(mSel.value));
  }
  const allVram = () => setPlan({ ...plan, place: Object.fromEntries(parts.map((p) => [p.id, p.fixed || 'vram'])) });

  // in the panel's header, beside the page menu: the verdict (VRAM to spare in its tooltip) and the decode speed
  const room = (B.vram.free >= 0 ? `${fmtBytes(B.vram.free)} of ${v1} free` : `${v1} is ${fmtBytes(-B.vram.free)} short`) +
    used.map((c) => (B[c.place].free >= 0 ? `, ${fmtBytes(B[c.place].free)} of ${c.label}` : `, ${c.label} is ${fmtBytes(-B[c.place].free)} short`)).join('');
  // every memory the plan overfills, by name
  const short = [[v1, B.vram], ...used.map((c) => [c.label, B[c.place]]), ['RAM', B.ram]].filter(([, b]) => b && b.free < 0).map(([n, b]) => `${n} is ${fmtBytes(-b.free)} short`);
  // what stays free, for the verdict: each card in use by name, or the least of them when they are many
  const spare = used.length > 2 ? `, and ${fmtBytes(Math.min(...used.map((c) => B[c.place].free)))} or more on each of the ${used.length} other cards in use`
    : used.map((c) => `, ${fmtBytes(B[c.place].free)} of ${c.label}`).join('');
  const tightIn = B.vram.free < 256 * MiB ? v1 : (used.find((c) => B[c.place].free < 256 * MiB) || { label: v1 }).label;
  const summary = el('div', { class: 'pl-status', 'aria-live': 'polite' },
    el('span', { class: `chip ${!B.fits ? 'bad' : tight ? 'assumed' : 'ok'}`, title: room, 'aria-label': `${!B.fits ? 'Does not fit' : tight ? 'Tight' : 'Fits'}: ${room}`, text: !B.fits ? 'Over' : tight ? 'Tight' : 'Fits' }),
    el('span', { class: 'mono', title: `${E.deep_tps.toFixed(1)} tok/s ${plan.ctx.toLocaleString('en')} tokens deep` }, el('b', { text: E.short_tps.toFixed(1) }), ' tok/s'));

  const head = el('section', {},
    el('h3', { text: 'Placement planner' }),
    el('div', { class: 'pl-head' }, el('h2', { text: m.name }), el('button', { class: 'btn small', type: 'button', onclick: closePlanner, text: 'Close' })),
    el('p', { style: 'margin:6px 0 10px', text: `Move parts of the model between ${far.length > 1 ? `the ${cards} GPUs' VRAM and RAM` : far.length ? "the two GPUs' VRAM and RAM" : 'VRAM and RAM'} and see whether it fits and how fast it should decode.${!far.length && cards > 1 ? ` ${cal.runtime} is planned on one card here: the other${cards > 2 ? 's stay' : ' stays'} idle.` : ''} Runtime: ${cal.runtime}.` }),
    el('div', { class: 'pl-controls' },
      mSel ? el('label', { class: 'wide' }, 'Model', mSel) : null,
      el('label', {}, 'Context', ctxSel),
      el('label', {}, 'KV cache', kvSel),
      cbIn ? el('label', { class: 'wide' }, 'Compute buffers + runtime (MiB)', cbIn,
        el('span', { class: 'pl-note', text: cal.cbuf_bytes && !cal.uncalibrated ? `${cal.derived ? `Measured on ${cal.derived.from}` : 'Measured'} ${Math.round(cal.cbuf_bytes / MiB).toLocaleString('en')} MiB at ${cal.ctx.toLocaleString('en')} tokens, ubatch 512; it changes with context and batch size${cal.derived ? ', and with the GPU and its runtime' : ''}.` : 'An estimate: read the real value from the server log.' })) : null),
    el('div', { class: 'pl-presets', style: 'margin-top:10px' },
      ref ? el('button', { class: 'btn small', type: 'button', title: 'The split of the selected scenario', onclick: () => setPlan(scenarioPlan(m)), text: 'Scenario split' }) : null,
      el('button', { class: 'btn small', type: 'button', onclick: allVram, text: 'All in VRAM' }),
      el('button', { class: 'btn small', type: 'button', title: far.length ? `Moves ${m.kind === 'moe' ? 'expert' : 'MLP'} layers off the first GPU, to ${far.length > 1 ? 'the other GPUs' : 'the second GPU'} or to RAM, for ${sameKind ? 'the least slowdown' : 'a small slowdown (the fastest cards are filled first)'} that leaves 256 MiB free on each card`
        : `Moves ${m.kind === 'moe' ? 'expert' : 'MLP'} layers to RAM, the cheapest slowdown first, until 256 MiB of VRAM stay free`, onclick: () => setPlan(autoFit(m, plan, S.machine)), text: 'Auto-fit' })));

  // one budget per memory in use. With one other card, its budget always shows; with several, the idle ones share a line
  const shown = far.length === 1 ? far : used, idle = far.filter((c) => !shown.includes(c));
  const idleLo = Math.min(...idle.map((c) => c.cap)), idleHi = Math.max(...idle.map((c) => c.cap));
  const gap = () => el('div', { style: 'height:12px' });
  const fit = el('section', {},
    el('div', { class: 'pl-verdict' },
      el('span', { class: `chip ${!B.fits ? 'bad' : tight ? 'assumed' : 'ok'}`, text: !B.fits ? 'Does not fit' : tight ? 'Tight' : 'Fits' }),
      el('span', { text: !B.fits ? `${short.join(', ')}.`
        : tight ? `Under 256 MiB left in ${tightIn}: the server may fail to load or fail later at peak use.`
          : `${fmtBytes(B.vram.free)} of ${v1} to spare${spare}.` })),
    ...budgetBlock(far.length ? { ...B.vram, label: `VRAM 1 · ${gpuName('gpu')}` } : B.vram), gap(),
    ...shown.flatMap((c) => [...budgetBlock({ ...B[c.place], label: `${c.label} · ${gpuName(c.unit)}` }), gap()]),
    ...(idle.length ? [el('div', { class: 'pl-budget-h idle' }, el('b', { text: `VRAM ${rangeText(idle.map((c) => c.k + 1))}` }),
      ` · idle, ${idleLo === idleHi ? `${fmtBytes(idleLo)}${idle.length > 1 ? ' each' : ''}` : `${fmtBytes(idleLo)} to ${fmtBytes(idleHi)}`}`), gap()] : []),
    ...budgetBlock(B.ram),
    llama ? null : el('p', { class: 'pl-note', style: 'margin-top:8px', text: `vLLM hands whatever is left of its ${Math.round(cal.util * 100)} % share to more KV blocks (more requests at once). The KV line is what one ${plan.ctx.toLocaleString('en')}-token request needs.` }));

  const notes = [];
  if (E.notes.includes('attn')) notes.push('Attention in RAM is modelled, not measured: its Q, K, V and output projections run on the CPU (two round trips per pass) while attention over the KV cache stays on the GPU, with the cache in VRAM.');
  if (E.notes.includes('head')) notes.push('Output head in RAM is modelled, not measured.');
  if (E.notes.includes('attn2')) notes.push(`Attention on ${other} is modelled, not measured: its Q, K, V and output projections run there (two round trips between the cards per pass) while attention over the KV cache stays on the first GPU, with the cache.`);
  if (E.notes.includes('head2')) notes.push(`Output head on ${other} is modelled, not measured: the final state crosses to that card once per token, and the scores leave from there.`);
  if (E.notes.includes('depth')) notes.push(`The slowdown with depth was measured from ${cal.ctx_fit[0].toLocaleString('en')} to ${cal.ctx_fit[1].toLocaleString('en')} tokens with a ${cal.ctx_kv} cache. Past that, or with another cache type, it is scaled by the bytes read: an extrapolation.`);
  if (E.notes.includes('offload')) notes.push('vLLM copies offloaded weights over PCIe for every token (50 GB/s assumed, not measured), and it picks the layers itself, first layers first: only the total size counts.');
  if (E.notes.includes('gpu2') && !meas && far.length) {
    // what the cards in use read their memory at: one figure, or a range when they differ
    const rates = [...new Set(used.map((c) => Math.round(c.bw / 1e9)))].sort((a, b) => a - b);
    const rate = rates.length > 1 ? `each card's own rate (${rates[0].toLocaleString('en')} to ${rates[rates.length - 1].toLocaleString('en')} GB/s)` : `${(rates[0] || Math.round(far[0].bw / 1e9)).toLocaleString('en')} GB/s`;
    notes.push(`${m.kind === 'moe' ? 'Experts' : 'MLP layers'} on ${other} cost ${far[0].pass_ms.toFixed(2)} ms per pass for the round trip between the cards, plus their bytes at ${rate}. That rule comes from one measured layout${cal.derived ? ` on ${cal.derived.from}` : ''} (the experts of layers 0 and 20-23 ${far.length > 1 ? 'on a second GPU' : 'there'}); any other choice of layers is modelled, not measured${far.length > 1 ? ', and so is every card after the second: no layout with three or more cards was run' : ''}.`);
  }
  const delta = refE ? E.short_tps - refE.short_tps : 0;
  const speed = el('section', {},
    el('h3', { text: 'Decode speed (estimate)' }),
    el('div', { class: 'pl-speed' },
      el('div', {}, el('b', { text: E.short_tps.toFixed(1) }), ' tok/s', el('br'), el('span', { text: 'short context' })),
      el('div', {}, el('b', { text: E.deep_tps.toFixed(1) }), ' tok/s', el('br'), el('span', { text: `${plan.ctx.toLocaleString('en')} tokens deep` }))),
    refE ? el('p', { class: `pl-delta ${delta >= 0 ? 'up' : 'down'}`, text: `${delta >= 0 ? '+' : '−'}${Math.abs(delta).toFixed(1)} tok/s against the scenario split (${refE.short_tps.toFixed(1)} tok/s)` }) : null,
    meas ? el('p', { class: 'pl-measured' }, el('span', { class: 'chip measured', text: 'measured' }), meas.gpu2
      ? `This layout ran at ${meas.tps} tok/s on ${meas.day}, when the same experts on the CPU ran at ${meas.ref_tps}. The estimate is built on measurements of two days earlier, which ran 2 % slower, so it sits a little under. Memory in use: ${meas.vram.toLocaleString('en')} MiB on the first GPU, ${meas.vram1.toLocaleString('en')} MiB on the second.`
      : `This split ran at ${meas.tps} tok/s with ${meas.vram.toLocaleString('en')} MiB of VRAM in use.`) : null,
    cal.derived ? el('p', { class: 'pl-measured' }, el('span', { class: 'chip assumed', text: 'derived' }), `Not measured on ${S.machine.name}: ${cal.derived.from}'s calibration, scaled by RAM ×${cal.derived.ram.toFixed(2)}, VRAM ×${cal.derived.gpu.toFixed(2)} and PCIe ×${cal.derived.bus.toFixed(2)}${cal.derived.flops ? `, prompt compute ×${cal.derived.flops.toFixed(2)}` : ''}.`) : null,
    cal.prefill ? el('p', { class: 'pl-note', style: 'margin-top:6px', text: `Prompt reading: about ${Math.round(1024 / prefillSeconds(m, plan, 1024))} tok/s for a 1K prompt, ${Math.round(22000 / prefillSeconds(m, plan, 22000))} for 22K${cal.derived ? '' : meas && meas.prompt ? ` (${meas.prompt} measured with this layout, on a day the experts on the CPU gave the same)` : ' (459 measured with the experts of layers 0 and 20-23 on the CPU)'}.` }) : null,
    ...notes.map((n) => el('p', { class: 'pl-note', style: 'margin-top:6px', text: n })),
    el('details', { class: 'pl-how' }, el('summary', { text: cal.derived ? `How this is estimated (derived from ${cal.derived.from})` : E.calibrated ? 'How this is estimated (calibrated)' : 'How this is estimated (not calibrated)' }),
      el('ul', { class: 'sources' }, ...cal.sources.map((s) => el('li', { text: s })))));

  const moe = m.kind === 'moe';
  const ffKind = moe ? 'exp' : 'ffn';
  const attnSizes = parts.filter((p) => p.kind === 'attn').map((p) => p.bytes).sort((a, b) => a - b);
  const attnRange = attnSizes.length ? (fmtBytes(attnSizes[0]) === fmtBytes(attnSizes[attnSizes.length - 1]) ? fmtBytes(attnSizes[0])
    : `${fmtBytes(attnSizes[0]).replace(/ .*/, '')}-${fmtBytes(attnSizes[attnSizes.length - 1])}`) : '';
  const loopN = m.loop ? m.loop.count : 0;
  const rows = [el('div', { class: 'pl-row hdr' }, el('span', { class: 'n', text: '#' }), el('span', { text: 'type' }),
    el('span', { text: 'Attention' }), el('span', { text: moe ? 'Experts' : 'MLP' }))];
  for (const l of m.layers) {
    const a = byId[`L${l.i}.attn`], f = byId[`L${l.i}.${ffKind}`];
    rows.push(el('div', { class: 'pl-row' + (a.passes > 1 ? ' loop' : '') },
      el('span', { class: 'n' }, String(l.i), a.passes > 1 ? el('span', { class: 'loopmark', text: `×${a.passes}` }) : null),
      el('span', { class: 'a' + (l.attn === 'full' ? ' full' : ''), text: l.attn === 'full' ? 'full' : 'swa' }),
      planCell(a, E, B), planCell(f, E, B)));
  }
  const globals = parts.filter((p) => p.layer == null).map((p) => el('div', { class: 'pl-row globals' }, el('span', { text: p.label }), planCell(p, E, B)));
  // with other GPUs to choose from: the "Send to" list, which says where the next clicks send parts
  const picker = far.length ? sendPicker(m, B) : null;
  const how = far.length ? 'Click a part to send it where "Send to" says: Auto picks the place that slows decoding least among those with room, or choose the place yourself. A second click brings a part back to VRAM 1, and shift-click sends the range between two cells.'
    : 'Click a cell to move it, shift-click a second one to move the range between.';
  const layers = el('section', {},
    el('h3', { text: 'Layers' }),
    el('p', { class: 'pl-note', style: 'margin-bottom:8px', text: `${how}${loopN ? ` ×${loopN} marks the loop layers ${m.loop.start}-${m.loop.end - 1}: they run ${loopN} times per token, so moving them off the first GPU costs ${loopN} times as much.` : ''} Attention cells hold ${attnRange} each (weights, norms${moe ? ' and the router' : ''}); swa = sliding-window attention.` }),
    picker,
    el('div', { class: 'pl-grid' }, ...rows),
    el('div', { class: 'pl-grid', style: 'margin-top:8px' }, ...globals));

  const fl = flags(m, plan).join(' ');
  const life = canLifecycle(m);
  const o = S.simOpts;
  const pick = (key, label, options) => {
    const sel = el('select', {}, ...options.map(([v, t]) => el('option', { value: String(v), selected: String(v) === String(o[key]) ? true : null, text: t })));
    sel.addEventListener('change', () => { o[key] = typeof o[key] === 'number' ? +sel.value : sel.value; });
    return el('label', {}, label, sel);
  };
  const actions = el('section', {},
    el('h3', { text: llama ? 'llama-server flags' : 'vLLM flags' }),
    el('pre', { class: 'json', text: fl }),
    el('p', { class: 'pl-note', style: 'margin-top:6px', text: 'Only the flags this plan sets: keep the rest of your command (model, threads, batch sizes, flash attention).' }),
    el('h3', { style: 'margin-top:14px', text: 'Simulate' }),
    life ? el('div', { class: 'pl-controls three' },
      pick('start', 'Start', [['disk', 'Disk'], ['cache', 'Page cache']]),
      pick('prompt', 'Prompt', [[512, '512 tokens'], [1024, '1K tokens'], [4096, '4K tokens'], [16384, '16K tokens']]),
      pick('answer', 'Answer', [[1, '2 tokens'], [3, '4 tokens'], [8, '9 tokens']]))
      : el('p', { class: 'pl-note', text: `No load or prompt calibration for ${cal.runtime} yet, so Simulate plays one decode token.` }),
    el('div', { class: 'row-actions', style: 'margin-top:10px' },
      el('span', { class: 'msg', id: 'plan-msg' }),
      el('button', { class: 'btn small', type: 'button', onclick: (ev) => copyText(fl, ev.currentTarget, 'Copy flags'), text: 'Copy flags' }),
      el('button', { class: 'btn small', type: 'button', title: life ? 'Play this plan on the map: load, read the prompt, write the answer' : 'Play a modelled decode token for this plan on the map', onclick: simulatePlan, text: 'Simulate' }),
      STATIC ? null : el('button', { class: 'btn small primary', type: 'button', onclick: sendPlan, text: S.chan ? 'Send to Claude' : 'Save as idea' })));
  return { status: summary, sections: [head, fit, speed, layers, actions] };
}

function copyText(text, btn, label) {
  const done = (msg) => { btn.textContent = msg; setTimeout(() => { btn.textContent = label; }, 1600); };
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(() => done('Copied'), () => done('Select and copy'));
  else done('Select and copy');
}

function hashText(s) {
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0;
  return h.toString(36);
}
// Your simulated plans are kept as definitions (plan + options) and rebuilt on load: scenarios are deterministic.
function savePlans() {
  try { localStorage.setItem(PLANS_KEY, JSON.stringify([...S.planDefs.values()])); } catch { /* storage may be blocked or full */ }
}
function buildPlan(def) {
  const m = S.models.get(def.model);
  const scn = def.opts ? planLifecycle(m, def.plan, S.machine, { id: def.id, title: def.title, ...def.opts })
    : planScenario(m, def.plan, S.machine, { id: def.id, title: def.title });
  scn.createdAt = def.createdAt;
  return scn;
}
function loadPlans() {
  try {
    if (!S.planDefs.size) {
      for (const d of JSON.parse(localStorage.getItem(PLANS_KEY) || '[]')) S.planDefs.set(d.id, d);
      const old = JSON.parse(localStorage.getItem(OLD_PLANS_KEY) || '[]');
      for (const s of old) if (s.plan && !S.planDefs.has(s.id)) S.planDefs.set(s.id, { id: s.id, model: s.model, plan: s.plan, opts: null, title: s.title, createdAt: s.createdAt });
      if (old.length) { localStorage.removeItem(OLD_PLANS_KEY); savePlans(); }
    }
  } catch { /* storage may be blocked */ }
  for (const d of S.planDefs.values()) {
    if (S.plans.has(d.id) || !S.models.has(d.model) || (d.machine || DEFAULT_MACHINE) !== S.machine.id) continue;
    try { S.plans.set(d.id, buildPlan(d)); } catch (err) { console.error(err); }
  }
}
function simulatePlan() {
  const m = S.models.get(S.planModel);
  const opts = canLifecycle(m) ? { ...S.simOpts } : null;
  const plan = S.plan;
  const id = `plan-${hashText(JSON.stringify(S.machine.id === DEFAULT_MACHINE ? [plan, opts] : [S.machine.id, plan, opts]))}`;
  const how = opts ? ` · ${opts.start === 'disk' ? 'from disk' : 'from page cache'}, ${opts.prompt >= 1024 ? `${opts.prompt / 1024}K` : opts.prompt}-token prompt` : ' · one token';
  const def = { id, model: m.id, machine: S.machine.id, plan, opts, title: `${m.name} · ${planLabel(m, plan)}${how}`, createdAt: new Date().toISOString() };
  S.planDefs.delete(id);
  S.planDefs.set(id, def);
  while (S.planDefs.size > 8) { const k = S.planDefs.keys().next().value; S.planDefs.delete(k); S.plans.delete(k); }
  S.plans.set(id, buildPlan(def));
  savePlans();
  selectScenario(id);
  setPlaying(true);
  const msg = $('plan-msg');
  if (msg) msg.textContent = 'Playing on the map. Saved under Scenarios.';
}
function removePlan(id) { removeScenario(id); }
function planAttachment(m, plan) {
  const B = budget(m, plan, S.machine), E = estimate(m, plan);
  const held = (where) => Object.keys(plan.place).filter((k) => placeOn(m, plan, k) === where);
  // the cards after the second that hold something, by place (`vram2`, `vram3`...): `gpu2` stays the second card's list
  const more = farOf(m).filter((c) => c.k > 1 && B[c.place].used);
  return {
    model: m.id, label: planLabel(m, plan), ctx: plan.ctx, kv: plan.kv, cbuf_mib: Math.round(plan.cbuf / MiB),
    ram: Object.keys(plan.place).filter((k) => plan.place[k] === 'ram'),
    gpu2: held('vram1'),
    ...(more.length ? { cards: Object.fromEntries(more.map((c) => [c.place, { gpu: c.k + 1, parts: held(c.place), used_mib: Math.round(B[c.place].used / MiB), cap_mib: Math.round(B[c.place].cap / MiB) }])) } : {}),
    fits: B.fits, vram_used_mib: Math.round(B.vram.used / MiB), vram_cap_mib: Math.round(B.vram.cap / MiB),
    ...(B.vram1 && B.vram1.used ? { vram2_used_mib: Math.round(B.vram1.used / MiB), vram2_cap_mib: Math.round(B.vram1.cap / MiB) } : {}),
    est_tps: { short: +E.short_tps.toFixed(1), deep: +E.deep_tps.toFixed(1) }, flags: flags(m, plan).join(' '),
    machine: S.machine.id, derived: !!calFor(m).derived,
  };
}
function planFromAttachment(a) {
  const m = S.models.get(a.model);
  const card = (id) => (Object.entries(a.cards || {}).find(([, c]) => ((c && c.parts) || []).includes(id)) || [null])[0];
  const place = Object.fromEntries(partsOf(m).map((p) => [p.id, p.fixed || (a.ram.includes(p.id) ? 'ram' : (a.gpu2 || []).includes(p.id) ? 'vram1' : card(p.id) || 'vram')]));
  return { model: a.model, ctx: a.ctx, kv: a.kv, cbuf: a.cbuf_mib * MiB, place };
}
function sendPlan() {
  const m = S.models.get(S.planModel);
  const att = planAttachment(m, S.plan);
  const d = S.draft;
  S.draft = d && (d.title.trim() || d.text.trim()) ? { ...d, plan: att } : { title: `Plan for ${m.name}: ${att.label}`, kind: 'what-if', text: '', targets: [], plan: att };
  openComposer();
  const t = $('idea-text');
  if (t) t.focus();
}

// ---------- adding and removing scenarios and models ----------
// Removing depends on where an item comes from: the shared store's copy (Claude's or yours) is deleted there,
// yours in this browser and your plans are deleted here, and a built-in (part of the published page) is hidden.
// Every removal can be undone for a few seconds.
// Icons live in one sprite (assets/img/icons.svg) and draw in currentColor.
const SPRITE = 'assets/img/icons.svg';
const iconSvg = (name) => `<svg aria-hidden="true"><use href="${SPRITE}#${name}"/></svg>`;
function icon(name) { const span = document.createElement('span'); span.className = 'ico'; span.innerHTML = iconSvg(name); return span; }

let toastTimer = null;
function toast(text, undo) {
  const box = $('toast');
  const kids = [el('span', { text })];
  if (undo) kids.push(el('button', {
    type: 'button', text: 'Undo',
    onclick: async () => { box.hidden = true; clearTimeout(toastTimer); try { await undo(); } catch (err) { console.error(err); toast('Could not undo that.'); } },
  }));
  box.replaceChildren(...kids); // a null child would be written out as the word "null"
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, undo ? 7000 : 4500);
}

async function removeScenario(id) {
  const sc = scenarioById(id);
  if (!sc) return;
  const title = sc.title || id;
  const undo = [];
  if (S.pushed.has(id) && S.chan) {
    const doc = stripDoc(S.pushed.get(id));
    try { await S.chan.deleteScenario(id); } catch (err) { toast(`Could not remove “${title}” from the shared store (${err && err.code ? err.code : 'error'}).`); return; }
    S.pushed.delete(id);
    undo.push(async () => { await S.chan.saveScenario(id, doc); S.pushed.set(id, { ...doc, id, _pushed: true, _mine: doc.by === 'you' }); });
  }
  if (S.localScenarios.has(id)) {
    const kept = S.localScenarios.get(id);
    S.localScenarios.delete(id); saveLocalScenarios();
    undo.push(() => { S.localScenarios.set(id, kept); saveLocalScenarios(); });
  }
  if (S.planDefs.has(id)) {
    const def = S.planDefs.get(id), built = S.plans.get(id);
    S.planDefs.delete(id); S.plans.delete(id); savePlans();
    undo.push(() => { S.planDefs.set(id, def); if (built) S.plans.set(id, built); savePlans(); });
  }
  if (S.bundled.has(id) && !S.hidden.scenarios.has(id)) {
    S.hidden.scenarios.add(id); saveHidden();
    undo.push(() => { S.hidden.scenarios.delete(id); saveHidden(); });
  }
  if (S.current === id) {
    const next = allScenarios().find((x) => x.model === sc.model) || allScenarios()[0];
    if (next) selectScenario(next.id); else renderSide();
  } else renderSide();
  toast(`Removed “${title}”.`, async () => { for (const f of undo) await f(); renderSide(); });
}

async function removeModel(id) {
  const m = S.models.get(id);
  if (!m) return;
  const undo = [];
  if (S.dbModels.has(id) && S.chan) {
    const doc = stripDoc(S.dbModels.get(id));
    try { await S.chan.deleteModel(id); } catch (err) { toast(`Could not remove ${m.name} from the shared store (${err && err.code ? err.code : 'error'}).`); return; }
    S.dbModels.delete(id);
    undo.push(async () => { await S.chan.saveModel(id, doc); S.dbModels.set(id, { ...doc, id, _db: true, _mine: doc.by === 'you' }); });
  }
  if (S.localModels.has(id)) {
    const kept = S.localModels.get(id);
    S.localModels.delete(id); saveLocalModels();
    undo.push(() => { S.localModels.set(id, kept); saveLocalModels(); });
  }
  if (S.bundledModels.has(id) && !S.hidden.models.has(id)) {
    S.hidden.models.add(id); saveHidden();
    undo.push(() => { S.hidden.models.delete(id); saveHidden(); });
  }
  rebuildModels();
  if (S.sel && S.sel.type === 'model' && S.sel.id === id) S.sel = null;
  if (S.planModel === id && !S.models.has(id)) { S.plan = null; S.planModel = null; if (S.page === 'plan') S.page = 'details'; }
  renderSide();
  renderInspector();
  const users = allScenarios().filter((x) => x.model === id).length;
  toast(`Removed ${m.name}.${users && !S.models.has(id) ? ` ${users} scenario${users === 1 ? '' : 's'} still use${users === 1 ? 's' : ''} it.` : ''}`,
    async () => { for (const f of undo) await f(); rebuildModels(); renderSide(); renderInspector(); });
}

// ----- the + menus -----
function scenarioMenu(anchor) {
  const hidden = S.hidden.scenarios.size;
  openMenu(anchor, [
    { icon: 'plan', label: 'Plan and simulate…', hint: 'Choose a split in the planner, then Simulate', run: () => {
      openPlanner(S.P ? S.P.scn.model : null);
      requestAnimationFrame(() => { const h = [...$('insp').querySelectorAll('h3')].find((x) => x.textContent === 'Simulate'); if (h) h.scrollIntoView({ block: 'start' }); });
    } },
    { icon: 'file', label: 'Import a scenario file…', hint: 'A tensor-transit/scenario/1 .json, or drop it on this panel', run: () => pickFile('.json,application/json', importScenarioFile) },
    unlessStatic({ icon: 'ask', label: 'Ask Claude for one…', hint: 'Describe it; Claude builds it and pushes it here', run: () => askClaude('scenario') }),
    hidden ? { icon: 'restore', label: `Show removed built-ins (${hidden})`, run: () => restoreHidden('scenarios') } : null,
  ]);
}
function modelMenu(anchor) {
  const hidden = S.hidden.models.size;
  openMenu(anchor, [
    { icon: 'chip', label: 'Read a GGUF file…', hint: 'Only its header is read, in this browser; or drop the file here', run: () => pickFile('.gguf', addGgufModel) },
    { icon: 'file', label: 'Import a model file…', hint: 'A .json from tools/model_shape.py, or drop it here', run: () => pickFile('.json,application/json', importModelFile) },
    unlessStatic({ icon: 'ask', label: 'Ask Claude to add one…', hint: 'Name the model and how you run it', run: () => askClaude('model') }),
    hidden ? { icon: 'restore', label: `Show removed built-ins (${hidden})`, run: () => restoreHidden('models') } : null,
  ]);
}
function restoreHidden(kind) {
  const before = new Set(S.hidden[kind]);
  S.hidden[kind].clear(); saveHidden(); renderSide();
  toast(`${before.size} built-in ${kind === 'models' ? 'model' : 'scenario'}${before.size === 1 ? '' : 's'} back.`, () => { S.hidden[kind] = before; saveHidden(); renderSide(); });
}

// A menu's button toggles it: a second click (or Enter) on the button closes it. Buttons carry data-menu, so a
// button rebuilt while its menu is open (the panel re-renders) still closes it.
// `match` makes the menu as wide as its button (a list of choices that opens under the field showing the choice).
function openMenu(anchor, entries, { align = 'left', wide = false, match = false } = {}) {
  const key = anchor.dataset.menu || null;
  if (S.menuAnchor && (S.menuAnchor === anchor || (key && S.menuKey === key))) { closeMenu(); return; }
  closeMenu();
  const menu = el('div', { class: wide ? 'menu wide' : 'menu', id: 'menu', role: 'menu' }, ...entries.filter(Boolean).map((e) => e.el || el('button', {
    class: e.current ? 'menu-item current' : 'menu-item', type: 'button', role: 'menuitem', 'aria-current': e.current ? 'true' : null, onclick: () => { closeMenu(); e.run(); },
  }, icon(e.icon), el('span', { class: 'mi' }, el('span', { class: 'ml', text: e.label }), e.hint ? el('span', { class: 'mh', text: e.hint }) : null))));
  menu.addEventListener('keydown', (ev) => {
    const items = [...menu.querySelectorAll('.menu-item, .item, .opt')];
    const i = items.indexOf(document.activeElement);
    if (ev.key === 'ArrowDown') { ev.preventDefault(); items[(i + 1) % items.length].focus(); }
    else if (ev.key === 'ArrowUp') { ev.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
    else if (ev.key === 'Home') { ev.preventDefault(); items[0].focus(); }
    else if (ev.key === 'End') { ev.preventDefault(); items[items.length - 1].focus(); }
    else if (ev.key === 'Tab') closeMenu();
  });
  document.body.append(menu);
  const r = anchor.getBoundingClientRect();
  if (match) menu.style.width = `${r.width}px`;
  const w = menu.offsetWidth, h = menu.offsetHeight;
  menu.style.left = `${Math.max(8, Math.min(align === 'right' ? r.right - w : r.left, innerWidth - w - 8))}px`;
  // under its button when it fits there, else above it; a list too long for either side takes the larger one and
  // scrolls, so it never covers the button it belongs to
  const below = innerHeight - r.bottom - 12, above = r.top - 12;
  if (h <= below + 4) menu.style.top = `${r.bottom + 4}px`;
  else if (h <= above) menu.style.top = `${r.top - h - 4}px`;
  else {
    const room = Math.max(120, Math.max(below, above));
    menu.style.maxHeight = `${room}px`;
    menu.style.top = `${below >= above ? r.bottom + 4 : Math.max(8, r.top - room - 4)}px`;
  }
  anchor.setAttribute('aria-expanded', 'true');
  S.menuAnchor = anchor;
  S.menuKey = key;
  (menu.querySelector('[aria-current="true"]') || menu.querySelector('.menu-item, .item, .opt')).focus();
  setTimeout(() => document.addEventListener('pointerdown', menuOutside, true), 0);
}
function menuOutside(ev) {
  const onButton = (S.menuAnchor && S.menuAnchor.contains(ev.target)) || (S.menuKey && ev.target.closest(`[data-menu="${S.menuKey}"]`));
  if (!ev.target.closest('#menu') && !onButton) closeMenu(); // the button's own click toggles the menu shut
}
function closeMenu() {
  const menu = $('menu');
  if (menu) menu.remove();
  // the button may have been rebuilt while the menu was open: reset every button of this menu, focus the live one
  const buttons = S.menuKey ? [...document.querySelectorAll(`[data-menu="${S.menuKey}"]`)] : [];
  if (S.menuAnchor && !buttons.includes(S.menuAnchor)) buttons.push(S.menuAnchor);
  for (const b of buttons) b.setAttribute('aria-expanded', 'false');
  const live = buttons.find((b) => b.isConnected);
  if (live && document.activeElement === document.body) live.focus();
  S.menuAnchor = null;
  S.menuKey = null;
  document.removeEventListener('pointerdown', menuOutside, true);
}

function pickFile(accept, handler) {
  const input = el('input', { type: 'file', accept, style: 'display:none' });
  input.addEventListener('change', () => { const f = input.files && input.files[0]; input.remove(); if (f) handler(f); });
  document.body.append(input);
  input.click();
}

function checkScenario(sc) {
  if (!sc || sc.schema !== 'tensor-transit/scenario/1') return 'not a tensor-transit/scenario/1 file';
  if (!Array.isArray(sc.events) || !sc.events.length || !Array.isArray(sc.regions)) return 'it needs regions and events';
  return null;
}
// Files dropped on the sidebar or the map: a .gguf is read as a model; a .json is a machine, a model or a
// scenario, by its schema.
function wireDrop() {
  const hasFiles = (ev) => ev.dataTransfer && [...ev.dataTransfer.types].includes('Files');
  for (const zone of [$('side'), $('main')]) {
    zone.addEventListener('dragover', (ev) => { if (!hasFiles(ev)) return; ev.preventDefault(); ev.dataTransfer.dropEffect = 'copy'; zone.classList.add('drop'); });
    zone.addEventListener('dragleave', (ev) => { if (!zone.contains(ev.relatedTarget)) zone.classList.remove('drop'); });
    zone.addEventListener('drop', async (ev) => {
      if (!hasFiles(ev)) return;
      ev.preventDefault();
      zone.classList.remove('drop');
      for (const f of ev.dataTransfer.files) await addFile(f);
    });
  }
}
async function addFile(file) {
  if (/\.gguf$/i.test(file.name)) return addGgufModel(file);
  let data;
  try { data = JSON.parse(await file.text()); } catch { toast(`${file.name}: drop a .gguf model or a Tensor Transit .json file.`); return; }
  if (data && data.schema === 'tensor-transit/machine/2') return addMachineData(data, file.name);
  if (data && data.schema === 'tensor-transit/model/1') return addModelData(data, file.name);
  if (data && data.schema === 'tensor-transit/scenario/1') return addScenarioData(data, file.name);
  toast(`${file.name} is not a Tensor Transit machine, model or scenario file.`);
}
async function importScenarioFile(file) {
  let sc;
  try { sc = JSON.parse(await file.text()); } catch { toast(`${file.name} is not valid JSON.`); return; }
  return addScenarioData(sc, file.name);
}
async function addScenarioData(sc, fileName) {
  const file = { name: fileName };
  const err = checkScenario(sc);
  if (err) { toast(`${file.name}: ${err}.`); return; }
  sc.id = slug(sc.id || file.name.replace(/\.json$/i, ''));
  if (sc.machine && !machineDesc(sc.machine)) toast(`${file.name} was made for a machine this page does not know (${sc.machine}); it plays on ${S.machine.name}.`);
  if (!sc.machine || !machineDesc(sc.machine)) sc.machine = S.machine.id;
  if (sc.duration == null) sc.duration = Math.max(0, ...sc.events.map((e) => (e.t || 0) + (e.d || 0)));
  sc.createdAt = new Date().toISOString();
  if (sc.model && !S.models.has(sc.model)) toast(`${file.name} uses a model this page does not know (${sc.model}); it plays without the model's details.`);
  // the shared store takes documents up to about 250 KB; bigger scenarios stay in this browser
  let shared = false;
  if (S.chan && JSON.stringify(sc).length < 250000) {
    try { await S.chan.saveScenario(sc.id, { ...stripDoc(sc), by: 'you' }); S.pushed.set(sc.id, { ...sc, by: 'you', _pushed: true, _mine: true }); shared = true; } catch (e) { console.error(e); }
  }
  if (!shared) { S.localScenarios.set(sc.id, { ...sc, _local: true }); saveLocalScenarios(); }
  S.hidden.scenarios.delete(sc.id);
  selectScenario(sc.id);
  toast(`Added “${sc.title || sc.id}”${shared ? '' : ', kept in this browser'}.`, () => removeScenarioQuiet(sc.id));
}
async function removeScenarioQuiet(id) {
  if (S.pushed.has(id) && S.chan) { await S.chan.deleteScenario(id); S.pushed.delete(id); }
  if (S.localScenarios.has(id)) { S.localScenarios.delete(id); saveLocalScenarios(); }
  if (S.current === id) { const next = allScenarios()[0]; if (next) selectScenario(next.id); }
  renderSide();
}

async function addGgufModel(file) {
  toast(`Reading the header of ${file.name}…`);
  let m;
  try { m = await modelFromGguf(file, file.name); } catch (err) { toast(`${file.name}: ${err.message}.`); return; }
  await addModel(m);
}
async function importModelFile(file) {
  let m;
  try { m = JSON.parse(await file.text()); } catch { toast(`${file.name} is not valid JSON.`); return; }
  return addModelData(m, file.name);
}
async function addModelData(m, fileName) {
  const err = checkModel(m);
  if (err) { toast(`${fileName}: ${err}.`); return; }
  await addModel(m);
}
async function addModel(m) {
  m.createdAt = new Date().toISOString();
  let shared = false;
  if (S.chan && JSON.stringify(m).length < 250000) {
    try { await S.chan.saveModel(m.id, { ...stripDoc(m), by: 'you' }); S.dbModels.set(m.id, { ...m, by: 'you', _db: true, _mine: true }); shared = true; } catch (e) { console.error(e); }
  }
  if (!shared) { S.localModels.set(m.id, m); saveLocalModels(); }
  if (S.hidden.models.delete(m.id)) saveHidden();
  rebuildModels();
  renderSide();
  S.sel = { type: 'model', id: m.id };
  S.openIdea = null;
  S.page = 'details';
  renderInspector();
  showInsp();
  const shape = `${m.kind === 'moe' ? `MoE, ${m.experts.count} experts` : 'dense'}, ${m.dims.layers} layers, ${fmtBytes(m.totals.weights_bytes)}`;
  toast(`Added ${m.name} (${shape})${shared ? '' : ', kept in this browser'}.`, async () => {
    if (S.dbModels.has(m.id) && S.chan) { await S.chan.deleteModel(m.id); S.dbModels.delete(m.id); }
    if (S.localModels.has(m.id)) { S.localModels.delete(m.id); saveLocalModels(); }
    rebuildModels(); if (S.sel && S.sel.id === m.id) S.sel = null; renderSide(); renderInspector();
  });
}

// ----- machines: the switcher, adding and removing -----
const CARET = iconSvg('caret-down');
function renderMachineBox() {
  const box = $('machine-box');
  if (!box || !S.machine) return;
  const M = S.machine;
  const caret = el('span', { class: 'caret' });
  caret.innerHTML = CARET;
  // the profile's name, and where it comes from: bundled with the page, or added (a file, the shared store).
  // What the machine is made of stays in the tooltip, the menu's rows and the details page
  const tag = (machineDesc(M.id) || {})._builtin ? 'built-in' : 'custom';
  box.replaceChildren(el('button', {
    type: 'button', class: 'mb-btn', 'aria-haspopup': 'menu', 'aria-expanded': S.menuKey === 'machine' ? 'true' : 'false', 'data-menu': 'machine', title: `${M.name} (${tag}): ${M.summary}. Switch machines or add one.`,
    'aria-label': `Machine: ${M.name}, ${tag}, ${M.summary}. Switch machines or add one.`, onclick: (ev) => machineMenu(ev.currentTarget),
  }, icon('chip'), el('b', { text: M.name }), el('span', { class: 'mb-tag', text: tag }), caret));
}
function machineMenu(anchor) {
  const cur = S.machine.id;
  const rows = allMachines().map((d) => {
    const item = el('button', {
      class: 'item', type: 'button', role: 'menuitemradio', 'aria-checked': d.id === cur ? 'true' : 'false', 'aria-current': d.id === cur ? 'true' : null, ...SLIDE,
      onclick: () => { closeMenu(); if (d.id !== cur) switchMachine(d.id); },
      onkeydown: (ev) => { if (ev.key === 'Delete' && !d._builtin) { closeMenu(); removeMachine(d.id); } },
    }, line('t', d.name || d.id), el('span', { class: 'm' }, machineChip(d)), line('sub', d.summary || ''));
    return { el: d._builtin ? el('div', { class: 'row' }, item) : sideRow(item, `machine ${d.name || d.id}`, () => { closeMenu(); removeMachine(d.id); }) };
  });
  openMenu(anchor, [
    { el: el('div', { class: 'menu-h', text: 'Machines' }) },
    ...rows,
    { el: el('div', { class: 'menu-sep', role: 'separator' }) },
    { icon: 'file', label: 'Import a machine file…', hint: 'A tensor-transit/machine/2 .json, or drop it on the map', run: () => pickFile('.json,application/json', importMachineFile) },
    unlessStatic({ icon: 'ask', label: 'Ask Claude to add one…', hint: 'Describe the computer; Claude writes the file', run: () => askClaude('machine') }),
  ], { align: 'right', wide: true });
}
function saveLocalMachines() { localSet(MY_MACHINES_KEY, [...S.localMachines.values()].map(stripDoc)); }
async function importMachineFile(file) {
  let d;
  try { d = JSON.parse(await file.text()); } catch { toast(`${file.name} is not valid JSON.`); return; }
  return addMachineData(d, file.name);
}
async function addMachineData(desc, fileName) {
  const err = checkMachine(desc);
  if (err) { toast(`${fileName}: ${err}.`); return; }
  try { compileMachine(desc); } catch (e) { console.error(e); toast(`${fileName}: this machine could not be laid out (${e.message}).`); return; }
  const d = { ...desc, id: slug(desc.id || fileName.replace(/\.json$/i, '')), createdAt: new Date().toISOString() };
  if (S.bundledMachines.has(d.id)) d.id = `${d.id}-yours`; // the bundled machine keeps its id
  let shared = false;
  if (S.chan && JSON.stringify(d).length < 250000) {
    try { await S.chan.saveMachine(d.id, { ...stripDoc(d), by: 'you' }); S.dbMachines.set(d.id, { ...d, by: 'you', _db: true, _mine: true }); shared = true; } catch (e) { console.error(e); }
  }
  if (!shared) { S.localMachines.set(d.id, { ...d, _local: true }); saveLocalMachines(); }
  switchMachine(d.id, { quiet: true });
  toast(`Added ${d.name || d.id}${d.summary ? ` (${d.summary})` : ''}${shared ? '' : ', kept in this browser'}.`, () => removeMachine(d.id, { quiet: true }));
}
// A machine you or Claude added goes from the shared store or this browser; the bundled one stays.
async function removeMachine(id, { quiet = false } = {}) {
  const d = machineDesc(id);
  if (!d || d._builtin) return;
  const name = d.name || id;
  const undo = [];
  if (S.dbMachines.has(id) && S.chan) {
    const doc = stripDoc(S.dbMachines.get(id));
    try { await S.chan.deleteMachine(id); } catch (err) { toast(`Could not remove ${name} from the shared store (${err && err.code ? err.code : 'error'}).`); return; }
    S.dbMachines.delete(id);
    undo.push(async () => { await S.chan.saveMachine(id, doc); S.dbMachines.set(id, { ...doc, id, _db: true, _mine: doc.by === 'you' }); });
  }
  if (S.localMachines.has(id)) {
    const kept = S.localMachines.get(id);
    S.localMachines.delete(id); saveLocalMachines();
    undo.push(() => { S.localMachines.set(id, kept); saveLocalMachines(); });
  }
  const shown = S.machine.id === id;
  if (shown) switchMachine(DEFAULT_MACHINE, { quiet: true });
  renderMachineBox();
  if (!quiet) toast(`Removed ${name}.`, async () => { for (const f of undo) await f(); if (shown) switchMachine(id, { quiet: true }); renderMachineBox(); });
}

function askClaude(what) {
  S.draft = what === 'model'
    ? { title: 'Please add a model', kind: 'request', text: 'Model (name, link or path): \nRuntime and settings: ', targets: [] }
    : what === 'machine'
      ? { title: 'Please add a machine', kind: 'request', text: 'Computer (CPU, RAM, GPU, drives, or the exact model): \nWhat runs on it: ', targets: [] }
      : { title: 'Please build a scenario', kind: 'request', text: 'What it should show: \nModel and setup: ', targets: [] };
  openComposer();
  const t = $('idea-text');
  if (t) { t.focus(); const at = t.value.indexOf(':') + 2; t.setSelectionRange(at, at); }
}

// A small handle for driving the view from the browser console (and for Claude's own checks).
window.tensorTransit = {
  seek(t) { S.t = Math.max(0, Math.min(S.P ? S.P.duration : 0, t)); setPlaying(false); },
  play() { setPlaying(true); },
  scenario(id) { selectScenario(id); },
  phase(i) { const ph = S.P && S.P.phases[i]; if (ph) jumpToPhase(ph); },
  // run one frame's view updates for time t now (for checks when the page gets no animation frames)
  renderAt(t, nowMs = performance.now(), playing = S.playing) {
    S.t = t;
    S.state = S.sim.at(S.P, t);
    if (S.scene) S.scene.update(S.state, nowMs, playing);
    S.timeline.draw(t);
    updateClock();
    updateNow(S.state);
    updateLive(S.state);
    return S.state;
  },
  focus(id) { setFocus(id); },
  get state() { return S.state; },
  get time() { return S.t; },
  // for checks from the console: the scene, the engine and the prepared scenario
  get scene() { return S.scene; },
  get sim() { return S.sim; },
  get prepared() { return S.P; },
};
