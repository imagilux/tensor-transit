// Data in and out. Bundled files ship with the page; the artifact database carries what Claude pushes
// (machines, scenarios, models) and what you send back (ideas). Without the database the page still works on the bundled set.

async function getJSON(path) {
  const r = await fetch(path, { cache: 'no-cache' });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

export async function loadBundled() {
  const index = await getJSON('data/index.json');
  const [machines, models, scenarios] = await Promise.all([
    Promise.all((index.machines || []).map((f) => getJSON('data/machines/' + f))),
    Promise.all(index.models.map((f) => getJSON('data/models/' + f))),
    Promise.all(index.scenarios.map((f) => getJSON('data/scenarios/' + f))),
  ]);
  return { machines, models, scenarios };
}

export async function connect({ onScenarios, onModels, onIdeas, onPrefs = () => {}, onMachines = () => {}, onState }) {
  const claude = window.claude;
  if (!claude || typeof claude.use !== 'function') { onState('offline'); return null; }
  onState('connecting');
  let db = null;
  try { db = await claude.use('db'); } catch { db = null; }
  if (!db) { onState('offline'); return null; }
  let answered = false;
  const timer = setTimeout(() => { if (!answered) onState('slow'); }, 10000);
  const ok = () => { if (!answered) { answered = true; clearTimeout(timer); } onState('live'); };
  const fail = (err) => { answered = true; clearTimeout(timer); onState('error', err); };
  const watch = (name, cb) => db.collection(name).onSnapshot((snap) => {
    if (!snap.metadata.fromCache) ok();
    cb(snap.docs.filter((d) => d.exists).map((d) => ({ ...d.data(), _id: d.id })));
  }, fail);
  const unsubs = [watch('scenarios', onScenarios), watch('models', onModels), watch('ideas', onIdeas), watch('prefs', onPrefs), watch('machines', onMachines)];
  return {
    async saveIdea(id, data) { await db.collection('ideas').doc(id).set(data); },
    async updateIdea(id, data) { await db.collection('ideas').doc(id).update(data); },
    // scenarios and models you add (by: 'you') or remove; prefs/sidebar lists the built-ins you removed
    async saveScenario(id, data) { await db.collection('scenarios').doc(id).set(data); },
    async deleteScenario(id) { await db.collection('scenarios').doc(id).delete(); },
    async saveModel(id, data) { await db.collection('models').doc(id).set(data); },
    async deleteModel(id) { await db.collection('models').doc(id).delete(); },
    async savePrefs(id, data) { await db.collection('prefs').doc(id).set(data); },
    // machines you add (by: 'you') or Claude pushes
    async saveMachine(id, data) { await db.collection('machines').doc(id).set(data); },
    async deleteMachine(id) { await db.collection('machines').doc(id).delete(); },
    close() { unsubs.forEach((u) => u()); },
  };
}

// This browser's storage, for what has no shared store (a local preview, a signed-out view) or does not fit it.
export function localGet(key, fallback) {
  try { const v = JSON.parse(localStorage.getItem(key) || 'null'); return v == null ? fallback : v; } catch { return fallback; }
}
export function localSet(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
}

// Local fallback for ideas when the database is not available (a local preview, a signed-out view).
const KEY = 'tensor-transit:ideas';
export function localIdeas() {
  try { return JSON.parse(localStorage.getItem(KEY) || '[]'); } catch { return []; }
}
export function saveLocalIdea(idea) {
  try {
    const all = localIdeas().filter((i) => i._id !== idea._id);
    all.unshift(idea);
    localStorage.setItem(KEY, JSON.stringify(all.slice(0, 100)));
    return true;
  } catch { return false; }
}
