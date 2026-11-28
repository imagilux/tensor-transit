// What a step is for, in a few sentences, for the expandable step card. An event can carry its own text in
// `why`; otherwise the text follows from the step: operation, unit, regions touched, batch size, model shape.
import { fmtBytes } from './sim.js';

const num = (x) => (x == null ? '?' : Number(x).toLocaleString('en'));

// The share of a scenario's load phase spent reading drives (null without a load phase), kept per scenario.
const shares = new WeakMap();
function diskShare(P, machine) {
  if (shares.has(P)) return shares.get(P);
  const load = (P.phases || []).find((p) => p.id === 'load');
  const isDrive = (id) => { const n = machine && machine.nodes[id]; return n ? n.kind === 'nvme' || n.kind === 'disk' : /^nvme/.test(id || ''); };
  const read = (P.events || []).filter((x) => x.op === 'xfer' && isDrive(x.src)).reduce((a, x) => a + (x.d || 0), 0);
  const share = load && load.end > load.start && read > 0 ? read / (load.end - load.start) : null;
  shares.set(P, share);
  return share;
}

export function explainStep(e, P, model, machine) {
  if (!e) return null;
  if (e.why) return e.why;
  const m = model || { dims: {} };
  const d = m.dims || {};
  const ex = m.experts;
  const llama = m.format === 'gguf';
  const R = (id) => (id && P.regions.get(id)) || null;
  const reads = e.reads || [];
  const readBytes = reads.reduce((a, [, b]) => a + (b || 0), 0);
  const label = e.label || '';
  const win = d.sliding_window;
  const plan = P.scn.plan;
  const batch = e.n > 1;

  if (e.op === 'idle') {
    if (e.on === 'cpu') {
      return e.step === 'parse' || /header/i.test(label)
        ? 'llama-server first reads the file header: the model settings and a table of every tensor (name, shape, type, and where it sits in the file). Nothing is loaded yet.'
        : 'The CPU is busy with bookkeeping between steps.';
    }
    return llama
      ? `The GPU is waiting. Each token runs thousands of small operations over ${num((m.passes || []).length)} layer passes, and launching and synchronising them takes longer than the arithmetic. These gaps are most of a decode token's time, which is why the GPU stays far below its memory bandwidth.`
      : 'A short gap between layers. vLLM replays recorded GPU graphs, so launch overhead stays small and the token is mostly weight reading.';
  }

  if (e.op === 'xfer') {
    const bytes = fmtBytes(e.bytes);
    const drive = machine && machine.nodes[e.src];
    if (drive ? drive.kind === 'nvme' || drive.kind === 'disk' : /^nvme/.test(e.src)) {
      if (/vision/i.test(label)) return `Reading the vision projector file (${bytes}), the part that turns images into tokens the model can read.`;
      const file = m.file ? fmtBytes(m.file.bytes) : 'the whole file';
      const name = drive ? `the ${drive.short || drive.label} drive` : 'the NVMe drive';
      const route = machine ? machine.routes[`${e.src}>ram`] || [] : [];
      const ups = route.filter((h) => (machine.chipsets || []).some((c) => h === `pcie-${c}`)).length;
      // a server's drive sits behind a PCIe switch, and behind the other processor's switch its data also crosses
      // the link between the sockets
      const sw = route.some((h) => (machine.switches || []).some((c) => h === `pcie-${c}`)), far = route.some((h) => /^xgmi/.test(h));
      const where = sw ? `The drive sits behind a PCIe switch${far ? " of the other processor, so its data also crosses the link between the sockets," : ''}`
        : ups === 0 ? "The drive is on the CPU's own PCIe lanes" : ups === 1 ? 'The drive sits behind the chipset' : ups === 2 ? 'The drive sits behind both chipset chips' : `The drive sits behind ${ups} chipset chips`;
      const rate = e.d > 0 && e.bytes ? (e.bytes / e.d / 1e9).toFixed(1) : '?';
      const how = drive && drive.read_gbps ? drive.read_conf || 'as given' : 'an estimate: half its link';
      // how much of the load the drive reads take: most of it on a slow drive, a part of it on a fast one
      const share = diskShare(P, machine);
      const weight = share == null ? '' : share >= 0.5 ? ', so this is most of a cold start' : `, so the read is about ${Math.round(share * 20) * 5} % of this cold start and copying to the GPU most of the rest`;
      return `Reading the model from ${name} into RAM, where it stays as page cache. llama-server maps the file with MAP_POPULATE, so all ${file} are read before anything goes to the GPU. ${where} and reads about ${rate} GB/s (${how})${weight}; the page cache is why the next start is fast.`;
    }
    const otherGpu = (id) => /^gpu\d+$/.test(id || '');
    if ((otherGpu(e.dst) || otherGpu(e.src)) && e.src !== 'cpu' && e.dst !== 'cpu') {
      const out = otherGpu(e.dst);
      const of = batch ? `the batch's ${num(e.n)} tokens` : 'the token';
      if (e.part === 'head') return `The token's final state (${bytes}) goes to the second GPU, which holds the output head. The two cards do not exchange data directly: the copy goes through host memory. The scores then leave for the CPU from that card.`;
      if (e.part === 'attn') {
        // attention weights on the second GPU, the KV cache on the first: four crossings per pass
        if (/Q, K, V/.test(label)) return `The query, key and value of ${of} (${bytes}) come back to the first GPU, which holds the KV cache and runs attention over it.`;
        if (/Attention output/.test(label)) return `The attention result for ${of} (${bytes}) goes to the second GPU again: the output projection's weights live there too.`;
        return out
          ? `The state of ${of} (${bytes}) goes to the second GPU, which holds this layer's attention weights and computes the query, key and value there. The two cards do not exchange data directly: the copy goes through host memory, over each card's own PCIe link.`
          : `The projected result (${bytes}) comes back to the first GPU for the rest of the layer. That makes two round trips between the cards for one attention pass: the price of keeping this layer's attention weights off the first GPU's memory. Modelled, not measured.`;
      }
      if (batch) {
        return out
          ? `The states of the batch's ${num(e.n)} tokens (${bytes}) go to the second GPU, which holds this layer's weights. The two cards do not exchange data directly: the copy goes through host memory, over each card's own PCIe link.`
          : `The second GPU's results for the ${num(e.n)} tokens (${bytes}) come back to the first GPU, which runs the next layers.`;
      }
      return out
        ? `The token's current state (a vector of ${num(d.hidden)} numbers, ${bytes}) goes to the second GPU, which holds this layer's weights. The two cards do not exchange data directly: the copy goes through host memory, and each side waits for the other. This round trip is the price of keeping these weights off the first GPU's memory, and it costs less than running the pass on the CPU.`
        : `The result (${bytes}) comes back to the first GPU, which holds the KV cache and every other layer. Again the copy is tiny; the cost is the wait on both sides.`;
    }
    if (e.src === 'ram' && /^vram\d+$/.test(e.dst || '')) {
      const r = R(e.fill);
      if (r && r.kind === 'vision') return `Copying the vision projector (${bytes}), the part that turns images into tokens the model can read, to the second GPU, which will encode images there. That keeps it out of the first GPU's memory.`;
      const then = r && r.kind === 'weights.attn' ? 'Its projections will run there, two round trips away from the first GPU for every pass, while attention over the KV cache stays on the first GPU.'
        : r && r.kind === 'weights.head' ? "It will run there: every token's final state crosses to that card once, and the scores leave from it."
          : 'It will run there, a round trip away from the first GPU for every token.';
      return `Copying ${r ? (r.kind === 'weights.head' ? 'the ' : '') + r.label.toLowerCase() : 'this part'} (${bytes}) from the page cache to the second GPU's VRAM, over that card's own PCIe link. ${then}`;
    }
    if (e.src === 'ram' && e.dst === 'vram') {
      if (e.fill) {
        const r = R(e.fill);
        if (r && r.kind === 'vision') return `Copying the vision projector (${bytes}), the part that turns images into tokens the model can read, to VRAM: the GPU will encode images.`;
        return `Copying ${r ? r.label.toLowerCase() : 'this part'} (${bytes}) from the page cache to VRAM over PCIe. Only parts placed on the GPU are copied; parts kept in RAM stay in the page cache and are used there by the CPU.`;
      }
      if (e.n > 1) {
        return `These weights live in RAM, but for a ${num(e.n)}-token batch llama.cpp copies them to the GPU (op offload) and runs the batch there: one ${bytes} copy costs less than pushing ${num(e.n)} tokens through them on the CPU. When writing the answer, one token at a time, the CPU runs them in place instead.`;
      }
      return `vLLM keeps these weights in RAM (--cpu-offload-gb) and copies them to the GPU over PCIe for every token, so each offloaded byte costs PCIe time on every step.`;
    }
    if (/score|logit/i.test(label)) return `The scores for all ${num(d.vocab)} possible tokens go to the CPU, which picks the next token.`;
    if (/token vectors/i.test(label)) return `The batch's token vectors (${bytes}) go to the GPU, which runs the layers.`;
    if (/Q, K, V/.test(label)) return 'The query, key and value the CPU computed go to the GPU, which runs attention over the KV cache in VRAM.';
    return `The token's current state (a vector of ${num(d.hidden)} numbers, ${bytes}) crosses PCIe so the other processor can work on it. The copy is tiny; the cost is the synchronisation, since each side waits for the other.`;
  }

  if (e.op === 'alloc') {
    if (e.reserve === 'kv:full' || /full-attention/.test(label)) {
      return `Reserving the KV cache for the full-attention passes: room for the key and value of every token in the context${plan ? ` (${num(plan.ctx)} tokens, ${plan.kv})` : ''}, one slot per pass. It is set aside in VRAM now and stays empty until tokens are written (the pale tiles on the VRAM map).`;
    }
    if (e.reserve === 'kv:swa' || /sliding-window/.test(label)) {
      return `Reserving the KV cache for the sliding-window passes. They only look back ${num(win)} tokens, so their slots are small and are overwritten in a ring.`;
    }
    if (e.fill === 'cbuf1') return 'Reserving the second GPU\'s own compute buffers and runtime: every card that holds part of the model needs its own, here far smaller than the first GPU\'s because only a few layers\' weights run there.';
    if (e.fill === 'cbuf') return 'Reserving compute buffers: scratch memory for the intermediate results of a whole batch (up to 512 tokens), plus the GPU runtime itself. It grows with batch size and context.';
    if (e.fill === 'pc:vision' || /vision/i.test(label)) {
      const r = R(e.fill);
      return `Loading the vision projector into RAM. With --no-mmproj-offload the CPU encodes images, which keeps ${r ? fmtBytes(r.bytes) : 'it'} out of VRAM; reading an image gets slower, text is unaffected.`;
    }
    if (e.fill === 'cpubuf') return 'Small buffers for the work the CPU does, such as the experts kept in RAM.';
    return 'Setting memory aside.';
  }

  if (e.op === 'compute') {
    const k = e.kind;
    if (k === 'embed') {
      return batch
        ? `The ${num(e.n)} prompt tokens are looked up in the embedding table: each token ID picks one row of ${num(d.hidden)} numbers. llama.cpp keeps this table in RAM, because it is a lookup rather than a matrix multiply.`
        : `A token is just a number. The CPU looks up its row in the embedding table (${num(d.vocab)} rows of ${num(d.hidden)} numbers), which llama.cpp keeps in RAM because it is only a lookup, and sends the vector to the GPU.`;
    }
    if (k === 'attn') {
      const far = /^gpu\d+$/.test(e.on || '');
      if (e.step === 'qkv' && far) return `This layer's attention weights live on the second GPU, so that card computes the query, key and value projections${batch ? ` for the ${num(e.n)} tokens` : ''}, reading ${fmtBytes(readBytes)} from its own memory. The first GPU then runs attention over the KV cache, which stays in its VRAM.`;
      if (e.step === 'proj' && far) return `The second GPU applies the attention output projection${batch ? ` to the ${num(e.n)} tokens` : ''}, then the result goes back to the first GPU.`;
      if (e.step === 'qkv') return "This layer's attention weights live in RAM, so the CPU computes the query, key and value projections. The GPU then runs attention over the KV cache, which stays in VRAM.";
      if (e.step === 'proj') return 'The CPU applies the attention output projection, then the result goes back to the GPU.';
      const full = /^Full/.test(label);
      if (batch) {
        return `Attention for ${num(e.n)} prompt tokens at once: each token looks at the tokens before it${full ? (e.depth ? `, including the ${num(e.depth)} already in the cache` : '') : `, at most the last ${num(win)}`}. Every token's key and value are written into this pass's KV slot, so answer tokens can read them later instead of re-reading the prompt.`;
      }
      const kvRead = reads.find(([rid]) => /^kv:/.test(rid));
      const own = reads.some(([rid]) => !/^kv:/.test(rid));
      return full
        ? `Attention: the new token compares its query with the keys of earlier tokens in this pass's slot and blends their values into its state. It reads ${own ? "this layer's attention weights and " : ''}${kvRead ? fmtBytes(kvRead[1]) : 'part'} of the KV cache, then writes its own key and value so later tokens can see it.`
        : `Sliding-window attention: the new token compares itself only with the last ${num(win)} tokens, so its cache read stays small however long the context grows. Its key and value go into a ring that keeps the last ${num(win)}.`;
    }
    const onGpu2 = /^gpu\d+$/.test(e.on || '');
    if (k === 'moe' && onGpu2) {
      return batch
        ? `Mixture of experts for ${num(e.n)} tokens on the second GPU: nearly every expert is picked by some token, so the whole layer's experts (${fmtBytes(readBytes)}) are read from that card's own memory, once for the batch. Its memory and compute are slower than the first GPU's, yet prompts were measured at the same speed as with these experts in RAM, where each batch needs a copy to the GPU first.`
        : `Mixture of experts on the second GPU: this layer's experts live in its VRAM, which leaves the first GPU's memory to everything else. The router picked ${ex ? ex.used : 'a few'} of ${ex ? ex.count : 'many'}; the second GPU reads just those (${fmtBytes(readBytes)}) from its own, slower memory and computes them. Slower than on the first GPU, faster than the CPU reading them from RAM.`;
    }
    if (k === 'ffn' && onGpu2) {
      return batch
        ? `The MLP for ${num(e.n)} tokens on the second GPU: every weight of the layer is read from that card's memory, once for the whole batch.`
        : `MLP on the second GPU: all ${fmtBytes(readBytes)} of the layer are read from that card's own, slower memory for every token.`;
    }
    if (k === 'moe') {
      if (batch) {
        return `Mixture of experts for ${num(e.n)} tokens: each token's router picks ${ex ? ex.used : 'a few'} of ${ex ? ex.count : 'many'} experts, so nearly every expert is picked by some token and the whole layer's experts (${fmtBytes(readBytes)}) are read. Reading them once for ${num(e.n)} tokens instead of once per token is why the prompt is read many times faster than the answer is written.`;
      }
      if (e.on === 'cpu') {
        return `Mixture of experts on the CPU: this layer's experts are kept in RAM to save VRAM. The router picked ${ex ? ex.used : 'a few'} of ${ex ? ex.count : 'many'}; the CPU reads just those (${fmtBytes(readBytes)}) at about 60 GB/s and computes them, then sends the result back. Each of these passes adds a PCIe round trip and a sync.`;
      }
      const ratio = ex ? Math.round(ex.count / ex.used) : null;
      return `Mixture of experts: a small router picks ${ex ? ex.used : 'a few'} of the layer's ${ex ? ex.count : 'many'} experts for this token, and only those are read (${fmtBytes(readBytes)}${ratio ? `, 1/${ratio} of the layer` : ''}). That is why a ${m.totals ? fmtBytes(m.totals.weights_bytes) : 'large'} model decodes like a much smaller one.`;
    }
    if (k === 'ffn') {
      return batch
        ? `The MLP for ${num(e.n)} tokens: every weight of the layer is used, read once for the whole batch.`
        : `MLP: in a dense model every weight of the layer is used for every token, so all ${fmtBytes(readBytes)} are read each time. This is most of the per-token memory traffic.`;
    }
    if (k === 'head') {
      const last = /last prompt token/.test(label) ? ' Only the last prompt token needs scores: its best next token is the first word of the answer.' : '';
      const tied = m.tied_embeddings ? ' This model reuses its embedding table here (tied embeddings), so the whole table is read for every token.' : '';
      const where = onGpu2 ? ` Here the matrix (${fmtBytes(readBytes)}) lives on the second GPU, which leaves that much of the first GPU's memory to everything else and reads it from slower memory for every token. Modelled, not measured.` : '';
      return `Output head: the final state is multiplied by the vocabulary matrix (${num(d.vocab)} × ${num(d.hidden)}) to score every possible next token.${last}${tied}${where}`;
    }
    if (k === 'sample') return 'Sampling turns the scores into one token (temperature, top-p). That token is printed and becomes the next input.';
  }
  return null;
}
