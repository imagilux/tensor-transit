// What a step is for, in a few sentences, for the expandable step card. An event can carry its own text in
// `why`; otherwise the text follows from the step: operation, unit, regions touched, batch size, model shape.
import { fmtBytes } from './sim.js';

const num = (x) => (x == null ? '?' : Number(x).toLocaleString('en'));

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
      const ups = machine ? (machine.routes[`${e.src}>ram`] || []).filter((h) => (machine.chipsets || []).some((c) => h === `pcie-${c}`)).length : 0;
      const where = ups === 0 ? "The drive is on the CPU's own PCIe lanes" : ups === 1 ? 'The drive sits behind the chipset' : ups === 2 ? 'The drive sits behind both chipset chips' : `The drive sits behind ${ups} chipset chips`;
      const rate = e.d > 0 && e.bytes ? (e.bytes / e.d / 1e9).toFixed(1) : '?';
      const how = drive && drive.read_gbps ? drive.read_conf || 'as given' : 'an estimate: half its link';
      return `Reading the model from ${name} into RAM, where it stays as page cache. llama-server maps the file with MAP_POPULATE, so all ${file} are read before anything goes to the GPU. ${where} and reads about ${rate} GB/s (${how}), so this is most of a cold start; the page cache is why the next start is fast.`;
    }
    if (e.src === 'ram' && e.dst === 'vram') {
      if (e.fill) {
        const r = R(e.fill);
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
      if (e.step === 'qkv') return "This layer's attention weights live in RAM, so the CPU computes the query, key and value projections. The GPU then runs attention over the KV cache, which stays in VRAM.";
      if (e.step === 'proj') return 'The CPU applies the attention output projection, then the result goes back to the GPU.';
      const full = /^Full/.test(label);
      if (batch) {
        return `Attention for ${num(e.n)} prompt tokens at once: each token looks at the tokens before it${full ? (e.depth ? `, including the ${num(e.depth)} already in the cache` : '') : `, at most the last ${num(win)}`}. Every token's key and value are written into this pass's KV slot, so answer tokens can read them later instead of re-reading the prompt.`;
      }
      const kvRead = reads.find(([rid]) => /^kv:/.test(rid));
      return full
        ? `Attention: the new token compares its query with the keys of earlier tokens in this pass's slot and blends their values into its state. It reads this layer's attention weights and ${kvRead ? fmtBytes(kvRead[1]) : 'part'} of the KV cache, then writes its own key and value so later tokens can see it.`
        : `Sliding-window attention: the new token compares itself only with the last ${num(win)} tokens, so its cache read stays small however long the context grows. Its key and value go into a ring that keeps the last ${num(win)}.`;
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
      return `Output head: the final state is multiplied by the vocabulary matrix (${num(d.vocab)} × ${num(d.hidden)}) to score every possible next token.${last}${tied}`;
    }
    if (k === 'sample') return 'Sampling turns the scores into one token (temperature, top-p). That token is printed and becomes the next input.';
  }
  return null;
}
