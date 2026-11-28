# Tensor Transit

Watch a local LLM run on real hardware: weights, KV cache and activations moving between disk, RAM, CPU, GPU and VRAM, from loading the model to writing the answer. Plan where each layer lives.

**Open it: https://www.imagilux.org/tensor-transit/**

- **Play a scenario.** The default one starts with the model file on disk, loads it, reads a 1,024-token prompt and
  writes the answer, on two GPUs. Every transfer rides the real buses (NVMe, PCIe, DDR5, GDDR6) at its modelled speed,
  and every allocation fills tiles on the RAM, VRAM and drive maps. Phases play at their own pace; the step card explains
  what each step is for.
- **Zoom in** on any part: CPU dies and cores, the GPU's compute units and memory chips, chipsets, drives. Click it
  again to zoom back out.
- **Plan placement.** Send each layer's attention and experts to any GPU's VRAM or to RAM (or let Auto pick the
  place that slows decoding least), and see at once whether it fits, how fast it should decode, and the
  `llama-server` or `vllm serve` flags for it; then simulate the plan.
- **Other machines and models.** Switch machines from the top right: a second bundled one is a Dell PowerEdge
  XE7745 server (two EPYC 9965, eight RTX PRO 6000 cards behind four PCIe switches), described from the vendors'
  documents with nothing measured. Or import a machine description. Read a GGUF model's shape from its header, in
  the browser (nothing is uploaded).

Timings come from measurements on the bundled machine: a Ryzen 7 7700X with 64 GB of DDR5, an RX 9070 XT and an
RX 6600, loading models from an NVMe drive on the CPU's own PCIe 5.0 lanes. It runs Inkling 2 Mini with llama.cpp
across both GPUs (five layers' experts and the vision encoder on the RX 6600, everything else on the RX 9070 XT) and
Gemma 4 12B with vLLM on the first. Every figure is tagged *measured*, *spec* or *assumed*; on other machines,
timings are derived from those measurements and marked as estimates.

## Run it locally

It is a static page (three.js from a CDN, no build step):

```bash
python3 -m http.server 8000
```

then open http://localhost:8000. Anything you add (machines, models, plans) stays in your browser.

## Data

- `data/machines/*.json`: machine descriptions (`tensor-transit/machine/2`): CPU dies, memory channels, GPUs with
  their memory and host link, chipsets, drives and what each hangs off. The map is laid out from them.
- `data/models/*.json`: model shapes (`tensor-transit/model/1`): layers, experts, attention types, tensor sizes.
- `data/scenarios/*.json`: what moves where and when (`tensor-transit/scenario/1`).

The page itself is `index.html` with its resources in `assets/`: stylesheets in `assets/css`, the icon sprite and
favicon in `assets/img`, and the two fonts in `assets/fonts`.

## License

MIT, see [LICENSE](LICENSE). The fonts in `assets/fonts` (Big Shoulders Stencil Display, JetBrains Mono) are under
the SIL Open Font License 1.1; their licenses sit next to them.
