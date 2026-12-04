# Uncensored Generator

**Local, offline, uncensored AI image generator and photo editor for Apple Silicon Macs.**
Runs [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) in its uncensored GGUF build
([abenzerps/Qwen-Image-2.1-Uncensored-GGUF](https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF))
on Metal (MPS), with a one-page web UI, a CLI and an HTTP API. No ComfyUI node graph, no cloud,
no accounts, no content filters. Everything stays on your Mac.

> Russian documentation / документация по-русски: [README.ru.md](README.ru.md)

![Uncensored Generator web UI](docs/screenshot.jpg)

## What it does

- **Text to image** — photorealism, illustration, anime, posters; excellent text rendering
  (signs, labels, typography, including Cyrillic and CJK); understands English, Russian and Chinese prompts.
- **Photo editing by instruction** (image-to-image with up to 16 reference photos): drop a photo,
  type what to change — "replace the background with a beach", "make it an oil painting",
  "put the jacket from the second photo on the person from the first". No masks, no inpainting setup.
- **No censorship** — the model build has no safety filters and this app adds none.
- **Runs entirely offline** on an Apple Silicon Mac (M1–M5) with 24 GB RAM (16 GB works with the smaller quants).
- **Simple UI**: one page, English / Russian, live progress with previews, gallery with seed/prompt
  metadata read back from the PNG files, one-click "repeat with this seed", delete, wipe.
- **CLI and HTTP API** for scripting and batch runs.
- **Lean engine**: only the inference core of ComfyUI (`comfy` library + GGUF loader) is used,
  as a plain Python library. No ComfyUI frontend, server, graph executor or custom nodes.

## Requirements

- Apple Silicon Mac (M1 or newer). Built and tested on an M5 Pro with 24 GB; Q4_K_M + int8 text
  encoder need ~15 GB of memory while generating.
- macOS 14+, Python 3.12 or 3.13 (`brew install python@3.13`), ~16 GB of free disk for models.
- Optional: `brew install aria2` for fast multi-connection model downloads.

The engine itself is plain PyTorch and also runs on NVIDIA GPUs / CPU, but the launch scripts,
memory tuning and the VAE fix below target macOS/Metal.

## Quick start

```bash
git clone https://github.com/Surfer-liner/uncensored_generator.git
cd uncensored_generator
./install.sh            # venv + PyTorch (Metal) + dependencies
./download_models.sh    # ~15 GB: model (Q4_K_M), text encoder (int8), VAE — resumable, SHA256-checked
./start.command         # starts the server, opens http://127.0.0.1:8188, warms the model up
```

`start.command` can also be double-clicked in Finder. Stop everything (and free the memory) with
`./stop.command`. Server log: `logs/server.log`.

### Launch modes

| Launcher | What runs | Browser |
|---|---|---|
| `./start.command` | engine + API + web UI (`--mode full`) | opens http://127.0.0.1:8188 |
| `./start-api.command` | engine + API only, no UI (`--mode api`) | no; docs at http://127.0.0.1:8188/api/docs |
| `./start-ui.command` | engine + web UI; the external API (`/api/txt2img`, `/api/img2img`, `/api/docs`) is off (`--mode ui`) | opens the UI |
| `./stop.command` | stops whichever mode is running and frees the memory | |

All launchers accept server flags, e.g. `./start-api.command --no-warmup --disable-smart-memory`,
`PORT=8189 ./start.command`, or `./start-api.command --host 0.0.0.0` to accept requests from other
devices on your LAN (there is no authentication — only do this on a network you trust).

## Usage

### Web UI — http://127.0.0.1:8188

Prompt, optional photos (drag & drop, click, or ⌘V), size presets (1:1, 16:9, 9:16, 4:3, 3:4, large;
"same as photo" in edit mode), steps 20/25/40, 1/2/4 variants. "Advanced": negative prompt, CFG, seed,
reference downscale resolution. Generate with the button or ⌘+Enter; the same button stops the job.
Results appear on the right with open / download / repeat-seed / delete; "Wipe all" clears `output/`
and `input/`. Language switch EN/RU is in the sidebar header.

### CLI

```bash
./generate.py "a red fox on a mossy rock in a misty forest at dawn, cinematic light"
./generate.py "neon sign that says 'OPEN 24/7' above a rainy Tokyo alley" --size 768x1344 --count 4
./generate.py "replace the background with a sunny beach, keep the person unchanged" --image photo.jpg
./generate.py "anime style, keep the pose and face" --image photo.jpg --steps 40
```

| Option | Meaning | Default |
|---|---|---|
| `--size WxH` | output size, multiples of 16 (`1344x768`, `768x1344`, `1536x1536`) | `1024x1024`, or the photo size in edit mode |
| `--steps N` | sampling steps: 20–25 fast, 40–50 best quality | `25` |
| `--cfg X` | guidance; `1.0` is the official mode (negative prompt ignored), raise to 2.5–4 with `-n` | `1.0` |
| `-n "..."` | negative prompt (only with `--cfg` > 1) | empty |
| `--seed N` | fixed seed to reproduce a result | random |
| `--count N` | number of variants (consecutive seeds) | `1` |
| `-i FILE` / `--image` | reference photo, repeatable up to 16 times; enables edit mode | |
| `--resolution N` | downscale references to about N×N pixels | `1024` |
| `--sampler` / `--scheduler` | `euler` / `simple` by default; `res_multistep`, `dpmpp_2m`… also work | |
| `--out DIR` | copy results to another folder | `output/` |

Different server address: `SERVER_URL=http://127.0.0.1:8189 ./generate.py ...`

### HTTP API

Simplest form — one request in, a PNG out:

```bash
# text to image
curl -s -X POST http://127.0.0.1:8188/api/txt2img \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "a red fox on a mossy rock, misty forest, dawn", "width": 1024, "height": 1024, "steps": 25}' \
  -o fox.png
```

```bash
# photo editing: one or more photos + an instruction
curl -s -X POST http://127.0.0.1:8188/api/img2img \
  -F image=@photo.jpg -F prompt='replace the background with a sunny beach' -F steps=40 \
  -o edited.png
```

Both return `image/png` (seed and file name in the `X-Seed` / `X-Filename` headers), or JSON with
`?format=json`. The request waits for the generation to finish (minutes), the job goes through the
same single queue as the UI. Full reference with async jobs, websocket events and Python/JavaScript
examples: [docs/API.md](docs/API.md), also served live at http://127.0.0.1:8188/api/docs.

Async API (what the UI and `generate.py` use):

| Endpoint | Purpose |
|---|---|
| `GET /api` | machine-readable index of all endpoints |
| `GET /api/status` | readiness, mode, loaded models, queue, current job |
| `POST /api/upload` (multipart field `image`) | store a photo in `input/`, returns its name |
| `POST /api/generate` (JSON: prompt, negative, width, height, steps, cfg, seed, count, sampler, scheduler, images, resolution, size_from_photo) | enqueue jobs, returns ids and seeds |
| `GET /api/job/<id>` | queued / running / done / error / cancelled, step, result |
| `GET /api/job/<id>/image` | the finished PNG |
| `POST /api/cancel` (`{"id": ...}` or `{}`) | interrupt the current job / clear the queue |
| `GET /api/images` | gallery: files in `output/` with their generation metadata |
| `GET /output/<file>`, `GET /input/<file>` | the files |
| `POST /api/delete`, `POST /api/delete_all` | delete one file / all images |
| `GET /ws` | websocket events: queued, started, stage, progress (with preview), done, error, cancelled |

The server binds to 127.0.0.1 only. Every PNG carries a `generator` text chunk with the full
parameters (prompt, negative, seed, steps, cfg, sampler, size, reference names, model files).

## Photo editing tips

- Write instructions the way you would tell a person: "remove the glasses", "make it night and rain",
  "turn it into a watercolor". Whatever you do not mention, the model tries to keep.
- Output size defaults to the first photo's size (downscaled to `--resolution`, rounded to a multiple
  of 32). Forcing another size works but edits may drift; the official recommendation is to keep it.
- Use 40 steps for heavy changes.

## Prompting tips

- Long, descriptive, caption-like prompts work best: subject, environment, light, style, lens, mood.
- Put on-image text in quotes: `a poster with the text "SUMMER SALE"`.
- Add `no text, no watermark, no logos` when you do not want typography.
- Name the style explicitly: `photorealistic`, `anime illustration`, `oil painting`, `3D render`,
  `film still, 35mm, Kodak Portra`.
- Transparent background: `This is an RGBA format image with transparency. <description>. The image has an alpha channel and a transparent background.`
- Negative prompts are rarely needed. If results look off, raise steps to 40 first, then CFG to 2.5–3
  with something like `blurry, deformed, extra fingers, text, watermark`.

## Performance (M5 Pro, 24 GB, Q4_K_M + int8 text encoder)

| Job | Time |
|---|---|
| warm-up on start (load models + 1 step at 512²) | ~25 s |
| text to image 1024×1024, 25 steps | ~180 s (~7 s/step) |
| photo edit at photo size, 40 steps | ~360 s (~9 s/step) |

Time scales with steps and pixel count; 1536² is roughly 2× slower than 1024². The text encoder runs
on the CPU (int8 weights dequantized on the fly), the diffusion model and VAE run on Metal.
`run.sh` sets `PYTORCH_ENABLE_MPS_FALLBACK=1` and caps the Metal allocator at ~16 GiB so that a large
decode falls back to tiled VAE instead of swapping.

Out of memory? Close heavy apps, use 1024×1024, try `./start.command --disable-smart-memory`, and as
a last resort `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 ./run.sh` (removes the cap, may swap).

## Other quants

```bash
QUANT=Q8_0 ./download_models.sh     # Q4_0 | Q4_K_M | Q5_K_M | Q6_K | Q8_0 | BF16
```

The server picks up `qwen-image-2.1-UC-*.gguf` from `models/diffusion_models/` automatically;
with several files present choose one with `./start.command --unet qwen-image-2.1-UC-Q8_0.gguf`.
Q4_K_M 4.6 GB (balanced), Q6_K 5.9 GB (near Q8), Q8_0 7.6 GB (near lossless, often the fastest on
Metal because Q8 dequantization is simpler than K-quants), BF16 14.2 GB (does not fit 24 GB together
with the encoder). The bf16 text encoder (17.5 GB) is not worth it on 24 GB; `*fp8*` files do not
work on Metal at all. LoRAs are not wired up yet (a few lines in `engine/pipeline.py` via
`comfy.sd.load_lora_for_models` if you need them).

## How it works

```
uncensored_generator/
├── engine/
│   ├── core/            the `comfy` library from ComfyUI 0.37.0 (unmodified copy) + GGUF loader
│   ├── pipeline.py      Engine: model loading, text-to-image, photo editing, progress, previews, interrupt
│   ├── common.py        generation parameters, PNG metadata
│   ├── mps_fix.py       Apple Silicon fixes (see below)
│   ├── mock.py          fake engine for UI development without models
│   └── selftest.py      end-to-end self-test on the real models
├── server.py            aiohttp server: UI, HTTP API, websocket, single-worker job queue
├── web/index.html       the UI (one file, no build step)
├── generate.py          CLI (standard library only)
├── docs/API.md          HTTP API reference
├── start.command        engine + API + UI      start-api.command  engine + API      start-ui.command  engine + UI
├── stop.command / run.sh / install.sh / download_models.sh
└── models/ input/ output/ logs/
```

`engine/pipeline.py` reproduces exactly what the official Comfy-Org Qwen-Image 2.1 workflow does
(UnetLoaderGGUF → TextEncodeQwenImage21 → KSampler euler/simple → VAEDecode), but as direct
library calls: no graph, no node registry, no execution cache.

**Apple Silicon VAE fix.** PyTorch on MPS has a bug where front-padding with `F.pad` returns
zeros/NaN for tensors above ~4M elements, which silently turns the Qwen-Image 2.1 VAE encode of a
reference photo into noise (ComfyUI issue #16433). `engine/mps_fix.py` rewrites that one op with
`torch.cat` on MPS only (verified: 49 dB VAE round-trip on Metal, same as CPU) and teaches the core to
recognise `MPS backend out of memory` so it falls back to tiled VAE instead of crashing.
Blunt alternative: `./start.command --cpu-vae`.

### Updating the core

Clone a fresh ComfyUI somewhere, replace `engine/core/comfy/` with its `comfy/` directory and update
`engine/core/comfyui_version.py`; from [leejet/ComfyUI-GGUF](https://github.com/leejet/ComfyUI-GGUF)
replace `loader.py`, `ops.py`, `dequant.py` in `engine/core/gguf_loader/`. Then `./install.sh` and
`.venv/bin/python -m engine.selftest`. If upstream changes the Qwen nodes
(`comfy_extras/nodes_qwen.py`, `TextEncodeQwenImage21`), mirror the change in `engine/pipeline.py`.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `start.command` says models are missing | wait for `./download_models.sh` to finish (`*.aria2` files mean it is still downloading) |
| `generate.py`: server not responding | start it with `./start.command`, or set `SERVER_URL` |
| Port 8188 busy | `./stop.command` then `./start.command`, or `PORT=8189 ./start.command` |
| Black image or noise | known bf16-on-macOS issue: `./start.command --use-split-cross-attention --disable-smart-memory` |
| Reference photo turns into noise in edit mode | `./start.command --cpu-vae` |
| `Undefined type Float8_e4m3fn` | fp8 files do not work on Metal, use GGUF |
| Very slow / swapping | see Performance; make sure no second server is running (`./stop.command`) |
| Want to test the engine without the server | `./stop.command`, then `.venv/bin/python -m engine.selftest` |

## Responsible use

The model has no built-in restrictions and this software adds none. You are responsible for what
you generate and how you use it. Do not create sexual imagery of real people without their consent,
any sexual content involving minors, or content that is illegal where you live. The model is
released under the Qwen Research License (non-commercial); check the model card before commercial use.

## Credits and license

- Inference core: the `comfy` library from [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
  by comfyanonymous and contributors (GPL-3.0), vendored unmodified in `engine/core/comfy/`.
- GGUF loading: [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) by city96 (Apache-2.0),
  via the [leejet fork](https://github.com/leejet/ComfyUI-GGUF) with Qwen-Image 2.1 support,
  vendored in `engine/core/gguf_loader/`.
- Model: [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) by the Qwen team (Alibaba),
  uncensored GGUF quantization by [abenzerps](https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF).

This project is licensed under the **GNU GPL v3** (see [LICENSE](LICENSE)) because it includes
GPL-licensed ComfyUI code. Upstream license texts are kept in `engine/core/LICENSE-ComfyUI` and
`engine/core/gguf_loader/LICENSE`.

---

*Keywords: uncensored AI image generator, local image generation, offline, Qwen-Image 2.1,
Qwen Image Edit, GGUF, Apple Silicon, M1 M2 M3 M4 M5, macOS, Metal, MPS, text-to-image,
image-to-image, AI photo editing, no content filter, NSFW capable, ComfyUI alternative, ComfyUI core
without the node UI, simple web UI, CLI, HTTP API.*
