# Uncensored Generator — HTTP API

Everything runs on your own machine: `http://127.0.0.1:8188` by default (`--host 0.0.0.0` makes the
server reachable from other devices on your network). No API key, no cloud, no rate limits.

There is one worker thread and one queue: the web page, `generate.py` and every curl call share it,
so jobs wait for each other instead of fighting over memory.

Two ways to use it:

* **synchronous** — `POST /api/txt2img` and `POST /api/img2img` hold the connection until the image is
  ready and return the PNG itself. One request, one picture.
* **asynchronous** — `POST /api/generate` queues one or more jobs and returns their ids; you poll
  `GET /api/job/{id}` or listen on the websocket `/ws` for live progress and previews.

A live version of this list is served by the running server: `GET /api/docs` (HTML) and `GET /api` (JSON).

## Server modes

| `--mode` | `/` | External API (`/api/txt2img`, `/api/img2img`, `/api/job/{id}/image`, `/api`, `/api/docs`) |
|---|---|---|
| `full` (default) | the web page | on |
| `api` | `302` to `/api/docs` (or the JSON index with `Accept: application/json`) | on |
| `ui` | the web page | off — they answer `404 {"error": "external API is disabled in ui mode, start with --mode full or api"}` |

The page-facing endpoints (`/api/status`, `/api/generate`, `/api/job/{id}`, `/api/cancel`, `/api/upload`,
`/api/images`, `/api/delete`, `/api/delete_all`, `/output/*`, `/input/*`, `/ws`) work in every mode.
The current mode is reported in `GET /api/status` as `"mode"`.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `POST` | `/api/txt2img` | Text to image, synchronous. Returns `image/png` (or JSON). |
| `POST` | `/api/img2img` | Photo editing, synchronous. Multipart with one or more `image` files. |
| `GET` | `/api/status` | Engine state, models, samplers, queue, current job, mode. |
| `POST` | `/api/generate` | Queue `count` jobs, returns ids and seeds. |
| `GET` | `/api/job/{id}` | Job state and result metadata. |
| `GET` | `/api/job/{id}/image` | The PNG of a finished job (`404` while it is not done). |
| `POST` | `/api/cancel` | Cancel one job (`{"id": "..."}`) or everything (`{}`). |
| `POST` | `/api/upload` | Upload a photo into `input/` (multipart field `image`). |
| `GET` | `/api/images?limit=300` | Everything in `output/`, newest first, with PNG metadata. |
| `GET` | `/output/{filename}` | A generated image. `/input/{filename}` serves uploaded photos. |
| `POST` | `/api/delete` | Delete one file. |
| `POST` | `/api/delete_all` | Delete every image in `output/` and/or `input/`. |
| `GET` | `/ws` | Websocket with live events. |
| `GET` | `/api` · `/api/docs` | This list as JSON · as an HTML page. |

## Synchronous: text to image

```bash
curl -s -X POST http://127.0.0.1:8188/api/txt2img \
     -H 'Content-Type: application/json' \
     -d '{"prompt":"a red fox"}' -o fox.png
```

The body can also be form fields, so plain curl works too:

```bash
curl -s -F prompt='a red fox in a foggy forest' -F steps=30 -F size_from_photo=false \
     http://127.0.0.1:8188/api/txt2img -o fox.png
```

| Field | Default | Notes |
|---|---|---|
| `prompt` | — | required, any language |
| `negative` | `""` | only matters when `cfg > 1` |
| `width`, `height` | `1024` | 256…2048, multiples of 16 |
| `steps` | `25` | 1…150 |
| `cfg` | `1.0` | 0…30 |
| `seed` | random | 0…4294967295 |
| `sampler`, `scheduler` | `euler`, `simple` | see `/api/status` for the full lists |

The response is `200 image/png` with headers `X-Job-Id`, `X-Seed`, `X-Filename`, `X-Seconds`.
Ask for JSON instead with `?format=json` or `Accept: application/json`:

```json
{"id": "9f1c2ab0d431", "seed": 3659433270, "filename": "qwen21_00004.png",
 "url": "/output/qwen21_00004.png", "seconds": 41.2, "width": 1024, "height": 1024,
 "prompt": "a red fox", "negative": "", "steps": 25, "cfg": 1.0,
 "sampler": "euler", "scheduler": "simple", "mode": "t2i", "images": []}
```

Errors: `400` with `{"error": "..."}` for bad parameters, `500` for a failed generation,
`499` if the job was cancelled while you were waiting.

## Synchronous: photo editing

```bash
curl -s -F image=@photo.jpg -F prompt='make it night' \
     http://127.0.0.1:8188/api/img2img -o out.png
```

Up to 16 reference photos, repeat the field:

```bash
curl -s -F image=@a.jpg -F image=@b.png -F prompt='make it anime style' -F steps=30 \
     http://127.0.0.1:8188/api/img2img -o out.png
```

Same text fields as `txt2img`, plus:

| Field | Default | Notes |
|---|---|---|
| `image` | — | required, one or more files (repeat the field), up to 16 |
| `resolution` | `1024` | references are shrunk to about `resolution²` pixels, sides multiple of 32; `0` keeps their own size |
| `width`, `height` | not set | when both are given the output uses them; otherwise it matches the first photo after shrinking |

Uploaded files land in `input/` with sanitized names (Cyrillic is transliterated), so a 900×600 photo
with `resolution=1024` produces a 1248×832 image.

## Asynchronous: queue, poll, download

```bash
# 1. queue two jobs with consecutive seeds
curl -s -X POST http://127.0.0.1:8188/api/generate \
     -H 'Content-Type: application/json' \
     -d '{"prompt":"a red fox","count":2,"steps":25}'
# {"jobs":[{"id":"1a2b3c4d5e6f","seed":123},{"id":"7a8b9c0d1e2f","seed":124}]}

# 2. poll one of them
curl -s http://127.0.0.1:8188/api/job/1a2b3c4d5e6f
# {"id":"...","state":"running","step":7,"total":25,"stage":"sample","image":null, ...}

# 3. when state is "done", take the picture
curl -s http://127.0.0.1:8188/api/job/1a2b3c4d5e6f/image -o fox.png
```

`state` is one of `queued`, `running`, `done`, `error`, `cancelled`. A finished job carries `image`
with the same fields as an item of `/api/images`. The last 500 jobs are kept in memory.

Extra fields for `/api/generate`: `count` (1…16, seeds run consecutively), `images` (names already
present in `input/`, from `/api/upload`), `resolution`, `size_from_photo`.

Cancel everything that is queued or running:

```bash
curl -s -X POST http://127.0.0.1:8188/api/cancel -H 'Content-Type: application/json' -d '{}'
```

## Websocket events

Connect to `ws://127.0.0.1:8188/ws`. The server sends JSON text frames and ignores whatever you send:

| `type` | Payload |
|---|---|
| `status` | the whole `/api/status` body; sent on connect and whenever loading state changes |
| `queued` | `id`, `seed`, `prompt` |
| `started` | `id`, `seed` |
| `stage` | `id`, `stage`: `load_models`, `encode`, `sample`, `decode`, `save` |
| `progress` | `id`, `step`, `total`, `preview`: a `data:image/jpeg;base64,…` thumbnail (≤512 px) or `null` |
| `done` | `id`, `seconds`, `image` (same shape as an `/api/images` item) |
| `error` | `id`, `message` |
| `cancelled` | `id` |

## Image metadata

Every PNG in `output/` carries a text chunk named `generator` with the JSON that made it:

```json
{"app": "uncensored_generator", "version": "0.37.0", "mode": "t2i", "prompt": "a red fox",
 "negative": "", "seed": 123, "steps": 25, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
 "width": 1024, "height": 1024, "images": [], "resolution": 1024,
 "models": {"unet": "...", "clip": "...", "vae": "..."}, "seconds": 41.2,
 "created": "2026-09-23T16:00:00+03:00"}
```

`GET /api/images` reads it back, which is how the gallery shows the seed and prompt of old pictures.

## Python, standard library only

```python
import json, urllib.request

def txt2img(prompt, path="out.png", server="http://127.0.0.1:8188", **params):
    body = json.dumps({"prompt": prompt, **params}).encode()
    req = urllib.request.Request(server + "/api/txt2img", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:          # waits until the image is ready
        open(path, "wb").write(r.read())
        return r.headers["X-Seed"], r.headers["X-Filename"]

print(txt2img("a red fox in a foggy forest", steps=30))
```

The project also ships `generate.py`, a command line client over the same API
(`./generate.py "a red fox" --steps 30 --count 2`, `--image photo.jpg` for editing).

## JavaScript

```js
// synchronous: one request, one picture
const r = await fetch('/api/txt2img', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({prompt: 'a red fox', steps: 25}),
});
document.querySelector('img').src = URL.createObjectURL(await r.blob());

// asynchronous with live progress
const {jobs} = await (await fetch('/api/generate', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({prompt: 'a red fox', count: 2}),
})).json();
const mine = new Set(jobs.map(j => j.id));
const ws = new WebSocket(`ws://${location.host}/ws`);
ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (!mine.has(m.id)) return;
  if (m.type === 'progress') console.log(`step ${m.step}/${m.total}`);
  if (m.type === 'done') console.log('ready:', m.image.filename, m.seconds, 's');
};
```
