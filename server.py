#!/usr/bin/env python3
"""
Наш маленький сервер поверх ядра: раздаёт страницу web/index.html, HTTP API и websocket.

  .venv/bin/python server.py                 # настоящее ядро (engine/pipeline.py)
  .venv/bin/python server.py --mock          # мок-движок, без моделей — для разработки морды

Одна очередь и один рабочий поток: модели большие, параллельно всё равно не посчитать.
Сервер начинает слушать порт сразу, загрузка и прогрев идут в рабочем потоке,
а пришедшие тем временем задачи ждут в очереди.
"""
import argparse
import asyncio
import base64
import io
import json
import logging
import os
import queue
import random
import re
import signal
import sys
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict
from datetime import datetime

from aiohttp import web
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from engine.common import GenerateParams, Interrupted, read_image_meta, save_image  # noqa: E402

INDEX = os.path.join(HERE, "web", "index.html")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")
MAX_UPLOAD = 50 * 1024 * 1024       # 50 МБ на одно фото
MAX_IMAGES = 16                     # столько референсов держит Qwen-Image 2.1
MAX_JOBS = 500                      # столько последних задач помним
PREVIEW_MIN = 320   # меньше этого превью растягиваем (латент даёт W/16 x H/16)
PREVIEW_MAX = 512                   # превью в websocket: не больше этого по большей стороне

log = logging.getLogger("server")

# Транслитерация имён файлов: в input/ хотим только латиницу, цифры и ._-
TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z", "и": "i",
    "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "",
    "э": "e", "ю": "yu", "я": "ya",
}


def core_version():
    """Версия ядра из engine/core/comfyui_version.py (не импортируя comfy)."""
    path = os.path.join(HERE, "engine", "core", "comfyui_version.py")
    try:
        with open(path, encoding="utf-8") as f:
            m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", f.read())
        if m:
            return m.group(1)
    except OSError:
        pass
    return "unknown"


VERSION = core_version()


def scan_models(models_dir):
    """Что лежит в models/ — на случай, если движок ещё не создан."""
    def ls(sub, exts):
        try:
            return sorted(f for f in os.listdir(os.path.join(models_dir, sub))
                          if f.lower().endswith(exts) and not f.startswith("."))
        except OSError:
            return []
    return {"unet": ls("diffusion_models", (".gguf",)),
            "clip": ls("text_encoders", (".safetensors", ".gguf")),
            "vae": ls("vae", (".safetensors",))}


def safe_name(name):
    """Имя файла без сюрпризов: без путей, без .., не скрытое. Возвращает имя или None."""
    if not name or not isinstance(name, str):
        return None
    if "/" in name or "\\" in name or name.startswith(".") or ".." in name or "\0" in name:
        return None
    if name in (".", "..") or len(name) > 255:
        return None
    return name


def safe_path(base, name):
    """Абсолютный путь строго внутри base, иначе None."""
    name = safe_name(name)
    if name is None:
        return None
    base_real = os.path.realpath(base)
    path = os.path.realpath(os.path.join(base_real, name))
    if os.path.dirname(path) != base_real:
        return None
    return path


def sanitize_upload_name(name):
    """Имя загруженного файла: кириллицу транслитерируем, остальное — в подчёркивания."""
    # некоторые клиенты (aiohttp, curl) шлют имя в Content-Disposition percent-кодированным
    if "%" in (name or ""):
        name = urllib.parse.unquote(name)
    name = os.path.basename(name or "").strip()
    out = []
    for ch in name.lower():
        if ch in TRANSLIT:
            out.append(TRANSLIT[ch])
        elif ch.isalnum() and ch.isascii() or ch in "._-":
            out.append(ch)
        else:
            out.append("_")
    name = re.sub(r"_+", "_", "".join(out)).strip("._-")
    if not name:
        name = "image"
    stem, ext = os.path.splitext(name)
    return (stem or "image")[:80], ext.lower()


class Job:
    """Одна задача генерации."""

    def __init__(self, params: GenerateParams, mode: str):
        self.id = uuid.uuid4().hex[:12]
        self.params = params
        self.mode = mode
        self.seed = params.seed
        self.prompt = params.prompt
        self.state = "queued"      # queued | running | done | error | cancelled
        self.step = 0
        self.total = params.steps
        self.stage = None
        self.image = None
        self.error = None
        self.seconds = None
        self.created = time.time()
        self.started = None
        self.done = threading.Event()   # для синхронных запросов /api/txt2img и /api/img2img

    def brief(self):
        return {"id": self.id, "seed": self.seed, "prompt": self.prompt}

    def info(self):
        return {"id": self.id, "state": self.state, "seed": self.seed, "prompt": self.prompt,
                "step": self.step, "total": self.total, "stage": self.stage,
                "image": self.image, "error": self.error, "seconds": self.seconds}


class State:
    """Всё изменяемое состояние сервера в одном месте (меняется из двух потоков — под локом)."""

    def __init__(self, args):
        self.args = args
        self.engine = None
        self.loading = True
        self.ready = False
        self.stage = None           # этап загрузки моделей: unet | clip | vae
        self.fatal = None           # текст смертельной ошибки (движок не поднялся)
        self.available = scan_models(args.models_dir)
        self.jobs = OrderedDict()
        self.current = None
        self.queue = queue.Queue()
        self.lock = threading.RLock()
        self.sockets = set()
        self.loop = None
        self.stopping = threading.Event()

    # --- события в websocket ---------------------------------------------

    def emit(self, msg):
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(msg), loop)
        except RuntimeError:
            pass

    async def broadcast(self, msg):
        for ws in list(self.sockets):
            try:
                await ws.send_json(msg)
            except Exception:
                self.sockets.discard(ws)

    def emit_status(self):
        msg = self.status()
        msg["type"] = "status"
        self.emit(msg)

    # --- состояние --------------------------------------------------------

    def status(self):
        eng = self.engine
        with self.lock:
            pending = [j.brief() for j in self.jobs.values() if j.state == "queued"]
            cur = self.current
            current = None
            if cur is not None:
                current = {"id": cur.id, "seed": cur.seed, "prompt": cur.prompt, "step": cur.step,
                           "total": cur.total, "stage": cur.stage, "started": cur.started}
        samplers = list(getattr(eng, "SAMPLERS", [])) if eng else []
        schedulers = list(getattr(eng, "SCHEDULERS", [])) if eng else []
        return {
            "ready": bool(self.ready), "loading": bool(self.loading), "stage": self.stage, "mode": self.args.mode,
            "device": getattr(eng, "device", None) or ("mock" if self.args.mock else "?"),
            "mock": bool(self.args.mock), "version": VERSION,
            "models": dict(getattr(eng, "models", None) or {"unet": None, "clip": None, "vae": None}),
            "available": self.available,
            "samplers": samplers, "schedulers": schedulers,
            "queue": pending, "current": current,
            "error": self.fatal,
        }

    def add_job(self, job):
        with self.lock:
            self.jobs[job.id] = job
            while len(self.jobs) > MAX_JOBS:
                self.jobs.popitem(last=False)
        self.queue.put(job.id)

    def get_job(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)


# ---------------------------------------------------------------------------
# картинки в output/
# ---------------------------------------------------------------------------

def image_info(out_dir, filename):
    """Описание картинки для /api/images и события done: файл + метаданные из PNG."""
    path = os.path.join(out_dir, filename)
    try:
        stt = os.stat(path)
    except OSError:
        return None
    item = {"filename": filename, "mtime": stt.st_mtime, "size": stt.st_size,
            "width": None, "height": None, "seed": None, "prompt": None, "negative": None,
            "steps": None, "cfg": None, "sampler": None, "scheduler": None,
            "images": [], "mode": None, "seconds": None}
    try:
        with Image.open(path) as im:
            item["width"], item["height"] = im.size
    except Exception:
        pass
    meta = read_image_meta(path) or {}
    for key in ("seed", "prompt", "negative", "steps", "cfg", "sampler", "scheduler", "mode", "seconds"):
        if key in meta:
            item[key] = meta[key]
    if isinstance(meta.get("images"), list):
        item["images"] = meta["images"]
    if meta.get("width"):
        item["width"] = meta["width"]
    if meta.get("height"):
        item["height"] = meta["height"]
    return item


def list_images(out_dir, limit=300):
    try:
        names = os.listdir(out_dir)
    except OSError:
        return []
    files = []
    for f in names:
        if f.startswith(".") or f.startswith("_warmup") or not f.lower().endswith(IMAGE_EXT):
            continue
        path = os.path.join(out_dir, f)
        if not os.path.isfile(path):
            continue
        try:
            files.append((os.path.getmtime(path), f))
        except OSError:
            pass
    files.sort(reverse=True)
    items = []
    for _mtime, f in files[:limit]:
        it = image_info(out_dir, f)
        if it:
            items.append(it)
    return items


def preview_data_url(img):
    """Превью для websocket: JPEG ≤ 512 px по большей стороне, качество 70, base64."""
    try:
        im = img.convert("RGB")
        k = max(im.width, im.height)
        if k > PREVIEW_MAX:
            im = im.resize((max(1, im.width * PREVIEW_MAX // k), max(1, im.height * PREVIEW_MAX // k)), Image.BILINEAR)
        elif k < PREVIEW_MIN:
            # превью из латента крошечное (ширина/16): растягиваем, чтобы его было видно
            im = im.resize((max(1, im.width * PREVIEW_MIN // k), max(1, im.height * PREVIEW_MIN // k)), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# рабочий поток
# ---------------------------------------------------------------------------

def make_engine(args):
    """Создаёт движок: мок или настоящее ядро (импорт ленивый — он тянет torch)."""
    if args.mock:
        from engine.mock import MockEngine
        return MockEngine(args.models_dir, unet=args.unet, clip=args.clip, vae=args.vae,
                          cpu_vae=args.cpu_vae, disable_smart_memory=args.disable_smart_memory,
                          split_cross_attention=args.use_split_cross_attention)
    import engine as engine_pkg
    engine_pkg.bootstrap(cpu_vae=args.cpu_vae, disable_smart_memory=args.disable_smart_memory,
                         split_cross_attention=args.use_split_cross_attention)
    from engine.pipeline import Engine
    return Engine(args.models_dir, unet=args.unet, clip=args.clip, vae=args.vae,
                  cpu_vae=args.cpu_vae, disable_smart_memory=args.disable_smart_memory,
                  split_cross_attention=args.use_split_cross_attention)


def worker(st: State):
    args = st.args
    # 1) поднимаем движок и (если не просили иначе) греем модели
    try:
        st.engine = make_engine(args)
        log.info("engine: %s, models: %s", st.engine.device, st.engine.models)
        st.available = type(st.engine).list_models(args.models_dir) or st.available
        st.emit_status()
        if not args.no_warmup:
            def on_stage(name):
                st.stage = name
                log.info("loading: %s", name)
                st.emit_status()
            st.engine.load(on_stage=on_stage)
            st.stage = "warmup"
            st.emit_status()
            st.engine.warmup()
    except Exception as e:
        st.fatal = f"cannot start the engine: {e}"
        log.exception("engine failed to start")
        st.loading = False
        st.emit_status()
        st.stopping.set()
        loop = st.loop
        if loop is not None:
            loop.call_soon_threadsafe(lambda: None)
        return
    st.stage = None
    st.loading = False
    st.ready = True
    log.info("engine ready (%s)", st.engine.device)
    st.emit_status()

    # 2) обычная работа: тянем задачи из очереди
    while True:
        job_id = st.queue.get()
        if job_id is None:            # сигнал «выключаемся»
            break
        job = st.get_job(job_id)
        if job is None or job.state != "queued":
            continue                  # задачу успели отменить
        run_job(st, job)
    log.info("worker thread stopped")


def run_job(st: State, job: Job):
    args = st.args
    job.state = "running"
    job.started = time.time()
    st.current = job
    st.emit({"type": "started", "id": job.id, "seed": job.seed})
    st.emit_status()
    log.info("start %s: seed=%s %s", job.id, job.seed, (job.prompt or "")[:60])

    def on_stage(name):
        job.stage = name
        st.emit({"type": "stage", "id": job.id, "stage": name})

    def on_step(step, total, preview):
        job.step, job.total = step, total
        st.emit({"type": "progress", "id": job.id, "step": step, "total": total,
                 "preview": preview_data_url(preview) if preview is not None else None})

    t0 = time.time()
    try:
        img = st.engine.generate(job.params, on_stage=on_stage, on_step=on_step)
        seconds = round(time.time() - t0, 2)
        on_stage("save")
        meta = {
            "app": "uncensored_generator", "version": VERSION, "mode": job.mode,
            "prompt": job.params.prompt, "negative": job.params.negative, "seed": job.seed,
            "steps": job.params.steps, "cfg": job.params.cfg,
            "sampler": job.params.sampler, "scheduler": job.params.scheduler,
            "width": img.width, "height": img.height,
            "images": [os.path.basename(p) for p in job.params.images],
            "resolution": job.params.resolution,
            "models": dict(st.engine.models),
            "seconds": seconds,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        prefix = "qwen21_edit" if job.mode == "edit" else "qwen21"
        name = save_image(img, args.output_dir, prefix, meta)
        job.image = image_info(args.output_dir, name)
        job.seconds = seconds
        job.state = "done"
        log.info("done %s: %s in %.1f s", job.id, name, seconds)
        st.emit({"type": "done", "id": job.id, "seconds": seconds, "image": job.image})
    except Interrupted:
        job.state = "cancelled"
        job.seconds = round(time.time() - t0, 2)
        log.info("cancelled %s", job.id)
        st.emit({"type": "cancelled", "id": job.id})
    except Exception as e:
        job.state = "error"
        job.error = str(e) or e.__class__.__name__
        job.seconds = round(time.time() - t0, 2)
        log.exception("job %s failed", job.id)
        st.emit({"type": "error", "id": job.id, "message": job.error})
    finally:
        st.current = None
        job.stage = None
        job.done.set()
        st.emit_status()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def err(text, status=400):
    return web.json_response({"error": text}, status=status)


async def handle_index(request):
    st = request.app["state"]
    if st.args.mode == "api":       # морды нет — отправляем человека в документацию
        if "application/json" in (request.headers.get("Accept") or "").lower():
            return web.json_response(api_index(request))
        raise web.HTTPFound("/api/docs")
    if not os.path.isfile(INDEX):
        return web.Response(text="web/index.html is missing", status=500)
    return web.FileResponse(INDEX, headers={"Cache-Control": "no-cache"})


async def handle_status(request):
    return web.json_response(request.app["state"].status())


async def handle_upload(request):
    st = request.app["state"]
    args = st.args
    try:
        reader = await request.multipart()
    except Exception:
        return err("expected multipart/form-data with an 'image' field")
    field = None
    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "image":
            field = part
            break
    if field is None:
        return err("no 'image' field in the request")
    data = bytearray()
    while True:
        chunk = await field.read_chunk(256 * 1024)
        if not chunk:
            break
        data += chunk
        if len(data) > MAX_UPLOAD:
            return err("file is larger than 50 MB")
    if not data:
        return err("empty file")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "PNG").lower()
    except Exception:
        return err("not an image (or the format is unsupported)")

    stem, ext = sanitize_upload_name(field.filename or "image")
    if ext.lstrip(".") not in ("png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff"):
        ext = "." + ("jpg" if fmt == "jpeg" else fmt)
    os.makedirs(args.input_dir, exist_ok=True)
    name = stem + ext
    i = 0
    while os.path.exists(os.path.join(args.input_dir, name)):
        i += 1
        name = f"{stem}_{i}{ext}"
    path = safe_path(args.input_dir, name)
    if path is None:
        return err("bad file name")
    with open(path, "wb") as f:
        f.write(data)
    log.info("uploaded photo: input/%s (%.1f KB)", name, len(data) / 1024)
    return web.json_response({"name": name})


def parse_generate(data, st: State):
    """Проверка параметров /api/generate. Возвращает (params, mode, count) или поднимает ValueError."""
    args = st.args
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is empty — say what to draw")
    negative = (data.get("negative") or "").strip()

    def num(key, default, lo, hi, cast=int, text=None):
        v = data.get(key, default)
        if v is None or v == "":
            v = default
        try:
            v = cast(v)
        except (TypeError, ValueError):
            raise ValueError(text or f"{key}: a number is required, got {v!r}")
        if not (lo <= v <= hi):
            raise ValueError(text or f"{key}: must be between {lo} and {hi}, got {v}")
        return v

    width = num("width", 1024, 256, 2048, int, "width: 256 to 2048, multiple of 16")
    height = num("height", 1024, 256, 2048, int, "height: 256 to 2048, multiple of 16")
    if width % 16 or height % 16:
        raise ValueError("width and height must be multiples of 16")
    steps = num("steps", 25, 1, 150, int, "steps: 1 to 150")
    cfg = num("cfg", 1.0, 0.0, 30.0, float, "cfg: 0 to 30")
    count = num("count", 1, 1, 16, int, "count: 1 to 16")
    resolution = data.get("resolution", 1024)
    try:
        resolution = int(resolution if resolution not in (None, "") else 1024)
    except (TypeError, ValueError):
        raise ValueError("resolution: a number is required")
    if resolution != 0 and not (256 <= resolution <= 4096):
        raise ValueError("resolution: 0, or 256 to 4096")

    seed = data.get("seed", None)
    if seed in (None, ""):
        seed = random.randrange(2 ** 32)
    else:
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            raise ValueError("seed: an integer is required")
        if not (0 <= seed < 2 ** 32):
            raise ValueError("seed: 0 to 4294967295")

    sampler = data.get("sampler") or "euler"
    scheduler = data.get("scheduler") or "simple"
    eng = st.engine
    samplers = list(getattr(eng, "SAMPLERS", [])) if eng else []
    schedulers = list(getattr(eng, "SCHEDULERS", [])) if eng else []
    if samplers and sampler not in samplers:
        raise ValueError(f"unknown sampler: {sampler}")
    if schedulers and scheduler not in schedulers:
        raise ValueError(f"unknown scheduler: {scheduler}")

    images = data.get("images") or []
    if not isinstance(images, list):
        raise ValueError("images: expected a list of file names from input/")
    if len(images) > MAX_IMAGES:
        raise ValueError(f"at most {MAX_IMAGES} input photos")
    paths = []
    for name in images:
        path = safe_path(args.input_dir, name if isinstance(name, str) else "")
        if path is None or not os.path.isfile(path):
            raise ValueError(f"no such photo in input/: {name}")
        paths.append(path)

    size_from_photo = as_bool(data.get("size_from_photo"), True)
    params = GenerateParams(prompt=prompt, negative=negative, width=width, height=height,
                            steps=steps, cfg=cfg, seed=seed, sampler=sampler, scheduler=scheduler,
                            images=paths, resolution=resolution, size_from_photo=size_from_photo)
    return params, ("edit" if paths else "t2i"), count


async def handle_generate(request):
    st = request.app["state"]
    try:
        data = await request.json()
    except Exception:
        return err("expected JSON")
    try:
        params, mode, count = parse_generate(data, st)
    except ValueError as e:
        return err(str(e))
    jobs = []
    for i in range(count):
        p = GenerateParams(**{**params.__dict__, "seed": (params.seed + i) % (2 ** 32),
                              "images": list(params.images)})
        job = Job(p, mode)
        st.add_job(job)
        jobs.append({"id": job.id, "seed": job.seed})
        st.emit({"type": "queued", "id": job.id, "seed": job.seed, "prompt": job.prompt})
    log.info("queued %d job(s), mode %s", count, mode)
    st.emit_status()
    return web.json_response({"jobs": jobs})


async def handle_cancel(request):
    st = request.app["state"]
    try:
        data = await request.json()
    except Exception:
        data = {}
    job_id = (data or {}).get("id")
    cancelled = []
    with st.lock:
        for job in st.jobs.values():
            if job.state == "queued" and (job_id is None or job.id == job_id):
                job.state = "cancelled"
                job.done.set()
                cancelled.append(job.id)
        cur = st.current
    for jid in cancelled:
        st.emit({"type": "cancelled", "id": jid})
    if cur is not None and (job_id is None or cur.id == job_id) and cur.state == "running":
        cancelled.append(cur.id)
        if st.engine is not None:
            st.engine.interrupt()
    if cancelled:
        log.info("cancelled: %s", ", ".join(cancelled))
    st.emit_status()
    return web.json_response({"cancelled": cancelled})


async def handle_job(request):
    st = request.app["state"]
    job = st.get_job(request.match_info["id"])
    if job is None:
        return err("no such job", status=404)
    return web.json_response(job.info())


async def handle_images(request):
    st = request.app["state"]
    try:
        limit = int(request.rel_url.query.get("limit", "300"))
    except ValueError:
        limit = 300
    limit = max(1, min(2000, limit))
    items = await asyncio.to_thread(list_images, st.args.output_dir, limit)
    return web.json_response({"items": items})


async def handle_file(request):
    st = request.app["state"]
    kind = "output" if request.path.startswith("/output/") else "input"
    base = st.args.output_dir if kind == "output" else st.args.input_dir
    path = safe_path(base, request.match_info.get("filename", ""))
    if path is None:
        return err("bad file name")
    if not os.path.isfile(path):
        return err("file not found", status=404)
    return web.FileResponse(path, headers={"Cache-Control": "no-cache"})


async def handle_delete(request):
    st = request.app["state"]
    try:
        data = await request.json()
    except Exception:
        return err("expected JSON")
    kind = (data or {}).get("type", "output")
    if kind not in ("output", "input"):
        return err("type: must be 'output' or 'input'")
    base = st.args.output_dir if kind == "output" else st.args.input_dir
    path = safe_path(base, (data or {}).get("filename", ""))
    if path is None:
        return err("bad file name")
    if not os.path.isfile(path):
        return err("file not found", status=404)
    try:
        os.remove(path)
    except OSError as e:
        return err(f"cannot delete: {e}", status=500)
    log.info("deleted %s/%s", kind, os.path.basename(path))
    return web.json_response({"deleted": True})


async def handle_delete_all(request):
    st = request.app["state"]
    try:
        data = await request.json()
    except Exception:
        data = {}
    deleted = {"output": 0, "input": 0}
    for kind in ("output", "input"):
        if not (data or {}).get(kind):
            continue
        base = st.args.output_dir if kind == "output" else st.args.input_dir
        try:
            names = os.listdir(base)
        except OSError:
            continue
        for f in names:
            if not f.lower().endswith(IMAGE_EXT):
                continue
            path = safe_path(base, f)
            if path is None or not os.path.isfile(path):
                continue
            try:
                os.remove(path)
                deleted[kind] += 1
            except OSError as e:
                log.warning("cannot delete %s: %s", f, e)
    log.info("deleted all: %s", deleted)
    return web.json_response({"deleted": deleted})


async def handle_ws(request):
    st = request.app["state"]
    ws = web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    st.sockets.add(ws)
    try:
        msg = st.status()
        msg["type"] = "status"
        await ws.send_json(msg)
        async for _m in ws:       # что шлёт клиент — нам неинтересно
            pass
    except Exception:
        pass
    finally:
        st.sockets.discard(ws)
    return ws


# ---------------------------------------------------------------------------
# «внешний» API: один запрос → готовая картинка, плюс самодокументация
# ---------------------------------------------------------------------------

UI_MODE_ERROR = "external API is disabled in ui mode, start with --mode full or api"


def external_blocked(request):
    """В режиме ui внешние эндпоинты выключены — отдаём понятный 404."""
    if request.app["state"].args.mode == "ui":
        return web.json_response({"error": UI_MODE_ERROR}, status=404)
    return None


def store_upload(args, filename, data):
    """Сохраняет присланный файл в input/ (проверив, что это картинка), возвращает имя."""
    if not data:
        raise ValueError("empty file")
    if len(data) > MAX_UPLOAD:
        raise ValueError("file is larger than 50 MB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "PNG").lower()
    except Exception:
        raise ValueError("not an image (or the format is unsupported)")
    stem, ext = sanitize_upload_name(filename or "image")
    if ext.lstrip(".") not in ("png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff"):
        ext = "." + ("jpg" if fmt == "jpeg" else fmt)
    os.makedirs(args.input_dir, exist_ok=True)
    name = stem + ext
    i = 0
    while os.path.exists(os.path.join(args.input_dir, name)):
        i += 1
        name = f"{stem}_{i}{ext}"
    path = safe_path(args.input_dir, name)
    if path is None:
        raise ValueError("bad file name")
    with open(path, "wb") as f:
        f.write(data)
    log.info("uploaded photo: input/%s (%.1f KB)", name, len(data) / 1024)
    return name


async def read_payload(request, max_files=0):
    """Тело запроса в виде (поля, имена сохранённых фото): JSON, form-urlencoded или multipart."""
    ctype = (request.headers.get("Content-Type") or "").lower()
    if "multipart/form-data" in ctype:
        reader = await request.multipart()
        fields, names = {}, []
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.filename:
                if max_files <= 0 or part.name not in ("image", "images"):
                    await part.read()          # файл тут не нужен — просто дочитываем
                    continue
                if len(names) >= max_files:
                    raise ValueError(f"at most {max_files} input photos")
                data = bytearray()
                while True:
                    chunk = await part.read_chunk(256 * 1024)
                    if not chunk:
                        break
                    data += chunk
                    if len(data) > MAX_UPLOAD:
                        raise ValueError("file is larger than 50 MB")
                names.append(store_upload(request.app["state"].args, part.filename, bytes(data)))
            else:
                fields[part.name] = (await part.text()).strip()
        return fields, names
    if "application/json" in ctype:
        try:
            data = await request.json()
        except Exception:
            raise ValueError("expected JSON")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data, []
    post = await request.post()                # application/x-www-form-urlencoded
    return {k: v for k, v in post.items() if isinstance(v, str)}, []


def sync_response(request, st, job):
    """Ответ синхронного запроса: сам PNG, либо JSON, если попросили."""
    want_json = ("application/json" in (request.headers.get("Accept") or "").lower()
                 or request.rel_url.query.get("format") == "json")
    if job.state == "done" and job.image:
        info = dict(job.image)
        if want_json:
            body = {"id": job.id, "seed": job.seed, "filename": info.get("filename"),
                    "url": "/output/" + urllib.parse.quote(info.get("filename", "")),
                    "seconds": job.seconds}
            body.update(info)
            return web.json_response(body)
        path = safe_path(st.args.output_dir, info.get("filename", ""))
        if path is None or not os.path.isfile(path):
            return web.json_response({"error": "the result file is gone", "id": job.id}, status=500)
        return web.FileResponse(path, headers={
            "Content-Type": "image/png", "Cache-Control": "no-cache", "X-Job-Id": job.id,
            "X-Seed": str(job.seed), "X-Filename": info.get("filename", ""), "X-Seconds": str(job.seconds)})
    if job.state == "cancelled":
        return web.json_response({"error": "job cancelled", "id": job.id}, status=499)
    return web.json_response({"error": job.error or "generation failed", "id": job.id}, status=500)


async def run_sync_job(request, st, params, mode):
    """Ставит задачу в общую очередь и ждёт её конца (ответ не по таймеру: ждём сколько нужно)."""
    job = Job(params, mode)
    st.add_job(job)
    st.emit({"type": "queued", "id": job.id, "seed": job.seed, "prompt": job.prompt})
    st.emit_status()
    log.info("sync %s job %s queued (seed=%s)", mode, job.id, job.seed)
    await asyncio.to_thread(job.done.wait)
    return sync_response(request, st, job)


async def handle_txt2img(request):
    blocked = external_blocked(request)
    if blocked is not None:
        return blocked
    st = request.app["state"]
    try:
        fields, _ = await read_payload(request)
        data = dict(fields)
        data["images"] = []
        data["count"] = 1
        params, _mode, _count = parse_generate(data, st)
    except ValueError as e:
        return err(str(e))
    return await run_sync_job(request, st, params, "t2i")


async def handle_img2img(request):
    blocked = external_blocked(request)
    if blocked is not None:
        return blocked
    st = request.app["state"]
    try:
        fields, names = await read_payload(request, max_files=MAX_IMAGES)
        if not names:
            raise ValueError("no photos: send at least one file in the 'image' field")
        data = dict(fields)
        data["images"] = names
        data["count"] = 1
        if data.get("width") and data.get("height"):
            data["size_from_photo"] = False    # задан свой размер выхода
        else:
            data.pop("width", None)
            data.pop("height", None)
            data["size_from_photo"] = True     # размер как у первого фото
        params, _mode, _count = parse_generate(data, st)
    except ValueError as e:
        return err(str(e))
    return await run_sync_job(request, st, params, "edit")


async def handle_job_image(request):
    blocked = external_blocked(request)
    if blocked is not None:
        return blocked
    st = request.app["state"]
    job = st.get_job(request.match_info["id"])
    if job is None:
        return err("no such job", status=404)
    if job.state != "done" or not job.image:
        return web.json_response({"error": f"job is {job.state}, no image yet", "state": job.state}, status=404)
    path = safe_path(st.args.output_dir, job.image.get("filename", ""))
    if path is None or not os.path.isfile(path):
        return err("file not found", status=404)
    return web.FileResponse(path, headers={"Content-Type": "image/png", "Cache-Control": "no-cache"})


def endpoints(base):
    """Список эндпоинтов с примерами — один источник для /api и /api/docs."""
    return [
        {"method": "POST", "path": "/api/txt2img", "external": True,
         "description": "Text to image, synchronous: waits for the picture and returns the PNG "
                        "(JSON body, form fields or multipart; add ?format=json for JSON).",
         "example": f"curl -s -X POST {base}/api/txt2img -H 'Content-Type: application/json' "
                    f"-d '{{\"prompt\":\"a red fox\"}}' -o fox.png"},
        {"method": "POST", "path": "/api/img2img", "external": True,
         "description": "Photo editing, synchronous: multipart with one or more 'image' files (up to 16) "
                        "plus the same text fields. Output size follows the first photo unless width/height are given.",
         "example": f"curl -s -F image=@photo.jpg -F prompt='make it night' {base}/api/img2img -o out.png"},
        {"method": "GET", "path": "/api/status",
         "description": "Engine state, models, samplers, queue and current job.",
         "example": f"curl -s {base}/api/status"},
        {"method": "POST", "path": "/api/generate",
         "description": "Asynchronous generation: queues count jobs and answers with their ids and seeds.",
         "example": f"curl -s -X POST {base}/api/generate -H 'Content-Type: application/json' "
                    f"-d '{{\"prompt\":\"a red fox\",\"count\":2}}'"},
        {"method": "GET", "path": "/api/job/{id}",
         "description": "Job state: queued | running | done | error | cancelled, progress and result metadata.",
         "example": f"curl -s {base}/api/job/JOB_ID"},
        {"method": "GET", "path": "/api/job/{id}/image", "external": True,
         "description": "The PNG of a finished job (404 while it is not done).",
         "example": f"curl -s {base}/api/job/JOB_ID/image -o out.png"},
        {"method": "POST", "path": "/api/cancel",
         "description": "Cancel one job by id, or every queued and running job with an empty body.",
         "example": f"curl -s -X POST {base}/api/cancel -H 'Content-Type: application/json' -d '{{}}'"},
        {"method": "POST", "path": "/api/upload",
         "description": "Upload a photo into input/ (multipart field 'image'), returns the stored name.",
         "example": f"curl -s -F image=@photo.jpg {base}/api/upload"},
        {"method": "GET", "path": "/api/images",
         "description": "Everything in output/, newest first, with the metadata stored in each PNG.",
         "example": f"curl -s '{base}/api/images?limit=20'"},
        {"method": "GET", "path": "/output/{filename}",
         "description": "A generated image. /input/{filename} serves uploaded photos the same way.",
         "example": f"curl -s {base}/output/qwen21_00001.png -o out.png"},
        {"method": "POST", "path": "/api/delete",
         "description": "Delete one file: {\"type\": \"output\"|\"input\", \"filename\": \"...\"}.",
         "example": f"curl -s -X POST {base}/api/delete -H 'Content-Type: application/json' "
                    f"-d '{{\"type\":\"output\",\"filename\":\"qwen21_00001.png\"}}'"},
        {"method": "POST", "path": "/api/delete_all",
         "description": "Delete every image: {\"output\": true, \"input\": true}.",
         "example": f"curl -s -X POST {base}/api/delete_all -H 'Content-Type: application/json' "
                    f"-d '{{\"output\":true,\"input\":true}}'"},
        {"method": "GET", "path": "/ws",
         "description": "Websocket with live events: status, queued, started, stage, progress (with a JPEG preview), "
                        "done, error, cancelled.",
         "example": "new WebSocket('ws://127.0.0.1:8188/ws')"},
        {"method": "GET", "path": "/api/docs", "external": True,
         "description": "This page. GET /api returns the same list as JSON.",
         "example": f"open {base}/api/docs"},
    ]


def api_index(request):
    st = request.app["state"]
    base = f"{request.scheme}://{request.host}"
    return {"name": "Uncensored Generator", "version": VERSION, "mode": st.args.mode,
            "mock": bool(st.args.mock), "docs": "/api/docs",
            "modes": {"full": "page and API", "api": "API only, / redirects to /api/docs",
                      "ui": "page only, external API endpoints answer 404"},
            "endpoints": endpoints(base)}


async def handle_api_index(request):
    blocked = external_blocked(request)
    if blocked is not None:
        return blocked
    return web.json_response(api_index(request))


DOCS_CSS = """
:root{--bg:#0f1115;--panel:#171a21;--panel2:#1e222b;--border:#2a2f3a;--text:#e6e8ee;--muted:#8b93a7;--accent:#7c9cff}
*{box-sizing:border-box}
body{margin:0;padding:28px 20px 60px;background:var(--bg);color:var(--text);
     font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:900px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}
.sub{color:var(--muted);font-size:13px;margin-bottom:22px}
.ep{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px;margin-bottom:12px}
.m{display:inline-block;min-width:52px;padding:2px 8px;border-radius:6px;background:var(--panel2);
   color:var(--accent);font:12px ui-monospace,Menlo,monospace;margin-right:8px}
.p{font:14px ui-monospace,Menlo,monospace}
.d{color:var(--muted);font-size:13px;margin:8px 0 10px}
pre{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px 12px;margin:0;
    overflow-x:auto;font:12.5px ui-monospace,Menlo,monospace;color:#cfd6e6}
a{color:var(--accent)}
.note{color:var(--muted);font-size:13px;margin:18px 0 22px;line-height:1.7}
"""


async def handle_docs(request):
    blocked = external_blocked(request)
    if blocked is not None:
        return blocked
    st = request.app["state"]
    base = f"{request.scheme}://{request.host}"
    rows = []
    for e in endpoints(base):
        rows.append(
            '<div class="ep"><span class="m">{m}</span><span class="p">{p}</span>'
            '<div class="d">{d}</div><pre>{x}</pre></div>'.format(
                m=e["method"], p=html_escape(e["path"]), d=html_escape(e["description"]), x=html_escape(e["example"])))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Uncensored Generator · API</title><style>{DOCS_CSS}</style></head>
<body><div class="wrap">
<h1>Uncensored Generator · HTTP API</h1>
<div class="sub">core {VERSION} · mode <b>{st.args.mode}</b>{' · mock engine' if st.args.mock else ''} ·
 <a href="/">web page</a> · <a href="/api">this list as JSON</a></div>
<div class="note">
One worker thread, one queue: every request — page, CLI or curl — goes through the same queue, so jobs wait for each other.<br>
Synchronous calls (<code>/api/txt2img</code>, <code>/api/img2img</code>) hold the connection until the image is ready and
return <code>image/png</code> with the headers <code>X-Job-Id</code>, <code>X-Seed</code>, <code>X-Filename</code>,
<code>X-Seconds</code>; ask for JSON with <code>?format=json</code> or <code>Accept: application/json</code>.<br>
Server modes: <b>full</b> — page and API, <b>api</b> — API only (<code>/</code> redirects here), <b>ui</b> — page only
(the external endpoints answer 404). Pass <code>--mode</code> to choose, and <code>--host 0.0.0.0</code> to reach the
server from other devices on your network.
</div>
{''.join(rows)}
</div></body></html>"""
    return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-cache"})


def html_escape(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def as_bool(v, default=True):
    """Строковые «да/нет» из форм: false/0/no/off — ложь, остальное — истина."""
    if v is None or v == "":
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() not in ("0", "false", "no", "off")


def make_app(st: State):
    app = web.Application(client_max_size=MAX_UPLOAD + 1024 * 1024)
    app["state"] = st
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/status", handle_status)
    app.router.add_post("/api/upload", handle_upload)
    app.router.add_post("/api/generate", handle_generate)
    app.router.add_post("/api/cancel", handle_cancel)
    app.router.add_get("/api/job/{id}", handle_job)
    app.router.add_get("/api/job/{id}/image", handle_job_image)
    app.router.add_post("/api/txt2img", handle_txt2img)
    app.router.add_post("/api/img2img", handle_img2img)
    app.router.add_get("/api", handle_api_index)
    app.router.add_get("/api/docs", handle_docs)
    app.router.add_get("/api/images", handle_images)
    app.router.add_post("/api/delete", handle_delete)
    app.router.add_post("/api/delete_all", handle_delete_all)
    app.router.add_get("/output/{filename}", handle_file)
    app.router.add_get("/input/{filename}", handle_file)
    app.router.add_get("/ws", handle_ws)
    return app


# ---------------------------------------------------------------------------
# запуск
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Uncensored Generator server (Qwen-Image 2.1)")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8188")))
    p.add_argument("--models-dir", default=os.path.join(HERE, "models"))
    p.add_argument("--input-dir", default=os.path.join(HERE, "input"))
    p.add_argument("--output-dir", default=os.path.join(HERE, "output"))
    p.add_argument("--no-warmup", action="store_true", help="do not warm up models at startup (they load on the first job)")
    p.add_argument("--mock", action="store_true", help="mock engine: no models, for UI development")
    p.add_argument("--mode", choices=("full", "api", "ui"), default=os.environ.get("MODE", "full"),
                   help="full: page + API (default); api: API only, / redirects to /api/docs; ui: page only, external API off")
    p.add_argument("--cpu-vae", action="store_true", help="run the VAE on CPU (slower, but survives low memory)")
    p.add_argument("--disable-smart-memory", action="store_true", help="do not keep models in memory between jobs")
    p.add_argument("--use-split-cross-attention", action="store_true", help="split cross attention (uses less memory)")
    p.add_argument("--unet", default=None, help="model file name in models/diffusion_models")
    p.add_argument("--clip", default=None, help="text encoder file name in models/text_encoders")
    p.add_argument("--vae", default=None, help="VAE file name in models/vae")
    args = p.parse_args(argv)
    for key in ("models_dir", "input_dir", "output_dir"):
        setattr(args, key, os.path.abspath(os.path.expanduser(getattr(args, key))))
    return args


async def run(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    if not args.mock and not os.path.isfile(os.path.join(HERE, "engine", "pipeline.py")):
        sys.exit("engine/pipeline.py is missing — the core is not in place yet.\n"
                 "Run with --mock (dummy engine, for UI development) or install the core first.")
    os.makedirs(args.input_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    st = State(args)
    st.loop = asyncio.get_running_loop()
    app = make_app(st)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    log.info("listening on http://%s:%d%s  (mode: %s)", shown_host, args.port,
             "  (mock engine)" if args.mock else "", args.mode)
    if args.host in ("0.0.0.0", "::"):
        log.info("bound to %s — reachable from other devices on this network", args.host)
    if args.mode != "ui":
        log.info("API docs: http://%s:%d/api/docs", shown_host, args.port)
    log.info("folders: input=%s output=%s", args.input_dir, args.output_dir)

    thread = threading.Thread(target=worker, args=(st,), name="worker", daemon=True)
    thread.start()

    stop = asyncio.Event()

    def ask_stop(sig):
        log.info("got signal %s, shutting down", sig)
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            st.loop.add_signal_handler(sig, ask_stop, sig.name)
        except NotImplementedError:
            pass

    # если движок не поднялся — рабочий поток просит всех выключиться
    async def watch_fatal():
        while not stop.is_set():
            if st.stopping.is_set():
                stop.set()
                return
            await asyncio.sleep(0.2)

    watcher = asyncio.create_task(watch_fatal())
    await stop.wait()
    watcher.cancel()

    # аккуратно гасим: прерываем текущую задачу, будим поток, закрываем сокеты
    if st.engine is not None:
        try:
            st.engine.interrupt()
        except Exception:
            pass
    st.queue.put(None)
    with st.lock:                       # будим синхронные запросы, которые ждут своей очереди
        for job in st.jobs.values():
            if job.state in ("queued", "running"):
                job.state = "cancelled"
                job.done.set()
    for ws in list(st.sockets):
        try:
            await ws.close(code=1001, message=b"shutdown")
        except Exception:
            pass
    await runner.cleanup()
    thread.join(timeout=5)
    if st.fatal:
        log.error("%s", st.fatal)
        return 1
    log.info("bye")
    return 0


def main():
    args = parse_args()
    try:
        code = asyncio.run(run(args))
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)


if __name__ == "__main__":
    main()
