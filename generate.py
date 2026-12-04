#!/usr/bin/env python3
"""
Uncensored Generator — command line client. Generate and edit images through the running
server (./start.command), no browser needed.

Text to image:
  ./generate.py "a red fox in a foggy forest at dawn"
  ./generate.py "рыжая лиса в туманном лесу на рассвете"
  ./generate.py "cyberpunk street at night" --size 1344x768 --steps 30 --seed 42
  ./generate.py "portrait, studio light" -n "blurry, text" --cfg 3 --count 4

Photo input (editing / reference):
  ./generate.py "replace the background with a beach, keep the person" --image photo.jpg
  ./generate.py "make it anime style" --image a.jpg --image b.jpg      # up to 16 references
  ./generate.py "..." --image photo.jpg --size 1344x768                # custom output size

Standard library only — runs with any python3.
Server address: SERVER_URL environment variable (default http://127.0.0.1:8188).
"""
import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "output")
SERVER = (os.environ.get("SERVER_URL") or os.environ.get("COMFY_URL") or "http://127.0.0.1:8188").rstrip("/")


def api(path, data=None, timeout=60):
    """GET (data=None) или POST JSON; ошибку сервера показываем внятным текстом."""
    req = urllib.request.Request(SERVER + path)
    if data is not None:
        req.data = json.dumps(data, ensure_ascii=False).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
        return json.loads(body) if body else None
    except urllib.error.HTTPError as e:
        sys.exit(f"server refused the request ({e.code}): {_http_error(e)}")
    except urllib.error.URLError as e:
        sys.exit(f"No answer from the server at {SERVER} ({e.reason}). Start it first: ./start.command")


def _http_error(e):
    raw = e.read()
    try:
        return json.loads(raw).get("error") or raw.decode("utf-8", "replace")
    except Exception:
        return raw.decode("utf-8", "replace")


def upload_image(path):
    """Кладёт файл в input/ сервера, возвращает имя, под которым сервер его видит."""
    with open(path, "rb") as f:
        data = f.read()
    boundary = "----qwen" + uuid.uuid4().hex
    fname = os.path.basename(path)
    ctype = mimetypes.guess_type(fname)[0] or "application/octet-stream"
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{fname}\"\r\n"
        f"Content-Type: {ctype}\r\n\r\n".encode("utf-8"),
        data, b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(SERVER + "/api/upload", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())["name"]
    except urllib.error.HTTPError as e:
        sys.exit(f"cannot upload {path}: {_http_error(e)}")
    except urllib.error.URLError as e:
        sys.exit(f"No answer from the server at {SERVER} ({e.reason}). Start it first: ./start.command")


def check_models_ready():
    """Модели качаются aria2 по кускам: пока рядом лежит *.aria2, файл неполный."""
    import glob
    partial = sorted(glob.glob(os.path.join(HERE, "models", "*", "*.aria2")))
    if not partial:
        return
    lines = []
    for ctrl in partial:
        f = ctrl[:-6]
        have = os.path.getsize(f) if os.path.exists(f) else 0
        lines.append(f"   • {os.path.relpath(f, HERE)}  ({have/2**30:.1f} GB on disk, file not assembled yet)")
    sys.exit("Models are still downloading, cannot generate yet:\n" + "\n".join(lines) +
             "\nWatch the progress in the «download models» terminal tab, or run ./download_models.sh "
             "(it resumes the download and verifies checksums).")


def parse_size(s):
    try:
        w, h = s.lower().replace("*", "x").split("x")
        w, h = int(w), int(h)
    except ValueError:
        sys.exit(f"--size must look like 1024x1024, got: {s}")
    if w % 16 or h % 16:
        sys.exit("width and height must be multiples of 16")
    return w, h


def download(filename, dst):
    """Копия картинки из output/ сервера в свою папку (если она другая)."""
    url = SERVER + "/output/" + urllib.parse.quote(filename)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    with open(dst, "wb") as f:
        f.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", help="what to draw; with --image, what to do with the photo (any language)")
    p.add_argument("-i", "--image", action="append", default=[], metavar="FILE",
                   help="input photo (repeatable, up to 16). Turns on editing mode")
    p.add_argument("-n", "--negative", default="", help="what should NOT appear (only works with --cfg > 1)")
    p.add_argument("--size", default=None,
                   help="WIDTHxHEIGHT, multiple of 16 (e.g. 1344x768). Without --image defaults to 1024x1024; "
                        "with --image, the size of the first photo")
    p.add_argument("--resolution", type=int, default=1024, help="shrink input photos to about this many pixels (--image mode)")
    p.add_argument("--steps", type=int, default=25, help="sampling steps: 20-25 fast, 40-50 best quality")
    p.add_argument("--cfg", type=float, default=1.0, help="CFG: 1.0 by default; raise to 2.5-4 when using --negative")
    p.add_argument("--seed", type=int, default=None, help="seed; random when omitted")
    p.add_argument("--count", type=int, default=1, help="how many variants to make (seeds run consecutively)")
    p.add_argument("--sampler", default="euler")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--out", default=DEFAULT_OUT, help="where to save copies (the server already writes to output/)")
    args = p.parse_args()

    edit = len(args.image) > 0
    if len(args.image) > 16:
        sys.exit("at most 16 input photos")
    for path in args.image:
        if not os.path.isfile(path):
            sys.exit(f"no such file: {path}")
    check_models_ready()

    status = api("/api/status", timeout=15)
    if status.get("loading"):
        print("The server is still loading models — the job will wait in the queue.", flush=True)
    if status.get("mock"):
        print("Note: the server runs with --mock, the images will be fake.", flush=True)

    names = []
    for i, path in enumerate(args.image, start=1):
        name = upload_image(path)
        names.append(name)
        print(f"   photo {i}: {path} -> input/{name}")

    size_from_photo = edit and not args.size
    w, h = parse_size(args.size) if args.size else (1024, 1024)
    body = {
        "prompt": args.prompt, "negative": args.negative,
        "width": w, "height": h, "size_from_photo": size_from_photo,
        "steps": args.steps, "cfg": args.cfg, "seed": args.seed, "count": args.count,
        "sampler": args.sampler, "scheduler": args.scheduler,
        "images": names, "resolution": args.resolution,
    }
    jobs = api("/api/generate", body).get("jobs", [])
    if not jobs:
        sys.exit("the server did not accept the job")

    out_dir = os.path.abspath(os.path.expanduser(args.out))
    copy_needed = out_dir != os.path.abspath(DEFAULT_OUT)
    if copy_needed:
        os.makedirs(out_dir, exist_ok=True)
    size_txt = "same as the first photo" if size_from_photo else f"{w}x{h}"

    for n, job in enumerate(jobs, start=1):
        print(f"[{n}/{len(jobs)}] {'edit' if edit else 't2i'} seed={job['seed']} {size_txt} "
              f"steps={args.steps} cfg={args.cfg} -> waiting…", flush=True)
        t0 = time.time()
        while True:
            info = api(f"/api/job/{job['id']}", timeout=30)
            st = info.get("state")
            if st in ("done", "error", "cancelled"):
                break
            if st == "running" and info.get("step"):
                line = f"   step {info['step']} of {info['total']}"
            else:
                line = f"   {'queued' if st == 'queued' else st}… {int(time.time()-t0)}s"
            print(line.ljust(60), end="\r", flush=True)
            time.sleep(1.5)
        print(" " * 62, end="\r")
        if st == "error":
            text = info.get("error") or "unknown error"
            low = text.lower()
            hint = ""
            if "incomplete metadata" in low or "not fully covered" in low:
                hint = "\nThe model file looks incomplete or broken: run ./download_models.sh, it resumes and verifies SHA256."
            elif "out of memory" in low:
                hint = "\nOut of memory: close other apps, use a smaller --size, or restart ./start.command --disable-smart-memory."
            sys.exit("generation failed: " + text[:600] + hint + "\nDetails: logs/server.log")
        if st == "cancelled":
            print("   job cancelled")
            continue
        img = info.get("image") or {}
        filename = img.get("filename")
        secs = info.get("seconds") or (time.time() - t0)
        print(f"   ok {os.path.join(DEFAULT_OUT, filename)}  ({int(secs)}s, {img.get('width')}x{img.get('height')})")
        if copy_needed and filename:
            dst = os.path.join(out_dir, filename)
            try:
                download(filename, dst)
                print(f"   ok copy: {dst}")
            except Exception as e:
                print(f"   could not copy to {dst}: {e}")


if __name__ == "__main__":
    main()
