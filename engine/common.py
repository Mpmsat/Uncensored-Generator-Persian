"""
Общие типы движка: параметры генерации, исключение прерывания и работа с PNG-метаданными.

Модуль намеренно лёгкий — тянет только stdlib и PIL, без torch и comfy. Его импортируют
и ядро (engine.pipeline), и заглушка (engine.mock), и сервер, поэтому Interrupted здесь
один на всех: сервер ловит ровно тот класс, который поднимает ядро.
"""
import json
import os
import re
import threading
from dataclasses import dataclass, field

from PIL import Image
from PIL.PngImagePlugin import PngInfo

# Имя tEXt-чанка, в котором лежат наши метаданные (JSON).
META_KEY = "generator"

# Один замок на процесс: не даём двум потокам занять один и тот же номер файла.
_save_lock = threading.Lock()


class Interrupted(Exception):
    """Генерация прервана вызовом Engine.interrupt()."""


@dataclass
class GenerateParams:
    """Параметры одной генерации. Значения по умолчанию совпадают со спецификацией."""

    prompt: str
    negative: str = ""
    width: int = 1024               # при images и size_from_photo=True игнорируется
    height: int = 1024
    steps: int = 25
    cfg: float = 1.0
    seed: int = 0
    sampler: str = "euler"
    scheduler: str = "simple"
    denoise: float = 1.0
    images: list = field(default_factory=list)   # АБСОЛЮТНЫЕ пути к референсам; непустой список = режим edit
    resolution: int = 1024          # референсы ужимаются до ~resolution² с шагом 32; 0 = свой размер, округлённый до 32
    size_from_photo: bool = True    # edit: латент размером первого референса (после ужатия)


def save_image(img: Image.Image, out_dir: str, prefix: str, meta: dict) -> str:
    """
    Сохранить картинку как {prefix}_{NNNNN}.png с автоинкрементом, не перезаписывая существующие.

    Метаданные кладутся в tEXt-чанк "generator" как JSON (с кириллицей, без \\u-эскейпов).
    Возвращает basename сохранённого файла.
    """
    os.makedirs(out_dir, exist_ok=True)

    info = PngInfo()
    if meta is not None:
        info.add_text(META_KEY, json.dumps(meta, ensure_ascii=False))

    pattern = re.compile(r"^" + re.escape(prefix) + r"_(\d+)\.png$", re.IGNORECASE)
    with _save_lock:
        counter = 0
        try:
            for name in os.listdir(out_dir):
                m = pattern.match(name)
                if m:
                    counter = max(counter, int(m.group(1)))
        except OSError:
            counter = 0

        # на всякий случай (гонка с другим процессом) — ищем первое свободное имя
        while True:
            counter += 1
            name = "{}_{:05d}.png".format(prefix, counter)
            path = os.path.join(out_dir, name)
            if not os.path.exists(path):
                break

        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGB")
        img.save(path, pnginfo=info, compress_level=4)

    return name


def read_image_meta(path: str) -> dict | None:
    """Прочитать наши метаданные из PNG (чанк "generator"). Нет чанка или битый JSON — None."""
    try:
        with Image.open(path) as img:
            raw = (getattr(img, "text", None) or {}).get(META_KEY)
            if raw is None:
                raw = (img.info or {}).get(META_KEY)
    except Exception:
        return None
    if not raw:
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
    try:
        meta = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return meta if isinstance(meta, dict) else None
