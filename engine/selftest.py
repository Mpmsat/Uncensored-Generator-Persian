"""
Самопроверка ядра: python -m engine.selftest [--steps 4] [--size 512] [--out-dir DIR]

Прогоняет весь путь целиком — загрузка моделей, прогрев, t2i, edit по синтетическому фото,
прерывание и восстановление после него, сохранение PNG с метаданными и чтение их обратно.
Печатает тайминги каждого этапа и mean/std по каналам, чтобы сразу было видно мусор на выходе
(чёрный кадр, константа, NaN).

Ничего не пишет в output/ проекта: результаты кладутся во временную папку (--out-dir).
"""
import argparse
import logging
import os
import sys
import tempfile
import threading
import time

from PIL import Image, ImageDraw

from . import bootstrap
from .common import GenerateParams, Interrupted, read_image_meta, save_image

_timings = []


class _Step:
    """Замер этапа с печатью времени."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        print("→ {}...".format(self.name), flush=True)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        dt = time.perf_counter() - self.t0
        _timings.append((self.name, dt))
        mark = "ок" if exc_type is None else "ОШИБКА"
        print("  {} за {:.2f} с [{}]".format(self.name, dt, mark), flush=True)
        return False


def make_test_photo(path: str, width: int = 640, height: int = 480) -> str:
    """Синтетическое фото для edit-теста: градиент плюс пара цветных фигур."""
    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            px[x, y] = (int(255 * x / (width - 1)), int(255 * y / (height - 1)), 90)
    d = ImageDraw.Draw(img)
    d.ellipse([width * 0.12, height * 0.20, width * 0.45, height * 0.72], fill=(230, 40, 40))
    d.rectangle([width * 0.55, height * 0.30, width * 0.88, height * 0.66], fill=(30, 60, 220))
    d.line([0, height - 1, width - 1, 0], fill=(255, 255, 255), width=5)
    img.save(path)
    return path


def describe(img: Image.Image, label: str) -> bool:
    """Печатает mean/std по каналам и говорит, похоже ли это на картинку, а не на брак."""
    import numpy as np

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    means = arr.mean(axis=(0, 1))
    stds = arr.std(axis=(0, 1))
    has_nan = bool(np.isnan(arr).any())
    print("  {}: {}x{}, mean RGB = [{:.1f}, {:.1f}, {:.1f}], std RGB = [{:.1f}, {:.1f}, {:.1f}], NaN: {}".format(
        label, img.width, img.height, means[0], means[1], means[2], stds[0], stds[1], stds[2], has_nan), flush=True)

    problems = []
    if has_nan:
        problems.append("есть NaN")
    if float(stds.max()) < 1.0:
        problems.append("картинка почти константа (std < 1)")
    if float(means.max()) < 2.0:
        problems.append("картинка почти чёрная")
    if float(means.min()) > 253.0:
        problems.append("картинка почти белая")
    if problems:
        print("  !! {}: {}".format(label, "; ".join(problems)), flush=True)
        return False
    return True


def _progress(prefix):
    last = [0.0]

    def on_step(step, total, preview):
        now = time.perf_counter()
        size = "{}x{}".format(preview.width, preview.height) if preview is not None else "нет"
        print("    {} шаг {}/{} (+{:.1f} с, превью {})".format(
            prefix, step, total, 0.0 if last[0] == 0 else now - last[0], size), flush=True)
        last[0] = now

    return on_step


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Самопроверка ядра генерации")
    parser.add_argument("--steps", type=int, default=4, help="шагов семплера в тестах (по умолчанию 4)")
    parser.add_argument("--size", type=int, default=512, help="сторона картинки для t2i (по умолчанию 512)")
    parser.add_argument("--models-dir", default="models", help="папка с моделями")
    parser.add_argument("--out-dir", default=None, help="куда класть результаты (по умолчанию временная папка)")
    parser.add_argument("--skip-interrupt", action="store_true", help="не проверять прерывание")
    args = parser.parse_args(argv)

    out_dir = args.out_dir or tempfile.mkdtemp(prefix="engine_selftest_")
    os.makedirs(out_dir, exist_ok=True)
    print("Результаты: {}".format(out_dir), flush=True)

    ok = True
    t_all = time.perf_counter()

    with _Step("bootstrap"):
        bootstrap()
    from .pipeline import Engine, core_version

    with _Step("создание Engine"):
        engine = Engine(models_dir=args.models_dir)
    print("  версия ядра: {}, устройство: {}".format(core_version(), engine.device), flush=True)
    print("  модели: {}".format(engine.models), flush=True)
    print("  доступно: {}".format(Engine.list_models(args.models_dir)), flush=True)
    print("  семплеров: {}, шедулеров: {}".format(len(Engine.SAMPLERS), len(Engine.SCHEDULERS)), flush=True)

    with _Step("load (загрузка моделей)"):
        engine.load(on_stage=lambda name: print("    этап: {}".format(name), flush=True))

    with _Step("warmup (512x512, 1 шаг)"):
        engine.warmup()

    # --- t2i --------------------------------------------------------------------------------
    t2i_params = GenerateParams(
        prompt="a cinematic photo of a red fox sitting on a mossy rock in a misty forest at dawn",
        negative="", width=args.size, height=args.size, steps=args.steps, cfg=1.0, seed=12345)
    with _Step("t2i {}x{}, {} шага".format(args.size, args.size, args.steps)):
        t0 = time.perf_counter()
        img_t2i = engine.generate(t2i_params,
                                  on_stage=lambda name: print("    этап: {}".format(name), flush=True),
                                  on_step=_progress("t2i"))
        t2i_seconds = time.perf_counter() - t0
    ok &= describe(img_t2i, "t2i")

    meta = {"app": "uncensored_generator", "version": core_version(), "mode": "t2i",
            "prompt": t2i_params.prompt, "negative": "", "seed": t2i_params.seed,
            "steps": t2i_params.steps, "cfg": t2i_params.cfg, "sampler": t2i_params.sampler,
            "scheduler": t2i_params.scheduler, "width": img_t2i.width, "height": img_t2i.height,
            "images": [], "resolution": t2i_params.resolution, "models": engine.models,
            "seconds": round(t2i_seconds, 2), "created": "2026-09-23T00:00:00", "тест": "кириллица"}
    name_t2i = save_image(img_t2i, out_dir, "qwen21", meta)
    back = read_image_meta(os.path.join(out_dir, name_t2i))
    print("  сохранено: {}; метаданные читаются: {}".format(name_t2i, back == meta), flush=True)
    if back != meta:
        print("  !! метаданные не совпали: {}".format(back), flush=True)
        ok = False

    # проверим автоинкремент: второй файл не должен затирать первый
    name_again = save_image(img_t2i, out_dir, "qwen21", meta)
    if name_again == name_t2i or not os.path.exists(os.path.join(out_dir, name_t2i)):
        print("  !! автоинкремент имён сломан: {} → {}".format(name_t2i, name_again), flush=True)
        ok = False
    else:
        print("  автоинкремент: {} → {}".format(name_t2i, name_again), flush=True)

    # --- edit -------------------------------------------------------------------------------
    photo = make_test_photo(os.path.join(out_dir, "selftest_input.png"))
    print("  тестовое фото: {}".format(photo), flush=True)
    edit_params = GenerateParams(
        prompt="make it a watercolor painting", negative="",
        steps=args.steps, cfg=1.0, seed=777,
        images=[photo], resolution=args.size, size_from_photo=True)
    with _Step("edit по фото 640x480, {} шага".format(args.steps)):
        t0 = time.perf_counter()
        img_edit = engine.generate(edit_params,
                                   on_stage=lambda name: print("    этап: {}".format(name), flush=True),
                                   on_step=_progress("edit"))
        edit_seconds = time.perf_counter() - t0
    ok &= describe(img_edit, "edit")

    src = Image.open(photo)
    if (img_edit.width, img_edit.height) == (src.width, src.height):
        print("  размер совпал с исходным фото — size_from_photo сработал как ожидалось", flush=True)
    else:
        print("  размер edit: {}x{} (исходник {}x{}, ужат до кратного 32 при resolution={})".format(
            img_edit.width, img_edit.height, src.width, src.height, edit_params.resolution), flush=True)

    meta_edit = dict(meta, mode="edit", prompt=edit_params.prompt, seed=edit_params.seed,
                     width=img_edit.width, height=img_edit.height, images=[os.path.basename(photo)],
                     resolution=edit_params.resolution, seconds=round(edit_seconds, 2))
    name_edit = save_image(img_edit, out_dir, "qwen21_edit", meta_edit)
    print("  сохранено: {}; метаданные читаются: {}".format(
        name_edit, read_image_meta(os.path.join(out_dir, name_edit)) == meta_edit), flush=True)

    # картинка без наших метаданных должна давать None
    plain = os.path.join(out_dir, "plain.png")
    Image.new("RGB", (8, 8), (1, 2, 3)).save(plain)
    if read_image_meta(plain) is not None:
        print("  !! read_image_meta вернул метаданные там, где их нет", flush=True)
        ok = False

    # --- прерывание -------------------------------------------------------------------------
    if not args.skip_interrupt:
        ok &= check_interrupt(engine, args, out_dir)

    # --- итог -------------------------------------------------------------------------------
    print("\nТайминги:", flush=True)
    for name, dt in _timings:
        print("  {:<34} {:>7.2f} с".format(name, dt), flush=True)
    print("  {:<34} {:>7.2f} с".format("всего", time.perf_counter() - t_all), flush=True)

    print("\n{}".format("ВСЁ ХОРОШО" if ok else "ЕСТЬ ПРОБЛЕМЫ — смотри строки с !!"), flush=True)
    return 0 if ok else 1


def check_interrupt(engine, args, out_dir) -> bool:
    """Прервать генерацию на втором шаге и убедиться, что следующая проходит нормально."""
    ok = True
    result = {}
    reached = threading.Event()

    def on_step(step, total, preview):
        print("    interrupt-тест шаг {}/{}".format(step, total), flush=True)
        if step >= 2:
            reached.set()

    def worker():
        try:
            engine.generate(GenerateParams(prompt="a quiet lake at sunset", width=args.size,
                                           height=args.size, steps=12, cfg=1.0, seed=555),
                            on_step=on_step)
            result["outcome"] = "завершилась без прерывания"
        except Interrupted as e:
            result["outcome"] = "Interrupted"
            result["text"] = str(e)
        except BaseException as e:  # InterruptProcessingException наследуется от BaseException
            result["outcome"] = "{}: {}".format(type(e).__name__, e)

    with _Step("interrupt (прерывание на 2-м шаге)"):
        th = threading.Thread(target=worker, name="selftest-generate", daemon=True)
        th.start()
        if not reached.wait(timeout=300):
            print("  !! не дождались второго шага", flush=True)
            ok = False
        engine.interrupt()
        th.join(timeout=300)
        if th.is_alive():
            print("  !! поток генерации не завершился после interrupt()", flush=True)
            return False

    print("  результат: {}".format(result.get("outcome")), flush=True)
    if result.get("outcome") != "Interrupted":
        print("  !! ожидалось Interrupted", flush=True)
        ok = False

    with _Step("генерация после прерывания ({} шага)".format(args.steps)):
        img = engine.generate(GenerateParams(prompt="a bowl of fresh strawberries on a wooden table",
                                             width=args.size, height=args.size,
                                             steps=args.steps, cfg=1.0, seed=99))
    ok &= describe(img, "после прерывания")
    save_image(img, out_dir, "qwen21_after_interrupt", {"mode": "t2i", "note": "после прерывания"})
    return ok


if __name__ == "__main__":
    sys.exit(main())
