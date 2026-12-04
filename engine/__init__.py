"""
Движок генерации: библиотечное ядро comfy без ComfyUI-сервера, узлов и графа исполнения.

Порядок важен и держится здесь:

1. Переменные окружения для Metal выставляются при импорте пакета — то есть до того, как
   кто-либо импортирует torch (сам torch читает их один раз, при инициализации аллокатора MPS).
2. bootstrap() кладёт engine/core в sys.path, чтобы заработали `import comfy...`,
   `import gguf_loader...` и `import node_helpers`.
3. bootstrap() правит comfy.cli_args.args ДО первого импорта comfy.model_management: тот читает
   часть флагов прямо на импорте (DISABLE_SMART_MEMORY, ветки lowvram и выбор attention),
   так что позже менять их уже бесполезно.
4. bootstrap() применяет mps_fix — патчи AvgDown3D и is_oom для Metal.

Поэтому engine.pipeline не импортирует torch и comfy на уровне модуля: он делает это лениво,
уже после bootstrap(). Импорт самого engine остаётся дешёвым (нужно серверу в режиме --mock).
"""
import logging
import os
import sys
import threading

__all__ = ["bootstrap", "bootstrapped", "CORE_DIR", "ENGINE_DIR"]

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
CORE_DIR = os.path.join(ENGINE_DIR, "core")

# --- шаг 1: окружение Metal, обязательно до импорта torch ---------------------------------
# Фолбэк на CPU для операций, которых нет в Metal (иначе часть VAE и текст-энкодера падает).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Потолок аллокатора Metal ~16 ГиБ из 24: при нехватке памяти VAE уходит в тайловый декод,
# а не в своп, от которого машина встаёт колом.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.9")
# tokenizers ругается на форк из потоков; нам параллелизм токенизатора не нужен.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_lock = threading.RLock()
_done = False
_options = {}


def bootstrapped() -> bool:
    """Был ли уже выполнен bootstrap()."""
    return _done


def bootstrap(cpu_vae: bool = False,
              disable_smart_memory: bool = False,
              split_cross_attention: bool = False,
              **extra_args) -> None:
    """
    Подготовить процесс к работе с ядром comfy. Идемпотентно: повторный вызов — no-op.

    cpu_vae               — считать VAE на CPU (медленно, но обходит нехватку памяти Metal).
    disable_smart_memory  — не держать модели в памяти устройства между задачами.
    split_cross_attention — split-реализация внимания (меньше памяти, чуть медленнее).
    extra_args            — любые другие атрибуты comfy.cli_args.args (имена как в argparse,
                            через подчёркивания), выставляются до импорта model_management.

    Если вызвать второй раз с другими флагами, они игнорируются — пишем об этом в лог,
    потому что молча работать «не как просили» хуже, чем предупредить.
    """
    global _done, _options
    with _lock:
        requested = dict(extra_args)
        requested.update(cpu_vae=cpu_vae,
                         disable_smart_memory=disable_smart_memory,
                         use_split_cross_attention=split_cross_attention)
        if _done:
            changed = {k: v for k, v in requested.items() if _options.get(k) != v}
            if changed:
                logging.warning("[engine] bootstrap уже выполнен, новые настройки игнорируются: %s", changed)
            return

        # --- шаг 2: engine/core в начало sys.path ---
        if not os.path.isdir(CORE_DIR):
            raise FileNotFoundError(
                "Нет папки с ядром: {}. Она должна лежать рядом с engine/__init__.py.".format(CORE_DIR))
        if CORE_DIR not in sys.path:
            sys.path.insert(0, CORE_DIR)

        # --- шаг 3: настройки comfy до импорта model_management ---
        import comfy.options
        # comfy сам argv не разбирает: cli_args сделает parser.parse_args([]) и возьмёт умолчания.
        comfy.options.args_parsing = False
        from comfy.cli_args import args

        if "comfy.model_management" in sys.modules:
            logging.warning("[engine] comfy.model_management уже импортирован до bootstrap — "
                            "часть флагов (disable_smart_memory, attention) уже не применится")

        for key, value in requested.items():
            if not hasattr(args, key):
                logging.warning("[engine] у comfy.cli_args.args нет поля %r, пропускаю", key)
                continue
            setattr(args, key, value)

        # fp8 на Metal не работает, а force_fp16 ломает текст-энкодер — держим их выключенными.
        for off in ("force_fp16", "fp16_unet", "fp8_e4m3fn_unet", "fp8_e5m2_unet"):
            if hasattr(args, off) and off not in requested:
                setattr(args, off, False)

        import comfy.model_management  # noqa: F401  (важен сам факт импорта в нужный момент)

        # --- шаг 4: патчи Metal ---
        from . import mps_fix
        mps_fix.apply()

        _options = requested
        _done = True
        logging.info("[engine] bootstrap готов: core=%s, настройки=%s", CORE_DIR, requested)
