"""Минимальная замена node_helpers из ComfyUI: нужна comfy/hooks.py и нашему пайплайну."""
import logging

from PIL import Image


def conditioning_set_values(conditioning, values={}, append=False):
    c = []
    for t in conditioning:
        n = [t[0], t[1].copy()]
        for k in values:
            val = values[k]
            if append:
                old_val = n[1].get(k, None)
                if old_val is not None:
                    val = old_val + val
            n[1][k] = val
        c.append(n)
    return c


def pillow(fn, arg):
    """Открыть картинку, временно разрешая усечённые файлы (как в ComfyUI)."""
    from PIL import ImageFile
    prev_value = None
    try:
        x = fn(arg)
    except (OSError, UnicodeDecodeError, ValueError) as e:
        prev_value = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        x = fn(arg)
    finally:
        if prev_value is not None:
            ImageFile.LOAD_TRUNCATED_IMAGES = prev_value
    return x
