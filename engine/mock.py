"""
Мок-движок: тот же интерфейс, что у engine.pipeline.Engine, но без моделей и без torch.

Нужен, чтобы разрабатывать и проверять сервер, морду и CLI, не дожидаясь загрузки 15 ГБ моделей:
  .venv/bin/python server.py --mock

Рисует градиент с текстом промпта и сида, спит ~1 с на загрузку и ~0.25 с на шаг семплера,
честно дёргает on_stage/on_step с превью и умеет прерываться.
"""
import os
import random
import threading
import time

from PIL import Image, ImageDraw, ImageFont

from .common import GenerateParams, Interrupted, read_image_meta, save_image  # noqa: F401  (реэкспорт для удобства)

# Расширения файлов моделей — чтобы list_models() показывал то же, что настоящий Engine.
_UNET_EXT = (".gguf",)
_CLIP_EXT = (".safetensors", ".gguf")
_VAE_EXT = (".safetensors",)

_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
)


def _font(size):
    for path in _FONTS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:      # Pillow < 10.1
        return ImageFont.load_default()


def fit_reference(width: int, height: int, resolution: int = 1024) -> tuple:
    """
    До какого размера ужимается референсное фото — ровно как в TextEncodeQwenImage21:
    ~resolution² пикселей с сохранением пропорций, стороны кратны 32 (минимум 32).
    resolution = 0 — свой размер, округлённый до кратного 32.
    """
    width, height = max(1, int(width)), max(1, int(height))
    if resolution and resolution > 0:
        ratio = width / height
        w = round((resolution * resolution * ratio) ** 0.5 / 32) * 32
        h = round((resolution * resolution / ratio) ** 0.5 / 32) * 32
    else:
        w, h = round(width / 32) * 32, round(height / 32) * 32
    return max(32, int(w)), max(32, int(h))


def _listdir(path, exts):
    try:
        names = [f for f in os.listdir(path) if f.lower().endswith(exts) and not f.startswith(".")]
    except OSError:
        return []
    return sorted(names)


class MockEngine:
    """Подделка под Engine: те же атрибуты и методы, только картинки рисуются, а не генерируются."""

    SAMPLERS = ["euler", "euler_ancestral", "heun", "dpm_2", "dpmpp_2m", "dpmpp_2m_sde", "ddim", "uni_pc", "res_multistep"]
    SCHEDULERS = ["simple", "normal", "sgm_uniform", "karras", "exponential", "ddim_uniform", "beta"]

    def __init__(self, models_dir: str, unet=None, clip=None, vae=None,
                 cpu_vae: bool = False, disable_smart_memory: bool = False, split_cross_attention: bool = False):
        self.models_dir = models_dir
        self.cpu_vae = cpu_vae
        self.disable_smart_memory = disable_smart_memory
        self.split_cross_attention = split_cross_attention
        found = self.list_models(models_dir)
        self.models = {
            "unet": unet or (found["unet"][0] if found["unet"] else "mock-qwen-image-2.1.gguf"),
            "clip": clip or (found["clip"][0] if found["clip"] else "mock-qwen3vl-8b.safetensors"),
            "vae": vae or (found["vae"][0] if found["vae"] else "mock-qwen-image-2.1-vae.safetensors"),
        }
        self.device = "mock"
        self.loaded = False
        self._lock = threading.Lock()
        self._interrupt = threading.Event()

    @staticmethod
    def list_models(models_dir) -> dict:
        return {
            "unet": _listdir(os.path.join(models_dir, "diffusion_models"), _UNET_EXT),
            "clip": _listdir(os.path.join(models_dir, "text_encoders"), _CLIP_EXT),
            "vae": _listdir(os.path.join(models_dir, "vae"), _VAE_EXT),
        }

    # --- загрузка ---------------------------------------------------------

    def load(self, on_stage=None) -> None:
        with self._lock:
            if self.loaded:
                return
            for stage in ("unet", "clip", "vae"):
                if on_stage:
                    on_stage(stage)
                time.sleep(0.34)
            self.loaded = True

    def warmup(self) -> None:
        self.load()
        self.generate(GenerateParams(prompt="warmup", width=512, height=512, steps=1, seed=0))

    def unload(self) -> None:
        with self._lock:
            self.loaded = False

    def interrupt(self) -> None:
        self._interrupt.set()

    # --- генерация --------------------------------------------------------

    def _check(self):
        if self._interrupt.is_set():
            raise Interrupted("generation interrupted")

    def generate(self, params: GenerateParams, on_stage=None, on_step=None) -> Image.Image:
        self._interrupt.clear()
        if not self.loaded:
            if on_stage:
                on_stage("load_models")
            self.load()
        self._check()

        if on_stage:
            on_stage("encode")
        time.sleep(0.2)
        self._check()

        base = None
        if params.images:
            path = params.images[0]
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    w, h = (fit_reference(im.width, im.height, params.resolution)
                            if params.size_from_photo else (params.width, params.height))
                    base = im.resize((w, h), Image.LANCZOS)
            except Exception as e:
                raise RuntimeError(f"cannot read photo {os.path.basename(path)}: {e}") from e
        if base is None:
            w = max(32, (int(params.width) // 16) * 16)
            h = max(32, (int(params.height) // 16) * 16)
            base = self._gradient(w, h, params.seed)
        else:
            w, h = base.size

        if on_stage:
            on_stage("sample")
        total = max(1, int(params.steps))
        for step in range(1, total + 1):
            time.sleep(0.25)
            self._check()
            if on_step:
                on_step(step, total, self._preview(base, step, total))

        if on_stage:
            on_stage("decode")
        time.sleep(0.15)
        self._check()
        return self._finish(base, params)

    # --- рисование --------------------------------------------------------

    @staticmethod
    def _gradient(w, h, seed):
        """Диагональный градиент, цвета зависят от сида — чтобы разные сиды давали разные картинки."""
        rnd = random.Random(seed)
        c0 = (rnd.randrange(40, 200), rnd.randrange(40, 200), rnd.randrange(40, 200))
        c1 = (rnd.randrange(40, 200), rnd.randrange(40, 200), rnd.randrange(40, 200))
        small = Image.new("RGB", (64, 64))
        px = small.load()
        for y in range(64):
            for x in range(64):
                t = (x + y) / 126.0
                px[x, y] = tuple(int(c0[i] + (c1[i] - c0[i]) * t) for i in range(3))
        return small.resize((w, h), Image.BICUBIC)

    def _preview(self, base, step, total):
        """Маленькое «превью из латента»: картинка, проявляющаяся по мере шагов."""
        pw = max(16, min(128, base.width // 8))
        ph = max(16, min(128, base.height // 8))
        small = base.resize((pw, ph), Image.BILINEAR)
        noise = Image.effect_noise((pw, ph), 48).convert("RGB")
        return Image.blend(noise, small, min(1.0, step / max(1, total)))

    def _finish(self, base, params):
        """Поверх фона — сид, размер и промпт, чтобы результат было видно глазами."""
        img = base.copy()
        d = ImageDraw.Draw(img, "RGBA")
        w, h = img.size
        pad = max(8, w // 60)
        big = _font(max(14, w // 22))
        small = _font(max(11, w // 45))

        head = f"MOCK · seed {params.seed}"
        sub = f"{w}×{h} · steps {params.steps} · cfg {params.cfg} · {params.sampler}/{params.scheduler}"
        if params.images:
            sub += f" · photos: {len(params.images)}"
        text = (params.prompt or "").strip()
        lines = []
        per = max(10, int(w / (big.size if hasattr(big, "size") else 16) * 1.6))
        while text and len(lines) < 4:
            lines.append(text[:per])
            text = text[per:]

        box_h = pad * 2 + (big.size if hasattr(big, "size") else 16) * (2 + len(lines)) + 8
        d.rectangle([0, h - box_h, w, h], fill=(0, 0, 0, 150))
        y = h - box_h + pad
        d.text((pad, y), head, font=big, fill=(255, 255, 255))
        y += (big.size if hasattr(big, "size") else 16) + 4
        d.text((pad, y), sub, font=small, fill=(200, 210, 230))
        y += (big.size if hasattr(big, "size") else 16)
        for line in lines:
            d.text((pad, y), line, font=small, fill=(230, 235, 245))
            y += (big.size if hasattr(big, "size") else 16)
        # уголок-«водяной знак», чтобы мок нельзя было спутать с настоящей генерацией
        d.text((pad, pad), "mock engine", font=small, fill=(255, 255, 255, 160))
        d.ellipse([w - pad - 24, pad, w - pad, pad + 24], outline=(255, 255, 255, 160), width=2)
        d.line([w - pad - 20, pad + 12, w - pad - 4, pad + 12], fill=(255, 255, 255, 160), width=2)
        return img


# Чтобы `from engine.mock import Engine` тоже работало в скриптах, которые этого ждут.
Engine = MockEngine

__all__ = ["MockEngine", "Engine", "GenerateParams", "Interrupted", "save_image", "read_image_meta", "fit_reference"]
