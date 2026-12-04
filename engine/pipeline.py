"""
Ядро генерации Qwen-Image 2.1: загрузка моделей, t2i, edit по фото, прогресс, превью, прерывание.

Это переписанная на прямых вызовах comfy логика узлов ComfyUI (UnetLoaderGGUF, CLIPLoader,
VAELoader, TextEncodeQwenImage21, LoadImage, EmptyLatentImage, KSampler, VAEDecode). Из самого
ComfyUI ничего не импортируется: ни folder_paths, ни nodes, ни comfy_extras, ни latent_preview —
папка ComfyUI/ нужна была только как справочник и будет удалена.

torch и comfy импортируются ЛЕНИВО, в _load_core(), уже после engine.bootstrap(): модуль
comfy.model_management читает часть настроек прямо на импорте, так что порядок принципиален.
Из-за этого же GGUFModelPatcher собирается фабрикой — его базовый класс
comfy.model_patcher.ModelPatcher до bootstrap ещё недоступен.
"""
import collections
import gc
import logging
import math
import os
import re
import threading

from PIL import Image, ImageOps

from . import bootstrap
from .common import GenerateParams, Interrupted, read_image_meta, save_image

__all__ = ["Engine", "GenerateParams", "Interrupted", "save_image", "read_image_meta", "core_version"]

# --- ленивые ссылки на ядро, заполняются в _load_core() ------------------------------------
torch = None
np = None
comfy = None
node_helpers = None
gguf_sd_loader = None
GGMLOps = None
GGUFModelPatcher = None

_core_loaded = False
_core_lock = threading.RLock()
_core_version = "unknown"
_SAMPLERS = []
_SCHEDULERS = []


def _make_gguf_model_patcher(model_patcher_cls, move_patch_to_device, is_quantized, is_torch_compatible):
    """
    Копия GGUFModelPatcher из ComfyUI-GGUF (custom_nodes/ComfyUI-GGUF/nodes.py), 1:1.

    Без него ModelPatcher пытается разложить квантованные GGML-тензоры как обычные веса:
    патчи должны ехать вместе с тензором, а mmap надо отпустить после первой загрузки.
    Обёрнут в фабрику только потому, что базовый класс доступен лишь после bootstrap.
    """

    class GGUFModelPatcher(model_patcher_cls):
        patch_on_device = False

        def patch_weight_to_device(self, key, device_to=None, inplace_update=False):
            if key not in self.patches:
                return
            weight = comfy.utils.get_attr(self.model, key)

            patches = self.patches[key]
            if is_quantized(weight):
                out_weight = weight.to(device_to)
                patches = move_patch_to_device(patches, self.load_device if self.patch_on_device else self.offload_device)
                # TODO: do we ever have legitimate duplicate patches? (i.e. patch on top of patched weight)
                out_weight.patches = [(patches, key)]
            else:
                inplace_update = self.weight_inplace_update or inplace_update
                if key not in self.backup:
                    self.backup[key] = collections.namedtuple('Dimension', ['weight', 'inplace_update'])(
                        weight.to(device=self.offload_device, copy=inplace_update), inplace_update
                    )

                if device_to is not None:
                    temp_weight = comfy.model_management.cast_to_device(weight, device_to, torch.float32, copy=True)
                else:
                    temp_weight = weight.to(torch.float32, copy=True)

                out_weight = comfy.lora.calculate_weight(patches, temp_weight, key)
                out_weight = comfy.float.stochastic_rounding(out_weight, weight.dtype)

            if inplace_update:
                comfy.utils.copy_to_param(self.model, key, out_weight)
            else:
                comfy.utils.set_attr_param(self.model, key, out_weight)

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            if unpatch_weights:
                for p in self.model.parameters():
                    if is_torch_compatible(p):
                        continue
                    patches = getattr(p, "patches", [])
                    if len(patches) > 0:
                        p.patches = []
            # TODO: Find another way to not unload after patches
            return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)

        def pin_weight_to_device(self, key):
            op_key = key.rsplit('.', 1)[0]
            if not self.mmap_released and op_key in self.named_modules_to_munmap:
                # TODO: possible to OOM, find better way to detach
                self.named_modules_to_munmap[op_key].to(self.load_device).to(self.offload_device)
                del self.named_modules_to_munmap[op_key]
            super().pin_weight_to_device(key)

        mmap_released = False
        named_modules_to_munmap = {}

        def load(self, *args, force_patch_weights=False, **kwargs):
            if not self.mmap_released:
                self.named_modules_to_munmap = dict(self.model.named_modules())

            # always call `patch_weight_to_device` even for lowvram
            super().load(*args, force_patch_weights=True, **kwargs)

            # make sure nothing stays linked to mmap after first load
            if not self.mmap_released:
                linked = []
                if kwargs.get("lowvram_model_memory", 0) > 0:
                    for n, m in self.named_modules_to_munmap.items():
                        if hasattr(m, "weight"):
                            device = getattr(m.weight, "device", None)
                            if device == self.offload_device:
                                linked.append((n, m))
                                continue
                        if hasattr(m, "bias"):
                            device = getattr(m.bias, "device", None)
                            if device == self.offload_device:
                                linked.append((n, m))
                                continue
                if linked and self.load_device != self.offload_device:
                    logging.info(f"Attempting to release mmap ({len(linked)})")
                    for n, m in linked:
                        # TODO: possible to OOM, find better way to detach
                        m.to(self.load_device).to(self.offload_device)
                self.mmap_released = True
                self.named_modules_to_munmap = {}

        def clone(self, *args, **kwargs):
            src_cls = self.__class__
            self.__class__ = GGUFModelPatcher
            n = super().clone(*args, **kwargs)
            n.__class__ = GGUFModelPatcher
            self.__class__ = src_cls
            # GGUF specific clone values below
            n.patch_on_device = getattr(self, "patch_on_device", False)
            n.mmap_released = getattr(self, "mmap_released", False)
            if src_cls != GGUFModelPatcher:
                n.size = 0  # force recalc
            return n

    return GGUFModelPatcher


def _load_core():
    """Импортировать torch/comfy/gguf_loader. Вызывать только после engine.bootstrap()."""
    global torch, np, comfy, node_helpers, gguf_sd_loader, GGMLOps, GGUFModelPatcher
    global _core_loaded, _core_version
    with _core_lock:
        if _core_loaded:
            return
        bootstrap()  # no-op, если уже вызван с нужными флагами

        import numpy
        import torch as _torch

        import comfy.float          # noqa: F401
        import comfy.latent_formats  # noqa: F401
        import comfy.lora           # noqa: F401
        import comfy.model_management  # noqa: F401
        import comfy.model_patcher  # noqa: F401
        import comfy.sample         # noqa: F401
        import comfy.samplers       # noqa: F401
        import comfy.sd             # noqa: F401
        import comfy.utils          # noqa: F401
        import node_helpers as _node_helpers

        from gguf_loader.dequant import is_quantized, is_torch_compatible
        from gguf_loader.loader import gguf_sd_loader as _gguf_sd_loader
        from gguf_loader.ops import GGMLOps as _GGMLOps, move_patch_to_device

        torch = _torch
        np = numpy
        node_helpers = _node_helpers
        gguf_sd_loader = _gguf_sd_loader
        GGMLOps = _GGMLOps
        GGUFModelPatcher = _make_gguf_model_patcher(
            comfy.model_patcher.ModelPatcher, move_patch_to_device, is_quantized, is_torch_compatible)

        try:
            import comfyui_version
            _core_version = comfyui_version.__version__
        except Exception:
            _core_version = "unknown"

        global _SAMPLERS, _SCHEDULERS
        _SAMPLERS = list(comfy.samplers.KSampler.SAMPLERS)
        _SCHEDULERS = list(comfy.samplers.KSampler.SCHEDULERS)
        Engine.SAMPLERS = _SAMPLERS
        Engine.SCHEDULERS = _SCHEDULERS
        _core_loaded = True


def core_version() -> str:
    """Версия ядра comfy (из engine/core/comfyui_version.py)."""
    _load_core()
    return _core_version


# --- поиск файлов моделей -------------------------------------------------------------------
# kind -> (подпапка в models/, допустимые расширения, предпочтения по имени в порядке убывания)
_KINDS = {
    "unet": ("diffusion_models", (".gguf",), (r"qwen-image-2\.1-UC", r"qwen.?image.?2\.1")),
    "clip": ("text_encoders", (".safetensors", ".gguf"), (r"qwen3vl",)),
    "vae": ("vae", (".safetensors",), (r"qwen_image_2\.1",)),
}

_KIND_RU = {"unet": "модель (DiT)", "clip": "текст-энкодер", "vae": "VAE"}


def _list_kind(models_dir: str, kind: str) -> list:
    subdir, exts, _ = _KINDS[kind]
    path = os.path.join(models_dir, subdir)
    try:
        names = os.listdir(path)
    except OSError:
        return []
    out = [n for n in names
           if not n.startswith(".")
           and os.path.splitext(n)[1].lower() in exts
           and os.path.isfile(os.path.join(path, n))]
    return sorted(out, key=str.lower)


def _pick_file(models_dir: str, kind: str, explicit=None) -> str:
    """Выбрать файл модели: явно заданный или автоподбор по предпочтениям. Возвращает полный путь."""
    subdir, exts, prefer = _KINDS[kind]
    folder = os.path.join(models_dir, subdir)

    if explicit:
        path = explicit if os.path.isabs(explicit) else os.path.join(folder, explicit)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                "Не нашёл {}: {}. Проверь имя или положи файл в {}/.".format(_KIND_RU[kind], path, folder))
        return path

    names = _list_kind(models_dir, kind)
    if not names:
        raise FileNotFoundError(
            "Не нашёл {} в {}/ (нужен файл {}). Запусти ./download_models.sh, чтобы скачать модели.".format(
                _KIND_RU[kind], folder, " или ".join("*" + e for e in exts)))

    for rx in prefer:
        for name in names:
            if re.search(rx, name, re.IGNORECASE):
                return os.path.join(folder, name)
    return os.path.join(folder, names[0])


def _round_to(value: int, step: int, minimum: int) -> int:
    return max(minimum, int(round(float(value) / step)) * step)


def _load_image_tensor(path: str):
    """
    LoadImage без pyav: PIL → exif_transpose → float32 [0..1], тензор [1, H, W, C] на CPU.

    Альфа сохраняется (её ждёт TextEncodeQwenImage21: vision-башне альфу кладут поверх белого,
    а VAE получает все четыре канала).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError("Нет файла референса: {}".format(path))
    img = node_helpers.pillow(Image.open, path)
    img = node_helpers.pillow(ImageOps.exif_transpose, img)
    if img.mode == "I":
        img = img.point(lambda i: i * (1 / 255))
    mode = "RGBA" if "A" in img.getbands() else "RGB"
    arr = np.array(img.convert(mode)).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ]


class _LatentPreviewer:
    """
    Превью прямо из латента x0 — то же, что Latent2RGBPreviewer в ComfyUI/latent_preview.py.

    Картинка получается размером с латент (сторона / 16), то есть крошечная; масштабирование
    под нужды морды — забота вызывающего.
    """

    def __init__(self, latent_format):
        factors = getattr(latent_format, "latent_rgb_factors", None)
        self.factors = torch.tensor(factors, device="cpu").transpose(0, 1) if factors is not None else None
        bias = getattr(latent_format, "latent_rgb_factors_bias", None)
        self.bias = torch.tensor(bias, device="cpu") if bias is not None else None
        self.reshape = getattr(latent_format, "latent_rgb_factors_reshape", None)

    def preview(self, x0):
        if self.factors is None:
            return None
        try:
            if getattr(x0, "is_nested", False):
                x0 = x0.unbind()[0]
            if self.reshape is not None:
                x0 = self.reshape(x0)
            x0 = x0[0, :, 0] if x0.ndim == 5 else x0[0]
            factors = self.factors.to(dtype=x0.dtype, device=x0.device)
            bias = self.bias.to(dtype=x0.dtype, device=x0.device) if self.bias is not None else None
            rgb = torch.nn.functional.linear(x0.movedim(0, -1), factors, bias=bias)
            rgb = ((rgb + 1.0) / 2.0).clamp(0, 1).mul(255).detach().to(device="cpu", dtype=torch.uint8)
            return Image.fromarray(rgb.numpy())
        except Exception as e:
            # превью — украшение, из-за него генерация падать не должна
            logging.debug("[engine] превью не получилось: %s", e)
            return None


class _EngineMeta(type):
    """SAMPLERS/SCHEDULERS берутся из comfy, а он доступен только после bootstrap — подгружаем по требованию."""

    def __getattr__(cls, name):
        if name == "SAMPLERS":
            _load_core()
            return _SAMPLERS
        if name == "SCHEDULERS":
            _load_core()
            return _SCHEDULERS
        raise AttributeError(name)


class Engine(metaclass=_EngineMeta):
    """Загруженные модели Qwen-Image 2.1 и генерация поверх них."""

    def __init__(self, models_dir: str, unet=None, clip=None, vae=None,
                 cpu_vae: bool = False, disable_smart_memory: bool = False,
                 split_cross_attention: bool = False):
        bootstrap(cpu_vae=cpu_vae,
                  disable_smart_memory=disable_smart_memory,
                  split_cross_attention=split_cross_attention)
        _load_core()

        self.models_dir = os.path.abspath(models_dir)
        self._paths = {
            "unet": _pick_file(self.models_dir, "unet", unet),
            "clip": _pick_file(self.models_dir, "clip", clip),
            "vae": _pick_file(self.models_dir, "vae", vae),
        }
        self.models = {k: os.path.basename(v) for k, v in self._paths.items()}
        self.device = str(comfy.model_management.get_torch_device())
        self.loaded = False

        self._model = None
        self._clip = None
        self._vae = None
        self._previewer = None
        self._load_lock = threading.RLock()
        self._gen_lock = threading.RLock()

    # --- модели -----------------------------------------------------------------------------
    @staticmethod
    def list_models(models_dir) -> dict:
        """Какие файлы моделей вообще лежат в папке: {"unet": [...], "clip": [...], "vae": [...]}"""
        models_dir = os.path.abspath(models_dir)
        return {kind: _list_kind(models_dir, kind) for kind in ("unet", "clip", "vae")}

    def load(self, on_stage=None) -> None:
        """Загрузить три модели. Идемпотентно и потокобезопасно; on_stage("unet"|"clip"|"vae")."""
        with self._load_lock:
            if self.loaded:
                return
            try:
                self._notify(on_stage, "unet")
                self._model = self._load_unet()
                self._notify(on_stage, "clip")
                self._clip = self._load_clip()
                self._notify(on_stage, "vae")
                self._vae = self._load_vae()
                self._previewer = _LatentPreviewer(self._model.model.latent_format)
            except Exception:
                # частично загруженное состояние никому не нужно
                self._model = self._clip = self._vae = self._previewer = None
                raise
            self.loaded = True

    def _load_unet(self):
        """UnetLoaderGGUF: GGUF → load_diffusion_model_state_dict → GGUFModelPatcher."""
        path = self._paths["unet"]
        ops = GGMLOps()
        ops.Linear.dequant_dtype = None
        ops.Linear.patch_dtype = None
        sd, extra = gguf_sd_loader(path)
        model = comfy.sd.load_diffusion_model_state_dict(
            sd, model_options={"custom_operations": ops}, metadata=extra.get("metadata", {}))
        if model is None:
            raise RuntimeError("Не понял формат модели: {}. Нужен GGUF Qwen-Image 2.1.".format(path))
        model = GGUFModelPatcher.clone(model)
        model.patch_on_device = False
        return model

    def _load_clip(self):
        """CLIPLoader с типом qwen_image (энкодер int8 comfy считает на CPU — так и задумано)."""
        return comfy.sd.load_clip(ckpt_paths=[self._paths["clip"]],
                                  embedding_directory=None,
                                  clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
                                  model_options={})

    def _load_vae(self):
        """VAELoader."""
        sd, metadata = comfy.utils.load_torch_file(self._paths["vae"], return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata)
        vae.throw_exception_if_invalid()
        return vae

    def warmup(self) -> None:
        """Загрузить модели и прогнать один шаг на 512x512, чтобы веса реально легли на Metal."""
        self.load()
        self.generate(GenerateParams(prompt="warmup", width=512, height=512, steps=1, seed=0))

    def unload(self) -> None:
        """Выгрузить всё и освободить память."""
        with self._load_lock:
            self.loaded = False
            try:
                comfy.model_management.unload_all_models()
            except Exception as e:
                logging.warning("[engine] не удалось выгрузить модели: %s", e)
            self._model = self._clip = self._vae = self._previewer = None
            gc.collect()
            try:
                comfy.model_management.soft_empty_cache(True)
            except Exception:
                pass

    # --- генерация --------------------------------------------------------------------------
    def interrupt(self) -> None:
        """Прервать текущую генерацию. Можно звать из любого потока."""
        if _core_loaded:
            comfy.model_management.interrupt_current_processing(True)

    def generate(self, params: GenerateParams, on_stage=None, on_step=None):
        """
        Сгенерировать одну картинку и вернуть PIL.Image.

        on_stage(name) — "load_models" | "encode" | "sample" | "decode".
        on_step(step, total, preview) — на каждом шаге семплера; preview может быть None.
        Поднимает Interrupted после interrupt() и RuntimeError с понятным текстом при нехватке памяти.
        """
        with self._gen_lock:
            self._notify(on_stage, "load_models")
            self.load()

            # флаг мог остаться со времён прошлой прерванной задачи
            comfy.model_management.interrupt_current_processing(False)
            try:
                # Без выключенного autograd torch тащит за тензорами историю градиентов:
                # лишняя память и отказ .numpy() на выходе VAE.
                # ComfyUI здесь берёт inference_mode (execution.py), но он метит веса моделей как
                # inference-тензоры навсегда, и любое обращение к ним снаружи потом падает с
                # «Inference tensors cannot be saved for backward». Мы — библиотека, нас зовут
                # и из сервера, и из тестов, поэтому no_grad: тот же эффект без этой мины.
                with torch.no_grad():
                    self._notify(on_stage, "encode")
                    positive, negative, latent = self._encode(params)

                    self._notify(on_stage, "sample")
                    samples = self._sample(params, latent, positive, negative, on_step)

                    self._notify(on_stage, "decode")
                    return self._decode(samples)
            except comfy.model_management.InterruptProcessingException:
                raise Interrupted("Генерация прервана")
            except Interrupted:
                raise
            except Exception as e:
                if comfy.model_management.is_oom(e):
                    gc.collect()
                    try:
                        comfy.model_management.soft_empty_cache(True)
                    except Exception:
                        pass
                    raise RuntimeError(
                        "Не хватило памяти на генерацию {}x{}. Попробуй размер поменьше, "
                        "меньше референсов или запусти сервер с --cpu-vae.".format(params.width, params.height)) from e
                raise
            finally:
                comfy.model_management.interrupt_current_processing(False)

    def _encode(self, params: GenerateParams):
        """
        TextEncodeQwenImage21 как есть: ужатие референсов до кратных 32, альфа поверх белого
        для vision-башни, reference_latents из VAE, пустой латент по первому референсу.
        """
        ref_latents = []
        images_vl = []
        resolution = max(0, int(params.resolution or 0))
        latent_w = latent_h = resolution or 1024

        paths = list(params.images or [])
        if len(paths) > 16:
            raise ValueError("Слишком много референсов: {} (максимум 16).".format(len(paths)))

        for path in paths:
            image = _load_image_tensor(path)
            # один и тот же ресайз для текст-энкодера и для VAE, чтобы каждый vision-слот
            # покрывал ровно 2x2 латента
            samples = image[:1].movedim(-1, 1)
            if resolution > 0:
                ratio = samples.shape[3] / samples.shape[2]
                width = round(math.sqrt(resolution * resolution * ratio) / 32) * 32
                height = round(math.sqrt(resolution * resolution / ratio) / 32) * 32
            else:
                width, height = round(samples.shape[3] / 32) * 32, round(samples.shape[2] / 32) * 32
            width, height = max(32, width), max(32, height)
            if (width, height) == (samples.shape[3], samples.shape[2]):
                s = image[:1]
            else:
                s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
            if not images_vl:
                latent_w, latent_h = width, height
            rgb = s[:, :, :, :3]
            if s.shape[-1] > 3:
                # vision-башня видит альфу поверх белого, VAE получает все четыре канала
                rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])
            images_vl.append(rgb)
            ref_latents.append(self._vae.encode(s))
            comfy.model_management.throw_exception_if_processing_interrupted()

        keep_vision = len(ref_latents) == 0
        positive = self._clip.encode_from_tokens_scheduled(
            self._clip.tokenize(params.prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))
        negative = self._clip.encode_from_tokens_scheduled(
            self._clip.tokenize(params.negative or "", images=images_vl, keep_vision=keep_vision, prevent_empty_text=True))
        if ref_latents:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)
            negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)

        if paths and params.size_from_photo:
            # размер первого референса — иначе редактирование «уезжает»
            width, height = latent_w, latent_h
        else:
            width, height = _round_to(params.width, 16, 16), _round_to(params.height, 16, 16)

        # формат QwenImage21: 64 канала, пространственный downscale 16
        latent = torch.zeros([1, 64, height // 16, width // 16],
                             device=comfy.model_management.intermediate_device())
        return positive, negative, latent

    def _sample(self, params: GenerateParams, latent, positive, negative, on_step):
        """KSampler: шум по сиду, comfy.sample.sample, прогресс и прерывание в callback."""
        model = self._model
        # у нас латент уже в формате модели; вызов оставлен как страховка от рассинхрона форматов
        latent_image = comfy.sample.fix_empty_latent_channels(model, latent, 16)
        noise = comfy.sample.prepare_noise(latent_image, params.seed)
        steps = max(1, int(params.steps))
        previewer = self._previewer

        def callback(step, x0, x, total_steps):
            comfy.model_management.throw_exception_if_processing_interrupted()
            if on_step is None:
                return
            preview = previewer.preview(x0) if previewer is not None else None
            on_step(step + 1, total_steps or steps, preview)

        return comfy.sample.sample(model, noise, steps, float(params.cfg), params.sampler, params.scheduler,
                                   positive, negative, latent_image, denoise=float(params.denoise),
                                   callback=callback, disable_pbar=True, seed=params.seed)

    def _decode(self, samples):
        """VAEDecode: латент → [B,H,W,C] float → PIL."""
        images = self._vae.decode(samples)
        if images.ndim == 5:  # видео-формы сплющиваем в батч, как VAEDecode
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        arr = images[0].detach().to(device="cpu", dtype=torch.float32).numpy()
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        return Image.fromarray(arr)

    @staticmethod
    def _notify(cb, name):
        if cb is None:
            return
        try:
            cb(name)
        except Exception as e:
            logging.warning("[engine] обработчик этапа %r упал: %s", name, e)
