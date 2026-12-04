"""
Фиксы для Apple Silicon (PyTorch MPS), применяются при импорте движка.

1. F.pad с паддингом спереди по временной оси возвращает нули/NaN на тензорах больше ~4 млн
   элементов (pytorch #194922). Из-за этого VAE Qwen-Image 2.1 на Metal портит encode референсных
   фото (ComfyUI #16433). AvgDown3D.forward переписан через torch.cat — проверено до 200M элементов.
2. PyTorch на Metal кидает обычный RuntimeError("MPS backend out of memory"), а ядро распознаёт OOM
   только по torch.OutOfMemoryError/AcceleratorError. Без этого при нехватке памяти на VAE
   генерация падает вместо перехода на тайловый режим.
"""
import logging

import torch

import comfy.ldm.wan.vae2_2 as vae2_2
import comfy.model_management as mm

_orig_forward = vae2_2.AvgDown3D.forward
_orig_is_oom = mm.is_oom


def _avgdown3d_forward_mps_safe(self, x):
    if x.device.type != "mps":
        return _orig_forward(self, x)
    pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
    if pad_t > 0:
        zeros = torch.zeros((x.shape[0], x.shape[1], pad_t, x.shape[3], x.shape[4]), dtype=x.dtype, device=x.device)
        x = torch.cat([zeros, x], dim=2)
    B, C, T, H, W = x.shape
    x = x.view(B, C, T // self.factor_t, self.factor_t, H // self.factor_s, self.factor_s, W // self.factor_s, self.factor_s)
    x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
    x = x.view(B, C * self.factor, T // self.factor_t, H // self.factor_s, W // self.factor_s)
    x = x.view(B, self.out_channels, self.group_size, T // self.factor_t, H // self.factor_s, W // self.factor_s)
    return x.mean(dim=2)


def _is_oom_mps_aware(e):
    if _orig_is_oom(e):
        return True
    return "mps backend out of memory" in str(e).lower()


def apply():
    if not torch.backends.mps.is_available():
        return
    vae2_2.AvgDown3D.forward = _avgdown3d_forward_mps_safe
    mm.is_oom = _is_oom_mps_aware
    logging.info("[mps_fix] AvgDown3D.forward and model_management.is_oom patched for MPS")
