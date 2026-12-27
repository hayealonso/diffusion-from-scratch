import copy
import os

import torch
from torchvision.utils import make_grid, save_image


class EMA:
    """Media móvil exponencial de los pesos (el paper usa decay 0.9999).

    Con entrenamientos cortos 0.9999 tarda demasiado en olvidar la inicialización, por eso el
    decay efectivo crece desde 0 con min(decay, (1 + step) / (10 + step)).
    """

    def __init__(self, model, decay=0.9999):
        self.decay=decay
        self.model=copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        d=min(self.decay, (1+step)/(10+step))
        for p_ema, p in zip(self.model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1-d)
        for b_ema, b in zip(self.model.buffers(), model.buffers()):
            b_ema.copy_(b)


def to_uint8_rgb(x):
    """[-1, 1] (B, C, H, W) -> uint8 (B, 3, H, W); las imágenes en gris se replican a 3 canales."""
    x=((x.clamp(-1, 1)+1)*127.5).round().to(torch.uint8)
    return x.repeat(1, 3, 1, 1) if x.shape[1]==1 else x


def save_grid(x, path, nrow=8):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image((x.clamp(-1, 1)+1)/2, path, nrow=nrow)


def save_trajectory(trajectory, path, n_show=8):
    """Una fila por imagen, una columna por paso guardado (de x_T a x_0)."""
    cols=[x[:n_show] for _, x in trajectory]
    grid=torch.stack(cols, dim=1).flatten(0, 1)  # (n_show * pasos, C, H, W)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    save_image(make_grid((grid+1)/2, nrow=len(cols), padding=1), path)


def autocast_dtype(device, precision="auto"):
    """dtype de autocast: None es fp32.

    "auto" usa bf16 si la GPU lo soporta de forma nativa (Ampere o más nueva, p. ej. RTX 30/40) y
    fp16 si no (la T4 de Colab no tiene bf16 nativo). bf16 tiene el mismo rango que fp32, así que no
    necesita GradScaler; fp16 sí.
    """
    if device!="cuda" or precision=="fp32":
        return None
    if precision=="auto":
        return torch.bfloat16 if torch.cuda.get_device_capability()[0]>=8 else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def drop_labels(y, p_uncond, null_label):
    """Reemplaza cada etiqueta por la nula con probabilidad p_uncond (guía sin clasificador).

    Así la misma red aprende eps(x_t, t, y) y eps(x_t, t) incondicional.
    """
    drop=torch.rand(y.shape, device=y.device)<p_uncond
    return torch.where(drop, torch.full_like(y, null_label), y)
