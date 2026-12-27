"""Inpainting con el modelo incondicional, reemplazando la zona conocida en cada paso.

    python -m scripts.inpaint runs/cifar10/last.pt --n 500 --masks center,right

En cada paso del muestreo ancestral el modelo propone x_{t-1} para toda la imagen, y en la zona
conocida se reemplaza por la imagen real llevada al mismo nivel de ruido, x_{t-1} ~ q(x_{t-1}|x_0).
Así la red solo genera el hueco, pero siempre condicionada por un borde coherente con el ruido
del paso. Es el esquema de reemplazo de Song et al. (2021), sin el remuestreo de RePaint.

Se evalúa sobre las primeras n imágenes del test de CIFAR-10. La métrica es el MSE (y el PSNR)
dentro del hueco, en [-1, 1], comparado con rellenar el hueco con el color medio conocido.
El MSE premia el relleno promedio, así que además se mide el KID (Bińkowski et al., 2018) de las
imágenes completadas contra el train real, en el espacio de Inception: mide si el resultado parece
una imagen real, no si coincide con la original. El KID sirve con pocas imágenes, a diferencia del
FID.
"""
import argparse
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch_fidelity
from PIL import Image
from torchvision.utils import make_grid

from ddpm.data import get_dataset
from ddpm.utils import autocast_dtype, to_uint8_rgb
from evaluation.fid import export_real
from scripts.sample import load_model


def make_mask(kind, size=32):
    """1 = píxel conocido, 0 = hueco."""
    m=torch.ones(1, 1, size, size)
    if kind=="center":
        m[..., 8:24, 8:24]=0
    elif kind=="right":
        m[..., :, 16:]=0
    elif kind=="bottom":
        m[..., 16:, :]=0
    else:
        raise ValueError(f"máscara desconocida: {kind}")
    return m


@torch.no_grad()
def inpaint(model, diffusion, x0, mask):
    t_last=torch.full((x0.shape[0],), diffusion.T-1, device=x0.device, dtype=torch.long)
    x=mask*diffusion.q_sample(x0, t_last)+(1-mask)*torch.randn_like(x0)
    for i in range(diffusion.T-1, -1, -1):
        t=torch.full((x0.shape[0],), i, device=x0.device, dtype=torch.long)
        x, _=diffusion.p_sample(model, x, t)
        if i>0:
            known=diffusion.q_sample(x0, t-1)
        else:
            known=x0
        x=mask*known+(1-mask)*x
    return x.clamp(-1, 1)


def hole_mse(x, x0, mask):
    hole=1-mask
    return (((x-x0)**2)*hole).sum(dim=(1, 2, 3))/(hole.sum()*x0.shape[1])


def to_img(x):
    grid=make_grid(x, nrow=x.shape[0], padding=1, pad_value=1)
    return ((grid+1)/2).permute(1, 2, 0).cpu().numpy()


def save_pngs(x, folder):
    os.makedirs(folder, exist_ok=True)
    for i, img in enumerate(to_uint8_rgb(x).permute(0, 2, 3, 1).numpy()):
        Image.fromarray(img).save(os.path.join(folder, f"{i:05d}.png"))


def kid(folder, n):
    """KID contra el train real de CIFAR-10, por 1000, con subconjuntos de n imágenes."""
    m=torch_fidelity.calculate_metrics(
        input1=folder, input2=export_real("cifar10", os.path.join("data", "real_cifar10")),
        kid=True, kid_subset_size=min(n, 1000), cuda=torch.cuda.is_available(), verbose=False,
        cache=True, input2_cache_name="real_cifar10_train")
    return 1000*m["kernel_inception_distance_mean"], 1000*m["kernel_inception_distance_std"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--masks", default="center,right")
    p.add_argument("--out", default=None, help="carpeta de salida (por defecto <run>/inpaint)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args=p.parse_args()

    device="cuda" if torch.cuda.is_available() else "cpu"
    amp=autocast_dtype(device, args.precision)
    model, diffusion, ck=load_model(args.ckpt, device)
    out=args.out or os.path.join(os.path.dirname(args.ckpt), "inpaint")
    os.makedirs(out, exist_ok=True)
    ds=get_dataset(ck["args"]["dataset"], train=False, augment=False)
    x_all=torch.stack([ds[i][0] for i in range(args.n)])

    rows=[]
    for kind in args.masks.split(","):
        mask=make_mask(kind).to(device)
        torch.manual_seed(args.seed)
        mses, base, outs, fills=[], [], [], []
        for b in x_all.split(args.batch_size):
            x0=b.to(device)
            with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
                x=inpaint(model, diffusion, x0, mask)
            # referencia: el hueco relleno con el color medio de la zona conocida de cada imagen
            mean=(x0*mask).sum(dim=(2, 3), keepdim=True)/mask.sum()
            filled=mask*x0+(1-mask)*mean
            mses.append(hole_mse(x, x0, mask).cpu())
            base.append(hole_mse(filled, x0, mask).cpu())
            outs.append(x.cpu())
            fills.append(filled.cpu())
        mse, mse_base=torch.cat(mses).mean().item(), torch.cat(base).mean().item()
        save_pngs(torch.cat(outs), os.path.join(out, f"{kind}_difusion"))
        save_pngs(torch.cat(fills), os.path.join(out, f"{kind}_color_medio"))
        k, k_base=kid(os.path.join(out, f"{kind}_difusion"), args.n),             kid(os.path.join(out, f"{kind}_color_medio"), args.n)
        psnr=lambda m: 10*math.log10(4/m)  # rango [-1, 1]: pico al cuadrado = 4
        rows.append({"mask": kind, "n": args.n, "mse": f"{mse:.4f}", "psnr": f"{psnr(mse):.2f}",
                     "mse_mean_fill": f"{mse_base:.4f}", "psnr_mean_fill": f"{psnr(mse_base):.2f}",
                     "kid": f"{k[0]:.2f}", "kid_std": f"{k[1]:.2f}",
                     "kid_mean_fill": f"{k_base[0]:.2f}", "kid_mean_fill_std": f"{k_base[1]:.2f}"})
        print(f"{kind}: MSE en el hueco {mse:.4f} (PSNR {psnr(mse):.2f} dB), KID {k[0]:.2f}; "
              f"relleno con la media {mse_base:.4f} ({psnr(mse_base):.2f} dB), "
              f"KID {k_base[0]:.2f}")

        x0=x_all[:8]
        masked=mask.cpu()*x0+(1-mask.cpu())*0.0
        fig, axes=plt.subplots(3, 1, figsize=(8, 3.6))
        panels=[(x0, "original"), (masked, "zona conocida"), (outs[0][:8], "inpainting")]
        for ax, (img, title) in zip(axes, panels):
            ax.imshow(to_img(img), interpolation="nearest")
            ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"inpaint_{kind}.png"), dpi=150)
        plt.close(fig)

    with open(os.path.join(out, "inpaint.csv"), "w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
