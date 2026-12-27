"""Muestreo desde un checkpoint con los pesos EMA: ancestral (Algoritmo 2) o DDIM, con o sin guía.

Ejemplos:
    python -m scripts.sample runs/fashion/last.pt --grid                 # grilla 8x8
    python -m scripts.sample runs/fashion/last.pt --trajectory           # proceso de eliminación de ruido
    python -m scripts.sample runs/cifar10/last.pt --n 10000 --out samples/cifar10   # PNGs para FID
    python -m scripts.sample runs/cifar10/last.pt --grid --ddim-steps 50            # DDIM en 50 pasos
    python -m scripts.sample runs/cifar10_cond/last.pt --grid --guidance 1          # guía con w=1
"""
import argparse
import os

import torch
from PIL import Image
from tqdm import tqdm

from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import UNet
from ddpm.utils import autocast_dtype, save_grid, save_trajectory, to_uint8_rgb


def load_model(ckpt_path, device):
    ck=torch.load(ckpt_path, map_location=device)
    model=UNet(**ck["config"]).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    a=ck["args"]
    diffusion=GaussianDiffusion(a["T"], a["schedule"], device=device)
    return model, diffusion, ck


def sample_kwargs(model, n, offset=0, ddim_steps=None, ddim_spacing="linear", guidance=0.0):
    """Argumentos de diffusion.sample; en un modelo condicionado reparte las clases en ciclo.

    Con offset las etiquetas siguen el ciclo entre batches, así cada clase recibe n/K imágenes.
    """
    kw={"ddim_steps": ddim_steps, "ddim_spacing": ddim_spacing, "guidance": guidance}
    if model.num_classes is None:
        if guidance:
            raise ValueError("la guía necesita un modelo entrenado con --cond")
        return kw
    device=next(model.parameters()).device
    kw["y"]=(torch.arange(n, device=device)+offset)%model.num_classes
    return kw


def write_folder(model, diffusion, in_ch, device, out, n, batch_size=500, seed=None, **sampler):
    """Guarda n PNGs numerados en out; si ya hay algunos, continúa desde ahí.

    Con seed, cada batch se siembra con seed+índice, así una carpeta reanudada queda igual que una
    generada de corrido.
    """
    os.makedirs(out, exist_ok=True)
    done=len([f for f in os.listdir(out) if f.endswith(".png")])
    pbar=tqdm(total=n, initial=done, desc="imágenes")
    while done<n:
        b=min(batch_size, n-done)
        if seed is not None:
            torch.manual_seed(seed+done)
        kw=sample_kwargs(model, b, done, **sampler)
        x=to_uint8_rgb(diffusion.sample(model, (b, in_ch, 32, 32), device, **kw))
        for img in x.permute(0, 2, 3, 1).cpu().numpy():
            Image.fromarray(img).save(os.path.join(out, f"{done:05d}.png"))
            done+=1
        pbar.update(b)
    pbar.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--out", default=None)
    p.add_argument("--grid", action="store_true", help="guarda una grilla en lugar de PNGs sueltos")
    p.add_argument("--trajectory", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    # fp32 en GPUs sin bf16 nativo (p. ej. la GTX 1080 Ti del servidor), donde fp16 no acelera
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--ddim-steps", type=int, default=None,
                   help="DDIM con S pasos en vez de ancestral")
    p.add_argument("--spacing", choices=["linear", "quadratic"], default="linear",
                   help="secuencia de pasos de DDIM")
    p.add_argument("--guidance", type=float, default=0.0,
                   help="peso w de la guía sin clasificador")
    args=p.parse_args()
    if args.spacing!="linear" and args.ddim_steps is None:
        p.error("--spacing solo aplica con --ddim-steps")

    device="cuda" if torch.cuda.is_available() else "cpu"
    amp=autocast_dtype(device, args.precision)
    torch.manual_seed(args.seed)
    model, diffusion, ck=load_model(args.ckpt, device)
    # fp16 en la red acelera el muestreo; las cuentas del proceso inverso siguen en fp32
    with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
        run(args, model, diffusion, ck, device)


def run(args, model, diffusion, ck, device):
    run_dir=os.path.dirname(args.ckpt)
    in_ch=ck["config"]["in_ch"]
    sampler={"ddim_steps": args.ddim_steps, "ddim_spacing": args.spacing, "guidance": args.guidance}
    print(f"checkpoint del paso {ck['step']}")

    if args.trajectory:
        _, traj=diffusion.sample(model, (8, in_ch, 32, 32), device, trajectory_every=100,
                                 progress=True, **sample_kwargs(model, 8, **sampler))
        path=args.out or os.path.join(run_dir, "trajectory.png")
        save_trajectory(traj, path)
        print(f"guardado {path}")
        return

    if args.grid:
        x=diffusion.sample(model, (args.n, in_ch, 32, 32), device, progress=True,
                           **sample_kwargs(model, args.n, **sampler))
        path=args.out or os.path.join(run_dir, "grid.png")
        # en un modelo condicionado cada columna es una clase
        save_grid(x, path, nrow=model.num_classes or 8)
        print(f"guardado {path}")
        return

    out=args.out or os.path.join(run_dir, "fid_samples")
    write_folder(model, diffusion, in_ch, device, out, args.n, args.batch_size, **sampler)


if __name__=="__main__":
    main()
