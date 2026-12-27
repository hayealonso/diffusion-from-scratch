"""Barridos de FID e IS según los pasos de DDIM y según el peso w de la guía.

    python -m scripts.sweeps ddim --ckpt runs/cifar10/last.pt --steps 10,25,50,100,1000
    python -m scripts.sweeps ddim --ckpt runs/cifar10/last.pt --steps 10,25,50 --spacing quadratic
    python -m scripts.sweeps guidance --ckpt runs/cifar10_cond/last.pt --w 0,0.25,0.5,1,2

Para cada configuración genera n imágenes en <run>/<nombre>/, calcula el FID contra train (como
evaluation/fid.py) y el IS si es CIFAR-10, y agrega una fila a <run>/<barrido>.csv. La guía cambia
diversidad por calidad: el IS sube con w y el FID termina empeorando, así que hacen falta ambos.
Si se corta, al relanzar continúa: las carpetas a medias se completan y las configuraciones ya
medidas se saltan. También guarda una grilla por configuración con la misma semilla.
"""
import argparse
import csv
import os
import time

import torch

from ddpm.utils import autocast_dtype, save_grid
from evaluation.fid import folder_stats, frechet_distance, inception_score, real_stats
from scripts.sample import load_model, sample_kwargs, write_folder


def configs(args):
    if args.sweep=="ddim":
        # la secuencia lineal conserva los nombres ddim10, ddim25... del barrido principal
        prefix="ddim" if args.spacing=="linear" else "ddimq"
        return [(f"{prefix}{s}", {"ddim_steps": s, "ddim_spacing": args.spacing, "guidance": 0.0})
                for s in args.steps]
    return [(f"w{w:g}", {"ddim_steps": args.ddim_steps, "ddim_spacing": args.spacing, "guidance": w})
            for w in args.w]


def measured(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {row["config"] for row in csv.DictReader(f)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("sweep", choices=["ddim", "guidance"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--steps", type=lambda s: [int(v) for v in s.split(",")],
                   default=[10, 25, 50, 100, 1000])
    p.add_argument("--w", type=lambda s: [float(v) for v in s.split(",")],
                   default=[0, 0.25, 0.5, 1, 2])
    p.add_argument("--spacing", choices=["linear", "quadratic"], default="linear",
                   help="secuencia de pasos de DDIM")
    p.add_argument("--ddim-steps", type=int, default=50, help="pasos de DDIM del barrido de guía")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=500,
                   help="imágenes por batch; el barrido de guía usa la mitad porque la red ve 2B")
    p.add_argument("--seed", type=int, default=0)
    # fp32 en GPUs sin bf16 nativo (p. ej. la GTX 1080 Ti del servidor), donde fp16 no acelera
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args=p.parse_args()

    device="cuda" if torch.cuda.is_available() else "cpu"
    amp=autocast_dtype(device, args.precision)
    model, diffusion, ck=load_model(args.ckpt, device)
    run_dir=os.path.dirname(args.ckpt)
    in_ch=ck["config"]["in_ch"]
    dataset=ck["args"]["dataset"]
    # cada secuencia en su propio CSV, para no mezclar curvas con los mismos pasos
    suffix="" if args.spacing=="linear" else f"_{args.spacing}"
    results=os.path.join(run_dir, f"{args.sweep}{suffix}.csv")
    done=measured(results)
    mu_r, sigma_r=real_stats(dataset)
    # todo el barrido de guía con el mismo batch, para que cada w parta del mismo ruido
    batch_size=args.batch_size//2 if args.sweep=="guidance" else args.batch_size
    print(f"checkpoint del paso {ck['step']}, {dataset}")

    for name, sampler in configs(args):
        if name in done:
            print(f"{name}: ya medido, se salta")
            continue
        with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
            torch.manual_seed(args.seed)
            n_grid=8*(model.num_classes or 8)
            x=diffusion.sample(model, (n_grid, in_ch, 32, 32), device,
                               **sample_kwargs(model, n_grid, **sampler))
            save_grid(x, os.path.join(run_dir, "grids", f"{args.sweep}_{name}.png"),
                      nrow=model.num_classes or 8)
            folder=os.path.join(run_dir, f"fid_{name}")
            fresh=not os.path.isdir(folder) or not os.listdir(folder)
            start=time.time()
            write_folder(model, diffusion, in_ch, device, folder, args.n, batch_size, args.seed,
                         **sampler)
            # el tiempo solo vale si la carpeta se generó entera en esta corrida
            minutes=f"{(time.time()-start)/60:.1f}" if fresh else ""
        (mu_g, sigma_g), n=folder_stats(folder)
        fid=frechet_distance(mu_g, sigma_g, mu_r, sigma_r)
        # IS usa las clases de ImageNet, así que solo tiene sentido en CIFAR-10
        is_mean, is_std=inception_score(folder) if dataset=="cifar10" else (float("nan"),)*2
        print(f"{name}: FID {fid:.2f}, IS {is_mean:.2f} ± {is_std:.2f} ({n} muestras, "
              f"{minutes or '?'} min de muestreo)")
        new=not os.path.exists(results)
        with open(results, "a", newline="") as f:
            w=csv.writer(f)
            if new:
                w.writerow(["config", "ddim_steps", "guidance", "n", "fid", "is_mean", "is_std",
                            "minutes", "ckpt_step"])
            w.writerow([name, sampler["ddim_steps"] or diffusion.T, sampler["guidance"], n,
                        f"{fid:.3f}", f"{is_mean:.3f}", f"{is_std:.3f}", minutes, ck["step"]])


if __name__=="__main__":
    main()
