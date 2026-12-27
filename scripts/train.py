"""Entrenamiento de DDPM (Algoritmo 1 del paper) con checkpoints reanudables.

Ejemplos:
    python -m scripts.train --dataset fashion --steps 30000
    python -m scripts.train --dataset cifar10 --steps 100000          # 4-8 h en una T4
    python -m scripts.train --dataset cifar10 --resume                # continúa desde runs/cifar10/last.pt
    python -m scripts.train --dataset cifar10 --cond                  # condicionado por clase, en runs/cifar10_cond
"""
import argparse
import csv
import os
import time

import torch
from torch.utils.data import DataLoader

from ddpm.data import CLASSES, CONFIGS, get_dataset
from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import UNet, count_params
from ddpm.utils import EMA, autocast_dtype, drop_labels, save_grid


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(CONFIGS), required=True)
    p.add_argument("--out", default=None, help="carpeta del run (por defecto runs/<dataset>)")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
    p.add_argument("--ch", type=int, default=None, help="sobrescribe el ancho base de la U-Net")
    p.add_argument("--cond", action="store_true", help="condicionar por clase (guía sin clasificador)")
    p.add_argument("--p-uncond", type=float, default=None,
                   help="probabilidad de descartar la etiqueta con --cond (por defecto 0.1)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--ckpt-every", type=int, default=5000)
    p.add_argument("--keep-every", type=int, default=0,
                   help="además conserva ckpt_<paso>.pt cada N pasos")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args=p.parse_args()
    if args.p_uncond is not None and not args.cond:
        p.error("--p-uncond solo tiene sentido con --cond")
    if args.cond and args.p_uncond is None:
        args.p_uncond=0.1
    return args


def infinite(loader):
    while True:
        yield from loader


def main():
    args=parse_args()
    out=args.out or os.path.join("runs", args.dataset+("_cond" if args.cond else ""))
    os.makedirs(out, exist_ok=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype=autocast_dtype(device, args.precision)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark=True

    cfg=dict(CONFIGS[args.dataset])
    if args.ch:
        cfg["ch"]=args.ch
    if args.cond:
        cfg["num_classes"]=len(CLASSES[args.dataset])
    model=UNet(**cfg).to(device)
    ema=EMA(model, args.ema_decay)
    diffusion=GaussianDiffusion(args.T, args.schedule, device=device)
    opt=torch.optim.Adam(model.parameters(), lr=args.lr)
    # solo fp16 necesita escalar la loss para que los gradientes chicos no se vuelvan cero
    scaler=torch.amp.GradScaler("cuda", enabled=amp_dtype==torch.float16)
    step=0

    ckpt_path=os.path.join(out, "last.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck=torch.load(ckpt_path, map_location=device)
        if (ck["args"].get("cond", False), ck["args"].get("p_uncond"))!=(args.cond, args.p_uncond):
            raise SystemExit("el checkpoint se entrenó con otro --cond/--p-uncond")
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        if ck["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        step=ck["step"]
        print(f"reanudando desde el paso {step}")

    print(f"dispositivo={device} precisión={amp_dtype or torch.float32} "
          f"parámetros={count_params(model)/1e6:.2f}M")

    loader=DataLoader(get_dataset(args.dataset), batch_size=args.batch_size, shuffle=True,
                      num_workers=args.workers, drop_last=True, pin_memory=device=="cuda",
                      persistent_workers=args.workers>0)
    data=infinite(loader)

    def save_ckpt(path):
        torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(),
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "config": cfg, "args": vars(args)}, path+".tmp")
        os.replace(path+".tmp", path)  # escritura atómica: un corte de sesión no lo corrompe

    log_file=open(os.path.join(out, "loss.csv"), "a", newline="")
    log=csv.writer(log_file)
    if step==0:
        log.writerow(["step", "loss", "lr", "seconds"])

    model.train()
    running, t0=0.0, time.time()
    while step<args.steps:
        x0, y=next(data)
        x0=x0.to(device, non_blocking=True)
        kwargs={}
        if args.cond:
            kwargs["y"]=drop_labels(y.to(device, non_blocking=True), args.p_uncond, model.null_label)

        lr=args.lr*min(1.0, (step+1)/args.warmup)  # warmup lineal como en el paper
        for g in opt.param_groups:
            g["lr"]=lr

        with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.float32,
                            enabled=amp_dtype is not None):
            loss=diffusion.training_loss(model, x0, **kwargs)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        step+=1
        ema.update(model, step)

        running+=loss.item()
        if step%args.log_every==0:
            elapsed=time.time()-t0
            avg=running/args.log_every
            log.writerow([step, f"{avg:.5f}", f"{lr:.2e}", f"{elapsed:.1f}"])
            log_file.flush()
            print(f"paso {step:>7} | loss {avg:.4f} | {args.log_every/elapsed:.1f} it/s")
            running, t0=0.0, time.time()

        if step%args.sample_every==0 or step==args.steps:
            n_ch=cfg["in_ch"]
            # en el condicionado, cada columna de la grilla es una clase
            n=8*model.num_classes if args.cond else 64
            y_s={"y": torch.arange(n, device=device)%model.num_classes} if args.cond else {}
            x=diffusion.sample(ema.model, (n, n_ch, 32, 32), device, **y_s)
            save_grid(x, os.path.join(out, "samples", f"{step:07d}.png"),
                      nrow=model.num_classes if args.cond else 8)

        if step%args.ckpt_every==0 or step==args.steps:
            save_ckpt(ckpt_path)

        if args.keep_every and step%args.keep_every==0:
            save_ckpt(os.path.join(out, f"ckpt_{step:07d}.pt"))

    log_file.close()
    print("listo")


if __name__=="__main__":
    main()
