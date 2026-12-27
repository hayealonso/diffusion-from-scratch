"""Demostración en vivo: generación condicionada a la clase que se pida, paso a paso.

    python -m scripts.demo gato
    python -m scripts.demo camion --w 0,1,3,5 --n 6
    python -m scripts.demo 8 --ancestral            # DDPM de 1.000 pasos en vez de DDIM de 50
    python -m scripts.demo perro --compare          # DDIM y DDPM lado a lado desde el mismo ruido

Abre una ventana que se actualiza en cada paso del muestreo: a la izquierda x_t, la imagen ruidosa
que lleva el muestreador; a la derecha x0, la imagen limpia que predice la red en ese paso. Cada
fila es una escala de guía w y todas las filas parten del mismo ruido inicial, así que la única
diferencia entre filas es w. La semilla es al azar en cada corrida (se imprime para repetirla), de
modo que las imágenes son nuevas cada vez.

Con --compare los dos paneles son DDIM y DDPM ancestral, que parten del mismo x_T y avanzan juntos
en t; el título de cada panel suma su tiempo de cómputo.

Al terminar guarda en outputs/demo/ la grilla final y la trayectoria de una muestra por fila (con
--compare, la comparación final).
"""
import argparse
import os
import time
from contextlib import contextmanager

import matplotlib
import numpy as np
import torch
from torchvision.utils import make_grid

from ddpm.data import CLASSES
from ddpm.utils import autocast_dtype
from scripts.sample import load_model

PAD=2


def plain(s):
    return s.lower().translate(str.maketrans("áéíóú", "aeiou"))


def parse_class(name, classes):
    """Índice de la clase a partir de su nombre en español (con o sin tilde) o de su número."""
    if name.isdigit() and int(name)<len(classes):
        return int(name)
    names=[plain(c) for c in classes]
    if plain(name) not in names:
        raise SystemExit(f"clase desconocida: {name}. Opciones: {', '.join(classes)}")
    return names.index(plain(name))


def ddim_seq(diffusion, steps):
    if diffusion.T%steps:
        ok=[s for s in range(5, diffusion.T+1) if diffusion.T%s==0]
        raise SystemExit(f"--steps debe dividir {diffusion.T}: {', '.join(map(str, ok))}")
    return diffusion.ddim_timesteps(steps)[::-1]


def to_grid(x, ncol):
    g=make_grid(x.float().cpu(), nrow=ncol, padding=PAD, pad_value=1)
    return ((g+1)/2).clamp(0, 1).permute(1, 2, 0).numpy()


def row_centers(rows, size):
    return [PAD+r*(size+PAD)+size/2 for r in range(rows)]


@contextmanager
def timed(seconds, key, amp):
    """Suma a seconds[key] el tiempo de cómputo del bloque, que corre con autocast."""
    start=time.perf_counter()
    with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
        yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds[key]+=time.perf_counter()-start


def grid_figure(plt, n, rows, size, ws, header, first):
    width=4+1.4*n
    fig, axes=plt.subplots(1, 2, figsize=(width, 0.9+(width-1)/2*rows/n))
    fig.suptitle(header)
    ims=[ax.imshow(to_grid(img, n), interpolation="nearest") for ax, img in zip(axes, first)]
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks(row_centers(rows, size), [f"w = {v:g}" for v in ws])
    fig.tight_layout()
    return fig, axes, ims


def show_frame(plt, fig, args):
    if args.no_show:
        return
    if not plt.fignum_exists(fig.number):
        raise SystemExit("ventana cerrada; muestreo interrumpido")
    plt.pause(args.delay)


def shared_noise(x, n, rows):
    """El mismo ruido de paso en todas las filas, para que solo w las distinga."""
    return torch.randn(n, *x.shape[1:], device=x.device).repeat(rows, 1, 1, 1)


def run_compare(plt, args, model, diffusion, x, y, w, ws, header, stem, amp):
    """DDIM y DDPM ancestral desde el mismo x_T, avanzando juntos en t.

    Por cada paso de DDIM (de t a t_prev) el ancestral hace todos sus pasos intermedios, así los dos
    paneles muestran siempre el mismo t.
    """
    rows, n=len(ws), args.n
    seq=ddim_seq(diffusion, args.steps)
    ddim, ddpm=x.clone(), x.clone()
    seconds={"ddim": 0.0, "ddpm": 0.0}
    fig, (ax_d, ax_a), (im_d, im_a)=grid_figure(plt, n, rows, x.shape[-1], ws, header, [x, x])
    if not args.no_show:
        plt.ion()
        plt.show()
    t_vec=lambda i: torch.full((rows*n,), i, device=x.device, dtype=torch.long)
    a_from=diffusion.T-1
    for k, i in enumerate(seq):
        t_prev=seq[k+1] if k+1<len(seq) else -1
        with timed(seconds, "ddim", amp):
            ddim=diffusion.ddim_step(model, ddim, t_vec(i), t_prev, guidance=w, y=y)
        with timed(seconds, "ddpm", amp):
            for j in range(a_from, t_prev, -1):
                ddpm, _=diffusion.p_sample(model, ddpm, t_vec(j), guidance=w,
                                           noise=shared_noise(x, n, rows), y=y)
        a_from=t_prev
        im_d.set_data(to_grid(ddim.clamp(-1, 1), n))
        im_a.set_data(to_grid(ddpm.clamp(-1, 1), n))
        ax_d.set_title(f"DDIM: paso {k+1} de {len(seq)}, {seconds['ddim']:.1f} s", fontsize=10)
        ax_a.set_title(f"DDPM: paso {diffusion.T-t_prev-1} de {diffusion.T}, "
                       f"{seconds['ddpm']:.1f} s", fontsize=10)
        show_frame(plt, fig, args)
    print(f"DDIM ({len(seq)} pasos): {seconds['ddim']:.1f} s; DDPM ancestral ({diffusion.T} pasos): "
          f"{seconds['ddpm']:.1f} s de cómputo")
    fig.savefig(stem+"_comparacion.png", dpi=150)
    print(f"figura en {stem}_comparacion.png")


def main():
    p=argparse.ArgumentParser(description="Generación condicionada en vivo, paso a paso.")
    p.add_argument("clase", help="nombre de la clase (p. ej. gato) o su número")
    p.add_argument("--ckpt", default="runs/cifar10_cond/last.pt")
    p.add_argument("--w", default="0,1,3", help="escalas de guía, una fila por valor")
    p.add_argument("--n", type=int, default=4, help="muestras por fila")
    p.add_argument("--steps", type=int, default=50, help="pasos de DDIM")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--ancestral", action="store_true", help="DDPM de 1.000 pasos en vez de DDIM")
    mode.add_argument("--compare", action="store_true", help="DDIM y DDPM lado a lado")
    p.add_argument("--seed", type=int, default=None, help="por defecto una al azar, que se imprime")
    p.add_argument("--delay", type=float, default=0.06, help="segundos por cuadro, para que se vea")
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--out", default="outputs/demo")
    p.add_argument("--no-show", action="store_true", help="solo guardar las figuras, sin ventana")
    args=p.parse_args()
    if args.no_show:  # antes de importar pyplot; Agg no abre ventanas
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device="cuda" if torch.cuda.is_available() else "cpu"
    amp=autocast_dtype(device, args.precision)
    model, diffusion, ck=load_model(args.ckpt, device)
    if model.num_classes is None:
        raise SystemExit(f"{args.ckpt} no es un modelo condicionado (entrenado con --cond)")
    classes=CLASSES[ck["args"]["dataset"]]
    c=parse_class(args.clase, classes)
    ws=[float(v) for v in args.w.split(",")]
    seed=args.seed if args.seed is not None else int(time.time())%100000
    torch.manual_seed(seed)

    rows, n=len(ws), args.n
    size=ck["config"].get("img_size", 32)
    noise=torch.randn(n, ck["config"]["in_ch"], size, size, device=device)
    x=noise.repeat(rows, 1, 1, 1)  # el mismo ruido inicial en cada fila
    y=torch.full((rows*n,), c, device=device, dtype=torch.long)
    w=torch.tensor(ws, device=device).repeat_interleave(n).view(-1, 1, 1, 1)
    # pasada sin medir: el tiempo reportado no incluye el arranque de CUDA
    with torch.no_grad(), torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
        model(x[:1], torch.zeros(1, device=device, dtype=torch.long), y=y[:1])
    os.makedirs(args.out, exist_ok=True)

    if args.compare:
        header=f"Clase pedida: {classes[c]}   ·   DDIM contra DDPM   ·   semilla {seed}"
        stem=os.path.join(args.out, f"{plain(classes[c])}_ddim{args.steps}_s{seed}")
        run_compare(plt, args, model, diffusion, x, y, w, ws, header, stem, amp)
        if not args.no_show:
            plt.ioff()
            plt.show()
        return

    if args.ancestral:
        seq=list(range(diffusion.T-1, -1, -1))
        sampler=f"DDPM ancestral, {len(seq)} pasos"
    else:
        seq=ddim_seq(diffusion, args.steps)
        sampler=f"DDIM, {len(seq)} pasos"
    show_every=max(1, len(seq)//50)  # unos 50 cuadros, también con 1.000 pasos
    # instantáneas por nivel de señal y no por t: con t parejo casi todas serían ruido
    signal=diffusion.alphas_cumprod[seq].sqrt().cpu().numpy()
    keep={seq[int(np.abs(signal-s).argmin())] for s in np.linspace(0.05, 0.98, 7)}

    header=f"Clase pedida: {classes[c]}   ·   {sampler}   ·   semilla {seed}"
    fig, (ax_x, ax_0), (im_x, im_0)=grid_figure(plt, n, rows, size, ws, header,
                                                [x, torch.zeros_like(x)])
    ax_x.set_title("x_t", fontsize=10)
    ax_0.set_title("x0 predicho por la red", fontsize=10)
    if not args.no_show:
        plt.ion()
        plt.show()

    trajectory, seconds=[], {"gpu": 0.0}
    for k, i in enumerate(seq):
        x_in=x
        t=torch.full((rows*n,), i, device=device, dtype=torch.long)
        with timed(seconds, "gpu", amp):
            if args.ancestral:
                x, x0=diffusion.p_sample(model, x, t, guidance=w, noise=shared_noise(x, n, rows), y=y)
            else:
                t_prev=seq[k+1] if k+1<len(seq) else -1
                x, x0=diffusion.ddim_step(model, x, t, t_prev, guidance=w, return_x0=True, y=y)
        if i in keep:
            trajectory.append((f"t = {i}", x_in.clamp(-1, 1).cpu(), x0.cpu()))
        if k%show_every==0 or k==len(seq)-1:
            im_x.set_data(to_grid(x.clamp(-1, 1), n))
            im_0.set_data(to_grid(x0, n))
            ax_x.set_title(f"x_t  (paso {k+1} de {len(seq)}, t = {i})", fontsize=10)
            show_frame(plt, fig, args)
    x=x.clamp(-1, 1)
    trajectory.append(("final", x.cpu(), x.cpu()))
    ax_x.set_title("x_0 final", fontsize=10)
    print(f"{rows*n} imágenes de '{classes[c]}' ({rows} escalas x {n}) en {seconds['gpu']:.1f} s "
          f"de cómputo con {sampler}; semilla {seed}")

    tag="ddpm" if args.ancestral else f"ddim{len(seq)}"
    stem=os.path.join(args.out, f"{plain(classes[c])}_{tag}_s{seed}")
    fig.savefig(stem+"_final.png", dpi=150)

    # dos filas por escala: x_t y el x0 que predice la red
    fig2, axes=plt.subplots(2*rows, len(trajectory),
                            figsize=(1.2*len(trajectory)+1.0, 2.4*rows+0.6), squeeze=False)
    for r in range(rows):
        for j, (label, xt, x0s) in enumerate(trajectory):
            for kind, imgs in enumerate([xt, x0s]):
                ax=axes[2*r+kind][j]
                ax.imshow(to_grid(imgs[r*n:r*n+1], 1), interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if r==0 and kind==0:
                    ax.set_title(label, fontsize=9)
                if j==0:
                    ax.set_ylabel(f"w = {ws[r]:g}\n{'x_t' if kind==0 else 'x0'}", fontsize=9)
    fig2.suptitle(f"Trayectoria de la primera muestra de cada fila: {classes[c]}, {sampler}",
                  fontsize=10)
    fig2.tight_layout()
    fig2.savefig(stem+"_trayectoria.png", dpi=150)
    print(f"figuras en {stem}_final.png y {stem}_trayectoria.png")
    if not args.no_show:
        plt.ioff()
        plt.show()


if __name__=="__main__":
    main()
