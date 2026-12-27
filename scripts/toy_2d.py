"""Demo 2D de DDPM, DDIM y guía sin clasificador sobre la forma del UMAP de Fashion-MNIST.

    python -m scripts.toy_2d

Los datos son las coordenadas UMAP de las activaciones de Inception de 5.000 imágenes reales de
Fashion-MNIST escaladas a [-1, 1], con su clase.
Sobre esos puntos se entrena un MLP condicionado con el mismo proceso de difusión del proyecto
(GaussianDiffusion, T=1000, descarte de etiqueta 0,1) y se animan las trayectorias de muestreo:

    outputs/toy_2d/ddpm_vs_ddim.gif   mismo ruido inicial, DDPM de 1.000 pasos contra DDIM de 50
    outputs/toy_2d/guidance.gif       DDIM de 50 pasos con w = 0, 1 y 4
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.animation import FuncAnimation, PillowWriter

from ddpm.data import CLASSES, get_dataset
from ddpm.diffusion import GaussianDiffusion
from ddpm.utils import drop_labels, to_uint8_rgb

OUT="outputs/toy_2d"
CACHE="data/umap2d_fashion.npz"
INK_2="#52514e"
CLASS_COLORS=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
              "#52514e", "#9a7b4f"]
N_REAL=5000


def umap_points():
    """Coordenadas UMAP de reales de Fashion-MNIST escaladas a [-1,6, 1,6]; se guardan en caché.

    La escala se acerca a la del ruido N(0, I) para que los grupos se vean grandes en la animación.
    """
    if os.path.exists(CACHE):
        z=np.load(CACHE)
        return 1.6*z["xy"]/np.abs(z["xy"]).max(), z["labels"]
    import umap
    from evaluation.fid import inception_features

    ds=get_dataset("fashion", train=True, augment=False)
    idx=np.random.default_rng(0).choice(len(ds), N_REAL, replace=False)
    imgs=to_uint8_rgb(torch.stack([ds[i][0] for i in idx]))
    feats=np.concatenate([inception_features(b) for b in imgs.split(250)])
    xy=umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=0).fit_transform(feats)
    xy=xy-(xy.max(0)+xy.min(0))/2
    xy=0.9*xy/np.abs(xy).max()
    labels=np.array(ds.targets)[idx]
    np.savez(CACHE, xy=xy.astype(np.float32), labels=labels)
    return (1.6*xy/np.abs(xy).max()).astype(np.float32), labels


class MLP(nn.Module):
    """eps(x_t, t, y) para puntos 2D; la clase num_classes es la etiqueta nula."""

    def __init__(self, num_classes, hidden=256, emb=64):
        super().__init__()
        self.num_classes, self.null_label, self.emb=num_classes, num_classes, emb
        self.t_mlp=nn.Sequential(nn.Linear(emb, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.y_emb=nn.Embedding(num_classes+1, hidden)
        self.inp=nn.Linear(2, hidden)
        self.blocks=nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(4)])
        self.out=nn.Linear(hidden, 2)

    def forward(self, x, t, y=None):
        half=self.emb//2
        freqs=torch.exp(-math.log(10000)*torch.arange(half, device=x.device)/half)
        temb=torch.cat([torch.sin(t[:, None]*freqs), torch.cos(t[:, None]*freqs)], 1)
        if y is None:
            y=torch.full((x.shape[0],), self.null_label, device=x.device, dtype=torch.long)
        h=self.inp(x)+self.t_mlp(temb)+self.y_emb(y)
        for block in self.blocks:
            h=h+block(F.silu(h))
        return self.out(F.silu(h))


def train(xy, labels, device, steps=20000, batch=1024):
    model=MLP(len(CLASSES["fashion"])).to(device)
    diffusion=GaussianDiffusion(1000, "linear", device=device)
    opt=torch.optim.Adam(model.parameters(), lr=1e-3)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    x_all=torch.tensor(xy, device=device)
    y_all=torch.tensor(labels, device=device, dtype=torch.long)
    for step in range(steps):
        i=torch.randint(0, len(x_all), (batch,), device=device)
        loss=diffusion.training_loss(model, x_all[i], y=drop_labels(y_all[i], 0.1, model.null_label))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step%2000==0:
            print(f"paso {step:5d} | loss {loss.item():.4f}")
    return model.eval(), diffusion


@torch.no_grad()
def ddpm_path(model, diffusion, x, every=10, **kw):
    """Muestreo ancestral guardando x_t cada `every` pasos (sin recorte: los puntos no son píxeles)."""
    path=[x.cpu().numpy()]
    for i in range(diffusion.T-1, -1, -1):
        t=torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
        x, _=diffusion.p_sample(model, x, t, clip_x0=False, **kw)
        if i%every==0:
            path.append(x.cpu().numpy())
    return np.stack(path)


@torch.no_grad()
def ddim_path(model, diffusion, x, steps=50, **kw):
    seq=diffusion.ddim_timesteps(steps)[::-1]
    path=[x.cpu().numpy()]
    for k, i in enumerate(seq):
        t=torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
        x=diffusion.ddim_step(model, x, t, seq[k+1] if k+1<len(seq) else -1, clip_x0=False, **kw)
        path.append(x.cpu().numpy())
    return np.stack(path)


def _panel(ax, xy, labels, title):
    ax.scatter(xy[:, 0], xy[:, 1], s=3, c=[CLASS_COLORS[c] for c in labels], alpha=0.12, lw=0)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#d9d8d4")
    ax.set_title(title, loc="left", fontsize=11)


def animate(paths, titles, colors, xy, labels, path, n_frames=110, n_trails=12):
    """Un panel por trayectoria, sincronizados por fracción del proceso; las últimas 15 cuadros
    quedan quietos en el resultado final."""
    fig, axes=plt.subplots(1, len(paths), figsize=(4.4*len(paths), 4.9))
    scats, trails, texts=[], [], []
    for ax, p, title, c in zip(axes, paths, titles, colors):
        _panel(ax, xy, labels, title)
        scats.append(ax.scatter(p[0, :, 0], p[0, :, 1], s=6, c=c, lw=0))
        trails.append([ax.plot([], [], color=INK_2, lw=0.8, alpha=0.7)[0] for _ in range(n_trails)])
        texts.append(ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=9, color=INK_2))
    fig.tight_layout()
    moving=n_frames-15

    def frame(f):
        frac=min(f/(moving-1), 1.0)
        for s, tr, tx, p in zip(scats, trails, texts, paths):
            k=round(frac*(len(p)-1))
            s.set_offsets(p[k])
            for j, line in enumerate(tr):
                line.set_data(p[:k+1, j, 0], p[:k+1, j, 1])
            tx.set_text(f"paso {k} de {len(p)-1}")
        return scats

    FuncAnimation(fig, frame, frames=n_frames, interval=80).save(path, writer=PillowWriter(fps=12))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    xy, labels=umap_points()
    model, diffusion=train(xy, labels, device)
    names=CLASSES["fashion"]

    # DDPM contra DDIM, incondicional, mismo ruido inicial
    x_T=torch.randn(2000, 2, device=device)
    ddpm=ddpm_path(model, diffusion, x_T.clone())
    ddim=ddim_path(model, diffusion, x_T.clone())
    grey=["#52514e"]*len(x_T)
    animate([ddpm, ddim], ["DDPM, 1.000 pasos (estocástico)", "DDIM, 50 pasos (determinista)"],
            [grey, grey], xy, labels, os.path.join(OUT, "ddpm_vs_ddim.gif"))

    # guía: mismas clases y mismo ruido para cada w
    y=torch.arange(2000, device=device)%len(names)
    cols=[CLASS_COLORS[c] for c in y.tolist()]
    paths=[ddim_path(model, diffusion, x_T.clone(), y=y, guidance=w) for w in (0.0, 1.0, 4.0)]
    animate(paths, ["w = 0 (sin guía)", "w = 1", "w = 4"], [cols]*3, xy, labels,
            os.path.join(OUT, "guidance.gif"))

    # cuadros finales en PNG
    fig, axes=plt.subplots(1, 3, figsize=(13.2, 4.9))
    for ax, p, w in zip(axes, paths, (0, 1, 4)):
        _panel(ax, xy, labels, f"w = {w}")
        ax.scatter(p[-1, :, 0], p[-1, :, 1], s=5, c=cols, lw=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "guidance_final.png"), dpi=150)
    plt.close(fig)
    print(f"listo: {OUT}/")


if __name__=="__main__":
    main()
