"""Precision, recall, density y coverage de carpetas de muestras, en el espacio de Inception-v3.

    python -m evaluation.prdc --dataset cifar10 --out runs/prdc_cifar10.csv runs/cifar10_cond/fid_w*

El FID mezcla fidelidad y diversidad en un solo número. Estas métricas las separan, usando bolas
alrededor de cada punto con radio igual a la distancia a su k-ésimo vecino:

    precision   fracción de generadas que cae dentro de alguna bola real (fidelidad)
    recall      fracción de reales que cae dentro de alguna bola generada (diversidad)
    density     como precision, pero cuenta en cuántas bolas reales cae cada generada
    coverage    fracción de reales cuyo vecino generado más cercano cae dentro de su bola

Precision y recall son de Kynkäänniemi et al. (2019), con k = 3; density y coverage, de Naeem
et al. (2020), con k = 5. La referencia son las primeras 10.000 imágenes de train, las mismas
features de Inception que usa el FID (evaluation/fid.py).
"""
import argparse
import csv
import os

import numpy as np
import torch

from evaluation.fid import export_real, folder_features


def kth_radius(x, k, chunk=2000):
    """Distancia de cada punto de x a su k-ésimo vecino en x (sin contarse a sí mismo)."""
    return torch.cat([torch.cdist(x[i:i+chunk], x).kthvalue(k+1, dim=1).values
                      for i in range(0, len(x), chunk)])


def inside_counts(a, b, radius_b, chunk=2000):
    """Para cada punto de a, en cuántas bolas de b cae, y si cae en la bola de su vecino más
    cercano en b."""
    counts, nearest_in=[], []
    for i in range(0, len(a), chunk):
        d=torch.cdist(a[i:i+chunk], b)
        counts.append((d<=radius_b).sum(1))
        j=d.argmin(1)
        nearest_in.append(d.gather(1, j[:, None])[:, 0]<=radius_b[j])
    return torch.cat(counts), torch.cat(nearest_in)


def prdc(real, fake, k_pr=3, k_dc=5):
    real, fake=real.float(), fake.float()
    r_real3, r_fake3, r_real5=kth_radius(real, k_pr), kth_radius(fake, k_pr), kth_radius(real, k_dc)
    precision=(inside_counts(fake, real, r_real3)[0]>0).float().mean()
    recall=(inside_counts(real, fake, r_fake3)[0]>0).float().mean()
    counts5, _=inside_counts(fake, real, r_real5)
    _, covered=inside_counts(real, fake, r_real5)
    return {"precision": precision.item(), "recall": recall.item(),
            "density": (counts5.float().sum()/(k_dc*len(fake))).item(),
            "coverage": covered.float().mean().item()}


def real_features(dataset, n):
    cache=os.path.join("data", f"real_{dataset}_feats{n}.npy")
    if not os.path.exists(cache):
        np.save(cache, folder_features(export_real(dataset, os.path.join("data", f"real_{dataset}")),
                                       limit=n).astype(np.float32))
    return np.load(cache)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folders", nargs="+")
    p.add_argument("--dataset", choices=["fashion", "cifar10"], required=True)
    p.add_argument("--n", type=int, default=10000, help="imágenes por conjunto")
    p.add_argument("--out", required=True, help="CSV al que se agregan las filas")
    args=p.parse_args()

    device="cuda" if torch.cuda.is_available() else "cpu"
    real=torch.from_numpy(real_features(args.dataset, args.n)).to(device)
    new=not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w=csv.DictWriter(f, fieldnames=["folder", "n", "precision", "recall", "density",
                                        "coverage"])
        if new:
            w.writeheader()
        for folder in args.folders:
            fake=torch.from_numpy(folder_features(folder, limit=args.n)).to(device)
            m=prdc(real, fake)
            print(folder, " ".join(f"{k} {v:.3f}" for k, v in m.items()))
            w.writerow({"folder": folder.replace(os.sep, "/"), "n": len(fake),
                        **{k: f"{v:.4f}" for k, v in m.items()}})
            f.flush()


if __name__=="__main__":
    main()
