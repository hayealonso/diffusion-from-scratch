"""FID entre una carpeta de muestras y el set de entrenamiento real (como en el paper).

    python -m evaluation.fid --dataset cifar10 --samples runs/cifar10/fid_samples
    python -m evaluation.fid --dataset cifar10 --samples runs/cifar10/fid_samples --check
    python -m evaluation.fid --dataset cifar10 --floor        # piso de referencia: set de test vs train

FID (Heusel et al., 2017): se ajusta una gaussiana a las activaciones de Inception-v3 de cada
conjunto y se mide la distancia de Fréchet (Wasserstein-2) entre ambas:

    FID = ||mu_r - mu_g||^2 + Tr(S_r) + Tr(S_g) - 2 Tr((S_r S_g)^(1/2))

Las estadísticas y la distancia se calculan aquí. De torch-fidelity solo se usa la red
Inception-v3 con los pesos y el redimensionado del FID original de TensorFlow, para que el número
sea comparable con el 3,17 del paper. Con --check se recalcula todo con torch-fidelity para
verificar que coincide.

Las imágenes reales se exportan una vez a data/real_<dataset>/ como PNG de 32x32 en RGB
(Fashion-MNIST se replica a 3 canales), para que reales y generadas pasen por el mismo
preprocesamiento.
"""
import argparse
import os

import numpy as np
import torch
import torch_fidelity
from PIL import Image
from scipy import linalg
from tqdm import tqdm

from ddpm.data import get_dataset
from ddpm.utils import to_uint8_rgb


def gaussian_stats(features):
    """Media y covarianza de las activaciones (N, 2048), en float64."""
    features=np.asarray(features, dtype=np.float64)
    return features.mean(axis=0), np.cov(features, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Distancia de Fréchet entre N(mu1, sigma1) y N(mu2, sigma2)."""
    diff=mu1-mu2
    covmean=linalg.sqrtm(sigma1@sigma2)
    if not np.isfinite(covmean).all():
        # producto casi singular (pocas muestras): se regulariza la diagonal
        offset=np.eye(sigma1.shape[0])*eps
        covmean=linalg.sqrtm((sigma1+offset)@(sigma2+offset))
    # sqrtm puede devolver una parte imaginaria minúscula por error numérico
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"parte imaginaria grande: {np.abs(covmean.imag).max()}")
        covmean=covmean.real
    return float(diff@diff+np.trace(sigma1)+np.trace(sigma2)-2*np.trace(covmean))


_inception=None


@torch.no_grad()
def inception_features(x):
    """Activaciones del pool final (2048) de Inception-v3 para un batch uint8 (B, 3, H, W)."""
    global _inception
    device="cuda" if torch.cuda.is_available() else "cpu"
    if _inception is None:
        _inception=torch_fidelity.FeatureExtractorInceptionV3("inception-v3-compat", ["2048"])
        _inception=_inception.to(device).eval()
    return _inception(x.to(device))[0].double().cpu().numpy()


def folder_features(folder, limit=None, batch_size=250):
    """Activaciones de Inception para los PNG de una carpeta (los primeros `limit`)."""
    paths=sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".png"))[:limit]
    feats=[]
    for i in tqdm(range(0, len(paths), batch_size), desc=f"Inception {os.path.basename(folder)}"):
        imgs=[np.array(Image.open(p).convert("RGB")) for p in paths[i:i+batch_size]]
        feats.append(inception_features(torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2)))
    return np.concatenate(feats)


def folder_stats(folder):
    feats=folder_features(folder)
    return gaussian_stats(feats), len(feats)


def inception_score(folder):
    """IS de una carpeta con torch-fidelity (10 particiones), igual que en el paper."""
    m=torch_fidelity.calculate_metrics(input1=folder, isc=True, cuda=torch.cuda.is_available(),
                                       verbose=False)
    return m["inception_score_mean"], m["inception_score_std"]


def export_real(dataset, out):
    if os.path.isdir(out) and len(os.listdir(out))>0:
        return out
    os.makedirs(out, exist_ok=True)
    ds=get_dataset(dataset, train=True, augment=False)
    for i in tqdm(range(len(ds)), desc="exportando reales"):
        x, _=ds[i]
        img=to_uint8_rgb(x[None])[0].permute(1, 2, 0).numpy()
        Image.fromarray(img).save(os.path.join(out, f"{i:05d}.png"))
    return out


def real_stats(dataset):
    """Estadísticas del set de entrenamiento, guardadas en caché porque no cambian."""
    cache=os.path.join("data", f"real_{dataset}_stats.npz")
    if os.path.exists(cache):
        s=np.load(cache)
        return s["mu"], s["sigma"]
    (mu, sigma), _=folder_stats(export_real(dataset, os.path.join("data", f"real_{dataset}")))
    np.savez(cache, mu=mu, sigma=sigma)
    return mu, sigma


def test_floor(dataset):
    """FID del set de test (10.000 imágenes reales) contra train: lo que daría un modelo perfecto."""
    ds=get_dataset(dataset, train=False, augment=False)
    feats=[]
    for b, _ in tqdm(torch.utils.data.DataLoader(ds, batch_size=250), desc="Inception test"):
        feats.append(inception_features(to_uint8_rgb(b)))
    mu, sigma=gaussian_stats(np.concatenate(feats))
    return frechet_distance(mu, sigma, *real_stats(dataset)), len(ds)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["fashion", "cifar10"], required=True)
    p.add_argument("--samples", default=None)
    p.add_argument("--floor", action="store_true", help="calcular el piso con el set de test")
    p.add_argument("--check", action="store_true", help="comparar con torch-fidelity e informar IS")
    args=p.parse_args()
    if not args.samples and not args.floor:
        p.error("se necesita --samples o --floor")

    if args.floor:
        fid, n=test_floor(args.dataset)
        print(f"Piso de FID ({n} imágenes de test vs train): {fid:.2f}")
    if not args.samples:
        return

    mu_r, sigma_r=real_stats(args.dataset)
    (mu_g, sigma_g), n=folder_stats(args.samples)
    fid=frechet_distance(mu_g, sigma_g, mu_r, sigma_r)
    print(f"FID ({n} muestras vs train): {fid:.2f}")

    if args.check:
        metrics=torch_fidelity.calculate_metrics(
            input1=args.samples, input2=os.path.join("data", f"real_{args.dataset}"),
            cuda=torch.cuda.is_available(), fid=True, isc=args.dataset=="cifar10",
            verbose=False, cache=True, input2_cache_name=f"real_{args.dataset}_train",
        )
        print(f"FID torch-fidelity: {metrics['frechet_inception_distance']:.2f}")
        if "inception_score_mean" in metrics:
            print(f"IS: {metrics['inception_score_mean']:.2f} ± {metrics['inception_score_std']:.2f}")


if __name__=="__main__":
    main()
