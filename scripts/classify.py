"""Inyección de imágenes generadas a un clasificador entrenado con pocas reales.

    python -m scripts.classify --gen data/gen_w1 --n-real 100 --n-gen 0,10,100,200,500,1000

Se fija un conjunto pequeño de n reales por clase y se le agregan g generadas por clase, de 0 (la
red base, solo reales) a 1.000. Cada combinación (n, g, semilla) se entrena desde cero y se evalúa
en el test completo de CIFAR-10 (10.000 imágenes) con accuracy, F1 macro y accuracy por clase.
Las g generadas son siempre las primeras 10·g de la carpeta, así que cada conjunto contiene al
anterior. Cada época se muestrea uniforme sobre reales y generadas juntas.

El clasificador es un ResNet-18 preentrenado en ImageNet (torchvision), con la última capa cambiada
a 10 clases y ajustado entero con Adam (lr 1e-4) y early stopping por la loss de validación con
paciencia 7. Las imágenes se agrandan en la GPU a --img-size antes de la red y se normalizan con
las estadísticas de ImageNet. Las épocas son de tamaño fijo, porque con 100 imágenes por clase una
época sería un par de batches.

La validación son --n-val imágenes reales por clase sacadas de train y disjuntas de las de
entrenamiento, iguales en todas las configuraciones. Las generadas llevan la etiqueta
índice % 10, que es como scripts.sample.write_folder reparte las clases.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, RandomSampler, Subset
from torchvision import datasets, models
from torchvision.transforms import v2

IMAGENET_MEAN, IMAGENET_STD=[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
NUM_CLASSES=10


def make_transforms(mean, std):
    """Aumento de datos: volteo horizontal y jitter de color."""
    tail=[v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)]
    train=v2.Compose([v2.RandomHorizontalFlip(p=0.5),
                      v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1), *tail])
    return train, v2.Compose(tail)


class PretrainedResNet(nn.Module):
    """ResNet-18 con pesos de ImageNet y una capa final nueva de num_classes salidas."""

    def __init__(self, num_classes=10, size=224, weights="IMAGENET1K_V1"):
        super().__init__()
        self.net=models.resnet18(weights=weights)
        self.net.fc=nn.Linear(self.net.fc.in_features, num_classes)
        self.size=size

    def forward(self, x):
        # agrandar en la GPU: con 32x32 la red termina en un mapa de 1x1 y pierde lo preentrenado
        return self.net(F.interpolate(x, size=self.size, mode="bilinear", align_corners=False))


class FolderDataset(Dataset):
    """PNGs numerados de scripts.sample.write_folder; la clase de la imagen i es i % 10."""

    def __init__(self, folder, transform):
        self.paths=sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".png"))
        self.transform=transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), i%NUM_CLASSES


def split_real(targets, n_real, n_val, seed):
    """Índices de n_real por clase para entrenar y n_val por clase para validar, disjuntos.

    La validación no depende de n_real ni de la semilla, así todas las configuraciones se eligen
    con el mismo criterio.
    """
    targets=np.asarray(targets)
    val, pool={}, {}
    rng_val=np.random.default_rng(12345)
    for c in range(NUM_CLASSES):
        idx=rng_val.permutation(np.flatnonzero(targets==c))
        val[c], pool[c]=idx[:n_val], idx[n_val:]
    rng=np.random.default_rng(seed)
    train=np.concatenate([rng.permutation(pool[c])[:n_real] for c in range(NUM_CLASSES)])
    return train, np.concatenate(list(val.values()))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training=optimizer is not None
    model.train(training)
    total_loss, correct, n=0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y=x.to(device), y.to(device)
            out=model(x)
            loss=criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss+=loss.item()*x.size(0)
            correct+=(out.argmax(1)==y).sum().item()
            n+=x.size(0)
    return total_loss/n, correct/n


@torch.no_grad()
def test_metrics(model, loader, device):
    """Accuracy, F1 macro y accuracy por clase en el conjunto de test."""
    model.eval()
    conf=np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for x, y in loader:
        pred=model(x.to(device)).argmax(1).cpu().numpy()
        np.add.at(conf, (y.numpy(), pred), 1)
    tp=np.diag(conf).astype(float)
    recall=tp/conf.sum(1)
    precision=np.divide(tp, conf.sum(0), out=np.zeros_like(tp), where=conf.sum(0)>0)
    f1=np.divide(2*precision*recall, precision+recall, out=np.zeros_like(tp),
                 where=precision+recall>0)
    return {"test_acc": tp.sum()/conf.sum(), "test_f1": f1.mean(),
            "class_acc": ";".join(f"{r:.4f}" for r in recall)}


def train_eval(train_ds, val_ds, test_ds, args, seed, device):
    torch.manual_seed(seed)
    model=PretrainedResNet(size=args.img_size).to(device)
    criterion=nn.CrossEntropyLoss()
    opt=torch.optim.Adam(model.parameters(), lr=args.lr)
    sampler=RandomSampler(train_ds, replacement=True, num_samples=args.epoch_size)
    # workers persistentes: si no, cada época vuelve a lanzar los procesos de carga
    kw=dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device=="cuda",
            persistent_workers=args.workers>0)
    train_loader=DataLoader(train_ds, sampler=sampler, **kw)
    val_loader=DataLoader(val_ds, shuffle=False, **kw)
    best, best_state, best_epoch, wait=float("inf"), None, 0, 0
    history=[]
    for epoch in range(1, args.epochs+1):
        tl, ta=run_epoch(model, train_loader, criterion, device, opt)
        vl, va=run_epoch(model, val_loader, criterion, device)
        history.append((epoch, tl, ta, vl, va))
        if vl<best-1e-4:
            best, best_epoch, wait=vl, epoch, 0
            best_state={k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait+=1
            if wait>=args.patience:
                break
    if best_state is not None:  # None solo si la loss de validación fue NaN desde el inicio
        model.load_state_dict(best_state)
    _, val_acc=run_epoch(model, val_loader, criterion, device)
    test_loader=DataLoader(test_ds, shuffle=False, batch_size=args.batch_size,
                           num_workers=args.workers, pin_memory=device=="cuda")
    return {"best_epoch": best_epoch, "epochs_run": len(history), "val_loss": best,
            "val_acc": val_acc, **test_metrics(model, test_loader, device)}, history


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {(r["n_real"], r["n_gen"], r["seed"]) for r in csv.DictReader(f)}


def main():
    p=argparse.ArgumentParser()
    ints=lambda s: [int(v) for v in s.split(",")]
    p.add_argument("--gen", required=True, 
                   help="carpeta de PNGs generados (p. ej. runs/cifar10_cond/fid_w1)")
    p.add_argument("--n-real", type=ints, default=[100], help="reales por clase")
    p.add_argument("--n-gen", type=ints, default=[0, 10, 100, 200, 500, 1000],
                   help="generadas por clase que se inyectan")
    p.add_argument("--seeds", type=ints, default=[0, 1, 2])
    p.add_argument("--n-val", type=int, default=100, help="reales por clase para validación")
    p.add_argument("--out", default="runs/classify")
    p.add_argument("--img-size", type=int, default=224, help="lado al que se agrandan las imágenes")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--epoch-size", type=int, default=5000, help="imágenes muestreadas por época")
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    args=p.parse_args()

    device="cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    results=os.path.join(args.out, "results.csv")
    done=done_keys(results)
    PretrainedResNet()  # baja los pesos de ImageNet antes de empezar, no a mitad de la cola
    tf_train, tf_eval=make_transforms(IMAGENET_MEAN, IMAGENET_STD)
    train_aug=datasets.CIFAR10("data", train=True, download=True, transform=tf_train)
    train_eval_ds=datasets.CIFAR10("data", train=True, download=True, transform=tf_eval)
    test_ds=datasets.CIFAR10("data", train=False, download=True, transform=tf_eval)
    gen_ds=FolderDataset(args.gen, tf_train)
    print(f"{len(gen_ds)} generadas en {args.gen}, test {len(test_ds)}")

    if max(args.n_gen)*NUM_CLASSES>len(gen_ds):
        raise SystemExit(f"{args.gen} tiene {len(gen_ds)} imágenes; faltan para --n-gen")

    for n in args.n_real:
        for g in args.n_gen:
            for seed in args.seeds:
                if (str(n), str(g), str(seed)) in done:
                    continue
                train_idx, val_idx=split_real(train_aug.targets, n, args.n_val, seed)
                train_ds=ConcatDataset([Subset(train_aug, train_idx),
                                        Subset(gen_ds, range(g*NUM_CLASSES))])
                start=time.time()
                r, history=train_eval(train_ds, Subset(train_eval_ds, val_idx), test_ds, args,
                                      seed, device)
                r.update(n_real=n, n_gen=g, seed=seed, n_train=len(train_ds),
                         minutes=f"{(time.time()-start)/60:.1f}")
                print(f"n={n:4d} g={g:4d} seed={seed}: test {r['test_acc']:.3f} "
                      f"F1 {r['test_f1']:.3f} (val {r['val_acc']:.3f}, "
                      f"mejor época {r['best_epoch']}/{r['epochs_run']})")
                new=not os.path.exists(results)
                with open(results, "a", newline="") as f:
                    w=csv.DictWriter(f, fieldnames=["n_real", "n_gen", "seed", "n_train",
                                                    "test_acc", "test_f1", "class_acc", "val_acc",
                                                    "val_loss", "best_epoch", "epochs_run",
                                                    "minutes"])
                    if new:
                        w.writeheader()
                    w.writerow(r)
                hist=os.path.join(args.out, f"history_n{n}_g{g}_s{seed}.csv")
                with open(hist, "w", newline="") as f:
                    csv.writer(f).writerows([("epoch", "train_loss", "train_acc", "val_loss",
                                              "val_acc"), *history])

if __name__=="__main__":
    main()
