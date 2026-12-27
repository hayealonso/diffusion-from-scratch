import torchvision.transforms as T
from torchvision import datasets

# Configuraciones de modelo reducido por dataset. El paper (CIFAR-10) usa ch=128, 35,7M parámetros.
CONFIGS={
    "fashion": dict(in_ch=1, ch=64, ch_mult=(1, 2, 2), num_res_blocks=2,
                    attn_resolutions=(16,), dropout=0.1),
    "cifar10": dict(in_ch=3, ch=64, ch_mult=(1, 2, 2, 2), num_res_blocks=2,
                    attn_resolutions=(16,), dropout=0.1),
}

CLASSES={
    "fashion": ["camiseta", "pantalón", "suéter", "vestido", "abrigo",
                "sandalia", "camisa", "zapatilla", "bolso", "bota"],
    "cifar10": ["avión", "auto", "pájaro", "gato", "ciervo",
                "perro", "rana", "caballo", "barco", "camión"],
}


def get_dataset(name, root="data", train=True, augment=True):
    """Imágenes de 32x32 escaladas a [-1, 1].

    Fashion-MNIST (28x28) se rellena con 2 píxeles de fondo para llegar a 32x32 y poder bajar
    de resolución tres veces. CIFAR-10 usa volteo horizontal aleatorio como en el paper.
    """
    to_pm1=[T.ToTensor(), T.Normalize([0.5], [0.5])]
    if name=="fashion":
        tf=T.Compose([T.Pad(2), *to_pm1])
        return datasets.FashionMNIST(root, train=train, download=True, transform=tf)
    if name=="cifar10":
        flip=[T.RandomHorizontalFlip()] if (train and augment) else []
        tf=T.Compose([*flip, *to_pm1])
        return datasets.CIFAR10(root, train=train, download=True, transform=tf)
    raise ValueError(f"dataset desconocido: {name}")
