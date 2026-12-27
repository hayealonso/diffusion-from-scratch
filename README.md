# Diffusion from Scratch: DDPM, DDIM y Classifier-Free Guidance

Implementación en PyTorch de [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (DDPM), con el muestreo de [DDIM](https://arxiv.org/abs/2010.02502) y [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598) (CFG), entrenada desde cero en CIFAR-10 y Fashion-MNIST a 32×32.

<p align="center">
  <img src="assets/cfg_compare.png" width="760" alt="El mismo ruido inicial sin guía y con guía w = 3, para seis clases de CIFAR-10">
  <br><em>El mismo ruido inicial, sin guía (arriba) y con guía w = 3 (abajo).</em>
</p>

El repositorio incluye:

- **DDPM:** proceso directo, entrenamiento, U-Net y muestreo ancestral de 1.000 pasos.
- **DDIM:** muestreo determinista en 10 a 100 pasos con la misma red, sin reentrenar.
- **CFG:** generación condicionada por clase con una escala de guía `w`.
- **Evaluación:** FID propio, verificado contra `torch-fidelity`, además de IS, KID, precision, recall, density y coverage.
- **Experimentos:** calendario coseno, inpainting y uso de imágenes generadas para entrenar un ResNet-18.
- **Demo:** generación en vivo, paso a paso, de la clase que se pida.

## Resultados

FID con 10.000 muestras contra el set de entrenamiento. El modelo tiene 4 veces menos parámetros que el del paper y se entrenó con 8 veces menos pasos.

| CIFAR-10 | Pasos de muestreo | FID ↓ | IS ↑ |
|---|---|---|---|
| DDPM del paper (35,7 M de parámetros, 800.000 pasos) | 1000 | 3,17 | 9,46 |
| DDPM (9,0 M de parámetros, 100.000 pasos) | 1000 | 12,19 | 8,00 |
| DDIM | 50 | 17,64 | 7,81 |
| DDIM, pasos cuadráticos | 50 | 15,43 | – |
| Condicionado por clase, DDIM sin guía | 50 | 14,47 | 7,96 |
| **Condicionado por clase, DDIM con guía w = 1** | 50 | **10,27** | 8,59 |

En Fashion-MNIST, con 30.000 pasos de entrenamiento, el FID es 5,54. Dos conjuntos de imágenes reales de CIFAR-10 (test contra train) dan un FID de 3,15.

<p align="center">
  <img src="assets/cifar10_por_clase.png" width="520" alt="Muestras del modelo incondicional de CIFAR-10">
  <br><em>Muestras del modelo incondicional de CIFAR-10, agrupadas por clase con sus vecinos reales más cercanos.</em>
</p>

## Estructura

```
diffusion-from-scratch/
├── ddpm/                 # el modelo
│   ├── diffusion.py      # calendarios de ruido, loss, muestreo DDPM y DDIM, guía
│   ├── unet.py           # U-Net con atención y embeddings de tiempo y clase
│   ├── data.py           # datasets y configuración de cada modelo
│   └── utils.py          # EMA, grillas, precisión numérica
├── scripts/              # todo lo que se ejecuta
│   ├── train.py          # entrenamiento
│   ├── sample.py         # generación de muestras
│   ├── demo.py           # demo en vivo
│   ├── sweeps.py         # FID e IS según los pasos de DDIM y la escala de guía
│   ├── inpaint.py        # inpainting con el modelo incondicional
│   ├── classify.py       # ResNet-18 entrenado con imágenes reales y generadas
│   └── toy_2d.py         # animaciones en 2D
├── evaluation/
│   ├── fid.py            # FID e IS
│   └── prdc.py           # precision, recall, density y coverage
├── tests/                # chequeos contra diffusers y torch-fidelity
└── assets/               # imágenes de este README
```

## Instalación

```bash
git clone https://github.com/hayealonso/diffusion-from-scratch.git
cd diffusion-from-scratch
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Los datasets se descargan solos en `data/`. Los comandos se ejecutan desde la raíz del repositorio. No se incluyen modelos entrenados, así que hay que entrenar antes de generar.

## Uso

### Entrenamiento

```bash
python -m scripts.train --dataset fashion --steps 30000           # 2,6 h en una RTX 4050 de laptop
python -m scripts.train --dataset cifar10 --steps 100000          # 8,3 h
python -m scripts.train --dataset cifar10 --steps 100000 --cond   # por clase, para usar guía
```

Cada corrida se guarda en `runs/<nombre>/` y se puede retomar con `--resume`. En GPUs sin bfloat16, agrega `--precision fp32`.

### Muestreo

```bash
python -m scripts.sample runs/cifar10/last.pt --grid                          # DDPM, 1.000 pasos
python -m scripts.sample runs/cifar10/last.pt --grid --ddim-steps 50          # DDIM
python -m scripts.sample runs/cifar10_cond/last.pt --grid --ddim-steps 50 --guidance 1
```

### Demo

```bash
python -m scripts.demo gato                 # tres escalas de guía desde el mismo ruido
python -m scripts.demo perro --compare      # DDIM y DDPM lado a lado
```

Muestra en cada paso la imagen ruidosa y la imagen limpia que predice la red. Necesita el modelo condicionado, en `runs/cifar10_cond/last.pt`.

### Evaluación

```bash
python -m scripts.sample runs/cifar10/last.pt --n 10000           # 10.000 imágenes, ~2,3 h con DDPM
python -m evaluation.fid --dataset cifar10 --samples runs/cifar10/fid_samples --check
python -m pytest tests -q
```

## Cómo funciona

**DDPM.** Se agrega ruido gaussiano a una imagen $x_0$ en $T=1000$ pasos. Con $\alpha_t=1-\beta_t$ y $\bar\alpha_t=\prod_{s\le t}\alpha_s$, cualquier paso se obtiene directamente, y la red aprende a predecir el ruido:

$$x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \mathcal L=\mathbb E\,\Vert\epsilon-\epsilon_\theta(x_t,t)\Vert^2$$

Para generar se parte de ruido puro y se quita el ruido predicho paso a paso, sumando un poco de ruido nuevo $\sigma_t z$ cada vez:

$$x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\right)+\sigma_t z$$

<p align="center">
  <img src="assets/cifar10_trayectoria.png" width="700" alt="De ruido puro a imagen en CIFAR-10">
  <br><em>De ruido puro (izquierda) a imagen (derecha).</em>
</p>

**DDIM.** Usa la misma red, pero sin ruido nuevo. En cada paso estima la imagen limpia $\hat x_0$ y la lleva a un nivel de ruido menor $s<t$, que puede estar varios pasos más atrás:

$$\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}},\qquad x_s=\sqrt{\bar\alpha_s}\,\hat x_0+\sqrt{1-\bar\alpha_s}\,\epsilon_\theta(x_t,t)$$

**La relación con los modelos basados en score.** [Song et al. (2021)](https://arxiv.org/abs/2011.13456) muestran que, en tiempo continuo, el proceso de DDPM es una ecuación diferencial estocástica (SDE). La red equivale al score, $\nabla_x\log p_t(x)\approx-\epsilon_\theta(x,t)/\sqrt{1-\bar\alpha_t}$. DDPM discretiza la SDE inversa, y DDIM, la ecuación determinista (ODE) con las mismas distribuciones marginales:

$$\text{SDE:}\quad dx=-\tfrac12\beta(t)\left[x-\frac{2\,\epsilon_\theta(x,t)}{\sqrt{1-\bar\alpha_t}}\right]dt+\sqrt{\beta(t)}\,d\bar w$$

$$\text{ODE:}\quad dx=-\tfrac12\beta(t)\left[x-\frac{\epsilon_\theta(x,t)}{\sqrt{1-\bar\alpha_t}}\right]dt$$

<p align="center">
  <img src="assets/ddpm_vs_ddim.gif" width="680" alt="Animación en 2D de las trayectorias de DDPM y DDIM">
  <br><em>Desde el mismo ruido inicial, DDPM sigue trayectorias aleatorias y DDIM, trayectorias suaves.</em>
</p>

**Classifier-Free Guidance.** Al entrenar, la clase $y$ se oculta el 10 % de las veces, así la misma red aprende a predecir con y sin ella. Al generar se combinan ambas predicciones:

$$\tilde\epsilon=(1+w)\,\epsilon_\theta(x_t,t,y)-w\,\epsilon_\theta(x_t,t,\varnothing)$$

<p align="center">
  <img src="assets/guidance.gif" width="760" alt="Animación en 2D del efecto de la escala de guía">
  <br><em>Con más guía, las muestras se concentran en su clase y pierden variedad.</em>
</p>

## Experimentos

### Pasos de DDIM

| Pasos | 10 | 25 | 50 | 100 | 1000 |
|---|---|---|---|---|---|
| FID, pasos lineales | 25,68 | 19,18 | 17,64 | 16,58 | 15,49 |
| FID, pasos cuadráticos | 23,12 | 16,64 | **15,43** | – | – |
| Minutos para 10.000 imágenes | 1,4 | 3,5 | 7,0 | 14,0 | 139,5 |

Con 50 pasos, DDIM es 20 veces más rápido que DDPM, a costa de FID. Los pasos cuadráticos se concentran cerca de $t=0$, donde se define el detalle.

```bash
python -m scripts.sweeps ddim --ckpt runs/cifar10/last.pt --steps 10,25,50,100,1000
python -m scripts.sweeps ddim --ckpt runs/cifar10/last.pt --steps 10,25,50 --spacing quadratic
```

### Escala de guía

| w | 0 | 0,25 | 0,5 | 1 | 1,5 | 2 |
|---|---|---|---|---|---|---|
| FID ↓ | 14,47 | 11,93 | 10,57 | **10,27** | 11,96 | 13,27 |
| IS ↑ | 7,96 | 8,13 | 8,35 | 8,59 | 8,83 | **8,88** |

Más guía da imágenes más fieles a su clase (precision) y menos variadas (recall). El FID, que mide ambas cosas a la vez, tiene su mejor valor en w = 1.

<p align="center"><img src="assets/guidance_prdc.png" width="480" alt="Precision, recall y coverage según la escala de guía"></p>

```bash
python -m scripts.sweeps guidance --ckpt runs/cifar10_cond/last.pt --w 0,0.25,0.5,1,1.5,2
python -m evaluation.prdc --dataset cifar10 --out runs/prdc_cifar10.csv runs/cifar10_cond/fid_w*
```

### Calendario coseno

Dos modelos de Fashion-MNIST entrenados igual, salvo por el [calendario de ruido](https://arxiv.org/abs/2102.09672):

| Calendario | FID ↓ | Precision ↑ | Recall ↑ |
|---|---|---|---|
| Lineal | 5,10 | 0,76 | 0,64 |
| Coseno | **4,49** | **0,79** | **0,68** |

El modelo lineal se volvió a entrenar en float32 para esta comparación, por eso su FID no es el 5,54 de arriba.

```bash
python -m scripts.train --dataset fashion --steps 30000 --schedule cosine --out runs/fashion_cosine
```

### Inpainting

El modelo incondicional completa una zona tapada. En cada paso, la zona conocida se reemplaza por la imagen real con el nivel de ruido correspondiente. Se compara con rellenar el hueco con el color medio, en 500 imágenes de test:

| Máscara | MSE difusión | MSE color medio | KID×1000 difusión | KID×1000 color medio |
|---|---|---|---|---|
| Centro | 0,274 | **0,243** | **9,5** | 41,9 |
| Mitad derecha | 0,341 | **0,204** | **15,5** | 69,2 |

El MSE favorece un relleno borroso. El KID, que mide si las imágenes parecen reales, favorece a la difusión por más de 4 veces.

<p align="center"><img src="assets/inpaint_grids.png" width="560" alt="Imagen original, zona conocida e inpainting"></p>

```bash
python -m scripts.inpaint runs/cifar10/last.pt --n 500 --masks center,right
```

### Imágenes generadas para entrenar un clasificador

Un ResNet-18 preentrenado en ImageNet se ajusta con 100 imágenes reales por clase, más una cantidad creciente de generadas. El accuracy sube de 83,6 % a 86,2 % con 200 generadas por clase y después se estanca.

<p align="center"><img src="assets/inject_accuracy.png" width="520" alt="Accuracy según las imágenes generadas por clase"></p>

El generador se entrenó con todo CIFAR-10, así que el resultado es optimista: no representa un caso en que solo existan 100 imágenes por clase.

```bash
python -m scripts.sample runs/cifar10_cond/last.pt --n 50000 --out data/gen_w1 --ddim-steps 50 --guidance 1
python -m scripts.classify --gen data/gen_w1 --n-gen 0,10,100,200,500,1000,2000,5000 --epochs 200
```

## Limitaciones

Los barridos de FID y la comparación de calendarios usan una sola semilla, por lo que las diferencias pequeñas son indicativas. El experimento con ResNet-18 usa 3 semillas.

## Referencias

- Ho et al. (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). El proceso completo está en su figura 2.
- Song, Meng y Ermon (2021), [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
- Song et al. (2021), [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456). Las figuras 1 y 2 muestran la SDE y la ODE.
- Ho y Salimans (2022), [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
- Nichol y Dhariwal (2021), [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672).
- Bińkowski et al. (2018), [Demystifying MMD GANs](https://arxiv.org/abs/1801.01401), donde se propone el KID.

Para aprender el tema desde cero:

- Yang Song, [Generative Modeling by Estimating Gradients of the Data Distribution](https://yang-song.net/blog/2021/score/).
- Lilian Weng, [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- Sander Dieleman, [Guidance: a cheat code for diffusion models](https://sander.ai/2022/05/26/guidance.html).

El embedding de tiempo viene de [diffusers](https://github.com/huggingface/diffusers), la Inception-v3 de [torch-fidelity](https://github.com/toshas/torch-fidelity) y el ResNet-18 de [torchvision](https://github.com/pytorch/vision). Todas las imágenes de este README se generaron con este proyecto.

## Licencia

[MIT](LICENSE)
