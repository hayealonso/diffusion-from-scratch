"""Proceso de difusión gaussiana de DDPM (Ho, Jain y Abbeel, 2020).

Notación del paper:
    beta_t           varianza del ruido agregado en el paso t
    alpha_t          1 - beta_t
    alpha_bar_t      prod_{s<=t} alpha_s
    q(x_t | x_0)     = N(sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)          (ec. 4)
    L_simple         = E_{t, x_0, eps} || eps - eps_theta(x_t, t) ||^2         (ec. 14)

Los índices t van de 0 a T-1 en código (t=0 del código es t=1 del paper).
"""
import math

import torch
import torch.nn.functional as F


def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    # Calendario del paper: beta_1 = 1e-4 hasta beta_T = 0.02, con T = 1000
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)


def cosine_beta_schedule(T, s=0.008):
    # Nichol y Dhariwal (2021), ec. 17. Alternativa al calendario lineal.
    steps=torch.arange(T+1, dtype=torch.float64)
    f=torch.cos(((steps/T)+s)/(1+s)*math.pi/2)**2
    alphas_cumprod=f/f[0]
    betas=1-alphas_cumprod[1:]/alphas_cumprod[:-1]
    return betas.clamp(max=0.999)


def _extract(a, t, x_shape):
    """Toma a[t] para cada elemento del batch y lo deja con forma (B, 1, 1, 1)."""
    out=a.gather(0, t)
    return out.view(t.shape[0], *([1]*(len(x_shape)-1)))


class GaussianDiffusion:
    def __init__(self, T=1000, schedule="linear", variance="large", device="cpu"):
        if schedule=="linear":
            betas=linear_beta_schedule(T)
        elif schedule=="cosine":
            betas=cosine_beta_schedule(T)
        else:
            raise ValueError(f"calendario desconocido: {schedule}")

        self.T=T
        self.schedule=schedule
        self.variance=variance

        alphas=1.0-betas
        alphas_cumprod=torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev=torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])

        # Varianza de la posterior q(x_{t-1} | x_t, x_0): beta_tilde_t (ec. 7)
        posterior_variance=betas*(1.0-alphas_cumprod_prev)/(1.0-alphas_cumprod)
        # sigma_t^2 del muestreo: el paper prueba beta_t ("large") y beta_tilde_t ("small").
        # Para t=0 beta_tilde vale 0, así que se usa beta_tilde_1 como en el código original.
        if variance=="large":
            sigma2=torch.cat([posterior_variance[1:2], betas[1:]])
        elif variance=="small":
            sigma2=torch.cat([posterior_variance[1:2], posterior_variance[1:]])
        else:
            raise ValueError(f"varianza desconocida: {variance}")

        buffers={
            "betas": betas,
            "alphas_cumprod": alphas_cumprod,
            "alphas_cumprod_prev": alphas_cumprod_prev,
            "sqrt_alphas_cumprod": alphas_cumprod.sqrt(),
            "sqrt_one_minus_alphas_cumprod": (1.0-alphas_cumprod).sqrt(),
            "sqrt_recip_alphas_cumprod": (1.0/alphas_cumprod).sqrt(),
            "sqrt_recipm1_alphas_cumprod": (1.0/alphas_cumprod-1).sqrt(),
            "posterior_variance": posterior_variance,
            # Coeficientes de la media de la posterior mu_tilde(x_t, x_0) (ec. 7)
            "posterior_mean_coef1": betas*alphas_cumprod_prev.sqrt()/(1.0-alphas_cumprod),
            "posterior_mean_coef2": (1.0-alphas_cumprod_prev)*alphas.sqrt()/(1.0-alphas_cumprod),
            "sigma": sigma2.sqrt(),
        }
        for name, value in buffers.items():
            setattr(self, name, value.float().to(device))

    def to(self, device):
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                setattr(self, name, value.to(device))
        return self

    # ------------------------------------------------------------------ proceso directo
    def q_sample(self, x0, t, noise=None):
        """Muestrea x_t ~ q(x_t | x_0) en un solo paso (ec. 4)."""
        if noise is None:
            noise=torch.randn_like(x0)
        return (_extract(self.sqrt_alphas_cumprod, t, x0.shape)*x0
                +_extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)*noise)

    # ------------------------------------------------------------------ pérdida
    def training_loss(self, model, x0, **model_kwargs):
        """L_simple (Algoritmo 1): t uniforme, predecir el ruido con MSE."""
        b=x0.shape[0]
        t=torch.randint(0, self.T, (b,), device=x0.device)
        noise=torch.randn_like(x0)
        x_t=self.q_sample(x0, t, noise)
        eps_pred=model(x_t, t, **model_kwargs)
        return F.mse_loss(eps_pred.float(), noise)

    # ------------------------------------------------------------------ proceso inverso
    def predict_x0_from_eps(self, x_t, t, eps):
        return (_extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)*x_t
                -_extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)*eps)

    def eps(self, model, x_t, t, guidance=0.0, **model_kwargs):
        """Ruido predicho; con guidance=w>0 aplica la guía sin clasificador (Ho y Salimans, 2022):

            eps~ = (1+w) eps(x_t, t, y) - w eps(x_t, t)

        Las dos pasadas van en un solo batch de 2B para aprovechar mejor la GPU. guidance puede
        ser un tensor (B, 1, 1, 1) con una escala por muestra (scripts/demo.py compara varias a la vez).
        """
        if not torch.is_tensor(guidance) and guidance==0:
            return model(x_t, t, **model_kwargs).float()
        y=model_kwargs.get("y")
        if y is None:
            raise ValueError("la guía necesita etiquetas y")
        null=torch.full_like(y, model.null_label)
        both=model(torch.cat([x_t, x_t]), torch.cat([t, t]), y=torch.cat([y, null])).float()
        cond, uncond=both.chunk(2)
        return (1+guidance)*cond-guidance*uncond

    def p_mean(self, model, x_t, t, clip_x0=True, guidance=0.0, **model_kwargs):
        """Media de p_theta(x_{t-1} | x_t).

        Sin recorte es exactamente 1/sqrt(alpha_t) (x_t - beta_t/sqrt(1-alpha_bar_t) eps) (ec. 11).
        Se calcula pasando por x0 para poder recortarlo a [-1, 1], como hace el código original.
        """
        eps=self.eps(model, x_t, t, guidance, **model_kwargs)
        x0_pred=self.predict_x0_from_eps(x_t, t, eps)
        if clip_x0:
            x0_pred=x0_pred.clamp(-1.0, 1.0)
        mean=(_extract(self.posterior_mean_coef1, t, x_t.shape)*x0_pred
              +_extract(self.posterior_mean_coef2, t, x_t.shape)*x_t)
        return mean, x0_pred

    @torch.no_grad()
    def p_sample(self, model, x_t, t, clip_x0=True, guidance=0.0, noise=None, **model_kwargs):
        """Un paso de muestreo ancestral: x_{t-1} = mu_theta(x_t, t) + sigma_t z.

        noise fija z (scripts/demo.py usa el mismo z en todas las filas); por defecto se sortea.
        """
        mean, x0_pred=self.p_mean(model, x_t, t, clip_x0, guidance, **model_kwargs)
        if noise is None:
            noise=torch.randn_like(x_t)
        nonzero=(t>0).float().view(-1, *([1]*(x_t.dim()-1)))  # sin ruido en el último paso
        return mean+nonzero*_extract(self.sigma, t, x_t.shape)*noise, x0_pred

    def ddim_timesteps(self, steps, spacing="linear"):
        """Subsecuencia de S pasos de las dos opciones del código original de DDIM.

        "linear": 0, T/S, 2T/S, ... "quadratic": floor(i^2) con i uniforme en [0, sqrt(0.8 T)], que
        concentra los pasos cerca de t=0; el paper la usa en CIFAR-10. Con S grande repite pasos
        cerca de 0, igual que el original.
        """
        if spacing=="quadratic":
            grid=torch.linspace(0, (0.8*self.T)**0.5, steps, dtype=torch.float64)
            return [int(s) for s in grid**2]
        if spacing!="linear":
            raise ValueError(f"espaciado desconocido: {spacing}")
        if self.T%steps:
            raise ValueError(f"{steps} pasos no divide T={self.T}")
        return list(range(0, self.T, self.T//steps))

    @torch.no_grad()
    def ddim_step(self, model, x_t, t, t_prev, clip_x0=True, guidance=0.0, return_x0=False,
                  **model_kwargs):
        """Paso determinista de DDIM con eta=0 (Song, Meng y Ermon, 2021, ec. 12).

        x_{t_prev} = sqrt(alpha_bar_prev) x0_pred + sqrt(1-alpha_bar_prev) eps, con alpha_bar=1 en
        t_prev=-1. Si se recorta x0, eps se recalcula para que siga siendo coherente con x_t.
        El código original de DDIM no recorta; aquí se recorta por defecto, igual que en el
        muestreo ancestral.
        """
        eps=self.eps(model, x_t, t, guidance, **model_kwargs)
        x0_pred=self.predict_x0_from_eps(x_t, t, eps)
        if clip_x0:
            x0_pred=x0_pred.clamp(-1.0, 1.0)
            eps=((x_t-_extract(self.sqrt_alphas_cumprod, t, x_t.shape)*x0_pred)
                 /_extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape))
        a_prev=self.alphas_cumprod[t_prev] if t_prev>=0 else torch.ones((), device=x_t.device)
        x_prev=a_prev.sqrt()*x0_pred+(1-a_prev).sqrt()*eps
        return (x_prev, x0_pred) if return_x0 else x_prev

    @torch.no_grad()
    def sample(self, model, shape, device, clip_x0=True, trajectory_every=None, progress=False,
               ddim_steps=None, ddim_spacing="linear", guidance=0.0, **model_kwargs):
        """Parte de x_T ~ N(0, I) y elimina el ruido.

        Con ddim_steps=None aplica p_sample T veces (Algoritmo 2 de DDPM); con un entero S usa
        DDIM determinista en S pasos. Si trajectory_every es un entero, devuelve también la lista
        de x_t intermedios (para mostrar el proceso de eliminación de ruido paso a paso).
        """
        x=torch.randn(shape, device=device)
        trajectory=[]
        if ddim_steps is None:
            seq=list(range(self.T-1, -1, -1))
        else:
            seq=self.ddim_timesteps(ddim_steps, ddim_spacing)[::-1]
        steps=seq
        if progress:
            from tqdm import tqdm
            steps=tqdm(seq, desc="muestreo", leave=False)
        for k, i in enumerate(steps):
            t=torch.full((shape[0],), i, device=device, dtype=torch.long)
            if ddim_steps is None:
                x, _=self.p_sample(model, x, t, clip_x0, guidance, **model_kwargs)
            else:
                t_prev=seq[k+1] if k+1<len(seq) else -1
                x=self.ddim_step(model, x, t, t_prev, clip_x0, guidance, **model_kwargs)
            if trajectory_every and (i%trajectory_every==0 or k==0):
                trajectory.append((i, x.clamp(-1, 1).cpu()))
        x=x.clamp(-1.0, 1.0)
        return (x, trajectory) if trajectory_every else x
