"""Chequeos de la implementación contra diffusers (que se usa solo como referencia).

    python -m pytest tests -q
"""
import torch
from diffusers import DDPMScheduler

from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import UNet


def test_linear_schedule_matches_diffusers():
    ours=GaussianDiffusion(1000, "linear")
    ref=DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear")
    torch.testing.assert_close(ours.alphas_cumprod, ref.alphas_cumprod.float())


def test_cosine_schedule_matches_diffusers():
    ours=GaussianDiffusion(1000, "cosine")
    ref=DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    torch.testing.assert_close(ours.betas, ref.betas.float(), atol=1e-5, rtol=1e-4)


def test_q_sample_matches_add_noise():
    ours=GaussianDiffusion(1000, "linear")
    ref=DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear")
    x0, noise=torch.randn(4, 3, 32, 32), torch.randn(4, 3, 32, 32)
    t=torch.tensor([0, 10, 500, 999])
    torch.testing.assert_close(ours.q_sample(x0, t, noise), ref.add_noise(x0, noise, t))


def test_end_of_forward_process_is_almost_pure_noise():
    # alpha_bar_T ~ 4e-5: x_T ya casi no tiene información de x_0 (condición para partir de N(0, I))
    assert GaussianDiffusion(1000, "linear").alphas_cumprod[-1]<1e-4


def test_unet_shapes():
    for in_ch, mult in [(1, (1, 2, 2)), (3, (1, 2, 2, 2))]:
        model=UNet(in_ch=in_ch, ch=32, ch_mult=mult)
        x=torch.randn(2, in_ch, 32, 32)
        assert model(x, torch.tensor([0, 999])).shape==x.shape


def test_posterior_mean_equals_eq11_without_clipping():
    d=GaussianDiffusion(1000, "linear")
    eps=torch.randn(3, 1, 8, 8)
    model=lambda x, t: eps  # noqa: E731
    x_t, t=torch.randn(3, 1, 8, 8), torch.tensor([5, 300, 999])
    mean, _=d.p_mean(model, x_t, t, clip_x0=False)
    alpha=1-d.betas[t].view(-1, 1, 1, 1)
    eq11=(x_t-d.betas[t].view(-1, 1, 1, 1)/d.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
          *eps)/alpha.sqrt()
    torch.testing.assert_close(mean, eq11, atol=1e-4, rtol=1e-4)


def test_drop_labels_rate_and_null():
    from ddpm.utils import drop_labels
    torch.manual_seed(0)
    y=torch.randint(0, 10, (100_000,))
    out=drop_labels(y, 0.1, 10)
    dropped=out==10
    assert abs(dropped.float().mean().item()-0.1)<0.005
    assert torch.equal(out[~dropped], y[~dropped])


def test_conditional_unet_uses_label_and_null():
    torch.manual_seed(0)
    model=UNet(in_ch=1, ch=32, ch_mult=(1, 2, 2), num_classes=10).eval()  # sin dropout
    # las convoluciones finales parten en cero y ocultarían el efecto de la etiqueta
    for p in model.parameters():
        if p.dim()>1 and not p.any():
            torch.nn.init.normal_(p, std=0.02)
    x, t=torch.randn(2, 1, 32, 32), torch.tensor([10, 500])
    with torch.no_grad():
        a=model(x, t, y=torch.tensor([0, 0]))
        b=model(x, t, y=torch.tensor([3, 3]))
        null=model(x, t, y=torch.tensor([10, 10]))
        default=model(x, t)
    assert not torch.allclose(a, b)
    torch.testing.assert_close(null, default)


def test_diffusion_forwards_label_to_model():
    seen=[]

    def model(x, t, y=None):
        seen.append(y)
        return torch.zeros_like(x)

    d=GaussianDiffusion(10, "linear")
    y=torch.tensor([1, 2])
    d.training_loss(model, torch.randn(2, 1, 8, 8), y=y)
    d.sample(model, (2, 1, 8, 8), "cpu", y=y)
    assert len(seen)==11 and all(s is y for s in seen)


def test_ddim_step_matches_diffusers():
    from diffusers import DDIMScheduler

    ours=GaussianDiffusion(1000, "linear")
    ref=DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", clip_sample=True)
    ref.set_timesteps(50)
    seq=ours.ddim_timesteps(50)[::-1]
    assert seq==ref.timesteps.tolist()
    x, eps=torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)
    for pos in [0, 1, 2, len(seq)-2, len(seq)-1]:
        i=seq[pos]
        t_prev=seq[pos+1] if pos+1<len(seq) else -1
        ours_x=ours.ddim_step(lambda *_: eps, x, torch.full((2,), i), t_prev)
        ref_x=ref.step(eps, i, x, eta=0.0, use_clipped_model_output=True).prev_sample
        torch.testing.assert_close(ours_x, ref_x, atol=1e-5, rtol=1e-4)


class _LabelModel:
    """Devuelve la etiqueta como ruido predicho, para seguir qué rama usa la guía."""
    null_label=10

    def __call__(self, x, t, y=None):
        return y.float().view(-1, 1, 1, 1).expand_as(x)


def test_guidance_combines_cond_and_null():
    d=GaussianDiffusion(10, "linear")
    x, t, y=torch.randn(2, 1, 4, 4), torch.tensor([3, 3]), torch.tensor([1, 4])
    eps=d.eps(_LabelModel(), x, t, guidance=2.0, y=y)
    # (1+w)*y - w*null
    torch.testing.assert_close(eps[:, 0, 0, 0], torch.tensor([3*1-2*10., 3*4-2*10.]))
    torch.testing.assert_close(d.eps(_LabelModel(), x, t, y=y)[:, 0, 0, 0], y.float())


def test_guidance_per_sample_matches_scalar():
    d=GaussianDiffusion(10, "linear")
    x, t, y=torch.randn(2, 1, 4, 4), torch.tensor([3, 3]), torch.tensor([1, 4])
    w=torch.tensor([0.0, 2.0]).view(-1, 1, 1, 1)
    eps=d.eps(_LabelModel(), x, t, guidance=w, y=y)
    torch.testing.assert_close(eps[:1], d.eps(_LabelModel(), x[:1], t[:1], y=y[:1]))
    torch.testing.assert_close(eps[1:], d.eps(_LabelModel(), x[1:], t[1:], guidance=2.0, y=y[1:]))


def test_ddim_step_return_x0_keeps_the_step():
    d=GaussianDiffusion(1000, "linear")
    x, eps=torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)
    t=torch.full((2,), 500)
    x_prev, x0=d.ddim_step(lambda *_: eps, x, t, 480, return_x0=True)
    torch.testing.assert_close(x_prev, d.ddim_step(lambda *_: eps, x, t, 480))
    torch.testing.assert_close(x0, d.predict_x0_from_eps(x, t, eps).clamp(-1, 1))


def test_ddim_sample_visits_requested_timesteps():
    seen=[]

    def model(x, t, y=None):
        seen.append(int(t[0]))
        return torch.zeros_like(x)

    d=GaussianDiffusion(100, "linear")
    d.sample(model, (2, 1, 4, 4), "cpu", ddim_steps=10, y=torch.tensor([0, 1]))
    assert seen==list(range(90, -1, -10))


def test_guidance_without_label_fails_clearly():
    import pytest

    with pytest.raises(ValueError):
        x, t=torch.randn(1, 1, 4, 4), torch.tensor([3])
        GaussianDiffusion(10, "linear").eps(_LabelModel(), x, t, guidance=1.0)


def test_quadratic_ddim_timesteps_match_original_code():
    import numpy as np

    d=GaussianDiffusion(1000, "linear")
    for steps in [10, 25, 50]:
        ref=[int(s) for s in np.linspace(0, np.sqrt(1000*0.8), steps)**2]
        assert d.ddim_timesteps(steps, "quadratic")==ref
    assert d.ddim_timesteps(10, "quadratic")[-1]==800
