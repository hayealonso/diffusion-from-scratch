"""Chequeos del FID propio (evaluation/fid.py) contra la fórmula cerrada y contra torch-fidelity."""
import numpy as np
from torch_fidelity.metric_fid import fid_statistics_to_metric

from evaluation.fid import frechet_distance, gaussian_stats


def _random_stats(rng, n=4000, d=64, shift=0.0, scale=1.0):
    a=rng.standard_normal((d, d))/np.sqrt(d)
    feats=rng.standard_normal((n, d))@a*scale+shift
    return gaussian_stats(feats)


def test_same_distribution_gives_zero():
    mu, sigma=_random_stats(np.random.default_rng(0))
    assert abs(frechet_distance(mu, sigma, mu, sigma))<1e-6


def test_mean_shift_only():
    # misma covarianza: FID = ||mu1 - mu2||^2
    mu, sigma=_random_stats(np.random.default_rng(0))
    shift=np.full_like(mu, 0.5)
    assert np.isclose(frechet_distance(mu+shift, sigma, mu, sigma), shift@shift)


def test_isotropic_gaussians_closed_form():
    # N(0, a^2 I) vs N(0, b^2 I) en d dimensiones: FID = d (a - b)^2
    d, a, b=16, 1.0, 3.0
    fid=frechet_distance(np.zeros(d), a**2*np.eye(d), np.zeros(d), b**2*np.eye(d))
    assert np.isclose(fid, d*(a-b)**2)


def test_matches_torch_fidelity():
    rng=np.random.default_rng(1)
    mu1, s1=_random_stats(rng)
    mu2, s2=_random_stats(rng, shift=0.3, scale=1.5)
    ref=fid_statistics_to_metric({"mu": mu1, "sigma": s1}, {"mu": mu2, "sigma": s2}, False)
    assert np.isclose(frechet_distance(mu1, s1, mu2, s2), ref["frechet_inception_distance"],
                      rtol=1e-6)
