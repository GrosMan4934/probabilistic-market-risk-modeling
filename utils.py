import numpy as np
from collections.abc import Iterable
from numba import njit, float64
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import norm

def flatten(obj):
    def flat(x):
        if isinstance(x, Iterable) and not isinstance(x, (str, bytes)):
            for item in x:
                yield from flat(item)
        else:
            yield x
    return np.fromiter(flat(obj), dtype=float)

@njit(float64(float64, float64))
def logsumexp2(a, b):
    m = a if a > b else b
    return m + np.log(np.exp(a - m) + np.exp(b - m))

@njit(float64(float64, float64, float64, float64))
def logsumexp4(a, b, c, d):
    m = a
    if b > m: m = b
    if c > m: m = c
    if d > m: m = d

    s = np.exp(a - m) + np.exp(b - m) + np.exp(c - m) + np.exp(d - m)
    return m + np.log(s)

def mixture_cdf(x, weights, mu, sigma):
    return np.sum(weights * ndtr((x - mu) / sigma), axis=-1)

def mixture_quantile(alpha, weights, mu, sigma):
    """Квантиль смеси нормальных распределений с фиксированными весами."""
    def equation(x):
        return mixture_cdf(x, weights, mu, sigma) - alpha

    # Квантиль смеси лежит между крайними квантилями компонент.
    quantiles = mu + sigma * ndtri(alpha)
    left, right = quantiles.min(), quantiles.max()
    if left == right:
        return float(left)

    # При округлении на границе расширяем интервал поиска.
    if equation(left) > 0 or equation(right) < 0:
        step = sigma.max()
        left -= step
        right += step

    return brentq(equation, left, right)

def mixture_risk(alpha, weights, mu, sigma):
    """Квантиль и средняя доходность в нижнем хвосте смеси нормальных распределений."""
    q = mixture_quantile(alpha, weights, mu, sigma)

    # Первый момент каждой компоненты ниже общего порога q.
    z = (q - mu) / sigma
    tail_moments = mu * ndtr(z) - sigma * norm.pdf(z)
    e = np.sum(weights * tail_moments) / alpha
    return {'q': q, 'e': float(e)}

def mixture_sample_tail(q, weights, mu, sigma, size, rng):
    """Доходности из смеси нормальных распределений при условии r < q."""
    # При пробое выбираем компоненту с учётом её вклада в нижний хвост.
    probs = ndtr((q - mu) / sigma)
    tail_weights = weights * probs
    idx = rng.choice(len(weights), size, p=tail_weights / tail_weights.sum())

    # В каждой выбранной компоненте берём квантиль ниже общего порога q.
    u = rng.uniform(np.finfo(float).eps, 1, size)
    return mu[idx] + sigma[idx] * ndtri(probs[idx] * u)
