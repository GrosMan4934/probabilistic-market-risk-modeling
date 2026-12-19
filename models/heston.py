from copy import copy
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import ive
from models.base import BaseTimeSeriesModel
from utils import mixture_cdf, mixture_risk, mixture_sample_tail

dt = 1 / 252

def heston_transition(theta, kappa, a, rho):
    """Стационарные веса, узлы дисперсии и параметры переходов за день."""
    # Квадратура по y = sqrt(2*a*v/theta) со сгущением у нуля.
    d = np.exp(-kappa * dt)
    scale = np.sqrt(1 - d)
    step = 0.74 * scale
    upper = np.sqrt(2 * a) + 6
    t = np.arange(0.5, (upper + 1) / step + 2)
    y = step * (t + 2 * np.expm1(-t / 2))
    v = theta * y**2 / (2 * a)

    # У правой границы вес узла плавно убывает до нуля.
    z = np.clip(upper + 1 - y, 0, 1)
    weights = -np.expm1(-t / 2) * z**2 * (3 - 2 * z)
    prior = weights * y**(2 * a - 1) * np.exp(-0.5 * y**2)
    prior /= prior.sum()

    # Переход CIR из узла i в узел j. Масштабированная функция Бесселя
    # ive(a - 1, u*w) позволяет объединить экспоненты в exp(-(w - u)**2 / 2).
    start = np.sqrt(d) * y / scale
    end = y / scale
    i, j = np.nonzero(np.abs(end[None, :] - start[:, None]) < 10)
    u, w = start[i], end[j]
    prob = weights[j] * w * (w / u)**(a - 1) * np.exp(-0.5 * (w - u)**2) * ive(a - 1, u * w)
    prob /= np.bincount(i, weights=prob)[i]

    # Оставляем существенные переходы и нормируем каждую строку.
    keep = prob > 1e-16
    i, j, prob = i[keep], j[keep], prob[keep]
    prob /= np.bincount(i, weights=prob)[i]

    # Интеграл дисперсии по трапеции и условное распределение доходности.
    psi = np.sqrt(2 * kappa * theta / a)
    integral = 0.5 * dt * (v[i] + v[j])
    m = 0.5 * (theta * dt - integral) + rho / psi * (v[j] - v[i] + kappa * (integral - theta * dt))
    sigma = np.sqrt((1 - rho**2) * integral)
    return prior, v, i, j, prob, m, sigma

@njit(cache=True)
def heston_llh(data, prior, v, i, j, prob, m, sigma, states=None):
    """Лог-правдоподобие и распределение дисперсии на конец истории."""
    weights = prior.copy()
    updated = np.empty_like(weights)
    factor = prob / (np.sqrt(2 * np.pi) * sigma)
    power = -0.5 / sigma**2
    ll = 0.0

    for t, r in enumerate(data):
        # Учитываем доходность дня на каждом переходе i -> j.
        updated[:] = 0.0
        mean = 0.0
        for k in range(len(prob)):
            weight = weights[i[k]]
            if weight > 1e-100:
                joint = weight * factor[k] * np.exp(power[k] * (r - m[k])**2)
                updated[j[k]] += joint
                if states is not None:
                    mean += joint * m[k]

        # Сумма весов до нормировки равна прогнозной плотности в точке r.
        density = updated.sum()
        if density <= 0 or not np.isfinite(density):
            return -np.inf, weights
        ll += np.log(density)
        for k in range(len(weights)):
            weights[k] = updated[k] / density

        if states is not None:
            states[t, 0] = weights @ v
            states[t, 1] = mean / density

    return ll, weights

class Heston(BaseTimeSeriesModel):
    rho = -0.4
    kappa_bounds = (2.0, 252.0)
    a_bounds = (1.0, 8.0)
    starts = ((16.0, 2.0), (96.0, 1.4))

    def __init__(self):
        self.params = None
        self.bic = np.inf
        self.weights = None
        self._mixture = None

    def fit(self, x, p_init=None):
        # В каждом окне начинаем с одних и тех же точек независимо от предыдущего окна.
        n_init = 2 if len(x) == 252 else 1
        return self.fit_n(x, n_init)

    def fit_n(self, x, n_init=10, pbar=None):
        """При дополнительных стартах распределяем точки между двумя начальными в логарифмах."""
        x = np.asarray(x, dtype=np.float64)
        theta = np.mean(x**2) / dt
        mu = theta / 2
        bounds = np.log([self.kappa_bounds, self.a_bounds])

        def objective(log_params):
            kappa, a = np.exp(log_params)
            transition = heston_transition(theta, kappa, a, self.rho)
            ll, _ = heston_llh(x, *transition, None)
            return -ll

        # При нескольких стартах выбираем максимум на обучающем окне.
        first, last = np.log(self.starts)
        best = None
        for start in np.linspace(first, last, n_init):
            sol = minimize(
                objective, start, method='L-BFGS-B', bounds=bounds,
                options={'eps': 1e-6, 'gtol': 1e-5, 'ftol': 1e-10, 'maxiter': 80},
            )
            if not sol.success or not np.isfinite(sol.fun):
                raise RuntimeError(f"L-BFGS-B не сошёлся. {sol.message}")
            if best is None or sol.fun < best.fun - 1e-7:
                best = sol
            if pbar is not None: pbar.update(1)

        kappa, a = np.exp(best.x)
        # После exp(log(252)) возможен выход за границу на ошибку округления.
        kappa = min(kappa, self.kappa_bounds[1])
        psi = np.sqrt(2 * kappa * theta / a)
        self.params = mu, kappa, theta, psi
        # По данным оценены theta, kappa и a. mu и psi вычисляются из них.
        self.bic = 2 * best.fun + 3 * np.log(len(x))
        self.prior, *self.transition = heston_transition(theta, kappa, a, self.rho)
        self.weights = None
        self._mixture = None
        return best

    def _filter(self, data, weights, states=None):
        data = np.asarray(data, dtype=np.float64)
        ll, weights = heston_llh(data, weights, *self.transition, states)
        if not np.isfinite(ll):
            raise ValueError("Не удалось вычислить плотность доходности в фильтре Хестона.")
        return ll, weights

    def llh(self, data):
        ll, _ = self._filter(data, self.prior)
        return ll

    def filter_states(self, data):
        """Оценки дисперсии на конец дня и среднего смеси с учётом доходности дня."""
        states = np.empty((len(data), 2))
        self._filter(data, self.prior, states)
        return states[:, 0], states[:, 1]

    def initialize_state(self, history):
        self.weights = self.prior
        if history is not None:
            _, self.weights = self._filter(history, self.prior)
        self._mixture = None

    def _predict_mixture(self):
        # У перехода i -> j прогнозный вес равен P(V_t = v_i) * P_ij.
        if self._mixture is None:
            _, i, _, prob, m, sigma = self.transition
            self._mixture = self.weights[i] * prob, m, sigma
        return self._mixture

    def predict_risk(self, alpha):
        return mixture_risk(alpha, *self._predict_mixture())

    def sample_tail(self, alpha, q, size, rng):
        return mixture_sample_tail(q, *self._predict_mixture(), size, rng)

    def update_state(self, observed_return):
        _, self.weights = self._filter([observed_return], self.weights)
        self._mixture = None

    def cdf(self, x, history=None):
        # Прогон по массиву не меняет состояние ежедневного прогноза.
        model = copy(self)
        model.initialize_state(history)
        cdf_values = np.empty(len(x))

        for t, r in enumerate(x):
            cdf_values[t] = mixture_cdf(r, *model._predict_mixture())
            model.update_state(r)

        return cdf_values

    def params_get(self):
        return self.params
