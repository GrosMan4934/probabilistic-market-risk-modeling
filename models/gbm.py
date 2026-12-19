import numpy as np
import scipy.stats as scs
from scipy.special import ndtr, ndtri
from models.base import BaseTimeSeriesModel

class GBM(BaseTimeSeriesModel):
    distributions = {
        'normal': scs.norm,
        'student': scs.t,
        'skew': scs.skewnorm,
        'laplace': scs.laplace,
        'gennorm': scs.gennorm,
    }

    def __init__(self, type='normal'):
        self.params = None
        self.bic = np.inf
        self.type = type
        self._risks = {}

    def _init_params(self, x):
        self.fit(x)
        return self.params
    
    def llh(self, data):
        log_densities = self.distributions[self.type].logpdf(data, *self.params)
        return np.sum(log_densities)

    def fit(self, x, init_p=None):
        self.params = self.distributions[self.type].fit(x)
        self._risks.clear()

        llh = self.llh(x)
        self.bic = -2 * llh + len(self.params)*np.log(len(x))

        return llh
    
    def fit_n(self, x, n_init = 10, pbar=None):
        return self.fit(x)
    
    def predict_risk(self, alpha):
        if alpha in self._risks:
            return self._risks[alpha].copy()

        # Сначала находим квантиль при нулевом сдвиге и единичном масштабе.
        *shape, loc, scale = self.params
        dist = self.distributions[self.type](*shape)
        z = dist.ppf(alpha)
        q = loc + scale * z

        if self.type == 'normal':
            e = loc - scale * dist.pdf(z) / alpha
        elif self.type == 'student':
            df = shape[0]
            if df <= 1:
                raise ValueError(f"У Student при df={df} нет конечного ES. Требуется df > 1.")
            factor = (df + z**2) / (df - 1)
            e = loc - scale * dist.pdf(z) * factor / alpha
        else:
            # Для остальных распределений численно находим среднее ниже z.
            e = loc + scale * dist.expect(ub=z, conditional=True)

        self._risks[alpha] = {'q': float(q), 'e': float(e)}
        return self._risks[alpha].copy()

    def sample_tail(self, alpha, q, size, rng):
        """Доходности ниже q. Для Student и skew сначала используем метод отбора."""
        *shape, loc, scale = self.params
        z = (q - loc) / scale
        samples = np.empty(size)
        n = 0

        if self.type == 'student' and shape[0] >= 2 and z < 0:
            # Для x > -z берём плотность, пропорциональную x * pdf_t(x).
            # Отбор с вероятностью -z / x убирает множитель x.
            df = shape[0]
            v = rng.exponential(2 / (df - 1), 2 * size)
            x = np.sqrt(z**2 + (df + z**2) * np.expm1(v))
            accepted = x[rng.random(len(x)) * x < -z][:size]
            n = len(accepted)
            samples[:n] = loc - scale * accepted
        elif self.type == 'skew':
            # Плотность skewnorm пропорциональна pdf(x) * CDF(a*x) при x < z.
            a = shape[0]
            bound = ndtr(a * z) if a > 0 else 1.
            u = rng.uniform(np.finfo(float).eps, 1, 2 * size)
            x = ndtri(ndtr(z) * u)
            accepted = x[rng.random(len(x)) * bound < ndtr(a * x)][:size]
            n = len(accepted)
            samples[:n] = loc + scale * accepted

        # Остальные распределения и недостающие значения получаем через квантиль.
        if n < size:
            dist = self.distributions[self.type]
            u = rng.uniform(np.finfo(float).eps, 1, size - n)
            samples[n:] = dist.ppf(alpha * u, *self.params)
        return samples

    def cdf(self, x, history=None):
        return self.distributions[self.type].cdf(x, *self.params)
    
    def params_get(self):
        return self.params
