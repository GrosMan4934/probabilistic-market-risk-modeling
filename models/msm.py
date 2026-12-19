import warnings
from copy import copy
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from numba import njit
from utils import logsumexp2, logsumexp4, mixture_cdf, mixture_risk, mixture_sample_tail
from models.base import BaseTimeSeriesModel

warnings.filterwarnings(
    "ignore",
    message="KMeans is known to have a memory leak on Windows with MKL"
)

em_tol = 1e-6

@njit
def EM(x, A, mu, var, max_iter=100000, tol=em_tol, eps=1e-10):
    """gamma содержит веса последнего E-шага, рассчитанные до обновления параметров."""
    x = np.asarray(x, dtype=np.float64)
    T = len(x)

    # var_x
    mean_x = 0.0
    for t in range(T):
        mean_x += x[t] / T

    var_x = 0.0
    for t in range(T):
        var_x += (x[t] - mean_x) * (x[t] - mean_x) / (T - 1)

    A = np.asarray(A, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)

    prev_ll = -np.inf
    pi = np.zeros(2, dtype=np.float64)
    logA = np.zeros((2, 2), dtype=np.float64)
    logpi = np.zeros(2, dtype=np.float64)
    logB = np.zeros((T, 2), dtype=np.float64)
    log_alpha = np.zeros((T, 2), dtype=np.float64)
    log_beta = np.zeros((T, 2), dtype=np.float64)
    gamma = np.zeros((T, 2), dtype=np.float64)
    log_xi = np.zeros((T - 1, 2, 2), dtype=np.float64)
    xi = np.zeros((T - 1, 2, 2), dtype=np.float64)

    for iter in range(max_iter):
        p12 = A[0, 1]
        p21 = A[1, 0]

        pi[0] = p21 / (p21 + p12 + eps)
        pi[1] = p12 / (p21 + p12 + eps)

        logA[0, 0] = np.log(A[0, 0] + eps)
        logA[0, 1] = np.log(A[0, 1] + eps)
        logA[1, 0] = np.log(A[1, 0] + eps)
        logA[1, 1] = np.log(A[1, 1] + eps)

        logpi[0] = np.log(pi[0] + eps)
        logpi[1] = np.log(pi[1] + eps)

        for t in range(T):
            logB[t, 0] = -0.5 * np.log(2 * np.pi * var[0]) - (x[t] - mu[0])**2 / (2 * var[0])
            logB[t, 1] = -0.5 * np.log(2 * np.pi * var[1]) - (x[t] - mu[1])**2 / (2 * var[1])

        #forward
        log_alpha[0] = logpi + logB[0]
        for t in range(1, T):
            log_alpha[t, 0] = logB[t, 0] + logsumexp2(log_alpha[t-1, 0] + logA[0, 0], log_alpha[t-1, 1] + logA[1, 0])
            log_alpha[t, 1] = logB[t, 1] + logsumexp2(log_alpha[t-1, 0] + logA[0, 1], log_alpha[t-1, 1] + logA[1, 1])

        ll = logsumexp2(log_alpha[-1, 0], log_alpha[-1, 1])

        # backward
        log_beta[-1] = 0.0
        for t in range(T - 2, -1, -1):
            log_beta[t, 0] = logsumexp2(logA[0, 0] + logB[t+1, 0] + log_beta[t+1, 0], logA[0, 1] + logB[t+1, 1] + log_beta[t+1, 1])
            log_beta[t, 1] = logsumexp2(logA[1, 0] + logB[t+1, 0] + log_beta[t+1, 0], logA[1, 1] + logB[t+1, 1] + log_beta[t+1, 1])

        # Вероятности состояний на текущем E-шаге
        log_gamma = log_alpha + log_beta
        for t in range(T):
            lse = logsumexp2(log_gamma[t, 0], log_gamma[t, 1])
            log_gamma[t, 0] -= lse
            log_gamma[t, 1] -= lse
            gamma[t, 0] = np.exp(log_gamma[t, 0])
            gamma[t, 1] = np.exp(log_gamma[t, 1])

        # xi
        for t in range(T - 1):
            log_xi[t, 0, 0] = log_alpha[t, 0] + logA[0, 0] + logB[t + 1, 0] + log_beta[t + 1, 0]
            log_xi[t, 0, 1] = log_alpha[t, 0] + logA[0, 1] + logB[t + 1, 1] + log_beta[t + 1, 1]
            log_xi[t, 1, 0] = log_alpha[t, 1] + logA[1, 0] + logB[t + 1, 0] + log_beta[t + 1, 0]
            log_xi[t, 1, 1] = log_alpha[t, 1] + logA[1, 1] + logB[t + 1, 1] + log_beta[t + 1, 1]       
            
            den = logsumexp4(log_xi[t, 0, 0], log_xi[t, 0, 1], log_xi[t, 1, 0], log_xi[t, 1, 1])
            log_xi[t, 0, 0] -= den
            log_xi[t, 0, 1] -= den
            log_xi[t, 1, 0] -= den
            log_xi[t, 1, 1] -= den

            xi[t, 0, 0] = np.exp(log_xi[t, 0, 0])
            xi[t, 0, 1] = np.exp(log_xi[t, 0, 1])
            xi[t, 1, 0] = np.exp(log_xi[t, 1, 0])
            xi[t, 1, 1] = np.exp(log_xi[t, 1, 1])

        # M-step
        # A update
        xi_sum = np.zeros((2, 2), dtype=np.float64)
        for t in range(T-1):
            xi_sum[0, 0] += xi[t, 0, 0]
            xi_sum[0, 1] += xi[t, 0, 1]
            xi_sum[1, 0] += xi[t, 1, 0]
            xi_sum[1, 1] += xi[t, 1, 1]

        A[0, 0] = xi_sum[0, 0] / (xi_sum[0, 0] + xi_sum[0, 1])
        A[0, 1] = xi_sum[0, 1] / (xi_sum[0, 0] + xi_sum[0, 1])
        A[1, 0] = xi_sum[1, 0] / (xi_sum[1, 0] + xi_sum[1, 1])
        A[1, 1] = xi_sum[1, 1] / (xi_sum[1, 0] + xi_sum[1, 1])

        # mu update
        mu = np.zeros(2, dtype=np.float64)
        den = np.zeros(2, dtype=np.float64)
        for t in range(T):
            mu[0] += gamma[t, 0] * x[t]
            den[0] += gamma[t, 0]
            mu[1] += gamma[t, 1] * x[t]
            den[1] += gamma[t, 1]
        
        mu[0] /= den[0]
        mu[1] /= den[1]

        # var update
        var = np.zeros(2, dtype=np.float64)
        for t in range(x.shape[0]):
            d = x[t] - mu[0]
            var[0] += gamma[t, 0] * d * d
            d = x[t] - mu[1]
            var[1] += gamma[t, 1] * d * d

        var[0] /= den[0]
        var[1] /= den[1]

        # clipping var
        if var[0] < var_x/9: var[0] = var_x/9
        if var[0] > var_x: var[0] = var_x
        if var[1] < var_x: var[1] = var_x
        if var[1] > 9*var_x: var[1] = 9*var_x

        if var[0] > var[1]:
            var[0], var[1] = var[1], var[0]
            mu[0], mu[1] = mu[1], mu[0]
            A[0, 0], A[1, 1] = A[1, 1], A[0, 0]
            A[0, 1], A[1, 0] = A[1, 0], A[0, 1]

        diff = np.abs(ll - prev_ll)
        if diff < tol: break
        prev_ll = ll

    # Правдоподобие после последнего M-шага
    p12 = A[0, 1]
    p21 = A[1, 0]
    pi[0] = p21 / (p21 + p12 + eps)
    pi[1] = p12 / (p21 + p12 + eps)
    logA = np.log(A + eps)
    logpi = np.log(pi + eps)

    for t in range(T):
        logB[t, 0] = -0.5 * np.log(2 * np.pi * var[0]) - (x[t] - mu[0])**2 / (2 * var[0])
        logB[t, 1] = -0.5 * np.log(2 * np.pi * var[1]) - (x[t] - mu[1])**2 / (2 * var[1])

    log_alpha[0] = logpi + logB[0]
    for t in range(1, T):
        log_alpha[t, 0] = logB[t, 0] + logsumexp2(log_alpha[t-1, 0] + logA[0, 0], log_alpha[t-1, 1] + logA[1, 0])
        log_alpha[t, 1] = logB[t, 1] + logsumexp2(log_alpha[t-1, 0] + logA[0, 1], log_alpha[t-1, 1] + logA[1, 1])

    ll = logsumexp2(log_alpha[-1, 0], log_alpha[-1, 1])

    return (A, mu, var, ll, diff, iter, gamma)

class MSM_2(BaseTimeSeriesModel):
    def __init__(self, random_state=42, kmeans_n_init=10):
        self.random_state = random_state
        self.kmeans_n_init = kmeans_n_init
        self.params = None
        self.bic = np.inf
        self.log_alpha = None

    def _init_params(self, x, eps=1e-6, n_init=None, seed=None):
        if n_init is None:
            n_init = self.kmeans_n_init
        if seed is None:
            seed = self.random_state

        x = np.asarray(x).reshape(-1, 1)
        kmeans = KMeans(n_clusters=2, n_init=n_init, random_state=seed)
        labels = kmeans.fit_predict(x)

        A = np.array([[0.9, 0.1],[0.2, 0.8]])
        means = np.zeros(2)
        vars = np.zeros(2)
        for k in range(2):
            xk = x[labels == k].ravel()
            if len(xk) > 1:
                vars[k] = xk.var(ddof=1) + eps
                means[k] = xk.mean()
            elif len(xk) == 1:
                vars[k] = eps
                means[k] = xk.mean()
            else:
                vars[k] = eps
                means[k] = 0.0

        if vars[0] > vars[1]:
            vars = vars[::-1]
            means = means[::-1]
            A = A[::-1, ::-1]

        return [A, means, vars]
    
    def llh(self, data):
        x = np.asarray(data, dtype=float).ravel()
        P, means, vars = self.params

        p12 = P[0, 1]
        p21 = P[1, 0]
        pi = np.array([p21 / (p21 + p12), p12 / (p21 + p12)])

        logA = np.log(P)
        logpi = np.log(pi)

        logB = -0.5 * np.log(2 * np.pi * vars[None, :]) - (x[:, None] - means[None, :])**2 / (2 * vars[None, :])

        log_alpha = np.zeros((len(data), len(P)))
        log_alpha[0] = logpi + logB[0]

        for t in range(1, len(data)):
            log_alpha[t] = logB[t] + logsumexp(log_alpha[t - 1][:, None] + logA, axis=0)

        return logsumexp(log_alpha[-1])
    
    def fit(self, x, init_p=None):
        self.log_alpha = None
        params = self._init_params(x) if init_p is None else init_p
        A, mu, var = params
        sol = EM(x, A, mu, var)
        diff = sol[4]
        if not np.isfinite(diff) or diff >= em_tol:
            raise RuntimeError(f"EM не сошёлся, изменение лог-правдоподобия {diff}.")

        self.params = [sol[0], sol[1], sol[2]]
        self.bic = -2 * sol[3] + 6*np.log(len(x))
        return sol
    
    def fit_n(self, x, n_init=10, pbar=None):
        self.log_alpha = None
        rng = np.random.default_rng(self.random_state)
        scores, params, sols = [], [], []

        for _ in range(n_init):
            seed = int(rng.integers(0, 1000000))
            A, mu, var = self._init_params(x, seed=seed)
            sol = EM(x, A, mu, var)
            scores.append(sol[3])
            params.append([sol[0], sol[1], sol[2]])
            sols.append(sol)

            if pbar is not None: pbar.update(1)

        idx = np.argmax(scores)
        self.params = params[idx]
        self.bic = -2 * scores[idx] + 6*np.log(len(x))
        return sols[idx]
    
    def initialize_state(self, history):
        A, mu, var = self.params
        self.logA = np.log(A + 1e-10)
        self.std_dev = np.sqrt(var)

        # Первое наблюдение учитываем из стационарного распределения.
        p12, p21 = A[0, 1], A[1, 0]
        pi = np.array([p21, p12]) / (p21 + p12 + 1e-10)
        self.log_alpha = np.log(pi + 1e-10)
        if history is not None and len(history):
            self.log_alpha += norm.logpdf(history[0], loc=mu, scale=self.std_dev)
            for r in history[1:]:
                self.update_state(r)

    def _predict_probs(self):
        A = self.params[0]
        filt_probs = np.exp(self.log_alpha - logsumexp(self.log_alpha))
        return filt_probs @ A

    def predict_risk(self, alpha):
        pred_probs = self._predict_probs()
        return mixture_risk(alpha, pred_probs, self.params[1], self.std_dev)

    def sample_tail(self, alpha, q, size, rng):
        weights = self._predict_probs()
        return mixture_sample_tail(q, weights, self.params[1], self.std_dev, size, rng)

    def update_state(self, observed_return):
        logB = norm.logpdf(observed_return, loc=self.params[1], scale=self.std_dev)
        self.log_alpha = logB + logsumexp(self.log_alpha[:, None] + self.logA, axis=0)

    def cdf(self, x, history=None):
        # Прогон по массиву не меняет состояние ежедневного прогноза.
        model = copy(self)
        model.initialize_state(history)
        cdf_results = np.empty(len(x))

        for t, r in enumerate(x):
            pred_probs = model._predict_probs()
            cdf_results[t] = mixture_cdf(r, pred_probs, model.params[1], model.std_dev)
            model.update_state(r)

        return cdf_results

    def params_get(self):
        return self.params
