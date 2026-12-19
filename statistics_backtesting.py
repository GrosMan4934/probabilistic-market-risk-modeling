import numpy as np
import scipy as sp

def kupiec_test(I, alpha=0.01):
    """Вход: ряд исключений 0/1 и заданная вероятность 0 < alpha < 1.
    Выход: название теста, LR-статистика, p-value, статус и длина ряда.
    """
    I = np.asarray(I, dtype=int)
    n = len(I)
    result = {
        'test': 'kupiec',
        'statistic': None,
        'p_value': None,
        'status': 'insufficient_information',
        'n_obs': n,
    }
    if n == 0:
        return result

    n1 = int(np.sum(I))
    n0 = n - n1
    phat = n1 / n

    # Нулевые частоты дают нулевой вклад, в том числе при phat = 0 или 1.
    log_null = sp.special.xlog1py(n0, -alpha) + sp.special.xlogy(n1, alpha)
    log_alt = sp.special.xlog1py(n0, -phat) + sp.special.xlogy(n1, phat)
    lr_uc = max(0.0, 2 * (log_alt - log_null))

    result['statistic'] = float(lr_uc)
    result['p_value'] = float(sp.stats.chi2.sf(lr_uc, df=1))
    result['status'] = 'ok'
    return result

def christoffersen_independence_test(I):
    """Вход: ряд исключений 0/1 в хронологическом порядке.
    Выход: результат LR-теста независимости по N-1 переходам.
    При вырожденной таблице переходов статистика и p-value равны None.
    """
    I = np.asarray(I, dtype=int)
    n = len(I)
    result = {
        'test': 'christoffersen_independence',
        'statistic': None,
        'p_value': None,
        'status': 'insufficient_information',
        'n_obs': n,
    }
    if n < 2:
        return result

    # Каждая пара соседних дней даёт ровно один переход.
    t00 = int(np.sum((I[:-1] == 0) & (I[1:] == 0)))
    t01 = int(np.sum((I[:-1] == 0) & (I[1:] == 1)))
    t10 = int(np.sum((I[:-1] == 1) & (I[1:] == 0)))
    t11 = int(np.sum((I[:-1] == 1) & (I[1:] == 1)))

    # Нужны оба исходных состояния и оба исхода перехода.
    if min(t00 + t01, t10 + t11, t00 + t10, t01 + t11) == 0:
        return result

    pi01 = t01 / (t00 + t01)
    pi11 = t11 / (t10 + t11)
    pi = (t01 + t11) / (n - 1)

    # Независимые исключения и альтернатива с зависимостью от прошлого дня.
    log_null = sp.special.xlog1py(t00 + t10, -pi) + sp.special.xlogy(t01 + t11, pi)
    log_alt = (
        sp.special.xlog1py(t00, -pi01) + sp.special.xlogy(t01, pi01)
        + sp.special.xlog1py(t10, -pi11) + sp.special.xlogy(t11, pi11)
    )
    lr_ind = max(0.0, 2 * (log_alt - log_null))

    result['statistic'] = float(lr_ind)
    result['p_value'] = float(sp.stats.chi2.sf(lr_ind, df=1))
    result['status'] = 'ok'
    return result

def update_z2_simulations(sums, model, alpha, q, e, rng):
    """Добавить вклад сегодняшних пробоев в суммы r / e по сценариям."""
    k = rng.binomial(len(sums), alpha)
    if k == 0:
        return

    # В каждом сценарии за день возможен только один пробой.
    idx = rng.choice(len(sums), k, replace=False)
    r = model.sample_tail(alpha, q, k, rng)
    sums[idx] += r / e

def z2_statistic(r, q, e, alpha, sums=None):
    """Вход: доходности и прогнозы за один период, уровень и суммы r / e по сценариям.
    Выход: Z2 Acerbi и Székely (2014) и одностороннее p-value при наличии симуляций.
    """
    r = np.asarray(r, dtype=float)
    q = np.asarray(q, dtype=float)
    e = np.asarray(e, dtype=float)
    n = r.size
    result = {
        'test': 'z2',
        'statistic': None,
        'p_value': None,
        'status': 'insufficient_information',
        'n_obs': n,
    }
    if n == 0:
        return result
    if not np.all(np.isfinite(e) & (e < 0)):
        raise ValueError("Для Z2 требуется конечное e < 0.")

    # Нормируем сумму по исключениям на их ожидаемое число за весь период.
    exceptions = r < q
    result['statistic'] = float(1 - np.sum(exceptions * r / e) / (n * alpha))
    result['status'] = 'diagnostic'
    if sums is not None:
        simulated_z2 = 1 - sums / (n * alpha)
        k = np.count_nonzero(simulated_z2 <= result['statistic'])
        result['p_value'] = (k + 1) / (len(sums) + 1)
        result['n_simulations'] = len(sums)
        result['method'] = 'fixed_forecasts'
        result['status'] = 'ok'
    return result
