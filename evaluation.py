from time import perf_counter
import numpy as np
import pandas as pd
import config
from data_loader import train_test_generator
from statistics_backtesting import (
    kupiec_test, christoffersen_independence_test, update_z2_simulations, z2_statistic,
)

forecast_columns = [
    'date', 'stock', 'model', 'alpha', 'r', 'q', 'e', 'ES_loss', 'exception',
    'train_start', 'train_end', 'fit_date', 'train_len', 'fit_status',
    'fit_seconds', 'seed', 'experiment_id', 'last_observed_date',
]
group_columns = ['experiment_id', 'stock', 'model', 'alpha']

def main_evaluation(model, log_profit, pbar=None, *, train_len=None,
                    test_len=None, test_start=None, test_end=None,
                    alpha=None, model_name=None, experiment_id='manual'):
    """Вход: модель, ряд доходностей одной акции с датами и настройки расчёта.
    Выход: таблица с одной строкой на день, калибровка Z2 в attrs.
    """
    if alpha is None:
        alpha = config.alpha
    if model_name is None:
        model_name = getattr(model, 'type', type(model).__name__)

    stock = log_profit.name
    seed = getattr(model, 'random_state', config.seed)
    rows = []
    params = None

    # Для Z2 сохраняем прежний поток симуляций основного уровня.
    sums = None
    if config.z2_n_simulations is not None:
        sums = np.zeros(config.z2_n_simulations)
        child_seed = np.random.SeedSequence(config.seed).spawn(1)[0]
        rng = np.random.default_rng(child_seed)

    for train, test in train_test_generator(
        log_profit, train_len=train_len, test_len=test_len,
        test_start=test_start, test_end=test_end,
    ):
        # Обучаемся после закрытия последнего дня окна.
        train_start, train_end = train.index[0], train.index[-1]
        fit_date = train_end
        train_values = train.to_numpy()
        try:
            start = perf_counter()
            model.fit(train_values, params)
            fit_seconds = perf_counter() - start
            if hasattr(model, 'bic') and not np.isfinite(model.bic):
                raise ValueError("Получено нечисловое или бесконечное значение BIC.")
            model.initialize_state(train_values)
        except Exception as error:
            raise RuntimeError(
                f"Ошибка обучения {model_name} для {stock} на окне "
                f"{train_start:%Y-%m-%d} — {train_end:%Y-%m-%d}. {error}"
            ) from error
        params = model.params

        last_observed_date = train_end
        for date in test.index:
            # Прогноз и симуляции Z2 до поступления доходности за день.
            try:
                risk = model.predict_risk(alpha)
                q, e = risk['q'], risk['e']
                if not np.isfinite(q) or not np.isfinite(e) or e > q or e >= 0:
                    raise ValueError(f"Некорректный прогноз q={q}, e={e}.")
                if sums is not None:
                    update_z2_simulations(sums, model, alpha, q, e, rng)
            except ValueError as error:
                raise ValueError(
                    f"{stock}, {model_name}, {date:%Y-%m-%d}, alpha={alpha}, "
                    f"окно {train_start:%Y-%m-%d} — {train_end:%Y-%m-%d}. {error}"
                ) from error

            r = test.at[date]
            rows.append((
                date, stock, model_name, alpha, r, q, e, -e, int(r < q),
                train_start, train_end, fit_date, len(train), 'ok',
                fit_seconds, seed, experiment_id, last_observed_date,
            ))

            model.update_state(r)
            last_observed_date = date

        if pbar is not None: pbar.update(1)

    forecasts = pd.DataFrame(rows, columns=forecast_columns)
    calibration = []
    if sums is not None and not forecasts.empty:
        z2 = z2_statistic(forecasts['r'], forecasts['q'], forecasts['e'], alpha, sums)
        calibration.append({
            'experiment_id': experiment_id, 'stock': stock, 'model': model_name, 'alpha': alpha,
            'start_date': str(forecasts['date'].iloc[0].date()),
            'end_date': str(forecasts['date'].iloc[-1].date()), **z2,
        })
    forecasts.attrs['z2_calibration'] = calibration
    return forecasts

def fz0_loss(r, q, e, alpha):
    """Вход: доходности r, прогнозы q и e в шкале доходностей, 0 < alpha < 1.
    Выход: ежедневные потери FZ0 по формуле (6) Patton, Ziegel и Chen (2019).
    """
    r = np.asarray(r, dtype=float)
    q = np.asarray(q, dtype=float)
    e = np.asarray(e, dtype=float)
    if not np.all(np.isfinite(e) & (e < 0)):
        raise ValueError("Для FZ0 требуется конечное e < 0.")

    # При исключении учитываем глубину пробоя VaR.
    excess = np.maximum(q - r, 0)
    return excess / (alpha * (-e)) + q / e + np.log(-e) - 1

def testing(I, alpha=0.01, threshold_p_value=0.05, *, z2_calibration=None):
    """Вход: таблица прогнозов или периоды с рядами 0/1 и заданным alpha.
    Выход: печатная сводка и словарь результатов по каждому запуску, акции,
    модели и уровню alpha. Калибровку Z2 берём из таблицы прогнозов или отдельного CSV.
    """
    if isinstance(I, pd.DataFrame):
        results = {}
        if z2_calibration is None:
            z2_calibration = I.attrs.get('z2_calibration', [])
        calibration = {}
        if len(z2_calibration):
            calibration = pd.DataFrame(z2_calibration).set_index(group_columns).to_dict('index')

        groups = I.groupby(group_columns, sort=False, dropna=False)
        for key, forecasts in groups:
            experiment_id, stock, model, level = key
            forecasts = forecasts.sort_values('date')
            exceptions = forecasts['exception'].to_numpy()
            r = forecasts['r'].to_numpy()
            q = forecasts['q'].to_numpy()

            n = len(exceptions)
            n_exceptions = int(exceptions.sum())
            expected = n * level
            rate = n_exceptions / n
            mean_loss = np.mean((level - exceptions) * (r - q))

            kupiec = kupiec_test(exceptions, level)
            christoffersen = christoffersen_independence_test(exceptions)
            tests = [kupiec, christoffersen]
            results[key] = {
                'n_obs': n, 'n_exceptions': n_exceptions,
                'expected_exceptions': expected, 'exception_rate': rate,
                'mean_quantile_loss': mean_loss,
                'kupiec': kupiec, 'christoffersen_independence': christoffersen,
            }

            print(f"\n{experiment_id}, {stock}, {model}, alpha={level}")
            print(f"  Дней = {n}, исключений = {n_exceptions}, "
                  f"ожидалось = {expected:g}, доля = {rate:.2%}")
            print(f"  Средний quantile loss = {mean_loss:.6g}")

            # В старых запусках сохранялись только прогнозы VaR.
            if 'e' in forecasts and forecasts['e'].notna().any():
                e = forecasts['e'].to_numpy()
                mean_fz0 = np.mean(fz0_loss(r, q, e, level))
                z2 = z2_statistic(r, q, e, level)
                # Для среза дат оставляем только фактическую статистику.
                saved = calibration.get(key)
                dates = forecasts['date']
                if (saved and saved['n_obs'] == n
                        and pd.Timestamp(saved['start_date']) == pd.Timestamp(dates.iloc[0])
                        and pd.Timestamp(saved['end_date']) == pd.Timestamp(dates.iloc[-1])
                        and np.isclose(saved['statistic'], z2['statistic'], rtol=1e-10, atol=1e-12)):
                    z2.update(status='ok', p_value=saved['p_value'], method=saved['method'],
                              n_simulations=saved['n_simulations'])
                results[key]['mean_fz0_loss'] = mean_fz0
                results[key]['z2'] = z2
                print(f"  Средняя потеря FZ0 = {mean_fz0:.6g}")
                tests.append(z2)

            for result in tests:
                p_value = result['p_value']
                p_text = f"{p_value:.5g}" if p_value is not None else '—'
                name = 'Z2' if result['test'] == 'z2' else result['test']
                print(f"  {name}: p-value = {p_text}, status = {result['status']}")
        return results

    results = {'kupiec': [], 'christoffersen_independence': []}

    for period in I:
        results['kupiec'].append(kupiec_test(period, alpha))
        results['christoffersen_independence'].append(christoffersen_independence_test(period))

    print("Всего периодов:", len(results['kupiec']))
    print("Уровень значимости:", threshold_p_value)

    for test_name, test_results in results.items():
        rejected = 0
        informative = 0

        for result in test_results:
            if result['status'] == 'ok':
                informative += 1
                if result['p_value'] <= threshold_p_value: rejected += 1

        insufficient = len(test_results) - informative
        print(f"{test_name}: отклонено = {rejected}; не отклонено = {informative - rejected}; "
              f"недостаточно информации = {insufficient}")

    return results
