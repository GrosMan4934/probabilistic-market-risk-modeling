import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory
import pandas as pd
from tqdm.auto import tqdm
import config
from data_loader import get_data, train_test_generator, InsufficientHistoryError
from evaluation import main_evaluation, forecast_columns
from models.gbm import GBM
from models.gmm import GMM_2
from models.msm import MSM_2
from models.heston import Heston

def _create_model(name):
    if name in GBM.distributions:
        return GBM(name)
    if name == 'gmm':
        return GMM_2(random_state=config.seed, kmeans_n_init=config.kmeans_n_init)
    if name == 'msm':
        return MSM_2(random_state=config.seed, kmeans_n_init=config.kmeans_n_init)
    if name == 'heston':
        return Heston()
    raise ValueError(f"Неизвестная модель {name}.")

def run_experiment(model_names=None, stocks=None, verbose=True):
    """Вход: названия моделей и тикеры по одному или списком, флаг вывода прогресса.
    Выход: таблица прогнозов и словарь причин пропуска акций.
    """
    if model_names is None:
        model_names = config.model_names
    if stocks is None:
        stocks = config.stocks
    if isinstance(model_names, str):
        model_names = [model_names]
    if isinstance(stocks, str):
        stocks = [stocks]
    model_names = list(dict.fromkeys(model_names))
    stocks = list(dict.fromkeys(stocks))

    experiment_id = datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    data_settings = dict(
        data_dir=config.data_dir, start_date=config.start_date, end_date=config.end_date,
        allow_partial_history=config.allow_partial_history,
    )
    window_settings = dict(
        train_len=config.train_len, test_len=config.test_len,
        test_start=config.test_start, test_end=config.test_end,
    )
    tables, skipped, calibration = [], {}, []

    # Число блоков зависит от торговых дат каждой акции.
    series = []
    total_blocks = 0
    for number, stock in enumerate(stocks, 1):
        try:
            log_profit = get_data(stock, **data_settings)
            n_blocks = sum(1 for _ in train_test_generator(log_profit, **window_settings))
        except InsufficientHistoryError as error:
            skipped[stock] = str(error)
            if verbose:
                tqdm.write(f"Пропуск {stock}. {error}")
            continue
        series.append((number, stock, log_profit))
        total_blocks += n_blocks * len(model_names)

    with tqdm(total=total_blocks, disable=not verbose, unit='блок') as pbar:
        for number, stock, log_profit in series:
            for name in model_names:
                pbar.set_description(f"Акция {number}/{len(stocks)} — {stock}, {name}")
                model = _create_model(name)
                forecasts = main_evaluation(
                    model, log_profit, pbar=pbar, **window_settings,
                    model_name=name, experiment_id=experiment_id,
                )
                calibration.extend(forecasts.attrs.pop('z2_calibration', []))
                tables.append(forecasts)

    if tables:
        forecasts = pd.concat(tables, ignore_index=True)
    else:
        forecasts = pd.DataFrame(columns=forecast_columns)
    forecasts.attrs['z2_calibration'] = calibration

    settings = {
        'experiment_id': experiment_id, 'stocks': stocks, 'model_names': model_names,
        **data_settings, **window_settings,
        'forecast_horizon': config.forecast_horizon,
        'alpha': config.alpha, 'seed': config.seed,
        'z2_n_simulations': config.z2_n_simulations,
        'gmm_msm_init': 'kmeans', 'kmeans_n_init': config.kmeans_n_init, 'em_starts': 1,
        'warm_start_models': [name for name in model_names if name in ('gmm', 'msm')],
        'fit_error': 'stop', 'skipped': skipped,
    }
    if 'heston' in model_names:
        settings['heston'] = {
            'method': 'L-BFGS-B', 'rho': Heston.rho,
            'kappa_bounds': Heston.kappa_bounds, 'a_bounds': Heston.a_bounds,
            'starts': Heston.starts if config.train_len == 252 else Heston.starts[:1],
        }
    packages = ['numpy', 'pandas', 'scipy', 'numba', 'scikit-learn', 'tqdm']
    versions = {'python': python_version()}
    for package in packages:
        versions[package] = version(package)

    # Папка запуска получает своё имя после записи всех файлов.
    results = Path('results')
    results.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=results) as temp_dir:
        folder = Path(temp_dir)
        forecasts.to_csv(folder / 'forecasts.csv', index=False)
        if calibration:
            pd.DataFrame(calibration).to_csv(folder / 'z2_calibration.csv', index=False)
        for filename, data in [('settings.json', settings), ('versions.json', versions)]:
            with (folder / filename).open('w', encoding='utf-8') as file:
                json.dump(data, file, ensure_ascii=False, indent=4, default=str)
        folder.rename(results / experiment_id)

    if verbose:
        print(f"Результаты сохранены в {results / experiment_id}")
    return forecasts, skipped

if __name__ == '__main__':
    run_experiment()
