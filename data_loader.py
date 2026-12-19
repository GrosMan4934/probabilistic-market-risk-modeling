import pandas as pd
import numpy as np
from pathlib import Path
import config

class InsufficientHistoryError(ValueError):
    """Истории недостаточно для периода доходностей или обучающего окна."""


def get_data(ticker, data_dir="data", start_date=None, end_date=None,
             allow_partial_history=False):
    """
    Возвращает Series лог-доходностей с датами в индексе.
    InsufficientHistoryError сообщает о неполном покрытии или пустом результате.
    Для полного покрытия нужна цена до start_date и цена не раньше end_date.
    """
    path = Path(data_dir) / f"{ticker}.csv"
    df = pd.read_csv(path, index_col=0, dtype={'Close': str})
    if 'Close' not in df.columns:
        raise ValueError(f"{path} — отсутствует столбец Close.")

    # Проверка дат и хронологический порядок цен
    dates = pd.to_datetime(df.index.astype(str), errors='coerce')
    if dates.isna().any():
        row = np.flatnonzero(dates.isna())[0]
        raise ValueError(f"{path} — некорректная дата в записи {row + 1}, {df.index[row]!r}.")
    if dates.duplicated().any():
        date = dates[dates.duplicated()][0]
        raise ValueError(f"{path} — повторяющаяся дата {date:%Y-%m-%d}.")
    df.index = dates
    df = df.sort_index()

    # Проверка цен до вычисления логарифмов
    close_prices = pd.to_numeric(df['Close'], errors='coerce').to_numpy(dtype=float)
    invalid = ~np.isfinite(close_prices) | (close_prices <= 0)
    if invalid.any():
        row = np.flatnonzero(invalid)[0]
        raise ValueError(
            f"{path} — некорректный Close за {df.index[row]:%Y-%m-%d}, "
            f"{df['Close'].iloc[row]!r}. Требуется конечная положительная цена."
        )
    if len(df) < 2:
        raise InsufficientHistoryError(f"{ticker} — для доходности нужны две цены, в {path} их {len(df)}.")

    # Охват границ по ценам, включая предыдущую цену для первой доходности
    start = pd.Timestamp(start_date) if start_date is not None else None
    end = pd.Timestamp(end_date) if end_date is not None else None
    available = f"{df.index[0]:%Y-%m-%d} — {df.index[-1]:%Y-%m-%d}"
    if not allow_partial_history:
        if start is not None and df.index[0] >= start:
            raise InsufficientHistoryError(
                f"{ticker} — для начала периода {start:%Y-%m-%d} нужна более ранняя цена. "
                f"Доступные цены {available}."
            )
        if end is not None and df.index[-1] < end:
            raise InsufficientHistoryError(
                f"{ticker} — история заканчивается до конца периода {end:%Y-%m-%d}. "
                f"Доступные цены {available}."
            )

    # log(P_t / P_(t-1)) с датой t, затем отбор периода доходностей
    log_prices = np.log(close_prices)
    log_profit = pd.Series(log_prices[1:] - log_prices[:-1], index=df.index[1:], name=ticker)
    log_profit = log_profit.loc[start:end]
    if log_profit.empty:
        raise InsufficientHistoryError(
            f"{ticker} — в периоде {start_date} — {end_date} нет доходностей. "
            f"Доступные цены {available}."
        )
    return log_profit

def train_test_generator(log_profits, train_len=None, test_len=None, test_start=None, test_end=None):
    if train_len is None:
        train_len = config.train_len
    if test_len is None:
        test_len = config.test_len

    # Границы тестового периода
    log_profits = log_profits.loc[:test_end]
    start = train_len
    if test_start is not None:
        start = log_profits.index.searchsorted(pd.Timestamp(test_start), side='left')

    for i in range(start, len(log_profits), test_len):
        if i < train_len:
            raise InsufficientHistoryError(
                f"До начала проверки {log_profits.index[i]:%Y-%m-%d} доступно "
                f"{i} доходностей, для обучения требуется {train_len}."
            )

        train = log_profits.iloc[i-train_len:i]
        test = log_profits.iloc[i:i+test_len]
        yield train, test
