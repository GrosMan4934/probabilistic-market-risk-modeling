from abc import ABC, abstractmethod
import numpy as np

class BaseTimeSeriesModel(ABC):
    """
    Абстрактный базовый класс для всех моделей временных рядов.
    Гарантирует, что любая новая модель будет иметь нужные методы.
    """
    @abstractmethod
    def fit(self, x: np.ndarray, init_p=None):
        pass

    @abstractmethod
    def fit_n(self, x: np.ndarray, n_init: int = 10, pbar=None):
        pass

    @abstractmethod
    def llh(self, data: np.ndarray) -> float:
        pass

    def initialize_state(self, history: np.ndarray):
        """После обучения восстановить состояние на конец известной истории."""
        pass

    @abstractmethod
    def predict_risk(self, alpha: float) -> dict:
        """Вход: вероятность нижнего хвоста.
        Выход: {'q': квантиль доходности следующего дня,
                'e': средняя доходность ниже этого квантиля}.
        """
        pass

    @abstractmethod
    def sample_tail(self, alpha: float, q: float, size: int, rng: np.random.Generator) -> np.ndarray:
        """Сгенерировать size доходностей ниже прогнозного квантиля q уровня alpha."""
        pass

    def update_state(self, observed_return: float):
        """Учесть доходность завершившегося дня после всех прогнозов на него."""
        pass

    @abstractmethod
    def cdf(self, x: np.ndarray, history: np.ndarray = None, **kwargs) -> np.ndarray:
        pass

    @abstractmethod
    def params_get(self):
        pass
