from abc import ABC, abstractmethod
import numpy as np


class Model(ABC):
    @abstractmethod
    def predict(self, x):
        pass

    def MSE(self, X, Y):
        error_sum = 0
        n = len(X)

        for x, y in zip(X, Y):
            diff = self.predict(x) - y
            error_sum += np.mean(diff ** 2)
        return error_sum / n

    @abstractmethod
    def save_model(self) -> None : pass

    @abstractmethod
    def load_model(self) -> None : pass
