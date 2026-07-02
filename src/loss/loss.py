from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray

class Loss(ABC):
    @abstractmethod
    def __call__(self, predicted: NDArray[np.float64], expected: NDArray[np.float64]) -> np.float64 : pass
    
    @abstractmethod
    def derivative(self, predicted: NDArray[np.float64], expected: NDArray[np.float64]) -> NDArray[np.float64] : pass
    
    @staticmethod
    def mse() -> 'Loss':
        from src.loss.mse import MSE
        return MSE()