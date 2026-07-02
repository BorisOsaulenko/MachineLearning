from typing import override
import numpy as np
from src.loss.loss import Loss
from numpy.typing import NDArray

class MSE(Loss):
    @override
    def __call__(self, predicted: NDArray[np.float64], expected: NDArray[np.float64]) -> np.float64:
        return np.mean((predicted - expected) ** 2)
    
    @override
    def derivative(self, predicted: NDArray[np.float64], expected: NDArray[np.float64]) -> NDArray[np.float64]:
        return 2 * (predicted - expected) / predicted.size