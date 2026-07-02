from src.layer.activation.activation import Activation
import numpy as np
from typing import override
from numpy.typing import NDArray

class ReLu(Activation):
    @override
    def __call__(self, pre_activation: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(0, pre_activation)
    
    @override
    def derivative(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (x > 0).astype(float)