from src.layer.activation.activation import Activation
import numpy as np
from typing import override
from numpy.typing import NDArray

class Identity(Activation):
    @override
    def __call__(self, pre_activation: NDArray[np.float64]) -> NDArray[np.float64]:
        return pre_activation
    
    @override
    def derivative(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ones_like(x)