from src.layer.activation.activation import Activation
import numpy as np
from typing import override
from numpy.typing import NDArray

class Sigmoid(Activation):
    
    @override
    def __call__(self, pre_activation: NDArray[np.float64]) -> NDArray[np.float64]:
        return 1 / (1 + np.exp(-pre_activation))
    
    @override
    def derivative(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        sig = self.__call__(x)
        return sig * (1 - sig)