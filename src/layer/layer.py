from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray
from src.layer.activation.activation import Activation

class Layer(ABC):
    _last_a: NDArray[np.float64]
    _last_z: NDArray[np.float64]
    
    activation: Activation
    
    def __init__(self, act: Activation) -> None:
        self.activation = act
    
    @abstractmethod
    def _forward(self, input: NDArray[np.float64]) -> NDArray[np.float64] : pass
    
    def forward(self, input: NDArray[np.float64]) -> NDArray[np.float64] :
        res = self._forward(input)
        return res
    
    @abstractmethod
    def backward(self, delta: NDArray[np.float64], previous_pre_activation: NDArray[np.float64], previous_activation: NDArray[np.float64]) -> NDArray[np.float64] : pass
    
    @abstractmethod
    def update_params(self, learning_rate: np.float64) -> None : pass
    
    def get_activation(self): return self._last_a
    def get_pre_activation(self): return self._last_z
    
    @abstractmethod
    def get_params(self) -> dict : pass
    
    @abstractmethod
    def set_params(self, params: dict) -> None : pass