from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray

class Activation(ABC):
    
    @abstractmethod
    def __call__(self, pre_activation: NDArray[np.float64]) -> NDArray[np.float64] : pass
    
    @abstractmethod
    def derivative(self, x: NDArray[np.float64]) -> NDArray[np.float64] : pass
    
    @staticmethod
    def identity() -> 'Activation':
        from src.layer.activation.identity import Identity
        return Identity()
    
    @staticmethod
    def relu() -> 'Activation':
        from src.layer.activation.relu import ReLu        
        return ReLu()
    
    @staticmethod
    def sigmoid() -> 'Activation':
        from src.layer.activation.sigmoid import Sigmoid        
        return Sigmoid()