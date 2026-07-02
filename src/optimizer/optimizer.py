from abc import ABC, abstractmethod
from typing import override
import numpy as np
from numpy.typing import NDArray

class LROptimizer(ABC):
    @abstractmethod
    def __init__(self, initial_params: NDArray[np.float64], lr: float = 1e-3) -> None:
        self.initial_params = initial_params
        self.lr = lr
    
    @abstractmethod
    def get_changes(self, gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        pass

    @abstractmethod
    def state_dict(self) -> dict:
        pass
    
    @abstractmethod
    def load_state_dict(self, state: dict) -> None:
        pass