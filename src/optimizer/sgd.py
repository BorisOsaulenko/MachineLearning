from typing import override
import numpy as np
from numpy.typing import NDArray
from src.optimizer.optimizer import LROptimizer

class SGD(LROptimizer):
    lr = 1e-3
    
    @override
    def __init__(self, init_params: NDArray[np.float64]):
        pass

    @override
    def get_changes(self, gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.lr * gradient

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass