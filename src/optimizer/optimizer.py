from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray

class LROptimizer(ABC):
    @abstractmethod
    def get_changes(self, gradient: NDArray[np.float64]) -> NDArray[np.float64] : pass