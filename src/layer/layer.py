from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray
from src.layer.activation.activation import Activation

class Layer(ABC):
    _last_a: NDArray[np.float64]
    _last_z: NDArray[np.float64]
    
    activation: Activation
    
    @abstractmethod
    def _forward(self, input: NDArray[np.float64]) -> NDArray[np.float64] : pass
    
    def forward(self, input: NDArray[np.float64]) -> NDArray[np.float64] :
        res = self._forward(input)
        return res
    
    @abstractmethod
    def backward(self, delta: NDArray[np.float64], previous_pre_activation: NDArray[np.float64], previous_activation: NDArray[np.float64]) -> NDArray[np.float64] : pass
    
    @abstractmethod
    def update_params(self) -> None : pass
    
    def get_activation(self): return self._last_a
    def get_pre_activation(self): return self._last_z
    
    @abstractmethod
    def get_params(self) -> dict : pass

    @abstractmethod
    def set_params(self, params: dict) -> None : pass

    # convenience for saving/loading layer state (including optimizer state)
    def state_dict(self) -> dict:
        """Default state_dict delegates to get_params.

        Layers that need custom behavior can override this.
        """
        return self.get_params()

    def load_state_dict(self, state: dict) -> None:
        """Default loader delegates to set_params.

        Layers that need custom behavior can override this.
        """
        self.set_params(state)