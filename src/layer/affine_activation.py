import numpy as np
from src.layer.layer import Layer
from typing import override
from src.layer.activation.activation import Activation
from numpy.typing import NDArray
from typing import cast

class AffineTransform(Layer):
    n: int
    m: int
    
    matrix: NDArray[np.float64]
    bias: NDArray[np.float64]
    
    change_matrix: NDArray[np.float64]
    change_bias: NDArray[np.float64]
    
    rng = np.random.default_rng()
    
    def __init__(self, m: int, n: int, act: Activation) -> None:
        self.activation = act
        self.matrix = self.rng.random((n, m)) - 0.5
        self.bias = self.rng.random((n)) - 0.5
        
        self.change_matrix = np.zeros_like(self.matrix)
        self.change_bias = np.zeros_like(self.bias)
        
    @override
    def _forward(self, input: NDArray[np.float64]) -> NDArray[np.float64]:
        self._last_z = self.matrix.dot(input) + self.bias
        self._last_a = self.activation(self._last_z)
        return self._last_a
    
    @override
    def get_params(self) -> dict:
        return {"matrix": self.matrix, "bias": self.bias}
    
    @override 
    def backward(self, delta: NDArray[np.float64], previous_pre_activation: NDArray[np.float64],  previous_activation: NDArray[np.float64]) -> NDArray[np.float64]:
        dW: NDArray[np.float64] = cast(NDArray[np.float64], np.outer(delta, previous_activation))
        db = delta
        self.register_change(dW, db)
        return self.matrix.T.dot(delta) * self.activation.derivative(previous_pre_activation)
    
    @override
    def set_params(self, params: dict) -> None:
        self.matrix = params["matrix"]
        self.bias = params["bias"]
    
    def register_change(self, matrix: NDArray[np.float64], bias: NDArray[np.float64]):
        self.change_matrix += matrix
        self.change_bias += bias
        
    @override
    def update_params(self, learning_rate: np.float64) -> None:
        self.matrix -= learning_rate * self.change_matrix
        self.bias -= learning_rate * self.change_bias
        
        self.change_matrix = np.zeros_like(self.matrix)
        self.change_bias = np.zeros_like(self.bias)