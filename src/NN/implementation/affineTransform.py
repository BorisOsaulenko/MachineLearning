import numpy as np

class AffineTransform:
    n: int
    m: int
    
    matrix: np.ndarray
    bias: np.ndarray
    
    change_matrix: np.ndarray
    change_bias: np.ndarray
    
    rng = np.random.default_rng()
    
    def __init__(self, m: int, n: int) -> None:
        self.matrix = self.rng.random((n, m)) - 0.5
        self.bias = self.rng.random((n)) - 0.5
        
        self.change_matrix = np.zeros_like(self.matrix)
        self.change_bias = np.zeros_like(self.bias)
        
    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.matrix.dot(x) + self.bias
    
    def register_change(self, matrix: np.ndarray, bias: np.ndarray):
        self.change_matrix += matrix
        self.change_bias += bias
        
    def appply_change(self, coeff: float):
        self.matrix -= coeff * self.change_matrix
        self.bias -= coeff * self.change_bias
        
        self.change_matrix = np.zeros_like(self.matrix)
        self.change_bias = np.zeros_like(self.bias)