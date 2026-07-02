from typing import override
import numpy as np
from numpy.typing import NDArray
from src.optimizer.optimizer import LROptimizer

class Adam(LROptimizer):
    lr = 1e-3
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    
    @override
    def __init__(self, init_params: NDArray[np.float64], lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

        # moment estimates
        self.m = np.zeros_like(init_params, dtype=np.float64)
        self.v = np.zeros_like(init_params, dtype=np.float64)

    @override
    def get_changes(self, gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        self.v = self.beta2 * self.v + (1 - self.beta2) * (gradient * gradient)

        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)

        update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return update

    def state_dict(self) -> dict:
        return {"t": int(self.t), "m": self.m.copy(), "v": self.v.copy()}

    def load_state_dict(self, state: dict) -> None:
        self.t = int(state.get("t", 0))
        self.m = state.get("m", self.m)
        self.v = state.get("v", self.v)