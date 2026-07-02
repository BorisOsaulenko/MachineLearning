from abc import ABC, abstractmethod
import numpy as np
from src.layer.layer import Layer
from src.loss.loss import Loss
from collections.abc import Sequence
from numpy.typing import NDArray

class Model(ABC):
    layers: Sequence[Layer]
    loss: Loss
    
    def __init__(self, layers: Sequence[Layer], l: Loss) -> None:
        self.layers = layers
        self.loss = l
        
    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        curr = x
        for layer in self.layers: curr = layer.forward(curr)
            
        return curr

    def mean_loss(self, X, Y) -> np.float64:
        total_loss: np.float64 = np.float64(0)
        for x, y in zip(X, Y):
            aL = self.predict(x)
            total_loss += self.loss(aL, y)
            
        return total_loss / X.size
        
    def _backpropagate(self, x, y):
        self.predict(x)
        
        aL = self.layers[-1].get_activation()
        delta = self.loss.derivative(aL, y) * self.layers[-1].activation.derivative(aL)
        
        for i in range(len(self.layers) - 1, 0, -1):
            layer = self.layers[i]
            previous_layer = self.layers[i - 1]
            
            delta = layer.backward(delta, previous_layer.get_pre_activation(), previous_layer.get_activation())

        layer = self.layers[0]
        delta = layer.backward(delta, x, x)
    
    def train(self, X: NDArray[np.float64], Y: NDArray[np.float64], epochs: int, learning_rate: np.float64, batch_size: int = 32, X_test = None, Y_test = None):
        print("Initial mean_loss:", self.mean_loss(X, Y))
        
        for epoch in range(epochs):
            for batch in range(0, len(X), batch_size):
                X_batch = X[batch:batch + batch_size]
                Y_batch = Y[batch:batch + batch_size]
                for x, y in zip(X_batch, Y_batch):
                    self._backpropagate(x, y)
                    
                for layer in self.layers:
                    layer.update_params(learning_rate / batch_size)
               
            if (X_test is not None) and (Y_test is not None):
                print("Epoch", epoch, "mean_loss:", self.mean_loss(X_test, Y_test))
            else:
                print(f"Epoch {epoch} done.")
                

    def save_model(self, path: str):
        np.save(path, [layer.get_params() for layer in self.layers])
        
    def load_model(self, path: str):
        params = np.load(path, allow_pickle=True)
        for layer, param in zip(self.layers, params):
            layer.set_params(param)
        
    def TPR(self, X, Y, margin) -> float:
        true_positive = 0
        for x, y in zip(X, Y):
            if (np.mean(self.predict(x) - y) <= margin): true_positive += 1
            
        return true_positive/len(X)