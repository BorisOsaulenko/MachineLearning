import numpy as np
from src.Model import Model
from typing import override
from pathlib import Path


# Xw = Y
# X = USV^T
# X^-1 = VS^-1U^T
# w = VS^-1U^T Y

class LinearRegression(Model):
    weights: np.ndarray
    model_path = Path(__file__).parent / "model.npz"

    def train(self, X: np.ndarray, Y: np.ndarray):
        X = np.column_stack((X, np.ones((X.shape[0], 1))))
        U, S, VT = np.linalg.svd(X, full_matrices=False)
        SInv = np.diag(1 / S)
        self.weights = VT.T @ SInv @ U.T @ Y
        
    @override
    def predict(self, x):
        x = np.concatenate([x, [1]])
        return np.dot(self.weights, x)
    
    @override
    def save_model(self) -> None:
        np.savez(self.model_path, W=self.weights)
        
    @override
    def load_model(self) -> None:
        data = np.load(self.model_path)
        if (not 'W' in data): raise RuntimeError("Model was not saved, cant load")
        self.weights = data['W']
        
    def correct_predictions_percent(self, X, Y, margin) -> float:
        correct = 0
        for x, y in zip(X, Y):
            if (np.mean(self.predict(x) - y) <= margin): correct += 1
            
        return correct/len(X)