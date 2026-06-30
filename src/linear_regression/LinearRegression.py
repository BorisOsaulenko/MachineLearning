import numpy as np

# Xw = Y
# X = USV^T
# X^-1 = VS^-1U^T
# w = VS^-1U^T Y

class LinearRegression:
    weights: np.ndarray
    
    def __init__(self) -> None:
        pass
    
    def train(self, X: np.ndarray, Y: np.ndarray):
        X = np.column_stack((X, np.ones((X.shape[0], 1))))
        U, S, VT = np.linalg.svd(X, full_matrices=False)
        SInv = np.diag(1 / S)
        self.weights = VT.T @ SInv @ U.T @ Y
        
    def predict(self, x):
        x = np.concatenate([x, [1]])
        return np.dot(self.weights, x)
    
    def MSE(self, X, Y):
        error_sum = 0
        n = len(X)

        for x, y in zip(X, Y):
            diff = self.predict(x) - y
            error_sum += np.mean(diff ** 2)

        return error_sum / n
    