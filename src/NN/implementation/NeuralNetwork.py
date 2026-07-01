from typing import override
import numpy as np
import pickle
from src.NN.implementation.affineTransform import AffineTransform
from src.Model import Model
from pathlib import Path


class NeuralNetwork(Model):
    model_path = Path(__file__).parent / "model.pkl"
    
    batch_size = 100
    
    layers = [
        AffineTransform(784, 128),
        AffineTransform(128, 10)
    ]
    
    layer_input_activation = []
    layer_input_pre_activation = []
    
    def __sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def __sigmoid_derivative(self, x):
        return self.__sigmoid(x) * (1 - self.__sigmoid(x))

    @override
    def predict(self, x):
        self.layer_input_activation = [x]
        self.layer_input_pre_activation = [x]
        z = x
        for layer in self.layers:
            z = layer.apply(z)
            self.layer_input_pre_activation.append(z)
            z = self.__sigmoid(z)
            self.layer_input_activation.append(z)
            
        return z
    
    def predict_one(self, x):
        return np.argmax(self.predict(x))
    
    @override
    def save_model(self):
        with open(self.model_path, "wb") as f:
            pickle.dump(self.layers, f)
    
    @override
    def load_model(self):
        with open(self.model_path, "rb") as f:
            self.layers = pickle.load(f)
    
    def MSE_one(self, X, Y):
        right = 0
        
        for x, y in zip(X, Y):
            pred = self.predict_one(x)
            expected = np.argmax(y)
            if (pred == expected): right += 1

        return right / len(X)

    @override
    def MSE(self, X, Y):
        error_sum = 0
        n = len(X)

        for x, y in zip(X, Y):
            diff = self.predict(x) - y
            error_sum += np.mean(diff ** 2)

        return error_sum / n
    
    def __backprop(self, x, y):
        output = self.predict(x)
        delta: np.ndarray = 2*(output - y)*self.__sigmoid_derivative(self.layer_input_pre_activation[-1])
    
        for i in range(len(self.layers) - 1, -1, -1):
            transformL = self.layers[i]
            
            dW = np.outer(delta, self.layer_input_activation[i])
            db = delta
            delta = transformL.matrix.T.dot(delta)*self.__sigmoid_derivative(self.layer_input_pre_activation[i])
            
            transformL.register_change(dW, db)
            
    def shuffle_dataset(self, X, Y):
        indices = np.random.permutation(len(X))
        return X[indices], Y[indices]
            
    def train(self, X, Y, X_test, Y_test, target = 0.01):        
        batches_amount = int(len(X)/self.batch_size)
        
        lr = 100
        decay = 0.98

        while(self.MSE(X_test, Y_test) > target):
            X_shuffled, Y_shuffled = self.shuffle_dataset(X, Y)
            for batch in range(batches_amount):
                start = batch * self.batch_size
                end = start + self.batch_size
                X_batch = X_shuffled[start:end]
                Y_batch = Y_shuffled[start:end]
                
                for (x, y) in zip(X_batch, Y_batch): self.__backprop(x, y)
                
                lr *= decay
                for layer in self.layers: layer.appply_change(lr/len(X))