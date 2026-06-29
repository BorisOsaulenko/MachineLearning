import numpy as np
from NN.integer_recognition.data import x_train, y_train, x_test, y_test
from NN.integer_recognition.affineTransform import AffineTransform

class Model:
    batch_size = 100
    
    layers = [
        AffineTransform(784, 128),
        AffineTransform(128, 10)
    ]
    
    layer_input_activation = []
    layer_input_pre_activation = []
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def __sigmoid_derivative(self, x):
        return self.sigmoid(x) * (1 - self.sigmoid(x))
    
    def predict(self, x):
        self.layer_input_activation = [x]
        self.layer_input_pre_activation = [x]
        z = x
        for layer in self.layers:
            z = layer.apply(z)
            self.layer_input_pre_activation.append(z)
            z = self.sigmoid(z)
            self.layer_input_activation.append(z)
            
        return z
    
    def predict_one(self, x):
        return np.argmax(self.predict(x))
    
    def save_model(self):
        np.savez(
        "model.npz",
        W0=self.layers[0].matrix,
        b0=self.layers[0].bias,
        W1=self.layers[1].matrix,
        b1=self.layers[1].bias,
    )
    
    def load_model(self):
        data = np.load("model.npz")
        self.layers[0].matrix = data["W0"]
        self.layers[0].bias  = data["b0"]
        self.layers[1].matrix = data["W1"]
        self.layers[1].bias  = data["b1"]
    
    def MSE_one(self, X, Y):
        right = 0
        
        for x, y in zip(X, Y):
            pred = self.predict_one(x)
            expected = np.argmax(y)
            if (pred == expected): right += 1

        return right / len(X)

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
            
    def train(self, X, Y):        
        print("Initial MSE: ", self.MSE(x_test, y_test))
        batches_amount = int(len(X)/self.batch_size)
        
        initial_lr = 100
        decay = 0.98

        for (epoch) in range(1, 25):
            X_shuffled, Y_shuffled = self.shuffle_dataset(X, Y)
            for batch in range(batches_amount):
                start = batch * self.batch_size
                end = start + self.batch_size
                X_batch = X_shuffled[start:end]
                Y_batch = Y_shuffled[start:end]
                
                for (x, y) in zip(X_batch, Y_batch): self.__backprop(x, y)
                
                lr = initial_lr * (decay ** epoch)
                for layer in self.layers: layer.appply_change(lr/len(X))

            print(f"MSE after epoch {epoch}: ", self.MSE(x_test, y_test))
            
        self.save_model()
            
                
if __name__ == "__main__":
    m = Model()
    m.load_model()
    
    random = np.random.random(784)
    distribution = m.predict(random)
    print(1000 * distribution)