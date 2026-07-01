from src.linear_regression.LinearRegression import LinearRegression
from src.NN.implementation.NeuralNetwork import NeuralNetwork
from src.NN.data import x_train, x_test, y_test_categorical, y_test, y_train

reg = LinearRegression()
reg.train(x_train, y_train)
print("LinReg MSE: ", reg.MSE(x_test, y_test))

nn = NeuralNetwork()
nn.load_model() # or nn.train(x_train, y_train, x_test, y_test) if not trained yet

print("NN MSE: ", nn.MSE(x_test, y_test_categorical))