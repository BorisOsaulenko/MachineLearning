from datasets import load_dataset
import numpy as np
from sklearn.model_selection import train_test_split
from src.linear_regression.LinearRegression import LinearRegression

dataset = load_dataset("uoft-cs/cifar10")

X_train = np.array(dataset['train']['img'])
Y_train = np.array(dataset['train']['label'])
X_test = np.array(dataset['test']['img'])
Y_test = np.array(dataset['test']['label'])

reg = LinearRegression()
reg.train(X_train.reshape((X_train.shape[0], -1)), Y_train)

print(reg.weights)
print(reg.MSE(X_test.reshape((X_test.shape[0], -1)), Y_test))