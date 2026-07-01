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
reg.load_model()
reg.save_model()

print(reg.correct_predictions_percent(X_test.reshape((X_test.shape[0], -1)), Y_test, 0.5))