import keras
import numpy as np

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train.reshape(x_train.shape[0], -1)
x_test = x_test.reshape(x_test.shape[0], -1)

x_train = x_train/127.5 - 0.5
x_test = x_test/127.5 - 0.5

y_train_categorical = np.array(keras.utils.to_categorical(y_train, 10))
y_test_categorical = np.array(keras.utils.to_categorical(y_test, 10))