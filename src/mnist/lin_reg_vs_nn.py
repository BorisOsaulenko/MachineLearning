from src.mnist.data import x_train, x_test, y_test_categorical, y_test, y_train, y_train_categorical
from src.layer.affine_activation import AffineTransform
from src.layer.activation.activation import Activation
from src.Model import Model
from src.loss.loss import Loss
from src.lr_scheduler.reduce_plateau import ReducePlateau
import numpy as np

scheduler = ReducePlateau(initial_lr=np.float64(0.001), factor=0.5, patience=10, min_lr=np.float64(1e-10))
reg = Model([AffineTransform(x_train.shape[1], 1, Activation.identity())], Loss.mse(), scheduler)
reg.load_model("src/mnist/lin_reg_model.npy")
# reg.train(x_train, y_train, epochs=5, learning_rate=0.001, batch_size=16, X_test=x_test, Y_test=y_test)
# reg.save_model("src/mnist/lin_reg_model.npy")

print("LinReg MSE: ", reg.mean_loss(x_test, y_test))
correct = 0
for x, y in zip(x_test, y_test):
    pred = reg.predict(x)
    if (round(pred[0]) == y):
        correct += 1
        
print("LinReg Accuracy: ", correct / len(y_test))

nn = Model([AffineTransform(x_train.shape[1], 128, Activation.sigmoid()),
                AffineTransform(128, 32, Activation.sigmoid()),
                AffineTransform(32, y_train_categorical.shape[1], Activation.sigmoid())], Loss.mse(), scheduler)

nn.load_model("src/mnist/nn_model.npy")
# nn.train(x_train, y_train_categorical, epochs=5, learning_rate=0, X_test=x_test, Y_test=y_test_categorical)
# nn.save_model("src/mnist/nn_model.npy")

print("NN MSE: ", nn.mean_loss(x_test, y_test_categorical))
correct = 0
for x, y in zip(x_test, y_test):
    pred = nn.predict(x)
    if (np.argmax(pred) == y):
        correct += 1
        
print("NN Accuracy: ", correct / len(y_test))