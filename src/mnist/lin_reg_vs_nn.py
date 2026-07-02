from src.mnist.data import x_train, x_test, y_test_categorical, y_test, y_train, y_train_categorical
from src.layer.affine_activation import AffineTransform
from src.layer.activation.activation import Activation
from src.model import Model
from src.loss.loss import Loss
from src.optimizer.adam import Adam
import numpy as np

# reg = Model(
#         [
#             AffineTransform(x_train.shape[1], 1, Activation.identity(), Adam)
#         ], 
#         Loss.mse()
#     )

# reg.load_model("src/mnist/lin_reg_model.npy")
# reg.train(x_train, y_train, epochs=5, batch_size=16)
# reg.save_model("src/mnist/lin_reg_model.npy")

# print("LinReg MSE: ", reg.mean_loss(x_test, y_test))
# correct = 0
# for x, y in zip(x_test, y_test):
#     pred = reg.predict(x)
#     if (round(pred[0]) == y):
#         correct += 1
        
# print("LinReg Accuracy: ", correct / len(y_test))

nn = Model(
        [
            AffineTransform(x_train.shape[1], 128, Activation.sigmoid(), Adam),
            AffineTransform(128, 32, Activation.sigmoid(), Adam),
            AffineTransform(32, y_train_categorical.shape[1], Activation.sigmoid(), Adam)
        ],
        Loss.mse()
    )

# nn.load_model("src/mnist/nn_model.npy")
nn.train(x_train, y_train_categorical, epochs=5)
# nn.save_model("src/mnist/nn_model.npy")

print("NN MSE: ", nn.mean_loss(x_test, y_test_categorical))
correct = 0
for x, y in zip(x_test, y_test):
    pred = nn.predict(x)
    if (np.argmax(pred) == y):
        correct += 1
        
print("NN Accuracy: ", correct / len(y_test))