from datasets import load_dataset
import numpy as np
from src.model import Model
from src.loss.loss import Loss
from src.layer.affine_activation import AffineTransform
from src.layer.activation.activation import Activation
from src.optimizer.adam import Adam

dataset = load_dataset("uoft-cs/cifar10")

X_train = np.array(dataset['train']['img'])
Y_train = np.array(dataset['train']['label'])
X_test = np.array(dataset['test']['img'])
Y_test = np.array(dataset['test']['label'])

X_train_flattened = X_train.reshape((X_train.shape[0], -1))
X_test_flattened = X_test.reshape((X_test.shape[0], -1))

print(X_train_flattened.shape, Y_train.shape, X_test_flattened.shape, Y_test.shape)

layers = [AffineTransform(X_train_flattened.shape[1], 1, Activation.identity(), Adam)]
reg = Model(layers, Loss.mse())
# reg.load_model("src/CNN/lin_reg.npy")
reg.train(X_train_flattened, Y_train, epochs=200, batch_size=300)
reg.save_model("src/CNN/lin_reg.npy")

print("LinReg MSE: ", reg.mean_loss(X_test_flattened, Y_test))