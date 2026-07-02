from datasets import load_dataset
import numpy as np
from src.Model import Model
from src.loss.loss import Loss
from src.layer.affine_activation import AffineTransform
from src.layer.activation.activation import Activation
from src.lr_scheduler.reduce_plateau import ReducePlateau

dataset = load_dataset("uoft-cs/cifar10")

X_train = np.array(dataset['train']['img'])
Y_train = np.array(dataset['train']['label'])
X_test = np.array(dataset['test']['img'])
Y_test = np.array(dataset['test']['label'])

X_train_flattened = X_train.reshape((X_train.shape[0], -1))
X_test_flattened = X_test.reshape((X_test.shape[0], -1))

print(X_train_flattened.shape, Y_train.shape, X_test_flattened.shape, Y_test.shape)

scheduler = ReducePlateau(initial_lr=np.float64(2e-8), factor=0.5, patience=10, min_lr=np.float64(1e-10))
reg = Model([AffineTransform(X_train_flattened.shape[1], 1, Activation.identity())], Loss.mse(), scheduler)
# reg.load_model("src/CNN/lin_reg.npy")
reg.train(X_train_flattened, Y_train, epochs=200, learning_rate=np.float64(1e-8), batch_size=300)
reg.save_model("src/CNN/lin_reg.npy")

print("LinReg MSE: ", reg.mean_loss(X_test_flattened, Y_test))