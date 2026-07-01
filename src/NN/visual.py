from src.NN.implementation.NeuralNetwork import Model
from src.NN.data import x_test, y_test_categorical
from src.NN.implementation.affineTransform import AffineTransform
import matplotlib.pyplot as plt
from src.NN.implementation.NeuralNetwork import NeuralNetwork
import numpy as np

m = NeuralNetwork()
m.load_model()


def show_misses():
    for (x, y) in zip(x_test, y_test_categorical):
        pred = m.predict_one(x)
        expected = np.argmax(y)

        if pred != expected:
            plt.imshow(x.reshape(28, 28), cmap="gray")
            plt.title(f"y={expected}, pred={pred}")
            plt.axis("off")
            plt.show()
            
def show_transform(t: AffineTransform):
    plt.imshow(t.matrix, cmap="gray")

def show_weights_and_bias(layer_index=0):
    layer = m.layers[layer_index]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    im1 = axes[0].imshow(layer.matrix, cmap="gray")
    axes[0].set_title(f"Layer {layer_index} - Weights ({layer.matrix.shape[0]} x {layer.matrix.shape[1]})")
    axes[0].set_xlabel("Input neurons")
    axes[0].set_ylabel("Output neurons")
    plt.colorbar(im1, ax=axes[0])
    
    bias_2d = layer.bias.reshape(-1, 1)
    im2 = axes[1].imshow(bias_2d, cmap="gray", aspect="auto")
    axes[1].set_title(f"Layer {layer_index} - Bias ({layer.bias.shape[0]} neurons)")
    axes[1].set_xlabel("Bias value")
    axes[1].set_ylabel("Neuron index")
    plt.colorbar(im2, ax=axes[1])
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    show_weights_and_bias(0)