import numpy as np
from typing import cast
from src.model import Model
from src.layer.activation.activation import Activation
from src.layer.affine_activation import AffineTransform
from src.loss.loss import Loss
from src.optimizer.adam import Adam


def test_linear_regression_recovers_true_weights():
    true_weights = np.array([2.5, -1.0, 0.75, 4.0])
    true_bias = -0.3

    data_rng = np.random.default_rng(1234)
    X = data_rng.normal(size=(512, 4))
    noise = data_rng.normal(scale=0.02, size=512)
    Y = X @ true_weights + true_bias + noise

    AffineTransform.rng = np.random.default_rng(0)
    model = Model([AffineTransform(4, 1, Activation.identity(), Adam)], Loss.mse())

    model.train(
        X,
        Y[:, None],
        epochs=200,
        batch_size=32,
    )

    layer: AffineTransform = cast(AffineTransform, model.layers[0])
    np.testing.assert_allclose(layer.matrix[0], true_weights, atol=0.2, rtol=0.1)
    np.testing.assert_allclose(layer.bias[0], true_bias, atol=0.2, rtol=0.1)
