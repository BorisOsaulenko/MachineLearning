import unittest
import numpy as np
from LinearRegression import LinearRegression


class TestLinearRegression(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)  # For reproducibility
        self.model = LinearRegression()
    
    def test_linear_regression_four_variables_no_bias(self):
        true_weights = np.array([1.0, 2.0, 3.0, 4.0])
        true_bias = 0.0
        n_samples = 100
        n_features = 4
        
        X = np.random.randn(n_samples, n_features) * 10
        Y = X @ true_weights + true_bias
        
        noise = np.random.normal(0, 0.1, n_samples)
        Y_noisy = Y + noise
        
        self.model.train(X, Y_noisy)
        
        learned_weights = self.model.weights[:-1]  # All but last element
        learned_bias = self.model.weights[-1]      # Last element is bias
        
        np.testing.assert_allclose(learned_weights, true_weights, atol=0.15, err_msg="Learned weights do not match true coefficients")
        
        self.assertAlmostEqual(learned_bias, true_bias, places=1, msg="Learned bias does not match true bias")
    
    def test_predictions_match_true_function(self):
        true_weights = np.array([1.0, 2.0, 3.0, 4.0])
        true_bias = 0.0
        n_samples = 100
        n_features = 4

        X = np.random.randn(n_samples, n_features) * 10
        Y_true = X @ true_weights + true_bias
        noise = np.random.normal(0, 0.1, n_samples)
        Y_noisy = Y_true + noise
        
        self.model.train(X, Y_noisy)
        predictions = np.array([self.model.predict(x) for x in X])
        
        np.testing.assert_allclose(predictions, Y_true, atol=0.2, err_msg="Predictions do not match true function")
    
    def test_high_noise_model_still_recovers_coefficients(self):
        true_weights = np.array([1.0, 2.0, 3.0, 4.0])
        true_bias = 0.0
        n_samples = 200
        n_features = 4
        
        X = np.random.randn(n_samples, n_features) * 10
        Y = X @ true_weights + true_bias
        
        noise = np.random.normal(0, 0.3, n_samples)
        Y_noisy = Y + noise
        
        self.model.train(X, Y_noisy)
        
        learned_weights = self.model.weights[:-1]
        learned_bias = self.model.weights[-1]
        
        np.testing.assert_allclose(learned_weights, true_weights, atol=0.3, err_msg="Weights not recovered with moderate noise")
        self.assertAlmostEqual(learned_bias, true_bias, places=0, msg="Bias not recovered with moderate noise")

if __name__ == '__main__':
    unittest.main()
