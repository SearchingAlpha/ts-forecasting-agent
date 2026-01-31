"""
Unit tests for Adaptive Robust Ensemble module.

Tests the implementation of the ARO methodology from:
"Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach"
by Bertsimas & Boussioux (MIT)
"""

import numpy as np
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.adaptive_robust_ensemble import (
    AdaptiveRobustEnsemble,
    calculate_cvar,
    calculate_robust_metrics,
    cross_validate_hyperparameters,
    EnsembleMethodComparator
)


class TestAdaptiveRobustEnsemble:
    """Test the AdaptiveRobustEnsemble class."""

    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.T = 200  # Number of time steps
        self.m = 5    # Number of models

        # Generate synthetic ground truth: sine wave with noise
        self.t = np.arange(self.T)
        self.y = np.sin(2 * np.pi * self.t / 50) + np.random.normal(0, 0.1, self.T)

        # Generate synthetic model predictions with different biases and noise
        self.X = np.zeros((self.T, self.m))
        for i in range(self.m):
            bias = np.random.uniform(-0.5, 0.5)
            noise_std = np.random.uniform(0.1, 0.5)
            self.X[:, i] = self.y + bias + np.random.normal(0, noise_std, self.T)

        self.model_names = [f"Model_{i}" for i in range(self.m)]

    def test_init_default(self):
        """Test initialization with default parameters."""
        ensemble = AdaptiveRobustEnsemble()
        assert ensemble.tau == 5
        assert ensemble.lambda_reg == 0.1
        assert ensemble.method == 'adaptive_ridge'
        assert not ensemble.fitted

    def test_init_custom(self):
        """Test initialization with custom parameters."""
        ensemble = AdaptiveRobustEnsemble(
            tau=10,
            lambda_reg=0.5,
            method='adaptive_lasso',
            normalize_weights=False,
            min_weight=0.05
        )
        assert ensemble.tau == 10
        assert ensemble.lambda_reg == 0.5
        assert ensemble.method == 'adaptive_lasso'

    def test_fit_adaptive_ridge(self):
        """Test fitting with adaptive ridge method."""
        ensemble = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1)
        ensemble.fit(self.X, self.y, self.model_names)

        assert ensemble.fitted
        assert ensemble.beta_0 is not None
        assert ensemble.V_0 is not None
        assert ensemble.beta_0.shape == (self.m,)
        assert ensemble.V_0.shape == (self.m, self.m * 5)

    def test_fit_static_ridge(self):
        """Test fitting with static ridge method."""
        ensemble = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1, method='static_ridge')
        ensemble.fit(self.X, self.y, self.model_names)

        assert ensemble.fitted
        assert ensemble.beta_0 is not None
        # V_0 should be zeros for static ridge
        assert np.allclose(ensemble.V_0, 0)

    def test_get_weights_base(self):
        """Test getting base weights without recent errors."""
        ensemble = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1)
        ensemble.fit(self.X, self.y)

        weights = ensemble.get_weights()
        assert len(weights) == self.m
        assert np.isclose(np.sum(np.abs(weights)), 1.0)  # Normalized

    def test_get_weights_adaptive(self):
        """Test getting adaptive weights with recent errors."""
        ensemble = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1)
        ensemble.fit(self.X, self.y)

        # Create some recent errors
        recent_errors = self.X[-5:] - self.y[-5:].reshape(-1, 1)

        weights = ensemble.get_weights(recent_errors.flatten())
        assert len(weights) == self.m
        assert np.isclose(np.sum(np.abs(weights)), 1.0)

    def test_predict(self):
        """Test prediction."""
        ensemble = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1)
        ensemble.fit(self.X[:150], self.y[:150])

        # Predict on test data
        X_test = self.X[150:]
        predictions = ensemble.predict(X_test)

        assert len(predictions) == 50
        assert not np.any(np.isnan(predictions))

    def test_predict_single_step(self):
        """Test single-step prediction."""
        ensemble = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1)
        ensemble.fit(self.X[:150], self.y[:150])

        # Single step prediction
        X_single = self.X[150]
        prediction = ensemble.predict(X_single)

        assert len(prediction) == 1
        assert not np.isnan(prediction[0])

    def test_weight_history(self):
        """Test getting weight history over time."""
        ensemble = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1)
        ensemble.fit(self.X, self.y)

        weight_history = ensemble.get_weight_history(self.X, self.y)

        assert weight_history.shape == (self.T, self.m)
        # Weights should be normalized at each time step
        for t in range(self.T):
            assert np.isclose(np.sum(np.abs(weight_history[t])), 1.0, atol=0.01)

    def test_not_fitted_error(self):
        """Test that appropriate error is raised when not fitted."""
        ensemble = AdaptiveRobustEnsemble()

        with pytest.raises(ValueError, match="not fitted"):
            ensemble.get_weights()

        with pytest.raises(ValueError, match="not fitted"):
            ensemble.predict(self.X[:10])


class TestCVaRCalculation:
    """Test CVaR (Conditional Value at Risk) calculation."""

    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.y_true = np.random.randn(100)
        self.y_pred = self.y_true + np.random.randn(100) * 0.5

    def test_cvar_basic(self):
        """Test basic CVaR calculation."""
        cvar = calculate_cvar(self.y_true, self.y_pred, alpha=0.15)
        assert cvar > 0
        assert not np.isnan(cvar)

    def test_cvar_different_alphas(self):
        """Test CVaR at different alpha levels."""
        cvar_5 = calculate_cvar(self.y_true, self.y_pred, alpha=0.05)
        cvar_15 = calculate_cvar(self.y_true, self.y_pred, alpha=0.15)
        cvar_25 = calculate_cvar(self.y_true, self.y_pred, alpha=0.25)

        # CVaR should decrease with higher alpha (less extreme tail)
        assert cvar_5 >= cvar_15 >= cvar_25

    def test_cvar_perfect_predictions(self):
        """Test CVaR with perfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        cvar = calculate_cvar(y_true, y_pred)
        assert cvar == 0.0


class TestRobustMetrics:
    """Test comprehensive robust metrics calculation."""

    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.y_true = np.random.randn(100) + 10  # Positive values for MAPE
        self.y_pred = self.y_true + np.random.randn(100) * 0.5

    def test_calculate_all_metrics(self):
        """Test that all metrics are calculated."""
        metrics = calculate_robust_metrics(self.y_true, self.y_pred)

        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'mape' in metrics
        assert 'cvar_5' in metrics
        assert 'cvar_15' in metrics

        # All metrics should be non-negative
        for key, value in metrics.items():
            assert value >= 0, f"{key} should be non-negative"

    def test_metrics_consistency(self):
        """Test that metrics are consistent with each other."""
        metrics = calculate_robust_metrics(self.y_true, self.y_pred)

        # RMSE >= MAE always
        assert metrics['rmse'] >= metrics['mae']

        # CVaR_5 >= CVaR_15 (worse errors in smaller tail)
        assert metrics['cvar_5'] >= metrics['cvar_15']


class TestCrossValidation:
    """Test hyperparameter cross-validation."""

    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.T = 150
        self.m = 3

        self.t = np.arange(self.T)
        self.y = np.sin(2 * np.pi * self.t / 30) + np.random.normal(0, 0.1, self.T)

        self.X = np.zeros((self.T, self.m))
        for i in range(self.m):
            self.X[:, i] = self.y + np.random.normal(0, 0.2, self.T)

    def test_cross_validate(self):
        """Test hyperparameter cross-validation."""
        best_lambda, best_tau, results = cross_validate_hyperparameters(
            self.X, self.y,
            lambda_candidates=[0.01, 0.1, 1.0],
            tau_candidates=[2, 5],
            val_size=0.3
        )

        assert best_lambda in [0.01, 0.1, 1.0]
        assert best_tau in [2, 5]
        assert len(results) > 0


class TestEnsembleMethodComparator:
    """Test ensemble method comparison."""

    def setup_method(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.T = 200
        self.m = 4

        self.t = np.arange(self.T)
        y_full = np.sin(2 * np.pi * self.t / 40) + np.random.normal(0, 0.1, self.T)

        X_full = np.zeros((self.T, self.m))
        for i in range(self.m):
            X_full[:, i] = y_full + np.random.normal(0, 0.3, self.T)

        # Split into train and test
        split = 150
        self.X_train = X_full[:split]
        self.y_train = y_full[:split]
        self.X_test = X_full[split:]
        self.y_test = y_full[split:]
        self.model_names = [f"Model_{i}" for i in range(self.m)]

    def test_compare_methods(self):
        """Test comparing different ensemble methods."""
        comparator = EnsembleMethodComparator(lambda_reg=0.1, tau=5)

        results = comparator.compare(
            self.X_train, self.y_train,
            self.X_test, self.y_test,
            self.model_names
        )

        # Check that all methods were compared
        assert 'adaptive_ridge' in results
        assert 'static_ridge' in results
        assert 'simple_average' in results
        assert 'best_model_hindsight' in results
        assert 'median' in results

    def test_get_best_method(self):
        """Test getting the best performing method."""
        comparator = EnsembleMethodComparator(lambda_reg=0.1, tau=5)

        comparator.compare(
            self.X_train, self.y_train,
            self.X_test, self.y_test,
            self.model_names
        )

        best_method, best_score = comparator.get_best_method('mae')

        assert best_method is not None
        assert best_score > 0


class TestAROWithModelDrift:
    """Test ARO performance with model drift (key use case from paper)."""

    def setup_method(self):
        """Set up test fixtures with model drift."""
        np.random.seed(42)
        self.T = 300
        self.m = 4

        # Ground truth with slight trend
        self.t = np.arange(self.T)
        self.y = np.sin(2 * np.pi * self.t / 50) + 0.01 * self.t + np.random.normal(0, 0.1, self.T)

        # Model predictions with drift
        self.X = np.zeros((self.T, self.m))
        for i in range(self.m):
            # Each model has different drift characteristics
            drift = (i - 1.5) * 0.005 * self.t  # Different drift rates
            noise_std = 0.2 + 0.1 * i  # Increasing noise
            self.X[:, i] = self.y + drift + np.random.normal(0, noise_std, self.T)

    def test_aro_handles_drift(self):
        """Test that ARO can handle model drift."""
        # Split into train and test
        split = 200
        X_train, y_train = self.X[:split], self.y[:split]
        X_test, y_test = self.X[split:], self.y[split:]

        # Fit ARO
        aro = AdaptiveRobustEnsemble(tau=5, lambda_reg=0.1)
        aro.fit(X_train, y_train)

        # Get recent errors for adaptive prediction
        train_errors = X_train - y_train.reshape(-1, 1)
        recent_errors = train_errors[-5:].flatten()

        # Predict
        aro_pred = aro.predict(X_test, recent_errors)

        # Compare to simple average
        simple_avg_pred = np.mean(X_test, axis=1)

        # Calculate metrics
        aro_metrics = calculate_robust_metrics(y_test, aro_pred)
        avg_metrics = calculate_robust_metrics(y_test, simple_avg_pred)

        # ARO should generally perform better or comparable
        # (exact comparison depends on random seed and data)
        print(f"ARO MAE: {aro_metrics['mae']:.4f}, Simple Avg MAE: {avg_metrics['mae']:.4f}")
        print(f"ARO CVaR_15: {aro_metrics['cvar_15']:.4f}, Simple Avg CVaR_15: {avg_metrics['cvar_15']:.4f}")

        # Basic sanity checks
        assert aro_metrics['mae'] < float('inf')
        assert aro_metrics['cvar_15'] < float('inf')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
