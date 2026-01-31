"""
Adaptive Robust Ensemble for Time Series Forecasting

Implementation based on:
"Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach"
by Dimitris Bertsimas and Leonard Boussioux (MIT)

This module implements the Adaptive Robust Optimization (ARO) framework for building
robust ensembles of time series forecasting models. The key innovation is that model
weights adapt over time based on recent forecast errors using an affine decision rule.

Key Components:
1. Affine Decision Rule: beta_t = beta_0 + V_0 * Z_t
   - beta_0: base weights for each model
   - V_0: adaptation matrix
   - Z_t: recent forecast errors (window of past tau time steps)

2. Adaptive Ridge Formulation:
   min ||y - X_tilde * beta||_2 + lambda * ||beta||_2
   where beta follows the affine decision rule

3. Robustness Guarantees: The formulation protects against model drift
   by adapting weights based on recent performance.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, Lasso
import logging
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)


class AdaptiveRobustEnsemble:
    """
    Adaptive Robust Ensemble for Time Series Forecasting

    Implements the ARO methodology from Bertsimas & Boussioux (2023).
    The ensemble weights adapt over time based on recent forecast errors,
    providing robustness against model drift.

    Parameters:
    -----------
    tau : int
        Window size of past forecast errors to use in the affine decision rule.
        Recommended range: 2-10 (default: 5)

    lambda_reg : float
        Regularization parameter for the Ridge formulation.
        Higher values provide more robustness but may reduce accuracy.
        Recommended range: 0.001-1.0 (default: 0.1)

    method : str
        Ensemble method: 'adaptive_ridge', 'adaptive_lasso', or 'static_ridge'
        (default: 'adaptive_ridge')

    normalize_weights : bool
        Whether to normalize weights to sum to 1 (default: True)

    min_weight : float
        Minimum weight for any model to preserve diversity (default: 0.01)
    """

    def __init__(
        self,
        tau: int = 5,
        lambda_reg: float = 0.1,
        method: str = 'adaptive_ridge',
        normalize_weights: bool = True,
        min_weight: float = 0.01
    ):
        self.tau = tau
        self.lambda_reg = lambda_reg
        self.method = method
        self.normalize_weights = normalize_weights
        self.min_weight = min_weight

        # Model parameters (learned during fit)
        self.beta_0: Optional[np.ndarray] = None  # Base weights
        self.V_0: Optional[np.ndarray] = None     # Adaptation matrix
        self.model_names: Optional[List[str]] = None
        self.n_models: int = 0

        # Training history
        self.training_errors: Optional[np.ndarray] = None
        self.fitted: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_names: Optional[List[str]] = None
    ) -> 'AdaptiveRobustEnsemble':
        """
        Fit the adaptive robust ensemble on training data.

        Parameters:
        -----------
        X : np.ndarray
            Historical forecasts from ensemble members, shape (T, m)
            where T is the number of time steps and m is the number of models.

        y : np.ndarray
            Ground truth values, shape (T,)

        model_names : List[str], optional
            Names of the ensemble member models

        Returns:
        --------
        self : AdaptiveRobustEnsemble
            Fitted ensemble
        """
        T, m = X.shape
        self.n_models = m
        self.model_names = model_names or [f"Model_{i}" for i in range(m)]

        logger.info(f"Fitting Adaptive Robust Ensemble with {m} models and {T} samples")
        logger.info(f"Parameters: tau={self.tau}, lambda={self.lambda_reg}, method={self.method}")

        # Compute forecast errors for affine decision rule
        # Delta_s = X_s - y_s * e, where e is vector of ones
        errors = X - y.reshape(-1, 1)  # Shape: (T, m)
        self.training_errors = errors

        # Build Z_t matrices for each time step
        # Z_t = [Delta_{t-tau} | ... | Delta_{t-1}] in R^{m*tau}
        Z = self._build_z_matrices(errors, T)  # Shape: (T, m*tau)

        if self.method == 'adaptive_ridge':
            self._fit_adaptive_ridge(X, y, Z)
        elif self.method == 'adaptive_lasso':
            self._fit_adaptive_lasso(X, y, Z)
        elif self.method == 'static_ridge':
            self._fit_static_ridge(X, y)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        self.fitted = True
        logger.info("Adaptive Robust Ensemble fitted successfully")

        return self

    def _build_z_matrices(self, errors: np.ndarray, T: int) -> np.ndarray:
        """
        Build Z_t matrices containing past forecast errors.

        Z_t = [Delta_{t-tau} | ... | Delta_{t-1}]

        For edge cases (t < tau), we pad with zeros.
        """
        m = errors.shape[1]
        Z = np.zeros((T, m * self.tau))

        for t in range(T):
            z_t = []
            for s in range(self.tau):
                idx = t - self.tau + s
                if idx >= 0:
                    z_t.append(errors[idx])
                else:
                    # Pad with zeros for edge cases
                    z_t.append(np.zeros(m))
            Z[t] = np.concatenate(z_t)

        return Z

    def _fit_adaptive_ridge(self, X: np.ndarray, y: np.ndarray, Z: np.ndarray):
        """
        Fit the Adaptive Ridge formulation:

        min ||y - X_tilde * beta||_2 + lambda * ||beta||_2

        where beta_t = beta_0 + V_0 * Z_t (affine decision rule)

        This is equivalent to solving a regularized linear regression
        in the expanded feature space.
        """
        T, m = X.shape

        # Build the expanded feature matrix for affine decision rule
        # For each sample t, the prediction is:
        # y_hat_t = X_t^T * beta_t = X_t^T * (beta_0 + V_0 * Z_t)
        #         = X_t^T * beta_0 + X_t^T * V_0 * Z_t
        #
        # We can rewrite this as a linear model:
        # y_hat_t = [X_t; X_t kron Z_t]^T * [beta_0; vec(V_0)]

        # Create expanded features
        # Feature 1: X_t (for beta_0)
        # Feature 2: X_t kron Z_t (for V_0)

        n_params = m + m * m * self.tau  # beta_0 + V_0

        # Build design matrix
        X_expanded = np.zeros((T, n_params))

        for t in range(T):
            # beta_0 terms
            X_expanded[t, :m] = X[t]

            # V_0 terms: X_t kron Z_t
            # This creates m * (m * tau) features
            kron_features = np.outer(X[t], Z[t]).flatten()
            X_expanded[t, m:] = kron_features

        # Solve using Ridge regression
        ridge = Ridge(alpha=self.lambda_reg, fit_intercept=False)
        ridge.fit(X_expanded, y)

        # Extract beta_0 and V_0 from coefficients
        coef = ridge.coef_
        self.beta_0 = coef[:m]
        self.V_0 = coef[m:].reshape(m, m * self.tau)

        logger.info(f"Fitted beta_0: {self.beta_0}")
        logger.info(f"V_0 shape: {self.V_0.shape}")

    def _fit_adaptive_lasso(self, X: np.ndarray, y: np.ndarray, Z: np.ndarray):
        """
        Fit the Adaptive Lasso formulation (for feature selection).
        """
        T, m = X.shape
        n_params = m + m * m * self.tau

        X_expanded = np.zeros((T, n_params))

        for t in range(T):
            X_expanded[t, :m] = X[t]
            kron_features = np.outer(X[t], Z[t]).flatten()
            X_expanded[t, m:] = kron_features

        lasso = Lasso(alpha=self.lambda_reg, fit_intercept=False, max_iter=10000)
        lasso.fit(X_expanded, y)

        coef = lasso.coef_
        self.beta_0 = coef[:m]
        self.V_0 = coef[m:].reshape(m, m * self.tau)

        logger.info(f"Fitted beta_0 (Lasso): {self.beta_0}")

    def _fit_static_ridge(self, X: np.ndarray, y: np.ndarray):
        """
        Fit static Ridge regression (non-adaptive baseline).
        """
        ridge = Ridge(alpha=self.lambda_reg, fit_intercept=False)
        ridge.fit(X, y)

        self.beta_0 = ridge.coef_
        self.V_0 = np.zeros((self.n_models, self.n_models * self.tau))

        logger.info(f"Fitted static beta_0: {self.beta_0}")

    def get_weights(self, recent_errors: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Get ensemble weights for the current time step.

        Parameters:
        -----------
        recent_errors : np.ndarray, optional
            Recent forecast errors from the past tau time steps.
            Shape: (tau, m) or flattened (m * tau,)
            If None, returns base weights beta_0.

        Returns:
        --------
        weights : np.ndarray
            Ensemble weights for each model, shape (m,)
        """
        if not self.fitted:
            raise ValueError("Ensemble not fitted. Call fit() first.")

        if recent_errors is None:
            weights = self.beta_0.copy()
        else:
            # Flatten if necessary
            if recent_errors.ndim == 2:
                Z_t = recent_errors.flatten()
            else:
                Z_t = recent_errors

            # Ensure correct size
            expected_size = self.n_models * self.tau
            if len(Z_t) < expected_size:
                # Pad with zeros
                Z_t = np.pad(Z_t, (0, expected_size - len(Z_t)), mode='constant')
            elif len(Z_t) > expected_size:
                # Truncate
                Z_t = Z_t[-expected_size:]

            # Apply affine decision rule: beta_t = beta_0 + V_0 * Z_t
            weights = self.beta_0 + self.V_0 @ Z_t

        # Apply minimum weight constraint
        if self.min_weight > 0:
            weights = np.maximum(weights, self.min_weight)

        # Normalize if requested
        if self.normalize_weights:
            weights = weights / np.sum(np.abs(weights))

        return weights

    def predict(
        self,
        X: np.ndarray,
        recent_errors: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate ensemble predictions.

        Parameters:
        -----------
        X : np.ndarray
            Forecasts from ensemble members.
            Shape: (horizon, m) for multi-step or (m,) for single-step

        recent_errors : np.ndarray, optional
            Recent forecast errors for weight adaptation.

        Returns:
        --------
        predictions : np.ndarray
            Ensemble predictions
        """
        if not self.fitted:
            raise ValueError("Ensemble not fitted. Call fit() first.")

        if X.ndim == 1:
            X = X.reshape(1, -1)

        weights = self.get_weights(recent_errors)
        predictions = X @ weights

        return predictions

    def predict_adaptive(
        self,
        X: np.ndarray,
        y_history: Optional[np.ndarray] = None,
        X_history: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate ensemble predictions with adaptive weight updates.

        This method updates weights at each time step based on
        revealed forecast errors (for rolling forecasts).

        Parameters:
        -----------
        X : np.ndarray
            Forecasts from ensemble members, shape (horizon, m)

        y_history : np.ndarray, optional
            Historical ground truth values for computing recent errors.
            Shape: (tau,) or longer

        X_history : np.ndarray, optional
            Historical forecasts for computing recent errors.
            Shape: (tau, m) or longer

        Returns:
        --------
        predictions : np.ndarray
            Adaptive ensemble predictions
        """
        if not self.fitted:
            raise ValueError("Ensemble not fitted. Call fit() first.")

        if X.ndim == 1:
            X = X.reshape(1, -1)

        horizon, m = X.shape
        predictions = np.zeros(horizon)

        # Compute recent errors if history provided
        if y_history is not None and X_history is not None:
            recent_errors = X_history[-self.tau:] - y_history[-self.tau:].reshape(-1, 1)
        else:
            recent_errors = None

        # Generate predictions
        for t in range(horizon):
            weights = self.get_weights(
                recent_errors.flatten() if recent_errors is not None else None
            )
            predictions[t] = X[t] @ weights

        return predictions

    def get_weight_history(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> np.ndarray:
        """
        Compute weight history over a time series.

        Parameters:
        -----------
        X : np.ndarray
            Forecasts, shape (T, m)
        y : np.ndarray
            Ground truth, shape (T,)

        Returns:
        --------
        weight_history : np.ndarray
            Weights at each time step, shape (T, m)
        """
        T, m = X.shape
        weight_history = np.zeros((T, m))

        errors = X - y.reshape(-1, 1)
        Z = self._build_z_matrices(errors, T)

        for t in range(T):
            Z_t = Z[t]
            weight_history[t] = self.beta_0 + self.V_0 @ Z_t

            if self.min_weight > 0:
                weight_history[t] = np.maximum(weight_history[t], self.min_weight)

            if self.normalize_weights:
                weight_history[t] = weight_history[t] / np.sum(np.abs(weight_history[t]))

        return weight_history


def calculate_cvar(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.15
) -> float:
    """
    Calculate Conditional Value at Risk (CVaR).

    CVaR_alpha measures the expected loss in the worst alpha% of cases.
    This is a robustness metric that captures tail risk.

    Parameters:
    -----------
    y_true : np.ndarray
        Ground truth values
    y_pred : np.ndarray
        Predicted values
    alpha : float
        Threshold for CVaR (default: 0.15 = 15%)
        Lower alpha means focusing on more extreme tail events.

    Returns:
    --------
    cvar : float
        Conditional Value at Risk
    """
    errors = np.abs(y_true - y_pred)
    n = len(errors)

    # Sort errors to find the VaR threshold
    sorted_errors = np.sort(errors)
    var_index = int(np.ceil((1 - alpha) * n)) - 1
    var_index = max(0, min(var_index, n - 1))

    # CVaR is the mean of errors exceeding VaR
    var_threshold = sorted_errors[var_index]
    tail_errors = errors[errors >= var_threshold]

    if len(tail_errors) > 0:
        cvar = np.mean(tail_errors)
    else:
        cvar = var_threshold

    return cvar


def calculate_robust_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate comprehensive metrics including robustness measures.

    Returns:
    --------
    metrics : dict
        Dictionary containing:
        - mae: Mean Absolute Error
        - rmse: Root Mean Square Error
        - mape: Mean Absolute Percentage Error
        - cvar_5: CVaR at 5% threshold
        - cvar_15: CVaR at 15% threshold
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE with protection against division by zero
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = float('inf')

    cvar_5 = calculate_cvar(y_true, y_pred, alpha=0.05)
    cvar_15 = calculate_cvar(y_true, y_pred, alpha=0.15)

    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'cvar_5': cvar_5,
        'cvar_15': cvar_15
    }


def cross_validate_hyperparameters(
    X: np.ndarray,
    y: np.ndarray,
    lambda_candidates: List[float] = None,
    tau_candidates: List[int] = None,
    val_size: float = 0.25,
    metric: str = 'mae'
) -> Tuple[float, int, Dict[str, Any]]:
    """
    Cross-validate hyperparameters for the Adaptive Robust Ensemble.

    Parameters:
    -----------
    X : np.ndarray
        Historical forecasts, shape (T, m)
    y : np.ndarray
        Ground truth, shape (T,)
    lambda_candidates : List[float]
        Regularization parameter candidates
    tau_candidates : List[int]
        Window size candidates
    val_size : float
        Fraction of data for validation
    metric : str
        Metric to optimize ('mae', 'rmse', 'cvar_15')

    Returns:
    --------
    best_lambda : float
    best_tau : int
    results : dict
        Full validation results
    """
    if lambda_candidates is None:
        lambda_candidates = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    if tau_candidates is None:
        tau_candidates = [2, 3, 5, 8, 10]

    T = len(y)
    train_size = int(T * (1 - val_size))

    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    results = {}
    best_score = float('inf')
    best_lambda = lambda_candidates[0]
    best_tau = tau_candidates[0]

    for lam in lambda_candidates:
        for tau in tau_candidates:
            try:
                ensemble = AdaptiveRobustEnsemble(
                    tau=tau,
                    lambda_reg=lam,
                    method='adaptive_ridge'
                )
                ensemble.fit(X_train, y_train)

                # Compute errors on training data for adaptive prediction
                train_errors = X_train - y_train.reshape(-1, 1)
                recent_errors = train_errors[-tau:]

                # Predict on validation
                predictions = ensemble.predict(X_val, recent_errors.flatten())

                # Calculate metrics
                metrics = calculate_robust_metrics(y_val, predictions)

                score = metrics[metric]
                results[(lam, tau)] = metrics

                if score < best_score:
                    best_score = score
                    best_lambda = lam
                    best_tau = tau

                logger.info(f"lambda={lam}, tau={tau}: {metric}={score:.4f}")

            except Exception as e:
                logger.warning(f"Failed for lambda={lam}, tau={tau}: {e}")
                results[(lam, tau)] = {'error': str(e)}

    logger.info(f"Best hyperparameters: lambda={best_lambda}, tau={best_tau}, {metric}={best_score:.4f}")

    return best_lambda, best_tau, results


class EnsembleMethodComparator:
    """
    Compare different ensemble methods on the same data.

    Methods compared:
    - Adaptive Ridge (ARO)
    - Static Ridge
    - Simple Average
    - Best Model in Hindsight
    - Exp3 (multi-armed bandit)
    - Passive-Aggressive
    """

    def __init__(self, lambda_reg: float = 0.1, tau: int = 5):
        self.lambda_reg = lambda_reg
        self.tau = tau
        self.results = {}

    def compare(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_names: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare all ensemble methods.

        Returns:
        --------
        results : dict
            Dictionary mapping method name to metrics
        """
        results = {}
        m = X_train.shape[1]

        # 1. Adaptive Ridge (ARO)
        try:
            aro = AdaptiveRobustEnsemble(
                tau=self.tau,
                lambda_reg=self.lambda_reg,
                method='adaptive_ridge'
            )
            aro.fit(X_train, y_train, model_names)

            train_errors = X_train - y_train.reshape(-1, 1)
            recent_errors = train_errors[-self.tau:]
            pred_aro = aro.predict(X_test, recent_errors.flatten())

            results['adaptive_ridge'] = calculate_robust_metrics(y_test, pred_aro)
            logger.info(f"Adaptive Ridge: MAE={results['adaptive_ridge']['mae']:.4f}")
        except Exception as e:
            logger.warning(f"Adaptive Ridge failed: {e}")

        # 2. Static Ridge
        try:
            ridge = AdaptiveRobustEnsemble(
                tau=self.tau,
                lambda_reg=self.lambda_reg,
                method='static_ridge'
            )
            ridge.fit(X_train, y_train, model_names)
            pred_ridge = ridge.predict(X_test)

            results['static_ridge'] = calculate_robust_metrics(y_test, pred_ridge)
            logger.info(f"Static Ridge: MAE={results['static_ridge']['mae']:.4f}")
        except Exception as e:
            logger.warning(f"Static Ridge failed: {e}")

        # 3. Simple Average
        try:
            pred_avg = np.mean(X_test, axis=1)
            results['simple_average'] = calculate_robust_metrics(y_test, pred_avg)
            logger.info(f"Simple Average: MAE={results['simple_average']['mae']:.4f}")
        except Exception as e:
            logger.warning(f"Simple Average failed: {e}")

        # 4. Best Model in Hindsight
        try:
            best_mae = float('inf')
            best_idx = 0
            for i in range(m):
                mae = np.mean(np.abs(y_test - X_test[:, i]))
                if mae < best_mae:
                    best_mae = mae
                    best_idx = i

            pred_best = X_test[:, best_idx]
            results['best_model_hindsight'] = calculate_robust_metrics(y_test, pred_best)
            results['best_model_hindsight']['best_model_index'] = best_idx
            if model_names:
                results['best_model_hindsight']['best_model_name'] = model_names[best_idx]
            logger.info(f"Best Model in Hindsight: MAE={results['best_model_hindsight']['mae']:.4f}")
        except Exception as e:
            logger.warning(f"Best Model in Hindsight failed: {e}")

        # 5. Median
        try:
            pred_median = np.median(X_test, axis=1)
            results['median'] = calculate_robust_metrics(y_test, pred_median)
            logger.info(f"Median: MAE={results['median']['mae']:.4f}")
        except Exception as e:
            logger.warning(f"Median failed: {e}")

        # 6. Trimmed Mean
        try:
            sorted_preds = np.sort(X_test, axis=1)
            trim_n = max(1, int(m * 0.1))
            if m > 2 * trim_n:
                trimmed = sorted_preds[:, trim_n:-trim_n]
                pred_trimmed = np.mean(trimmed, axis=1)
            else:
                pred_trimmed = np.mean(X_test, axis=1)
            results['trimmed_mean'] = calculate_robust_metrics(y_test, pred_trimmed)
            logger.info(f"Trimmed Mean: MAE={results['trimmed_mean']['mae']:.4f}")
        except Exception as e:
            logger.warning(f"Trimmed Mean failed: {e}")

        self.results = results
        return results

    def get_best_method(self, metric: str = 'mae') -> Tuple[str, float]:
        """Get the best performing method."""
        if not self.results:
            raise ValueError("No comparison results. Call compare() first.")

        best_method = None
        best_score = float('inf')

        for method, metrics in self.results.items():
            if metric in metrics and metrics[metric] < best_score:
                best_score = metrics[metric]
                best_method = method

        return best_method, best_score

    def print_comparison_table(self):
        """Print a formatted comparison table."""
        if not self.results:
            print("No comparison results. Call compare() first.")
            return

        print("\n" + "=" * 80)
        print("Ensemble Method Comparison Results")
        print("=" * 80)
        print(f"{'Method':<25} {'MAE':>10} {'RMSE':>10} {'MAPE':>10} {'CVaR 5%':>10} {'CVaR 15%':>10}")
        print("-" * 80)

        for method, metrics in self.results.items():
            if 'error' not in metrics:
                print(f"{method:<25} {metrics['mae']:>10.4f} {metrics['rmse']:>10.4f} "
                      f"{metrics['mape']:>10.2f} {metrics['cvar_5']:>10.4f} {metrics['cvar_15']:>10.4f}")

        print("=" * 80)

        best_method, best_mae = self.get_best_method('mae')
        print(f"\nBest method by MAE: {best_method} ({best_mae:.4f})")
