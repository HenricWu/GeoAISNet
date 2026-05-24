"""Classical and neural baseline models for correction comparison."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.linear_model import RANSACRegressor
from torch import nn

from src.models.geoaisnet import ImageBranch
from src.utils.metrics import regression_metrics


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Evaluate a correction baseline using the shared report metrics."""
    return regression_metrics(np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float))


class CorrectionModelMixin:
    """Mixin adding a shared evaluate method to sklearn-style correction models."""

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        """Predict on x and evaluate against y."""
        return _evaluate_predictions(y, self.predict(x))


class PolynomialRegressionCorrection(CorrectionModelMixin):
    """Polynomial regression baseline using AIS and detection features."""

    def __init__(self, degree: int = 2):
        self.model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PolynomialRegressionCorrection":
        """Fit the polynomial baseline."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class AffineCorrection(CorrectionModelMixin):
    """Affine linear correction baseline."""

    def __init__(self):
        self.model = LinearRegression()

    def fit(self, x: np.ndarray, y: np.ndarray) -> "AffineCorrection":
        """Fit the linear baseline."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class MeanOffsetCorrection(CorrectionModelMixin):
    """Fixed correction equal to the training-set mean offset."""

    def __init__(self):
        self.offset = np.zeros(2, dtype=float)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MeanOffsetCorrection":
        """Store the mean target offset."""
        self.offset = np.asarray(y, dtype=float).mean(axis=0)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the learned fixed offset for every sample."""
        return np.tile(self.offset.reshape(1, 2), (len(x), 1))


class MedianOffsetCorrection(CorrectionModelMixin):
    """Fixed correction equal to the training-set median offset."""

    def __init__(self):
        self.offset = np.zeros(2, dtype=float)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MedianOffsetCorrection":
        """Store the median target offset."""
        self.offset = np.median(np.asarray(y, dtype=float), axis=0)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the learned fixed offset for every sample."""
        return np.tile(self.offset.reshape(1, 2), (len(x), 1))


class RidgeCorrection(CorrectionModelMixin):
    """Ridge regression correction baseline."""

    def __init__(self, alpha: float = 1.0):
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RidgeCorrection":
        """Fit ridge regression."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class LassoCorrection(CorrectionModelMixin):
    """Lasso regression correction baseline."""

    def __init__(self, alpha: float = 0.001):
        self.model = make_pipeline(StandardScaler(), MultiOutputRegressor(Lasso(alpha=alpha, max_iter=5000)))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LassoCorrection":
        """Fit lasso regression."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class HuberCorrection(CorrectionModelMixin):
    """Robust Huber regression correction baseline."""

    def __init__(self, epsilon: float = 1.35):
        self.model = make_pipeline(StandardScaler(), MultiOutputRegressor(HuberRegressor(epsilon=epsilon, max_iter=200)))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "HuberCorrection":
        """Fit robust Huber regressors."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class RANSACAffineCorrection(CorrectionModelMixin):
    """RANSAC-wrapped affine correction for outlier robustness."""

    def __init__(self, random_state: int = 2026):
        base = RANSACRegressor(estimator=LinearRegression(), random_state=random_state, min_samples=0.5)
        self.model = make_pipeline(StandardScaler(), MultiOutputRegressor(base))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RANSACAffineCorrection":
        """Fit RANSAC affine correction."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class RandomForestCorrection(CorrectionModelMixin):
    """Random forest regression correction baseline."""

    def __init__(self, n_estimators: int = 80, random_state: int = 2026):
        self.model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, min_samples_leaf=2, n_jobs=1)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RandomForestCorrection":
        """Fit random forest regression."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class GradientBoostingCorrection(CorrectionModelMixin):
    """Gradient boosting regression correction baseline."""

    def __init__(self, random_state: int = 2026):
        self.model = MultiOutputRegressor(GradientBoostingRegressor(random_state=random_state, n_estimators=80, max_depth=2))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GradientBoostingCorrection":
        """Fit gradient boosting regressors."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class SVRCorrection(CorrectionModelMixin):
    """Support-vector regression correction baseline."""

    def __init__(self, c_value: float = 5.0, epsilon: float = 0.2):
        self.model = make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(C=c_value, epsilon=epsilon, kernel="rbf")))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SVRCorrection":
        """Fit support-vector regressors."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


class KNNCorrection(CorrectionModelMixin):
    """K-nearest-neighbor correction baseline."""

    def __init__(self, n_neighbors: int = 5):
        self.model = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance"))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "KNNCorrection":
        """Fit KNN correction."""
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict dx/dy correction."""
        return self.model.predict(x)


def extended_baseline_models(seed: int = 2026) -> list[tuple[str, CorrectionModelMixin]]:
    """Return the extended classical baseline suite."""
    return [
        ("MeanOffsetCorrection", MeanOffsetCorrection()),
        ("MedianOffsetCorrection", MedianOffsetCorrection()),
        ("AffineCorrection", AffineCorrection()),
        ("PolynomialRegressionCorrection", PolynomialRegressionCorrection(2)),
        ("RidgeCorrection", RidgeCorrection(alpha=1.0)),
        ("LassoCorrection", LassoCorrection(alpha=0.002)),
        ("HuberCorrection", HuberCorrection()),
        ("RANSACAffineCorrection", RANSACAffineCorrection(random_state=seed)),
        ("RandomForestCorrection", RandomForestCorrection(random_state=seed)),
        ("GradientBoostingCorrection", GradientBoostingCorrection(random_state=seed)),
        ("SVRCorrection", SVRCorrection()),
        ("KNNCorrection", KNNCorrection(n_neighbors=5)),
    ]


class AISOnlyMLP(nn.Module):
    """Neural baseline using only AIS features."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, 2))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict from AIS features only."""
        return self.net(batch["ais_features"])


class ImageOnlyCNN(nn.Module):
    """Neural baseline using image patches only."""

    def __init__(self, feature_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.image = ImageBranch(3, feature_dim, use_cbam=False, use_depthwise=True)
        self.head = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, 2))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict from image features only."""
        return self.head(self.image(batch["image"]))


class SimpleFusionMLP(nn.Module):
    """Early-fusion MLP using flattened low-resolution image statistics and structured features."""

    def __init__(self, structured_dim: int = 17, hidden_dim: int = 64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.net = nn.Sequential(nn.Linear(3 * 8 * 8 + structured_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True), nn.Linear(hidden_dim, 2))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict from early-concatenated image and structured features."""
        image = self.pool(batch["image"]).flatten(1)
        structured = torch.cat([batch["ais_features"], batch["det_features"]], dim=1)
        return self.net(torch.cat([image, structured], dim=1))
