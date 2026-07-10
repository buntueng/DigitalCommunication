from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import expit, logit

EPS = 1e-8

def primary_source(llrs: np.ndarray, center_index: int = 1) -> np.ndarray:
    return llrs[:, center_index]

def equal_sum(llrs: np.ndarray) -> np.ndarray:
    return llrs.sum(axis=1)

@dataclass
class StaticWeightedFusion:
    weights: np.ndarray | None = None
    clf: LogisticRegression | None = None

    def fit(self, llrs: np.ndarray, y: np.ndarray) -> "StaticWeightedFusion":
        clf = LogisticRegression(C=1e6, fit_intercept=False, max_iter=5000)
        clf.fit(llrs, (y > 0).astype(int))
        w = clf.coef_[0].astype(float)
        denom = np.sum(np.abs(w)) + EPS
        self.weights = w / denom
        self.clf = clf
        return self

    def decision_function(self, llrs: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model not fitted")
        return llrs @ self.weights

def magnitude_weighted(llrs: np.ndarray) -> np.ndarray:
    a = np.abs(llrs)
    a = a / (a.sum(axis=1, keepdims=True) + EPS)
    return np.sum(a * llrs, axis=1)

def softmax_magnitude(llrs: np.ndarray, beta: float = 1.0) -> np.ndarray:
    s = beta * np.abs(llrs)
    s = s - s.max(axis=1, keepdims=True)
    a = np.exp(s)
    a = a / (a.sum(axis=1, keepdims=True) + EPS)
    return np.sum(a * llrs, axis=1)

def max_confidence(llrs: np.ndarray) -> np.ndarray:
    idx = np.argmax(np.abs(llrs), axis=1)
    return llrs[np.arange(len(llrs)), idx]

class LSVMRefiner:
    def __init__(self, C: float = 1.0, seed: int = 42):
        self.model = make_pipeline(
            StandardScaler(),
            LinearSVC(C=C, random_state=seed, max_iter=100000)
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, (y > 0).astype(int))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.model.decision_function(X)

class LogisticFusion:
    def __init__(self, seed: int = 42):
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, random_state=seed)
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, (y > 0).astype(int))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        p = self.model.predict_proba(X)[:, 1]
        return logit(np.clip(p, EPS, 1-EPS))

class MLPModifier:
    def __init__(self, seed: int = 42):
        self.model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu",
                          max_iter=300, early_stopping=True, random_state=seed)
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, (y > 0).astype(int))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        p = self.model.predict_proba(X)[:, 1]
        return logit(np.clip(p, EPS, 1-EPS))
