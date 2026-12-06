"""Proxy classifier: class-weighted logistic regression on embedding vectors."""
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression


class ProxyTrainingError(ValueError):
    """Raised when the collected labels cannot train a proxy (e.g. one class)."""


class ProxyClassifier:
    def __init__(self, C=1.0, class_weight='balanced', max_iter=1000, threshold=0.5, seed=42):
        if not 0.0 < threshold < 1.0:
            raise ValueError('threshold must be between 0 and 1')
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.threshold = threshold
        self.seed = seed
        self.model = None
        self.n_features = None

    def settings(self):
        return {'model': 'logistic_regression', 'C': self.C,
                'class_weight': self.class_weight, 'max_iter': self.max_iter,
                'threshold': self.threshold, 'seed': self.seed,
                'n_features': self.n_features}

    def fit(self, vectors, labels):
        X = _as_matrix(vectors)
        y = np.asarray(labels)
        if X.shape[0] != y.shape[0]:
            raise ValueError('vectors and labels have different lengths')
        if not np.isin(y, (0, 1)).all():
            raise ValueError('Proxy labels must be 0 or 1')
        y = y.astype(int)
        classes = np.unique(y)
        if len(classes) < 2:
            found = 'no labels' if len(classes) == 0 else f'only class {classes[0]}'
            raise ProxyTrainingError(f'Cannot train proxy: {found} among {len(y)} labels')
        self.model = LogisticRegression(C=self.C, class_weight=self.class_weight,
                                        max_iter=self.max_iter, random_state=self.seed)
        self.model.fit(X, y)
        self.n_features = X.shape[1]
        return self

    def predict_proba(self, vectors):
        if self.model is None:
            raise RuntimeError('Proxy has not been trained')
        X = _as_matrix(vectors)
        if X.shape[1] != self.n_features:
            raise ValueError(f'Expected {self.n_features} columns, got {X.shape[1]}')
        positive = list(self.model.classes_).index(1)
        return self.model.predict_proba(X)[:, positive]

    def predict(self, vectors):
        return (self.predict_proba(vectors) >= self.threshold).astype(int)


@dataclass
class ProxyResult:
    status: str
    model: ProxyClassifier | None
    train_seconds: float
    n_train: int
    n_positive: int
    error: str | None = None
    settings: dict = field(default_factory=dict)


def train_proxy(vectors, labels, seed=42, **settings):
    """Train without raising on one-class data; returns a ProxyResult with a status."""
    y = np.asarray(labels)
    proxy = ProxyClassifier(seed=seed, **settings)
    start = time.perf_counter()
    try:
        proxy.fit(vectors, y)
    except ProxyTrainingError as error:
        return ProxyResult('one_class', None, time.perf_counter() - start, len(y),
                           int((y == 1).sum()), str(error), proxy.settings())
    return ProxyResult('ok', proxy, time.perf_counter() - start, len(y),
                       int((y == 1).sum()), None, proxy.settings())


def _as_matrix(vectors):
    X = np.asarray(vectors, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError('vectors must be a 2D array')
    return X
