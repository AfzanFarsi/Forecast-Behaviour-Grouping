"""Four clustering algorithms behind one simple interface: fit(X) and predict(X).

KMeans and GMM can label new points themselves. Agglomerative clustering and
DBSCAN cannot, so we add a clearly defined rule:
  * Agglomerative: nearest cluster centre.
  * DBSCAN: cluster of the nearest core point if it is within eps, else noise (-1).
"""
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import pairwise_distances_argmin, pairwise_distances_argmin_min
from sklearn.mixture import GaussianMixture


class SituationClusterer:
    def __init__(self, algorithm, params, random_state=42, max_fit_samples=None):
        self.algorithm = algorithm
        self.params = dict(params)
        self.random_state = random_state
        self.max_fit_samples = max_fit_samples

    @property
    def name(self):
        detail = ", ".join(f"{k}={round(v, 3) if isinstance(v, float) else v}" for k, v in self.params.items())
        return f"{self.algorithm} ({detail})"

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.algorithm == "KMeans":
            model = KMeans(n_clusters=self.params["k"], n_init=10, random_state=self.random_state).fit(X)
            raw = model.labels_
            self.model_ = model
        elif self.algorithm == "GaussianMixture":
            model = GaussianMixture(n_components=self.params["k"], covariance_type="full", reg_covar=1e-4,
                                    n_init=2, random_state=self.random_state).fit(X)
            raw = model.predict(X)
            self.model_ = model
        elif self.algorithm == "Agglomerative":
            rows = np.arange(len(X))
            if self.max_fit_samples and len(X) > self.max_fit_samples:
                rows = np.random.default_rng(self.random_state).choice(len(X), self.max_fit_samples, replace=False)
            labels = AgglomerativeClustering(n_clusters=self.params["k"], linkage="ward").fit_predict(X[rows])
            self.centres_ = np.vstack([X[rows][labels == c].mean(axis=0) for c in range(self.params["k"])])
            raw = pairwise_distances_argmin(X, self.centres_)
        elif self.algorithm == "DBSCAN":
            model = DBSCAN(eps=self.params["eps"], min_samples=self.params["min_samples"]).fit(X)
            raw = model.labels_
            self.core_points_ = X[model.core_sample_indices_]
            self.core_labels_ = raw[model.core_sample_indices_]
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        # Renumber clusters from largest to smallest so numbering is repeatable
        found, counts = np.unique(raw[raw >= 0], return_counts=True)
        order = found[np.argsort(-counts, kind="stable")]
        self.mapping_ = {int(old): new for new, old in enumerate(order)}
        self.n_clusters_ = len(order)
        self.labels_ = self._relabel(raw)
        return self

    def _relabel(self, raw):
        return np.array([self.mapping_.get(int(v), -1) for v in raw], dtype=int)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.algorithm in ("KMeans", "GaussianMixture"):
            raw = self.model_.predict(X)
        elif self.algorithm == "Agglomerative":
            raw = pairwise_distances_argmin(X, self.centres_)
        else:
            if len(self.core_points_) == 0:
                return np.full(len(X), -1)
            nearest, distance = pairwise_distances_argmin_min(X, self.core_points_)
            raw = np.where(distance <= self.params["eps"], self.core_labels_[nearest], -1)
        return self._relabel(raw)
