"""Clustering stability by repeated subsampling.

For each repeat we keep a random 80% of the training WEEKS (whole weeks, because
neighbouring days are similar), refit the same algorithm, label the same fixed
evaluation rows and compare with the original labels using the Adjusted Rand
Index (ARI). ARI ignores how clusters are numbered: 1 = identical grouping,
about 0 = no better than chance.
"""
from itertools import combinations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.clustering.models import SituationClusterer


def stability_scores(model, X, groups, repeats, fraction, seed, eval_size=4000):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    rows = rng.choice(len(X), min(eval_size, len(X)), replace=False)
    reference = model.predict(X[rows]) if model.algorithm != "Agglomerative" else model.labels_[rows]
    scores, predictions = [], []
    for repeat in range(repeats):
        chosen = rng.choice(unique, max(2, int(round(fraction * len(unique)))), replace=False)
        mask = np.isin(groups, chosen)
        cap = int(model.max_fit_samples * fraction) if model.max_fit_samples else None
        clone = SituationClusterer(model.algorithm, model.params, seed + repeat + 1, cap).fit(X[mask])
        labels = clone.predict(X[rows])
        scores.append(float(adjusted_rand_score(reference, labels)))
        predictions.append(labels)
    pairwise = [adjusted_rand_score(a, b) for a, b in combinations(predictions, 2)]
    return {"ari": scores, "mean_ari": float(np.mean(scores)), "std_ari": float(np.std(scores)),
            "pairwise_ari": float(np.mean(pairwise)) if pairwise else float("nan")}
