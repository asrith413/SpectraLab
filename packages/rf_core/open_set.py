"""Anomaly scores with larger values representing stronger evidence of novelty."""

import numpy as np
import torch


def energy(logits, temperature):
    return -temperature * torch.logsumexp(logits / temperature, dim=1)


def fit_feature_scores(embeddings, labels, classes, shrinkage):
    """Fit centroids and a regularized within-class covariance on known training inputs."""
    features = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels)
    if set(labels) != set(range(classes)):
        raise ValueError("Embedding fit requires representation from every known class.")
    centroids = np.stack([features[labels == index].mean(axis=0) for index in range(classes)])
    residual = features - centroids[labels]
    covariance = residual.T @ residual / max(1, len(residual) - classes)
    scale = max(float(np.trace(covariance) / covariance.shape[0]), 1e-8)
    covariance = (1 - shrinkage) * covariance + shrinkage * scale * np.eye(covariance.shape[0])
    return {"centroids": centroids.tolist(), "cholesky": np.linalg.cholesky(covariance).tolist()}


def feature_scores(embeddings, state):
    features = embeddings.to(dtype=torch.float64)
    centroids = features.new_tensor(state["centroids"])
    cholesky = features.new_tensor(state["cholesky"])
    difference = features[:, None, :] - centroids
    flattened = difference.reshape(-1, features.shape[1]).T
    whitened = torch.linalg.solve_triangular(cholesky, flattened, upper=False)
    mahalanobis = whitened.square().sum(dim=0).reshape(difference.shape[:2]).amin(dim=1)
    prototype = difference.square().sum(dim=2).amin(dim=1)
    return {"mahalanobis": mahalanobis, "prototype": prototype}
