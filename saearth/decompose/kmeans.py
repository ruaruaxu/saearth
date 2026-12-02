"""k-means decomposition: each embedding is assigned to its nearest center (2,048 in the released models).

A cluster's activation is the cosine between the embedding and the center, on the
embeddings assigned to that cluster, and zero elsewhere (one active cluster per row).
"""

from pathlib import Path

import numpy as np

SEED = 42


def fit_kmeans(train: np.ndarray, k: int = 2048, max_iter: int = 3000) -> np.ndarray:
    """Lloyd k-means with k-means++ initialization on the training embeddings; returns float64 centers."""
    from sklearn.cluster import KMeans
    model = KMeans(n_clusters=k, init="k-means++", n_init=1, algorithm="lloyd",
                   random_state=SEED, max_iter=max_iter).fit(np.asarray(train, dtype=np.float32))
    return model.cluster_centers_.astype(np.float64)


def load_kmeans(path: str | Path) -> np.ndarray:
    """Centers of a released k-means model (``models/<embedding>/kmeans.npz``)."""
    return np.load(path)["centers"]


def assign(embeddings: np.ndarray, centers: np.ndarray, chunk: int = 262_144) -> tuple[np.ndarray, np.ndarray]:
    """Nearest center of each row (float64 Euclidean) and the cosine activation of that center."""
    half_norm = 0.5 * np.einsum("ij,ij->i", centers, centers)
    center_norm = np.sqrt(2 * half_norm)
    labels = np.empty(len(embeddings), dtype=np.int32)
    activation = np.empty(len(embeddings), dtype=np.float32)
    for start in range(0, len(embeddings), chunk):
        block = np.asarray(embeddings[start:start + chunk], dtype=np.float64)
        if not np.isfinite(block).all() or not (np.linalg.norm(block, axis=1) > 0).all():
            raise ValueError("embeddings contain zero, NaN or infinite rows (e.g. masked pixels); drop those rows first")
        dots = block @ centers.T
        nearest = (dots - half_norm).argmax(axis=1)  # argmin of ||x - c||^2
        labels[start:start + len(block)] = nearest
        activation[start:start + len(block)] = (
            dots[np.arange(len(block)), nearest] / (np.linalg.norm(block, axis=1) * center_norm[nearest]))
    return labels, activation


def kmeans_codes(embeddings: np.ndarray, centers: np.ndarray) -> dict:
    """k-means assignment as sparse codes (CSR ``indptr``/``indices``/``values``, one active cluster per row)."""
    labels, activation = assign(embeddings, centers)
    return {"indptr": np.arange(len(labels) + 1, dtype=np.int64), "indices": labels, "values": activation}
