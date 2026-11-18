"""Encode embeddings into sparse representations with a released model.

    python -m saearth.decompose.encode --model models/alphaearth/sae.npz --embeddings x.npy --output codes.npz
    python -m saearth.decompose.encode --model models/alphaearth/kmeans.npz --embeddings x.npy --output clusters.npz

SAE output: CSR arrays ``indptr``, ``indices`` (active dimensions) and ``values``
(activations); row ``i`` has its active dimensions in ``indices[indptr[i]:indptr[i+1]]``.
k-means output: ``labels`` (nearest center) and ``activation`` (cosine to that center).
"""

import argparse
from pathlib import Path

import numpy as np

from .kmeans import assign, load_kmeans
from .sae import encode, load_sae


def encode_sparse(model, embeddings: np.ndarray, chunk: int = 262_144) -> dict:
    indptr, indices, values = [np.zeros(1, dtype=np.int64)], [], []
    for start in range(0, len(embeddings), chunk):
        codes = encode(model, embeddings[start:start + chunk])
        rows, cols = np.nonzero(codes)
        indices.append(cols.astype(np.int16))
        values.append(codes[rows, cols])
        indptr.append(indptr[-1][-1] + np.cumsum(np.bincount(rows, minlength=len(codes))))
    return {"indptr": np.concatenate(indptr), "indices": np.concatenate(indices), "values": np.concatenate(values)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--embeddings", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    embeddings = np.load(a.embeddings).astype(np.float32)
    if a.model.name.startswith("kmeans"):
        labels, activation = assign(embeddings, load_kmeans(a.model))
        np.savez(a.output, labels=labels, activation=activation)
    else:
        np.savez(a.output, **encode_sparse(load_sae(a.model, a.device), embeddings))


if __name__ == "__main__":
    main()
