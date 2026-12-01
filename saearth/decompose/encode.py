"""Encode embeddings into sparse codes with an SAE (``sae.npz``) or k-means model (``kmeans.npz``).

    python -m saearth.decompose.encode --model alphaearth --embeddings x.npy --output codes.npz
    python -m saearth.decompose.encode --model my_kmeans.npz --embeddings x.npy --output codes.npz

``--model`` is a released SAE ("alphaearth" or "tessera") or a path to an ``sae.npz`` or ``kmeans.npz``.

Output: CSR arrays ``indptr``, ``indices`` (active dimensions) and ``values``
(activations); row ``i`` has its active dimensions in ``indices[indptr[i]:indptr[i+1]]``.
For k-means each row has one active cluster, whose activation is the cosine to its
center. Step 2 (``saearth.interpret``) reads either.
"""

import argparse
from pathlib import Path

import numpy as np

from .. import _resource
from .kmeans import kmeans_codes, load_kmeans
from .sae import encode, load_sae


def encode_sparse(model, embeddings: np.ndarray, chunk: int = 262_144) -> dict:
    """Sparse codes of an SAE, or of k-means when ``model`` is its array of centers."""
    if isinstance(model, np.ndarray):
        return kmeans_codes(embeddings, model)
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
    p.add_argument("--model", required=True)
    p.add_argument("--embeddings", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    embeddings = np.load(a.embeddings).astype(np.float32)
    path = _resource(a.model, "sae.npz")
    model = load_kmeans(path) if "centers" in np.load(path).files else load_sae(path, a.device)
    np.savez(a.output, **encode_sparse(model, embeddings))


if __name__ == "__main__":
    main()
