"""Fit a decomposition of Earth embeddings: a sparse autoencoder or k-means.

SAE defaults reproduce the released models: Matryoshka BatchTopK, dictionary size
M = 2,048, K = 4 active dimensions per embedding on average, prefixes M/16, 3M/16, 7M/16
and M, learning rate 16 / (125 sqrt(M)), batch 4,096, Adam, 100,000 steps, seed 42.
``--method`` also takes ``batchtopk``, ``topk`` or ``kmeans`` (M clusters, one active
per embedding).

    python -m saearth.decompose.train --train train.npy --validation validation.npy --output runs/my_sae
    python -m saearth.decompose.train --method topk --dictionary-size 1024 --k 8 ...
    python -m saearth.decompose.train --method kmeans --dictionary-size 512 ...

``train.npy`` and ``validation.npy`` hold float32 ``[n, d]`` embeddings (TESSERA rows
scaled to unit length, see ``embeddings.py``). Writes ``sae.npz`` (or ``kmeans.npz``)
and ``metrics.json`` with the validation reconstruction R^2 and mean L0.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from .kmeans import assign, fit_kmeans
from .sae import ARCHITECTURES, SparseAutoencoder

SEED = 42


def geometric_median(points: torch.Tensor, max_iter: int = 100, tolerance: float = 1e-5) -> torch.Tensor:
    guess = points.mean(dim=0)
    for _ in range(max_iter):
        weights = torch.linalg.vector_norm(points - guess, dim=1).clamp_min(1e-12).reciprocal()
        updated = (weights[:, None] * points).sum(dim=0) / weights.sum()
        if torch.linalg.vector_norm(updated - guess) < tolerance:
            return updated
        guess = updated
    return guess


def batches(rows: int, batch_size: int, steps: int, generator: torch.Generator):
    """Shuffled full batches, epoch after epoch, until ``steps`` batches are produced."""
    produced = 0
    while produced < steps:
        order = torch.randperm(rows, generator=generator)
        for start in range(0, rows - batch_size + 1, batch_size):
            if produced == steps:
                return
            yield produced, order[start:start + batch_size]
            produced += 1


@torch.no_grad()
def evaluate(model: SparseAutoencoder, values: torch.Tensor, batch_size: int) -> dict:
    """Reconstruction R^2 (full dictionary) and mean number of active dimensions."""
    mean = values.double().mean(dim=0)
    sse = sst = active = 0.0
    for start in range(0, len(values), batch_size):
        batch = values[start:start + batch_size]
        codes = model.encode(batch)
        sse += float((batch.double() - model.decode(codes).double()).square().sum())
        sst += float((batch.double() - mean).square().sum())
        active += float((codes > 0).sum())
    return {"r2": 1.0 - sse / sst, "l0": active / len(values)}


def train_sae(train: np.ndarray, validation: np.ndarray, dictionary_size: int = 2048, k: int = 4,
              architecture: str = "matryoshka_batchtopk", prefixes: list[int] | None = None,
              steps: int = 100_000, batch_size: int = 4096, device: str | None = None):
    """Train an SAE (``architecture`` in matryoshka_batchtopk, batchtopk, topk); returns it and its validation R^2 and mean L0."""
    if len(train) < batch_size:
        raise ValueError(f"train has {len(train)} rows, fewer than one batch of {batch_size}; lower batch_size")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # required by deterministic cuBLAS on GPU
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    try:
        return _train(train, validation, dictionary_size, k, architecture, prefixes, steps, batch_size, device)
    finally:
        torch.use_deterministic_algorithms(deterministic)


def _train(train, validation, dictionary_size, k, architecture, prefixes, steps, batch_size, device):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train = torch.from_numpy(np.asarray(train, dtype=np.float32)).to(device)
    validation = torch.from_numpy(np.asarray(validation, dtype=np.float32)).to(device)
    m = dictionary_size
    model = SparseAutoencoder(train.shape[1], m, k, architecture, prefixes).to(device)
    if architecture != "topk" and steps <= model.threshold_start_step + 1:
        raise ValueError(f"{architecture} estimates its inference threshold after the first "
                         f"{model.threshold_start_step:,} steps; train for more steps")
    optimizer = torch.optim.Adam(model.parameters(), lr=16.0 / (125.0 * math.sqrt(m)), betas=(0.9, 0.999))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)

    for step, indices in batches(len(train), batch_size, steps, generator):
        batch = train.index_select(0, indices.to(device))
        if step == 0:
            with torch.no_grad():
                model.b_dec.copy_(geometric_median(batch))
        model.train()
        result = model.training_step(batch, step)
        optimizer.zero_grad(set_to_none=True)
        result.loss.backward()
        model.project_decoder_gradient_()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.normalize_decoder_()
        if (step + 1) % 10_000 == 0 or step + 1 == steps:
            print(json.dumps({"step": step + 1, "loss": round(float(result.loss.detach()), 4)}), flush=True)
    model.eval()
    return model, evaluate(model, validation, batch_size)


def train_kmeans(train: np.ndarray, validation: np.ndarray, clusters: int = 2048, max_iter: int = 3000):
    """Fit k-means; returns the float64 centers and the validation R^2 of nearest-center reconstruction (L0 = 1)."""
    centers = fit_kmeans(train, clusters, max_iter)
    labels, _ = assign(validation, centers)
    validation = np.asarray(validation, dtype=np.float64)
    sse = float(np.square(validation - centers[labels]).sum())
    sst = float(np.square(validation - validation.mean(axis=0)).sum())
    return centers, {"r2": 1.0 - sse / sst, "l0": 1.0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", default="matryoshka_batchtopk", choices=[*ARCHITECTURES, "kmeans"])
    p.add_argument("--dictionary-size", type=int, default=2048, help="SAE dimensions, or k-means clusters")
    p.add_argument("--k", type=int, default=4, help="active dimensions per embedding (SAE)")
    p.add_argument("--prefixes", type=int, nargs="+", help="Matryoshka prefixes ending at the dictionary size")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    train, validation = np.load(a.train), np.load(a.validation)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.method == "kmeans":
        centers, metrics = train_kmeans(train, validation, a.dictionary_size)
        np.savez(a.output / "kmeans.npz", centers=centers)
    else:
        model, metrics = train_sae(train, validation, a.dictionary_size, a.k, a.method, a.prefixes, a.steps,
                                   a.batch_size, a.device)
        model.save(a.output / "sae.npz")
        metrics["prefixes"] = list(model.prefixes)
    (a.output / "metrics.json").write_text(json.dumps({"method": a.method, "validation": metrics}, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
