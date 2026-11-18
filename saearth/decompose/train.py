"""Train a Matryoshka BatchTopK SAE on Earth embeddings.

Defaults reproduce the released models: dictionary size M = 2,048, K = 4 active
dimensions per embedding on average, Matryoshka prefixes M/16, 3M/16, 7M/16 and M,
learning rate 16 / (125 sqrt(M)), batch 4,096, Adam, 100,000 steps, seed 42.

    python -m saearth.decompose.train --train train.npy --validation validation.npy --output runs/my_sae

``train.npy`` and ``validation.npy`` hold float32 ``[n, d]`` embeddings (TESSERA rows
scaled to unit length, see ``embeddings.py``). Writes ``sae.npz`` and ``metrics.json``.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .sae import MatryoshkaBatchTopKSAE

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
def evaluate(model: MatryoshkaBatchTopKSAE, values: torch.Tensor, batch_size: int) -> dict:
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
              steps: int = 100_000, batch_size: int = 4096, device: str | None = None):
    """Train a Matryoshka BatchTopK SAE; returns the model and its validation R^2 and mean L0."""
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train = torch.from_numpy(np.asarray(train, dtype=np.float32)).to(device)
    validation = torch.from_numpy(np.asarray(validation, dtype=np.float32)).to(device)
    m = dictionary_size
    if m % 16:
        raise ValueError("The dictionary size must be divisible by 16 for the Matryoshka prefixes.")
    prefixes = [m * n // 16 for n in (1, 3, 7, 16)]
    model = MatryoshkaBatchTopKSAE(train.shape[1], m, k, prefixes).to(device)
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dictionary-size", type=int, default=2048)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    model, metrics = train_sae(np.load(a.train), np.load(a.validation), a.dictionary_size, a.k, a.steps,
                               a.batch_size, a.device)
    a.output.mkdir(parents=True, exist_ok=True)
    model.save(a.output / "sae.npz")
    (a.output / "metrics.json").write_text(json.dumps({"validation": metrics, "prefixes": list(model.prefixes)}, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
