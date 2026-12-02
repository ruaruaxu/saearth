"""Sparse autoencoders: Matryoshka BatchTopK (the released models), BatchTopK and TopK.

- ``batchtopk``: training keeps the ``batch_size * k`` largest activations across the
  whole batch. Inference uses a single frozen activation threshold, so the code of an
  embedding does not depend on the other embeddings in its batch.
- ``matryoshka_batchtopk``: BatchTopK whose reconstruction loss is averaged over nested
  dictionary prefixes (by default M/16, 3M/16, 7M/16 and M), which orders the dimensions
  from coarse to fine.
- ``topk``: every row keeps exactly its own ``k`` largest activations, in training and
  at inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


ARCHITECTURES = ("matryoshka_batchtopk", "batchtopk", "topk")


def default_prefixes(dictionary_size: int, architecture: str) -> list[int]:
    if architecture != "matryoshka_batchtopk":
        return [dictionary_size]
    if dictionary_size % 16:
        raise ValueError("The default Matryoshka prefixes need a dictionary size divisible by 16.")
    return [dictionary_size * n // 16 for n in (1, 3, 7, 16)]


@dataclass(frozen=True)
class StepResult:
    loss: Tensor
    reconstruction_loss: Tensor
    auxiliary_loss: Tensor
    codes: Tensor


class SparseAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        dictionary_size: int,
        k: int,
        architecture: str = "matryoshka_batchtopk",
        prefixes: Sequence[int] | None = None,
        *,
        auxiliary_coefficient: float = 1.0 / 32.0,
        dead_token_threshold: int = 10_000_000,
        threshold_beta: float = 0.999,
        threshold_start_step: int = 1_000,
    ) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}")
        prefixes = tuple(int(p) for p in (prefixes or default_prefixes(dictionary_size, architecture)))
        if prefixes[-1] != dictionary_size or tuple(sorted(set(prefixes))) != prefixes:
            raise ValueError("Prefixes must increase strictly and end at dictionary_size.")
        if architecture != "matryoshka_batchtopk" and len(prefixes) > 1:
            raise ValueError("Only matryoshka_batchtopk uses nested prefixes.")
        self.architecture = architecture
        self.input_dim = int(input_dim)
        self.dictionary_size = int(dictionary_size)
        self.k = int(k)
        self.prefixes = prefixes
        self.auxiliary_coefficient = float(auxiliary_coefficient)
        self.dead_token_threshold = int(dead_token_threshold)
        self.threshold_beta = float(threshold_beta)
        self.threshold_start_step = int(threshold_start_step)
        self.top_k_auxiliary = self.input_dim // 2

        self.W_dec = nn.Parameter(torch.empty(self.dictionary_size, self.input_dim))
        nn.init.kaiming_uniform_(self.W_dec)
        self.normalize_decoder_()
        self.W_enc = nn.Parameter(self.W_dec.detach().clone().T)
        self.b_enc = nn.Parameter(torch.zeros(self.dictionary_size))
        self.b_dec = nn.Parameter(torch.zeros(self.input_dim))
        self.register_buffer("threshold", torch.tensor(-1.0, dtype=torch.float32))
        self.register_buffer("tokens_since_fired", torch.zeros(self.dictionary_size, dtype=torch.long))

    # ----- encoding and decoding -----

    def preactivations(self, inputs: Tensor) -> Tensor:
        return F.relu((inputs - self.b_dec) @ self.W_enc + self.b_enc)

    def encode(self, inputs: Tensor) -> Tensor:
        """Sparse code of each row (inference): activations above the frozen threshold, or the row's top k for TopK."""
        if self.architecture == "topk":
            return self.batch_topk(self.preactivations(inputs))
        if float(self.threshold.item()) < 0:
            raise RuntimeError("The inference threshold has not been calibrated.")
        post_relu = self.preactivations(inputs)
        return post_relu * (post_relu > self.threshold)

    def decode(self, codes: Tensor, prefix: int | None = None) -> Tensor:
        width = self.dictionary_size if prefix is None else int(prefix)
        return codes[:, :width] @ self.W_dec[:width] + self.b_dec

    # ----- training -----

    def batch_topk(self, post_relu: Tensor) -> Tensor:
        if self.architecture == "topk":
            values, indices = post_relu.topk(self.k, dim=-1, sorted=False)
            return torch.zeros_like(post_relu).scatter_(-1, indices, values)
        keep = int(post_relu.shape[0]) * self.k
        values, indices = post_relu.flatten().topk(keep, sorted=False)
        return torch.zeros_like(post_relu.flatten()).scatter_(0, indices, values).reshape_as(post_relu)

    def training_step(self, inputs: Tensor, step: int) -> StepResult:
        post_relu = self.preactivations(inputs)
        codes = self.batch_topk(post_relu)
        prefix_losses = []
        reconstruction = torch.zeros_like(inputs) + self.b_dec
        cursor = 0
        for prefix in self.prefixes:
            reconstruction = reconstruction + codes[:, cursor:prefix] @ self.W_dec[cursor:prefix]
            prefix_losses.append((inputs.float() - reconstruction.float()).pow(2).sum(dim=-1).mean())
            cursor = prefix
        reconstruction_loss = torch.stack(prefix_losses).mean()

        fired = codes.sum(dim=0) > 0
        self.tokens_since_fired.add_(int(inputs.shape[0]))
        self.tokens_since_fired[fired] = 0
        auxiliary_loss = self._auxiliary_loss((inputs - reconstruction).detach(), post_relu)
        loss = reconstruction_loss + self.auxiliary_coefficient * auxiliary_loss
        if int(step) > self.threshold_start_step:
            self._update_threshold(codes)
        return StepResult(loss, reconstruction_loss, auxiliary_loss, codes)

    def _auxiliary_loss(self, residual: Tensor, post_relu: Tensor) -> Tensor:
        """AuxK loss: dead latents reconstruct the residual, which revives them."""
        dead = self.tokens_since_fired >= self.dead_token_threshold
        dead_count = int(dead.sum().item())
        if dead_count == 0:
            return torch.zeros((), dtype=residual.dtype, device=residual.device)
        k_aux = min(self.top_k_auxiliary, dead_count)
        candidates = torch.where(dead[None], post_relu, -torch.inf)
        values, indices = candidates.topk(k_aux, dim=-1, sorted=False)
        auxiliary_reconstruction = torch.zeros_like(post_relu).scatter_(1, indices, values) @ self.W_dec
        numerator = (residual.float() - auxiliary_reconstruction.float()).pow(2).sum(dim=-1).mean()
        centered = residual.float() - residual.float().mean(dim=0, keepdim=True)
        return (numerator / centered.pow(2).sum(dim=-1).mean()).nan_to_num(0.0)

    @torch.no_grad()
    def _update_threshold(self, codes: Tensor) -> None:
        """Exponential moving average of the smallest kept activation in each batch."""
        active = codes[codes > 0]
        minimum = torch.zeros((), device=codes.device) if active.numel() == 0 else active.min().float()
        if float(self.threshold.item()) < 0:
            self.threshold.copy_(minimum)
        else:
            self.threshold.mul_(self.threshold_beta).add_(minimum, alpha=1.0 - self.threshold_beta)

    @torch.no_grad()
    def project_decoder_gradient_(self) -> None:
        """Remove the gradient component that would change the decoder row norms."""
        if self.W_dec.grad is None:
            return
        normalized = F.normalize(self.W_dec, dim=-1)
        self.W_dec.grad.sub_((self.W_dec.grad * normalized).sum(dim=-1, keepdim=True) * normalized)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.copy_(F.normalize(self.W_dec, dim=-1))

    # ----- saving and loading -----

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            W_enc=self.W_enc.detach().cpu().numpy(),
            W_dec=self.W_dec.detach().cpu().numpy(),
            b_enc=self.b_enc.detach().cpu().numpy(),
            b_dec=self.b_dec.detach().cpu().numpy(),
            threshold=self.threshold.cpu().numpy(),
            k=np.int64(self.k),
            prefixes=np.asarray(self.prefixes, dtype=np.int64),
            architecture=np.str_(self.architecture),
        )


def load_sae(path: str | Path, device: str = "cpu") -> SparseAutoencoder:
    """Load an SAE saved with ``save`` (the released models are Matryoshka BatchTopK) for inference."""
    arrays = np.load(path)
    dictionary_size, input_dim = arrays["W_dec"].shape
    prefixes = arrays["prefixes"].tolist()
    architecture = (str(arrays["architecture"]) if "architecture" in arrays.files
                    else "matryoshka_batchtopk" if len(prefixes) > 1 else "batchtopk")
    model = SparseAutoencoder(input_dim, dictionary_size, int(arrays["k"]), architecture, prefixes)
    with torch.no_grad():
        for name in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold"):
            getattr(model, name).copy_(torch.from_numpy(arrays[name]))
    return model.to(device).eval()


@torch.no_grad()
def encode(model: SparseAutoencoder, embeddings: np.ndarray, batch_size: int = 65_536) -> np.ndarray:
    """Dense ``[n, dictionary_size]`` float32 sparse codes of ``[n, input_dim]`` embeddings."""
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(embeddings), batch_size):
        batch = torch.from_numpy(np.array(embeddings[start:start + batch_size], dtype=np.float32))
        if not torch.isfinite(batch).all():
            raise ValueError("embeddings contain NaN or infinite values (e.g. masked pixels); drop those rows first")
        out.append(model.encode(batch.to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)
