"""Opt-in exact-forward straight-through derivative for Gemma SRQ activations.

The upstream mobile-QAT forward rounds/clamps activations and therefore has a
zero derivative almost everywhere. This helper is intentionally opt-in: it
leaves every forward value bit-identical and changes only the backward
estimator. Production training must enable it explicitly and record that
estimator choice in its run identity.
"""
from __future__ import annotations

import torch


class _ExactForwardSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
        return quantized

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def exact_forward_ste(values: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
    if values.shape != quantized.shape or values.dtype != quantized.dtype:
        raise ValueError("SRQ values and exact quantized forward must have matching shape and dtype")
    return _ExactForwardSTE.apply(values, quantized)


def install_transformers_srq_ste():
    """Temporarily patch the installed Transformers SRQ function; return restore()."""
    from transformers.integrations import gemma_quant

    original = gemma_quant.apply_srq

    def apply_srq_ste(values, scale, bits=8):
        exact = original(values, scale, bits)
        return exact_forward_ste(values, exact)

    gemma_quant.apply_srq = apply_srq_ste
    restored = False

    def restore():
        nonlocal restored
        if not restored:
            gemma_quant.apply_srq = original
            restored = True

    return restore


def install_transformers_srq_ste_with_original():
    """Install the diagnostic estimator and retain the true pre-patch callable."""
    from transformers.integrations import gemma_quant

    original = gemma_quant.apply_srq
    restore = install_transformers_srq_ste()
    return original, restore
