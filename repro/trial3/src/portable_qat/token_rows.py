"""Exact INT2 codecs and sparse fixed-scale initialization."""
from __future__ import annotations
import numpy as np

PACKINGS = ("offset_binary_lsb", "twos_complement_lsb")

def _validate(width, packing):
    if type(width) is not int or width <= 0 or width % 4 or packing not in PACKINGS:
        raise ValueError("unsupported INT2 layout: require byte-aligned rows and explicit LSB code mapping")

def unpack(raw, width, packing):
    _validate(width, packing)
    if len(raw) != width // 4:
        raise ValueError("wrong packed row length")
    b = np.frombuffer(raw, dtype=np.uint8)
    u = ((b[:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).astype(np.int8).reshape(-1)
    return u - 2 if packing == PACKINGS[0] else np.where(u >= 2, u - 4, u).astype(np.int8)

def pack(codes, width, packing):
    _validate(width, packing)
    a = np.asarray(codes)
    if a.shape != (width,) or a.dtype.kind not in "iu" or np.any(a < -2) or np.any(a > 1):
        raise ValueError("expected exact signed INT2 integers, no rounding")
    a = a.astype(np.int16)
    u = a + 2 if packing == PACKINGS[0] else a & 3
    return np.sum(u.reshape(-1, 4) << np.array([0, 2, 4, 6]), axis=1).astype(np.uint8).tobytes()

def initialize(original_codes, phrase_codes, phrase_scales, selected_scale):
    """All inputs represent rows from one independently scaled logical table."""
    original = np.asarray(original_codes)
    q = np.asarray(phrase_codes)
    s = np.asarray(phrase_scales, dtype=np.float32)
    scale = np.float32(selected_scale)
    if (q.ndim != 2 or q.shape[0] == 0 or q.shape[1:] != original.shape
            or s.shape != (q.shape[0],) or not np.all(np.isfinite(s))
            or np.any(s <= 0) or not np.isfinite(scale) or scale <= 0):
        raise ValueError("invalid row-local scale layout")
    for row in [original, *q]:
        pack(row, len(row), PACKINGS[0])
    latent = (q.astype(np.float32) * s[:, None]).mean(axis=0, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        raw = latent / scale
    if not np.all(np.isfinite(raw)):
        raise ValueError("nonfinite fixed-grid coordinates")
    rounded = np.rint(raw)
    effective = np.clip(rounded, -2, 1).astype(np.int8)
    reconstructed = effective.astype(np.float32) * scale
    a, b = latent.astype(np.float64), reconstructed.astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return dict(original_codes=original.tolist(), original_scale=float(scale),
                latent_row=latent.tolist(), effective_codes=effective.tolist(),
                reconstruction_rmse=float(np.sqrt(np.mean((a-b)**2))),
                cosine=float(np.dot(a,b)/denom) if denom else None,
                code_histogram={str(i):int(np.count_nonzero(effective==i)) for i in range(-2,2)},
                clipped_count=int(np.count_nonzero((rounded < -2) | (rounded > 1))),
                boundary_count=int(np.count_nonzero((effective == -2) | (effective == 1))),
                rounding="nearest_even", scale_policy="original_row_scale")

def row_offset(base, rows, width, token_id):
    _validate(width, PACKINGS[1])
    if any(type(x) is not int for x in (base, rows, token_id)) or base < 0 or rows <= 0 or not 0 <= token_id < rows:
        raise ValueError("invalid row address")
    return base + token_id * (width // 4)
