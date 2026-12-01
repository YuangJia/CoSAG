"""Deterministic PCA and shared-binding codec used by CoSAG.

The on-disk artifact stores LZMA-coded int8 PCA coefficients, fp16
bases/means/scales, one Morton-ordered fine binding, and two small parent
tables. Coefficient and integer streams are LZMA-compressed. Decoding requires
the frozen 3DGS checkpoint so the same Morton order can be reconstructed
without storing a permutation.
"""

from __future__ import annotations

import lzma
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


FORMAT_NAME = "cosag"
FORMAT_VERSION = 2
SUPPORTED_FORMAT_VERSIONS = (1, 2)
FEATURE_DIM = 512


def morton_order(xyz: np.ndarray) -> np.ndarray:
    """Return a deterministic 16-bit-per-axis Morton ordering."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {xyz.shape}")
    lo = xyz.min(axis=0)
    span = xyz.max(axis=0) - lo
    span[span == 0] = 1
    quantized = np.clip((xyz - lo) / span * 65535, 0, 65535).astype(np.uint64)
    code = np.zeros(len(xyz), dtype=np.uint64)
    for bit in range(16):
        for axis in range(3):
            code |= (
                ((quantized[:, axis] >> np.uint64(bit)) & np.uint64(1))
                << np.uint64(3 * bit + axis)
            )
    return np.argsort(code, kind="stable")


def mode_parent(
    child_binding: np.ndarray, parent_binding: np.ndarray, child_count: int
) -> np.ndarray:
    """Map every child anchor to its modal parent anchor."""
    child_binding = np.asarray(child_binding, dtype=np.int64)
    parent_binding = np.asarray(parent_binding, dtype=np.int64)
    if child_binding.shape != parent_binding.shape:
        raise ValueError("child and parent bindings must have the same shape")
    result = np.full(child_count, -1, dtype=np.int64)
    order = np.argsort(child_binding, kind="stable")
    children = child_binding[order]
    parents = parent_binding[order]
    unique, starts = np.unique(children, return_index=True)
    ends = np.r_[starts[1:], len(children)]
    for child, start, end in zip(unique, starts, ends):
        values, counts = np.unique(parents[start:end], return_counts=True)
        result[child] = values[counts.argmax()]
    if np.any(result < 0):
        missing = np.flatnonzero(result < 0)
        raise ValueError(f"{len(missing)} child anchors have no Gaussian support")
    return result


def _integer_dtype(max_value: int) -> np.dtype:
    if max_value <= np.iinfo(np.uint16).max:
        return np.dtype("<u2")
    if max_value <= np.iinfo(np.uint32).max:
        return np.dtype("<u4")
    raise ValueError(f"anchor index {max_value} exceeds uint32")


def encode_integer_array(values: np.ndarray) -> Dict[str, object]:
    """Encode a non-negative integer array as an LZMA byte stream."""
    values = np.asarray(values)
    if values.size and values.min() < 0:
        raise ValueError("binding arrays cannot contain negative values")
    dtype = _integer_dtype(int(values.max()) if values.size else 0)
    raw = np.ascontiguousarray(values, dtype=dtype).tobytes()
    compressed = lzma.compress(raw, preset=6)
    return {
        "dtype": dtype.str,
        "shape": tuple(values.shape),
        # A uint8 tensor avoids pickle protocol 2 expanding arbitrary bytes.
        "data": torch.from_numpy(np.frombuffer(compressed, dtype=np.uint8).copy()),
    }


def decode_integer_array(payload: Dict[str, object]) -> np.ndarray:
    """Decode an integer stream produced by :func:`encode_integer_array`."""
    dtype = np.dtype(str(payload["dtype"]))
    shape = tuple(int(x) for x in payload["shape"])
    encoded = payload["data"]
    if torch.is_tensor(encoded):
        encoded = encoded.detach().cpu().numpy().tobytes()
    raw = lzma.decompress(encoded)
    expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if len(raw) != expected:
        raise ValueError(
            f"corrupt integer stream: decoded {len(raw)} bytes, expected {expected}"
        )
    return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(np.int64, copy=True)


def encode_tensor_lzma(tensor: torch.Tensor) -> Dict[str, object]:
    """Encode a contiguous CPU tensor as a self-describing LZMA stream."""
    array = tensor.detach().cpu().contiguous().numpy()
    compressed = lzma.compress(array.tobytes(), preset=6)
    return {
        "dtype": array.dtype.str,
        "shape": tuple(array.shape),
        "data": torch.from_numpy(np.frombuffer(compressed, dtype=np.uint8).copy()),
    }


def decode_tensor_lzma(payload: Dict[str, object]) -> torch.Tensor:
    """Decode a tensor stream produced by :func:`encode_tensor_lzma`."""
    dtype = np.dtype(str(payload["dtype"]))
    shape = tuple(int(x) for x in payload["shape"])
    encoded = payload["data"]
    if torch.is_tensor(encoded):
        encoded = encoded.detach().cpu().numpy().tobytes()
    raw = lzma.decompress(encoded)
    expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if len(raw) != expected:
        raise ValueError(
            f"corrupt tensor stream: decoded {len(raw)} bytes, expected {expected}"
        )
    return torch.from_numpy(np.frombuffer(raw, dtype=dtype).reshape(shape).copy())


def quantize_anchor_table(features: torch.Tensor, rank: int) -> Dict[str, torch.Tensor]:
    """Fit deterministic PCA and quantize each coefficient column to int8."""
    features = F.normalize(features.detach().float().cpu(), dim=1)
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
        raise ValueError(
            f"anchor table must have shape (K, {FEATURE_DIM}), got {tuple(features.shape)}"
        )
    if not 1 <= rank <= min(features.shape):
        raise ValueError(f"invalid PCA rank {rank} for table {tuple(features.shape)}")

    mean = features.mean(dim=0, keepdim=True)
    centered = features - mean
    covariance = centered.T @ centered / max(1, centered.shape[0])
    _, eigenvectors = torch.linalg.eigh(covariance)
    basis = eigenvectors[:, -rank:]
    coefficients = centered @ basis
    scale = coefficients.abs().amax(dim=0).clamp_min(1e-9) / 127.0
    quantized = torch.round(coefficients / scale).clamp(-127, 127).to(torch.int8)
    return {
        "coefficients": quantized.contiguous(),
        "scale": scale.half().contiguous(),
        "basis": basis.half().contiguous(),
        "mean": mean.squeeze(0).half().contiguous(),
        "rank": rank,
        "anchor_count": features.shape[0],
    }


def reconstruct_anchor_table(
    payload: Dict[str, object], device: str | torch.device = "cuda"
) -> torch.Tensor:
    """Reconstruct and L2-normalize a quantized anchor table."""
    coefficients_payload = payload["coefficients"]
    if torch.is_tensor(coefficients_payload):
        # Backward compatibility with format version 1 artifacts.
        coefficients = coefficients_payload
    else:
        coefficients = decode_tensor_lzma(coefficients_payload)
    coefficients = coefficients.to(device=device, dtype=torch.float32)
    scale = payload["scale"].to(device=device, dtype=torch.float32)
    basis = payload["basis"].to(device=device, dtype=torch.float32)
    mean = payload["mean"].to(device=device, dtype=torch.float32)
    return F.normalize((coefficients * scale) @ basis.T + mean, dim=1)


def pack_artifacts(
    artifacts: Sequence[Dict[str, object]],
    xyz: np.ndarray,
    ranks: Sequence[int] = (16, 32, 128),
) -> Tuple[Dict[str, object], Dict[str, float]]:
    """Build a deployable three-level CoSAG artifact."""
    if len(artifacts) != 3 or len(ranks) != 3:
        raise ValueError("CoSAG expects exactly three artifacts and three PCA ranks")

    bindings = [
        artifact["gaussian_to_anchor_index"].detach().cpu().numpy().astype(np.int64)
        for artifact in artifacts
    ]
    gaussian_count = len(bindings[0])
    if any(len(binding) != gaussian_count for binding in bindings):
        raise ValueError("all level artifacts must describe the same Gaussians")
    if len(xyz) != gaussian_count:
        raise ValueError(
            f"checkpoint has {len(xyz)} Gaussians but artifacts have {gaussian_count}"
        )

    anchor_counts = [int(artifact["anchor_recon"].shape[0]) for artifact in artifacts]
    parents_12 = mode_parent(bindings[0], bindings[1], anchor_counts[0])
    parents_23 = mode_parent(bindings[1], bindings[2], anchor_counts[1])
    order = morton_order(xyz)

    quantized_levels = [
        quantize_anchor_table(artifact["anchor_recon"], rank)
        for artifact, rank in zip(artifacts, ranks)
    ]
    coefficient_raw_bytes = sum(
        level["coefficients"].numel() * level["coefficients"].element_size()
        for level in quantized_levels
    )
    levels = []
    for level in quantized_levels:
        coded_level = dict(level)
        coded_level["coefficients"] = encode_tensor_lzma(level["coefficients"])
        levels.append(coded_level)
    streams = {
        "fine_morton": encode_integer_array(bindings[0][order]),
        "parent_12": encode_integer_array(parents_12),
        "parent_23": encode_integer_array(parents_23),
    }
    shared_2 = parents_12[bindings[0]]
    shared_3 = parents_23[shared_2]
    fine_binding_bytes = int(streams["fine_morton"]["data"].numel())
    parent_12_bytes = int(streams["parent_12"]["data"].numel())
    parent_23_bytes = int(streams["parent_23"]["data"].numel())
    coefficient_coded_bytes = int(
        sum(level["coefficients"]["data"].numel() for level in levels)
    )
    basis_bytes = int(
        sum(level["basis"].numel() * level["basis"].element_size() for level in levels)
    )
    mean_bytes = int(
        sum(level["mean"].numel() * level["mean"].element_size() for level in levels)
    )
    scale_bytes = int(
        sum(level["scale"].numel() * level["scale"].element_size() for level in levels)
    )
    binding_bytes = fine_binding_bytes + parent_12_bytes + parent_23_bytes
    feature_bytes = coefficient_coded_bytes + basis_bytes + mean_bytes + scale_bytes
    stats = {
        "gaussian_count": gaussian_count,
        "anchor_count_l1": anchor_counts[0],
        "anchor_count_l2": anchor_counts[1],
        "anchor_count_l3": anchor_counts[2],
        "shared_match_l2": float(np.mean(shared_2 == bindings[1])),
        "shared_match_l3": float(np.mean(shared_3 == bindings[2])),
        "fine_binding_bytes": fine_binding_bytes,
        "parent_12_bytes": parent_12_bytes,
        "parent_23_bytes": parent_23_bytes,
        "binding_bytes": binding_bytes,
        "coefficient_raw_bytes": int(coefficient_raw_bytes),
        "coefficient_coded_bytes": coefficient_coded_bytes,
        "basis_bytes": basis_bytes,
        "mean_bytes": mean_bytes,
        "scale_bytes": scale_bytes,
        "feature_bytes": feature_bytes,
        "payload_bytes": binding_bytes + feature_bytes,
    }
    payload = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "feature_dim": FEATURE_DIM,
        "ranks": tuple(int(rank) for rank in ranks),
        "levels": levels,
        "bindings": streams,
        "meta": stats,
    }
    return payload, stats


def unpack_artifact(
    payload: Dict[str, object],
    xyz: np.ndarray,
    device: str | torch.device = "cuda",
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Decode anchor tables and shared bindings for evaluation/rendering."""
    if payload.get("format") != FORMAT_NAME:
        raise ValueError("not a CoSAG artifact")
    if payload.get("format_version") not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported CoSAG format version {payload.get('format_version')}"
        )
    gaussian_count = int(payload["meta"]["gaussian_count"])
    if len(xyz) != gaussian_count:
        raise ValueError(
            f"checkpoint has {len(xyz)} Gaussians but artifact expects {gaussian_count}"
        )

    order = morton_order(xyz)
    fine_morton = decode_integer_array(payload["bindings"]["fine_morton"])
    fine = np.empty(gaussian_count, dtype=np.int64)
    fine[order] = fine_morton
    parent_12 = decode_integer_array(payload["bindings"]["parent_12"])
    parent_23 = decode_integer_array(payload["bindings"]["parent_23"])
    middle = parent_12[fine]
    coarse = parent_23[middle]
    decoded_bindings = (fine, middle, coarse)

    result = []
    for level, binding in zip(payload["levels"], decoded_bindings):
        features = reconstruct_anchor_table(level, device=device)
        indices = torch.from_numpy(binding).to(device=device, dtype=torch.long)
        result.append((features, indices))
    return result
