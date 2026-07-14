"""
Laplace-Beltrami positional encoding builder + caching.

Given a mesh, assemble (A, M), solve for K eigenfunctions, and return node features
Φ (n_nodes, K) for the network. Optional per-column standardization improves NN
conditioning (the raw eigenfunctions scale like 1/sqrt(volume)). Eigenpairs are the
expensive one-time offline cost, so we cache them to .npz keyed by mesh + K.
"""
from __future__ import annotations
import os
import hashlib
import numpy as np
from . import fem, eigen


def _mesh_hash(nodes, tets, K) -> str:
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(nodes).tobytes())
    h.update(np.ascontiguousarray(tets).tobytes())
    h.update(str(K).encode())
    return h.hexdigest()[:16]


def build_encoding(nodes, tets, K, standardize=True, cache_dir=None, lumped_mass=False):
    """Return (features, eigvals, meta). features: (n_nodes, K) float32-ready array.

    If cache_dir is given, eigenpairs are saved/loaded from there.
    meta contains 'mean','std' used for standardization (reuse for query points).
    """
    key = _mesh_hash(nodes, tets, K)
    path = os.path.join(cache_dir, f"eig_{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        d = np.load(path)
        evals, evecs = d["evals"], d["evecs"]
    else:
        A, M = fem.assemble(nodes, tets, lumped_mass=lumped_mass)
        evals, evecs = eigen.laplace_beltrami_eigenfunctions(A, M, K=K, drop_constant=True)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(path, evals=evals, evecs=evecs)

    feats = evecs.copy()
    mean = feats.mean(axis=0)
    std = feats.std(axis=0) + 1e-12
    if standardize:
        feats = (feats - mean) / std
    meta = {"mean": mean, "std": std, "evals": evals, "standardize": standardize}
    return feats.astype(np.float32), evals, meta


def build_operator_bundle(nodes, tets, lumped_mass=True):
    """Assemble everything the Stokes residual needs and return numpy + info.

    Returns dict with A, M, Gx, Gy, Gz (scipy csr) and L = M^{-1} A (weak Laplacian).
    Convert to torch sparse with stokes.sparse_from_scipy when training.
    """
    import scipy.sparse as sp
    A, M = fem.assemble(nodes, tets)
    Gx, Gy, Gz = fem.gradient_operators(nodes, tets)
    Minv = sp.diags(1.0 / np.maximum(np.asarray(M.sum(axis=1)).ravel(), 1e-30))
    L = (Minv @ A).tocsr()
    return {"A": A, "M": M, "Gx": Gx, "Gy": Gy, "Gz": Gz, "L": L}
