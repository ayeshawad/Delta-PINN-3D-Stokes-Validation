"""
Boundary extraction + outward node normals for tetrahedral meshes.

WSS needs the outward wall normal at each wall node. We extract boundary faces
(triangles belonging to exactly one tet), orient them outward (away from the tet's
opposite vertex), and area-average to nodes. Works for any geometry — straight,
bent, stenosed, or the real chick-lumen mesh.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np


def boundary_faces(tets):
    """Return list of (face_node_triplet, opposite_node) for boundary faces."""
    seen = defaultdict(list)
    for t in tets:
        for k in range(4):
            fn = tuple(t[i] for i in range(4) if i != k)
            seen[tuple(sorted(fn))].append((fn, t[k]))
    return [v[0] for v in seen.values() if len(v) == 1]


def node_normals(nodes, tets):
    """Outward unit normals at boundary nodes.

    Returns (normals (n_nodes,3), boundary_mask (n_nodes,)). Interior nodes get 0.
    """
    nrm = np.zeros((len(nodes), 3))
    for fn, opp in boundary_faces(tets):
        p = nodes[list(fn)]
        v = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(v, p.mean(0) - nodes[opp]) < 0:      # orient away from interior
            v = -v
        nn = np.linalg.norm(v) + 1e-30
        v = v / nn
        for nd in fn:
            nrm[nd] += v
    norms = np.linalg.norm(nrm, axis=1)
    mask = norms > 1e-12
    nrm[mask] /= norms[mask][:, None]
    return nrm, mask
