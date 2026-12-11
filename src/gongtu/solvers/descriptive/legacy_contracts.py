"""JSON-compatible geometry contract. All 3D points are (x, y, z).

Coordinates here are engineering coordinates, not screenshot pixels. View to
pixel calibration is supplied separately by the observation/renderer layer.
"""
from __future__ import annotations

import math

VIEW_AXES = {"front": (0, 2), "top": (0, 1), "left": (1, 2)}
# Larger depth is nearer the observer; y is positive toward the front viewer.
VIEW_DEPTH = {"front": (1, 1), "top": (2, 1), "left": (0, -1)}


def finite_point(value, dimensions=3):
    if isinstance(value, (str, bytes, dict)) or not hasattr(value, "__len__") or len(value) != dimensions:
        raise ValueError(f"expected {dimensions} coordinates")
    if any(isinstance(v, bool) for v in value):
        raise ValueError("boolean is not a coordinate")
    point = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in point):
        raise ValueError("non-finite coordinate")
    return point


def project_point(point, view):
    p = finite_point(point)
    a, b = VIEW_AXES[view]
    return [p[a], p[b]]


def recover_point(projections, tolerance=1e-6):
    """Reject inconsistent shared axes instead of overwriting by view order."""
    components = {}
    if not projections or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("missing projections or invalid tolerance")
    for view, values in projections.items():
        if view not in VIEW_AXES:
            raise ValueError(f"unsupported view {view}")
        for axis, value in zip(VIEW_AXES[view], finite_point(values, 2)):
            if axis in components and abs(components[axis] - value) > tolerance:
                raise ValueError("inconsistent shared projection coordinate")
            components.setdefault(axis, value)
    if len(components) != 3:
        raise ValueError("insufficient independent projection coordinates")
    return [components[i] for i in range(3)]


def candidate(points, edges=(), *, kinds=None):
    pts = {str(name): list(finite_point(p)) for name, p in points.items()}
    edge_list = [list(e) for e in edges]
    projections = {}
    for view in VIEW_AXES:
        projected = {name: project_point(p, view) for name, p in pts.items()}
        lines = []
        for i, (a, b) in enumerate(edge_list):
            if a not in pts or b not in pts:
                raise ValueError("edge references unknown point")
            kind = kinds[i] if kinds else "solid"
            lines.append({"start": projected[a], "end": projected[b],
                          "kind": kind, "role": "answer"})
        projections[view] = {"points": projected, "lines": lines}
    return {"points": pts, "edges": edge_list, "projections": projections}


def result(status, *, candidates=(), reason="", steps=(), traces=(),
           validation=None, evidence=(), **extra):
    return {"status": status, "reason": reason, "candidates": list(candidates),
            "steps": list(steps), "traces": list(traces),
            "validation": validation or {}, "evidence": list(evidence), **extra}
