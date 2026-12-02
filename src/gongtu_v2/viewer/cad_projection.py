"""Optional exact CAD hidden-line projection of an already modeled cq.Shape.

World axes are x right, y back, z up. Returned polylines use Cartesian Y up,
the shape's original units, and the world origin: no layout, scaling or SVG
Y inversion is applied. HLR visibility is computed by Open CASCADE; curved
edges are subsequently approximated by polylines. This module neither builds
a solid from an image nor infers missing dimensions or topology.

CadQuery/OCP is imported only when project_shape is called. The standard
library drawing helpers can therefore be used without this optional stack.
"""

from math import dist, hypot, isfinite
from numbers import Real


_VIEWS = {
    "front": ((0, -1, 0), (1, 0, 0)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "left": ((-1, 0, 0), (0, -1, 0)),
    "iso": ((1, -1, 1), (1, 1, 0)),
}
_KERNEL_TOLERANCE = 1e-7
_MIN_DEFLECTION = 1e-6


def _clean_path(points, tolerance):
    """Remove numerical repeats only, retaining each actual HLR edge split."""
    result = []
    for point in points:
        if not all(isfinite(value) for value in point):
            raise RuntimeError("CAD projection produced a nonfinite coordinate")
        if not result or dist(point, result[-1]) > tolerance:
            result.append(point)
    if len(result) > 2 and dist(result[0], result[-1]) <= tolerance:
        result[-1] = result[0]
    return result if len(result) >= 2 else None


def _same_path(first, second, tolerance):
    """Compare sampled paths, including reverse direction and closed-loop phase."""
    if len(first) != len(second):
        return False
    if all(dist(a, b) <= tolerance for a, b in zip(first, second)):
        return True
    if all(dist(a, b) <= tolerance for a, b in zip(first, reversed(second))):
        return True
    if first[0] != first[-1] or second[0] != second[-1]:
        return False
    a, b = first[:-1], second[:-1]
    size = len(a)
    for offset, point in enumerate(b):
        if dist(a[0], point) > tolerance:
            continue
        for direction in (1, -1):
            if all(dist(a[index], b[(offset + direction*index) % size]) <= tolerance
                   for index in range(size)):
                return True
    return False


def _unique_paths(paths, tolerance):
    result = []
    for path in paths:
        if not any(_same_path(path, other, tolerance) for other in result):
            result.append(path)
    return result


def _segment_covered(first, last, visible_segments, tolerance):
    """Check collinear coverage, allowing several visible segments to cover one."""
    length = dist(first, last)
    ux, uy = (last[0] - first[0])/length, (last[1] - first[1])/length
    intervals = []
    for start, end in visible_segments:
        sx, sy = start[0] - first[0], start[1] - first[1]
        ex, ey = end[0] - first[0], end[1] - first[1]
        if abs(sx*uy - sy*ux) > tolerance or abs(ex*uy - ey*ux) > tolerance:
            continue
        low, high = sorted((sx*ux + sy*uy, ex*ux + ey*uy))
        if high >= -tolerance and low <= length + tolerance:
            intervals.append((max(0.0, low), min(length, high)))
    reached = 0.0
    for low, high in sorted(intervals):
        if low > reached + tolerance:
            return False
        reached = max(reached, high)
        if reached >= length - tolerance:
            return True
    return False


def project_shape(shape, view, deflection=0.1):
    """Return {'visible': [...], 'hidden': [...], 'bounds': (xmin,ymin,xmax,ymax)}.

    Each path is a list of (x,y) float tuples representing one HLR edge or
    visibility fragment. view is exactly front, top, left or iso. Directions
    and screen bases are fixed by _VIEWS; iso has X=(x+y)/sqrt(2) and
    Y=(-x+y+2*z)/sqrt(6). Accept a cq.Shape, e.g. workplane.val(), not a
    Workplane. Null, invalid, empty and point-only projections are rejected.

    deflection is a finite real number in model units, at least
    max(1e-6, model_bounding_box_diagonal*1e-8). The relative floor prevents
    impractically dense sampling; rescale the model for smaller tolerances.
    Short edges may be sampled more finely than requested to avoid collapsing
    small closed contours. Bounds enclose the returned sampled polylines.

    Sharp edges and silhouettes are included; Rg1 tangencies and surface seams
    are omitted. Numerically repeated paths and hidden paths wholly covered
    by matching visible samples or collinear visible segments are removed.
    Partial overlaps and coincident curves with different discretizations
    are not geometrically trimmed. Render ALL hidden paths first and ALL
    visible paths last, with visible stroke width at least the hidden width.

    Missing/broken optional imports and kernel projection/sampling failures
    raise RuntimeError. Bad values/geometry raise ValueError; a non-cq.Shape
    raises TypeError. This function does not modify the input solid.
    """
    if not isinstance(view, str) or view not in _VIEWS:
        raise ValueError("view must be front, top, left or iso")
    if isinstance(deflection, bool) or not isinstance(deflection, Real):
        raise ValueError("deflection must be a finite real number")
    try:
        requested = float(deflection)
    except (OverflowError, ValueError):
        raise ValueError("deflection must be a finite real number") from None
    if not isfinite(requested) or requested < _MIN_DEFLECTION:
        raise ValueError("deflection must be finite and at least 1e-6 model units")

    try:
        import cadquery as cq
        from OCP.BRepLib import BRepLib
        from OCP.GCPnts import GCPnts_QuasiUniformDeflection
        from OCP.HLRAlgo import HLRAlgo_Projector
        from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "CAD projection requires a working CadQuery and OCP installation; "
            "install the optional 'cadquery' package in this Python environment"
        ) from error

    if not isinstance(shape, cq.Shape):
        raise TypeError("shape must be a CadQuery cq.Shape; use workplane.val()")
    if shape.wrapped.IsNull() or not shape.isValid() or not shape.Edges():
        raise ValueError("shape must be valid, nonempty and contain edges")
    try:
        box = shape.BoundingBox()
        coordinates = (box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax)
        diagonal = hypot(box.xlen, box.ylen, box.zlen)
    except Exception as error:
        raise ValueError("shape must have a finite usable bounding box") from error
    if (not all(isfinite(value) for value in coordinates)
            or not isfinite(diagonal) or diagonal <= _KERNEL_TOLERANCE):
        raise ValueError("shape must have finite coordinates and a nonzero extent")
    minimum = max(_MIN_DEFLECTION, diagonal*1e-8)
    if requested < minimum:
        raise ValueError(f"deflection must be at least {minimum:g} for this model scale")
    tolerance = max(_KERNEL_TOLERANCE, diagonal*1e-12)

    normal, x_direction = _VIEWS[view]
    try:
        hlr = HLRBRep_Algo()
        hlr.Add(shape.wrapped)
        axes = gp_Ax2(gp_Pnt(), gp_Dir(*normal), gp_Dir(*x_direction))
        hlr.Projector(HLRAlgo_Projector(axes))
        hlr.Update()
        hlr.Hide()
        converted = HLRBRep_HLRToShape(hlr)

        def sample_compounds(compounds):
            paths = []
            for compound in compounds:
                if compound.IsNull():
                    continue
                # As in CadQuery's SVG exporter: HLR edges initially have 2D
                # p-curves only. Sampling before this repair can segfault.
                if not BRepLib.BuildCurves3d_s(compound, _KERNEL_TOLERANCE):
                    raise RuntimeError("could not build 3D curves for HLR output")
                for edge in cq.Shape(compound).Edges():
                    length = edge.Length()
                    if not isfinite(length):
                        raise RuntimeError("HLR produced a nonfinite edge length")
                    if length <= tolerance:
                        continue
                    curve = edge._geomAdaptor()
                    start, end = curve.FirstParameter(), curve.LastParameter()
                    if not isfinite(start) or not isfinite(end):
                        raise RuntimeError("HLR produced a nonfinite curve parameter")
                    sampling = GCPnts_QuasiUniformDeflection(
                        curve, min(requested, length/16), start, end)
                    if not sampling.IsDone() or sampling.NbPoints() < 2:
                        raise RuntimeError("could not sample an HLR curve")
                    points = [sampling.Value(index)
                              for index in range(1, sampling.NbPoints() + 1)]
                    path = _clean_path([(point.X(), point.Y()) for point in points],
                                       tolerance)
                    if path is not None:
                        paths.append(path)
            return _unique_paths(paths, tolerance)

        visible = sample_compounds((converted.VCompound(), converted.OutLineVCompound()))
        hidden = sample_compounds((converted.HCompound(), converted.OutLineHCompound()))
    except Exception as error:
        raise RuntimeError(f"CAD hidden-line projection failed: {error}") from error

    visible_segments = [(first, last) for path in visible
                        for first, last in zip(path, path[1:])]
    hidden = [path for path in hidden
              if not any(_same_path(path, other, tolerance) for other in visible)
              and not all(_segment_covered(first, last, visible_segments, tolerance)
                          for first, last in zip(path, path[1:]))]
    points = [point for path in visible + hidden for point in path]
    if not points:
        raise ValueError("projection contains no nonzero drawable edges")
    xs, ys = zip(*points)
    return {"visible": visible, "hidden": hidden,
            "bounds": (min(xs), min(ys), max(xs), max(ys))}
