"""Choose ink-supported observations and jointly project their pixel constraints."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, permutations
from math import atan2, dist, fsum, log
from statistics import median

import numpy as np

from gongtu_v2.contracts import MiterLine45

from .anchor_snap import (
    AlignmentReport, LinearAnchorConstraint, RawAnchor, SnappedAnchor, adjust_orthographic_anchors,
)
from .som_candidates import Candidate, CandidateGraph

_SIGMA = 6.
_TOPO_WEIGHT = 4.
_PRIOR_AXES = {"horizontal_line": 2, "frontal_line": 1, "profile_line": 0,
               "horizontal_plane": 2, "frontal_plane": 1, "profile_plane": 0}
_VIEWS = ("front", "top", "left")


@dataclass
class JointAdjustment:
    alignment: AlignmentReport
    chosen: dict[tuple[str, str], Candidate]
    warnings: list[str]
    depth_offset_px: float | None
    top_x_offset_px: float
    energy: float


def _view_wires(winner):
    """Select only unambiguous label references within a view."""
    groups = defaultdict(list)
    for anchor, candidate in winner:
        groups[anchor.view, anchor.label].append(candidate)
    return {key: group[0] for key, group in groups.items() if len(group) == 1 and group[0] is not None}


def _options(anchor, graph, fallback, *, image_shape, gate, expand_nearby=False):
    def option(candidate, cost):
        pixel = anchor.approx_px or candidate.point
        delta = dist(pixel, candidate.point)
        snapped = SnappedAnchor(
            id=anchor.id, label=anchor.label, view=anchor.view, raw_px=pixel,
            snapped_px=candidate.point, snap_delta_px=delta, status="snapped",
            feature_kind=candidate.kind, fitted_radius_px=candidate.radius,
            fitted_axes_px=candidate.axes,
            object_id=anchor.object_id, hidden_bracket=anchor.hidden_bracket,
        )
        return snapped, candidate, cost + (delta / max(24., 2. * gate)) ** 2

    choices, outliers = [], []
    max_drift = max(60., .12 * min(image_shape))
    isolated = anchor.kind == "isolated_point" and anchor.approx_px is not None
    if isolated:
        max_drift = min(max_drift, 12.)
    for rank, id_ in enumerate(anchor.candidate_ids):
        candidate = graph.get(anchor.view, id_)
        if candidate is None:
            continue
        probability = anchor.candidate_probs[rank] if anchor.candidate_probs else (.7, .2, .1)[rank]
        entry = option(candidate, -log(max(probability, .02)))
        (outliers if entry[0].snap_delta_px > max_drift else choices).append(entry)

    all_outliers = bool(outliers) and not choices
    hit = fallback.get(anchor.id)
    if isolated and (hit is None or hit.status == "unconfirmed" or hit.snap_delta_px > max_drift):
        hit = SnappedAnchor(id=anchor.id, label=anchor.label, view=anchor.view, raw_px=anchor.approx_px,
                            snapped_px=anchor.approx_px, snap_delta_px=0., status="snapped",
                            feature_kind="approx_fallback", object_id=anchor.object_id, hidden_bracket=anchor.hidden_bracket)
    if hit and hit.status == "snapped" and all(dist(hit.snapped_px, a.snapped_px) > 2 for a, _, _ in choices):
        choices.append((hit, None, 1.5))
    if anchor.approx_px is not None and (expand_nearby or all_outliers):
        limit = max(60., .10 * min(image_shape))
        nearby = sorted(
            ((dist(anchor.approx_px, p.point), i, p)
             for i, p in enumerate((*graph.candidates, *graph.overflow_candidates)) if p.view == anchor.view),
        )
        selected = {candidate.key for _, candidate, _ in choices if candidate is not None}
        alternatives = [p for delta, _, p in nearby if delta <= min(limit, max_drift) and p.key not in selected]
        choices.extend(option(p, 1.2) for p in alternatives[:3])
    if not choices:
        if outliers:
            return outliers
        if hit is not None:
            return [(hit, None, 0.)]
        raise ValueError(f"No valid {anchor.view} candidate or fallback for {anchor.id}")
    return choices


def _projection_residuals(groups, miter, top_x_offset_px):
    values, depths = [], []
    for views in groups.values():
        front, top, left = (views.get(view) for view in _VIEWS)
        if front is not None and top is not None:
            values.append(front[0] - (top[0] - top_x_offset_px))
        if front is not None and left is not None:
            values.append(front[1] - left[1])
        if top is not None and left is not None:
            if miter is None:
                depths.append(top[1] - left[0])
            else:
                values.append((top[1] - miter.y_ox) / miter.slope - (left[0] - miter.x_oz))
    values.extend(a - b for a, b in combinations(depths, 2))
    return values, depths


def _axis_observations(anchors, miter, top_offset, depth_offset):
    """Return pixel variables as common, consistently oriented X / depth / height coordinates."""
    components = defaultdict(lambda: defaultdict(list))
    slope = miter.slope if miter else 1.
    top_y = miter.y_ox if miter else depth_offset or 0.
    left_x = miter.x_oz if miter else 0.
    mappings = {
        "front": ((0, 0, slope, 0.), (2, 1, 1., 0.)),
        "top": ((0, 0, slope, top_offset * slope), (1, 1, 1., top_y)),
        "left": ((1, 0, slope, left_x * slope), (2, 1, 1., 0.)),
    }
    for index, anchor in enumerate(anchors):
        if anchor.status != "snapped":
            continue
        label = anchor.object_id, anchor.label
        for dim, axis, scale, origin in mappings[anchor.view]:
            components[label][dim].append((index, axis, scale, origin, anchor.snapped_px[axis] * scale - origin))
    return components


def _average(measurements):
    return float(np.mean([row[-1] for row in measurements]))


def _prior_constraints(components, priors, gate, *, fit_planes=False):
    by_label = defaultdict(list)
    for (_, label), axes in components.items():
        by_label[label].append(axes)
    rows, warnings, accepted_planes = [], [], []
    ideal_levels = {}
    energy = 0.
    # Determine constant-axis priors before estimating any unspecified plane.
    ordered = sorted(priors, key=lambda prior: {"vertical_plane": 1, "coplanar": 2}.get(prior["type"], 0))
    for prior in ordered:
        kind, labels = prior["type"], prior["labels"]
        if any(len(by_label[label]) != 1 for label in labels):
            continue
        axes = [by_label[label][0] for label in labels]
        dim = _PRIOR_AXES.get(kind)
        if dim is not None and all(dim in point for point in axes):
            measurements = [point[dim][0] for point in axes]
            values = np.array([_average(point[dim]) for point in axes])
            if np.ptp(values) <= gate:
                mean = float(values.mean())
                energy += float(np.sum((values - mean) ** 2)) / _SIGMA**2
                i, axis, scale, origin, _ = measurements[0]
                for j, axis2, scale2, origin2, _ in measurements[1:]:
                    rows.append(LinearAnchorConstraint(((i, axis, scale), (j, axis2, -scale2)), origin-origin2))
                ideal_levels.update({(label, dim): mean for label in labels})
                if kind.endswith("_plane"):
                    accepted_planes.append(set(labels))
                continue
        elif kind in {"coplanar", "vertical_plane"}:
            if kind == "coplanar" and (not fit_planes or len(labels) < 4
                                       or any(set(labels) <= plane for plane in accepted_planes)):
                continue
            dimensions = (0, 1) if kind == "vertical_plane" else (0, 1, 2)
            if len(axes) >= len(dimensions) and all(all(d in point for d in dimensions) for point in axes):
                coordinates = np.array([[ideal_levels.get((label, d), _average(point[d])) for d in dimensions]
                                        for label, point in zip(labels, axes)])
                center = coordinates.mean(axis=0)
                centered = coordinates-center
                _, singular, basis = np.linalg.svd(centered, full_matrices=False)
                normal = basis[-1]
                deviations = centered @ normal
                if singular[-2] > 1e-7 and np.max(abs(deviations)) <= gate:
                    energy += float(deviations @ deviations) / _SIGMA**2
                    if fit_planes:
                        for point in axes:
                            terms, rhs = [], float(normal @ center)
                            for coeff, dim in zip(normal, dimensions):
                                index, axis, scale, origin, _ = point[dim][0]
                                terms.append((index, axis, float(coeff * scale)))
                                rhs += float(coeff * origin)
                            rows.append(LinearAnchorConstraint(tuple(terms), rhs))
                        accepted_planes.append(set(labels))
                    continue
        if fit_planes:
            warnings.append(f"prior_skipped: {kind} ({', '.join(labels)})")
    return energy, rows, warnings


def _topology_energy(chosen, graph, edges, triples):
    penalty = 0
    for view in _VIEWS:
        for a, b in edges:
            pair = [chosen.get((view, name)) for name in (a, b)]
            if all(pair) and not (graph.edge(*pair) or graph.is_collinear(*pair)):
                penalty += 1
        for triple in triples:
            points = [chosen.get((view, name)) for name in triple]
            if all(points) and not graph.is_collinear(*points, ordered=True):
                penalty += 1
    return penalty * _TOPO_WEIGHT


def _translation(options, gate):
    """Infer an offset only from several independent, consistent front/top matches."""
    groups = defaultdict(dict)
    for row in options:
        anchor = row[0][0]
        groups[anchor.object_id, anchor.label][anchor.view] = row
    shifts = []
    for views in groups.values():
        if "front" in views and "top" in views:
            shifts.append([top[0].snapped_px[0] - front[0].snapped_px[0]
                           for front in views["front"] for top in views["top"]
                           if front[0].status == top[0].status == "snapped"])
    if len(shifts) < 3:
        return 0.
    best = (0, 0., 0.)
    spread = min(6., gate / 2)
    for shift in (delta for group in shifts for delta in group):
        support = [nearest for group in shifts if group
                   if abs((nearest := min(group, key=lambda value: abs(value-shift))) - shift) <= spread]
        score = len(support), -abs(shift), median(support) if support else 0.
        best = max(best, score)
    return float(best[2]) if best[0] >= 3 and abs(best[2]) > gate else 0.


def joint_adjust(
    anchors: Sequence[RawAnchor], graph: CandidateGraph, *, image_shape: tuple[int, int],
    miter: MiterLine45 | None = None, top_x_offset_px: float | None = None,
    fallback: Mapping[str, SnappedAnchor] | None = None, topology_edges=(), collinear_triples=(),
    geometry_priors=(), coplanar=(), beam_width: int = 32,
    max_conflict_px: float | None = None,
) -> JointAdjustment:
    """Optimize candidate choices, gate inconsistent calibration, and zero active constraints."""
    gate = max(10., .015 * min(image_shape))
    if beam_width < 1:
        raise ValueError("Beam width must be positive")
    if miter is not None and miter.slope <= 0:
        raise ValueError("Miter slope must be positive")
    if max_conflict_px is not None:
        gate = min(gate, max_conflict_px)
    ordered = sorted(anchors, key=lambda a: (a.object_id or "", a.label, _VIEWS.index(a.view), a.id))
    fallback = fallback or {}
    geometry_priors, coplanar = tuple(geometry_priors), tuple(coplanar)
    options = [_options(anchor, graph, fallback, image_shape=image_shape, gate=gate) for anchor in ordered]

    def adjust(rows):
        return _adjust(rows, graph, miter, top_x_offset_px, topology_edges, collinear_triples,
                       geometry_priors, coplanar, beam_width, gate, image_shape)

    joint = adjust(options)
    if joint.alignment.ok:
        return joint
    conflicts = {key for key, residual in joint.alignment.residuals_by_label.items() if residual > gate}
    for i, anchor in enumerate(ordered):
        key = anchor.label if anchor.object_id is None else f"{anchor.object_id}:{anchor.label}"
        if not conflicts or key in conflicts:
            options[i] = _options(anchor, graph, fallback, image_shape=image_shape, gate=gate, expand_nearby=True)
    retry = adjust(options)
    if retry.alignment.ok:
        retry.warnings.append("calibration_outlier_recovered")
        return retry
    return joint


def _adjust(options, graph, miter, top_x_offset_px, topology_edges, collinear_triples,
            geometry_priors, coplanar, beam_width, gate, image_shape):
    prior_gate = max(8., .012 * min(image_shape))
    offset = _translation(options, gate) if top_x_offset_px is None else top_x_offset_px
    priors = list(geometry_priors)
    beam = [(0., 0., [])]
    for choices in options:
        next_beam = []
        for _, unary, history in beam:
            for anchor, candidate, cost in choices:
                entries = [*history, (anchor, candidate)]
                snapped = [a for a, _ in entries]
                groups = defaultdict(dict)
                for a in snapped:
                    if a.status == "snapped":
                        groups[a.object_id, a.label][a.view] = a.snapped_px
                residuals, depths = _projection_residuals(groups, miter, offset)
                components = _axis_observations(snapped, miter, offset, median(depths) if depths else None)
                prior_energy, _, _ = _prior_constraints(components, priors, prior_gate)
                energy = (unary + cost + sum(r*r for r in residuals) / _SIGMA**2 + prior_energy
                          + _topology_energy(_view_wires(entries), graph, topology_edges, collinear_triples))
                next_beam.append((energy, unary + cost, entries))
        beam = sorted(next_beam, key=lambda row: row[0])[:beam_width]

    energy, _, winner = beam[0]
    snapped = [anchor for anchor, _ in winner]
    groups = defaultdict(dict)
    for anchor in snapped:
        if anchor.status == "snapped":
            groups[anchor.object_id, anchor.label][anchor.view] = anchor.snapped_px
    _, depths = _projection_residuals(groups, miter, offset)
    depth_gauge = median(depths) if depths else None
    components = _axis_observations(snapped, miter, offset, depth_gauge)
    priors.extend({"type": "coplanar", "labels": labels} for labels in coplanar)
    _, rows, warnings = _prior_constraints(components, priors, prior_gate, fit_planes=True)
    warnings.extend(f"approx_fallback_used: {anchor.id}" for anchor in snapped
                    if anchor.feature_kind == "approx_fallback")
    if rows and depth_gauge is not None:
        indices = defaultdict(dict)
        for index, anchor in enumerate(snapped):
            if anchor.status == "snapped":
                indices[anchor.object_id, anchor.label][anchor.view] = index
        first_pair = next(views for views in indices.values() if "top" in views and "left" in views)
        # Fix the free offset only when rows use the chosen depth gauge.
        rows.append(LinearAnchorConstraint(((first_pair["top"], 1, 1.), (first_pair["left"], 0, -1.)),
                                           depth_gauge))
    report = adjust_orthographic_anchors(
        snapped, max_conflict_px=gate, miter=miter, top_x_offset_px=offset,
        use_relative_depth=miter is None, linear_constraints=rows,
    )
    adjusted = defaultdict(dict)
    for anchor in report.adjusted_anchors:
        if anchor.status == "snapped":
            adjusted[anchor.object_id, anchor.label][anchor.view] = anchor.snapped_px
    _, final_depths = _projection_residuals(adjusted, miter, offset)
    depth_offset = median(final_depths) if final_depths else None
    return JointAdjustment(report, _view_wires(winner), warnings, depth_offset, offset, energy)


def _self_crosses(points):
    def side(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    edges = zip(points, points[1:] + points[:1])
    return any(side(a, b, c)*side(a, b, d) < -1e-8 and side(c, d, a)*side(c, d, b) < -1e-8
               for (a, b), (c, d) in combinations(edges, 2))


def reorder_polygon_by_ink(
    labels, chosen, graph: CandidateGraph, *,
    fallback_points: Mapping[tuple[str, str], tuple[float, float]] | None = None,
):
    """Prefer ink-supported orders and uncross the boundary when ink is incomplete."""
    labels = list(labels)
    if len(labels) > 1 and labels[0] == labels[-1]:
        labels.pop()
    if len(labels) < 4 or len(set(labels)) != len(labels):
        return labels
    available = [{label: chosen.get((view, label)) for label in labels} for view in _VIEWS]
    fallback_points = fallback_points or {}
    positions = [
        {label: mark.point if mark is not None else fallback_points.get((view, label))
         for label, mark in marks.items()}
        for view, marks in zip(_VIEWS, available)
    ]
    complete = [view for view in positions if all(p is not None for p in view.values())]

    def supported(a, b):
        return any(views[a] is not None and views[b] is not None and (
            graph.edge(views[a], views[b]) or graph.is_collinear(views[a], views[b]))
                   for views in available)

    def simple(order):
        return all(not _self_crosses([view[label] for label in order]) for view in complete)

    def edges(order):
        return zip(order, order[1:] + order[:1])

    input_is_simple = simple(labels)
    if input_is_simple and all(supported(a, b) for a, b in edges(labels)):
        return labels

    def search(path, remaining, budget):
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        if not remaining:
            return path if supported(path[-1], path[0]) and simple(path) else None
        for label in remaining:
            if supported(path[-1], label):
                found = search([*path, label], [value for value in remaining if value != label], budget)
                if found:
                    return found
        return None

    found = search(labels[:1], labels[1:], [4096])
    if found is not None or input_is_simple:
        return found if found is not None else labels
    if len(labels) <= 7:
        def score(order):
            return (sum(supported(a, b) for a, b in edges(order)),
                    -fsum(dist(view[a], view[b]) for a, b in edges(order)
                          for view in positions if view[a] is not None and view[b] is not None))

        orders = ([labels[0], *tail] for tail in permutations(labels[1:]))
        return max((order for order in orders if simple(order)), key=score, default=labels)

    view = complete[0]
    cx, cy = np.mean(list(view.values()), axis=0)
    order = sorted(labels, key=lambda label: atan2(view[label][1] - cy, view[label][0] - cx))
    start = order.index(labels[0])
    order = order[start:] + order[:start]
    return order if simple(order) else labels
