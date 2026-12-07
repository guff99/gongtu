"""Assemble a cone and its surface features from observed projections and ink."""

from collections import Counter
from collections.abc import Mapping
from math import dist, isfinite
from statistics import median
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from gongtu_v2.utils.coords import pixel_to_view, project_world_point, recover_world_point
from gongtu_v2.vision.anchor_snap import RawAnchor, snap_anchor

from .surfaces import cone_rim_labels, measured_cone_dimensions


class ConeSpec(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    axis: tuple[str, str] | None = None
    apex: str | None = None
    base_center: str | None = None
    rim: str | list[str] | None = None
    base_rim: list[str] = Field(default_factory=list)
    axis_direction: Literal["+x", "-x", "+z", "-z"] | None = None
    radius: float | None = Field(default=None, gt=0)
    length: float | None = Field(default=None, gt=0)


def _cone_spec(data):
    cone = dict(data.get("cone", {}))
    if cone.get("rim") is None:
        cone["rim"] = data.get("rim")
    return ConeSpec.model_validate(cone)


def _cone_polyline_specs(data):
    specs = []
    for key in ("polylines", "front_polylines", "polyline", "front_polyline"):
        value = data.get(key)
        values = [value] if isinstance(value, Mapping) else value or []
        for spec in values:
            if spec not in specs:
                specs.append(spec)
    return specs


def _continuous_ink(positions, mask):
    if mask is None:
        return False
    for start, end in zip(positions, positions[1:]):
        count = max(8, round(dist(start, end)))
        # Sample the middle of each segment, away from labels and junctions.
        samples = np.rint(np.linspace(start, end, count)[count // 10:count - count // 10]).astype(int)
        hits = [np.any(mask[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]) for x, y in samples]
        if np.mean(hits) < .94:
            return False
    return len(positions) > 1


def _cone_extent_from_ink(origin, radius, direction, frames, mask):
    """Find the base in the front view from its segment or the two generators."""
    if mask is None:
        return None
    axis = 0 if direction.endswith("x") else 2
    frame = frames["front"]
    x, y = frame.apply(origin[0], origin[2])
    sign = 1 if direction.startswith("+") else -1
    if axis == 0:
        source, station, center = mask, x, y
        radius_px, axis_scale = radius * abs(frame.scale_y), abs(frame.scale_x)
    else:
        source, station, center, sign = mask.T, y, x, -sign
        radius_px, axis_scale = radius * abs(frame.scale_x), abs(frame.scale_y)
    transverse = np.rint(center + np.linspace(-.8, .8, 31) * radius_px).astype(int)
    if transverse[0] < 0 or transverse[-1] >= source.shape[0]:
        return None
    travel = (np.arange(source.shape[1]) - station) * sign
    forward = travel >= max(6., radius_px * .2)
    segments = np.flatnonzero(forward & (np.mean(source[transverse] != 0, axis=0) >= .8))

    # A fold guide can erase the printed base segment. Both inclined edges
    # then still reach the known radius at the same axial station.
    margin = min(6, max(2, round(.03 * radius_px)))
    rims = np.rint([center - radius_px, center + radius_px]).astype(int)
    fits = []
    if rims[0] - margin >= 0 and rims[1] + margin < source.shape[0]:
        ends = [np.any(source[rim - margin:rim + margin + 1], axis=0) for rim in rims]
        fractions = np.linspace(.12, .9, 45)
        rows = np.rint(center + (rims[:, None] - center) * fractions).astype(int)
        offsets = np.arange(-4, 5)
        band = np.clip(rows[..., None] + offsets, 0, source.shape[0] - 1)
        for candidate in np.flatnonzero(forward & ends[0] & ends[1]):
            columns = np.rint(station + (candidate - station) * fractions).astype(int)
            if columns[0] < 0 or columns[0] >= source.shape[1]:
                continue
            hits = source[band, columns[None, :, None]] != 0
            samples = hits.sum(axis=2)
            support = (samples > 0).mean(axis=1)
            if min(support) >= .8:
                offsets_from_center = (hits * offsets).sum(axis=2) / np.maximum(samples, 1)
                error = np.mean(abs(offsets_from_center) + 4 * (samples == 0))
                fits.append((float(error), travel[candidate]))
    if fits:
        best = min(score for score, _ in fits)
        silhouette = median(distance for score, distance in fits if score == best)
        nearby = travel[segments][abs(travel[segments] - silhouette) <= 2 * margin]
        return float(median(nearby) if nearby.size else silhouette) / axis_scale
    if segments.size:
        runs = np.split(segments, np.flatnonzero(np.diff(segments) != 1) + 1)
        nearest = min(runs, key=lambda run: float(np.min(travel[run])))
        return float(np.median(travel[nearest])) / axis_scale
    return None


def _cone_base_aspect(data, anchors, mask, *, fold=None, candidates=()):
    """Only an identified end-on view of the cone supplies a circular invariant."""
    cone = _cone_spec(data)
    apex, base = cone.axis or (cone.apex, cone.base_center)
    observed = [a for a in anchors if a.status == "snapped"]
    direction = cone.axis_direction
    if direction is None:
        front = {a.label: a.snapped_px for a in observed if a.view == "front" and a.label in (apex, base)}
        if len(front) == 2:
            dx, dy = (abs(b - a) for a, b in zip(front[apex], front[base]))
            if max(dx, dy) > max(3., 3 * min(dx, dy)):
                direction = "+x" if dx > dy else "-z"
    axial_view = None if direction is None else "left" if direction.endswith("x") else "top"
    end_on = {axial_view} if axial_view else {"top", "left"}
    label = base or apex
    if label is None:
        return None

    def aspect(axes):
        if axes is not None:
            rx, ry = axes
            if min(axes) >= 12 and abs(rx - ry) > max(.65, .01 * ry):
                return rx / ry
        return None

    ratios = []
    end_observations = [a for a in observed if a.label == label and a.view in end_on]
    for anchor in end_observations:
        axes = anchor.fitted_axes_px
        if axes is None and anchor.fitted_radius_px is None:
            seed = RawAnchor(id=anchor.id, label=anchor.label, view=anchor.view,
                             kind="circle_center", approx_px=anchor.snapped_px)
            axes = snap_anchor(mask, seed, radius_px=5).fitted_axes_px
        if (kx := aspect(axes)) is not None:
            ratios.append(kx)
    if ratios and max(ratios) - min(ratios) <= .02:
        return median(ratios)
    if fold is None or axial_view is None or end_observations:
        return None

    # An unlabeled ring is usable if the named axis fixes its center in both
    # directions through observed views and the printed fold axes.
    side_view = "top" if axial_view == "left" else "left"
    supports = [(front.snapped_px, side.snapped_px)
                for front in observed for side in observed
                if front.view == "front" and side.view == side_view
                and front.label == side.label and front.label in (apex, base)]
    if not supports:
        return None
    matches = []
    for candidate in candidates:
        if candidate.view != axial_view or (kx := aspect(candidate.axes)) is None:
            continue
        if axial_view == "left":
            expected = [(fold.x_oz + (side[1] - fold.y_ox) * kx, front[1]) for front, side in supports]
        else:
            expected = [(front[0], fold.y_ox + (side[0] - fold.x_oz) / kx) for front, side in supports]
        if all(dist(candidate.point, center) <= 5. for center in expected):
            matches.append(kx)
    if len(matches) == 1:
        return matches[0]
    return None


def _world_circle_radius(anchor, frame):
    if anchor.fitted_axes_px is not None:
        rx, ry = anchor.fitted_axes_px
        return (rx / abs(frame.scale_x) + ry / abs(frame.scale_y)) / 2
    return anchor.fitted_radius_px / abs(frame.scale_y)


def _cone_circle_radius(view, center, base_views, observations, mask, frame, tolerance):
    """Look for an end-on circle centered on the observed cone axis."""
    center_px = base_views[view][0].snapped_px if view in base_views else frame.apply(*center)
    limit = min(12., tolerance)
    nearby = [(dist(anchor.snapped_px, center_px), key, anchor) for key, anchor in observations
              if anchor.fitted_radius_px is not None and dist(anchor.snapped_px, center_px) <= limit]
    if nearby:
        _, key, anchor = min(nearby, key=lambda item: (item[0], -item[2].fitted_radius_px))
        return _world_circle_radius(anchor, frame), key
    if mask is not None:
        seed = RawAnchor(id="base_circle", label="base_circle", view=view, kind="circle_center", approx_px=center_px)
        hit = snap_anchor(mask, seed, radius_px=max(1, round(limit)))
        if hit.fitted_radius_px is None:
            # A rim observation can bound the radius search for an incomplete arc.
            hints = sorted({round(dist(center_px, anchor.snapped_px)) for _, anchor in observations
                            if not anchor.hidden_bracket and dist(center_px, anchor.snapped_px) > limit})
            for hint in reversed(hints):
                hit = snap_anchor(mask, seed.model_copy(update={"radius_hint_px": hint}),
                                  radius_px=max(1, round(limit)))
                if hit.fitted_radius_px is not None:
                    break
        if hit.fitted_radius_px is not None:
            return _world_circle_radius(hit, frame), None
    return None, None


def _cone_profile_rims(groups, references, origin, axis, base, tolerance, point_labels):
    """Find opposite, equally spaced rim projections at the observed base station."""
    if axis not in base:
        return None, ()
    radii, used = [], set()
    for view, dims in (("front", (0, 2)), ("top", (0, 1)), ("left", (1, 2))):
        if axis not in dims:
            continue
        idx = dims.index(axis)
        center = project_world_point(origin, view)[1 - idx]
        rim = []
        for key, views in groups.items():
            if key in references or point_labels.intersection(key) or view not in views:
                continue
            _, uv = views[view]
            if abs(uv[idx] - base[axis]) <= min(4., tolerance):
                rim.append((uv[1 - idx] - center, key))
        if len(rim) < 2:
            continue
        lo, lo_key = min(rim, key=lambda item: item[0])
        hi, hi_key = max(rim, key=lambda item: item[0])
        if lo < -2 and hi > 2 and abs(hi + lo) <= min(4., tolerance):
            radii.append((hi - lo) / 2)
            used.update((lo_key, hi_key))
    return (median(radii) if radii else None), used


def _cone_radius_from_base_segment(origin, axis, base, frame, mask):
    """Measure a centered base stroke supported by both sides of the silhouette."""
    if mask is None or axis not in base:
        return None
    center = list(origin)
    center[axis] = base[axis]
    apex_px = frame.apply(origin[0], origin[2])
    x, y = frame.apply(center[0], center[2])
    source, station, transverse, scale = (
        (mask, x, y, abs(frame.scale_y)) if axis == 0 else (mask.T, y, x, abs(frame.scale_x))
    )
    measured = []
    for col in range(max(0, round(station) - 2), min(source.shape[1], round(station) + 3)):
        ink = np.flatnonzero(source[:, col])
        for run in np.split(ink, np.flatnonzero(np.diff(ink) != 1) + 1):
            if not run.size:
                continue
            lo, hi = int(run[0]), int(run[-1])
            span = (hi - lo) / 2
            if span < 4 or abs((hi + lo) / 2 - transverse) > min(4., .15 * span):
                continue
            endpoints = ((col, lo), (col, hi)) if axis == 0 else ((lo, col), (hi, col))
            if all(_continuous_ink((apex_px, point), mask) for point in endpoints):
                measured.append((span, abs(col - station)))
    if measured:
        span, _ = min(measured, key=lambda item: (item[1], -item[0]))
        return span / scale
    return None


def _cone_payload(data, groups, tolerance, mask, frames, decision, layout, unobserved_projections):
    cone = _cone_spec(data)
    references = set()

    def feature(ref, *, optional=False):
        matches = [key for key in groups if ref == key[1]]
        if optional and not matches:
            return {}
        if len(matches) != 1:
            raise ValueError(f"Expected one cone feature labeled {ref!r}")
        key, = matches
        references.add(key)
        return groups[key]

    def axes(views):
        if len(views) > 1:
            point = recover_world_point({view: uv for view, (_, uv) in views.items()})
            return dict(enumerate(point))
        coordinates = {}
        for view, (_, (u, v)) in views.items():
            coordinates.update({"front": {0: u, 2: v}, "top": {0: u, 1: v},
                                "left": {1: -u, 2: v}}[view])
        return coordinates

    apex_label, base_label = cone.axis or (cone.apex, cone.base_center)
    if apex_label is None:
        raise ValueError("Cone requires an observed apex or an apex-to-base axis")
    apex_views = feature(apex_label)
    apex = axes(apex_views)
    base_views = feature(base_label) if base_label is not None else {}
    base = axes(base_views)
    rim_labels = cone_rim_labels(cone.model_dump())
    rim_positions = [axes(views) for label in rim_labels if (views := feature(
        label, optional=not isinstance(cone.rim, str) or label != cone.rim))]
    end_on_circles = {view for view, (anchor, _) in base_views.items() if anchor.fitted_radius_px is not None}
    direction = cone.axis_direction
    if direction is None:
        changes = {dim: base[dim] - apex[dim] for dim in (0, 2) if dim in apex and dim in base}
        if not any(abs(value) > tolerance for value in changes.values()) and rim_positions:
            changes = {dim: median(rim[dim] for rim in rim_positions if dim in rim) - apex[dim]
                       for dim in (0, 2) if dim in apex and any(dim in rim for rim in rim_positions)}
        dim = max(changes, key=lambda dim: abs(changes[dim]), default=0)
        if abs(changes.get(dim, 0.)) > tolerance:
            direction = ("+" if changes[dim] > 0 else "-") + "xyz"[dim]
        elif "top" in end_on_circles:
            direction = "-z"
        else:
            direction = "+x"
    axis = 0 if direction.endswith("x") else 2
    missing = ["xyz"[dim] for dim in range(3) if dim not in apex and (dim == axis or dim not in base)]
    if missing:
        raise ValueError(f"Cone apex is missing observed coordinates: {', '.join(missing)}")
    origin = tuple(apex[dim] if dim in apex else base[dim] for dim in range(3))
    if cone.axis_direction is not None:
        station = base.get(axis)
        if station is None:
            rim_stations = [rim[axis] for rim in rim_positions if axis in rim]
            station = median(rim_stations) if rim_stations else origin[axis]
        delta = station - origin[axis]
        sign = 1 if direction.startswith("+") else -1
        if abs(delta) > tolerance and sign * delta < 0:
            direction = ("+" if delta > 0 else "-") + "xyz"[axis]
    point_labels = {slot.object_id for slot in decision.subtask_specs if slot.object_id is not None}
    measured_radius, measured_length = measured_cone_dimensions(origin, direction, base, rim_positions)
    radius = cone.radius if cone.radius is not None else data.get("radius")
    if radius is None and measured_radius is not None:
        radius = measured_radius
    if radius is None:
        axial_view = "left" if axis == 0 else "top"
        observations = [(key, views[axial_view][0]) for key, views in groups.items()
                        if axial_view in views and views is not apex_views]
        radius, center_key = _cone_circle_radius(
            axial_view, project_world_point(origin, axial_view), base_views, observations,
            mask, frames[axial_view], tolerance,
        )
        if center_key is not None:
            references.add(center_key)
    if radius is None:
        radius, used = _cone_profile_rims(groups, references, origin, axis, base, tolerance, point_labels)
        references.update(used)
    if radius is None:
        radius = _cone_radius_from_base_segment(origin, axis, base, frames["front"], mask)
    if radius is None:
        raise ValueError("Cone requires an observed radius, rim point, or fitted base circle")
    length = cone.length if cone.length is not None else data.get("length")
    if length is None:
        length = measured_length or _cone_extent_from_ink(origin, float(radius), direction, frames, mask)
    if length is None:
        raise ValueError("Cone length needs an observed base station, rim or printed base segment")
    length, radius = float(length), float(radius)
    if not all(isfinite(value) and value > 0 for value in (length, radius)):
        raise ValueError("Cone length and radius must be finite and positive")

    sign = 1 if direction.startswith("+") else -1
    axis_objects = {obj for obj, _ in references if obj is not None}

    def profile_boundary(position, view):
        dims = {"front": (0, 2), "top": (0, 1), "left": (1, 2)}[view]
        if axis not in dims:
            center = project_world_point(origin, view)
            radial = dist(center, position)
            return (tuple(c + (p - c) * radius / radial for c, p in zip(center, position))
                    if radial > radius else position)
        idx = dims.index(axis)
        offset = origin[dims[1-idx]] * (-1 if view == "left" and idx == 1 else 1)
        travel = (position[idx] - origin[axis])*sign
        station = min(max(travel, 0.), length)
        span = radius * station / length
        bounded = list(position)
        bounded[idx] = origin[axis] + sign*station
        bounded[1-idx] = min(max(position[1-idx], offset-span), offset+span)
        return tuple(bounded)

    def inside_profile(position, view):
        boundary = profile_boundary(position, view)
        return boundary if dist(boundary, position) <= min(4., tolerance) else position

    specs = _cone_polyline_specs(data)
    front_paths = {
        (spec.get("object_id") or spec.get("name") or "", tuple(spec["points"]))
        for spec in specs if spec.get("view", "front") == "front"
    }
    polylines = []
    vertex_views = {}
    for projection in unobserved_projections:
        vertex_views.setdefault(projection.label, []).append(projection.view)
    for spec in specs:
        name = spec.get("object_id") or spec.get("name") or ""
        view = spec.get("view", "front")
        path = tuple(spec["points"])
        # The kernel lifts the front observation. A copy of that labeled path
        # in another view refers to the same curve and needs no second lift.
        if view in ("top", "left") and ((name, path) in front_paths or (name, path[::-1]) in front_paths):
            continue
        keys = []
        for label in path:
            key = (name, label)
            if view not in groups.get(key, {}):
                matches = [item for item, views in groups.items() if item[1] == label and view in views]
                if len(matches) != 1:
                    raise ValueError(f"Missing cone polyline anchor {label!r} in {view}")
                key, = matches
            keys.append(key)
        observations = [groups[key][view] for key in keys]
        references.update(keys)
        item = {"name": name or "-".join(path), "view": view,
                "points": [inside_profile(uv, view) for _, uv in observations]}
        if any(label in vertex_views for label in path):
            item["labeled_vertices"] = {index: (label, vertex_views[label]) for index, label in enumerate(path)
                                        if label in vertex_views}
        if "front_branches" not in spec and "front_branch" not in spec and isinstance(spec.get("branches"), list):
            branches = [int(branch["front_branch"]) for branch in spec["branches"]
                        if isinstance(branch, Mapping) and "front_branch" in branch]
            if branches and len(branches) == len(path) - 1:
                spec = ({**spec, "front_branch": branches[0]} if len(set(branches)) == 1
                        else {**spec, "front_branches": branches})
        if "front_branches" in spec or "front_branch" in spec:
            key = "front_branches" if "front_branches" in spec else "front_branch"
            item[key] = spec[key]
            if key == "front_branches":
                # At switches the shared observation must lie on the silhouette.
                idx = 0 if axis == 0 else 1
                other = 1-idx
                cross_axis = origin[2 if axis == 0 else 0]
                for i, (a, b) in enumerate(zip(item[key], item[key][1:]), 1):
                    if a == b:
                        continue
                    vertex = list(item["points"][i])
                    station = sign * (vertex[idx]-origin[axis])
                    span = radius * station / length
                    bound = cross_axis + (span if vertex[other] >= cross_axis else -span)
                    if abs(bound-vertex[other]) <= min(tolerance, 8.):
                        vertex[other] = bound
                        item["points"][i] = tuple(vertex)
        elif all(anchor.hidden_bracket for anchor, _ in observations):
            item["front_branch"] = -1
        elif not any(anchor.hidden_bracket for anchor, _ in observations) and _continuous_ink(
            [anchor.snapped_px for anchor, _ in observations], mask,
        ):
            item["front_branch"] = 1
        polylines.append(item)

    surface_points = {key: views for key, views in groups.items()
                      if key not in references and (key[0] not in axis_objects or key[1] in point_labels)}
    point_ids = Counter(object_id for object_id, _ in surface_points)
    points, resnapped = [], []
    for (object_id, label), views in surface_points.items():
        view = next(view for view in ("front", "top", "left") if view in views)
        anchor, position = views[view]
        if (mask is not None and anchor.feature_kind in {"circle", "arc", "circle_center"}
                and dist(position, profile_boundary(position, view)) > min(4., tolerance)):
            point = RawAnchor(id=anchor.id, label=label, view=view, approx_px=anchor.raw_px,
                              kind="isolated_point", hidden_bracket=anchor.hidden_bracket)
            hit = snap_anchor(mask, point, radius_px=max(1, round(tolerance)))
            observed = pixel_to_view(hit.snapped_px, frames[view])
            if hit.status == "snapped" and dist(observed, profile_boundary(observed, view)) <= 1e-7:
                resnapped.append({"id": anchor.id, "from_px": anchor.snapped_px, "to_px": hit.snapped_px})
                position = observed
        use_label = object_id in axis_objects or point_ids[object_id] > 1
        name = label if use_label else object_id or label
        points.append({"name": name, "view": view, "position": inside_profile(position, view),
                       "visible": not anchor.hidden_bracket})
    outline_views = []
    if layout is not None:
        observed_views = {view for views in groups.values() for view in views}
        for view in decision.target_views:
            regions = [region for region in layout.view_regions if region.view == view]
            # Blank target panels can be absent from the recognizer's region list.
            if (all(region.ink_status == "absent" for region in regions)
                    if regions else view not in decision.given_views and view not in observed_views):
                outline_views.append(view)
    return {**data, "origin": origin, "length": length, "radius": radius, "axis_direction": direction,
            "points": points, "polylines": polylines, "cone_point_resnaps": resnapped,
            "outline_views": outline_views}
