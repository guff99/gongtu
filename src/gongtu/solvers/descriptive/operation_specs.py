"""Point labels shared by extraction validation and the construction kernels."""

from dataclasses import dataclass


def _label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} requires a point label")
    return value


def _labels(values, field, count):
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"{field} requires {count} distinct point labels")
    labels = tuple(_label(value, field) for value in values)
    if len(set(labels)) != count:
        raise ValueError(f"{field} requires {count} distinct point labels")
    return labels


def is_segment_length_transfer(operation, data):
    return operation in {"equal_length_lines", "segment_length_transfer"} or (
        operation == "equal_length_intersecting_lines" and ("ray" in data or "ray_through_label" in data)
    )


@dataclass(frozen=True)
class SegmentLengthTransfer:
    reference: tuple[str, str]
    ray: tuple[str, str]
    target: str

    @property
    def given(self):
        return set(self.reference + self.ray)

    @classmethod
    def parse(cls, data):
        ray = _labels(data.get("ray", (data.get("ray_origin_label"), data.get("ray_through_label"))), "ray", 2)
        target_segment = data.get("target_segment")
        segment = _labels(target_segment, "target_segment", 2) if target_segment is not None else None
        if segment and ray[0] not in segment:
            raise ValueError("target_segment must start at the ray origin")
        target = _label(data.get("target_label", next((name for name in segment or () if name != ray[0]), None)),
                        "target_label")
        if segment and target not in segment:
            raise ValueError("target_label must be the other endpoint of target_segment")
        reference = next((data[key] for key in ("reference_segment", "base_segment", "length_segment")
                          if key in data), None)
        if reference is None and "equal_length_segments" in data:
            segments = [_labels(values, "equal_length_segments", 2) for values in data["equal_length_segments"]]
            transferred = {ray[0], target}
            other = [pair for pair in segments if set(pair) != transferred]
            if len(segments) == 2 and len(other) == 1:
                reference, = other
        spec = cls(_labels(reference, "reference_segment", 2), ray, target)
        if target in spec.given:
            raise ValueError("The length-transfer target must differ from the given points")
        return spec


def has_equilateral_labels(data):
    return any(key in data for key in ("plane_points", "base", "target_label", "same_side_as", "side_reference"))


@dataclass(frozen=True)
class EquilateralLabels:
    plane: tuple[str, ...]
    base: tuple[str, str]
    target: str
    same_side_as: str | None

    @property
    def given(self):
        return set(self.plane + self.base) | ({self.same_side_as} if self.same_side_as else set())

    @classmethod
    def parse(cls, data):
        vertical = data.get("plane_type") == "vertical"
        plane = () if vertical else _labels(data.get("plane_points", ("A", "B", "C")), "plane_points", 3)
        default_base = ("A", "B") if vertical else ("A", "C") if "plane_points" not in data else plane[:2]
        base = _labels(data.get("base", default_base), "base", 2)
        target = _label(data.get("target_label", "C" if vertical else "D"), "target_label")
        side = data.get("same_side_as")
        if side is None and data.get("same_side_as_reference") is True:
            side = _label(data.get("side_reference"), "side_reference")
        if side is not None:
            side = _label(side, "same_side_as")
            if side in base or vertical:
                raise ValueError("A same-side reference needs an off-base point in the given plane")
        spec = cls(plane, base, target, side)
        if target in spec.given:
            raise ValueError("The equilateral target must differ from the given points")
        return spec
