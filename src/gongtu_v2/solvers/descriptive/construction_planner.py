"""Evidence-backed drawing steps, independent of the geometry backend."""
from __future__ import annotations

import math

from .construction_methods import build_method_steps
from .legacy_contracts import finite_point

METHOD_OPERATIONS = {
    "equilateral_in_plane",
    "point_plane_distance",
    "equal_length_intersecting_lines",
    "plane_intersection",
    "line_through_point_transversal",
    "coplanar_completion",
}
USABLE_GEOMETRY = {"solved", "ambiguous", "candidate_consistent", "partial"}
VIEWS = {"front", "top", "left", "paper", "auxiliary"}
LINE_TYPES = {"thin_solid", "dashed", "center"}
ROLES = {"construction", "axis", "known", "label", "trace"}


def _validate_entities(entities, seen):
    for entity in entities:
        key = entity["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"Duplicate or empty construction entity ID {key}")
        seen.add(key)
        if entity["view"] not in VIEWS or entity["line_type"] not in LINE_TYPES or entity["role"] not in ROLES:
            raise ValueError(f"Unsupported construction view, style or layer for {key}")
        kind, geometry = entity["kind"], entity["coordinates"]
        if kind == "point":
            finite_point(geometry, 2)
        elif kind in {"line", "polyline"}:
            if len(geometry) < 2 or (kind == "line" and len(geometry) != 2):
                raise ValueError(f"Wrong number of vertices in {key}")
            for point in geometry:
                finite_point(point, 2)
            if not any(math.dist(geometry[0], point) > 1e-10 for point in geometry[1:]):
                raise ValueError(f"Degenerate construction entity {key}")
        elif kind == "arc":
            finite_point(geometry["center"], 2)
            radius = float(geometry["radius"])
            sweep = float(geometry["end_angle"]) - float(geometry["start_angle"])
            if (entity.get("angle_unit", "degree") not in {"degree", "degrees"}
                    or not math.isfinite(radius) or radius <= 0 or not 0 < abs(sweep) <= 360):
                raise ValueError(f"Invalid degree arc {key}")
        else:
            raise ValueError(f"Unsupported geometry in {key}")


def validate_steps(steps):
    """Check provenance and ordering; independently scored geometry is separate."""
    ids, entities = set(), set()
    checks_total, failed = 0, []
    if not steps:
        raise ValueError("No construction steps")
    for number, step in enumerate(steps, 1):
        ident = step["id"]
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ValueError(f"Duplicate or empty step ID {ident}")
        if not step["operation"] or not isinstance(step["depends_on"], list) or set(step["depends_on"]) - ids:
            raise ValueError(f"Unknown or forward dependency in {ident}")
        ids.add(ident)
        if not step["inputs"] or any(not ref.get("id") or not ref.get("evidence_ref") for ref in step["inputs"]):
            raise ValueError(f"Missing evidence reference in {ident}")
        if not step["entities"] or not step["checks"]:
            raise ValueError(f"Step {ident} requires geometry and numeric checks")
        _validate_entities(step["entities"], entities)
        for check in step["checks"]:
            error, tol = float(check["residual"]), float(check["tolerance"])
            if not check["constraint"] or not check["unit"] or not (0 <= error < math.inf and 0 <= tol < math.inf):
                raise ValueError(f"Invalid residual or tolerance in {ident}")
            checks_total += 1
            if error > tol:
                failed.append({"step_id": ident, **check})
        step["number"] = number
    return {"checks": checks_total, "failed_checks": failed, "entities": len(entities)}


def _can_plan_symbolic(operation, payload, geometry):
    return (operation == "point_plane_distance"
            and geometry.get("status") == "blocked_scale"
            and isinstance(geometry.get("symbolic"), dict)
            and isinstance(payload, dict)
            and bool(payload.get("points"))
            and "ray_origin" in payload)


def plan_construction(operation, payload, outcome, render_frames, provenance):
    """Build method-specific plans without rewriting the existing answer."""
    plans = []
    methods = outcome.get("methods") or {payload.get("method", "default"): outcome}
    for method, geometry in methods.items():
        plan = {"operation": operation, "method": method, "render_frames": render_frames,
                "geometry_status": geometry.get("status"), "steps": [], "status": "not_implemented",
                "source": {k: provenance[k] for k in ("problem_path", "sha256", "verification") if k in provenance},
                "independent_process_review": "pending"}
        symbolic_eligible = _can_plan_symbolic(operation, payload, geometry)
        if (geometry.get("status") not in USABLE_GEOMETRY or not geometry.get("candidates")) and not symbolic_eligible:
            plan.update(status="blocked_geometry", reason=geometry.get("reason", "No geometry candidate"))
        elif not plan["source"].get("sha256"):
            plan.update(status="missing_evidence", reason="Original problem image hash is required")
        else:
            try:
                steps = build_method_steps(operation, payload | {"method": method}, geometry, render_frames, provenance)
                if steps is not None:
                    diagnostics = validate_steps(steps)
                    if diagnostics["failed_checks"]:
                        status = "constraint_check_failed"
                    elif symbolic_eligible:
                        status = "symbolic"
                    else:
                        status = "constructed"
                    plan.update(steps=steps, validation=diagnostics, status=status)
                    if symbolic_eligible:
                        plan.update(symbolic=geometry["symbolic"], reason=geometry.get("reason", ""))
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                plan.update(status="invalid_construction", reason=str(exc))
        plans.append(plan)
    return plans
