"""Prompt pairs for routing, descriptive extraction, and CadQuery generation."""

import json

from gongtu_v2.contracts import ProblemViewLayout, RouteDecision


_JSON_ONLY = "Return exactly one strict JSON object. Use double quotes, with no Markdown or commentary."

_SOLID_RULES = """Use first-angle orthographic projection and a right-handed world frame in mm:
+X right, +Y back (into the front view), +Z up. In engineering (u, v), +u is right and +v is up:
front=(+x,+z), top=(+x,+y), left=(-y,+z). On the page top is below front and left is right of front.
Keep a horizontal-axis revolved part's centerline at y = 0 (for example a revolve about X)
when the drawing supports it. Set symmetry_axis_y0 true when this alignment applies, otherwise false.

The source must pass the CadQuery AST whitelist. Use import cadquery as cq and optionally
import math. Define a single parameterless def build_model() returning a CadQuery solid or
Workplane containing a solid. Use public CadQuery geometry operations and simple safe builtins
such as range, len, min, max, abs, and enumerate. No other imports, I/O, introspection, dynamic
execution, or attributes beginning with _ (including dunder attributes). Do not access .wrapped.
Keep source at most 32 KiB and within 2500 AST nodes.

Required JSON keys: cadquery_code (complete Python source as an escaped JSON string), source_mode
("dimensioned" if dimensions determine scale, otherwise "proportional"), assumptions (array of
strings documenting inferred proportions or features), symmetry_axis_y0 (boolean), and
feature_summary (string describing the modeled features)."""


def _layout_context(layout: ProblemViewLayout) -> str:
    regions = [
        region.model_dump(mode="json", exclude_none=True)
        for region in layout.view_regions
    ]
    return json.dumps({
        "width_px": layout.width,
        "height_px": layout.height,
        "coord_frame": layout.coord_frame,
        "projection_convention": layout.projection_convention,
        "view_regions": regions,
    }, ensure_ascii=False)


def build_router_prompts(layout: ProblemViewLayout) -> tuple[str, str]:
    system = f"""Classify an engineering drawing exercise and extract its requested subtasks.
{_JSON_ONLY}

Choose the route by the requested task, using the printed instructions and drawing:
- descriptive_geometry (Route 1): named point/line/plane constructions, change-of-planes
  (换面法), comprehensive method (综合法), named polyhedron projections or line/plane
  classification blanks (q01), and named cone surface points or polylines (q04).
- solid_orthographic (Route 2): complete orthographic views or missing lines of truncated,
  intersecting, or composite solids (q02, q03, q08, q09, q14–q18). A cone or polyhedron can
  also appear here when the task concerns the solid's views rather than named geometry.
- mechanical_part (Route 3): section or cutaway drawings (剖视/断面), standard fasteners,
  and dimensioned part drawings with GD&T or surface finish. A solid cut by a plane
  (截交) belongs to Route 2 when the task is orthographic completion.
- unsupported: evidence is insufficient or the task is outside these categories.

Treat the labeled boxes as detector evidence. For an unknown label, use the printed instructions,
projection alignment and first-angle arrangement to infer its role when supported. Only report
front, top, or left in view lists. Include a partially given completion view in given_views,
target_views, and partial_known_views. Leave unresolved views out.
Extract each requested geometry, text blank, visibility, steps, or prerequisite as a separate
subtask, preserving requested object labels, fill slots, methods and construction traces.
Use null for unspecified optional fields and lower confidence for uncertain classifications.

RouteDecision JSON schema:
{json.dumps(RouteDecision.model_json_schema(), ensure_ascii=False)}"""
    user = (
        "Read the original question and the numbered view-box thumbnail. "
        "Solid boxes mark detected ink and dashed boxes mark targets. "
        "The layout coordinates below are in original image pixels.\n"
        f"{_layout_context(layout)}"
    )
    return system, user


def build_descriptive_anchor_prompts(
    decision: RouteDecision, layout: ProblemViewLayout,
) -> tuple[str, str]:
    system = f"""Extract observations for a deterministic descriptive-geometry solver.
{_JSON_ONLY}

Required keys: operation_family, operation, anchors, constraints.
For point_line_plane, choose operation from these six kernel names:
line_through_point_transversal, plane_intersection, coplanar_completion,
equal_length_intersecting_lines, equilateral_in_plane, point_plane_distance.
Use operation_family polyhedron_projection for named polyhedron projections or classification
and cone_surface_projection for named points/polylines on a cone. For these families describe
the specific requested operation in operation.

anchors is an array. Each item has id (unique), label (printed point/feature name), view
(front/top/left), approx_px ([x, y] in original image pixels, origin at top left), kind
(vertex, endpoint, intersection, isolated_point, axis_point, or circle_center), object_id
(name of the owning object or null), hidden_bracket (true for a bracketed hidden label like
(b)), and radius_hint_px (positive estimate for a circular feature, or null). Preserve consistent
object identities across views and retain named vertices, cone apex/base and relevant generators.
Convert crop-relative positions to full image pixels. Omit points you cannot locate.

constraints is an array of objects with kind, object_ids, description, value, and unit.
Record explicit incidence, parallelism, perpendicularity, equality, visibility, construction
methods, or dimensions from the question. For 15mm use value 15 and unit "mm". Use null
when no value or unit is stated. Preserve requested trace and method information. Report only
observed geometry and explicit constraints. Do not infer physical scale from DPI."""
    return system, (
        f"Route decision and subtasks:\n{decision.model_dump_json()}\n"
        f"View layout in original pixels:\n{_layout_context(layout)}"
    )


def build_solid_draft_prompts(
    decision: RouteDecision, layout: ProblemViewLayout,
) -> tuple[str, str]:
    system = f"""Build an initial CadQuery model that explains the supplied engineering views.
{_JSON_ONLY}
{_SOLID_RULES}
Use the whole drawing, supplied known-view crops and their width/height proportions.
Fit the existing silhouettes, features, and visible/hidden edges across all known views.
For partial views explain the existing ink and infer missing edges from the other views.
Honor printed dimensions when available. Record proportional assumptions otherwise."""
    ratios = {
        region.id: region.box.w / region.box.h
        for region in layout.view_regions
        if region.box is not None and region.box.w > 0 and region.box.h > 0
    }
    return system, (
        f"Route decision and subtasks:\n{decision.model_dump_json()}\n"
        f"View layout in original pixels:\n{_layout_context(layout)}\n"
        f"Width/height ratios by detected ink box:\n{json.dumps(ratios)}"
    )


def build_solid_refinement_prompts(
    decision: RouteDecision, previous_code: str, error_or_report: str, round_index: int,
) -> tuple[str, str]:
    system = f"""Use Ortho2CAD inference-time self-refinement to revise a CadQuery model.
{_JSON_ONLY}
{_SOLID_RULES}
If the previous draft failed in the sandbox, fix that error before interpreting any overlay.
If the draft JSON was invalid, restore a valid payload and complete executable code.

Visual Comparison Guide
When provided, each aligned 3-panel comparison board reads left to right:
TARGET is the original drawing; GENERATED is the current 3D model's HLR (hidden-line removal)
projection, with hidden edges dashed; DIFF shows GREEN=matched, THICK MAGENTA=EXTRA unsupported
projected edges to remove or trim, and THICK BLUE=MISSED original edges to add or adjust.
In the separate full-sheet Diagnostic overlay, blue marks original ink and red marks the HLR
projection. Unsupported red edges are candidates for correction. For partially known views,
explain the printed edges and retain plausible geometry where the drawing leaves gaps.

1. Visual Audit
Compare TARGET against GENERATED across every known view. Use DIFF, the bidirectional Chamfer
metrics and quadrant mismatch diagnostics to locate extra protrusions, incorrect depths or heights,
missing cuts or holes, and mismatched hidden edges.
2. Discrepancy Diagnosis & Refinement Plan
Link each discrepancy to its likely geometric cause and specify the exact CadQuery feature,
dimension, cut, or placement to change. Return the concise plan in the optional JSON string
field "refinement_plan".
3. Surgical Code Revision
Patch the previous code to resolve every unsupported RED/MAGENTA edge and missed BLUE edge
while preserving matched GREEN features across views. Return the complete revised cadquery_code."""
    return system, (
        f"Refinement round {round_index}\n"
        f"Route decision and subtasks:\n{decision.model_dump_json()}\n"
        f"Chamfer or sandbox report:\n{error_or_report}\n"
        f"Previous CadQuery source:\n{previous_code}\n\n"
        "Audit the available views, diagnose each discrepancy, and apply the smallest needed CadQuery edits. "
        "Return the full revised cadquery_code and include a concise refinement_plan when available."
    )
