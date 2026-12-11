"""Prompt composition and retry feedback for descriptive extraction."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from gongtu_v2.contracts import ProblemViewLayout, RouteDecision, SolveStatus
from gongtu_v2.llm.prompts import build_descriptive_prompt_sections

if TYPE_CHECKING:
    from .pipeline import DescriptiveExtraction


def _extraction_prompts(
    decision: RouteDecision, layout: ProblemViewLayout, *, schema: dict,
) -> tuple[str, str]:
    intro, anchor_rules, user = build_descriptive_prompt_sections(decision, layout)
    system = f"""{intro}

Use the exact operation name in this JSON schema:
{json.dumps(schema)}

{anchor_rules}
Use a canonical label for each physical point across its views (e.g. A in front and top).
Use hidden_bracket for parentheses and omit projection primes from canonical labels.
constraints is an object with operation-specific fields. Reference observed anchor labels,
not estimated spatial coordinates. Use these fields where applicable:
- transversal: label A, B, C; axis is an optional pair of labels for a non-OX axis,
  and bounded_ab indicates whether the intersection must be on the segment.
- plane intersection: polygons is a pair of ordered lists of vertex labels. For accumulating
  planes, planes can list objects with view and two vertices along the edge-on projection,
  and bounded_polygon and bounded_face_index identify the finite face.
- coplanar completion: plane_points identifies the fully observed plane vertices, and contour
  gives the ordered boundary labels, including points with only one observed view. Put only
  vertices printed in at least two views in plane_points. Use unobserved_projections for
  missing vertex projections, including inside partially printed views.
- segment_length_transfer: when transferring the length of a given segment onto a ray,
  supply reference_segment (two endpoint labels), ray (origin and through-point labels in order),
  and target_label (the unprinted point to construct on the ray). Report only printed anchors.
- equal_length_intersecting_lines: for completing the legacy horizontal AB and profile CD,
  label each printed endpoint and list missing endpoint/view pairs in unobserved_projections.
- equilateral and point-plane distance: use method or methods with "comprehensive" and/or
  "change_of_planes" as requested. For an equilateral triangle in a given plane, list the
  three given plane_points, the two base endpoint labels, and the unprinted target_label.
  Use same_side_as for the given off-base point when the problem selects that side.
  If the equilateral triangle is constructed on a given edge in a stated vertical
  plane and the third vertex is the answer, use plane_type "vertical", base ["A","B"], and
  target_label "C". Use height_branch "above" or "below" only if specified.
  For distance, provide distance_mm only if given. Use null when finding the distance from a
  fully observed point. Provide ray_origin_label for the given point (e.g. K).
  A single observed view defines a projection ray. Provide ray_direction if explicitly known
  in first-angle world coordinates. If a printed scale bar has a legible millimeter label,
  report it as scale_evidence: {{"label_mm": value}}. Leave the field out if the label is missing.
  The local solver measures the tick spacing and computes mm_per_unit.
- polyhedron: faces is a list of ordered vertex-label lists. classify_planes and classify_lines
  are for classifications relative to the projection planes. Each object has id (requested
  fill slot) and vertices (ordered vertex labels). For blanks comparing a line to a named
  face (e.g. AB 与面 ABC), use classify_relations with vertices (the two line endpoints),
  face (the vertices naming the face), and fill_slot (the printed label without blank marks).
  Read these relation blanks from the original image in printed order, top to bottom and
  left to right within each row. The solver assigns relation_0, relation_1, etc. in that order.
  Copy an explicit relation ID into id when the problem supplies one.
- cone: cone has apex and base_center anchor labels (or axis as the two labels in order)
  and optionally radius or length in nominal drawing units. Prefer an observed base circle
  or one or more rim point labels (cone.rim) for radius.
  State axis_direction as +x, -x, +z, or -z, from apex to base. Use circle_center only for
  the observed circular/arc view and axis_point for the center of the base segment in a
  longitudinal view. Report rim or base-rim labels if printed. Use isolated_point for
  individually marked surface points. For each front polyline give object_id and ordered point
  labels and front_branch (+1 near, -1 far) or front_branches (one per segment if it changes).
Record only observed geometry and explicit constraints. Do not infer scale from scan DPI."""
    return system, (
        f"{user}\nReport approx_px in the original, unpadded image with a top-left origin. "
        "Use coordinates from the first image for approx_px."
    )


def _build_retry_feedback(
    reason: str, status: SolveStatus, extraction: DescriptiveExtraction | None, missing: list[str],
) -> str:
    feedback = [f"Retry once with corrected extraction. First attempt status: {status.value}. Reason: {reason}"]
    operation = extraction.operation if extraction else None
    message = reason.casefold()
    if missing:
        feedback.append("Missing required anchors: " + ", ".join(dict.fromkeys(missing))
                        + ". Locate and report the exact printed projection of each missing anchor in both required views.")
        if operation == "equilateral_in_plane":
            feedback.append("Check that plane_points and base refer to printed points and target_label names "
                            "the vertex to construct. For a stated vertical plane defined by the base, use plane_type vertical.")
    if operation == "coplanar_completion" or "outside plane_points" in message:
        feedback.append("Include all remaining contour and notch vertices printed in only one view. Add them "
                        "to contour and list their unprinted views in unobserved_projections.")
    if "at least three points" in message:
        feedback.append("Coplanar completion requires at least 3 non-collinear vertices observed in BOTH front and top "
                        "views in plane_points; verify all printed vertices in both views.")
    if status == SolveStatus.UNDERDETERMINED or "fully determined point" in message:
        label = extraction.constraints.get("ray_origin_label") if extraction else None
        point = f" {label!r}" if label else ""
        feedback.append(f"For a queried point{point}, verify whether it is printed in both front and top views "
                        "and provide an anchor for each printed projection.")
    if operation == "plane_intersection" or "plane specification" in message:
        feedback.append('Provide polygons (two vertex lists), or use planes entries with explicit "view" '
                        '("front", "top", or "left") and two observed vertices on the edge-on projection. '
                        "Include the observed bounded_polygon when clipping an intersection to a finite face.")
    if operation == "cone_surface_projection" or "cone" in message:
        feedback.append("Provide apex, base_center and observed rim endpoints. Verify that axis_direction "
                        "points from apex to base.")
    if status == SolveStatus.CALIBRATION_CONFLICT:
        feedback.append("Re-check approx_px and candidate_ids for the reported label and residual in the "
                        "conflicting views (front/top for x, front/left for z, top/left for depth).")
    return "\n" + "\n".join(feedback)
