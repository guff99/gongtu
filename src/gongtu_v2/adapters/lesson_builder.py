"""Build and export viewer version 1 lessons from v2 solver results."""

import base64
from collections import defaultdict
from collections.abc import Sequence
from copy import deepcopy
import hashlib
from importlib.resources import files
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from gongtu_v2.contracts import OrthoViewName, SolveResult, SolveStatus
from gongtu_v2.viewer import four_view_sheet, interactive_lesson, mesh_export

_ORTHO_VIEWS = ("front", "top", "left")
_LABELS = {"front": "主视图", "top": "俯视图", "left": "左视图", "iso": "轴测图", "guide": "辅助投影"}
_UNVERIFIED_STATUSES = {
    SolveStatus.PARTIAL,
    SolveStatus.VERIFICATION_FAILED,
    SolveStatus.CALIBRATION_CONFLICT,
    SolveStatus.BLOCKED_SCALE,
}
_VERIFIED_STATUSES = {SolveStatus.SOLVED, SolveStatus.CANDIDATE_CONSISTENT}


def _verification_subtitle_and_note(result: SolveResult, subtitle: str) -> tuple[str, str]:
    """Attach an explicit verification status banner to subtitle and detail note."""
    status = result.status
    parts: list[str] = []
    if status == SolveStatus.EXPORT_FAILED:
        prefix = f"⚠️ 导出失败（状态: {status.value}）"
        banner = f"{prefix}｜{result.reason}" if result.reason else prefix
        final_subtitle = f"{banner}\n{subtitle}" if subtitle else banner
        parts.append(f"导出结论：失败（status={status.value}）。")
    elif status in _UNVERIFIED_STATUSES:
        prefix = f"⚠️ 几何核验未通过（状态: {status.value}）— 结果仅供参考，请核对诊断叠图"
        banner = f"{prefix}｜{result.reason}" if result.reason else prefix
        final_subtitle = f"{banner}\n{subtitle}" if subtitle else banner
        parts.append(f"核验结论：未通过（status={status.value}）。")
    elif status in _VERIFIED_STATUSES:
        prefix = "✅ 已通过几何核验"
        final_subtitle = f"{prefix}｜{subtitle}" if subtitle else prefix
        parts.append(f"核验结论：通过（status={status.value}）。")
    elif status == SolveStatus.AMBIGUOUS:
        prefix = "ℹ️ 多解分支（存在多个满足约束的有效解）"
        final_subtitle = f"{prefix}｜{subtitle}" if subtitle else prefix
        parts.append(f"核验结论：多解（status={status.value}）。")
    else:
        final_subtitle = subtitle

    if result.reason:
        parts.append(f"摘要：{result.reason}")
    chamfer = result.validation.get("chamfer")
    if isinstance(chamfer, dict):
        per_view = chamfer.get("per_view") or {}
        for view_name, metrics in per_view.items():
            if not isinstance(metrics, dict):
                continue
            verdict = "通过" if metrics.get("passed") else "未通过"
            parts.append(
                f"视图 {view_name}（{verdict}）：召回 {metrics.get('recall_coverage', 0.0):.1%}，"
                f"精确 {metrics.get('precision_coverage', 0.0):.1%}，"
                f"P90 {metrics.get('recall_p90_px', 0.0):.1f}/{metrics.get('precision_p90_px', 0.0):.1f}px"
                f"（容差 {metrics.get('tau_px', 0.0):.1f}px）"
            )
    return final_subtitle, "\n".join(parts)


def export_lesson_html(lesson: dict, out_path: Path, *, mode: str = "full") -> Path:
    """Write a filtered lesson and its optional WebGL viewer into one file."""
    interactive_lesson.validate_lesson(lesson)
    if not isinstance(mode, str) or mode not in interactive_lesson.DISCLOSURES:
        raise ValueError("mode must be full, construction, answer, or exercise")
    payload = interactive_lesson._prepare_lesson(lesson, mode)
    assets = files("gongtu_v2.viewer").joinpath("assets")
    template = assets.joinpath("interactive-lesson.html").read_text(encoding="utf-8")
    viewer = (assets.joinpath("cad-viewer.js").read_text(encoding="utf-8")
              if "model3d" in payload else "")
    insertions = {"__LESSON_JSON__": interactive_lesson._safe_json(payload), "__CAD_VIEWER_JS__": viewer}
    if any(template.count(marker) != 1 for marker in insertions):
        raise RuntimeError("interactive lesson template requires exactly one marker for each asset")
    # Replace in one pass so marker text inside lesson content stays literal.
    html = re.sub("|".join(insertions), lambda match: insertions[match[0]], template)

    target = Path(out_path)
    if not target.name:
        raise ValueError("out_path must name an HTML file")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                prefix=".interactive-", suffix=".html", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(html)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def _bounds(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _view_bounds(points, *, minimum=1):
    x0, y0, x1, y1 = _bounds(points)
    width, height = max(x1 - x0, minimum), max(y1 - y0, minimum)
    return [(x0 + x1 - width) / 2, (y0 + y1 - height) / 2, width, height]


def _projection_elements(projection, *, prefer_curves=False):
    line_roles = defaultdict(set)
    if prefer_curves:
        for line in projection.lines:
            if line.source_id:
                line_roles[line.source_id].add(line.role)
    replaced = {curve.source_id for curve in projection.curves
                if curve.source_id in line_roles and len(curve.vertices) >= 2
                and line_roles[curve.source_id] == {curve.role}}
    for line in projection.lines:
        if line.source_id in replaced:
            continue
        yield {"type": "polyline", "points": [line.start, line.end], "role": line.role,
               "line_type": {"solid": "visible", "dashed": "hidden", "center": "center"}[line.kind]}
    for curve in projection.curves:
        if curve.source_id in line_roles and curve.source_id not in replaced:
            continue
        if curve.vertices:
            yield {"type": "polyline", "points": curve.vertices, "role": curve.role,
                   "line_type": "hidden" if curve.visibility == "hidden" else "visible"}
    for point in projection.points:
        yield {"type": "point", "at": (point.x, point.y), "role": point.role, "label": point.label,
               "visibility": point.visibility}


def _step(stage, title, disclosure, description=""):
    return {"id": f"step-{stage}", "stage": stage, "title": title,
            "description": description, "disclosure": disclosure}


def _lesson(title, subtitle, scene, views, steps, *, note=""):
    steps_by_stage = {step["stage"]: step for step in steps}
    actions = []
    for element in sorted(scene["elements"], key=lambda item: item["stage"]):
        stage = element["stage"]
        if not stage:
            continue
        step = steps_by_stage[stage]
        draw = element["type"] in ("polyline", "circle")
        actions.append({
            "id": f"action-{element['id']}", "stage": stage, "kind": "draw" if draw else "mark",
            "targets": [element["id"]], "sources": [],
            "title": step["title"], "description": step["description"],
            "duration_ms": 420 if draw else 160, "hold_ms": 80, "disclosure": step["disclosure"],
        })
    lesson = {"version": 1, "title": title, "subtitle": subtitle, "scene": scene, "views": views,
              "steps": steps, "timeline": {"version": 1, "actions": actions}, "initial_stage": 0}
    if note:
        lesson["note"] = note
    return lesson


def _attach_precomputed_step(model, step_path, validation_path):
    path = Path(step_path)
    report_path = Path(validation_path) if validation_path else path.with_suffix(path.suffix + ".validation.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if report.get("status") != "passed" or report.get("sha256") != digest:
        raise ValueError("STEP attachment requires a passing validation report for these exact bytes")
    model["step_attachment"] = {
        "filename": path.name, "base64": base64.b64encode(data).decode("ascii"),
        "sha256": digest, "byte_count": len(data), "source_mode": report["source_mode"],
        "assumptions": report.get("assumptions", []), "verification_status": "passed",
    }


def build_solid_lesson(
    result: SolveResult, candidate_index: int = 0, *, title: str = "立体三视图解题演示",
    subtitle: str = "", given_views: Sequence[OrthoViewName] | None = None,
    step_path: Path | None = None, step_validation_path: Path | None = None,
    mesh: dict | None = None, include_traces: bool = True,
) -> dict:
    """Lay out the candidate's four projections and optionally attach its solid."""
    candidate = result.candidates[candidate_index]
    projections, roles, centers = {}, {}, {}
    if given_views is None:
        given_views = result.route_decision.given_views if result.route_decision else ("front", "top")
    partial = set(result.route_decision.partial_known_views) if result.route_decision else set()
    for view in four_view_sheet.VIEWS:
        if view not in candidate.projections:
            raise ValueError(f"solid lesson requires the {view!r} projection")
        groups = {"visible": [], "hidden": [], "center": []}
        for element in _projection_elements(candidate.projections[view], prefer_curves=True):
            vertices = element.get("points", [])
            if len(vertices) >= 2 and any(point != vertices[0] for point in vertices[1:]):
                groups[element["line_type"]].append(vertices)
                roles[f"{view}-{element['line_type']}-{len(groups[element['line_type']]) - 1}"] = element["role"]
        points = [p for paths in groups.values() for path in paths for p in path]
        if not points:
            raise ValueError(f"solid lesson requires drawable geometry in {view!r}")
        centers[view] = groups.pop("center")
        projections[view] = {**groups, "bounds": _bounds(points)}

    scene = four_view_sheet.compose_four_views(projections, centers=centers, given_views=given_views,
                                               iso_hidden=True, construction=include_traces)
    view_points = defaultdict(list)
    visible_stage = 2 if include_traces else 1
    hidden_stage = visible_stage + 1
    for element in scene["elements"]:
        view = element["id"].split("-", 1)[0]
        role = roles[element["id"]]
        given = role in {"given", "context"} or (view in given_views and view not in partial)
        element.update(view=view, layer="given" if given else "solution",
                       stage=0 if given else hidden_stage if element["line_type"] == "hidden" else visible_stage)
        view_points[view].extend(element["points"])
    views = {view: {"label": _LABELS[view], "bounds": _view_bounds(points, minimum=0)}
             for view, points in view_points.items()}
    steps = [_step(0, "已知视图", "given")]
    if include_traces:
        four_view_sheet.add_orthographic_construction_traces(scene)
        steps.append(_step(1, "绘制作图辅助线（长对正/高平齐/宽相等）", "construction"))
    for stage, label in ((visible_stage, "绘制轮廓和可见棱线"), (hidden_stage, "补绘隐藏虚线")):
        if any(element["stage"] == stage for element in scene["elements"]):
            steps.append(_step(stage, label, "solution"))
    final_subtitle, note = _verification_subtitle_and_note(result, subtitle)
    lesson = _lesson(title, final_subtitle, scene, views, steps, note=note)
    if mesh is not None:
        model = deepcopy(mesh)
        model.setdefault("source_mode", candidate.source_mode)
        if step_path is not None:
            _attach_precomputed_step(model, step_path, step_validation_path)
            if model["source_mode"] is None:
                model["source_mode"] = model["step_attachment"]["source_mode"]
        lesson["model3d"] = model
    elif step_path is not None:
        lesson = mesh_export.attach_step_model(lesson, step_path, step_validation_path)
    interactive_lesson.validate_lesson(lesson)
    return lesson


def _arc_vertices(coordinates, angle_unit):
    factor = 1 if angle_unit in ("rad", "radian", "radians") else math.pi / 180
    start = coordinates["start_angle"] * factor
    sweep = coordinates["end_angle"] * factor - start
    count = max(2, min(720, math.ceil(abs(sweep) / (math.pi / 36))))
    x, y = coordinates["center"]
    radius = coordinates["radius"]
    return [(x + radius * math.cos(start + sweep * i / count),
             y + radius * math.sin(start + sweep * i / count)) for i in range(count + 1)]


def _step_element(entity):
    kind, coordinates = entity["kind"], entity["coordinates"]
    role = entity.get("role", "construction")
    if kind == "point":
        return {"type": "point", "role": role, "at": coordinates, "label": entity.get("label")}
    if kind == "text":
        return {"type": "text", "role": role, "at": coordinates,
                "text": entity.get("text") or entity.get("label") or ""}
    if kind == "arc":
        coordinates = _arc_vertices(coordinates, entity.get("angle_unit", "degree"))
    line_type = entity.get("line_type")
    return {"type": "polyline", "role": role, "points": coordinates,
            "line_type": "center" if line_type == "center" or role == "axis"
            else "hidden" if line_type in ("dashed", "hidden") else "visible"}


def _vertices(element):
    return element["points"] if element["type"] == "polyline" else [element["at"]]


def _descriptive_sheet(groups, frames, title):
    # Registered orthographic views share the source page with paper projectors.
    ortho = [view for view in _ORTHO_VIEWS if view in groups]
    registered = bool(ortho) and all(view in frames for view in ortho)
    for group, elements in groups.items():
        frame = frames.get(group) if registered else None
        for element in elements:
            points = _vertices(element)
            already_px = element.pop("already_px", False) or group == "paper"
            if frame is not None and not already_px:
                points = [frame.apply(*point) for point in points]
            elif not already_px:
                points = [(x, -y) for x, y in points]
            if element["type"] == "polyline":
                element["points"] = points
            else:
                element["at"] = points[0]
    boxes = {group: _bounds(p for element in elements for p in _vertices(element))
             for group, elements in groups.items()}
    main = ortho + (["paper"] if registered and "paper" in boxes else [])
    placements = {}
    if registered and main:
        x0 = min(boxes[g][0] for g in main)
        y0 = min(boxes[g][1] for g in main)
        placements.update({g: (-x0, -y0) for g in main})
    elif main:
        column = [boxes[g] for g in ("front", "top") if g in boxes]
        row = [boxes[g] for g in ("front", "left") if g in boxes]
        x0 = min((b[0] for b in column), default=0)
        y0 = min((b[1] for b in row), default=0)
        right = max((b[2] - x0 for b in column), default=0)
        bottom = max((b[3] - y0 for b in row), default=0)
        gap = max(right, bottom, 1) * .18
        for group in main:
            box = boxes[group]
            dx, dy = -x0, -y0
            if group == "left":
                dx = (right + gap if column else 0) - box[0]
            if group == "top":
                dy = (bottom + gap if row else 0) - box[1]
            placements[group] = dx, dy

    width = max((boxes[g][2] + placements[g][0] for g in main), default=0)
    height = max((boxes[g][3] + placements[g][1] for g in main), default=0)
    span = max(width, height, *(max(b[2] - b[0], b[3] - b[1]) for b in boxes.values()), 1)
    gap = span * .12
    guide_x = 0.0
    for group, (x0, y0, x1, _) in boxes.items():
        if group not in placements:
            placements[group] = (guide_x - x0, height + (gap if main else 0) - y0)
            guide_x += x1 - x0 + gap
    width = max((boxes[g][2] + offset[0] for g, offset in placements.items()), default=0)
    height = max((boxes[g][3] + offset[1] for g, offset in placements.items()), default=0)
    scale = 900 / max(width, height, 1)
    elements, view_points = [], defaultdict(list)
    for group, entries in groups.items():
        dx, dy = placements[group]
        view = group if group in _ORTHO_VIEWS else "guide"
        for element in entries:
            points = [[48 + scale * (x + dx), 48 + scale * (y + dy)] for x, y in _vertices(element)]
            if element["type"] == "polyline" and all(p == points[0] for p in points[1:]):
                element["type"] = "point"
                element.pop("points")
            if element["type"] == "polyline":
                element["points"] = points
            else:
                element["at"] = points[0]
            element["id"] = f"entity-{len(elements) + 1}"
            if group != "paper" or not registered:
                element["view"] = view
                view_points[view].extend(points)
            label = element.pop("label", None)
            visibility = element.pop("visibility", None)
            if visibility == "hidden":
                element["opacity"] = .55
            elements.append(element)
            if label:
                x, y = points[0]
                elements.append({**{k: element[k] for k in ("view", "layer", "stage") if k in element},
                                 "id": f"{element['id']}-label", "type": "text",
                                 "at": [x + 6, y - 5], "text": f"({label})" if visibility == "hidden" else label})
    scene = {"version": 1, "title": title, "width": width * scale + 96, "height": height * scale + 96,
             "elements": elements}
    views = {view: {"label": _LABELS[view], "bounds": _view_bounds(points, minimum=16)}
             for view, points in view_points.items()}
    return scene, views


def build_descriptive_lesson(
    result: SolveResult, candidate_index: int = 0, *, title: str = "画法几何作图演示", subtitle: str = "",
) -> dict:
    """Build a 2D lesson from the candidate's projections and construction steps."""
    candidate = result.candidates[candidate_index]
    method_index = sum(other.method == candidate.method
                       for other in result.candidates[: candidate_index % len(result.candidates)])
    groups = defaultdict(list)
    steps = [_step(0, "已知条件", "given")]
    final_stage = len(candidate.steps) + 1
    for stage, step in enumerate(candidate.steps, 1):
        # Free-form solver metadata can include the answer. Disclose it only
        # when the corresponding lesson step is available.
        steps.append(_step(stage, step.get("title") or step.get("operation") or step.get("action")
                           or "绘制作图辅助线", "construction", step.get("description") or ""))
        for entity in step.get("entities", []):
            if entity.get("candidate_index", method_index) != method_index:
                continue
            view = entity.get("view", step.get("view", "auxiliary"))
            group = entity.get("auxiliary_plane", "auxiliary") if view == "auxiliary" else view
            element = _step_element(entity)
            role = element.pop("role")
            known_axis = role == "axis" and step.get("id") == "tr.known"
            given = (role in {"known", "given", "context"} or known_axis) and view in _ORTHO_VIEWS
            solution = role in {"answer", "solution"}
            layer = "given" if given else "solution" if solution else "transfer" if role == "transfer" else "construction"
            element.update(layer=layer, stage=0 if given else final_stage if solution else stage)
            if entity.get("coord_frame", step.get("coord_frame")) in {"problem_px", "pixel_origin_top_left"}:
                element["already_px"] = True
            groups[group].append(element)
    decision = result.route_decision
    given_views = set()
    active_views = set(_ORTHO_VIEWS)
    if decision is not None:
        given_views = set(decision.given_views) - set(decision.partial_known_views)
        active_views = set(decision.given_views) | set(decision.target_views) | set(decision.partial_known_views) | groups.keys()
    elif "left" not in groups:
        left = candidate.render_frames.get("left")
        front = candidate.render_frames.get("front")
        if left is not None and front is not None and left.origin == front.origin:
            active_views.discard("left")
    for view in _ORTHO_VIEWS:
        projection = candidate.projections.get(view)
        if view not in active_views or projection is None:
            continue
        for element in _projection_elements(projection):
            role = element.pop("role")
            if role in {"answer", "solution"}:
                given = False
            elif role in {"given", "context"}:
                given = True
            else:
                given = view in given_views
            element.update(layer="given" if given else "solution", stage=0 if given else final_stage)
            groups[view].append(element)
    if any(element["stage"] == final_stage for elements in groups.values() for element in elements):
        steps.append(_step(final_stage, "绘制答案", "solution"))
    scene, views = _descriptive_sheet(groups, candidate.render_frames, title)
    final_subtitle, note = _verification_subtitle_and_note(result, subtitle)
    lesson = _lesson(title, final_subtitle, scene, views, steps, note=note)
    interactive_lesson.validate_lesson(lesson)
    return lesson


def export_solve_lessons(
    result: SolveResult, out_dir: Path, *, title: str = "", step_path: Path | None = None,
    mesh: dict | None = None,
) -> list[Path]:
    """Export the first candidate for each distinct solution method."""
    methods = {}
    for index, candidate in enumerate(result.candidates):
        methods.setdefault(candidate.method, index)
    paths, filenames = [], set()
    for method, index in methods.items():
        filename = "lesson.html"
        if len(methods) > 1:
            slug = re.sub(r"[^a-z0-9_-]+", "_", (method or "default").lower()).strip("_") or "method"
            filename = f"lesson_{slug}.html"
            suffix = 2
            while filename in filenames:
                filename = f"lesson_{slug}_{suffix}.html"
                suffix += 1
        filenames.add(filename)
        kwargs = {"title": title} if title else {}
        if result.route == "descriptive_geometry":
            lesson = build_descriptive_lesson(result, index, **kwargs)
        elif result.route == "solid_orthographic":
            artifact_step = result.artifacts.step_path
            same_step = step_path is None or (artifact_step and Path(step_path).resolve() == Path(artifact_step).resolve())
            validation = result.artifacts.step_validation_path if same_step else None
            if result.route_decision is not None:
                kwargs["given_views"] = result.route_decision.given_views
            lesson = build_solid_lesson(result, index, **kwargs,
                                        step_path=step_path or (Path(artifact_step) if artifact_step else None),
                                        step_validation_path=Path(validation) if validation else None, mesh=mesh)
        else:
            raise ValueError(f"unsupported lesson route {result.route!r}")
        paths.append(export_lesson_html(lesson, Path(out_dir) / filename))
    return paths
