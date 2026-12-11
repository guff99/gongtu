#!/usr/bin/env python3
"""Export a validated, already-solved lesson as one offline interactive HTML file.

Shared title/subtitle/note must be safe to reveal in every export. Put solution
instructions in steps with disclosure='solution', and solution labels/geometry
in the solution layer. Arbitrary metadata is never copied into the HTML.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

try:
    from . import render_scene
except ImportError:
    import render_scene


VIEW_KEYS = frozenset(("front", "left", "right", "top", "bottom", "rear", "iso", "guide"))
DISCLOSURES = {
    "full": frozenset(("given", "construction", "solution")),
    "construction": frozenset(("given", "construction")),
    "answer": frozenset(("given", "solution")),
    "exercise": frozenset(("given",)),
}
ELEMENT_FIELDS = {
    "polyline": ("points",),
    "circle": ("center", "radius"),
    "point": ("at", "radius"),
    "text": ("at", "text", "size", "rotation", "anchor", "bold"),
}
COMMON_FIELDS = ("id", "type", "layer", "stage", "view", "line_type", "color", "width", "opacity")
ACTION_FIELDS = ("id", "stage", "kind", "targets", "sources", "title", "description",
                 "duration_ms", "hold_ms", "disclosure")


def _text(value, label, nonempty=False):
    render_scene._string(value, label)
    if nonempty and not value.strip():
        raise ValueError(f"{label} must not be empty")


def validate_lesson(lesson):
    """Validate all source content before any export filtering or file writes."""
    if not isinstance(lesson, dict) or type(lesson.get("version")) is not int or lesson["version"] != 1:
        raise ValueError("lesson.version must be 1")
    _text(lesson.get("title"), "lesson.title", nonempty=True)
    _text(lesson.get("subtitle"), "lesson.subtitle")
    if "note" in lesson:
        _text(lesson["note"], "lesson.note")
    render_scene.validate(lesson.get("scene"))
    views = lesson.get("views")
    if not isinstance(views, dict):
        raise ValueError("lesson.views must be an object")
    for key, view in views.items():
        if not isinstance(key, str) or key not in VIEW_KEYS:
            raise ValueError("view keys must be front, left, right, top, bottom, rear, iso, or guide")
        if not isinstance(view, dict):
            raise ValueError(f"views.{key} must be an object")
        _text(view.get("label"), f"views.{key}.label", nonempty=True)
        bounds = view.get("bounds")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            raise ValueError(f"views.{key}.bounds must be [x, y, width, height]")
        for i, value in enumerate(bounds):
            render_scene._number(value, f"views.{key}.bounds[{i}]", positive=i >= 2)
    for i, element in enumerate(lesson["scene"]["elements"]):
        if "view" in element and (not isinstance(element["view"], str) or element["view"] not in views):
            raise ValueError(f"elements[{i}].view must name a declared view")
    steps = lesson.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("lesson.steps must be a nonempty list")
    ids, previous_stage = set(), -1
    for i, step in enumerate(steps):
        label = f"steps[{i}]"
        if not isinstance(step, dict):
            raise ValueError(f"{label} must be an object")
        identifier = step.get("id")
        _text(identifier, f"{label}.id", nonempty=True)
        if re.search(r"\s", identifier) or identifier in ids:
            raise ValueError(f"{label}.id must be unique and contain no whitespace")
        ids.add(identifier)
        _text(step.get("title"), f"{label}.title", nonempty=True)
        _text(step.get("description"), f"{label}.description")
        render_scene._stage(step.get("stage"), f"{label}.stage")
        if step["stage"] < previous_stage:
            raise ValueError("steps must be ordered by nondecreasing stage")
        previous_stage = step["stage"]
        if not isinstance(step.get("disclosure"), str) or step["disclosure"] not in DISCLOSURES["full"]:
            raise ValueError(f"{label}.disclosure must be given, construction, or solution")
        if "focus" in step and (not isinstance(step["focus"], str) or step["focus"] not in views):
            raise ValueError(f"{label}.focus must name a declared view")
    if "initial_stage" in lesson:
        render_scene._stage(lesson["initial_stage"], "lesson.initial_stage")
        maximum = max([s["stage"] for s in steps] + [e.get("stage", 0) for e in lesson["scene"]["elements"]])
        if lesson["initial_stage"] > maximum:
            raise ValueError("lesson.initial_stage exceeds the last stage")
    if "timeline" in lesson:
        _validate_timeline(lesson["timeline"], lesson["scene"])
    if "model3d" in lesson:
        validate_model3d(lesson["model3d"])
        if "iso" not in views:
            raise ValueError("model3d requires an iso region on the same drawing sheet")


def validate_model3d(model):
    """Validate all mesh and attachment bytes before mode filtering or writes."""
    if not isinstance(model, dict) or type(model.get("version")) is not int or model.get("version") != 1:
        raise ValueError("model3d.version must be 1")
    for key, multiple in (("positions", 9), ("normals", 9), ("edge_positions", 6)):
        values=model.get(key)
        if not isinstance(values,list) or (not values and key!="edge_positions") or len(values)%multiple or len(values)>9_000_000:
            raise ValueError(f"model3d.{key} must be a bounded numeric array; positions and normals must be nonempty")
        for value in values:
            render_scene._number(value, "model3d."+key)
    if len(model["positions"]) != len(model["normals"]):
        raise ValueError("model3d positions and normals must match")
    if any(not .9 < math.hypot(*model["normals"][i:i+3]) < 1.1 for i in range(0,len(model["normals"]),3)):
        raise ValueError("model3d normals must be normalized")
    if model.get("triangle_count") != len(model["positions"])//9:
        raise ValueError("model3d triangle_count mismatch")
    if model.get("edge_segment_count") != len(model["edge_positions"])//6:
        raise ValueError("model3d edge_segment_count mismatch")
    bounds=model.get("bounds")
    if not isinstance(bounds,list) or len(bounds)!=6:
        raise ValueError("model3d.bounds must contain six values")
    for value in bounds:render_scene._number(value,"model3d.bounds")
    if any(bounds[i+3]<=bounds[i] for i in range(3)):
        raise ValueError("model3d bounds must enclose a solid")
    tolerance=max(bounds[i+3]-bounds[i] for i in range(3))*1e-5
    for index,value in enumerate(model["positions"]):
        if not bounds[index%3]-tolerance<=value<=bounds[index%3+3]+tolerance:
            raise ValueError("model3d vertices are outside the declared bounds")
    if model.get("unit") != "mm":raise ValueError("model3d coordinates must use millimetres")
    if model.get("source_mode") not in ("dimensioned","proportional"):
        raise ValueError("model3d source_mode must be explicit")
    attachment=model.get("step_attachment")
    if attachment is not None:
        if not isinstance(attachment,dict) or attachment.get("verification_status")!="passed":
            raise ValueError("STEP attachment requires a passed round-trip check")
        name=attachment.get("filename","")
        if not isinstance(name,str) or not name.lower().endswith((".step",".stp")) or re.search(r"[/\\\x00-\x1f]",name):
            raise ValueError("STEP attachment filename must be a safe basename")
        try:data=base64.b64decode(attachment.get("base64",""),validate=True)
        except (ValueError,TypeError) as exc:raise ValueError("Invalid STEP base64") from exc
        if len(data)>50*1024*1024 or not data.startswith(b"ISO-10303-21;"):
            raise ValueError("Invalid or oversized STEP attachment")
        if attachment.get("byte_count")!=len(data) or attachment.get("sha256")!=hashlib.sha256(data).hexdigest():
            raise ValueError("STEP attachment bytes do not match validation identity")
        if attachment.get("source_mode")!=model["source_mode"]:
            raise ValueError("STEP source_mode mismatch")
        if not isinstance(attachment.get("assumptions",[]),list) or any(not isinstance(s,str) for s in attachment.get("assumptions",[])):
            raise ValueError("STEP assumptions must be strings")


def _validate_timeline(timeline, scene):
    """Validate the complete teaching sequence, before any mode filtering."""
    if not isinstance(timeline, dict) or type(timeline.get("version")) is not int or timeline["version"] != 1:
        raise ValueError("timeline.version must be 1")
    actions = timeline.get("actions")
    if not isinstance(actions, list):
        raise ValueError("timeline.actions must be a list")
    elements = {e["id"]: e for e in scene["elements"]}
    action_ids, target_owners = set(), {}
    previous_stage, total = -1, 0
    for i, action in enumerate(actions):
        label = f"timeline.actions[{i}]"
        if not isinstance(action, dict):
            raise ValueError(f"{label} must be an object")
        identifier = action.get("id")
        _text(identifier, f"{label}.id", nonempty=True)
        if re.search(r"\s", identifier) or identifier in action_ids:
            raise ValueError(f"{label}.id must be unique and contain no whitespace")
        action_ids.add(identifier)
        render_scene._stage(action.get("stage"), f"{label}.stage")
        if action["stage"] < previous_stage:
            raise ValueError("timeline actions must be ordered by nondecreasing stage")
        previous_stage = action["stage"]
        kind = action.get("kind")
        if kind not in ("draw", "mark", "observe"):
            raise ValueError(f"{label}.kind must be draw, mark, or observe")
        for key in ("title", "description"):
            _text(action.get(key), f"{label}.{key}", nonempty=key == "title")
        disclosure = action.get("disclosure")
        if not isinstance(disclosure, str) or disclosure not in DISCLOSURES["full"]:
            raise ValueError(f"{label}.disclosure must be given, construction, or solution")
        for key in ("duration_ms", "hold_ms"):
            value = render_scene._number(action.get(key), f"{label}.{key}")
            if value < 0 or (key == "duration_ms" and kind == "draw" and value == 0):
                raise ValueError(f"{label}.{key} must be nonnegative; drawing duration must be positive")
        span = action["duration_ms"] + action["hold_ms"]
        if span <= 0:
            raise ValueError(f"{label} must have positive total duration")
        total += span
        render_scene._number(total, "timeline total duration")
        for key in ("targets", "sources"):
            refs = action.get(key)
            if not isinstance(refs, list) or any(not isinstance(ref, str) or ref not in elements for ref in refs):
                raise ValueError(f"{label}.{key} must list existing element IDs")
            if len(refs) != len(set(refs)):
                raise ValueError(f"{label}.{key} must not repeat an element ID")
        targets = action["targets"]
        if kind == "draw" and (len(targets) != 1 or elements[targets[0]]["type"] not in ("polyline", "circle")):
            raise ValueError(f"{label}: draw needs exactly one polyline or circle target")
        if kind == "mark" and (not targets or any(elements[ref]["type"] not in ("point", "text") for ref in targets)):
            raise ValueError(f"{label}: mark needs point or text targets")
        if kind == "observe" and (targets or not action["sources"]):
            raise ValueError(f"{label}: observe must have no targets and at least one source")
        if kind == "draw" and elements[targets[0]]["type"] == "polyline":
            points = elements[targets[0]]["points"]
            length = sum(math.hypot(b[0]-a[0], b[1]-a[1]) for a, b in zip(points, points[1:]))
            render_scene._number(length, f"{label} path length", positive=True)
        for ref in targets:
            element = elements[ref]
            if ref in target_owners:
                raise ValueError(f"{label}: target {ref!r} is already controlled by an earlier action")
            if element.get("stage", 0) != action["stage"]:
                raise ValueError(f"{label}: target stage must equal action stage")
            if element["layer"] == "solution" and disclosure != "solution":
                raise ValueError(f"{label}: solution targets require solution disclosure")
            if element["layer"] in ("construction", "transfer") and disclosure == "given":
                raise ValueError(f"{label}: auxiliary targets cannot use given disclosure")
            target_owners[ref] = identifier
    missing = [e["id"] for e in scene["elements"] if e.get("stage", 0) > 0 and e["id"] not in target_owners]
    if missing:
        raise ValueError("timeline must cover every stage > 0 element exactly once: " + ", ".join(missing[:5]))
    available = {e["id"] for e in scene["elements"] if e.get("stage", 0) == 0 and e["id"] not in target_owners}
    for i, action in enumerate(actions):
        if any(ref not in available for ref in action["sources"]):
            raise ValueError(f"timeline.actions[{i}].sources must already exist before the action")
        available.update(action["targets"])


def _compatibility_timeline(scene):
    """Old stage-only scenes remain usable; this is not a designed lesson."""
    actions = []
    ordered = sorted(enumerate(scene["elements"]), key=lambda item: (item[1].get("stage", 0), item[0]))
    for _, element in ordered:
        if element.get("stage", 0) == 0:
            continue
        kind = "draw" if element["type"] in ("polyline", "circle") else "mark"
        layer = element["layer"]
        disclosure = "solution" if layer == "solution" else "construction" if layer in ("construction", "transfer") else "given"
        actions.append({
            "id": f"compat-{len(actions)+1:04d}", "stage": element["stage"], "kind": kind,
            "targets": [element["id"]], "sources": [],
            "title": "绘制辅助线" if layer in ("construction", "transfer") and kind == "draw" else "绘制图线" if kind == "draw" else "标记对应点",
            "description": "沿已确定的投影路径绘制这一笔。" if kind == "draw" else "保留这一处的位置和标注。",
            "duration_ms": 1000 if kind == "draw" else 200, "hold_ms": 300,
            "disclosure": disclosure,
        })
    timeline = {"version": 1, "actions": actions}
    _validate_timeline(timeline, scene)
    return timeline


def _overlaps(element, bounds):
    """Fallback for existing scenes whose geometric elements lack view tags."""
    if element["type"] == "polyline":
        xs, ys = zip(*element["points"])
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    else:
        x, y = element.get("center", element.get("at"))
        radius = element.get("radius", 3)
        x0, y0, x1, y1 = x-radius, y-radius, x+radius, y+radius
    x, y, width, height = bounds
    return x0 <= x+width and x1 >= x and y0 <= y+height and y1 >= y


def _prepare_lesson(lesson, mode):
    allowed = render_scene.MODES[mode]
    original_timeline = lesson.get("timeline") or _compatibility_timeline(lesson["scene"])
    rejected_targets = {ref for action in original_timeline["actions"]
                        if action["disclosure"] not in DISCLOSURES[mode] for ref in action["targets"]}
    elements = [{key: element[key] for key in COMMON_FIELDS + ELEMENT_FIELDS[element["type"]] if key in element}
                for element in lesson["scene"]["elements"] if element["layer"] in allowed and element["id"] not in rejected_targets]
    # Labels alone do not keep an otherwise filtered-out answer view alive.
    geometry = [e for e in elements if e["type"] != "text" and e["layer"] != "note"]
    views = {}
    for key, view in lesson["views"].items():
        if (key == "iso" and "model3d" in lesson and mode in ("full","answer")) or any(e.get("view") == key or ("view" not in e and _overlaps(e, view["bounds"])) for e in geometry):
            views[key] = {"label": view["label"], "bounds": list(view["bounds"])}
    elements = [e for e in elements if "view" not in e or e["view"] in views]
    retained_ids = {e["id"] for e in elements}
    actions = []
    for action in original_timeline["actions"]:
        if action["disclosure"] not in DISCLOSURES[mode] or any(ref not in retained_ids for ref in action["targets"]):
            continue
        safe = {key: action[key] for key in ACTION_FIELDS}
        safe["targets"] = list(action["targets"])
        # An answer stroke still exists when its optional construction sources
        # are removed in answer mode. Never serialize their excluded IDs.
        safe["sources"] = [ref for ref in action["sources"] if ref in retained_ids]
        if safe["kind"] == "observe" and not safe["sources"]:
            continue
        actions.append(safe)
    steps = []
    for step in lesson["steps"]:
        if step["disclosure"] not in DISCLOSURES[mode]:
            continue
        safe = {key: step[key] for key in ("id", "title", "description", "stage", "disclosure")}
        steps.append(safe)
    if not steps:
        steps = [{"id": "given", "title": "已知条件", "description": "查看当前版本的图形。", "stage": 0, "disclosure": "given"}]
    payload = {
        "version": 1, "title": lesson["title"], "subtitle": lesson["subtitle"],
        "mode": mode, "scene": {"width": lesson["scene"]["width"], "height": lesson["scene"]["height"], "elements": elements},
        "steps": steps, "views": views, "initial_stage": 0,
        "timeline": {"version": 1, "actions": actions},
        "note": lesson.get("note", ""), "auxiliary_visible": True,
    }
    if mode in ("full","answer") and "model3d" in lesson:
        fields=("version","label","positions","normals","edge_positions","bounds","unit","triangle_count","edge_segment_count","source_mode")
        payload["model3d"]={key:lesson["model3d"][key] for key in fields if key in lesson["model3d"]}
        if "step_attachment" in lesson["model3d"]:
            fields=("filename","base64","sha256","byte_count","source_mode","assumptions","verification_status")
            payload["model3d"]["step_attachment"]={key:lesson["model3d"]["step_attachment"][key] for key in fields if key in lesson["model3d"]["step_attachment"]}
    return payload


def _safe_json(value):
    # application/json script elements still obey the HTML parser's </script> rule.
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            .replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def write_lesson(lesson, out_path, mode="full"):
    """Return the HTML path after an atomic write; excluded data never enters it."""
    validate_lesson(lesson)
    if not isinstance(mode, str) or mode not in DISCLOSURES:
        raise ValueError("mode must be full, construction, answer, or exercise")
    payload = _prepare_lesson(lesson, mode)
    template = Path(__file__).resolve().parent.parent / "assets" / "interactive-lesson.html"
    html = template.read_text(encoding="utf-8")
    marker = "__LESSON_JSON__"
    if html.count(marker) != 1:
        raise RuntimeError("interactive lesson template must contain exactly one data marker")
    html = html.replace(marker, _safe_json(payload))
    viewer_marker="__CAD_VIEWER_JS__"
    if html.count(viewer_marker)!=1:
        raise RuntimeError("interactive template must contain exactly one viewer marker")
    viewer=(template.parent/"cad-viewer.js").read_text(encoding="utf-8") if "model3d" in payload else ""
    html=html.replace(viewer_marker,viewer)
    target = Path(out_path)
    if not target.name:
        raise ValueError("out_path must name an HTML file")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".interactive-", suffix=".html", dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(html)
        temporary.replace(target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return str(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lesson", type=Path, help="Version 1 lesson JSON")
    parser.add_argument("--out", required=True, type=Path, help="Output HTML filename")
    parser.add_argument("--mode", choices=tuple(DISCLOSURES), default="full")
    parser.add_argument("--model-step",type=Path,help="Validated STEP from the SAME BRep as the drawing; embeds mesh and STEP bytes")
    parser.add_argument("--step-validation",type=Path,help="Matching .step.validation.json report (default: adjacent to STEP)")
    args = parser.parse_args(argv)
    try:
        lesson = json.loads(args.lesson.read_text(encoding="utf-8"))
        if args.model_step:
            if __package__:
                from .mesh_export import attach_step_model
            else:
                from mesh_export import attach_step_model
            lesson=attach_step_model(lesson,args.model_step,args.step_validation)
        print(write_lesson(lesson, args.out, mode=args.mode))
    except (ImportError, ValueError, RuntimeError, OSError) as exc:
        if __package__:
            from .runtime_support import cli_error
        else:
            from runtime_support import cli_error
        parser.exit(2, cli_error(exc, "cad" if args.model_step else "basic"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
