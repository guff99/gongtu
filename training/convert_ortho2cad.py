"""Inspect and convert local CadQuery, CAD-Recode, and DeepCAD JSON sources."""

import argparse
import ast
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gongtu_v2.solvers.solid.ast_guard import validate_cadquery_code
from gongtu_v2.solvers.solid.pipeline import SolidDraftPayload
from training.dedup_check import HeldOutIndex, heldout_directories, write_jsonl
from training.synth_chinese_cad import TRAIN_SYNTH_SEED, VIEWS, export_row, generate, run_draft

OPERATIONS = {
    "NewBodyFeatureOperation": "union", "JoinFeatureOperation": "union",
    "CutFeatureOperation": "cut", "IntersectFeatureOperation": "intersect",
}


def _coordinates(point, axes="xyz"):
    coordinates = tuple(float(point[axis]) for axis in axes)
    if not all(map(math.isfinite, coordinates)):
        raise ValueError("Non-finite DeepCAD coordinate")
    return coordinates


def _sketch_wire(curves, plane):
    if len(curves) == 1 and curves[0]["type"] == "Circle3D":
        curve = curves[0]
        x, y = _coordinates(curve["center_point"], "xy")
        return f"{plane}.center({x}, {y}).circle({float(curve['radius'])}).val()"
    start = _coordinates(curves[0]["start_point"], "xy")
    remaining = list(curves)
    point = start
    expression = f"{plane}.moveTo{point!r}"
    while remaining:
        for index, curve in enumerate(remaining):
            a = _coordinates(curve["start_point"], "xy")
            b = _coordinates(curve["end_point"], "xy")
            if math.dist(point, a) <= 1e-7 or math.dist(point, b) <= 1e-7:
                break
        else:
            raise ValueError("DeepCAD sketch loop is disconnected")
        remaining.pop(index)
        point = a if math.dist(point, a) > 1e-7 else b
        if curve["type"] == "Line3D":
            expression += f".lineTo{point!r}"
        elif curve["type"] == "Arc3D":
            center = np.asarray(_coordinates(curve["center_point"], "xy"))
            radius = float(curve["radius"])
            rx, ry = _coordinates(curve["reference_vector"], "xy")
            middle = math.atan2(ry, rx) + (float(curve["start_angle"]) + float(curve["end_angle"])) / 2
            mid = tuple(float(value) for value in center + radius * np.array([math.cos(middle), math.sin(middle)]))
            expression += f".threePointArc({mid!r}, {point!r})"
        else:
            raise ValueError(f"Unsupported DeepCAD sketch curve {curve['type']}")
    if math.dist(point, start) > 1e-7:
        raise ValueError("DeepCAD sketch loop is open")
    return expression + ".close().val()"


def _extrusion_extent(entity):
    if entity.get("start_extent", {}).get("type", "ProfilePlaneStartDefinition") != "ProfilePlaneStartDefinition":
        raise ValueError("Unsupported DeepCAD extrusion start plane")
    one = float(entity["extent_one"]["distance"]["value"])
    extent = entity["extent_type"]
    if extent == "OneSideFeatureExtentType":
        return 0.0, one
    if extent == "SymmetricFeatureExtentType":
        return -abs(one), 2 * abs(one)
    if extent == "TwoSidesFeatureExtentType":
        two = float(entity["extent_two"]["distance"]["value"])
        lo, hi = min(0.0, one, -two), max(0.0, one, -two)
        return lo, hi - lo
    raise ValueError(f"Unsupported DeepCAD extrusion extent {extent}")


def _deepcad_code(data):
    """Translate the original DeepCAD CAD-JSON sketch/extrude entity format."""
    entities = data["entities"]
    body = []
    has_body = False
    for event in data["sequence"]:
        if event["type"] == "Sketch":
            continue
        if event["type"] != "ExtrudeFeature":
            raise ValueError(f"Unsupported DeepCAD command {event['type']}")
        feature = entities[event["entity"]]
        offset, length = _extrusion_extent(feature)
        if not math.isfinite(offset + length) or not length:
            raise ValueError("Invalid DeepCAD extrusion length")
        op = OPERATIONS[feature["operation"]]
        for profile_ref in feature["profiles"]:
            sketch = entities[profile_ref["sketch"]]
            transform = sketch["transform"]
            origin = _coordinates(transform["origin"])
            normal = _coordinates(transform["z_axis"])
            x_axis = _coordinates(transform["x_axis"])
            origin = tuple(a + offset * b for a, b in zip(origin, normal, strict=True))
            plane = f"cq.Workplane(cq.Plane(origin={origin!r}, xDir={x_axis!r}, normal={normal!r}))"
            loops = sketch["profiles"][profile_ref["profile"]]["loops"]
            if not loops:
                raise ValueError("DeepCAD profile has no loops")
            body.append(f"    profile = {plane}")
            for loop in loops:
                wire = _sketch_wire(loop["profile_curves"], plane)
                body.append(f"    profile = profile.add({wire})")
            body.append(f"    feature = profile.toPending().extrude({length}, combine=False)")
            if not has_body:
                if op != "union":
                    raise ValueError("DeepCAD must begin with a positive feature")
                body.append("    result = feature")
                has_body = True
            else:
                body.append(f"    result = result.{op}(feature)")
    if not has_body:
        raise ValueError("DeepCAD sequence has no supported extrusions")
    return "\n".join(["import cadquery as cq", "", "def build_model():", *body, "    return result", ""])


def _cadquery_code(text: str) -> str:
    tree = ast.parse(text)
    if any(isinstance(node, ast.FunctionDef) and node.name == "build_model" for node in tree.body):
        return ast.unparse(tree) + "\n"
    # CAD-Recode exports CadQuery statements ending in the result variable r.
    imports, statements, assigned = [], [], set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and isinstance(node.value.func, ast.Name) and node.value.func.id == "show_object"):
            continue
        else:
            statements.append(node)
            if isinstance(node, ast.Assign):
                assigned.update(target.id for target in node.targets if isinstance(target, ast.Name))
    result = next((name for name in ("r", "result") if name in assigned), None)
    if result is None:
        raise ValueError("No build_model() or CAD-Recode result assignment")
    header = "\n".join(map(ast.unparse, imports))
    body = "\n".join(f"    {line}" for line in ast.unparse(ast.Module(body=statements, type_ignores=[])).splitlines())
    return f"{header}\n\ndef build_model():\n{body}\n    return {result}\n"


def load_source_code(path: Path) -> str:
    if path.stat().st_size > 1 << 20:
        raise ValueError("Code source exceeds the sandbox request limit")
    text = path.read_text(encoding="utf-8-sig")
    code = _deepcad_code(json.loads(text)) if path.suffix.lower() == ".json" else _cadquery_code(text)
    guard = validate_cadquery_code(code)
    if not guard.ok:
        raise ValueError("; ".join(guard.violations))
    return code


def _inspect(source_dir: Path):
    sources, counts = [], Counter()
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        kind = path.suffix.lower()
        if kind in {".step", ".stp"}:
            counts["step_files"] += 1
        if kind in {".py", ".json"}:
            try:
                code = load_source_code(path)
            except (ValueError, SyntaxError, OSError, KeyError, TypeError, IndexError, RecursionError):
                counts["unsupported_sources"] += 1
            else:
                sources.append((path, code))
                counts["deepcad_json" if kind == ".json" else "cadquery_scripts"] += 1
    return sources, {
        "source_dir": str(source_dir), **{key: counts[key] for key in (
            "step_files", "cadquery_scripts", "deepcad_json", "unsupported_sources")},
        "needs_fallback_source_a": not bool(sources),
    }


def inspect_corpus_source(source_dir: Path) -> dict:
    """Report verified code sources, including a fallback flag for STEP-only corpora."""
    return _inspect(source_dir)[1]


def _sample_thin_wall(shape, minimum, tolerance):
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.BRepTools import BRepTools
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.TopAbs import TopAbs_IN
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d, gp_Vec

    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(shape.wrapped, tolerance)
    for face in shape.Faces():
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face.wrapped)
        surface = BRepGProp_Face(face.wrapped)
        for u in np.linspace(u0, u1, 7)[1:-1]:
            for v in np.linspace(v0, v1, 7)[1:-1]:
                classifier = BRepClass_FaceClassifier(face.wrapped, gp_Pnt2d(u, v), tolerance)
                if classifier.State() != TopAbs_IN:
                    continue
                point, normal = gp_Pnt(), gp_Vec()
                surface.Normal(u, v, point, normal)
                if normal.Magnitude() <= tolerance:
                    continue
                ray = gp_Lin(point, gp_Dir(normal.Reversed()))
                intersector.Perform(ray, tolerance * 8, minimum - tolerance)
                if intersector.IsDone() and intersector.NbPnt():
                    return True
    return False


def geometry_rejection(shape) -> str | None:
    if not shape.isValid() or len(shape.Solids()) != 1 or shape.Volume() <= 0:
        return "invalid_brep"
    if not 6 <= len(shape.Faces()) <= 30:
        return "face_count"
    box = shape.BoundingBox()
    lengths = (box.xlen, box.ylen, box.zlen)
    tolerance = max(max(lengths) * 1e-7, 1e-9)
    minimum = .02 * max(lengths)
    if min(lengths) + tolerance < minimum:
        return "thin_wall"
    for edge in shape.Edges():
        kind = edge.geomType()
        dimension = 2 * edge.radius() if kind == "CIRCLE" else edge.Length()
        if dimension + tolerance < minimum:
            return "thin_wall"
    return "thin_wall" if _sample_thin_wall(shape, minimum, tolerance) else None


def _operation_summary(code):
    operations = Counter(node.func.attr for node in ast.walk(ast.parse(code))
                         if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute))
    sketches = sum(operations[k] for k in ("rect", "circle", "polyline", "sketch", "moveTo"))
    bodies = sum(operations[k] for k in ("extrude", "loft", "sweep", "revolve", "box", "cylinder", "sphere"))
    booleans = sum(operations[k] for k in ("union", "cut", "intersect", "combine", "fuse", "subtract"))
    return f"源码操作计数：草图{sketches}，成形{bodies}，布尔{booleans}。"


def convert(source_dir: Path, out: Path, *, seed: int = TRAIN_SYNTH_SEED, heldout=None,
            retain_rows=True):
    import cadquery as cq

    sources, report = _inspect(source_dir)
    stats = Counter(accepted=0)
    rows = []

    def samples():
        for index, (path, code) in enumerate(sources):
            folder = out / f"b{index+1:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            step = folder / "model.step"
            draft = SolidDraftPayload(cadquery_code=code, feature_summary=_operation_summary(code))
            try:
                result = run_draft(draft, step)
                shape = cq.importers.importStep(str(step)).val()
                rejected = geometry_rejection(shape)
            except (ValueError, RuntimeError, OSError, TypeError) as exc:
                print(f"Skipping {path}: {exc}", file=sys.stderr)
                stats["execution_failed"] += 1
                continue
            if rejected:
                stats[rejected] += 1
                continue
            rng = np.random.default_rng([seed, 0xB204, index])
            target = str(rng.choice(VIEWS, p=(.25, .35, .40)))
            row = export_row(folder, draft, result, rng, target, False,
                             metadata={"source": "external", "source_file": path.relative_to(source_dir).as_posix()})
            if heldout is not None and any(heldout.matches(folder / "problem.png", row["topology_fingerprint"]).values()):
                stats["leakage"] += 1
                continue
            stats["accepted"] += 1
            if retain_rows:
                rows.append(row)
            yield row

    write_jsonl(out / "train.jsonl", samples())
    return rows, {**report, **stats, "needs_fallback_source_a": not bool(stats["accepted"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cad-recode-dir", type=Path, help="Alternate source if the primary corpus yields no samples")
    parser.add_argument("--fallback-source-a", action="store_true")
    parser.add_argument("--fallback-count", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=TRAIN_SYNTH_SEED)
    parser.add_argument("--blind-dir", type=Path, default=Path("data/blind_100"))
    parser.add_argument("--final-exam", type=Path)
    args = parser.parse_args()
    if args.out is None:
        print(json.dumps(inspect_corpus_source(args.source)))
        return 0
    heldout = HeldOutIndex(heldout_directories(args.blind_dir, args.final_exam))
    _, report = convert(args.source, args.out, seed=args.seed, heldout=heldout, retain_rows=False)
    print(json.dumps(report))
    if report["needs_fallback_source_a"] and args.cad_recode_dir:
        _, report = convert(args.cad_recode_dir, args.out, seed=args.seed, heldout=heldout, retain_rows=False)
        print(json.dumps(report))
    if report["needs_fallback_source_a"] and args.fallback_source_a:
        generate(args.out, count=args.fallback_count, seed=args.seed, heldout=heldout, retain_rows=False)
        print(json.dumps({"fallback_source_a": True, "accepted": args.fallback_count}))
        return 0
    return int(report["needs_fallback_source_a"])


if __name__ == "__main__":
    raise SystemExit(main())
