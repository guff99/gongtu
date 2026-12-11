"""Allow the Python syntax and geometry operations used by generated models."""

import ast
import math
from dataclasses import dataclass


SAFE_BUILTINS = frozenset("""
    range len min max abs round sum enumerate zip float int tuple list bool
    sorted reversed map filter any all pow print
""".split())
ALLOWED_IMPORTS = frozenset({"cadquery", "math"})
MATH_MEMBERS = frozenset(name for name in dir(math) if not name.startswith("_"))
_FORBIDDEN_NAMES = frozenset("""
    open eval exec compile __import__ getattr setattr delattr globals locals vars
    input breakpoint type object super memoryview bytearray
""".split())

# Public CadQuery members also include IO functions and imported modules.
# Keep the exposed attribute surface limited to geometry and basic containers.
_GEOMETRY_ATTRIBUTES = frozenset("""
    CQ Workplane Sketch Plane Vector Matrix Location BoundBox
    Shape Vertex Edge Wire Face Shell Solid Compound
    NearestToPointSelector ParallelDirSelector DirectionSelector
    PerpendicularDirSelector TypeSelector DirectionMinMaxSelector StringSyntaxSelector
    XY YZ ZX XZ YX ZY front back left right top bottom named
    box sphere cylinder wedge cone rect circle ellipse polygon polyline ellipseArc
    slot2D line lineTo vLine hLine vLineTo hLineTo polarLine polarLineTo move moveTo
    segment arc spline splineApprox bezier sagittaArc radiusArc
    threePointArc tangentArcPoint parametricCurve parametricSurface close wire
    consolidateWires assemble offset offset2D interpPlate
    workplane workplaneFromTagged copyWorkplane transformed center pushPoints
    rarray polarArray sketch placeSketch toPending cutEach each eachpoint
    extrude twistExtrude revolve sweep loft hole cskHole cboreHole cutBlind cutThruAll
    union cut intersect fuse combine split fillet chamfer shell clean fix
    translate rotate rotateAboutCenter mirror mirrorX mirrorY scale transformShape
    transformGeometry moved located relocate
    add subtract multiply dot cross normalized getAngle getSignedAngle toTuple
    projectToLine projectToPlane distance distances Length Area Volume Center
    CenterOfMass BoundingBox geomType isValid isClosed startPoint endPoint
    positionAt positions tangentAt tangents normalAt normals
    x y z xlen ylen zlen xmin ymin zmin xmax ymax zmax origin xDir yDir zDir
    faces edges wires vertices solids shells compounds Faces Edges Wires Vertices
    Solids Shells Compounds ancestors siblings select reset finalize face hull
    tag val vals first last item all size end newObject findSolid map filter apply sort
    makeBox makeSphere makeCylinder makeCone makeTorus makeWedge makeLoft
    makeCompound makeSolid makeShell makeFromWires assembleEdges
    makePolygon makeCircle makeEllipse makeLine makeSpline makeBezier makeThreePointArc
    makeTangentArc makeHelix makePlane makeRuledSurface makeVertex
""".split())
_CONTAINER_ATTRIBUTES = frozenset("append extend insert pop remove clear copy count index get items keys values".split())
_ATTRIBUTES = _GEOMETRY_ATTRIBUTES | _CONTAINER_ATTRIBUTES | MATH_MEMBERS

_ALLOWED_NODES = (
    ast.Module, ast.Import, ast.ImportFrom, ast.alias,
    ast.FunctionDef, ast.arguments, ast.arg, ast.Lambda, ast.Return,
    ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Pass,
    ast.If, ast.IfExp, ast.For, ast.While, ast.Break, ast.Continue,
    ast.Name, ast.Attribute, ast.Constant, ast.Call, ast.keyword, ast.Starred,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Subscript, ast.Slice,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.JoinedStr, ast.FormattedValue, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.Load, ast.Store, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
)


@dataclass
class AstGuardResult:
    ok: bool
    violations: list[str]


def _forbidden_name(name: str) -> bool:
    return name in _FORBIDDEN_NAMES or name.startswith("__")


def _literal_int(node: ast.expr) -> int | None:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = node.operand
        if isinstance(value, ast.Constant) and type(value.value) is int:
            return -value.value if isinstance(node.op, ast.USub) else value.value
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _oversized_range(node: ast.Call) -> bool:
    if not isinstance(node.func, ast.Name) or node.func.id != "range":
        return False
    bounds = [_literal_int(arg) for arg in node.args[:2]]
    if any(bound is not None and abs(bound) > 10_000 for bound in bounds):
        return True
    if len(bounds) == 2 and all(bound is not None for bound in bounds):
        start, stop = bounds
        step = _literal_int(node.args[2]) if len(node.args) == 3 else 1
        return bool(step) and len(range(start, stop, step)) > 10_000
    return False


def _violation(node: ast.AST) -> str | None:
    if not isinstance(node, _ALLOWED_NODES):
        return f"{type(node).__name__} syntax is not allowed"
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS or (alias.name == "cadquery" and alias.asname not in (None, "cq")):
                return f"Import of {alias.name!r} with this alias is not allowed"
    if isinstance(node, ast.ImportFrom) and (
        node.level or node.module != "math" or any(alias.name not in MATH_MEMBERS for alias in node.names)
    ):
        return "Only explicit public math imports are allowed in from-imports"
    if isinstance(node, ast.Attribute) and (
        node.attr.startswith("_") or node.attr == "wrapped" or node.attr not in _ATTRIBUTES
        or not isinstance(node.ctx, ast.Load)
    ):
        return f"Access to attribute {node.attr!r} is not allowed"
    if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.type_params):
        return "Function decorators and type parameters are not allowed"
    if isinstance(node, ast.comprehension) and node.is_async:
        return "Async comprehensions are not allowed"
    if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value:
        return "Unconditional while loop is not allowed"
    if isinstance(node, ast.Call) and _oversized_range(node):
        return "Literal range exceeds 10000 bounds or iterations"

    name = None
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.arg):
        name = node.arg
    elif isinstance(node, ast.FunctionDef):
        name = node.name
    elif isinstance(node, ast.alias):
        name = node.asname or node.name
    if name and _forbidden_name(name):
        return f"Name {name!r} is not allowed"
    return None


def validate_cadquery_code(code: str, *, max_bytes: int = 32768, max_nodes: int = 2500) -> AstGuardResult:
    """Check source size, syntax, entry point, and the allowed operation surface."""
    try:
        if not isinstance(code, str) or len(code) > max_bytes or len(code.encode("utf-8")) > max_bytes:
            return AstGuardResult(False, ["Source must be UTF-8 text within the byte limit"])
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return AstGuardResult(False, [f"Invalid Python source: {exc}"])

    nodes = []
    for node in ast.walk(tree):
        nodes.append(node)
        if len(nodes) > max_nodes:
            return AstGuardResult(False, [f"Source exceeds the {max_nodes}-node AST limit"])

    violations = []
    for name, params in (("build_model", []), ("build_base_envelope", []), ("apply_features", ["base"])):
        entries = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
        if not entries and name != "build_model":
            continue
        if len(entries) != 1 or any(
            (args := entry.args).posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or args.defaults or [arg.arg for arg in args.args] != params
            for entry in entries
        ):
            signature = f"def {name}({', '.join(params)})"
            violations.append(f"Expected a single top-level {signature}"
                              + (" with no parameters" if not params else ""))
    for node in nodes:
        message = _violation(node)
        if message:
            violations.append(f"Line {getattr(node, 'lineno', '?')}: {message}")
    if not violations:
        try:
            # ast.parse accepts some scope errors, such as a module-level return.
            compile(tree, "<cadquery>", "exec")
        except (SyntaxError, ValueError, RecursionError) as exc:
            violations.append(f"Invalid Python source: {exc}")
    return AstGuardResult(not violations, violations)
