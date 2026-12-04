"""Generate dimensionless GB first-angle CAD training examples on CPU."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gongtu_v2.contracts import BBox, ProblemViewLayout, RouteDecision, SolveStatus, ViewRegion
from gongtu_v2.llm.prompts import build_solid_draft_prompts
from gongtu_v2.solvers.solid.ast_guard import validate_cadquery_code
from gongtu_v2.solvers.solid.pipeline import SolidDraftPayload
from gongtu_v2.solvers.solid.sandbox import SandboxRequest, run_sandbox
from gongtu_v2.utils.coords import HLR_FRAMES, make_standard_frame, project_world_point
from gongtu_v2.vision.view_regions import LoadedViewLayout
from training.dedup_check import HeldOutIndex, artifact_ref, heldout_directories, topology_fingerprint, write_jsonl

TRAIN_SYNTH_SEED = 20261299
TRAIN_NAMESPACE = 0xA204
VIEWS = tuple(view for view in HLR_FRAMES if view != "iso")
FAMILIES = (
    "stepped_chamfer_prism", "oblique_pyramid_frustum", "slotted_oblique_cylinder",
    "half_cylinder_boss", "hole_rib_bracket", "dovetail_multi_cut",
    "orthogonal_cylinder_intersect", "omitted_stroke_partial",
)


def _box(w, d, h, center):
    return f'cq.Workplane("XY").box({w}, {d}, {h}).translate({center!r})'


def _polygon(plane, points, depth):
    return f'cq.Workplane("{plane}").polyline({points!r}).close().extrude({depth})'


def _cylinder(radius, height, origin=(0, 0, 0), direction=(0, 0, 1)):
    return f"cq.Solid.makeCylinder({radius}, {height}, cq.Vector{origin!r}, cq.Vector{direction!r})"


def family_draft(family: str, rng: np.random.Generator) -> SolidDraftPayload:
    # Blind-100's solid grid has w=63–90, d=36–53, h=44–63 and q in (0,1).
    # The independent training grid lies outside all three input intervals.
    w, d, h = (int(rng.integers(a, b)) for a, b in ((118, 160), (23, 35), (77, 101)))
    q = round(float(rng.uniform(1.1, 1.9)), 3)
    base = _box(w, d, h, (0, 0, h / 2))
    if family == FAMILIES[0]:
        step, chamfer = round(w * q * .22, 2), round(h * q * .10, 2)
        tool = _polygon("XZ", [(w/2-chamfer, h), (w/2, h-chamfer), (w/2, h)], d+2)
        features = (f"return base.cut({_box(step+2, d+2, h, (w/2-step/2+1, 0, h))})"
                    f".cut({tool}.translate((-{step}, {d/2+1}, 0)))")
        # The chamfer lies at the upper corner of the high step.
        cues = "长方棱柱为基本体；右端挖阶梯，主视轮廓降一级；高台转角倒斜面，主视为短斜线，俯视为横跨全深的折棱。"
    elif family == FAMILIES[1]:
        top_w, top_d = round(w * q * .31, 2), round(d * q * .30, 2)
        base = (f'cq.Workplane("XY").rect({w}, {d}).workplane(offset={h})'
                f'.center({w*.16}, {d*.10}).rect({top_w}, {top_d}).loft()')
        features = f"return base.cut({_cylinder(d*.18, h+2, (w*.13, 0, -1))})"
        cues = "偏心矩形棱台为基本体；上下矩形不共轴，主左视两侧斜棱不对称；竖向通孔在俯视成圆，主左视成虚线。"
    elif family == FAMILIES[2]:
        r = round(w * .36, 2)
        base = f'cq.Workplane("XY").circle({r}).extrude({h})'
        slope = h * q * .20
        cut = _polygon("XZ", [(-r-2, h-slope), (r+2, h+2), (-r-2, h+2)], 2*r+4)
        slot = _box(2*r+4, d*.39, h, (0, d*.52, h*1.13))
        features = f"return base.cut({cut}.translate((0, {r+2}, 0))).cut({slot})"
        cues = "直立圆柱为基本体；斜截使主视上沿倾斜、左视截口为曲线；偏心槽贯穿柱顶，俯视为平行槽边。"
    elif family == FAMILIES[3]:
        r, boss = round(d * q, 2), round(d * .43, 2)
        base = (f'cq.Workplane("YZ").moveTo(-{r}, 0).threePointArc((0, {r}), ({r}, 0))'
                f'.close().extrude({w}).translate((-{w/2}, 0, 0))')
        pin = _cylinder(boss, r*1.55, (-w*.19, d*.15, 0))
        features = f"return base.union({pin})"
        cues = "卧式半圆柱为基本体，左视为半圆；偏置立圆凸台与弧面相贯，主视局部抬高，俯视圆周与相贯线相邻。"
    elif family == FAMILIES[4]:
        t, r, x = h*.17, d*.44, -w*.28
        base = _box(w, d, t, (0, 0, t/2))
        boss = _cylinder(r, h, (x, 0, 0))
        rib = _polygon("XZ", [(x, t-1), (w*.35, t-1), (x, h*.82)], d*.24)
        bore = _cylinder(r*.43, h+2, (x, 0, -1))
        recess = _cylinder(r*.74, h*.25, (x, 0, h*.81))
        features = (f"return base.union({boss}).union({rib}.translate((0, {d*.12}, 0)))"
                    f".cut({bore}).cut({recess})")
        cues = "底板与立圆凸台组合；侧肋在主视呈三角斜边；通孔及上端沉孔在俯视成同心圆，主左视虚线在沉孔底转折。"
    elif family == FAMILIES[5]:
        throat, floor = w*q*.10, w*q*.16
        cut = _polygon("XZ", [(-throat, h+2), (throat, h+2), (floor, h*.60), (-floor, h*.60)], d+2)
        pocket = _box(w*.23, d*.59, h*.42, (w*.41, 0, h*.23))
        features = f"return base.cut({cut}.translate((0, {d/2+1}, 0))).cut({pocket})"
        cues = "长方棱柱为基本体；顶开通长燕尾槽，主视槽底宽于口部，俯视窄口实线与槽底虚线平行；右端再挖矩形盲槽。"
    elif family == FAMILIES[6]:
        r = round(d*q*.78, 2)
        base = f'cq.Workplane("XY").circle({r}).extrude({h})'
        cross = _cylinder(r*.71, w, (-w/2, -r*.13, h*.57), (1, 0, 0))
        features = f"return base.union({cross})"
        cues = "立圆柱为基本体；偏心横圆柱与其正交相贯，左视圆与立柱轮廓叠合，主俯视出现两条相贯曲线。"
    elif family == FAMILIES[7]:
        bore = _cylinder(d*.26, h+2, (-w*.20, 0, -1))
        recess = _box(w*.28, d*.65, h*.31, (w*.47, 0, h*.73))
        features = f"return base.cut({bore}).cut({recess})"
        cues = "长方棱柱为基本体；左部竖通孔俯视为圆、主左视有成对虚线；右侧矩形挖口投影成凹阶，补齐视图漏线。"
    else:
        raise ValueError(f"Unknown solid family {family!r}")
    code = ("import cadquery as cq\n\n"
            f"def build_base_envelope():\n    return {base}\n\n"
            f"def apply_features(base):\n    {features}\n\n"
            "def build_model():\n    return apply_features(build_base_envelope())\n")
    return SolidDraftPayload(cadquery_code=code, feature_summary=cues)


def run_draft(draft: SolidDraftPayload, step_path: Path):
    guard = validate_cadquery_code(draft.cadquery_code)
    if not guard.ok:
        raise ValueError(f"Invalid CadQuery draft: {guard.violations}")
    result = run_sandbox(SandboxRequest(
        code=draft.cadquery_code, source_mode=draft.source_mode, assumptions=draft.assumptions,
        views=VIEWS, include_mesh=True, export_step_path=step_path,
    ))
    if result.status != SolveStatus.SOLVED or not result.mesh or result.validation["solid_count"] != 1:
        raise ValueError(f"{step_path.name}: {result.status.value} ({result.reason}) {result.stderr[-300:]}")
    return result


def projection_paths(projection: dict):
    curves = projection.get("curves")
    if curves:
        for curve in curves:
            dashed = curve.get("visibility") == "hidden" or curve.get("kind") == "dashed"
            yield curve["source_id"], np.asarray(curve["vertices"]), dashed, curve.get("edge_category")
    else:
        for i, line in enumerate(projection.get("lines", [])):
            yield str(i), np.asarray([line["start"], line["end"]]), line.get("kind") == "dashed", None


def _draw_path(image, points, dashed, width):
    if not dashed:
        cv2.polylines(image, [np.rint(points).astype(np.int32)], False, 28, width, cv2.LINE_AA)
        return
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    for start in np.arange(0, distances[-1], 12):
        end = min(start + 7, distances[-1])
        positions = np.r_[start, distances[(distances > start) & (distances < end)], end]
        segment = np.column_stack([np.interp(positions, distances, p) for p in points.T])
        cv2.polylines(image, [np.rint(segment).astype(np.int32)], False, 56, width, cv2.LINE_AA)


def render_problem(projections, bounds, rng, target, degraded, *, partial=False):
    size = (768, 704)
    canvas = np.full(size[::-1], 255, np.uint8)
    lower, upper = np.asarray(bounds).reshape(2, 3)
    center = (lower + upper) * .5
    scale = 258 / max(upper - lower)
    width = int(rng.integers(1, 4)) if degraded else 2
    centers = {"front": (200, 185), "top": (200, 518), "left": (559, 185)}
    regions, omitted = [], []
    matrix = np.eye(2, 3)
    if degraded:
        pivot = np.asarray(size) * .5
        matrix = cv2.getRotationMatrix2D(tuple(pivot), float(rng.uniform(-2, 2)), 1.0)
        matrix[:, :2] *= rng.uniform(.92, 1.15, size=2)
        matrix[:, 2] = pivot - matrix[:, :2] @ pivot

    for view, (cx, cy) in centers.items():
        u, v = project_world_point(center, view)
        frame = make_standard_frame((cx - u*scale, cy + v*scale), scale)
        paths = list(projection_paths(projections[view]))
        vertices = np.concatenate([points for _, points, _, _ in paths])
        limits = np.array([vertices.min(0), vertices.max(0)])
        absent = view == target and not partial
        if view == target and partial:
            interior = [key for key, points, dashed, category in paths
                        if dashed or (category != "outline" and not any(
                            np.allclose(points[:, axis], bound)
                            for axis in (0, 1) for bound in limits[:, axis]))]
            if not interior:
                raise ValueError("No interior edge available for partial view")
            count = min(len(interior), int(rng.integers(1, 4)))
            omitted = rng.choice(interior, size=count, replace=False).tolist()
        shown = []
        for key, points, dashed, _ in paths:
            if key in omitted or absent:
                continue
            pixels = np.asarray(frame.origin) + points * [frame.scale_x, frame.scale_y]
            _draw_path(canvas, pixels, dashed, width)
            shown.append(pixels)
        pixels = (np.concatenate(shown) if shown else
                  np.asarray(frame.origin) + vertices * [frame.scale_x, frame.scale_y])
        pixels = pixels @ matrix[:, :2].T + matrix[:, 2]
        lo = np.floor(pixels.min(0)).astype(int) - 4
        hi = np.ceil(pixels.max(0)).astype(int) + 5
        box = BBox(x=int(lo[0]), y=int(lo[1]), w=int(hi[0]-lo[0]), h=int(hi[1]-lo[1]))
        regions.append(ViewRegion(id=view, view=view, box=None if absent else box,
                                  target_box=box if view == target else None, is_target=view == target,
                                  ink_status="absent" if absent else "partial" if view == target else "present"))
    if degraded:
        canvas = cv2.warpAffine(canvas, matrix, size, borderValue=255)
        gradient = rng.uniform(5, 17) * np.linspace(0, 1, size[0])
        if rng.random() < .5:
            gradient = gradient[::-1]
        canvas = np.clip(canvas - gradient + rng.normal(0, 2.0, canvas.shape), 0, 255).astype(np.uint8)
    return canvas, regions, omitted


def save_problem(path: Path, image) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(encoded.tobytes())


def image_turn(text, captions):
    return "\n".join([text, *(f"{caption}\n<image>" for caption in captions)])


def loaded_problem(layout: ProblemViewLayout, gray) -> LoadedViewLayout:
    if gray is None or gray.shape != (layout.height, layout.width):
        raise ValueError(f"{layout.image} does not match its view layout")
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return LoadedViewLayout(layout=layout, gray=gray, foreground_mask=mask, clean_binary_mask=mask, view_crops={})


def export_row(folder, draft, result, rng, target, degraded, *, partial=False, guide=False, metadata=None):
    folder.mkdir(parents=True, exist_ok=True)
    problem = folder / "problem.png"
    step = folder / "model.step"
    mesh_path = folder / "mesh.json"
    projections = result.projections
    bounds = result.mesh["bounds"]
    lengths = np.subtract(bounds[3:], bounds[:3]).tolist()
    topology = topology_fingerprint(result.validation["face_count"], result.validation["volume"], lengths)
    x, y, z = (length / max(lengths) for length in lengths)
    draft = draft.model_copy(update={"feature_summary": f"外包络长深高比{x:.2f}∶{y:.2f}∶{z:.2f}。"
                                    + draft.feature_summary})
    if len(draft.feature_summary) > 150:
        raise ValueError("feature_summary exceeds 150 characters")
    canvas, regions, omitted = render_problem(projections, bounds, rng, target, degraded, partial=partial)
    save_problem(problem, canvas)
    mesh_path.write_text(json.dumps({key: result.mesh[key] for key in ("positions", "bounds")}, separators=(",", ":")),
                         encoding="utf-8")
    layout = ProblemViewLayout(image=artifact_ref(problem), width=canvas.shape[1], height=canvas.shape[0],
                               view_regions=regions)
    decision = RouteDecision(route="solid_orthographic", confidence=1,
                             given_views=[v for v in VIEWS if v != target or partial],
                             target_views=[target], partial_known_views=[target] if partial else [],
                             subtask_specs=[{"target_view": target, "description": "按第一角法补全视图中的实线与虚线。"}])
    system, user = build_solid_draft_prompts(decision, layout)
    images, captions = [artifact_ref(problem)], ["Original engineering drawing and question text"]
    for region in regions:
        if region.box is None:
            continue
        x, y, w, h = (getattr(region.box, key) for key in ("x", "y", "w", "h"))
        crop = folder / f"{region.view}.png"
        save_problem(crop, canvas[y:y+h, x:x+w])
        images.append(artifact_ref(crop))
        captions.append(f"{region.view} view crop ({w} x {h} px, width/height = {w/h:.3f})")
    guide_path = None
    if guide:
        try:
            from gongtu_v2.vision.guide_overlay import render_guide_overlay
        except ModuleNotFoundError as exc:
            if exc.name != "gongtu_v2.vision.guide_overlay":
                raise
        else:
            destination = folder / "guide.png"
            destination.write_bytes(render_guide_overlay(loaded_problem(layout, canvas),
                                                         partial_known_views=decision.partial_known_views))
            guide_path = artifact_ref(destination)
    return {
        "id": folder.name, **(metadata or {}), "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": image_turn(user, captions)},
            {"role": "assistant", "content": draft.model_dump_json()},
        ],
        "images": images, "problem_path": images[0], "step_path": artifact_ref(step),
        "mesh_path": artifact_ref(mesh_path), "guide_path": guide_path,
        "feature_summary": draft.feature_summary, "topology_fingerprint": topology,
        "layout": layout.model_dump(mode="json"), "decision": decision.model_dump(mode="json"),
        "scan_degraded": degraded, "omitted_edges": omitted, "gt_projections": projections,
        "solution": json.dumps({"mesh_path": artifact_ref(mesh_path), "gt_projections": projections},
                               separators=(",", ":")),
    }


def generate(out: Path, *, count: int, seed: int = TRAIN_SYNTH_SEED, guide_overlay: bool = False,
             heldout: HeldOutIndex | None = None, retain_rows: bool = True) -> list:
    if count < 1 or seed < 0 or seed == 20261203:
        raise ValueError("Use a positive count and a nonnegative seed distinct from Blind-100")
    schedule = np.random.default_rng([seed, TRAIN_NAMESPACE])
    scan_quota = set(schedule.permutation(count)[:round(.4 * count)].tolist())
    rows = []

    def samples():
        for i in range(count):
            family = FAMILIES[i % len(FAMILIES)]
            folder = out / f"a{i+1:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            for attempt in range(100):
                rng = np.random.default_rng([seed, TRAIN_NAMESPACE, i, attempt])
                target = str(rng.choice(VIEWS, p=(.25, .35, .40)))
                draft = family_draft(family, rng)
                result = run_draft(draft, folder / "model.step")
                row = export_row(folder, draft, result, rng, target, i in scan_quota,
                                 partial=family == FAMILIES[-1], guide=guide_overlay,
                                 metadata={"family": family, "source": "synthetic", "seed": seed,
                                           "seed_namespace": TRAIN_NAMESPACE})
                if heldout is None or not any(heldout.matches(folder / "problem.png",
                                                              row["topology_fingerprint"]).values()):
                    break
            else:
                raise ValueError(f"No leakage-free sample found for {folder.name}")
            if retain_rows:
                rows.append(row)
            yield row

    write_jsonl(out / "train.jsonl", samples())
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=TRAIN_SYNTH_SEED)
    parser.add_argument("--guide-overlay", action="store_true")
    parser.add_argument("--blind-dir", type=Path, default=Path("data/blind_100"))
    parser.add_argument("--final-exam", type=Path)
    args = parser.parse_args()
    heldout = HeldOutIndex(heldout_directories(args.blind_dir, args.final_exam))
    generate(args.out, count=args.count, seed=args.seed, guide_overlay=args.guide_overlay,
             heldout=heldout, retain_rows=False)
    print(f"CadQuery sandbox compiled {args.count}/{args.count} exported samples across {len(FAMILIES)} families. "
          f"Scan degraded: {round(.4 * args.count)}. Dataset: {args.out / 'train.jsonl'}")


if __name__ == "__main__":
    main()
