"""Gate training data against held-out images and normalized B-Reps."""

import argparse
import ast
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

PHASH_THRESHOLD = 6
OPTIONAL_BENCHMARKS = ("blind_18", "blind_100_v2")

# Construction annotations from synth_chinese_cad.family_draft and the
# descriptive-geometry/CAD models listed in Blind-18 tasks.json.
# Each row records primitives, Boolean operations, section profile and traits.
_SYNTH_CONSTRUCTIONS = {
    "stepped_chamfer_prism": ("rectangular_prism rectangular_prism oblique_plane", "cut cut", "polygonal", "step chamfer"),
    "oblique_pyramid_frustum": ("oblique_rectangular_frustum cylinder", "cut", "polygonal", "through_bore"),
    "slotted_oblique_cylinder": ("cylinder oblique_plane rectangular_prism", "cut cut", "elliptical", "through_slot"),
    "half_cylinder_boss": ("half_cylinder cylinder", "union", "semicircular", "cylinder_intersection"),
    "hole_rib_bracket": ("rectangular_prism cylinder triangular_prism cylinder cylinder",
                         "union union cut cut", "circular", "counterbore triangular_rib"),
    "dovetail_multi_cut": ("rectangular_prism trapezoidal_prism rectangular_prism",
                          "cut cut", "trapezoidal", "dovetail blind_pocket"),
    "orthogonal_cylinder_intersect": ("cylinder cylinder", "union", "circular", "orthogonal_cylinder_intersection"),
    "omitted_stroke_partial": ("rectangular_prism cylinder rectangular_prism", "cut cut", "circular", "through_bore recess"),
}

_BLIND_18_CONSTRUCTIONS = {
    "polyhedron_projection": ("triangular_pyramid", "", "triangular", ""),
    "line_through_point_transversal": ("line line point", "", "none", "transversal"),
    "plane_intersection": ("triangular_plane triangular_plane", "", "none", "plane_intersection"),
    "coplanar_completion": ("polygonal_plane", "", "polygonal", "coplanar_completion"),
    "equal_length_intersecting_lines": ("line line", "", "none", "equal_length line_intersection"),
    "equilateral_in_plane": ("triangular_plane", "", "equilateral", "vertical_plane"),
    "point_plane_distance": ("plane point", "", "none", "perpendicular_distance"),
    "cone_surface_projection": ("cone", "", "circular", "surface_projection"),
    "truncated_prism": ("rectangular_prism stepped_prism oblique_plane", "cut cut", "polygonal", "through_slot"),
    "truncated_pyramid": ("square_pyramid oblique_plane rectangular_prism", "cut cut", "polygonal", "platform_notch"),
    "truncated_cylinder": _SYNTH_CONSTRUCTIONS["slotted_oblique_cylinder"],
    "truncated_half_cylinder_boss": ("cylinder rectangular_prism rectangular_prism rectangular_prism oblique_plane",
                                    "intersect union cut cut", "semicircular", "slotted_boss oblique_section"),
    "cylinder_boss_bores": ("cylinder rectangular_prism cylinder cylinder", "union cut cut", "annular",
                           "through_bore radial_bore hollow"),
    "composite_dovetail_block": ("l_prism trapezoidal_prism rectangular_prism rectangular_prism cylinder",
                                 "union union cut cut", "trapezoidal", "dovetail aligned_ear_bores"),
    "composite_bracket": ("rectangular_prism rectangular_prism triangular_prism cylinder cylinder slot slot_loft",
                          "union union cut cut cut cut", "rounded_slot", "through_bore triangular_rib countersunk_slot"),
    "partial_missing_lines_front": ("rectangular_prism rectangular_prism rectangular_prism cylinder rectangular_prism rectangular_prism",
                                    "union union cut cut cut", "circular", "through_bore stepped_tower recess notch"),
    "partial_missing_lines_top": ("rectangular_prism rectangular_prism cylinder cylinder rectangular_prism rectangular_prism",
                                  "union cut cut cut cut", "circular", "through_bore blind_bore pocket opening"),
}


def _signature(primitives, boolean_ops, section_profile, traits):
    def token(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Construction signature tokens must be nonempty strings")
        return value.strip().casefold()

    def tokens(values):
        if isinstance(values, str) or not isinstance(values, Sequence):
            raise ValueError("Construction signature lists must be sequences of tokens")
        return tuple(sorted(map(token, values)))

    return tokens(primitives), tokens(boolean_ops), token(section_profile), tokens(traits)


def audit_family_signatures(candidates: Mapping[str, Mapping]) -> dict:
    """Compare candidate family IDs and structured construction signatures.

    Each candidate supplies primitives, boolean_ops and traits as token lists
    and section_profile as a token. Use an empty list for absent features and
    "none" for no section. Token order and case do not affect matching, but
    repeated primitives and operations do. The overlap count is the number of
    candidate families with an exact signature hit, regardless of their IDs.
    """
    root = Path(__file__).resolve().parents[1]
    source = root / "training/synth_chinese_cad.py"
    syntax = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    training_families = set(ast.literal_eval(next(
        node.value for node in syntax.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "FAMILIES" for target in node.targets)
    )))
    blind_families = {task["family"] for task in _records(root / "data/eval/blind_18/tasks.json")}
    known = defaultdict(list)
    for dataset, families, annotations in (
        ("synth_chinese_cad", training_families, _SYNTH_CONSTRUCTIONS),
        ("blind_18", blind_families, _BLIND_18_CONSTRUCTIONS),
    ):
        if families != annotations.keys():
            raise ValueError(f"{dataset} family catalog and construction annotations differ: "
                             f"{sorted(families ^ annotations.keys())}")
        for family in sorted(families):
            primitives, operations, profile, traits = annotations[family]
            key = _signature(primitives.split(), operations.split(), profile, traits.split())
            known[key].append(f"{dataset}/{family}")
    overlaps = {}
    for family, signature in sorted(candidates.items()):
        matches = known.get(_signature(**signature))
        if matches:
            overlaps[family] = sorted(matches)
    return {"overlap_count": len(overlaps), "overlaps": overlaps}


def image_phash(path: Path) -> int:
    """Use the same 64 DCT bits as the Blind-100 manifest."""
    with Image.open(path) as image:
        return _phash(np.asarray(image.convert("L")))


def _phash(gray: np.ndarray) -> int:
    thumbnail = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(thumbnail.astype(np.float32))[:8, :8].ravel()
    return int.from_bytes(np.packbits(low > np.median(low[1:])).tobytes(), "big")


def graphics_roi_phash(
    path: Path,
    *,
    image_to_rectified: np.ndarray | None = None,
    view_box: tuple[int, int, int, int] | None = None,
) -> int:
    """Hash drawing ink after excluding the page frame, margins and isolated text.

    For Tier B, pass the image-to-clean homography from the degradation
    metadata. The rectified canvas uses the input image dimensions. Use
    view_box=(left, top, right, bottom) in that canvas to select a single view.
    Hamming distances <= PHASH_THRESHOLD are collisions.
    """
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    if view_box is not None:
        left, top, right, bottom = view_box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("view_box must be a nonempty box in the rectified canvas")
    if image_to_rectified is not None:
        gray = cv2.warpPerspective(gray, np.asarray(image_to_rectified, dtype=np.float64),
                                   (width, height), borderValue=255)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    canvas = np.full((32, 32), 255, dtype=np.uint8)
    if gray.min() == gray.max():
        return _phash(canvas)

    # A frame is a thin, page-sized quadrilateral near the canvas edges.
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if w < 0.8 * width or h < 0.8 * height:
            continue
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.01 * perimeter, True)
        if len(corners) == 4 and cv2.isContourConvex(corners):
            frame = np.zeros_like(ink)
            cv2.drawContours(frame, [contour], -1, 255, thickness=cv2.FILLED)
            interior = cv2.erode(frame, np.ones((3, 3), dtype=np.uint8),
                                 iterations=max(1, round(0.015 * min(width, height))),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
            rim = cv2.subtract(frame, interior)
            if cv2.countNonZero(ink & rim) > 0.5 * perimeter:
                ink[rim != 0] = 0

    if view_box is not None:
        ink = ink[top:bottom, left:right]
        height, width = ink.shape

    # Glyphs outside the drawing do not extend its bounds. Long, thin
    # components (axes, dimension lines) can still anchor the drawing crop.
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    components = stats[1:]
    if not len(components):
        return _phash(canvas)
    x, y, w, h, _ = components.T
    anchors = ((w >= 0.04 * width) & (h >= 0.04 * height)
               | (w >= 0.10 * width) | (h >= 0.10 * height))
    if not anchors.any():
        anchors[:] = True
    crop = ink[y[anchors].min():(y + h)[anchors].max(), x[anchors].min():(x + w)[anchors].max()]
    # Preserve aspect ratio while removing differences in page size and offset.
    scale = 28 / max(crop.shape)
    size = tuple(max(1, round(length * scale)) for length in crop.shape[::-1])
    normalized = cv2.resize(255 - crop, size, interpolation=cv2.INTER_AREA)
    dx, dy = ((32 - length) // 2 for length in size)
    canvas[dy:dy + size[1], dx:dx + size[0]] = normalized
    return _phash(canvas)


def topology_fingerprint(face_count, volume, lengths) -> dict:
    longest = max(lengths)
    return {
        "face_count": face_count,
        "volume_ratio": round(volume / float(np.prod(lengths)), 8),
        "bbox_aspect_ratios": [round(length / longest, 8) for length in lengths],
    }


def _bins(fingerprint: dict) -> tuple[int, ...]:
    ratios = sorted(fingerprint["bbox_aspect_ratios"])
    if len(ratios) != 3 or not all(0 < x <= 1.000001 for x in ratios):
        raise ValueError(f"Invalid bbox aspect ratios: {ratios}")
    return tuple(round(value * 100) for value in (fingerprint["volume_ratio"], *ratios))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                prefix=f".{path.name}-", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def artifact_path(path: str, base: Path) -> Path:
    candidate = base / path
    return candidate if candidate.is_file() else Path(path)


def artifact_ref(path: Path) -> str:
    """Emit repo-relative paths for Swift, and absolute paths outside the workspace."""
    path = path.resolve()
    return (path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path).as_posix()


def _records(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, list) else data.get("tasks", data.get("samples", []))


def _heldout_asset(folder: Path, reference: str) -> Path:
    for base in (folder, *folder.parents):
        candidate = base / reference
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"{folder}: could not resolve {reference}")


class HeldOutIndex:
    def __init__(self, directories):
        self.hashes = []
        self.sha256_labels = defaultdict(list)
        self.topologies = defaultdict(list)
        self.coverage = {}
        for folder in dict.fromkeys(Path(directory).resolve() for directory in directories):
            if folder.name in OPTIONAL_BENCHMARKS and not folder.exists():
                continue
            self._load(folder)

    def _load(self, folder: Path) -> None:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        images = set()
        fingerprints_seen = set()
        image_labels = set()

        def add_image(label, path):
            self.hashes.append((label, image_phash(path)))
            self.sha256_labels[sha256(path.read_bytes()).hexdigest()].append(label)
            images.add(path.resolve())
            image_labels.add(label)

        def add_topology(label, fingerprint):
            key = (label, fingerprint["face_count"], _bins(fingerprint))
            if key not in fingerprints_seen:
                fingerprints_seen.add(key)
                self.topologies[key[1]].append((label, key[2]))

        for name in ("tasks.json", "manifest_meta.json", "manifest.json"):
            manifest = folder / name
            if not manifest.is_file():
                continue
            for task in _records(manifest):
                label = f"{folder.name}/{task.get('id', name)}"
                problem = task.get("problem_path") or task.get("image")
                if problem:
                    problem = _heldout_asset(folder, problem)
                    if problem not in images:
                        add_image(label, problem)
                else:
                    if task.get("problem_phash"):
                        self.hashes.append((label, int(task["problem_phash"], 16)))
                        image_labels.add(label)
                    if task.get("problem_sha256"):
                        self.sha256_labels[task["problem_sha256"].lower()].append(label)
                        image_labels.add(label)
                if task.get("topology_fingerprint"):
                    add_topology(label, task["topology_fingerprint"])
                elif task.get("ground_truth_path"):
                    ground = _heldout_asset(folder, task["ground_truth_path"])
                    fingerprint = json.loads(ground.read_text(encoding="utf-8-sig")).get("topology_fingerprint")
                    if fingerprint:
                        add_topology(label, fingerprint)
        for path in sorted(folder.rglob("problem.png")):
            if path.resolve() not in images:
                add_image(f"{folder.name}/{path.parent.name}", path)
        for path in sorted(folder.rglob("ground_truth.json")):
            fingerprint = json.loads(path.read_text(encoding="utf-8-sig")).get("topology_fingerprint")
            if fingerprint:
                add_topology(f"{folder.name}/{path.parent.name}", fingerprint)
        if not image_labels:
            raise ValueError(f"{folder} contains no held-out problem images or hashes")
        self.coverage[folder] = (len(image_labels), len(fingerprints_seen))

    def matches(self, problem: Path, topology: dict) -> dict:
        phash = image_phash(problem)
        bins = _bins(topology)
        image_matches = [label for label, held_hash in self.hashes
                         if (phash ^ held_hash).bit_count() <= PHASH_THRESHOLD]
        image_matches.extend(self.sha256_labels.get(sha256(problem.read_bytes()).hexdigest(), ()))
        return {
            "image": list(dict.fromkeys(image_matches)),
            # Same face count and at most one 0.01 bin in every other component.
            "topology": [label for label, held_bins in self.topologies[topology["face_count"]]
                         if all(abs(a - b) <= 1 for a, b in zip(bins, held_bins, strict=True))],
        }


def heldout_directories(blind_dir: Path, final_exam: Path | None = None) -> list[Path]:
    candidates = (blind_dir.parent / "final_exam", blind_dir / "eval" / "final_exam",
                  Path("data/eval/final_exam"), Path("final_exam"),
                  Path("../gongtu-agent/data/eval/final_exam"))
    exam = final_exam if final_exam is not None else next((p for p in candidates if p.is_dir()), None)
    directories = [blind_dir, exam] if exam is not None else [blind_dir]
    for relative in (Path("eval/blind_18"), Path("blind_100_v2")):
        for root in (blind_dir.parent, blind_dir, Path("data")):
            candidate = root / relative
            if candidate.is_dir():
                if all(candidate.resolve() != path.resolve() for path in directories):
                    directories.append(candidate)
                break
    return directories


def _scan_rows(rows, base, heldout):
    for row in rows:
        problem = row.get("problem_path") or row["images"][0]
        matches = heldout.matches(artifact_path(problem, base), row["topology_fingerprint"])
        checks = [name for name, hits in matches.items() if hits]
        if checks:
            yield row, {"id": row["id"], "checks": checks, **matches}
        else:
            yield row, None


def check_rows(rows, base: Path, directories) -> tuple[list, list]:
    clean, leaks = [], []
    for row, leak in _scan_rows(rows, base, HeldOutIndex(directories)):
        if leak is None:
            clean.append(row)
        else:
            leaks.append(leak)
    return clean, leaks


def _rebase_row(row: dict, base: Path) -> dict:
    for key in ("problem_path", "step_path", "mesh_path", "guide_path"):
        if row.get(key):
            row[key] = artifact_ref(artifact_path(row[key], base))
    row["images"] = [artifact_ref(artifact_path(path, base)) for path in row["images"]]
    if row.get("layout"):
        row["layout"]["image"] = row["images"][0]
    if row.get("solution") and row.get("mesh_path"):
        row["solution"] = json.dumps({"mesh_path": row["mesh_path"], "gt_projections": row["gt_projections"]})
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--blind-dir", type=Path, default=Path("data/blind_100"))
    parser.add_argument("--final-exam", type=Path)
    parser.add_argument("--filter-out", type=Path)
    args = parser.parse_args()
    base = args.train_jsonl.resolve().parent
    directories = heldout_directories(args.blind_dir, args.final_exam)
    index = HeldOutIndex(directories)
    if args.filter_out and args.filter_out.resolve() == args.train_jsonl.resolve():
        parser.error("--filter-out must point to a different file")
    relocated = args.filter_out is not None and args.filter_out.resolve().parent != base
    leaks = []
    clean = 0

    def filtered_rows():
        nonlocal clean
        for row, leak in _scan_rows(read_jsonl(args.train_jsonl), base, index):
            if leak is None:
                clean += 1
                yield _rebase_row(row, base) if relocated else row
            else:
                leaks.append(leak)

    if args.filter_out:
        write_jsonl(args.filter_out, filtered_rows())
    else:
        for _ in filtered_rows():
            pass
    print(f"Checked {clean + len(leaks)} samples against {', '.join(map(str, directories))}. "
          f"Leakage: {len(leaks)}. Clean: {clean}.")
    for folder, (images, topologies) in index.coverage.items():
        print(f"{folder.name}: {images} problem images, {topologies} B-Rep fingerprints")
    for leak in leaks:
        print(json.dumps(leak, ensure_ascii=False))
    return int(bool(leaks) and args.filter_out is None)


if __name__ == "__main__":
    raise SystemExit(main())
