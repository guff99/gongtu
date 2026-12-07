"""Gate training data against held-out images and normalized B-Reps."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

PHASH_THRESHOLD = 6


def image_phash(path: Path) -> int:
    """Use the same 64 DCT bits as the Blind-100 manifest."""
    with Image.open(path) as image:
        thumbnail = cv2.resize(np.asarray(image.convert("L")), (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(thumbnail.astype(np.float32))[:8, :8].ravel()
    return int.from_bytes(np.packbits(low > np.median(low[1:])).tobytes(), "big")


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
        self.topologies = defaultdict(list)
        self.coverage = {}
        for folder in dict.fromkeys(map(Path.resolve, directories)):
            self._load(folder)

    def _load(self, folder: Path) -> None:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        images = set()
        fingerprints_seen = set()
        hash_count_before = len(self.hashes)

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
                        self.hashes.append((label, image_phash(problem)))
                        images.add(problem)
                elif task.get("problem_phash"):
                    self.hashes.append((label, int(task["problem_phash"], 16)))
                if task.get("topology_fingerprint"):
                    add_topology(label, task["topology_fingerprint"])
                elif task.get("ground_truth_path"):
                    ground = _heldout_asset(folder, task["ground_truth_path"])
                    fingerprint = json.loads(ground.read_text(encoding="utf-8-sig")).get("topology_fingerprint")
                    if fingerprint:
                        add_topology(label, fingerprint)
        for path in sorted(folder.rglob("problem.png")):
            if path.resolve() not in images:
                self.hashes.append((f"{folder.name}/{path.parent.name}", image_phash(path)))
        for path in sorted(folder.rglob("ground_truth.json")):
            fingerprint = json.loads(path.read_text(encoding="utf-8-sig")).get("topology_fingerprint")
            if fingerprint:
                add_topology(f"{folder.name}/{path.parent.name}", fingerprint)
        image_count = len(self.hashes) - hash_count_before
        if not image_count:
            raise ValueError(f"{folder} contains no held-out problem images or hashes")
        self.coverage[folder] = (image_count, len(fingerprints_seen))

    def matches(self, problem: Path, topology: dict) -> dict:
        phash = image_phash(problem)
        bins = _bins(topology)
        return {
            "image": [label for label, held_hash in self.hashes
                      if (phash ^ held_hash).bit_count() <= PHASH_THRESHOLD],
            # Same face count and at most one 0.01 bin in every other component.
            "topology": [label for label, held_bins in self.topologies[topology["face_count"]]
                         if all(abs(a - b) <= 1 for a, b in zip(bins, held_bins, strict=True))],
        }


def heldout_directories(blind_dir: Path, final_exam: Path | None = None) -> list[Path]:
    candidates = (blind_dir.parent / "final_exam", blind_dir / "eval" / "final_exam",
                  Path("data/eval/final_exam"), Path("final_exam"),
                  Path("../gongtu-agent/data/eval/final_exam"))
    exam = final_exam if final_exam is not None else next((p for p in candidates if p.is_dir()), None)
    return [blind_dir, exam] if exam is not None else [blind_dir]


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
