#!/usr/bin/env python3
"""Export a solved BRep to STEP, read it back, and verify geometric invariants.

Optional backends: pythonocc-core (OCC.Core) or OCP. No geometry is inferred
from a picture here. Input shape coordinates are millimetres; proportional
reconstructions use nominal millimetres and require an explicit assumption.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
from pathlib import Path
import tempfile


_DEFAULT_RELATIVE_TOLERANCE = 1e-7


def _method(obj, name):
    return getattr(obj, name + "_s", None) or getattr(obj, name)


class Kernel:
    """Small compatibility adapter; never mixes OCC.Core and OCP shapes."""
    def __init__(self, backend="auto", shape=None):
        if backend not in ("auto", "pythonocc", "ocp"):
            raise ValueError("backend must be auto, pythonocc, or ocp")
        shape = getattr(shape, "wrapped", shape)
        module = type(shape).__module__ if shape is not None else ""
        inferred = "pythonocc" if module.startswith("OCC.") else "ocp" if module.startswith("OCP.") else None
        if inferred and backend != "auto" and inferred != backend:
            raise TypeError("OCC.Core and OCP shapes cannot be mixed; transfer using a verified STEP file")
        choices = [inferred] if inferred and backend == "auto" else ["pythonocc", "ocp"] if backend == "auto" else [backend]
        errors = []
        for choice in choices:
            try:
                prefix = "OCC.Core" if choice == "pythonocc" else "OCP"
                module_import = lambda name: importlib.import_module(prefix + "." + name)
                self.TopoDS = module_import("TopoDS")
                self.TopAbs = module_import("TopAbs")
                self.BRepCheck = module_import("BRepCheck")
                self.Bnd = module_import("Bnd")
                bounds = module_import("BRepBndLib")
                props = module_import("BRepGProp")
                self.bounds = getattr(bounds, "BRepBndLib", None) or getattr(bounds, "brepbndlib")
                self.props = getattr(props, "BRepGProp", None) or getattr(props, "brepgprop")
                self.GProp = module_import("GProp")
                self.STEP = module_import("STEPControl")
                self.Interface = module_import("Interface").Interface_Static
                self.IFSelect = module_import("IFSelect")
                self.TColStd = module_import("TColStd")
                self.backend, self.prefix = choice, prefix
                _method(self.STEP.STEPControl_Controller, "Init")()
                break
            except (ImportError, OSError, AttributeError) as exc:
                errors.append(f"{choice}: {exc}")
        else:
            raise RuntimeError("No working requested STEP backend. Install pythonocc-core (conda-forge), or use an available OCP backend. " + "; ".join(errors))
        if shape is not None and not isinstance(shape, self.TopoDS.TopoDS_Shape):
            raise TypeError("shape must be a TopoDS_Shape or a CadQuery Shape.wrapped")

    @contextmanager
    def millimetre_context(self, schema="AP214IS"):
        # OCCT exchange settings are process-global; calls must not run in threads.
        settings = {"xstep.cascade.unit": "MM", "write.step.unit": "MM", "write.step.schema": schema}
        old = {k: _method(self.Interface, "CVal")(k) for k in settings}
        try:
            for key, value in settings.items():
                if not _method(self.Interface, "SetCVal")(key, value):
                    raise RuntimeError(f"STEP backend cannot set {key}")
            yield
        finally:
            for key, value in old.items():
                if value:
                    _method(self.Interface, "SetCVal")(key, value)

    def metrics(self, shape, *, relative_tolerance=_DEFAULT_RELATIVE_TOLERANCE):
        shape = getattr(shape, "wrapped", shape)
        if not isinstance(shape, self.TopoDS.TopoDS_Shape):
            raise TypeError("shape does not belong to the selected STEP backend")
        if shape.IsNull() or not self.BRepCheck.BRepCheck_Analyzer(shape).IsValid():
            raise ValueError("shape must be a valid, non-null BRep")
        solids = []
        def visit(item):
            kind = item.ShapeType()
            if kind == self.TopAbs.TopAbs_SOLID:
                solids.append(item)
            elif kind in (self.TopAbs.TopAbs_COMPOUND, self.TopAbs.TopAbs_COMPSOLID):
                iterator = self.TopoDS.TopoDS_Iterator(item)
                while iterator.More():
                    visit(iterator.Value())
                    iterator.Next()
            else:
                raise ValueError("solid export rejects free shells, faces, wires, and edges")
        visit(shape)
        if not solids:
            raise ValueError("shape must contain at least one solid")
        # Keep each integral's error budget small compared with the tolerance
        # for comparing two independently integrated volumes.
        integration_budget = min(1e-6, relative_tolerance / 10)
        integrations = [("VolumeProperties", 1e-9, (True, False))]
        if integration_budget > 0:
            # Gauss-Kronrod can converge on trims where the first rule stalls.
            # Enable subdivision at B-spline spans introduced by STEP.
            integrations.append(("VolumePropertiesGK", integration_budget, (True, True)))
        volume = 0.0
        integration_epsilons = []
        integration_errors = []
        for solid in solids:
            for method, epsilon, flags in integrations:
                props = self.GProp.GProp_GProps()
                error = _method(self.props, method)(solid, props, epsilon, *flags)
                if not math.isfinite(error) or error < 0:
                    break
                mass = props.Mass()
                if not math.isfinite(mass) or mass <= 0:
                    raise ValueError("each solid must have positive finite oriented volume")
                if error <= min(epsilon, integration_budget):
                    break
            error_limit = min(epsilon, integration_budget)
            if not 0 <= error <= error_limit:
                raise RuntimeError(
                    "adaptive volume integration did not reach its requested accuracy "
                    f"(epsilon={epsilon:g}, error estimate={error:g}, limit={error_limit:g})"
                )
            volume += mass
            integration_epsilons.append(epsilon)
            integration_errors.append(error)
        if not math.isfinite(volume):
            raise ValueError("total solid volume must be finite")
        bounds = self.Bnd.Bnd_Box()
        _method(self.bounds, "AddOptimal")(shape, bounds, False, False)
        values = list(bounds.Get())
        if not all(math.isfinite(v) for v in values):
            raise ValueError("shape bounding box must be finite")
        return {"valid": True, "solid_count": len(solids), "volume_mm3": volume,
                "volume_integration_epsilon": max(integration_epsilons),
                "max_volume_integration_error_estimate": max(integration_errors),
                "bounds_mm": values, "size_mm": [values[i+3]-values[i] for i in range(3)]}

    def read(self, path, *, relative_tolerance=_DEFAULT_RELATIVE_TOLERANCE):
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(source)
        with self.millimetre_context():
            reader = self.STEP.STEPControl_Reader()
            if reader.ReadFile(str(source)) != self.IFSelect.IFSelect_RetDone:
                raise ValueError("STEP reader could not read the input file")
            lengths, angles, solids = (self.TColStd.TColStd_SequenceOfAsciiString() for _ in range(3))
            reader.FileUnits(lengths, angles, solids)
            source_units = [lengths.Value(i).ToCString() for i in range(1, lengths.Length()+1)]
            reader.SetSystemLengthUnit(1.0)
            if reader.TransferRoots() <= 0 or reader.NbShapes() <= 0:
                raise ValueError("STEP reader transferred no shapes")
            shape = reader.OneShape()
            self.metrics(shape, relative_tolerance=relative_tolerance)
        return shape, source_units

    def write(self, shape, path, schema):
        with self.millimetre_context(schema):
            writer = self.STEP.STEPControl_Writer()
            if writer.Transfer(shape, self.STEP.STEPControl_AsIs) != self.IFSelect.IFSelect_RetDone:
                raise RuntimeError("STEP shape transfer failed")
            if writer.Write(str(path)) != self.IFSelect.IFSelect_RetDone:
                raise RuntimeError("STEP file write failed")


def read_step(path, backend="auto"):
    """Read STEP in millimetres; return (backend-native shape, file length units)."""
    return Kernel(backend).read(path)


def inspect_step(path, backend="auto"):
    """Validate an existing STEP. This is an inspection, not a source comparison."""
    kernel = Kernel(backend)
    shape, units = kernel.read(path)
    return {"backend": kernel.backend, "file_length_units": units,
            "system_unit": "mm", **kernel.metrics(shape)}


def export_step(shape, out_path, *, backend="auto", source_mode="dimensioned",
                assumptions=None, expected_solids=1, schema="AP214IS",
                relative_tolerance=_DEFAULT_RELATIVE_TOLERANCE, length_tolerance_mm=1e-5, report_path=None):
    """Export + round-trip. Promote the output atomically only after validation.

    The report includes the largest accepted integration epsilon and error
    estimate for the source and readback shapes.

    Compare against the exact BRep used for projections, not a separately rebuilt
    shape. The caller records dimensional provenance; it is not inferred here.
    STEP keeps solid geometry, not an original CAD feature/history tree.
    """
    if source_mode not in ("dimensioned", "proportional"):
        raise ValueError("source_mode must be dimensioned or proportional")
    assumptions = [] if assumptions is None else assumptions
    if not isinstance(assumptions, list) or any(not isinstance(x, str) or not x.strip() for x in assumptions):
        raise ValueError("assumptions must be a list of nonempty strings")
    if source_mode == "proportional" and not assumptions:
        raise ValueError("proportional reconstruction requires an explicit scale/dimension assumption")
    if type(expected_solids) is not int or expected_solids < 1:
        raise ValueError("expected_solids must be a positive integer")
    if schema not in ("AP203", "AP214IS", "AP242DIS"):
        raise ValueError("schema must be AP203, AP214IS, or AP242DIS")
    for value in (relative_tolerance, length_tolerance_mm):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("comparison tolerances must be positive finite numbers")
    target = Path(out_path)
    if target.suffix.lower() not in (".step", ".stp"):
        raise ValueError("out_path must end with .step or .stp")
    report_target = Path(report_path) if report_path else target.with_suffix(target.suffix + ".validation.json")
    if report_target.resolve() == target.resolve():
        raise ValueError("validation report and STEP output paths must be different")
    raw = getattr(shape, "wrapped", shape)
    kernel = Kernel(backend, raw)
    before = kernel.metrics(raw, relative_tolerance=relative_tolerance)
    if before["solid_count"] != expected_solids:
        raise ValueError(f"expected {expected_solids} solids, got {before['solid_count']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".step-validate-", dir=target.parent) as temporary:
        candidate = Path(temporary) / target.name
        kernel.write(raw, candidate, schema)
        reread, file_units = kernel.read(candidate, relative_tolerance=relative_tolerance)
        after = kernel.metrics(reread, relative_tolerance=relative_tolerance)
        bbox_error = max(abs(a-b) for a, b in zip(before["bounds_mm"], after["bounds_mm"]))
        volume_error = abs(after["volume_mm3"]-before["volume_mm3"])
        volume_relative_error = volume_error / before["volume_mm3"]
        checks = {
            "valid_solid_brep": after["valid"],
            "solid_count_preserved": before["solid_count"] == after["solid_count"],
            "volume_preserved": volume_relative_error <= relative_tolerance,
            "bounds_preserved": bbox_error <= length_tolerance_mm,
            "millimetre_file_units": bool(file_units) and all(u.lower() in ("mm", "millimetre", "millimeter") for u in file_units),
        }
        if not all(checks.values()):
            raise RuntimeError(f"STEP round-trip failed: {checks}; bounds error={bbox_error:g}, volume relative error={volume_relative_error:g}")
        data = candidate.read_bytes()
        report = {"version": 1, "status": "passed", "backend": kernel.backend,
                  "file_name": target.name, "sha256": hashlib.sha256(data).hexdigest(),
                  "byte_count": len(data), "schema": schema, "system_unit": "mm",
                  "file_length_units": file_units, "source_mode": source_mode,
                  "assumptions": assumptions, "before": before, "after": after,
                  "checks": checks, "bbox_max_error_mm": bbox_error,
                  "volume_relative_error": volume_relative_error,
                  "tolerances": {"relative_volume": relative_tolerance, "bounds_mm": length_tolerance_mm},
                  "scope": "BRep round-trip invariants; dimensional correctness and projection matching still require comparison to the problem."}
        serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        candidate.replace(target)
        # Report may be on another filesystem; its parent-local temporary keeps
        # this write atomic without assuming a shared mount with the STEP file.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", dir=report_target.parent, delete=False) as handle:
            temp_report = Path(handle.name)
            handle.write(serialized)
        try:
            temp_report.replace(report_target)
        finally:
            temp_report.unlink(missing_ok=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Existing solved STEP to inspect or re-export; read in mm")
    parser.add_argument("--out", type=Path, help="Validated STEP output; omit for read-only inspection")
    parser.add_argument("--report", type=Path, help="JSON validation/inspection report")
    parser.add_argument("--backend", choices=("auto", "pythonocc", "ocp"), default="auto")
    parser.add_argument("--source-mode", choices=("dimensioned", "proportional"), default="dimensioned")
    parser.add_argument("--assumption", action="append", default=[])
    parser.add_argument("--expected-solids", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        kernel = Kernel(args.backend)
        shape, units = kernel.read(args.input)
        if args.out:
            report = export_step(shape, args.out, backend=kernel.backend, source_mode=args.source_mode,
                                 assumptions=args.assumption, expected_solids=args.expected_solids, report_path=args.report)
        else:
            metrics = kernel.metrics(shape)
            if metrics["solid_count"] != args.expected_solids:
                raise ValueError("imported solid count does not match --expected-solids")
            report = {"version": 1, "status": "inspected", "backend": kernel.backend,
                      "file_length_units": units, "system_unit": "mm", **metrics}
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
