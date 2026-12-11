#!/usr/bin/env python3
"""Render already-solved 2D mechanical-drawing scenes. No geometry inference."""
import argparse
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

try:
    from .font_support import select_font, subset_truetype
except ImportError:
    from font_support import select_font, subset_truetype


STYLES = {
    "given": ("#202b33", 2.0, 1.0),
    "construction": ("#1489ad", 0.8, 0.50),
    "transfer": ("#c47a16", 1.0, 0.90),
    "solution": ("#d64337", 2.2, 1.0),
    "center": ("#73869a", 0.8, 0.85),
    "note": ("#374655", 1.0, 1.0),
}
MODES = {
    "full": frozenset(STYLES),
    "construction": frozenset(STYLES) - {"solution"},
    "answer": frozenset(("given", "solution", "center", "note")),
    "exercise": frozenset(("given", "center", "note")),
}
DASHES = {"visible": (), "hidden": (6, 4), "center": (12, 4, 2, 4)}
SVG_NS = "http://www.w3.org/2000/svg"
PX_TO_PT = 72 / 96


def _number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{label} must be a finite number within floating-point range")
    if positive and value <= 0:
        raise ValueError(f"{label} must be positive")
    return value


def _stage(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


def _string(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    if any(not (ord(c) in (9, 10, 13) or 0x20 <= ord(c) <= 0xD7FF
                or 0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF) for c in value):
        raise ValueError(f"{label} contains a character invalid in XML")


def _pair(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be [x, y]")
    for coord in value:
        _number(coord, label)


def validate(scene):
    """Validate the complete input, including elements later filtered out."""
    if not isinstance(scene, dict) or type(scene.get("version")) is not int or scene["version"] != 1:
        raise ValueError("scene.version must be 1")
    _string(scene.get("title"), "scene.title")
    _number(scene.get("width"), "scene.width", positive=True)
    _number(scene.get("height"), "scene.height", positive=True)
    if not isinstance(scene.get("elements"), list):
        raise ValueError("scene.elements must be a list")
    ids = set()
    for idx, element in enumerate(scene["elements"]):
        label = f"elements[{idx}]"
        if not isinstance(element, dict):
            raise ValueError(f"{label} must be an object")
        identifier = element.get("id")
        _string(identifier, f"{label}.id")
        if not identifier or re.search(r"\s", identifier) or identifier in ids:
            raise ValueError(f"{label}.id must be nonempty, unique, and contain no whitespace")
        ids.add(identifier)
        kind = element.get("type")
        if kind not in ("polyline", "circle", "text", "point"):
            raise ValueError(f"{label}.type is invalid")
        if not isinstance(element.get("layer"), str) or element["layer"] not in STYLES:
            raise ValueError(f"{label}.layer is invalid")
        if not isinstance(element.get("line_type", "visible"), str) or element.get("line_type", "visible") not in DASHES:
            raise ValueError(f"{label}.line_type is invalid")
        _stage(element.get("stage", 0), f"{label}.stage")
        if "width" in element:
            _number(element["width"], f"{label}.width", positive=True)
        if "opacity" in element:
            opacity = _number(element["opacity"], f"{label}.opacity")
            if not 0 <= opacity <= 1:
                raise ValueError(f"{label}.opacity must be between 0 and 1")
        if "color" in element and (not isinstance(element["color"], str)
                or not re.fullmatch(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?", element["color"])):
            raise ValueError(f"{label}.color must be #RGB or #RRGGBB; external paint URLs are not accepted")
        if kind == "polyline":
            points = element.get("points")
            if not isinstance(points, (list, tuple)) or len(points) < 2:
                raise ValueError(f"{label}.points needs at least two points")
            for point in points:
                _pair(point, f"{label}.points")
        elif kind == "circle":
            _pair(element.get("center"), f"{label}.center")
            _number(element.get("radius"), f"{label}.radius", positive=True)
        else:
            _pair(element.get("at"), f"{label}.at")
            if kind == "point":
                _number(element.get("radius", 3), f"{label}.radius", positive=True)
            else:
                _string(element.get("text"), f"{label}.text")
                _number(element.get("size", 16), f"{label}.size", positive=True)
                _number(element.get("rotation", 0), f"{label}.rotation")
                if element.get("anchor", "start") not in ("start", "middle", "end"):
                    raise ValueError(f"{label}.anchor is invalid")
                if type(element.get("bold", False)) is not bool:
                    raise ValueError(f"{label}.bold must be boolean")


def _style(element):
    color, width, opacity = STYLES[element["layer"]]
    line_type = element.get("line_type", "center" if element["layer"] == "center" else "visible")
    return (element.get("color", color), element.get("width", width),
            element.get("opacity", opacity), DASHES[line_type])


def _fmt(number):
    return format(number, ".12g")


def _svg(scene, elements, fonts):
    ET.register_namespace("", SVG_NS)
    def tag(name):
        return "{" + SVG_NS + "}" + name
    w, h = _fmt(scene["width"]), _fmt(scene["height"])
    root = ET.Element(tag("svg"), {"width": w, "height": h, "viewBox": f"0 0 {w} {h}",
                                  "preserveAspectRatio": "xMidYMid meet", "overflow": "hidden"})
    ET.SubElement(root, tag("title")).text = scene["title"]
    ET.SubElement(root, tag("rect"), {"x": "0", "y": "0", "width": w, "height": h, "fill": "#ffffff"})
    for element in elements:
        color, width, opacity, dashes = _style(element)
        kind = element["type"]
        attrs = {"id": element["id"], "opacity": _fmt(opacity)}
        if kind in ("polyline", "circle"):
            attrs.update({"fill": "none", "stroke": color, "stroke-width": _fmt(width),
                          "stroke-linecap": "butt", "stroke-linejoin": "round"})
            if dashes:
                attrs["stroke-dasharray"] = " ".join(map(_fmt, dashes))
            if kind == "polyline":
                attrs["points"] = " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in element["points"])
            else:
                attrs.update({"cx": _fmt(element["center"][0]), "cy": _fmt(element["center"][1]), "r": _fmt(element["radius"])})
            ET.SubElement(root, tag(kind), attrs)
        elif kind == "point":
            attrs.update({"cx": _fmt(element["at"][0]), "cy": _fmt(element["at"][1]),
                          "r": _fmt(element.get("radius", 3)), "fill": color})
            ET.SubElement(root, tag("circle"), attrs)
        else:
            x, y = element["at"]
            size, bold = element.get("size", 16), element.get("bold", False)
            family = fonts[bold].family if bold in fonts else "sans-serif"
            attrs.update({"x": _fmt(x), "y": _fmt(y), "fill": color, "font-size": _fmt(size),
                          "font-family": family + ", sans-serif", "font-weight": "bold" if bold else "normal",
                          "text-anchor": element.get("anchor", "start"), "dominant-baseline": "central"})
            if element.get("rotation", 0):
                attrs["transform"] = f"rotate({_fmt(element['rotation'])} {_fmt(x)} {_fmt(y)})"
            node = ET.SubElement(root, tag("text"), attrs)
            lines = element["text"].splitlines() or [""]
            if len(lines) == 1:
                node.text = lines[0]
            else:
                for idx, line in enumerate(lines):
                    line_y = y + (idx - (len(lines) - 1) / 2) * size * 1.2
                    ET.SubElement(node, tag("tspan"), {"x": _fmt(x), "y": _fmt(line_y)}).text = line
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _plot(scene, elements, fonts, font_text, temp_dir, formats, stem):
    try:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle
    except ImportError as exc:
        raise RuntimeError("PNG/PDF export needs matplotlib; install matplotlib, or export SVG only.") from exc
    font_paths = {bold: subset_truetype(source, font_text[bold], temp_dir, bold)
                  for bold, source in fonts.items()}
    with mpl.rc_context({"pdf.fonttype": 42, "pdf.use14corefonts": False,
                         "text.usetex": False, "lines.scale_dashes": False, "savefig.bbox": None}):
        fig = Figure(figsize=(scene["width"] / 96, scene["height"] / 96), dpi=96, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, scene["width"]), ylim=(scene["height"], 0))
        ax.set_axis_off()
        for idx, element in enumerate(elements):
            color, width, opacity, dashes = _style(element)
            style = {"color": color, "linewidth": width * PX_TO_PT, "alpha": opacity,
                     "linestyle": (0, tuple(v * PX_TO_PT for v in dashes)) if dashes else "solid",
                     "zorder": idx + 1}
            kind = element["type"]
            if kind == "polyline":
                xs, ys = zip(*element["points"])
                ax.add_line(Line2D(xs, ys, solid_capstyle="butt", dash_capstyle="butt", solid_joinstyle="round", **style))
            elif kind == "circle":
                ax.add_patch(Circle(element["center"], element["radius"], fill=False, **style))
            elif kind == "point":
                ax.add_patch(Circle(element["at"], element.get("radius", 3), facecolor=color,
                                    linewidth=0, alpha=opacity, zorder=idx + 1))
            else:
                font_path = font_paths.get(element.get("bold", False))
                prop = FontProperties(fname=str(font_path) if font_path else None,
                                      size=element.get("size", 16) * PX_TO_PT)
                ax.text(*element["at"], element["text"], fontproperties=prop,
                        ha={"start": "left", "middle": "center", "end": "right"}[element.get("anchor", "start")],
                        va="center", rotation=-element.get("rotation", 0), rotation_mode="anchor",
                        color=color, alpha=opacity, zorder=idx + 1, clip_on=True, parse_math=False, linespacing=1.2)
        for fmt in formats:
            metadata = {"Title": scene["title"], "Creator": "mechanical-drawing-tutor"} if fmt == "pdf" else None
            fig.savefig(Path(temp_dir) / (stem + "." + fmt), format=fmt, dpi=96,
                        facecolor="white", transparent=False, metadata=metadata)
        fig.clear()


def render(scene, out_prefix, mode="full", formats=("svg", "png", "pdf"), stage=None):
    """Return output paths; omit excluded layers completely, before serialization."""
    validate(scene)
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("mode must be full, construction, answer, or exercise")
    if stage is not None:
        _stage(stage, "stage")
    if not isinstance(formats, (list, tuple)) or not formats or any(f not in ("svg", "png", "pdf") for f in formats):
        raise ValueError("formats must be a nonempty sequence containing svg, png and/or pdf")
    formats = tuple(dict.fromkeys(formats))
    elements = [e for e in scene["elements"] if e["layer"] in MODES[mode]
                and (stage is None or e.get("stage", 0) <= stage)]
    font_text = {}
    for element in elements:
        if element["type"] == "text" and element["text"]:
            bold = element.get("bold", False)
            font_text[bold] = font_text.get(bold, "") + element["text"]
    fonts = {bold: select_font(text, bold) for bold, text in font_text.items()}
    prefix = Path(out_prefix)
    if not prefix.name:
        raise ValueError("out_prefix must have a filename component")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    targets = [Path(str(prefix) + "." + fmt) for fmt in formats]
    with tempfile.TemporaryDirectory(prefix=".mechanical-drawing-", dir=prefix.parent) as temp_dir:
        if "svg" in formats:
            (Path(temp_dir) / (prefix.name + ".svg")).write_bytes(_svg(scene, elements, fonts))
        other = tuple(f for f in formats if f != "svg")
        if other:
            _plot(scene, elements, fonts, font_text, temp_dir, other, prefix.name)
        for target in targets:
            (Path(temp_dir) / target.name).replace(target)
    return [str(p) for p in targets]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Version 1 scene JSON")
    parser.add_argument("--out", type=Path, required=True, help="Output prefix, without extension")
    parser.add_argument("--mode", choices=tuple(MODES), default="full")
    parser.add_argument("--formats", default="svg,png,pdf")
    parser.add_argument("--stage", type=int)
    args = parser.parse_args(argv)
    try:
        scene = json.loads(args.scene.read_text(encoding="utf-8"))
        paths = render(scene, args.out, mode=args.mode,
                       formats=tuple(f.strip() for f in args.formats.split(",")), stage=args.stage)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
