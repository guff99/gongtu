"""System-font discovery and temporary TrueType subsets; no bundled fonts.

SVG font selection uses only the Python standard library. Raster/PDF export
additionally uses fontTools to convert CFF outlines to quadratic TrueType.
"""
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess


@dataclass(frozen=True)
class FontSource:
    path: str
    index: int
    family: str


def _uint(data, offset, size=2):
    return struct.unpack_from(">H" if size == 2 else ">I", data, offset)[0]


@lru_cache(maxsize=128)
def _font_tables(path, index):
    """Read just cmap/name, including TTC faces, without importing fontTools."""
    with open(path, "rb") as stream:
        header = stream.read(12)
        offset = 0
        if header[:4] == b"ttcf":
            count = _uint(header, 8, 4)
            if not 0 <= index < count:
                raise ValueError("Font collection index is out of range")
            stream.seek(12 + index * 4)
            offset = _uint(stream.read(4), 0, 4)
        elif index:
            raise ValueError("A standalone font only has index 0")
        stream.seek(offset)
        header = stream.read(12)
        records = stream.read(16 * _uint(header, 4))
        tables = {}
        for at in range(0, len(records), 16):
            tag, _, start, length = struct.unpack_from(">4sIII", records, at)
            if tag in (b"cmap", b"name"):
                stream.seek(start)
                tables[tag] = stream.read(length)
    if b"cmap" not in tables:
        raise ValueError("Font has no Unicode character map")
    return tables


def _family_name(path, index):
    data = _font_tables(path, index).get(b"name", b"")
    candidates = []
    if data:
        count, base = _uint(data, 2), _uint(data, 4)
        for at in range(6, 6 + 12 * count, 12):
            platform, _, language, name_id, size, start = struct.unpack_from(">6H", data, at)
            if name_id not in (1, 16):
                continue
            raw = data[base + start:base + start + size]
            try:
                name = raw.decode("utf-16-be" if platform in (0, 3) else "mac_roman")
                candidates.append(((name_id == 16, language in (0x0409, 0x0804)), name))
            except UnicodeError:
                pass
    return max(candidates)[1] if candidates else Path(path).stem


def _has_codepoint(cmap, codepoint):
    # Unicode cmap formats 4, 12 and 13 cover contemporary TTF/OTF/CJK fonts.
    for i in range(_uint(cmap, 2)):
        platform, encoding, start = struct.unpack_from(">HHI", cmap, 4 + i * 8)
        if platform != 0 and not (platform == 3 and encoding in (1, 10)):
            continue
        fmt = _uint(cmap, start)
        if fmt in (12, 13):
            lo, hi = 0, _uint(cmap, start + 12, 4)
            while lo < hi:
                mid = (lo + hi) // 2
                first, last, glyph = struct.unpack_from(">III", cmap, start + 16 + 12 * mid)
                if codepoint < first:
                    hi = mid
                elif codepoint > last:
                    lo = mid + 1
                else:
                    return bool(glyph if fmt == 13 else glyph + codepoint - first)
        elif fmt == 4 and codepoint <= 0xFFFF:
            count = _uint(cmap, start + 6) // 2
            ends = struct.unpack_from(">" + "H" * count, cmap, start + 14)
            idx = bisect_left(ends, codepoint)
            if idx >= count:
                continue
            first = _uint(cmap, start + 16 + 2 * count + 2 * idx)
            if codepoint < first:
                continue
            delta = _uint(cmap, start + 16 + 4 * count + 2 * idx)
            range_at = start + 16 + 6 * count + 2 * idx
            offset = _uint(cmap, range_at)
            glyph = _uint(cmap, range_at + offset + 2 * (codepoint - first)) if offset else codepoint
            if offset and glyph == 0:
                continue
            if (glyph + delta) & 0xFFFF:
                return True
    return False


def _font_candidates(bold):
    override = os.environ.get("MECHANICAL_DRAWING_FONT_BOLD" if bold else "MECHANICAL_DRAWING_FONT")
    if bold and not override:
        override = os.environ.get("MECHANICAL_DRAWING_FONT")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise ValueError(f"Font file does not exist: {path}")
        index = int(os.environ.get("MECHANICAL_DRAWING_FONT_INDEX", "0"))
        yield str(path), index, ""
        return
    if shutil.which("fc-match"):
        result = subprocess.run(
            ["fc-match", "-s", "-f", "%{file}\t%{index}\t%{family}\n",
             "Noto Sans CJK SC:weight=" + ("bold" if bold else "regular")],
            capture_output=True, text=True, check=False,
        )
        for row in result.stdout.splitlines():
            parts = row.split("\t")
            if len(parts) == 3:
                yield parts[0], int(parts[1]) & 0xFFFF, parts[2].split(",")[0]
    # Portable fallback when fontconfig is absent or its fallback list is short.
    roots = [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
             Path.home() / ".local/share/fonts", Path.home() / ".fonts",
             Path("/Library/Fonts"), Path("/System/Library/Fonts"),
             Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"]
    paths = {p for root in roots if root.is_dir() for p in root.rglob("*")
             if p.suffix.lower() in (".ttf", ".otf", ".ttc", ".otc")}
    for path in sorted(paths, key=lambda p: ("noto" not in p.name.lower(), str(p))):
        with path.open("rb") as stream:
            header = stream.read(12)
        count = _uint(header, 8, 4) if header[:4] == b"ttcf" else 1
        for index in range(count):
            yield str(path), index, ""


def select_font(text, bold=False):
    """Choose one installed face covering every used character or fail clearly."""
    codepoints = tuple(sorted({ord(c) for c in text if c not in "\r\n\t"}))
    seen = set()
    best_missing = set(codepoints)
    for path, index, family in _font_candidates(bold):
        if (path, index) in seen:
            continue
        seen.add((path, index))
        try:
            cmap = _font_tables(path, index)[b"cmap"]
            missing = {cp for cp in codepoints if not _has_codepoint(cmap, cp)}
            if not missing:
                return FontSource(path, index, family or _family_name(path, index))
            if len(missing) < len(best_missing):
                best_missing = missing
        except (OSError, ValueError, struct.error):
            continue
    sample = ", ".join(f"U+{cp:04X}" for cp in sorted(best_missing)[:8])
    raise ValueError("No installed font covers the text; missing glyphs: " + sample
                     + ". Install a suitable font (for Chinese: Noto Sans CJK SC), "
                       "or set MECHANICAL_DRAWING_FONT to a font file.")


def subset_truetype(source, text, cache_dir, bold=False):
    """Build only used glyphs, including CFF-to-glyf conversion for PDF Type 42."""
    try:
        from fontTools.fontBuilder import FontBuilder
        from fontTools.pens.cu2quPen import Cu2QuPen
        from fontTools.pens.recordingPen import DecomposingRecordingPen
        from fontTools.pens.ttGlyphPen import TTGlyphPen
        from fontTools.ttLib import TTFont
    except ImportError as exc:
        raise RuntimeError("PNG/PDF text needs fontTools; install fonttools, or export SVG only.") from exc
    # Matplotlib measures "lp" for line height even when these letters are absent.
    codepoints = sorted({ord(c) for c in text + "lp " if c not in "\r\n\t"})
    stamp = Path(source.path).stat()
    digest = hashlib.sha256(repr((source, stamp.st_mtime_ns, stamp.st_size, codepoints, bold)).encode()).hexdigest()[:20]
    target = Path(cache_dir) / ("MechanicalDrawing-" + digest + ".ttf")
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    font = TTFont(source.path, fontNumber=source.index)
    try:
        cmap = font.getBestCmap()
        missing = [cp for cp in codepoints if cp not in cmap]
        if missing:
            raise ValueError("Font glyphs are unavailable in its best Unicode map: " + repr(missing))
        glyph_set = font.getGlyphSet()
        order = [".notdef"] + sorted({cmap[cp] for cp in codepoints} - {".notdef"})
        units = font["head"].unitsPerEm
        glyphs = {}
        for name in order:
            recording = DecomposingRecordingPen(glyph_set)
            glyph_set[name].draw(recording)
            pen = TTGlyphPen(None)
            recording.replay(Cu2QuPen(pen, max_err=units / 1000,
                                      reverse_direction="CFF " in font or "CFF2" in font))
            glyphs[name] = pen.glyph()
        builder = FontBuilder(units, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap({cp: cmap[cp] for cp in codepoints})
        builder.setupGlyf(glyphs)
        builder.setupHorizontalMetrics({name: font["hmtx"][name] for name in order})
        ascent, descent = font["hhea"].ascent, font["hhea"].descent
        builder.setupHorizontalHeader(ascent=ascent, descent=descent)
        name = "MechanicalDrawing" + digest
        style = "Bold" if bold else "Regular"
        builder.setupNameTable({"familyName": name, "styleName": style,
                               "uniqueFontIdentifier": name + style,
                               "fullName": name + " " + style, "psName": name + "-" + style})
        builder.setupOS2(sTypoAscender=ascent, sTypoDescender=descent,
                         usWinAscent=max(0, ascent), usWinDescent=max(0, -descent),
                         usWeightClass=700 if bold else 400, fsSelection=32 if bold else 64)
        builder.setupPost()
        builder.font["head"].macStyle = 1 if bold else 0
        builder.save(str(target))
    finally:
        font.close()
    return target
