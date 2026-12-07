"""Circle, circular arc, and ellipse detection for engineering drawings (P1).

Extracts structured curved primitives from a binarized line drawing:
1. Suppresses horizontal text runs (including wrapped continuation lines) and
   tiny isolated markers without assuming fixed banner coordinates.
2. Computes a 1-px skeleton via fast Zhang-Suen thinning on a bounded working
   grid, severs branch junctions (T/X crossings with axes, chords, or tangent
   walls), traces ordered 1D chains, splits sharp corners, and discards
   straight linear chains.
3. Fits circles (algebraic least squares) and ellipses (direct conic fit),
   merges fragmented arcs belonging to the same circle or ellipse, and refines
   parameters against full-resolution stroke centerlines.
4. Verifies ink coverage, angular span, sagitta, radial/geometric residual,
   non-straightness, and ink-ownership NMS before assigning ``view_id``.

Angle convention: standard image/OpenCV screen angles in degrees via
``atan2(y - cy, x - cx)`` mapped to ``[0, 360)`` for ``start_angle_deg`` with
``end_angle_deg = start_angle_deg + span_deg`` (``0.0``..``360.0`` for full
closed circles/ellipses; 0° = +x right, 90° = +y down, 180° = -x left,
270° = -y up).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from gongtu_v2.contracts import ViewRegion

DEFAULT_ARC_PARAMS: dict = {
    "min_radius_px": None,
    "max_radius_px": None,
    "min_arc_span_deg": 55.0,
    "min_local_coverage": 0.78,
    "full_circle_span_deg": 330.0,
    "full_circle_coverage": 0.78,
    "max_residual_px": 2.4,
    "max_p90_residual_px": 4.0,
    "max_gap_deg": 15,
    "min_sagitta_px": 6.0,
    "ellipse_aspect_threshold": 0.92,
    "ellipse_min_aspect": 0.22,
    "ellipse_promotion_residual_px": 1.4,
    "corner_angle_deg": 35.0,
    "straight_tol_px": 2.5,
    "suppress_text": True,
    "downsample_max_dim": 720,
    "max_arcs": 64,
}


# ------------------------------------------------------- Zhang-Suen 8-nbr LUTs

def _build_luts():
    """Precompute 8-neighborhood transition count and Zhang-Suen deletion LUTs."""
    trans = np.zeros(256, dtype=np.uint8)
    del1 = np.zeros(256, dtype=np.bool_)
    del2 = np.zeros(256, dtype=np.bool_)
    for mask in range(256):
        bits = [(mask >> i) & 1 for i in range(8)]  # P2(N),P3(NE)..P9(NW)
        cnt = sum(bits)
        tr = sum(1 for i in range(8) if bits[i] == 0 and bits[(i + 1) % 8] == 1)
        trans[mask] = tr
        p2, _p3, p4, _p5, p6, _p7, p8, _p9 = bits
        if 2 <= cnt <= 6 and tr == 1:
            if (p2 * p4 * p6 == 0) and (p4 * p6 * p8 == 0):
                del1[mask] = True
            if (p2 * p4 * p8 == 0) and (p2 * p6 * p8 == 0):
                del2[mask] = True
    return trans, del1, del2


_TRANS_LUT, _DEL1_LUT, _DEL2_LUT = _build_luts()
_BIT_KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.uint16)
_NBR8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_ANGLES_RAD = np.deg2rad(np.arange(360, dtype=np.float64))
_COS_A = np.cos(_ANGLES_RAD)
_SIN_A = np.sin(_ANGLES_RAD)


def _neighbor_code(img01: np.ndarray) -> np.ndarray:
    return cv2.filter2D(img01, cv2.CV_16U, _BIT_KERNEL, borderType=cv2.BORDER_CONSTANT)


def _thin_zhang_suen(bw01: np.ndarray, max_iter: int = 12) -> np.ndarray:
    img = bw01.copy()
    for _ in range(max_iter):
        changed = False
        code = _neighbor_code(img)
        rem1 = (img > 0) & _DEL1_LUT[code]
        if rem1.any():
            img[rem1] = 0
            changed = True
        code = _neighbor_code(img)
        rem2 = (img > 0) & _DEL2_LUT[code]
        if rem2.any():
            img[rem2] = 0
            changed = True
        if not changed:
            break
    return img


# ------------------------------------------------------- Text & noise cleanup

def _suppress_text_lines(binary: np.ndarray) -> np.ndarray:
    """Mask out horizontal text rows (>=4 small glyphs) and wrapped short lines."""
    height, width = binary.shape
    scale = min(height, width)
    max_char = max(24, int(round(scale * 0.065)))
    min_char = max(5, int(round(scale * 0.006)))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    small = []
    for lbl in range(1, count):
        x, y, w, h, _area = (int(v) for v in stats[lbl])
        if min_char <= max(w, h) <= max_char and min(w, h) <= max_char:
            small.append((lbl, x, y, w, h, float(centroids[lbl][0]), float(centroids[lbl][1])))
    if len(small) < 4:
        return binary

    small.sort(key=lambda row: (row[6], row[5]))
    used = [False] * len(small)
    text_bands: list[tuple[int, int, int, int, float]] = []
    drop_labels: set[int] = set()

    for i in range(len(small)):
        if used[i]:
            continue
        used[i] = True
        group = [i]
        changed = True
        while changed:
            changed = False
            for j in range(len(small)):
                if used[j]:
                    continue
                _l2, x2, y2, w2, h2, _cx2, cy2 = small[j]
                for g in group:
                    _l1, x1, y1, w1, h1, _cx1, cy1 = small[g]
                    ref_h = max(h1, h2, 12)
                    if abs(cy1 - cy2) <= ref_h * 0.75:
                        gap_x = max(x1, x2) - min(x1 + w1, x2 + w2)
                        if gap_x <= ref_h * 2.2:
                            used[j] = True
                            group.append(j)
                            changed = True
                            break
        if len(group) >= 4:
            xs0 = min(small[g][1] for g in group)
            xs1 = max(small[g][1] + small[g][3] for g in group)
            ys0 = min(small[g][2] for g in group)
            ys1 = max(small[g][2] + small[g][4] for g in group)
            band_h = max(12.0, float(ys1 - ys0))
            if (xs1 - xs0) >= band_h * 2.0:
                text_bands.append((xs0, ys0, xs1, ys1, band_h))
                for g in group:
                    drop_labels.add(small[g][0])

    # Also remove short wrapped continuation lines (e.g. "分）") directly below/above a text row.
    if text_bands:
        for lbl, x, y, w, h, cx, cy in small:
            if lbl in drop_labels:
                continue
            for xs0, ys0, xs1, ys1, band_h in text_bands:
                if xs0 - band_h <= cx <= xs1 + band_h:
                    if ys1 - band_h * 0.2 <= cy <= ys1 + band_h * 2.2:
                        drop_labels.add(lbl)
                        break

    if not drop_labels:
        return binary
    out = binary.copy()
    out[np.isin(labels, list(drop_labels))] = 0
    return out


# ------------------------------------------------------- Chain extraction

def _trace_ordered_chains(skel01: np.ndarray, min_len: int) -> list[np.ndarray]:
    """Break skeleton at T/X branch points and trace ordered 1D pixel chains."""
    code = _neighbor_code(skel01)
    branch = (skel01 > 0) & (_TRANS_LUT[code] >= 3)
    if branch.any():
        b_dil = cv2.dilate(branch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        work = ((skel01 > 0) & (~b_dil)).astype(np.uint8)
    else:
        work = (skel01 > 0).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    chains: list[np.ndarray] = []
    for lbl in range(1, count):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_len:
            continue
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sub = labels[y0:y0 + h, x0:x0 + w] == lbl
        ys, xs = np.nonzero(sub)
        pts_set = set(zip(xs.tolist(), ys.tolist()))
        adj = {
            (px, py): [
                (px + dx, py + dy)
                for dx, dy in _NBR8
                if (px + dx, py + dy) in pts_set
            ]
            for px, py in pts_set
        }
        endpoints = [p for p, nb in adj.items() if len(nb) == 1]
        start = endpoints[0] if endpoints else next(iter(pts_set))
        ordered = [start]
        visited = {start}
        curr = start
        while True:
            nxt = [q for q in adj[curr] if q not in visited]
            if not nxt:
                break
            if len(nxt) > 1:
                nxt.sort(key=lambda q: abs(q[0] - curr[0]) + abs(q[1] - curr[1]))
            curr = nxt[0]
            visited.add(curr)
            ordered.append(curr)
        if len(ordered) >= min_len:
            arr = np.asarray(ordered, dtype=np.float64)
            arr[:, 0] += x0
            arr[:, 1] += y0
            chains.append(arr)
    return chains


def _split_corners(
    chain: np.ndarray, k: int, angle_thr_deg: float, min_len: int
) -> list[np.ndarray]:
    n = len(chain)
    if n < 2 * k + 4:
        return [chain]
    v1 = chain[k:n - k] - chain[0:n - 2 * k]
    v2 = chain[2 * k:n] - chain[k:n - k]
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    cos_a = np.clip(np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, 1e-9), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_a))
    splits: list[int] = []
    i = 0
    while i < len(ang):
        if ang[i] >= angle_thr_deg:
            j = i
            while j < len(ang) and ang[j] >= angle_thr_deg:
                j += 1
            splits.append(i + int(np.argmax(ang[i:j])) + k)
            i = j
        else:
            i += 1
    if not splits:
        return [chain]
    out: list[np.ndarray] = []
    prev = 0
    for sp in splits:
        if sp - prev >= min_len:
            out.append(chain[prev:sp])
        prev = sp + 1
    if n - prev >= min_len:
        out.append(chain[prev:])
    return out


def _is_straight_chain(pts: np.ndarray, tol_px: float) -> bool:
    if len(pts) < 5:
        return True
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return True
    _eigvals, eigvecs = np.linalg.eigh(cov)
    perp = np.abs(centered @ eigvecs[:, 0])
    span = float(np.ptp(centered @ eigvecs[:, 1]))
    max_dev = float(perp.max())
    if max_dev <= tol_px:
        return True
    if span > 1e-6 and max_dev / span < 0.035 and max_dev < tol_px * 1.5:
        return True
    return False


# ------------------------------------------------------- Geometric fitting

def _fit_circle(pts: np.ndarray):
    """Centered algebraic circle fit returning (cx, cy, r, rms, p90)."""
    if len(pts) < 6:
        return None
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    mx, my = float(x.mean()), float(y.mean())
    u, v = x - mx, y - my
    mat = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    rhs = u * u + v * v
    sol, _, rank, _ = np.linalg.lstsq(mat, rhs, rcond=None)
    if rank < 3 or not np.all(np.isfinite(sol)):
        return None
    uc, vc, c0 = (float(val) for val in sol)
    r2 = c0 + uc * uc + vc * vc
    if r2 <= 0.0 or not math.isfinite(r2):
        return None
    cx, cy, r = mx + uc, my + vc, math.sqrt(r2)
    res = np.abs(np.hypot(x - cx, y - cy) - r)
    return cx, cy, r, float(np.sqrt(np.mean(res * res))), float(np.quantile(res, 0.90))


def _ellipse_sampson_residuals(
    pts: np.ndarray, cx: float, cy: float, a: float, b: float, angle_deg: float
) -> np.ndarray:
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    val = (xr / a) ** 2 + (yr / b) ** 2 - 1.0
    gx = 2.0 * xr / (a * a)
    gy = 2.0 * yr / (b * b)
    return np.abs(val) / np.maximum(np.hypot(gx, gy), 1e-9)


def _fit_ellipse(pts: np.ndarray, min_aspect: float = 0.22):
    """Direct ellipse fit returning (cx, cy, a, b, angle_deg, rms, p90) with a >= b."""
    if len(pts) < 12:
        return None
    try:
        (cx, cy), (w, h), ang_deg = cv2.fitEllipseDirect(pts.astype(np.float32))
    except cv2.error:
        return None
    if not all(math.isfinite(v) for v in (cx, cy, w, h, ang_deg)) or w <= 0 or h <= 0:
        return None
    a, b = float(w) / 2.0, float(h) / 2.0
    if b > a:
        a, b = b, a
        ang_deg = (float(ang_deg) + 90.0) % 180.0
    else:
        ang_deg = float(ang_deg) % 180.0
    if b < 1e-3 or b / a < min_aspect:
        return None
    dist = _ellipse_sampson_residuals(pts, float(cx), float(cy), a, b, ang_deg)
    return (
        float(cx), float(cy), a, b, ang_deg,
        float(np.sqrt(np.mean(dist * dist))),
        float(np.quantile(dist, 0.90)),
    )


def _angular_span(
    support: np.ndarray, max_gap_deg: int, full_span_deg: float, full_cov: float
) -> tuple[float, float, float, bool]:
    """Compute dominant contiguous angular interval on a 360-deg boolean ring."""
    n = len(support)
    if support.all():
        return 0.0, 360.0, 1.0, True
    if not support.any():
        return 0.0, 0.0, 0.0, False
    ext = np.concatenate([support, support, support])
    idx = np.flatnonzero(ext)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap_deg + 1:
            ext[a:b + 1] = True
    bridged = ext[n:2 * n]
    raw_cov = float(support.mean())
    if bridged.all() and raw_cov >= full_cov:
        return 0.0, 360.0, raw_cov, True
    if bridged.all():
        # Gaps were small, treat as full if coverage is close.
        return 0.0, 360.0, raw_cov, raw_cov >= full_cov * 0.9
    first_false = int(np.argmin(bridged))
    rot = np.roll(bridged, -first_false)
    rot_raw = np.roll(support, -first_false)
    padded = np.r_[False, rot, False]
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])
    best = int(np.argmax(ends - starts))
    st, en = int(starts[best]), int(ends[best])
    span = en - st
    local_cov = float(rot_raw[st:en].mean()) if span > 0 else 0.0
    start_deg = float((st + first_false) % 360)
    end_deg = start_deg + float(span)
    is_full = span >= full_span_deg and raw_cov >= full_cov
    if is_full:
        return 0.0, 360.0, raw_cov, True
    return start_deg, end_deg, local_cov, False


def _ellipse_ring_points(
    cx: float, cy: float, a: float, b: float, angle_deg: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 360 points at screen angles 0..359 deg along the ellipse + outward normals."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Screen ray angle theta -> local angle phi = theta - angle_deg
    # Exact point on ellipse along ray phi from center:
    # r(phi) = (a*b) / sqrt((b*cos(phi))^2 + (a*sin(phi))^2)
    phi = _ANGLES_RAD - rad
    cp, sp = np.cos(phi), np.sin(phi)
    r_ray = (a * b) / np.maximum(np.hypot(b * cp, a * sp), 1e-9)
    px = cx + r_ray * _COS_A
    py = cy + r_ray * _SIN_A
    # Outward unit normal in local frame is proportional to (x_local/a^2, y_local/b^2)
    xl = r_ray * cp
    yl = r_ray * sp
    nxl = xl / (a * a)
    nyl = yl / (b * b)
    nmag = np.maximum(np.hypot(nxl, nyl), 1e-9)
    nxl /= nmag
    nyl /= nmag
    nx = nxl * ca - nyl * sa
    ny = nxl * sa + nyl * ca
    return px, py, nx, ny


def _sample_stroke_centers(
    px: np.ndarray,
    py: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    support: np.ndarray,
    dist_fg: np.ndarray,
    half_search: int = 6,
) -> np.ndarray | None:
    """Locate full-resolution stroke center points along normals of supported samples."""
    height, width = dist_fg.shape
    supp_idx = np.flatnonzero(support)
    if len(supp_idx) < 20:
        return None
    drs = np.arange(-half_search, half_search + 1, dtype=np.float64)
    rx: list[float] = []
    ry: list[float] = []
    for k in supp_idx:
        xs = np.rint(px[k] + drs * nx[k]).astype(int)
        ys = np.rint(py[k] + drs * ny[k]).astype(int)
        ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        if not ok.any():
            continue
        weights = dist_fg[ys[ok], xs[ok]]
        wmax = float(weights.max())
        if wmax <= 0.0:
            continue
        peak = weights >= wmax * 0.6
        dr_c = float((drs[ok][peak] * weights[peak]).sum() / weights[peak].sum())
        rx.append(float(px[k] + dr_c * nx[k]))
        ry.append(float(py[k] + dr_c * ny[k]))
    if len(rx) < 20:
        return None
    return np.column_stack([rx, ry])


def _assign_view_id(
    sample_x: np.ndarray,
    sample_y: np.ndarray,
    support: np.ndarray,
    center: tuple[float, float],
    view_boxes: list[dict] | None,
) -> str | None:
    """Assign view_id from view_boxes or view_regions containing the arc's ink."""
    if not view_boxes:
        return None
    supp_idx = np.flatnonzero(support)
    pts_x = sample_x[supp_idx] if len(supp_idx) else np.array([center[0]])
    pts_y = sample_y[supp_idx] if len(supp_idx) else np.array([center[1]])
    best_id: str | None = None
    best_hits = 0
    for box_item in view_boxes:
        box = box_item.get("box") if isinstance(box_item.get("box"), dict) else box_item
        if not box or any(k not in box for k in ("x", "y", "w", "h")):
            continue
        x0, y0 = float(box["x"]), float(box["y"])
        x1, y1 = x0 + float(box["w"]), y0 + float(box["h"])
        hits = int(np.count_nonzero((pts_x >= x0 - 4) & (pts_x <= x1 + 4) & (pts_y >= y0 - 4) & (pts_y <= y1 + 4)))
        if hits > best_hits:
            best_hits = hits
            best_id = str(box_item.get("id") or box_item.get("view") or "") or None
    if best_hits > 0:
        return best_id
    # Fallback: check center inside box
    cx, cy = center
    for box_item in view_boxes:
        box = box_item.get("box") if isinstance(box_item.get("box"), dict) else box_item
        if not box or any(k not in box for k in ("x", "y", "w", "h")):
            continue
        x0, y0 = float(box["x"]), float(box["y"])
        if x0 <= cx <= x0 + float(box["w"]) and y0 <= cy <= y0 + float(box["h"]):
            return str(box_item.get("id") or box_item.get("view") or "") or None
    return None


def _is_corner_of_two_lines(pts: np.ndarray, circle_rms: float) -> bool:
    """Reject a 2-segment polyline corner (V-shape) masquerading as an arc."""
    if len(pts) < 16:
        return False
    p0, p1 = pts[0], pts[-1]
    chord = p1 - p0
    clen = float(np.linalg.norm(chord))
    if clen < 10.0:
        return False
    ux, uy = chord[0] / clen, chord[1] / clen
    perp = np.abs((pts[:, 0] - p0[0]) * (-uy) + (pts[:, 1] - p0[1]) * ux)
    apex = int(np.argmax(perp))
    if apex < 5 or len(pts) - 1 - apex < 5:
        return False
    res_all = []
    for half in (pts[:apex + 1], pts[apex:]):
        a, b = half[0], half[-1]
        d = b - a
        dl = float(np.linalg.norm(d))
        if dl < 5.0:
            return False
        hx, hy = d[0] / dl, d[1] / dl
        r_h = np.abs((half[:, 0] - a[0]) * (-hy) + (half[:, 1] - a[1]) * hx)
        res_all.append(float(np.sqrt(np.mean(r_h * r_h))))
    # True V-corner: both halves are much straighter than a smooth circular fit.
    return max(res_all) <= min(1.5, max(0.9, circle_rms * 0.65))


# ------------------------------------------------------- Main entry point

def detect_arcs(
    binary: np.ndarray,
    *,
    segments: list[dict] | None = None,
    view_boxes: Sequence[dict | ViewRegion] | None = None,
    params: dict | None = None,
) -> list[dict]:
    """Detect circles, circular arcs, and ellipses from a 2D uint8 binary mask.

    Parameters
    ----------
    binary : np.ndarray
        2D uint8 foreground mask (nonzero = ink).
    segments : list[dict], optional
        Detected straight segments (reserved for future straight-line exclusion).
    view_boxes : Sequence[dict | ViewRegion], optional
        Typed view regions or legacy bounding boxes used to populate ``view_id``.
    params : dict, optional
        Overrides for :data:`DEFAULT_ARC_PARAMS`.
    """
    _ = segments  # kept in signature for API parity with pipeline/observations
    image = np.asarray(binary)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("binary must be a two-dimensional uint8 image")
    if not np.any(image):
        return []
    image = (image != 0).astype(np.uint8) * 255
    boxes = [
        region.model_dump() if isinstance(region, ViewRegion) else region
        for region in (view_boxes or ())
    ]

    p = dict(DEFAULT_ARC_PARAMS)
    if params:
        p.update({k: v for k, v in params.items() if k in DEFAULT_ARC_PARAMS})

    height, width = image.shape
    scale = min(height, width)
    min_r = float(p["min_radius_px"]) if p["min_radius_px"] is not None else max(12.0, scale * 0.022)
    max_r = float(p["max_radius_px"]) if p["max_radius_px"] is not None else max(height, width) * 0.55
    min_span = float(p["min_arc_span_deg"])
    min_local_cov = float(p["min_local_coverage"])
    full_span = float(p["full_circle_span_deg"])
    full_cov = float(p["full_circle_coverage"])
    max_res = float(p["max_residual_px"])
    max_p90 = float(p["max_p90_residual_px"])
    max_gap = int(p["max_gap_deg"])
    min_sagitta = float(p["min_sagitta_px"])
    ell_aspect_thr = float(p["ellipse_aspect_threshold"])
    ell_min_aspect = float(p["ellipse_min_aspect"])

    clean_bw = _suppress_text_lines(image) if p["suppress_text"] else image
    if not np.any(clean_bw):
        return []

    # 1. Skeletonize on bounded working resolution, then lift chains back to full pixels.
    max_dim = max(height, width)
    ds_limit = max(64, int(p["downsample_max_dim"]))
    ds_factor = min(1.0, float(ds_limit) / float(max_dim))
    if ds_factor < 1.0:
        sw = max(1, int(round(width * ds_factor)))
        sh = max(1, int(round(height * ds_factor)))
        small_bw = (cv2.resize(clean_bw, (sw, sh), interpolation=cv2.INTER_AREA) > 40).astype(np.uint8)
    else:
        small_bw = (clean_bw > 0).astype(np.uint8)
    small_bw = cv2.morphologyEx(small_bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    skel = _thin_zhang_suen(small_bw, max_iter=12)

    min_chain = max(8, int(round(16 * ds_factor)))
    corner_k = max(4, int(round(8 * ds_factor)))
    raw_chains = _trace_ordered_chains(skel, min_len=min_chain)
    inv_f = 1.0 / ds_factor
    curved_chains: list[np.ndarray] = []
    for chain in raw_chains:
        for sub in _split_corners(chain, k=corner_k, angle_thr_deg=float(p["corner_angle_deg"]), min_len=min_chain):
            pts_full = sub * inv_f
            if not _is_straight_chain(pts_full, tol_px=float(p["straight_tol_px"])):
                curved_chains.append(pts_full)

    if not curved_chains:
        return []

    bw01 = (clean_bw > 0).astype(np.uint8)
    dist_fg = cv2.distanceTransform(bw01, cv2.DIST_L2, 5)
    dist_to_ink = cv2.distanceTransform((clean_bw == 0).astype(np.uint8), cv2.DIST_L2, 3)

    # 2. Initial circle vs ellipse classification per curved chain.
    circ_cands: list[list] = []
    ell_chains: list[np.ndarray] = []
    for pts in curved_chains:
        cfit = _fit_circle(pts)
        if cfit is not None:
            cx, cy, r, rms, _p90 = cfit
            if min_r <= r <= max_r and rms <= max(3.2, 0.035 * r):
                circ_cands.append([cx, cy, r, pts])
                continue
        ell_chains.append(pts)

    # 3. Merge co-circular fragments.
    used = [False] * len(circ_cands)
    merged_circ: list[tuple[float, float, float, float, np.ndarray]] = []
    for i in range(len(circ_cands)):
        if used[i]:
            continue
        used[i] = True
        cx, cy, r = circ_cands[i][0], circ_cands[i][1], circ_cands[i][2]
        pts_list = [circ_cands[i][3]]
        changed = True
        while changed:
            changed = False
            for j in range(len(circ_cands)):
                if used[j]:
                    continue
                cx2, cy2, r2, pts2 = circ_cands[j]
                tol_c = max(12.0, 0.14 * min(r, r2))
                tol_r = max(10.0, 0.12 * min(r, r2))
                if math.hypot(cx - cx2, cy - cy2) <= tol_c and abs(r - r2) <= tol_r:
                    trial_pts = np.vstack(pts_list + [pts2])
                    tfit = _fit_circle(trial_pts)
                    if tfit is not None and tfit[3] <= max(4.2, 0.038 * tfit[2]):
                        used[j] = True
                        pts_list.append(pts2)
                        cx, cy, r = tfit[0], tfit[1], tfit[2]
                        changed = True
        all_pts = np.vstack(pts_list)
        refit = _fit_circle(all_pts)
        if refit is not None:
            merged_circ.append((refit[0], refit[1], refit[2], refit[3], all_pts))

    # 3b. Check pairs of nearby partial circular groups that jointly form a cleaner ellipse
    #     (e.g., vertically/horizontally stretched semicircles split by a center axis).
    ell_merged_indices: set[int] = set()
    extra_ell_groups: list[np.ndarray] = []
    for i in range(len(merged_circ)):
        if i in ell_merged_indices:
            continue
        cx1, cy1, r1, rms1, pts1 = merged_circ[i]
        for j in range(i + 1, len(merged_circ)):
            if j in ell_merged_indices:
                continue
            cx2, cy2, r2, rms2, pts2 = merged_circ[j]
            if not (0.72 <= r1 / max(r2, 1e-6) <= 1.38):
                continue
            if math.hypot(cx1 - cx2, cy1 - cy2) > max(16.0, 0.35 * max(r1, r2)):
                continue
            # Check that the two point clouds actually come close (within 0.30*R) so we don't merge concentric rings.
            sub1 = pts1[::max(1, len(pts1) // 40)]
            sub2 = pts2[::max(1, len(pts2) // 40)]
            dmat = np.hypot(sub1[:, None, 0] - sub2[None, :, 0], sub1[:, None, 1] - sub2[None, :, 1])
            if float(dmat.min()) > max(20.0, 0.25 * min(r1, r2)):
                continue
            combo = np.vstack([pts1, pts2])
            efit = _fit_ellipse(combo, min_aspect=ell_min_aspect)
            if efit is None:
                continue
            ecx, ecy, ea, eb, _eang, erms, ep90 = efit
            if min_r <= eb <= ea <= max_r and eb / ea <= ell_aspect_thr and erms <= min(max_res, 2.0) and ep90 <= max_p90:
                c_combo = _fit_circle(combo)
                if c_combo is None or erms < c_combo[3] * 0.65:
                    extra_ell_groups.append(combo)
                    ell_merged_indices.add(i)
                    ell_merged_indices.add(j)
                    break

    # 4. Refine and validate circle / arc candidates against full-resolution ink.
    accepted_raw: list[dict] = []

    def _eval_circle_candidate(cx: float, cy: float, r: float, orig_pts: np.ndarray, *,
                               allow_ellipse=True) -> dict | None:
        px = cx + r * _COS_A
        py = cy + r * _SIN_A
        ix = np.rint(px).astype(int)
        iy = np.rint(py).astype(int)
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        support = np.zeros(360, dtype=bool)
        support[valid] = dist_to_ink[iy[valid], ix[valid]] <= 4.0
        rpts = _sample_stroke_centers(px, py, _COS_A, _SIN_A, support, dist_fg, half_search=6)
        if rpts is not None:
            rfit = _fit_circle(rpts)
            if rfit is not None and min_r <= rfit[2] <= max_r and rfit[3] <= max_res * 1.4:
                cx, cy, r, rms, p90 = rfit
                px = cx + r * _COS_A
                py = cy + r * _SIN_A
                ix = np.rint(px).astype(int)
                iy = np.rint(py).astype(int)
                valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
                support = np.zeros(360, dtype=bool)
                support[valid] = dist_to_ink[iy[valid], ix[valid]] <= 3.5
            else:
                res = np.abs(np.hypot(orig_pts[:, 0] - cx, orig_pts[:, 1] - cy) - r)
                rms, p90 = float(np.sqrt(np.mean(res * res))), float(np.quantile(res, 0.90))
        else:
            res = np.abs(np.hypot(orig_pts[:, 0] - cx, orig_pts[:, 1] - cy) - r)
            rms, p90 = float(np.sqrt(np.mean(res * res))), float(np.quantile(res, 0.90))

        start_deg, end_deg, local_cov, is_full = _angular_span(support, max_gap, full_span, full_cov)
        span_deg = end_deg - start_deg
        if span_deg < min_span or local_cov < min_local_cov:
            return None
        sagitta = r * (1.0 - math.cos(math.radians(min(span_deg, 180.0) / 2.0)))
        if sagitta < min_sagitta:
            return None

        # Promote to ellipse if circle residual is elevated and an ellipse fits far better.
        if allow_ellipse and rms > p["ellipse_promotion_residual_px"] and span_deg >= 85.0 and rpts is not None:
            efit = _fit_ellipse(rpts, min_aspect=ell_min_aspect)
            if efit is not None:
                ecx, ecy, ea, eb, eang, erms, ep90 = efit
                if eb / ea <= ell_aspect_thr and erms < rms * 0.55 and erms <= max_res and ep90 <= max_p90 and min_r <= eb <= ea <= max_r:
                    return _eval_ellipse_candidate(ecx, ecy, ea, eb, eang, rpts)

        if rms > max_res or p90 > max_p90:
            return None
        if not is_full and span_deg < 130.0 and _is_corner_of_two_lines(orig_pts, rms):
            return None

        return {
            "kind": "circle" if is_full else "arc",
            "center": [round(cx, 2), round(cy, 2)],
            "radius": round(r, 2),
            "start_angle_deg": round(start_deg, 1),
            "end_angle_deg": round(end_deg, 1),
            "residual_px": round(rms, 3),
            "coverage": round(float(support.mean()), 3),
            "_px": px,
            "_py": py,
            "_support": support,
            "_span": span_deg,
            "_score": (1 if is_full else 0, float(support.mean()) * r, -rms),
        }

    def _eval_ellipse_candidate(
        ecx: float, ecy: float, ea: float, eb: float, eang: float, orig_pts: np.ndarray
    ) -> dict | None:
        px, py, nx, ny = _ellipse_ring_points(ecx, ecy, ea, eb, eang)
        ix = np.rint(px).astype(int)
        iy = np.rint(py).astype(int)
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        support = np.zeros(360, dtype=bool)
        support[valid] = dist_to_ink[iy[valid], ix[valid]] <= 4.0
        rpts = _sample_stroke_centers(px, py, nx, ny, support, dist_fg, half_search=6)
        if rpts is not None:
            rfit = _fit_ellipse(rpts, min_aspect=ell_min_aspect)
            if rfit is not None and min_r <= rfit[3] <= rfit[2] <= max_r and rfit[5] <= max_res * 1.4:
                ecx, ecy, ea, eb, eang, rms, p90 = rfit
                px, py, nx, ny = _ellipse_ring_points(ecx, ecy, ea, eb, eang)
                ix = np.rint(px).astype(int)
                iy = np.rint(py).astype(int)
                valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
                support = np.zeros(360, dtype=bool)
                support[valid] = dist_to_ink[iy[valid], ix[valid]] <= 3.5
            else:
                res = _ellipse_sampson_residuals(orig_pts, ecx, ecy, ea, eb, eang)
                rms, p90 = float(np.sqrt(np.mean(res * res))), float(np.quantile(res, 0.90))
        else:
            res = _ellipse_sampson_residuals(orig_pts, ecx, ecy, ea, eb, eang)
            rms, p90 = float(np.sqrt(np.mean(res * res))), float(np.quantile(res, 0.90))

        start_deg, end_deg, local_cov, is_full = _angular_span(support, max_gap, full_span, full_cov)
        span_deg = end_deg - start_deg
        if span_deg < max(min_span, 90.0) or local_cov < min_local_cov:
            return None
        if rms > max_res or p90 > max_p90:
            return None
        # If refined ellipse turned out nearly circular, emit as circle/arc instead.
        if eb / ea > ell_aspect_thr:
            c_pts = rpts if rpts is not None else orig_pts
            cfit = _fit_circle(c_pts)
            if cfit is not None:
                return _eval_circle_candidate(cfit[0], cfit[1], cfit[2], c_pts, allow_ellipse=False)
        return {
            "kind": "ellipse",
            "center": [round(ecx, 2), round(ecy, 2)],
            "axes": [round(ea, 2), round(eb, 2)],
            "angle_deg": round(eang, 2),
            "start_angle_deg": 0.0 if is_full else round(start_deg, 1),
            "end_angle_deg": 360.0 if is_full else round(end_deg, 1),
            "residual_px": round(rms, 3),
            "coverage": round(float(support.mean()), 3),
            "_px": px,
            "_py": py,
            "_support": support,
            "_span": span_deg,
            "_score": (1 if is_full else 0, float(support.mean()) * (ea + eb) * 0.5, -rms),
        }

    for idx, (cx, cy, r, _rms0, all_pts) in enumerate(merged_circ):
        if idx in ell_merged_indices:
            continue
        item = _eval_circle_candidate(cx, cy, r, all_pts)
        if item is not None:
            accepted_raw.append(item)

    # 5. Fit & merge remaining non-circular chains + merged ellipse pairs as ellipses.
    ell_cands: list[list] = []
    for pts in extra_ell_groups + ell_chains:
        efit = _fit_ellipse(pts, min_aspect=ell_min_aspect)
        if efit is None:
            continue
        ecx, ecy, ea, eb, eang, erms, ep90 = efit
        if min_r <= eb <= ea <= max_r and erms <= max_res * 1.3 and ep90 <= max_p90 * 1.3:
            ell_cands.append([ecx, ecy, ea, eb, eang, pts])

    eused = [False] * len(ell_cands)
    for i in range(len(ell_cands)):
        if eused[i]:
            continue
        eused[i] = True
        ecx, ecy, ea, eb, eang = ell_cands[i][:5]
        plist = [ell_cands[i][5]]
        changed = True
        while changed:
            changed = False
            for j in range(len(ell_cands)):
                if eused[j]:
                    continue
                c2x, c2y, a2, b2, ang2, p2 = ell_cands[j]
                da = abs(eang - ang2) % 180.0
                da = min(da, 180.0 - da)
                if (
                    math.hypot(ecx - c2x, ecy - c2y) <= max(14.0, 0.14 * min(eb, b2))
                    and abs(ea - a2) <= max(12.0, 0.14 * min(ea, a2))
                    and abs(eb - b2) <= max(12.0, 0.14 * min(eb, b2))
                    and da <= 20.0
                ):
                    trial = np.vstack(plist + [p2])
                    tfit = _fit_ellipse(trial, min_aspect=ell_min_aspect)
                    if tfit is not None and tfit[5] <= max_res * 1.3:
                        eused[j] = True
                        plist.append(p2)
                        ecx, ecy, ea, eb, eang = tfit[:5]
                        changed = True
        all_pts = np.vstack(plist)
        item = _eval_ellipse_candidate(ecx, ecy, ea, eb, eang, all_pts)
        if item is not None:
            accepted_raw.append(item)

    if not accepted_raw:
        return []

    # 6. Ink-ownership NMS: prioritize full closed curves and stronger ink support,
    #    suppressing redundant partial ghost arcs lying on already-claimed curves.
    accepted_raw.sort(key=lambda d: d["_score"], reverse=True)
    claimed = np.zeros((height, width), dtype=np.uint8)
    kept: list[dict] = []
    for item in accepted_raw:
        supp = item["_support"]
        idx_s = np.flatnonzero(supp)
        if not len(idx_s):
            continue
        xs = np.clip(np.rint(item["_px"][idx_s]).astype(int), 0, width - 1)
        ys = np.clip(np.rint(item["_py"][idx_s]).astype(int), 0, height - 1)
        overlap_frac = float((claimed[ys, xs] > 0).mean())
        if overlap_frac >= 0.65:
            continue
        # Claim ink band along this accepted curve
        claim_r = max(4, int(round(float(np.median(dist_fg[ys, xs])) + 3.0)))
        for xk, yk in zip(xs[::2], ys[::2]):
            cv2.circle(claimed, (int(xk), int(yk)), claim_r, 255, -1)
        kept.append(item)
        if len(kept) >= int(p["max_arcs"]):
            break

    # 7. Final structured output with view_id assignment.
    output: list[dict] = []
    for i, item in enumerate(kept):
        view_id = _assign_view_id(
            item["_px"], item["_py"], item["_support"],
            (item["center"][0], item["center"][1]), boxes,
        )
        row: dict = {
            "id": f"a{i + 1:03d}",
            "kind": item["kind"],
            "center": item["center"],
        }
        if item["kind"] == "ellipse":
            row["axes"] = item["axes"]
            row["angle_deg"] = item["angle_deg"]
        else:
            row["radius"] = item["radius"]
        row["start_angle_deg"] = item["start_angle_deg"]
        row["end_angle_deg"] = item["end_angle_deg"]
        row["residual_px"] = item["residual_px"]
        row["coverage"] = item["coverage"]
        row["view_id"] = view_id
        output.append(row)
    return output


def detect_circle_center_curves(binary: np.ndarray, **params):
    """Yield circle-center evidence and ordered pixel semi-axes for stretched rings."""
    options = {"suppress_text": False, "min_radius_px": 4., "min_sagitta_px": 2.,
               "ellipse_aspect_threshold": .99, "ellipse_min_aspect": .82,
               "ellipse_promotion_residual_px": .5}
    for curve in detect_arcs(binary, params={**options, **params}):
        if curve["kind"] != "ellipse":
            yield curve, None
            continue
        a, b = curve["axes"]
        span = curve["end_angle_deg"] - curve["start_angle_deg"]
        if span >= 359 and curve["coverage"] >= .85:
            angle = curve["angle_deg"] % 180
            if abs(angle - 90) <= 5:
                yield curve, (b, a)
                continue
            if min(angle, 180 - angle) <= 5:
                yield curve, (a, b)
                continue
        # Preserve the center of near-circular ink even without scan aspect evidence.
        if min(a, b) / max(a, b) >= .82:
            yield {**curve, "radius": (a + b) / 2}, None
