"""Watertight plaque, disc, cylinder-seal, cushion-tablet, and obelisk meshes."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates, zoom

from lapidary.mesh import Mesh, heightfield_mesh, is_watertight


def _relief_field(height: np.ndarray, mode: str, depth_mm: float) -> np.ndarray:
    field = height.astype(np.float32)
    field = field - float(np.median(field))
    span = float(np.percentile(np.abs(field), 98)) or 1.0
    relief = np.clip(field / span, -1.0, 1.0)
    # Lift mid-level cuts so stamped and impressed signs survive coarse print meshes.
    relief = np.sign(relief) * np.power(np.abs(relief), 0.72)
    if mode == "raised":
        return np.maximum(relief, 0.0) * depth_mm
    return np.minimum(relief, 0.0) * depth_mm


def plaque_mesh(
    height: np.ndarray,
    width_mm: float = 120.0,
    height_mm: float = 90.0,
    thickness_mm: float = 8.0,
    depth_mm: float = 1.6,
    mode: str = "engrave",
    bevel_mm: float = 1.2,
    mesh_cols: int = 120,
    mesh_rows: int = 90,
    hanging_hole: bool = False,
    hole_radius_mm: float = 3.2,
) -> Mesh:
    if not hanging_hole:
        return heightfield_mesh(
            height,
            width_mm=width_mm,
            height_mm=height_mm,
            thickness_mm=thickness_mm,
            depth_mm=depth_mm,
            mode=mode,
            bevel_mm=bevel_mm,
            mesh_cols=mesh_cols,
            mesh_rows=mesh_rows,
        )
    mesh = _plaque_with_hole(
        height,
        width_mm=width_mm,
        height_mm=height_mm,
        thickness_mm=thickness_mm,
        depth_mm=depth_mm,
        mode=mode,
        bevel_mm=bevel_mm,
        mesh_cols=max(mesh_cols, 48),
        mesh_rows=max(mesh_rows, 36),
        hole_radius_mm=hole_radius_mm,
    )
    if not is_watertight(mesh, decimals=4):
        raise RuntimeError("Hanging-hole plaque is not watertight")
    return mesh


def _resample(height: np.ndarray, nx: int, ny: int) -> np.ndarray:
    h, w = height.shape
    field = zoom(height.astype(np.float32), (ny / h, nx / w), order=1)
    return field[:ny, :nx]


def _top_field(
    height: np.ndarray,
    rows: int,
    cols: int,
    thickness_mm: float,
    depth_mm: float,
    mode: str,
    bevel_mm: float,
    width_mm: float,
    height_mm: float,
) -> np.ndarray:
    field = _resample(height, cols, rows)
    field = field - float(np.median(field))
    span = float(np.percentile(np.abs(field), 98)) or 1.0
    relief = np.clip(field / span, -1.0, 1.0)
    if mode == "engrave":
        z_top = thickness_mm + np.minimum(relief, 0.0) * depth_mm
    else:
        z_top = thickness_mm + np.maximum(relief, 0.0) * depth_mm
    if bevel_mm > 0:
        yy, xx = np.mgrid[0:rows, 0:cols]
        dx = np.minimum(xx, cols - 1 - xx) * (width_mm / max(cols - 1, 1))
        dy = np.minimum(yy, rows - 1 - yy) * (height_mm / max(rows - 1, 1))
        dist = np.minimum(dx, dy)
        t = np.clip(dist / max(bevel_mm, 1e-3), 0, 1)
        z_top = z_top - (1.0 - t) * min(bevel_mm, 1.5)
    return z_top.astype(np.float64)


def _circle_hits(p0: np.ndarray, p1: np.ndarray, center: np.ndarray, radius: float) -> list[float]:
    d = p1 - p0
    f = p0 - center
    a = float(np.dot(d, d))
    if a < 1e-12:
        return []
    b = 2.0 * float(np.dot(f, d))
    c = float(np.dot(f, f)) - radius * radius
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    root = math.sqrt(max(disc, 0.0))
    hits = []
    for t in ((-b - root) / (2 * a), (-b + root) / (2 * a)):
        if 1e-6 < t < 1 - 1e-6:
            hits.append(float(t))
    hits.sort()
    return hits


def _clip_cell_outside_hole(
    corners: list[np.ndarray],
    center: np.ndarray,
    radius: float,
    arc_steps: int = 4,
) -> list[np.ndarray] | None:
    """Return the part of a grid cell that lies outside the hanging hole, or None if fully inside."""
    inside = [float(np.linalg.norm(p - center)) < radius - 1e-6 for p in corners]
    if all(inside):
        return None
    crosses = False
    for i in range(4):
        if _circle_hits(corners[i], corners[(i + 1) % 4], center, radius):
            crosses = True
            break
    if not any(inside) and not crosses:
        return corners

    poly: list[np.ndarray] = []
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        p0_in = inside[i]
        if not p0_in:
            poly.append(p0)
        hits = _circle_hits(p0, p1, center, radius)
        for t in hits:
            poly.append(p0 + (p1 - p0) * t)
    if len(poly) < 3:
        return None

    # Insert the hole-boundary arc between the first exit and the matching re-entry.
    cleaned: list[np.ndarray] = []
    for pt in poly:
        if not cleaned or float(np.linalg.norm(pt - cleaned[-1])) > 1e-5:
            cleaned.append(pt)
    if len(cleaned) >= 2 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) < 1e-5:
        cleaned.pop()
    if len(cleaned) < 3:
        return None

    on_circle = [abs(float(np.linalg.norm(p - center)) - radius) < 1e-3 for p in cleaned]
    if sum(on_circle) >= 2:
        # Find a run that starts and ends on the circle and insert the interior arc.
        start = next(i for i, flag in enumerate(on_circle) if flag)
        ordered = cleaned[start:] + cleaned[:start]
        flags = on_circle[start:] + on_circle[:start]
        # Walk until we leave the circle, then find the next circle point.
        arc_from = None
        arc_to = None
        for i in range(len(ordered)):
            if flags[i] and not flags[(i + 1) % len(ordered)]:
                arc_to = ordered[i]
            if (not flags[i]) and flags[(i + 1) % len(ordered)]:
                arc_from = ordered[(i + 1) % len(ordered)]
        if arc_from is not None and arc_to is not None:
            a0 = math.atan2(arc_from[1] - center[1], arc_from[0] - center[0])
            a1 = math.atan2(arc_to[1] - center[1], arc_to[0] - center[0])
            delta = (a1 - a0) % (2 * math.pi)
            if delta > math.pi:
                delta -= 2 * math.pi
            steps = max(2, int(abs(delta) / (math.pi / 10)) + arc_steps // 2)
            arc_pts = []
            for s in range(1, steps):
                ang = a0 + delta * s / steps
                arc_pts.append(center + radius * np.array([math.cos(ang), math.sin(ang)]))
            # Insert arc after arc_from.
            insert_at = next(i for i, p in enumerate(ordered) if float(np.linalg.norm(p - arc_from)) < 1e-5)
            ordered = ordered[: insert_at + 1] + arc_pts + ordered[insert_at + 1 :]
        cleaned = ordered
    return cleaned


def _earclip(poly: list[np.ndarray]) -> list[tuple[int, int, int]]:
    pts = [np.asarray(p, dtype=np.float64) for p in poly]
    if len(pts) < 3:
        return []
    # Ensure counter-clockwise winding.
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    idx = list(range(len(pts)))
    if area < 0:
        idx.reverse()
    faces: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 400:
        guard += 1
        clipped = False
        for i in range(len(idx)):
            i0, i1, i2 = idx[i - 1], idx[i], idx[(i + 1) % len(idx)]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            ear = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if _point_in_tri(pts[j], a, b, c):
                    ear = False
                    break
            if not ear:
                continue
            faces.append((i0, i1, i2))
            del idx[i]
            clipped = True
            break
        if not clipped:
            break
    if len(idx) == 3:
        faces.append((idx[0], idx[1], idx[2]))
    return faces


def _point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    v0 = c - a
    v1 = b - a
    v2 = p - a
    dot00 = float(np.dot(v0, v0))
    dot01 = float(np.dot(v0, v1))
    dot02 = float(np.dot(v0, v2))
    dot11 = float(np.dot(v1, v1))
    dot12 = float(np.dot(v1, v2))
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-14:
        return False
    u = (dot11 * dot02 - dot01 * dot12) / denom
    v = (dot00 * dot12 - dot01 * dot02) / denom
    return u >= -1e-8 and v >= -1e-8 and (u + v) <= 1 + 1e-8


def _plaque_with_hole(
    height: np.ndarray,
    width_mm: float,
    height_mm: float,
    thickness_mm: float,
    depth_mm: float,
    mode: str,
    bevel_mm: float,
    mesh_cols: int,
    mesh_rows: int,
    hole_radius_mm: float,
) -> Mesh:
    rows = max(12, mesh_rows)
    cols = max(12, mesh_cols)
    z_top = _top_field(height, rows, cols, thickness_mm, depth_mm, mode, bevel_mm, width_mm, height_mm)
    xs = np.linspace(0.0, width_mm, cols)
    ys = np.linspace(0.0, height_mm, rows)[::-1]
    cx = width_mm * 0.5
    cy = height_mm * 0.86
    radius = min(hole_radius_mm, width_mm * 0.08, height_mm * 0.08)
    # Keep the hole clear of the bevelled rim.
    cy = min(cy, height_mm - radius - max(bevel_mm, 1.0) - 1.5)
    center = np.array([cx, cy], dtype=np.float64)

    vertices: list[tuple[float, float, float]] = []
    index: dict[tuple[int, int, int], int] = {}

    def add_vertex(x: float, y: float, z: float) -> int:
        key = (int(round(x * 10000)), int(round(y * 10000)), int(round(z * 10000)))
        found = index.get(key)
        if found is not None:
            return found
        index[key] = len(vertices)
        vertices.append((float(x), float(y), float(z)))
        return index[key]

    def z_at(x: float, y: float) -> float:
        # ys is flipped, so row 0 is the top of the plaque (max Y).
        u = (x / width_mm) * (cols - 1)
        v = ((height_mm - y) / height_mm) * (rows - 1)
        return float(map_coordinates(z_top, [[v], [u]], order=1)[0])

    faces: list[tuple[int, int, int]] = []
    hole_boundary: list[tuple[float, float]] = []

    def emit_polygon(poly: list[np.ndarray], top: bool) -> None:
        local = []
        for p in poly:
            z = z_at(float(p[0]), float(p[1])) if top else 0.0
            local.append(add_vertex(float(p[0]), float(p[1]), z))
        # Unique while preserving order.
        compact_pts = []
        compact_ids = []
        for p, vid in zip(poly, local, strict=True):
            if compact_ids and compact_ids[-1] == vid:
                continue
            compact_pts.append(p)
            compact_ids.append(vid)
        if len(compact_ids) >= 2 and compact_ids[0] == compact_ids[-1]:
            compact_ids.pop()
            compact_pts.pop()
        if len(compact_ids) < 3:
            return
        tris = _earclip(compact_pts)
        for a, b, c in tris:
            if top:
                faces.append((compact_ids[a], compact_ids[b], compact_ids[c]))
            else:
                faces.append((compact_ids[a], compact_ids[c], compact_ids[b]))

    for r in range(rows - 1):
        for c in range(cols - 1):
            corners = [
                np.array([xs[c], ys[r]]),
                np.array([xs[c + 1], ys[r]]),
                np.array([xs[c + 1], ys[r + 1]]),
                np.array([xs[c], ys[r + 1]]),
            ]
            clipped = _clip_cell_outside_hole(corners, center, radius)
            if clipped is None:
                continue
            emit_polygon(clipped, top=True)
            emit_polygon(clipped, top=False)
            for p in clipped:
                if abs(float(np.linalg.norm(p - center)) - radius) < 2e-3:
                    hole_boundary.append((float(p[0]), float(p[1])))

    # Outer side walls of the rectangular plaque.
    def wall_quad(p0: tuple[float, float], p1: tuple[float, float]) -> None:
        t0 = add_vertex(p0[0], p0[1], z_at(p0[0], p0[1]))
        t1 = add_vertex(p1[0], p1[1], z_at(p1[0], p1[1]))
        b0 = add_vertex(p0[0], p0[1], 0.0)
        b1 = add_vertex(p1[0], p1[1], 0.0)
        faces.append((t0, t1, b1))
        faces.append((t0, b1, b0))

    for c in range(cols - 1):
        wall_quad((xs[c], ys[0]), (xs[c + 1], ys[0]))
        wall_quad((xs[c + 1], ys[-1]), (xs[c], ys[-1]))
    for r in range(rows - 1):
        wall_quad((xs[0], ys[r + 1]), (xs[0], ys[r]))
        wall_quad((xs[-1], ys[r]), (xs[-1], ys[r + 1]))

    # Circular inner wall. Collect unique boundary points and sort by angle.
    unique: dict[tuple[int, int], tuple[float, float]] = {}
    for x, y in hole_boundary:
        unique[(int(round(x * 1000)), int(round(y * 1000)))] = (x, y)
    ring = sorted(unique.values(), key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    if len(ring) < 8:
        # Densify a clean circle if clipping produced too few rim samples.
        ring = [
            (cx + radius * math.cos(2 * math.pi * i / 28), cy + radius * math.sin(2 * math.pi * i / 28))
            for i in range(28)
        ]
    for i, (x, y) in enumerate(ring):
        x2, y2 = ring[(i + 1) % len(ring)]
        t0 = add_vertex(x, y, z_at(x, y))
        t1 = add_vertex(x2, y2, z_at(x2, y2))
        b0 = add_vertex(x, y, 0.0)
        b1 = add_vertex(x2, y2, 0.0)
        # Inward-facing wall of the through-hole.
        faces.append((t0, b0, t1))
        faces.append((t1, b0, b1))

    return Mesh(vertices=np.asarray(vertices, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32))


def disc_mesh(
    height: np.ndarray,
    diameter_mm: float = 90.0,
    thickness_mm: float = 7.0,
    depth_mm: float = 1.6,
    mode: str = "engrave",
    rings: int = 48,
    sectors: int = 96,
) -> Mesh:
    relief = _relief_field(height, mode, depth_mm)
    h, w = relief.shape
    radius = diameter_mm * 0.5
    vertices: list[tuple[float, float, float]] = []
    vertices.append((0.0, 0.0, thickness_mm + float(relief[h // 2, w // 2])))
    for ring in range(1, rings + 1):
        rr = radius * ring / rings
        for sector in range(sectors):
            ang = 2 * np.pi * sector / sectors
            x = rr * np.cos(ang)
            y = rr * np.sin(ang)
            u = (x / radius * 0.5 + 0.5) * (w - 1)
            v = (0.5 - y / radius * 0.5) * (h - 1)
            z = thickness_mm + float(map_coordinates(relief, [[v], [u]], order=1)[0])
            if (u - w / 2) ** 2 + (v - h / 2) ** 2 > (min(h, w) * 0.49) ** 2:
                z = thickness_mm
            # Raised rim of the clay medallion.
            if ring >= rings - 1:
                z = max(z, thickness_mm + 0.35)
            vertices.append((float(x), float(y), z))
    top_count = len(vertices)
    vertices.append((0.0, 0.0, 0.0))
    bottom_center = top_count
    for ring in range(1, rings + 1):
        rr = radius * ring / rings
        for sector in range(sectors):
            ang = 2 * np.pi * sector / sectors
            vertices.append((float(rr * np.cos(ang)), float(rr * np.sin(ang)), 0.0))

    def top_id(ring: int, sector: int) -> int:
        if ring == 0:
            return 0
        return 1 + (ring - 1) * sectors + (sector % sectors)

    def bot_id(ring: int, sector: int) -> int:
        if ring == 0:
            return bottom_center
        return bottom_center + 1 + (ring - 1) * sectors + (sector % sectors)

    faces: list[tuple[int, int, int]] = []
    for sector in range(sectors):
        faces.append((0, top_id(1, sector), top_id(1, sector + 1)))
        faces.append((bottom_center, bot_id(1, sector + 1), bot_id(1, sector)))
    for ring in range(1, rings):
        for sector in range(sectors):
            a = top_id(ring, sector)
            b = top_id(ring, sector + 1)
            c = top_id(ring + 1, sector)
            d = top_id(ring + 1, sector + 1)
            faces.append((a, c, b))
            faces.append((b, c, d))
            ba = bot_id(ring, sector)
            bb = bot_id(ring, sector + 1)
            bc = bot_id(ring + 1, sector)
            bd = bot_id(ring + 1, sector + 1)
            faces.append((ba, bb, bc))
            faces.append((bb, bd, bc))
    for sector in range(sectors):
        t0 = top_id(rings, sector)
        t1 = top_id(rings, sector + 1)
        b0 = bot_id(rings, sector)
        b1 = bot_id(rings, sector + 1)
        faces.append((t0, b0, t1))
        faces.append((t1, b0, b1))
    return Mesh(vertices=np.asarray(vertices, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32))


def cylinder_seal_mesh(
    height: np.ndarray,
    radius_mm: float = 12.0,
    length_mm: float = 28.0,
    depth_mm: float = 0.85,
    mode: str = "engrave",
    segments: int = 96,
    rows: int = 42,
) -> Mesh:
    relief = _relief_field(height, mode, depth_mm)
    h, w = relief.shape
    vertices: list[tuple[float, float, float]] = []
    for row in range(rows):
        z = length_mm * row / (rows - 1)
        v = (1.0 - row / (rows - 1)) * (h - 1)
        for seg in range(segments):
            ang = 2 * np.pi * seg / segments
            u = (seg / segments) * (w - 1)
            delta = float(map_coordinates(relief, [[v], [u]], order=1, mode="wrap")[0])
            rr = max(radius_mm * 0.55, radius_mm + delta)
            vertices.append((float(rr * np.cos(ang)), float(rr * np.sin(ang)), float(z)))
    top_center = len(vertices)
    vertices.append((0.0, 0.0, length_mm))
    bot_center = len(vertices)
    vertices.append((0.0, 0.0, 0.0))

    def vid(row: int, seg: int) -> int:
        return row * segments + (seg % segments)

    faces: list[tuple[int, int, int]] = []
    for row in range(rows - 1):
        for seg in range(segments):
            a = vid(row, seg)
            b = vid(row, seg + 1)
            c = vid(row + 1, seg)
            d = vid(row + 1, seg + 1)
            faces.append((a, c, b))
            faces.append((b, c, d))
    for seg in range(segments):
        faces.append((top_center, vid(rows - 1, seg), vid(rows - 1, seg + 1)))
        faces.append((bot_center, vid(0, seg + 1), vid(0, seg)))
    return Mesh(vertices=np.asarray(vertices, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32))


def cushion_tablet_mesh(
    height: np.ndarray,
    width_mm: float = 110.0,
    height_mm: float = 78.0,
    thickness_mm: float = 18.0,
    depth_mm: float = 1.1,
    mode: str = "impress",
    mesh_cols: int = 96,
    mesh_rows: int = 68,
) -> Mesh:
    """Pillowed Mesopotamian clay tablet, convex on both faces."""
    relief = _relief_field(height, "engrave" if mode != "raised" else "raised", depth_mm)
    cols = max(12, mesh_cols)
    rows = max(10, mesh_rows)
    field = zoom(relief, (rows / relief.shape[0], cols / relief.shape[1]), order=1)[:rows, :cols]
    xs = np.linspace(-width_mm / 2, width_mm / 2, cols)
    ys = np.linspace(height_mm / 2, -height_mm / 2, rows)
    top = []
    bottom = []
    for r in range(rows):
        v = ys[r] / (height_mm / 2)
        for c in range(cols):
            u = xs[c] / (width_mm / 2)
            pillow = max(0.0, 1.0 - 0.72 * u * u - 0.85 * v * v) ** 0.7
            z_top = thickness_mm * 0.55 + thickness_mm * 0.45 * pillow + float(field[r, c]) * (0.35 + 0.65 * pillow)
            z_bot = thickness_mm * 0.45 * (1.0 - pillow)
            top.append((float(xs[c]), float(ys[r]), float(z_top)))
            bottom.append((float(xs[c]), float(ys[r]), float(z_bot)))
    vertices = np.asarray(top + bottom, dtype=np.float64)
    n = rows * cols

    def tid(r: int, c: int) -> int:
        return r * cols + c

    def bid(r: int, c: int) -> int:
        return n + r * cols + c

    faces: list[tuple[int, int, int]] = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a, b = tid(r, c), tid(r, c + 1)
            d, e = tid(r + 1, c), tid(r + 1, c + 1)
            faces.append((a, d, b))
            faces.append((b, d, e))
            ba, bb = bid(r, c), bid(r, c + 1)
            bd, be = bid(r + 1, c), bid(r + 1, c + 1)
            faces.append((ba, bb, bd))
            faces.append((bb, be, bd))

    def wall(t0: int, t1: int, b0: int, b1: int) -> None:
        faces.append((t0, t1, b1))
        faces.append((t0, b1, b0))

    for c in range(cols - 1):
        wall(tid(0, c), tid(0, c + 1), bid(0, c), bid(0, c + 1))
        wall(tid(rows - 1, c + 1), tid(rows - 1, c), bid(rows - 1, c + 1), bid(rows - 1, c))
    for r in range(rows - 1):
        wall(tid(r + 1, 0), tid(r, 0), bid(r + 1, 0), bid(r, 0))
        wall(tid(r, cols - 1), tid(r + 1, cols - 1), bid(r, cols - 1), bid(r + 1, cols - 1))
    return Mesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int32))


def obelisk_mesh(
    height: np.ndarray,
    width_mm: float = 28.0,
    height_mm: float = 140.0,
    depth_mm: float = 0.7,
    mode: str = "engrave",
    mesh_cols: int = 28,
    mesh_rows: int = 90,
) -> Mesh:
    """Tapered four-sided monument shaft with a pyramidion and a carved front face."""
    relief = _relief_field(height, mode if mode in {"engrave", "raised"} else "engrave", depth_mm)
    cols = max(6, mesh_cols)
    rows = max(12, mesh_rows)
    field = zoom(relief, (rows / relief.shape[0], cols / relief.shape[1]), order=1)[:rows, :cols]
    shaft = height_mm * 0.86
    apex_z = height_mm
    # Perimeter without duplicating corners: front, right, back, left.
    ring_n = 4 * (cols - 1)
    vertices: list[tuple[float, float, float]] = []

    def half_at(t: float) -> float:
        return (width_mm / 2.0) * (1.0 - 0.30 * t)

    for r in range(rows):
        t = r / (rows - 1)
        half = half_at(t)
        z = shaft * t
        # Front, left to right, carved.
        for c in range(cols - 1):
            x = -half + (2 * half) * c / (cols - 1)
            y = half + float(field[rows - 1 - r, c])
            vertices.append((float(x), float(y), float(z)))
        # Right, front to back.
        for c in range(cols - 1):
            y = half - (2 * half) * c / (cols - 1)
            vertices.append((float(half), float(y), float(z)))
        # Back, right to left.
        for c in range(cols - 1):
            x = half - (2 * half) * c / (cols - 1)
            vertices.append((float(x), float(-half), float(z)))
        # Left, back to front.
        for c in range(cols - 1):
            y = -half + (2 * half) * c / (cols - 1)
            vertices.append((float(-half), float(y), float(z)))

    def vid(r: int, i: int) -> int:
        return r * ring_n + (i % ring_n)

    faces: list[tuple[int, int, int]] = []
    for r in range(rows - 1):
        for i in range(ring_n):
            a, b = vid(r, i), vid(r, i + 1)
            c, d = vid(r + 1, i), vid(r + 1, i + 1)
            faces.append((a, b, c))
            faces.append((b, d, c))

    bottom = len(vertices)
    vertices.append((0.0, 0.0, 0.0))
    for i in range(ring_n):
        faces.append((bottom, vid(0, i + 1), vid(0, i)))

    apex = len(vertices)
    vertices.append((0.0, 0.0, apex_z))
    top = rows - 1
    for i in range(ring_n):
        faces.append((apex, vid(top, i), vid(top, i + 1)))
    return Mesh(vertices=np.asarray(vertices, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32))


def build_shape(
    shape: str,
    height: np.ndarray,
    **kwargs,
) -> Mesh:
    if shape == "plaque":
        allowed = {
            "width_mm",
            "height_mm",
            "thickness_mm",
            "depth_mm",
            "mode",
            "bevel_mm",
            "mesh_cols",
            "mesh_rows",
            "hanging_hole",
            "hole_radius_mm",
        }
        return plaque_mesh(height, **{k: v for k, v in kwargs.items() if k in allowed})
    if shape in {"disc", "phaistos-disc"}:
        allowed = {
            "diameter_mm",
            "thickness_mm",
            "depth_mm",
            "mode",
            "rings",
            "sectors",
        }
        return disc_mesh(height, **{k: v for k, v in kwargs.items() if k in allowed})
    if shape == "cylinder-seal":
        allowed = {"radius_mm", "length_mm", "depth_mm", "mode", "segments", "rows"}
        return cylinder_seal_mesh(height, **{k: v for k, v in kwargs.items() if k in allowed})
    if shape == "cushion-tablet":
        allowed = {"width_mm", "height_mm", "thickness_mm", "depth_mm", "mode", "mesh_cols", "mesh_rows"}
        return cushion_tablet_mesh(height, **{k: v for k, v in kwargs.items() if k in allowed})
    if shape == "obelisk":
        allowed = {"width_mm", "height_mm", "depth_mm", "mode", "mesh_cols", "mesh_rows"}
        return obelisk_mesh(height, **{k: v for k, v in kwargs.items() if k in allowed})
    raise ValueError("shape must be plaque, disc, phaistos-disc, cylinder-seal, cushion-tablet, or obelisk")
