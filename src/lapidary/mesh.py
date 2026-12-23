"""Watertight relief meshes for 3D printing (binary STL and OBJ)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray

    @property
    def triangle_count(self) -> int:
        return int(self.faces.shape[0])


def _resample(height: np.ndarray, nx: int, ny: int) -> np.ndarray:
    h, w = height.shape
    zy = ny / h
    zx = nx / w
    field = zoom(height.astype(np.float32), (zy, zx), order=1)
    return field[:ny, :nx]


def heightfield_mesh(
    height: np.ndarray,
    width_mm: float = 120.0,
    height_mm: float = 90.0,
    thickness_mm: float = 8.0,
    depth_mm: float = 1.6,
    mode: str = "engrave",
    bevel_mm: float = 1.2,
    mesh_cols: int = 180,
    mesh_rows: int = 140,
) -> Mesh:
    """Build a closed tablet mesh from a heightfield.

    ``height`` is the rendered surface height. Engrave mode maps lower values
    (grooves) downward from the top face. Raised mode lifts the glyph relief.
    """
    if mode not in {"engrave", "raised"}:
        raise ValueError("mode must be 'engrave' or 'raised'")
    rows = max(8, mesh_rows)
    cols = max(8, mesh_cols)
    field = _resample(height, cols, rows)
    field = field - float(np.median(field))
    span = float(np.percentile(np.abs(field), 98)) or 1.0
    relief = np.clip(field / span, -1.0, 1.0)
    if mode == "engrave":
        # Grooves are negative in the lighting heightfield; keep that sense,
        # then clamp so the top never rises above the tablet face.
        z_top = thickness_mm + np.minimum(relief, 0.0) * depth_mm
    else:
        z_top = thickness_mm + np.maximum(relief, 0.0) * depth_mm

    if bevel_mm > 0:
        z_top = _bevel_edges(z_top, bevel_mm, width_mm, height_mm)

    xs = np.linspace(0.0, width_mm, cols, dtype=np.float64)
    ys = np.linspace(0.0, height_mm, rows, dtype=np.float64)
    # Image rows run top-to-bottom; flip so +Y is up in the print.
    ys = ys[::-1]

    top = []
    bottom = []
    for r in range(rows):
        for c in range(cols):
            top.append((xs[c], ys[r], float(z_top[r, c])))
            bottom.append((xs[c], ys[r], 0.0))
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
            # Top faces, outward +Z. Row index increases downward in image space
            # after the Y flip, so winding is chosen to keep normals upward.
            faces.append((a, d, b))
            faces.append((b, d, e))
            ba, bb = bid(r, c), bid(r, c + 1)
            bd, be = bid(r + 1, c), bid(r + 1, c + 1)
            faces.append((ba, bb, bd))
            faces.append((bb, be, bd))

    # Side walls. Each boundary edge is shared by one top triangle edge and
    # must be closed with two triangles down to the bottom.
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


def _bevel_edges(z_top: np.ndarray, bevel_mm: float, width_mm: float, height_mm: float) -> np.ndarray:
    rows, cols = z_top.shape
    yy, xx = np.mgrid[0:rows, 0:cols]
    dx = np.minimum(xx, cols - 1 - xx) * (width_mm / max(cols - 1, 1))
    dy = np.minimum(yy, rows - 1 - yy) * (height_mm / max(rows - 1, 1))
    dist = np.minimum(dx, dy)
    t = np.clip(dist / max(bevel_mm, 1e-3), 0, 1)
    # Smooth chamfer: drop the outer rim toward a slightly lower lip.
    drop = (1.0 - t) * min(bevel_mm, 1.5)
    return z_top - drop


def write_stl(path: str | Path, mesh: Mesh) -> None:
    path = Path(path)
    faces = mesh.faces
    verts = mesh.vertices
    header = b"lapidary watertight relief tablet".ljust(80, b"\0")
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(faces)))
        for i0, i1, i2 in faces:
            p0, p1, p2 = verts[i0], verts[i1], verts[i2]
            normal = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal = normal / norm
            fh.write(struct.pack("<3f", *normal.astype(np.float32)))
            fh.write(struct.pack("<3f", *p0.astype(np.float32)))
            fh.write(struct.pack("<3f", *p1.astype(np.float32)))
            fh.write(struct.pack("<3f", *p2.astype(np.float32)))
            fh.write(struct.pack("<H", 0))


def write_obj(path: str | Path, mesh: Mesh) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("# lapidary relief tablet\n")
        for x, y, z in mesh.vertices:
            fh.write(f"v {x:.5f} {y:.5f} {z:.5f}\n")
        for a, b, c in mesh.faces:
            fh.write(f"f {a + 1} {b + 1} {c + 1}\n")


def read_binary_stl(path: str | Path) -> tuple[int, np.ndarray]:
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ValueError("STL is too small to be a binary STL")
    count = struct.unpack_from("<I", data, 80)[0]
    expected = 84 + count * 50
    if len(data) != expected:
        raise ValueError(f"Binary STL size mismatch: {len(data)} != {expected}")
    triangles = np.zeros((count, 3, 3), dtype=np.float32)
    offset = 84
    for i in range(count):
        # skip normal
        vals = struct.unpack_from("<12fH", data, offset)
        triangles[i, 0] = vals[3:6]
        triangles[i, 1] = vals[6:9]
        triangles[i, 2] = vals[9:12]
        offset += 50
    return count, triangles


def is_watertight(mesh: Mesh, decimals: int = 5) -> bool:
    """Every undirected edge must be shared by exactly two faces."""
    quant = np.round(mesh.vertices, decimals=decimals)
    # Reindex by quantized coordinate so shared corners collapse.
    key_to_index: dict[tuple[float, float, float], int] = {}
    remap = np.empty(len(quant), dtype=np.int32)
    for i, (x, y, z) in enumerate(quant):
        key = (float(x), float(y), float(z))
        if key not in key_to_index:
            key_to_index[key] = len(key_to_index)
        remap[i] = key_to_index[key]
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in mesh.faces:
        ia, ib, ic = int(remap[a]), int(remap[b]), int(remap[c])
        if len({ia, ib, ic}) < 3:
            return False
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            edge = (u, v) if u < v else (v, u)
            edges[edge] = edges.get(edge, 0) + 1
    return bool(edges) and all(count == 2 for count in edges.values())


def stl_is_watertight(path: str | Path) -> bool:
    count, triangles = read_binary_stl(path)
    if count == 0:
        return False
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    return is_watertight(Mesh(vertices=vertices, faces=faces), decimals=4)
