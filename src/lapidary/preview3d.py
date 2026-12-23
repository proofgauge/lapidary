"""CPU z-buffer shaded preview of a triangle mesh."""

from __future__ import annotations

import numpy as np

from lapidary.mesh import Mesh


def render_mesh_preview(
    mesh: Mesh,
    width: int = 420,
    height: int = 320,
    yaw_deg: float = 38.0,
    pitch_deg: float = 28.0,
) -> np.ndarray:
    verts = mesh.vertices.astype(np.float64)
    center = verts.mean(axis=0)
    verts = verts - center
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    rot_y = np.array(
        [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]],
        dtype=np.float64,
    )
    rot_x = np.array(
        [[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]],
        dtype=np.float64,
    )
    view = verts @ rot_y.T @ rot_x.T
    span = max(float(np.ptp(view[:, 0])), float(np.ptp(view[:, 1])), 1e-6)
    scale = 0.78 * min(width, height) / span
    px = view[:, 0] * scale + width * 0.5
    py = -view[:, 1] * scale + height * 0.55
    depth = view[:, 2]

    light = np.array([0.35, 0.55, 0.75], dtype=np.float64)
    light /= np.linalg.norm(light)
    fill = np.array([232, 226, 216], dtype=np.float32) / 255.0
    image = np.broadcast_to(fill, (height, width, 3)).copy()
    zbuf = np.full((height, width), -np.inf, dtype=np.float64)

    faces = mesh.faces
    for i0, i1, i2 in faces:
        p0, p1, p2 = view[i0], view[i1], view[i2]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-10:
            continue
        normal /= norm
        if normal[2] <= 0.02:
            continue
        ndotl = float(np.clip(np.dot(normal, light), 0.10, 1.0))
        shade = 0.22 + 0.70 * ndotl
        color = np.array([shade, shade * 0.78, shade * 0.58], dtype=np.float32)
        xs = np.array([px[i0], px[i1], px[i2]])
        ys = np.array([py[i0], py[i1], py[i2]])
        zs = np.array([depth[i0], depth[i1], depth[i2]])
        minx = max(int(np.floor(xs.min())), 0)
        maxx = min(int(np.ceil(xs.max())), width - 1)
        miny = max(int(np.floor(ys.min())), 0)
        maxy = min(int(np.ceil(ys.max())), height - 1)
        if minx > maxx or miny > maxy:
            continue
        area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
        if abs(area) < 1e-8:
            continue
        grid_x, grid_y = np.meshgrid(np.arange(minx, maxx + 1), np.arange(miny, maxy + 1))
        w0 = (xs[1] - grid_x) * (ys[2] - grid_y) - (xs[2] - grid_x) * (ys[1] - grid_y)
        w1 = (xs[2] - grid_x) * (ys[0] - grid_y) - (xs[0] - grid_x) * (ys[2] - grid_y)
        w2 = (xs[0] - grid_x) * (ys[1] - grid_y) - (xs[1] - grid_x) * (ys[0] - grid_y)
        if area < 0:
            inside = (w0 <= 0) & (w1 <= 0) & (w2 <= 0)
        else:
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not np.any(inside):
            continue
        bw0 = w0 / area
        bw1 = w1 / area
        bw2 = w2 / area
        z = bw0 * zs[0] + bw1 * zs[1] + bw2 * zs[2]
        yy = grid_y[inside]
        xx = grid_x[inside]
        zz = z[inside]
        closer = zz >= zbuf[yy, xx]
        if not np.any(closer):
            continue
        yy = yy[closer]
        xx = xx[closer]
        zbuf[yy, xx] = zz[closer]
        image[yy, xx] = color
    return image.astype(np.float32)
