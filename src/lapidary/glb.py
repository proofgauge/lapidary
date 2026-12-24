"""Binary glTF 2.0 export with embedded albedo and normal textures."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from lapidary.mesh import Mesh
from lapidary.rti import normal_map


def _pad4(data: bytes, pad: bytes = b"\x00") -> bytes:
    extra = (4 - (len(data) % 4)) % 4
    return data + pad * extra


def _png_bytes(rgb: np.ndarray) -> bytes:
    from io import BytesIO

    buf = BytesIO()
    Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _vertex_normals(mesh: Mesh) -> np.ndarray:
    normals = np.zeros_like(mesh.vertices, dtype=np.float64)
    verts = mesh.vertices
    for a, b, c in mesh.faces:
        n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        normals[a] += n
        normals[b] += n
        normals[c] += n
    lens = np.linalg.norm(normals, axis=1)
    lens[lens < 1e-9] = 1.0
    return (normals / lens[:, None]).astype(np.float32)


def _planar_uvs(mesh: Mesh) -> np.ndarray:
    xy = mesh.vertices[:, :2]
    lo = xy.min(axis=0)
    span = np.maximum(xy.max(axis=0) - lo, 1e-6)
    uv = (xy - lo) / span
    uv[:, 1] = 1.0 - uv[:, 1]
    return uv.astype(np.float32)


def write_glb(
    path: str | Path,
    mesh: Mesh,
    albedo: np.ndarray,
    height: np.ndarray,
) -> Path:
    positions = mesh.vertices.astype(np.float32)
    normals = _vertex_normals(mesh)
    uvs = _planar_uvs(mesh)
    # Source meshes are Z-up; glTF 2.0 viewers expect Y-up.
    positions = np.stack([positions[:, 0], positions[:, 2], -positions[:, 1]], axis=1)
    normals = np.stack([normals[:, 0], normals[:, 2], -normals[:, 1]], axis=1)
    indices = mesh.faces.astype(np.uint32).reshape(-1)

    albedo_png = _png_bytes(albedo)
    normal_png = _png_bytes(normal_map(height))

    blobs = [
        positions.tobytes(),
        normals.tobytes(),
        uvs.tobytes(),
        indices.tobytes(),
        albedo_png,
        normal_png,
    ]
    offsets = []
    cursor = 0
    packed = bytearray()
    for blob in blobs:
        pad = (4 - (cursor % 4)) % 4
        packed.extend(b"\x00" * pad)
        cursor += pad
        offsets.append(cursor)
        packed.extend(blob)
        cursor += len(blob)
    bin_chunk = _pad4(bytes(packed), b"\x00")

    def accessor_minmax(arr: np.ndarray) -> tuple[list[float], list[float]]:
        return arr.min(axis=0).astype(float).tolist(), arr.max(axis=0).astype(float).tolist()

    pmin, pmax = accessor_minmax(positions)
    gltf = {
        "asset": {"version": "2.0", "generator": "lapidary"},
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(blobs[0]), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(blobs[1]), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(blobs[2]), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(blobs[3]), "target": 34963},
            {"buffer": 0, "byteOffset": offsets[4], "byteLength": len(blobs[4])},
            {"buffer": 0, "byteOffset": offsets[5], "byteLength": len(blobs[5])},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(len(positions)),
                "type": "VEC3",
                "min": pmin,
                "max": pmax,
            },
            {"bufferView": 1, "componentType": 5126, "count": int(len(normals)), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": int(len(uvs)), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(len(indices)), "type": "SCALAR"},
        ],
        "images": [
            {"bufferView": 4, "mimeType": "image/png"},
            {"bufferView": 5, "mimeType": "image/png"},
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 10497, "wrapT": 10497}],
        "textures": [{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}],
        "materials": [
            {
                "name": "lapidary-pbr",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.72,
                },
                "normalTexture": {"index": 1},
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    json_chunk = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    header = struct.pack("<4sII", b"glTF", 2, total)
    json_header = struct.pack("<I4s", len(json_chunk), b"JSON")
    bin_header = struct.pack("<I4s", len(bin_chunk), b"BIN\x00")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + json_header + json_chunk + bin_header + bin_chunk)
    return path


def read_glb_header(path: str | Path) -> dict:
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("Not a glTF 2.0 binary")
    json_len, json_type = struct.unpack_from("<I4s", data, 12)
    if json_type != b"JSON":
        raise ValueError("Missing JSON chunk")
    json_start = 20
    payload = json.loads(data[json_start : json_start + json_len].decode("utf-8"))
    bin_off = json_start + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", data, bin_off)
    if bin_type != b"BIN\x00":
        raise ValueError("Missing BIN chunk")
    return {"length": length, "json": payload, "bin_length": bin_len}
