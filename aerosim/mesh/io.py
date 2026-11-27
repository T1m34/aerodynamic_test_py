"""Lecture / écriture de modèles 3D (STL, OBJ ; PLY, GLB… via trimesh)."""

import numpy as np

_STL_DTYPE = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def load_mesh(path):
    """Charge un fichier 3D → tableau de triangles (N, 3, 3)."""
    ext = path.lower().rsplit(".", 1)[-1]
    try:
        import trimesh  # facultatif : PLY, GLB/GLTF, 3MF, OFF…
        m = trimesh.load(path, force="mesh")
        return np.asarray(m.triangles, dtype=float)
    except ImportError:
        pass
    if ext == "stl":
        return _load_stl(path)
    if ext == "obj":
        return _load_obj(path)
    raise ValueError(f"Format .{ext} non supporté sans trimesh.\n"
                     "Formats natifs : STL, OBJ.\n"
                     "Pour PLY/GLB/GLTF/3MF : pip install trimesh")


def _load_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if 84 + n * 50 == len(data):  # STL binaire
            return np.frombuffer(data, dtype=_STL_DTYPE, count=n, offset=84)["v"].astype(float)
    # STL ASCII
    verts = [list(map(float, l.split()[1:4])) for l in data.decode("utf-8", "ignore").splitlines()
             if l.strip().startswith("vertex")]
    return np.array(verts, dtype=float).reshape(-1, 3, 3)


def _load_obj(path):
    v, tris = [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "v":
                v.append([float(x) for x in p[1:4]])
            elif p[0] == "f":
                idx = [int(t.split("/")[0]) for t in p[1:]]
                idx = [i - 1 if i > 0 else len(v) + i for i in idx]
                for k in range(1, len(idx) - 1):  # triangulation en éventail
                    tris.append((idx[0], idx[k], idx[k + 1]))
    v = np.array(v, dtype=float)
    return v[np.array(tris)]


def save_stl(path, tris):
    """Écrit un STL binaire."""
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    arr = np.zeros(len(tris), dtype=_STL_DTYPE)
    arr["n"], arr["v"] = n, tris
    with open(path, "wb") as f:
        f.write(b"AeroSim STL".ljust(80, b" "))
        f.write(len(tris).to_bytes(4, "little"))
        f.write(arr.tobytes())
