"""Checked array bindings for the deterministic native geometry kernels."""

from pathlib import Path
import ctypes
import numpy as np

LIB = ctypes.CDLL(str(Path(__file__).parent / "_native/kernels.so"))
D = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
F = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
J = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
U = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
N = ctypes.c_int64
LIB.read_obj.argtypes = [ctypes.c_char_p, I]
LIB.read_obj.restype = ctypes.c_void_p
LIB.copy_mesh.argtypes = [ctypes.c_void_p, D, I]
LIB.copy_mesh.restype = None
LIB.free_mesh.argtypes = [ctypes.c_void_p]
LIB.free_mesh.restype = None
LIB.rasterize.argtypes = [N, D, I, ctypes.c_int, ctypes.c_int, J, F, U]
LIB.rasterize.restype = None
LIB.nearest.argtypes = [N, N, N, D, I, D, ctypes.c_int, D, I, D]
LIB.nearest.restype = ctypes.c_int
LIB.barycentric.argtypes = [N, D, D, I, I, ctypes.c_int, D]
LIB.barycentric.restype = None


def read_obj(path):
    sizes = np.zeros(2, np.int64)
    handle = LIB.read_obj(str(path).encode(), sizes)
    if not handle:
        raise ValueError("Native OBJ reader requires finite triangular OBJ input")
    try:
        v = np.empty((sizes[0], 3), np.float64)
        f = np.empty((sizes[1], 3), np.int64)
        LIB.copy_mesh(handle, v, f)
    finally:
        LIB.free_mesh(handle)
    return v, f


def raster(uv, f, size=1024, threads=1):
    owner = np.empty((size, size), np.int32)
    bary = np.empty((size, size, 3), np.float32)
    hits = np.empty((size, size), np.uint32)
    LIB.rasterize(
        len(f),
        np.ascontiguousarray(uv, np.float64),
        np.ascontiguousarray(f, np.int64),
        size,
        threads,
        owner,
        bary,
        hits,
    )
    return owner, bary, hits


def nearest(points, v, f, threads=1):
    points = np.ascontiguousarray(points, np.float64)
    v = np.ascontiguousarray(v, np.float64)
    f = np.ascontiguousarray(f, np.int64)
    ds = np.empty(len(points))
    ids = np.empty(len(points), np.int64)
    closest = np.empty_like(points)
    rc = LIB.nearest(
        len(v), len(f), len(points), v, f, points, threads, ds, ids, closest
    )
    if rc:
        raise RuntimeError("Native nearest-face query failed")
    return ds, ids, closest


def barycentric(points, v, f, ids, threads=1):
    points = np.ascontiguousarray(points, np.float64)
    v = np.ascontiguousarray(v, np.float64)
    f = np.ascontiguousarray(f, np.int64)
    ids = np.ascontiguousarray(ids, np.int64)
    w = np.empty((len(points), 3))
    LIB.barycentric(len(points), points, v, f, ids, threads, w)
    return w


LIB.pixel_points.argtypes = [N, I, J, F, D, I, ctypes.c_int, D]
LIB.pixel_points.restype = None
LIB.interpolate.argtypes = [N, ctypes.c_int, D, I, D, I, ctypes.c_int, D]
LIB.interpolate.restype = None
LIB.projection_distances.argtypes = [N, D, D, I, I, D, D, ctypes.c_int, D, D]
LIB.projection_distances.restype = None
B = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
LIB.normal_colors.argtypes = [N, I, D, I, D, I, ctypes.c_int, B]
LIB.normal_colors.restype = None


def pixel_points(pixels, owner, bary, v, f, threads=1):
    out = np.empty((len(pixels), 3))
    LIB.pixel_points(
        len(pixels),
        np.ascontiguousarray(pixels, np.int64),
        owner,
        bary,
        np.ascontiguousarray(v, np.float64),
        np.ascontiguousarray(f, np.int64),
        threads,
        out,
    )
    return out


def interpolate(w, ids, v, f, threads=1):
    out = np.empty((len(w), v.shape[1]))
    LIB.interpolate(
        len(w),
        v.shape[1],
        np.ascontiguousarray(w),
        np.ascontiguousarray(ids, np.int64),
        np.ascontiguousarray(v),
        np.ascontiguousarray(f, np.int64),
        threads,
        out,
    )
    return out


def projection_distances(points, v, f, ids, w, closest, threads=1):
    dist = np.empty(len(points))
    corr = np.empty(len(points))
    LIB.projection_distances(
        len(points),
        np.ascontiguousarray(points),
        np.ascontiguousarray(v),
        np.ascontiguousarray(f, np.int64),
        np.ascontiguousarray(ids, np.int64),
        w,
        np.ascontiguousarray(closest),
        threads,
        dist,
        corr,
    )
    return dist, corr


def normal_colors(pixels, w, ids, normals, f, size=1024, threads=1):
    out = np.full((size, size, 3), (20, 23, 30), np.uint8)
    LIB.normal_colors(
        len(w),
        np.ascontiguousarray(pixels, np.int64),
        w,
        np.ascontiguousarray(ids, np.int64),
        np.ascontiguousarray(normals),
        np.ascontiguousarray(f, np.int64),
        threads,
        out,
    )
    return out


LIB.clean_faces_fast.argtypes = [N, N, D, I, ctypes.c_double, I]
LIB.clean_faces_fast.restype = N


def clean_fast(v, f):
    v = np.ascontiguousarray(v, np.float64)
    f = np.ascontiguousarray(f, np.int64)
    out = np.empty_like(f)
    n = LIB.clean_faces_fast(
        len(v), len(f), v, f, max(np.ptp(v, axis=0).max() ** 2 * 1e-16, 1e-20), out
    )
    if n < 0:
        raise RuntimeError("Native face cleanup failed")
    return np.ascontiguousarray(out[:n]), len(f) - n


_QEM = None


def simplify_qem(vertices, faces, target):
    global _QEM
    if _QEM is None:
        _QEM = ctypes.CDLL(str(Path(__file__).parent / "_native/qem_native.so"))
        _QEM.simplify.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            D,
            I,
            D,
            ctypes.c_int,
            ctypes.c_double,
            D,
            I,
            I,
            D,
            I,
        ]
        _QEM.simplify.restype = ctypes.c_int
    v = np.ascontiguousarray(vertices, np.float64)
    f, invalid = clean_fast(v, faces)
    output_v, output_f = np.empty_like(v), np.empty_like(f)
    counts, timings, counters = (
        np.zeros(4, np.int64),
        np.zeros(8),
        np.zeros(8, np.int64),
    )
    code = _QEM.simplify(
        len(v),
        len(f),
        v,
        f,
        np.zeros(len(v)),
        max(4, int(target)),
        1.0,
        output_v,
        output_f,
        counts,
        timings,
        counters,
    )
    if code:
        raise RuntimeError(f"QEM returned error {code}")
    nv, nf, collapsed, rejected = map(int, counts)
    return (
        output_v[:nv].copy(),
        output_f[:nf].copy(),
        dict(
            collapsed=collapsed,
            rejected=rejected,
            invalid_faces=invalid,
            collapse_trace=int(counters[-1]),
        ),
    )
