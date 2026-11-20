"""Interchangeable progressive QEM implementations."""

import heapq
import time
from importlib.metadata import version
import numpy as np
import igl

BACKENDS = ("cpp", "python", "pyfqmr")


def clean_faces(v, f):
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    keep = np.zeros(len(f), bool)
    keep[first] = True
    keep &= igl.doublearea(v, f) > max(np.ptp(v, axis=0).max() ** 2 * 1e-16, 1e-20)
    f, _ = igl.bfs_orient(f[keep])
    return np.ascontiguousarray(f, np.int64)


def solve_full_pivot(matrix, rhs):
    a = matrix.copy()
    b = rhs.copy()
    columns = np.arange(3)
    pivots = []
    for k in range(3):
        col, row = np.unravel_index(np.argmax(np.abs(a[k:, k:]).T), a[k:, k:].T.shape)
        row += k
        col += k
        if a[row, col] == 0:
            return None
        a[[k, row]] = a[[row, k]]
        b[[k, row]] = b[[row, k]]
        a[:, [k, col]] = a[:, [col, k]]
        columns[[k, col]] = columns[[col, k]]
        pivots.append(abs(a[k, k]))
        for i in range(k + 1, 3):
            factor = a[i, k] / a[k, k]
            a[i, k] = 0
            a[i, k + 1 :] -= factor * a[k, k + 1 :]
            b[i] -= factor * b[k]
    if min(pivots) <= 3 * np.finfo(float).eps * max(pivots):
        return None
    x = np.zeros(3)
    for i in [2, 1, 0]:
        x[i] = (b[i] - sum(a[i, j] * x[j] for j in range(i + 1, 3))) / a[i, i]
    result = np.empty(3)
    result[columns] = x
    return result


def simplify_python(vertices, faces, target):
    """Reference edge collapse using the same cost and admissibility rules."""
    v = vertices.copy()
    f = clean_faces(v, faces)
    n = len(v)
    quadrics = np.zeros((n, 4, 4))
    inc = [set() for _ in v]
    alive = np.ones(n, bool)
    face_alive = np.ones(len(f), bool)
    generation = np.zeros(n, np.int64)
    for t, tri in enumerate(f):
        normal = np.cross(v[tri[1]] - v[tri[0]], v[tri[2]] - v[tri[0]])
        length = np.linalg.norm(normal)
        if length < 1e-20:
            face_alive[t] = False
            continue
        normal /= length
        plane = np.r_[normal, -np.dot(normal, v[tri[0]])]
        for x in tri:
            inc[x].add(t)
            quadrics[x] += np.outer(plane, plane)

    def neighbors(a):
        return set(int(x) for t in inc[a] if face_alive[t] for x in f[t] if x != a)

    def shared(a, b):
        return sorted(inc[a] & inc[b])

    boundary = np.zeros(n, bool)
    for a in range(n):
        for b in neighbors(a):
            if a < b and len(shared(a, b)) == 1:
                boundary[a] = boundary[b] = True
    heap = []
    cache = {}
    serial = 0

    def push(a, b):
        nonlocal serial
        a, b = min(a, b), max(a, b)
        if a == b or not alive[a] or not alive[b]:
            return
        signature = (int(generation[a]), int(generation[b]))
        key = (a, b)
        cached = cache.get(key)
        if cached is not None and cached[0] == signature:
            if cached[3]:
                return
            cost, point = cached[1:3]
        else:
            q = quadrics[a] + quadrics[b]

            def evaluate(point):
                x = np.r_[point, 1.0]
                return max(0.0, float(np.dot(x, q @ x)))

            point = (v[a] + v[b]) / 2
            cost = evaluate(point)
            for candidate in [v[a], v[b]]:
                c = evaluate(candidate)
                if c < cost:
                    point = candidate.copy()
                    cost = c
            if not boundary[a] and not boundary[b]:
                candidate = solve_full_pivot(q[:3, :3], -q[:3, 3])
                if candidate is not None and np.isfinite(candidate).all():
                    c = evaluate(candidate)
                    if c < cost:
                        point = candidate
                        cost = c
            else:
                delta = v[b] - v[a]
                x = np.r_[v[a], 1.0]
                d = np.r_[delta, 0.0]
                den = float(d @ (q @ d))
                if den > 1e-30:
                    t = np.clip(-float(d @ (q @ x)) / den, 0, 1)
                    candidate = v[a] + t * delta
                    c = evaluate(candidate)
                    if c < cost:
                        point = candidate
                        cost = c
        cache[key] = (signature, cost, point.copy(), True)
        serial += 1
        heapq.heappush(heap, (cost, a, b, *signature, serial, point.copy()))

    for a in range(n):
        for b in sorted(neighbors(a)):
            if a < b:
                push(a, b)
    count = int(face_alive.sum())
    collapsed = rejected = 0
    while count > target and heap:
        _, a, b, ga, gb, _, point = heapq.heappop(heap)
        if not alive[a] or not alive[b] or ga != generation[a] or gb != generation[b]:
            continue
        old = cache[(a, b)]
        cache[(a, b)] = (*old[:3], False)
        common = shared(a, b)
        if (
            not common
            or len(common) > 2
            or boundary[a] != boundary[b]
            or (boundary[a] and len(common) != 1)
        ):
            rejected += 1
            continue
        na, nb = neighbors(a), neighbors(b)
        opposite = {int(x) for t in common for x in f[t] if x != a and x != b}
        if na & nb != opposite:
            rejected += 1
            continue
        affected = sorted(inc[a] | inc[b])
        valid = len(affected) > len(common)
        for t in affected:
            if t in common:
                continue
            old = v[f[t]]
            new = old.copy()
            new[(f[t] == a) | (f[t] == b)] = point
            normal = np.cross(old[1] - old[0], old[2] - old[0])
            updated = np.cross(new[1] - new[0], new[2] - new[0])
            norm = np.linalg.norm(updated)
            if (
                norm < 1e-16
                or np.dot(normal, updated) <= 0.1 * np.linalg.norm(normal) * norm
            ):
                valid = False
                break
        if not valid:
            rejected += 1
            continue
        dirty = na | nb | {a, b}
        for t in affected:
            for x in f[t]:
                inc[x].discard(t)
        for t in affected:
            if t in common:
                face_alive[t] = False
                count -= 1
                continue
            f[t, f[t] == b] = a
            for x in f[t]:
                inc[x].add(t)
        v[a] = point
        quadrics[a] += quadrics[b]
        alive[b] = False
        inc[b].clear()
        generation[a] += 1
        generation[b] += 1
        collapsed += 1
        edges = {tuple(sorted((x, y))) for x in dirty if alive[x] for y in neighbors(x)}
        for x, y in sorted(edges):
            push(x, y)
    mapping = {}
    out_v = []
    out_f = []
    for tri in f[face_alive]:
        for x in tri:
            if int(x) not in mapping:
                mapping[int(x)] = len(out_v)
                out_v.append(v[x])
        out_f.append([mapping[int(x)] for x in tri])
    return (
        np.asarray(out_v),
        np.asarray(out_f, np.int64),
        dict(collapsed=collapsed, rejected=rejected),
    )


def simplify(vertices, faces, target, backend="cpp"):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown QEM backend: {backend}")
    v = np.ascontiguousarray(vertices, np.float64)
    f = np.ascontiguousarray(faces, np.int64)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or not np.isfinite(v).all()
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Invalid triangle mesh")
    if int(target) != target or target < 4:
        raise ValueError("target must be an integer >= 4")
    if backend == "cpp":
        try:
            from .native import simplify_qem
        except OSError as error:
            raise RuntimeError(
                "Native kernels are unavailable. Run python -m gutooth.build_native, or select --qem-backend python/pyfqmr."
            ) from error
        return simplify_qem(v, f, target)
    if backend == "python":
        return simplify_python(v, f, target)
    import pyfqmr

    if version("pyfqmr") != "0.5.0":
        raise RuntimeError("Install pyfqmr==0.5.0")
    solver = pyfqmr.Simplify()
    solver.setMesh(v, f)
    solver.simplify_mesh(
        target_count=int(target),
        aggressiveness=3,
        preserve_border=True,
        max_iterations=2000,
        verbose=False,
    )
    v, f, _ = solver.getMesh()
    return np.asarray(v, np.float64), np.asarray(f, np.int64), dict(version="0.5.0")


def downsample(vertices, faces, backend="cpp", target=16000):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown QEM backend: {backend}")
    started = time.perf_counter()
    v = vertices
    f = faces
    initial = len(f)
    level = 1
    rounds = []
    while len(f) > target:
        before = len(f)
        goal = max(target, initial // 2**level)
        v, f, info = simplify(v, f, goal, backend)
        level += 1
        rounds.append(dict(target=goal, faces=len(f), **info))
        if len(f) >= before or goal == target:
            break
    return (
        v,
        f,
        dict(
            backend=backend,
            target=target,
            actual_faces=len(f),
            progressive_halving=True,
            rounds=rounds,
            seconds=time.perf_counter() - started,
        ),
    )
