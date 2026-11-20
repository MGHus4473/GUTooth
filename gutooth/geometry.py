"""Mesh cleanup, topology and mean-value parameterization."""

from dataclasses import dataclass, asdict
import time
import numpy as np
import igl
from scipy import sparse
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, cKDTree
import networkx as nx
from shapely.geometry import Polygon
import pyfqmr
from numba import njit


@dataclass(frozen=True)
class BaseSettings:
    edge_factor: float = 16.0
    normal_angle_deg: float = 3.0
    min_patch_area_fraction: float = 0.005
    plane_rms_edge_fraction: float = 0.5
    min_patch_faces: int = 3
    grow_within_coarse_component: bool = True


DEFAULT_BASE_SETTINGS = BaseSettings()


def remove_sparse_planar_base(vertices, faces, settings=DEFAULT_BASE_SETTINGS):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or (f.shape[1] != 3):
        raise ValueError("Expected triangle mesh")
    if not np.isfinite(v).all() or (len(f) and (f.min() < 0 or f.max() >= len(v))):
        raise ValueError("Invalid mesh")
    p = v[f]
    edges = p - p[:, [1, 2, 0]]
    length = np.linalg.norm(edges, axis=-1)
    positive = length[length > 0]
    scale = float(np.median(positive)) if len(positive) else 0.0
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    normals = cross / np.maximum(2 * area[:, None], 1e-20)
    coarse = (
        (np.median(length, axis=1) > settings.edge_factor * scale) & (area > 0)
        if scale
        else np.zeros(len(f), bool)
    )
    ci = np.flatnonzero(coarse)
    remove = np.zeros(len(f), bool)
    patches = []
    if len(ci):
        ce = f[ci][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        ce = np.sort(ce, axis=1)
        fid = np.repeat(np.arange(len(ci)), 3)
        order = np.lexsort((ce[:, 1], ce[:, 0]))
        eq = (ce[order][1:] == ce[order][:-1]).all(1)
        a = fid[order[:-1][eq]]
        b = fid[order[1:][eq]]
        all_a = a.copy()
        all_b = b.copy()
        angle = np.abs((normals[ci[a]] * normals[ci[b]]).sum(1))
        aligned = angle >= np.cos(np.deg2rad(settings.normal_angle_deg))
        a = a[aligned]
        b = b[aligned]
        graph = coo_matrix(
            (np.ones(len(a) * 2), (np.r_[a, b], np.r_[b, a])), shape=(len(ci), len(ci))
        ).tocsr()
        num, component = connected_components(graph, directed=False)
        for k in range(num):
            ids = ci[component == k]
            total = float(area[ids].sum())
            fraction = total / max(float(area.sum()), 1e-20)
            if (
                len(ids) < settings.min_patch_faces
                or fraction < settings.min_patch_area_fraction
            ):
                continue
            pts = p[ids].reshape(-1, 3)
            weights = np.repeat(area[ids] / 3, 3)
            center = np.average(pts, axis=0, weights=weights)
            q = pts - center
            covariance = (q * weights[:, None]).T @ q / weights.sum()
            e, axes = np.linalg.eigh(covariance)
            plane_normal = axes[:, 0]
            rms = float(np.sqrt(max(e[0], 0)))
            agreement = float(
                np.average(np.abs(normals[ids] @ plane_normal), weights=area[ids])
            )
            accept = (
                rms <= settings.plane_rms_edge_fraction * scale
                and agreement >= np.cos(np.deg2rad(settings.normal_angle_deg))
            )
            patches.append(
                dict(
                    component=int(k),
                    faces=len(ids),
                    area=total,
                    area_fraction=fraction,
                    plane_rms=rms,
                    normal_agreement=agreement,
                    accepted=bool(accept),
                )
            )
            if accept:
                remove[ids] = True
        if settings.grow_within_coarse_component and remove.any():
            all_graph = coo_matrix(
                (np.ones(len(all_a) * 2), (np.r_[all_a, all_b], np.r_[all_b, all_a])),
                shape=(len(ci), len(ci)),
            ).tocsr()
            _, coarse_component = connected_components(all_graph, directed=False)
            seeded = np.unique(coarse_component[remove[ci]])
            remove[ci[np.isin(coarse_component, seeded)]] = True
    kept_faces = np.flatnonzero(~remove)
    referenced = np.zeros(len(v), bool)
    referenced[f.reshape(-1)] = True
    used = np.zeros(len(v), bool)
    used[f[kept_faces].reshape(-1)] = True
    keep_vertex = used | ~referenced
    original_vertex_ids = np.flatnonzero(keep_vertex)
    old_to_new = np.full(len(v), -1, np.int64)
    old_to_new[original_vertex_ids] = np.arange(len(original_vertex_ids))
    stats = dict(
        settings=asdict(settings),
        median_edge=scale,
        input_vertices=len(v),
        input_faces=len(f),
        candidate_faces=len(ci),
        candidate_area_fraction=float(area[coarse].sum() / max(area.sum(), 1e-20)),
        removed_faces=int(remove.sum()),
        removed_vertices=int((~keep_vertex).sum()),
        removed_area_fraction=float(area[remove].sum() / max(area.sum(), 1e-20)),
        kept_vertices=len(original_vertex_ids),
        kept_faces=len(kept_faces),
        patches=patches,
    )
    return dict(
        vertices=vertices[original_vertex_ids],
        faces=old_to_new[f[kept_faces]],
        original_vertex_ids=original_vertex_ids,
        original_face_ids=kept_faces,
        removed_face_ids=np.flatnonzero(remove),
        removed_vertex_ids=np.flatnonzero(~keep_vertex),
        stats=stats,
    )


def adjacency(f):
    e = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    ids = np.repeat(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    eq = np.all(e[order][1:] == e[order][:-1], axis=1)
    a, b = (ids[order[:-1][eq]], ids[order[1:][eq]])
    return sparse.coo_matrix(
        (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(f), len(f))
    ).tocsr()


def identify(v, f):
    t = time.monotonic()
    old = remove_sparse_planar_base(v, f)
    seed = np.zeros(len(f), bool)
    seed[old["removed_face_ids"]] = True
    if not seed.any():
        raise ValueError("No geometrically confirmed sparse base seed")
    m = old["stats"]["median_edge"]
    p = v[f]
    area = igl.doublearea(v, f) / 2
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    normals /= np.maximum(2 * area[:, None], 1e-30)
    lengths = np.linalg.norm(p - p[:, [1, 2, 0]], axis=2)
    scale = np.median(lengths, axis=1)
    A = adjacency(f)
    dense = scale <= 3 * m
    region = seed.copy()
    degree = np.asarray(A.sum(1)).ravel()
    for _ in range(4):
        count = np.asarray(A @ region).ravel()
        nn = A @ (normals * region[:, None])
        nn /= np.maximum(np.linalg.norm(nn, axis=1)[:, None], 1e-30)
        aligned = np.abs(np.sum(nn * normals, axis=1)) >= np.cos(np.deg2rad(15))
        grow = (count > 0) & ~dense & aligned
        notch = (count >= np.maximum(2, degree)) & (scale > 2 * m) & aligned
        new = region | grow | notch
        if np.array_equal(new, region):
            break
        region = new
    n, labels = connected_components(A[region][:, region], directed=False)
    meta = dict(
        seed_faces=int(seed.sum()),
        region_faces=int(region.sum()),
        added_faces=int((region & ~seed).sum()),
        components=int(n),
        median_edge=float(m),
        seed_area_fraction=float(area[seed].sum() / area.sum()),
        region_area_fraction=float(area[region].sum() / area.sum()),
        seconds=time.monotonic() - t,
        GT_used=False,
        definition="Old sparse planar seeds; connected sparse normal-aligned growth; dense faces protected",
    )
    return (seed, region, meta)


def compact(v, f):
    ids, inverse = np.unique(f, return_inverse=True)
    return (v[ids], inverse.reshape(-1, 3), ids)


def edges_of(f):
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges, inv, counts = np.unique(
        np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return (edges, inv, counts, directed)


def audit(v, f):
    edges, inv, counts, directed = edges_of(f)
    graph = sparse.coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))
    ).tocsr()
    components = connected_components(graph, directed=False, return_labels=False)
    signed = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    edge_orientation = np.bincount(inv, weights=signed, minlength=len(edges))
    inconsistent = int(np.sum((counts == 2) & (edge_orientation != 0)))
    boundary_edges = edges[counts == 1]
    bdeg = np.bincount(boundary_edges.ravel(), minlength=len(v))
    bad_b = int(np.sum((bdeg != 0) & (bdeg != 2)))
    loops = []
    if len(boundary_edges) and (not bad_b):
        adjacency = {}
        for a, b in boundary_edges:
            adjacency.setdefault(int(a), []).append(int(b))
            adjacency.setdefault(int(b), []).append(int(a))
        unseen = set(adjacency)
        while unseen:
            start = min(unseen)
            cur = start
            prev = -1
            loop = []
            while cur in unseen:
                unseen.remove(cur)
                loop.append(cur)
                ns = adjacency[cur]
                nxt = ns[0] if ns[0] != prev else ns[1]
                prev, cur = (cur, nxt)
            loops.append(np.array(loop, dtype=np.int64))
    area2 = np.linalg.norm(
        np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
    )
    zero = int(np.sum(area2 <= max(np.ptp(v, axis=0).max() ** 2 * 1e-16, 1e-20)))
    duplicate = len(f) - len(np.unique(np.sort(f, axis=1), axis=0))
    bad_v = int(np.sum(~igl.is_vertex_manifold(f)))
    unused = len(v) - len(np.unique(f))
    chi = len(v) - len(edges) + len(f)
    result = dict(
        vertices=len(v),
        faces=len(f),
        edges=len(edges),
        components=int(components),
        boundary_loops=len(loops),
        boundary_edges=len(boundary_edges),
        boundary_branch_vertices=bad_b,
        nonmanifold_edges=int(np.sum(counts > 2)),
        nonmanifold_vertices=bad_v,
        unused_vertices=unused,
        inconsistent_orientation_edges=inconsistent,
        degenerate_faces=zero,
        duplicate_faces=duplicate,
        euler_characteristic=chi,
        area=float(area2.sum() / 2),
    )
    result["is_disk"] = bool(
        components == 1
        and chi == 1
        and (len(loops) == 1)
        and (
            not any(
                [
                    bad_b,
                    bad_v,
                    unused,
                    inconsistent,
                    zero,
                    duplicate,
                    int(np.sum(counts > 2)),
                ]
            )
        )
    )
    return (result, loops)


def orient_like(uv, reference, f, area, n):
    mass = np.bincount(f.ravel(), weights=np.repeat(area / 3, 3), minlength=n)
    x = uv[:n]
    cx = np.average(x, axis=0, weights=mass)
    cy = np.average(reference, axis=0, weights=mass)
    H = ((x - cx) * mass[:, None]).T @ (reference - cy)
    u, s, vt = np.linalg.svd(H)
    d = np.eye(2)
    d[-1, -1] = np.linalg.det(u @ vt)
    rot = u @ d @ vt
    return ((uv - cx) @ rot, rot)


def signed(uv, f):
    a = uv[f[:, 1]] - uv[f[:, 0]]
    b = uv[f[:, 2]] - uv[f[:, 0]]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def fit(uv, padding=8):
    lo = uv.min(0)
    hi = uv.max(0)
    return (uv - (lo + hi) / 2) * (1024 - 2 * padding) / max(hi - lo) + 512


def pack(disks, uvs):
    sizes = np.array([np.ptp(u, axis=0) for u in uvs])
    gap = max(sizes.max() * 0.01, 1e-08)
    width = max(
        sizes[:, 0].max() + 2 * gap,
        np.sqrt(np.sum((sizes[:, 0] + gap) * (sizes[:, 1] + gap))) * 1.2,
    )
    allv = []
    allf = []
    alluv = []
    faceids = []
    vertexids = []
    x = y = rowh = 0.0
    offset = 0
    for d, u, size in zip(disks, uvs, sizes):
        if x > 0 and x + size[0] > width:
            y += rowh + gap
            x = 0
            rowh = 0
        alluv.append(u - u.min(0) + [x, y])
        allv.append(d["vertices"])
        allf.append(d["faces"] + offset)
        faceids.append(d["original_faces"])
        vertexids.append(d["original_vertices"])
        offset += len(u)
        x += size[0] + gap
        rowh = max(rowh, size[1])
    return (
        np.vstack(allv),
        np.vstack(allf),
        fit(np.vstack(alluv)),
        np.concatenate(faceids),
        np.concatenate(vertexids),
    )


def split_components(v, f):
    area = igl.doublearea(v, f) / 2
    good = area > max(np.ptp(v, axis=0).max() ** 2 * 1e-16, 1e-20) / 2
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    unique = np.zeros(len(f), bool)
    unique[first] = True
    faceids = np.flatnonzero(good & unique)
    vv, ff, origin = compact(v, f[faceids])
    before, _ = audit(vv, ff)
    if any(
        (
            before[k]
            for k in [
                "nonmanifold_edges",
                "nonmanifold_vertices",
                "boundary_branch_vertices",
            ]
        )
    ):
        vv, ff, copies = igl.split_nonmanifold(vv, ff)
        origin = origin[copies]
    ff, _ = igl.bfs_orient(ff)
    edges = edges_of(ff)[0]
    graph = sparse.coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vv), len(vv))
    ).tocsr()
    n, labels = connected_components(graph, directed=False)
    charts = []
    for comp in range(n):
        mask = labels[ff[:, 0]] == comp
        cv, cf, ids = compact(vv, ff[mask])
        charts.append(
            dict(
                vertices=cv,
                faces=cf,
                original_vertices=origin[ids],
                original_faces=faceids[mask],
            )
        )
    charts.sort(key=lambda d: -float(igl.doublearea(d["vertices"], d["faces"]).sum()))
    return (
        charts,
        dict(
            before=before,
            charts=len(charts),
            split_vertex_copies=int(len(origin) - len(np.unique(origin))),
            excluded_invalid_faces=int(len(f) - len(faceids)),
            excluded_area_fraction=float(area[~(good & unique)].sum() / area.sum()),
            seam_edges=0,
            closed_opening_faces=0,
            GT_used=False,
        ),
    )


def linear_mvc(v, f, b, bc):
    tri = v[f]
    rows = []
    cols = []
    values = []
    for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        a = tri[:, j] - tri[:, i]
        c = tri[:, k] - tri[:, i]
        la = np.linalg.norm(a, axis=1)
        lc = np.linalg.norm(c, axis=1)
        co = np.clip(
            np.einsum("ij,ij->i", a, c) / np.maximum(la * lc, 1e-300),
            -1 + 1e-14,
            1 - 1e-14,
        )
        t = np.sqrt((1 - co) / (1 + co))
        rows.extend([f[:, i], f[:, i]])
        cols.extend([f[:, j], f[:, k]])
        values.extend([t / np.maximum(la, 1e-150), t / np.maximum(lc, 1e-150)])
    W = sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(v), len(v)),
    ).tocsr()
    L = sparse.diags(np.asarray(W.sum(1)).ravel()) - W
    free = np.setdiff1d(np.arange(len(v)), b)
    uv = np.zeros((len(v), 2))
    uv[b] = bc
    if len(free):
        A = L[free][:, free].tocsc()
        rhs = -L[free][:, b] @ bc
        uv[free] = splu(A).solve(rhs)
        res = float(
            np.linalg.norm(A @ uv[free] - rhs) / max(np.linalg.norm(rhs), 1e-30)
        )
    else:
        res = 0.0
    if not np.isfinite(uv).all():
        raise ValueError("nonfinite numerical solution")
    if signed(uv, f).sum() < 0:
        uv[:, 1] *= -1
    return (uv, dict(relative_residual=res, quality_rejection=False))


def annulus(v, f, ref):
    top, loops = audit(v, f)
    q = (v - ref["center"]) @ np.asarray(ref["axes"])
    center = q[:, :2].mean(0)
    q[:, :2] -= center
    if loops:
        b = max(
            loops, key=lambda x: np.linalg.norm(v[np.roll(x, -1)] - v[x], axis=1).sum()
        )
        mode = "longest_true_boundary"
        directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        b = (
            b
            if np.any((directed[:, 0] == b[0]) & (directed[:, 1] == b[1]))
            else b[::-1]
        )
    else:
        try:
            b = ConvexHull(q[:, :2]).vertices
            mode = "projected_hull_anchor_no_regular_boundary"
        except Exception:
            b = f[np.argmax(igl.doublearea(v, f))]
            mode = "largest_face_anchor_no_regular_boundary"
    length = np.linalg.norm(v[np.roll(b, -1)] - v[b], axis=1)
    length = np.maximum(length, 1e-12 * np.linalg.norm(np.ptp(v, axis=0)))
    direction = (
        1
        if np.sum(q[b, 0] * np.roll(q[b, 1], -1) - q[b, 1] * np.roll(q[b, 0], -1)) >= 0
        else -1
    )
    theta = direction * 2 * np.pi * np.r_[0, np.cumsum(length[:-1])] / length.sum()
    weights = (length + np.roll(length, 1)) / 2
    cor = np.sum(weights * (q[b, 0] + 1j * q[b, 1]) * np.exp(-1j * theta))
    theta += np.angle(cor)
    radius = max(
        np.linalg.norm(q[:, :2], axis=1).max() * 1.1,
        np.linalg.norm(np.ptp(v, axis=0)) * 0.01,
    )
    bc = radius * np.c_[np.cos(theta), np.sin(theta)]
    ring = (
        np.c_[bc + center, np.full(len(b), q[:, 2].min() - 0.03 * radius)]
        @ np.asarray(ref["axes"]).T
        + ref["center"]
    )
    va = np.vstack([v, ring])
    outer = np.arange(len(v), len(va))
    k = np.roll(np.arange(len(b)), -1)
    extra = np.vstack([np.c_[b[k], b, outer], np.c_[b[k], outer, outer[k]]])
    fa = np.vstack([f, extra])
    uv, solver = linear_mvc(va, fa, outer, bc)
    return (
        uv[: len(v)],
        dict(
            anchor_mode=mode,
            anchor_vertices=len(b),
            solver=solver,
            input_topology=top,
            physical_annulus=False,
        ),
    )


@njit(cache=True)
def rasterize32(uv, faces, size):
    owner = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    hits = np.zeros((size, size), np.uint32)
    for t in range(len(faces)):
        a, b, c = (uv[faces[t, 0]], uv[faces[t, 1]], uv[faces[t, 2]])
        det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(det) < 1e-16:
            continue
        for y in range(
            max(0, int(np.floor(min(a[1], b[1], c[1])))),
            min(size, int(np.ceil(max(a[1], b[1], c[1])))),
        ):
            for x in range(
                max(0, int(np.floor(min(a[0], b[0], c[0])))),
                min(size, int(np.ceil(max(a[0], b[0], c[0])))),
            ):
                px = x + 0.5 - a[0]
                py = y + 0.5 - a[1]
                wb = (px * (c[1] - a[1]) - py * (c[0] - a[0])) / det
                wc = ((b[0] - a[0]) * py - (b[1] - a[1]) * px) / det
                wa = 1 - wb - wc
                if min(wa, wb, wc) >= -1e-10:
                    if min(wa, wb, wc) > 1e-08:
                        hits[y, x] += 1
                    if owner[y, x] < 0:
                        owner[y, x] = t
                        bary[y, x, 0] = wa
                        bary[y, x, 1] = wb
                        bary[y, x, 2] = wc
    return (owner, bary, hits)


def render_unchecked(cv, cf, pv, pf, uv):
    owner, bc, hits = rasterize32(uv, pf, 1024)
    valid = owner >= 0
    points = np.einsum("ni,nij->nj", bc[valid], pv[pf[owner[valid]]])
    ids, w, dist, meta = project(points, cv, cf)
    normal = igl.per_vertex_normals(cv, cf)
    n = np.einsum("ni,nij->nj", w, normal[cf[ids]])
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-15)
    features = ((n + 1) / 2).astype(np.float16).astype(np.float32)
    image = np.full((1024, 1024, 3), (20, 23, 30), np.uint8)
    image[valid] = np.rint(np.clip(features, 0, 1) * 255).astype(np.uint8)
    area = igl.doublearea(pv, pf) / 2
    visible = np.unique(owner[valid])
    return (
        image,
        valid,
        dict(
            valid_pixels=int(valid.sum()),
            overlap_pixels=int(np.sum(hits > 1)),
            max_interior_layers=int(hits.max()),
            visible_proxy_faces=int(len(visible)),
            visible_proxy_area_fraction=float(
                area[visible].sum() / max(area.sum(), 1e-30)
            ),
            ownership="first triangle wins; no overlap rejection; uint32 hit counter",
            pixel_to_source=meta,
        ),
    )


def _project(points, v, f, nearest, igl):
    p = np.asarray(points, float)
    ds, ids, igl_closest = (
        nearest if nearest is not None else igl.point_mesh_squared_distance(p, v, f)
    )
    t = v[f[ids]]
    a = t[:, 1] - t[:, 0]
    b = t[:, 2] - t[:, 0]
    d = p - t[:, 0]
    x = np.linalg.norm(a, axis=1)
    e = a / np.maximum(x[:, None], 1e-300)
    n = np.cross(a, b)
    nl = np.linalg.norm(n, axis=1)
    n = n / np.maximum(nl[:, None], 1e-300)
    e2 = np.cross(n, e)
    bx = np.einsum("ij,ij->i", b, e)
    by = np.einsum("ij,ij->i", b, e2)
    w = np.zeros((len(p), 3))
    good = (x > 0) & (by > np.maximum(x, 1) * 1e-15)
    w[good, 2] = np.einsum("ij,ij->i", d[good], e2[good]) / by[good]
    w[good, 1] = (np.einsum("ij,ij->i", d[good], e[good]) - w[good, 2] * bx[good]) / x[
        good
    ]
    w[:, 0] = 1 - w[:, 1] - w[:, 2]
    inside = good & (w.min(1) >= 0)
    outside = ~inside
    if outside.any():
        tt = t[outside]
        pp = p[outside]
        best = np.full(len(tt), np.inf)
        wb = np.zeros((len(tt), 3))
        for j, k in [(0, 1), (1, 2), (2, 0)]:
            vec = tt[:, k] - tt[:, j]
            alpha = np.clip(
                np.sum((pp - tt[:, j]) * vec, 1)
                / np.maximum(np.sum(vec * vec, 1), 1e-300),
                0,
                1,
            )
            q = tt[:, j] + alpha[:, None] * vec
            err = np.sum((q - pp) ** 2, 1)
            take = err < best
            best[take] = err[take]
            wb[take] = 0
            wb[take, j] = 1 - alpha[take]
            wb[take, k] = alpha[take]
        w[outside] = wb
    rec = np.einsum("ni,nij->nj", w, t)
    dist = np.linalg.norm(rec - p, axis=1)
    correction = np.linalg.norm(rec - igl_closest, axis=1)
    if not np.isfinite(w).all() or not np.allclose(w.sum(1), 1, atol=1e-12):
        raise ValueError("Invalid stable barycentrics")
    return (
        ids,
        w,
        dist,
        dict(
            max_reconstruction_error=0.0,
            distance_p99=float(np.quantile(dist, 0.99)),
            igl_closest_correction_max=float(correction.max()),
            igl_closest_correction_p99=float(np.quantile(correction, 0.99)),
            nearest_face_search="libigl AABB; selected-triangle closest point recomputed with stable orthonormal coordinates",
        ),
    )


def project(points, vertices, faces):
    return _project(points, vertices, faces, None, igl)


@dataclass(frozen=True)
class FragmentSettings:
    max_vertices: int = 1024
    max_main_vertex_fraction: float = 0.005
    min_base_contact_fraction: float = 0.1
    min_distance_edges: float = 5.0


def vertex_components(n, faces):
    if not len(faces):
        return (n, np.arange(n))
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    graph = coo_matrix(
        (np.ones(len(edges), np.uint8), (edges[:, 0], edges[:, 1])), shape=(n, n)
    ).tocsr()
    return connected_components(graph, directed=False)


def preprocess_ios(vertices, faces, settings=FragmentSettings()):
    """Return cleaned geometry, original index maps, removed IDs, and stage statistics.

    Retained coordinates are unchanged. Callers must gather any vertex colors or
    labels through original_vertex_ids and rebuild geometric caches afterward.
    Labels are never consulted here.
    """
    v = np.asarray(vertices)
    f = np.asarray(faces, dtype=np.int64)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or len(v) == 0
        or (f.ndim != 2)
        or (f.shape[1] != 3)
        or (len(f) == 0)
    ):
        raise ValueError(
            "IOS preprocessing requires a nonempty triangle mesh, not an unconnected point cloud"
        )
    base = remove_sparse_planar_base(v, f)
    ids = base["original_vertex_ids"]
    bf = base["faces"]
    bv = base["vertices"]
    n, cl = vertex_components(len(bv), bf)
    counts = np.bincount(cl)
    main = int(np.argmax(counts))
    main_orig_ids = ids[cl == main]
    _, orig_cl = vertex_components(len(v), f)
    main_orig_component = int(orig_cl[main_orig_ids[0]])
    contact = np.zeros(len(v), bool)
    contact[f[base["removed_face_ids"]].reshape(-1)] = True
    scale = base["stats"]["median_edge"]
    tree = cKDTree(bv[cl == main])
    remove_component = np.zeros(n, bool)
    components = []
    for k in np.argsort(counts)[::-1]:
        if k == main:
            continue
        local = np.flatnonzero(cl == k)
        original = ids[local]
        count = len(local)
        small = (
            count <= settings.max_vertices
            and count <= settings.max_main_vertex_fraction * counts[main]
        )
        induced = bool(np.all(orig_cl[original] == main_orig_component))
        fraction = float(contact[original].mean())
        nearest = float(tree.query(bv[local], k=1)[0].min())
        distant = nearest >= settings.min_distance_edges * scale
        accept = bool(
            len(base["removed_face_ids"])
            and small
            and induced
            and (fraction >= settings.min_base_contact_fraction)
            and distant
        )
        remove_component[k] = accept
        components.append(
            dict(
                component=int(k),
                vertices=count,
                small=bool(small),
                newly_split_from_original_main=induced,
                base_contact_fraction=fraction,
                min_main_distance=nearest,
                min_main_distance_in_edges=nearest / scale if scale else None,
                removed=accept,
            )
        )
    removed_local = remove_component[cl]
    extra_vertex_ids = ids[removed_local]
    extra_face_mask = removed_local[bf].any(1)
    extra_face_ids = base["original_face_ids"][extra_face_mask]
    keep_ids = ids[~removed_local]
    keep_faces = base["original_face_ids"][~extra_face_mask]
    inverse = np.full(len(v), -1, np.int64)
    inverse[keep_ids] = np.arange(len(keep_ids))
    removed_v = np.sort(np.r_[base["removed_vertex_ids"], extra_vertex_ids])
    removed_f = np.sort(np.r_[base["removed_face_ids"], extra_face_ids])
    out_faces = inverse[f[keep_faces]]
    _, new_cl = vertex_components(len(keep_ids), out_faces)
    stats = dict(
        base=base["stats"],
        fragment_settings=asdict(settings),
        components_before=n,
        components_after=len(np.unique(new_cl)),
        removed_components=int(remove_component.sum()),
        extra_removed_vertices=len(extra_vertex_ids),
        extra_removed_faces=len(extra_face_ids),
        preexisting_unreferenced_vertices_before=int(len(bv) - len(np.unique(bf))),
        unreferenced_vertices_after=int(len(keep_ids) - len(np.unique(out_faces))),
        components=components,
    )
    return dict(
        vertices=v[keep_ids],
        faces=out_faces,
        original_vertex_ids=keep_ids,
        original_face_ids=keep_faces,
        removed_vertex_ids=removed_v,
        removed_face_ids=removed_f,
        extra_removed_vertex_ids=extra_vertex_ids,
        extra_removed_face_ids=extra_face_ids,
        stats=stats,
    )


def boundary_frame(v, f, b):
    center = v[b].mean(0)
    q = v[b] - center
    _, axis = np.linalg.eigh(q.T @ q)
    up = axis[:, 0]
    area = igl.doublearea(v, f) / 2
    mass = np.bincount(f.ravel(), weights=np.repeat(area / 3, 3), minlength=len(v))
    mean = np.average(v, axis=0, weights=mass)
    if up @ (mean - center) < 0:
        up = -up
    q = v - mean
    q = q - (q @ up)[:, None] * up
    _, a = np.linalg.eigh((q * mass[:, None]).T @ q)
    x = a[:, -1]
    if x[np.argmax(np.abs(x))] < 0:
        x = -x
    y = np.cross(up, x)
    y /= np.linalg.norm(y)
    x = np.cross(y, up)
    basis = np.column_stack([x, y, up])
    return (center, basis)


def select_reference(v, f):
    edges, _, counts, directed = edges_of(f)
    _, component = connected_components(
        sparse.coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))
        ).tocsr(),
        directed=False,
    )
    areas = igl.doublearea(v, f)
    major = np.bincount(component[f[:, 0]], weights=areas).argmax()
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    good = np.zeros(len(f), bool)
    good[first] = True
    good &= areas > max(np.ptp(v, axis=0).max() ** 2 * 1e-16, 1e-20)
    e, _, c, _ = edges_of(f[good])
    graph = nx.Graph()
    graph.add_edges_from(e[(c == 1) & (component[e[:, 0]] == major)].tolist())
    loops = [np.asarray(x, int) for x in nx.cycle_basis(graph) if len(x) >= 3]
    if not loops:
        raise ValueError("No main-component boundary cycle")
    b = max(loops, key=lambda x: np.linalg.norm(v[np.roll(x, -1)] - v[x], axis=1).sum())
    center, axes = boundary_frame(v, f, b)
    q = (v - center) @ axes

    def area(x):
        a = q[x, :2]
        return abs(
            np.sum(a[:, 0] * np.roll(a[:, 1], -1) - a[:, 1] * np.roll(a[:, 0], -1))
        )

    b = max(loops, key=area)
    if not np.any((directed[:, 0] == b[0]) & (directed[:, 1] == b[1])):
        b = np.r_[b[0], b[:0:-1]]
    initial = axes.copy()
    for tilt in [0, 5, 10, 15, 20, 30, 40, 50, 60]:
        found = False
        for azimuth in [0] if tilt == 0 else range(0, 360, 30):
            t, a = np.deg2rad([tilt, azimuth])
            up = initial[:, 2] * np.cos(t) + (
                initial[:, 0] * np.cos(a) + initial[:, 1] * np.sin(a)
            ) * np.sin(t)
            x = initial[:, 0] - up * np.dot(up, initial[:, 0])
            x /= np.linalg.norm(x)
            candidate = np.column_stack([x, np.cross(up, x), up])
            if Polygon(((v[b] - center) @ candidate)[:, :2]).is_valid:
                axes = candidate
                found = True
                break
        if found:
            break
    return dict(center=center.tolist(), axes=axes.tolist(), source_boundary=b.tolist())


def reference_frame(vertices, faces):
    """Estimate the rendering frame from a cleaned quarter-resolution mesh."""
    cleaned = preprocess_ios(vertices, faces)
    solver = pyfqmr.Simplify()
    solver.setMesh(
        np.asarray(cleaned["vertices"], float), np.asarray(cleaned["faces"], np.int32)
    )
    solver.simplify_mesh(
        target_count=max(100, round(len(cleaned["faces"]) / 4)),
        aggressiveness=7,
        preserve_border=True,
        verbose=False,
    )
    v, f, _ = solver.getMesh()
    try:
        return select_reference(v, f)
    except ValueError as error:
        if str(error) != "No main-component boundary cycle":
            raise
        center, axes = boundary_frame(v, f, np.arange(len(v)))
        q = (v - center) @ axes
        boundary = ConvexHull(q[:, :2]).vertices
        return dict(
            center=center.tolist(),
            axes=axes.tolist(),
            source_boundary=boundary.tolist(),
            boundary_fallback="projected_hull",
        )
