#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef FAST
#define FAST 1
#endif
#ifndef PROFILE
#define PROFILE 0
#endif
#ifndef DEDUP
#define DEDUP 0
#endif
using V = Eigen::Vector3d;
using Q = Eigen::Matrix4d;
// Small incident-face sets avoid per-update node allocations.
struct IncidentFaces {
  std::vector<int> items;
  void insert(int x) {
    if (std::find(items.begin(), items.end(), x) == items.end())
      items.push_back(x);
  }
  void erase(int x) {
    auto it = std::find(items.begin(), items.end(), x);
    if (it != items.end()) {
      *it = items.back();
      items.pop_back();
    }
  }
  void clear() { items.clear(); }
  auto begin() const { return items.begin(); }
  auto end() const { return items.end(); }
};

using Clock = std::chrono::steady_clock;
static double now() {
  if constexpr (PROFILE)
    return std::chrono::duration<double>(Clock::now().time_since_epoch())
        .count();
  else
    return 0.;
}
struct Edge {
  double cost;
  int a, b, va, vb;
  V p;
  bool operator<(const Edge &o) const {
    if (cost != o.cost)
      return cost > o.cost;
    return a != o.a ? a > o.a : b > o.b;
  }
};
struct Cached {
  double cost;
  V p;
  int ga, gb;
  bool queued = false;
};
static uint64_t key(int a, int b) {
  return (uint64_t(uint32_t(a)) << 32) | uint32_t(b);
}
static void unique_sort(std::vector<int> &x) {
  std::sort(x.begin(), x.end());
  x.erase(std::unique(x.begin(), x.end()), x.end());
}
extern "C" int simplify(int nv, int nf, const double *xyz, const long long *tri,
                        const double *curv, int target, double negative_weight,
                        double *outv, long long *outf, long long *counts,
                        double *timings, long long *metrics) {
  try {
    double start = now();
    for (int i = 0; i < 8; i++)
      timings[i] = 0.;
    for (int i = 0; i < 8; i++)
      metrics[i] = 0;
    std::vector<V> v(nv);
    std::vector<Q> q(nv, Q::Zero());
    std::vector<double> h(curv, curv + nv);
    std::vector<int> ver(nv), alive(nv, 1), fa(nf, 1), boundary(nv),
        geo_ver(nv), adj_valid(nv);
    std::vector<Eigen::Vector3i> f(nf);
    std::vector<IncidentFaces> inc(nv);
    std::vector<std::vector<int>> adj;
    std::vector<V> fn;
    std::vector<double> fnorm;
    if constexpr (FAST) {
      adj.resize(nv);
      fn.resize(nf);
      fnorm.resize(nf);
    }
    for (int i = 0; i < nv; i++)
      v[i] = V(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]);
    for (int i = 0; i < nf; i++) {
      f[i] = Eigen::Vector3i(tri[3 * i], tri[3 * i + 1], tri[3 * i + 2]);
      V n = (v[f[i][1]] - v[f[i][0]]).cross(v[f[i][2]] - v[f[i][0]]);
      if constexpr (FAST) {
        fn[i] = n;
        fnorm[i] = n.norm();
      }
      if (n.norm() < 1e-20) {
        fa[i] = 0;
        continue;
      }
      n.normalize();
      Eigen::Vector4d p(n[0], n[1], n[2], -n.dot(v[f[i][0]]));
      for (int j = 0; j < 3; j++) {
        inc[f[i][j]].insert(i);
        q[f[i][j]] += p * p.transpose();
      }
    }
    auto neighbors = [&](int a) -> decltype(auto) {
      metrics[2]++;
      if constexpr (FAST) {
        if (adj_valid[a]) {
          metrics[3]++;
          return (adj[a]);
        }
        auto &result = adj[a];
        result.clear();
        for (int t : inc[a])
          if (fa[t])
            for (int j = 0; j < 3; j++)
              if (f[t][j] != a)
                result.push_back(f[t][j]);
        unique_sort(result);
        adj_valid[a] = 1;
        return (result);
      } else {
        std::set<int> result;
        for (int t : inc[a])
          if (fa[t])
            for (int j = 0; j < 3; j++)
              if (f[t][j] != a)
                result.insert(f[t][j]);
        return std::vector<int>(result.begin(), result.end());
      }
    };
    // Reuse scratch storage; the shared-face reference is consumed before the
    // next call.
    std::vector<int> shared_faces;
    shared_faces.reserve(4);
    auto shared = [&](int a, int b) -> const std::vector<int> & {
      auto &out = shared_faces;
      out.clear();
      for (int t : inc[a])
        if (fa[t] && (f[t].array() == b).any())
          out.push_back(t);
      return out;
    };
    for (int a = 0; a < nv; a++)
      for (int b : neighbors(a))
        if (b > a && shared(a, b).size() == 1)
          boundary[a] = boundary[b] = 1;
    std::priority_queue<Edge> heap;
    std::unordered_map<uint64_t, Cached> cache;
    if constexpr (FAST)
      cache.reserve(size_t(nf) * 2);
    timings[0] += now() - start;
    auto push = [&](int a, int b) {
      double t0 = now();
      if (a > b)
        std::swap(a, b);
      if (!alive[a] || !alive[b] || a == b) {
        timings[1] += now() - t0;
        return;
      }
      V p;
      double cost;
      bool hit = false, already_queued = false;
      Cached *entry = nullptr;
      if constexpr (FAST) {
        auto it = cache.find(key(a, b));
        if (it != cache.end())
          entry = &it->second;
        if (entry && entry->ga == geo_ver[a] && entry->gb == geo_ver[b]) {
          p = it->second.p;
          cost = it->second.cost;
          hit = true;
          already_queued = it->second.queued;
          metrics[1]++;
        }
      }
      if (!hit) {
        metrics[0]++;
        Q sum = q[a] + q[b];
        auto eval = [&](V p) {
          Eigen::Vector4d x(p[0], p[1], p[2], 1);
          return std::max(0., x.dot(sum * x));
        };
        p = (v[a] + v[b]) / 2;
        cost = eval(p);
        for (V x : {v[a], v[b]})
          if (eval(x) < cost) {
            p = x;
            cost = eval(x);
          }
        if (!boundary[a] && !boundary[b]) {
          Eigen::Matrix3d A = sum.block<3, 3>(0, 0);
          Eigen::Vector3d rhs = -sum.block<3, 1>(0, 3);
          Eigen::FullPivLU<Eigen::Matrix3d> lu(A);
          if (lu.isInvertible()) {
            V x = lu.solve(rhs);
            double c = eval(x);
            if (x.allFinite() && c < cost) {
              p = x;
              cost = c;
            }
          }
        } else {
          V d = v[b] - v[a];
          Eigen::Vector4d x(v[a][0], v[a][1], v[a][2], 1),
              dd(d[0], d[1], d[2], 0);
          double den = dd.dot(sum * dd);
          if (den > 1e-30) {
            double t = std::max(0., std::min(1., -dd.dot(sum * x) / den));
            V z = v[a] + t * d;
            if (eval(z) < cost) {
              p = z;
              cost = eval(z);
            }
          }
        }
        double weight = (h[a] + h[b] < 0) ? negative_weight : 1.;
        cost *= weight;
        if constexpr (FAST) {
          if (!entry)
            entry = &cache.try_emplace(key(a, b)).first->second;
          *entry = {cost, p, geo_ver[a], geo_ver[b]};
        }
      }
      timings[1] += now() - t0;
      if constexpr (DEDUP) {
        if (already_queued)
          return;
      }
      t0 = now();
      heap.push({cost, a, b, DEDUP ? geo_ver[a] : ver[a],
                 DEDUP ? geo_ver[b] : ver[b], p});
      if constexpr (DEDUP)
        entry->queued = true;
      metrics[4]++;
      timings[5] += now() - t0;
    };
    start = now();
    double cb = timings[1], qb = timings[5];
    for (int a = 0; a < nv; a++)
      for (int b : neighbors(a))
        if (a < b)
          push(a, b);
    timings[5] += now() - start - (timings[1] - cb) - (timings[5] - qb);
    int nface = 0, collapses = 0, rejected = 0;
    for (int x : fa)
      nface += x;
    uint64_t trace = 1469598103934665603ULL;
    auto mix = [&](uint64_t x) {
      trace ^= x;
      trace *= 1099511628211ULL;
    };
    // Scratch buffers retain capacity between collapses without changing
    // traversal order.
    std::vector<int> intersection, opposite, affected, dirty;
    intersection.reserve(32);
    opposite.reserve(4);
    affected.reserve(64);
    dirty.reserve(32);
    std::vector<uint64_t> edges;
    edges.reserve(256);
    while (nface > target && !heap.empty()) {
      start = now();
      Edge e = heap.top();
      heap.pop();
      metrics[5]++;
      int a = e.a, b = e.b;
      bool stale = !alive[a] || !alive[b] ||
                   (DEDUP ? geo_ver[a] : ver[a]) != e.va ||
                   (DEDUP ? geo_ver[b] : ver[b]) != e.vb;
      if constexpr (DEDUP) {
        if (!stale)
          cache[key(a, b)].queued = false;
      }
      timings[5] += now() - start;
      if (stale) {
        metrics[6]++;
        continue;
      }
      start = now();
      const auto &sh = shared(a, b);
      if (sh.empty() || sh.size() > 2 || boundary[a] != boundary[b] ||
          (boundary[a] && sh.size() != 1)) {
        rejected++;
        timings[2] += now() - start;
        continue;
      }
      // These references are used only before adjacency invalidation below.
      const auto &na = neighbors(a);
      const auto &nb = neighbors(b);
      intersection.clear();
      opposite.clear();
      std::set_intersection(na.begin(), na.end(), nb.begin(), nb.end(),
                            std::back_inserter(intersection));
      for (int t : sh)
        for (int j = 0; j < 3; j++)
          if (f[t][j] != a && f[t][j] != b)
            opposite.push_back(f[t][j]);
      unique_sort(opposite);
      if (intersection != opposite) {
        rejected++;
        timings[2] += now() - start;
        continue;
      }
      affected.clear();
      for (int t : inc[a])
        if (fa[t])
          affected.push_back(t);
      for (int t : inc[b])
        if (fa[t])
          affected.push_back(t);
      unique_sort(affected);
      bool valid = affected.size() > sh.size();
      timings[2] += now() - start;
      start = now();
      for (int t : affected) {
        if (std::find(sh.begin(), sh.end(), t) != sh.end())
          continue;
        V x[3], y[3];
        for (int j = 0; j < 3; j++) {
          x[j] = v[f[t][j]];
          y[j] = (f[t][j] == a || f[t][j] == b) ? e.p : x[j];
        }
        V n, nn = (y[1] - y[0]).cross(y[2] - y[0]);
        if constexpr (FAST)
          n = fn[t];
        else
          n = (x[1] - x[0]).cross(x[2] - x[0]);
        double norm;
        if constexpr (FAST)
          norm = fnorm[t];
        else
          norm = n.norm();
        if (nn.norm() < 1e-16 || n.dot(nn) <= .1 * norm * nn.norm()) {
          valid = false;
          break;
        }
      }
      timings[3] += now() - start;
      if (!valid) {
        rejected++;
        continue;
      }
      start = now();
      dirty.assign(na.begin(), na.end());
      dirty.insert(dirty.end(), nb.begin(), nb.end());
      dirty.push_back(a);
      dirty.push_back(b);
      unique_sort(dirty);
      for (int t : affected)
        for (int j = 0; j < 3; j++)
          inc[f[t][j]].erase(t);
      for (int t : affected) {
        if (std::find(sh.begin(), sh.end(), t) != sh.end()) {
          fa[t] = 0;
          nface--;
          continue;
        }
        for (int j = 0; j < 3; j++)
          if (f[t][j] == b)
            f[t][j] = a;
        for (int j = 0; j < 3; j++)
          inc[f[t][j]].insert(t);
      }
      v[a] = e.p;
      q[a] += q[b];
      h[a] = (h[a] + h[b]) / 2;
      alive[b] = 0;
      inc[b].clear();
      collapses++;
      if constexpr (FAST) {
        geo_ver[a]++;
        geo_ver[b]++;
        for (int x : dirty)
          adj_valid[x] = 0;
        for (int t : affected)
          if (fa[t]) {
            fn[t] = (v[f[t][1]] - v[f[t][0]]).cross(v[f[t][2]] - v[f[t][0]]);
            fnorm[t] = fn[t].norm();
          }
      }
      for (int x : dirty)
        ver[x]++;
      mix(uint64_t(a));
      mix(uint64_t(b));
      for (int k = 0; k < 3; k++) {
        uint64_t bits;
        double value = e.p[k];
        std::memcpy(&bits, &value, sizeof(bits));
        mix(bits);
      }
      timings[4] += now() - start;
      start = now();
      cb = timings[1];
      qb = timings[5];
      if constexpr (FAST) {
        edges.clear();
        for (int x : dirty)
          if (alive[x])
            for (int y : neighbors(x))
              edges.push_back(key(std::min(x, y), std::max(x, y)));
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        for (auto edge : edges)
          push(int(edge >> 32), int(edge & 0xffffffffULL));
      } else {
        std::set<std::pair<int, int>> edges;
        for (int x : dirty)
          if (alive[x])
            for (int y : neighbors(x))
              edges.insert({std::min(x, y), std::max(x, y)});
        for (auto pair : edges)
          push(pair.first, pair.second);
      }
      timings[5] += now() - start - (timings[1] - cb) - (timings[5] - qb);
    }
    start = now();
    std::vector<int> mapping(nv, -1);
    int used = 0, nt = 0;
    for (int t = 0; t < nf; t++)
      if (fa[t])
        for (int j = 0; j < 3; j++)
          if (mapping[f[t][j]] < 0) {
            int a = f[t][j];
            mapping[a] = used;
            for (int k = 0; k < 3; k++)
              outv[3 * used + k] = v[a][k];
            used++;
          }
    for (int t = 0; t < nf; t++)
      if (fa[t]) {
        for (int j = 0; j < 3; j++)
          outf[3 * nt + j] = mapping[f[t][j]];
        nt++;
      }
    timings[6] += now() - start;
    counts[0] = used;
    counts[1] = nt;
    counts[2] = collapses;
    counts[3] = rejected;
    metrics[7] = static_cast<long long>(trace);
    return 0;
  } catch (...) {
    return -1;
  }
}
