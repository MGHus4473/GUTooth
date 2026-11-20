#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <igl/AABB.h>
#include <igl/bfs_orient.h>
#include <limits>
#include <omp.h>
#include <string>
#include <unordered_set>
#include <vector>

using MatrixV = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
using MatrixF = Eigen::Matrix<int64_t, Eigen::Dynamic, Eigen::Dynamic>;
struct Mesh {
  std::vector<double> v;
  std::vector<int64_t> f;
};
struct FaceKey {
  std::array<int64_t, 3> v;
  bool operator==(const FaceKey &o) const { return v == o.v; }
};
struct FaceHash {
  size_t operator()(const FaceKey &k) const {
    uint64_t h = 1469598103934665603ULL;
    for (auto x : k.v) {
      h ^= uint64_t(x);
      h *= 1099511628211ULL;
    }
    return h;
  }
};
static void skip(const char *&p, const char *end) {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\r'))
    ++p;
}
static bool number(const char *&p, const char *end, double &x) {
  skip(p, end);
  if (p < end && *p == '+')
    ++p;
  auto r = std::from_chars(p, end, x);
  if (r.ec != std::errc())
    return false;
  p = r.ptr;
  return std::isfinite(x);
}
static void cross(const double *a, const double *b, double *c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
}
static double dot(const double *a, const double *b) {
  return (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
}
static double einsum_dot(const double *a, const double *b) {
  return (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1];
}
static double norm(const double *a) { return std::sqrt(dot(a, a)); }
extern "C" {
void *read_obj(const char *path, int64_t *sizes) {
  try {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
      return nullptr;
    auto bytes = input.tellg();
    if (bytes < 0)
      return nullptr;
    std::string s(size_t(bytes), '\0');
    input.seekg(0);
    input.read(s.data(), s.size());
    if (!input)
      return nullptr;
    Mesh m;
    m.v.reserve(s.size() / 20);
    m.f.reserve(s.size() / 12);
    const char *p = s.data();
    const char *end = p + s.size();
    while (p < end) {
      const char *stop =
          static_cast<const char *>(std::memchr(p, '\n', size_t(end - p)));
      if (!stop)
        stop = end;
      const char *line = p;
      p = stop < end ? stop + 1 : end;
      skip(line, stop);
      if (line == stop || *line == '#')
        continue;
      if (*line == 'v' && line + 1 < stop &&
          (line[1] == ' ' || line[1] == '\t')) {
        ++line;
        double v[3];
        for (auto &x : v)
          if (!number(line, stop, x))
            return nullptr;
        skip(line, stop);
        // Optional vertex RGB is ignored, matching the geometry-only reader.
        if (line < stop && *line != '#') {
          double rgb[3];
          for (auto &channel : rgb)
            if (!number(line, stop, channel))
              return nullptr;
          skip(line, stop);
          if (line < stop && *line != '#')
            return nullptr;
        }
        m.v.insert(m.v.end(), v, v + 3);
      } else if (*line == 'f' && line + 1 < stop &&
                 (line[1] == ' ' || line[1] == '\t')) {
        ++line;
        int64_t f[3];
        for (auto &x : f) {
          skip(line, stop);
          if (line < stop && *line == '+')
            ++line;
          auto r = std::from_chars(line, stop, x);
          if (r.ec != std::errc() || x == 0)
            return nullptr;
          line = r.ptr;
          while (line < stop && *line != ' ' && *line != '\t' && *line != '\r')
            ++line;
          x = x < 0 ? int64_t(m.v.size() / 3) + x : x - 1;
          if (x < 0)
            return nullptr;
        }
        skip(line, stop);
        if (line < stop && *line != '#')
          return nullptr;
        m.f.insert(m.f.end(), f, f + 3);
      }
    }
    if (m.v.empty() || m.f.empty())
      return nullptr;
    for (auto x : m.f)
      if (size_t(x) >= m.v.size() / 3)
        return nullptr;
    sizes[0] = m.v.size() / 3;
    sizes[1] = m.f.size() / 3;
    return new Mesh(std::move(m));
  } catch (...) {
    return nullptr;
  }
}
void copy_mesh(void *ptr, double *v, int64_t *f) {
  auto &m = *static_cast<Mesh *>(ptr);
  std::copy(m.v.begin(), m.v.end(), v);
  std::copy(m.f.begin(), m.f.end(), f);
}
void free_mesh(void *ptr) { delete static_cast<Mesh *>(ptr); }
int64_t clean_faces_fast(int64_t nv, int64_t nf, const double *v,
                         const int64_t *f, double threshold, int64_t *output) {
  try {
    size_t capacity = 1;
    while (capacity < size_t(nf) * 2)
      capacity <<= 1;
    std::vector<int64_t> slots(capacity, -1);
    std::vector<FaceKey> keys;
    keys.reserve(nf);
    std::vector<int64_t> selected;
    selected.reserve(nf * 3);
    for (int64_t t = 0; t < nf; ++t) {
      FaceKey key{{f[3 * t], f[3 * t + 1], f[3 * t + 2]}};
      std::sort(key.v.begin(), key.v.end());
      size_t slot = FaceHash{}(key) & (capacity - 1);
      while (slots[slot] >= 0 && !(keys[slots[slot]] == key))
        slot = (slot + 1) & (capacity - 1);
      if (slots[slot] >= 0)
        continue;
      slots[slot] = keys.size();
      keys.push_back(key);
      double area2 = 0.;
      for (int d = 0; d < 3; ++d) {
        int e = (d + 1) % 3;
        double rx = v[3 * f[3 * t] + d] - v[3 * f[3 * t + 2] + d],
               sx = v[3 * f[3 * t + 1] + d] - v[3 * f[3 * t + 2] + d],
               ry = v[3 * f[3 * t] + e] - v[3 * f[3 * t + 2] + e],
               sy = v[3 * f[3 * t + 1] + e] - v[3 * f[3 * t + 2] + e];
        double a = rx * sy - ry * sx;
        area2 += a * a;
      }
      if (std::sqrt(area2) > threshold)
        selected.insert(selected.end(), f + 3 * t, f + 3 * t + 3);
    }
    const int64_t n = selected.size() / 3;
    if (!n)
      return 0;
    MatrixF in(n, 3), out;
    for (int64_t t = 0; t < n; ++t)
      for (int j = 0; j < 3; ++j)
        in(t, j) = selected[3 * t + j];
    Eigen::Matrix<int64_t, Eigen::Dynamic, 1> labels;
    igl::bfs_orient(in, out, labels);
    for (int64_t t = 0; t < n; ++t)
      for (int j = 0; j < 3; ++j)
        output[3 * t + j] = out(t, j);
    return n;
  } catch (...) {
    return -1;
  }
}
void rasterize(int64_t nf, const double *uv, const int64_t *f, int size,
               int threads, int32_t *owner, float *bary, uint32_t *hits) {
#pragma omp parallel num_threads(threads)
  {
    int tid = omp_get_thread_num(), nt = omp_get_num_threads(),
        lo = size * tid / nt, hi = size * (tid + 1) / nt;
    for (int k = lo * size; k < hi * size; ++k) {
      owner[k] = -1;
      hits[k] = 0;
      bary[3 * k] = bary[3 * k + 1] = bary[3 * k + 2] = 0;
    }
    for (int64_t t = 0; t < nf; ++t) {
      const double *a = uv + 2 * f[3 * t], *b = uv + 2 * f[3 * t + 1],
                   *c = uv + 2 * f[3 * t + 2];
      double det =
          (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      if (std::abs(det) < 1e-16)
        continue;
      int yl = std::max(lo, int(std::floor(std::min({a[1], b[1], c[1]})))),
          yh = std::min(hi, int(std::ceil(std::max({a[1], b[1], c[1]}))));
      int xl = std::max(0, int(std::floor(std::min({a[0], b[0], c[0]})))),
          xh = std::min(size, int(std::ceil(std::max({a[0], b[0], c[0]}))));
      for (int y = yl; y < yh; ++y)
        for (int x = xl; x < xh; ++x) {
          double px = x + .5 - a[0], py = y + .5 - a[1];
          double wb = (px * (c[1] - a[1]) - py * (c[0] - a[0])) / det,
                 wc = ((b[0] - a[0]) * py - (b[1] - a[1]) * px) / det,
                 wa = 1 - wb - wc;
          if (std::min({wa, wb, wc}) >= -1e-10) {
            int k = y * size + x;
            if (std::min({wa, wb, wc}) > 1e-8)
              hits[k]++;
            if (owner[k] < 0) {
              owner[k] = t;
              bary[3 * k] = wa;
              bary[3 * k + 1] = wb;
              bary[3 * k + 2] = wc;
            }
          }
        }
    }
  }
}
int nearest(int64_t nv, int64_t nf, int64_t np, const double *xyz,
            const int64_t *tri, const double *points, int threads, double *ds,
            int64_t *ids, double *closest) {
  try {
    MatrixV v(nv, 3);
    MatrixF f(nf, 3);
    for (int64_t i = 0; i < nv; ++i)
      for (int j = 0; j < 3; ++j)
        v(i, j) = xyz[3 * i + j];
    for (int64_t i = 0; i < nf; ++i)
      for (int j = 0; j < 3; ++j)
        f(i, j) = tri[3 * i + j];
    igl::AABB<MatrixV, 3> tree;
    tree.init(v, f);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t i = 0; i < np; ++i) {
      Eigen::RowVector3d p(points[3 * i], points[3 * i + 1], points[3 * i + 2]),
          c;
      int hit = -1;
      ds[i] = tree.squared_distance(v, f, p, hit, c);
      ids[i] = hit;
      for (int j = 0; j < 3; ++j)
        closest[3 * i + j] = c[j];
    }
    return 0;
  } catch (...) {
    return -1;
  }
}
void barycentric(int64_t n, const double *points, const double *v,
                 const int64_t *f, const int64_t *ids, int threads,
                 double *weights) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const double *p = points + 3 * i;
    const int64_t *tri = f + 3 * ids[i];
    double a[3], b[3], d[3], e[3], normal[3], e2[3];
    for (int j = 0; j < 3; ++j) {
      a[j] = v[3 * tri[1] + j] - v[3 * tri[0] + j];
      b[j] = v[3 * tri[2] + j] - v[3 * tri[0] + j];
      d[j] = p[j] - v[3 * tri[0] + j];
    }
    double x = norm(a);
    for (int j = 0; j < 3; ++j)
      e[j] = a[j] / std::max(x, 1e-300);
    cross(a, b, normal);
    double nl = norm(normal);
    for (int j = 0; j < 3; ++j)
      normal[j] /= std::max(nl, 1e-300);
    cross(normal, e, e2);
    double bx = einsum_dot(b, e), by = einsum_dot(b, e2), w[3] = {1., 0., 0.};
    bool good = x > 0 && by > std::max(x, 1.) * 1e-15;
    if (good) {
      w[2] = einsum_dot(d, e2) / by;
      w[1] = (einsum_dot(d, e) - w[2] * bx) / x;
      w[0] = 1 - w[1] - w[2];
    }
    if (!good || std::min({w[0], w[1], w[2]}) < 0) {
      double best = std::numeric_limits<double>::infinity();
      for (int j = 0; j < 3; ++j) {
        int k = (j + 1) % 3;
        double vec[3], delta[3], err[3];
        for (int h = 0; h < 3; ++h) {
          vec[h] = v[3 * tri[k] + h] - v[3 * tri[j] + h];
          delta[h] = p[h] - v[3 * tri[j] + h];
        }
        double alpha = std::clamp(
            dot(delta, vec) / std::max(dot(vec, vec), 1e-300), 0., 1.);
        for (int h = 0; h < 3; ++h)
          err[h] = v[3 * tri[j] + h] + alpha * vec[h] - p[h];
        double dist = dot(err, err);
        if (dist < best) {
          best = dist;
          w[0] = w[1] = w[2] = 0;
          w[j] = 1 - alpha;
          w[k] = alpha;
        }
      }
    }
    for (int j = 0; j < 3; ++j)
      weights[3 * i + j] = w[j];
  }
}
void pixel_points(int64_t n, const int64_t *pixels, const int32_t *owner,
                  const float *bary, const double *v, const int64_t *f,
                  int threads, double *points) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    int64_t pixel = pixels[i];
    const auto *tri = f + 3 * owner[pixel];
    for (int d = 0; d < 3; ++d)
      points[3 * i + d] = (double(bary[3 * pixel]) * v[3 * tri[0] + d] +
                           double(bary[3 * pixel + 1]) * v[3 * tri[1] + d]) +
                          double(bary[3 * pixel + 2]) * v[3 * tri[2] + d];
  }
}
void interpolate(int64_t n, int dimensions, const double *weights,
                 const int64_t *ids, const double *v, const int64_t *f,
                 int threads, double *output) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const auto *tri = f + 3 * ids[i];
    for (int d = 0; d < dimensions; ++d)
      output[dimensions * i + d] =
          (weights[3 * i] * v[dimensions * tri[0] + d] +
           weights[3 * i + 1] * v[dimensions * tri[1] + d]) +
          weights[3 * i + 2] * v[dimensions * tri[2] + d];
  }
}
void projection_distances(int64_t n, const double *points, const double *v,
                          const int64_t *f, const int64_t *ids,
                          const double *weights, const double *closest,
                          int threads, double *distances, double *corrections) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const auto *tri = f + 3 * ids[i];
    double dp[3], dc[3];
    for (int d = 0; d < 3; ++d) {
      double rec = (weights[3 * i] * v[3 * tri[0] + d] +
                    weights[3 * i + 1] * v[3 * tri[1] + d]) +
                   weights[3 * i + 2] * v[3 * tri[2] + d];
      dp[d] = rec - points[3 * i + d];
      dc[d] = rec - closest[3 * i + d];
    }
    distances[i] = norm(dp);
    corrections[i] = norm(dc);
  }
}
void normal_colors(int64_t n, const int64_t *pixels, const double *weights,
                   const int64_t *ids, const double *normals,
                   const int64_t *faces, int threads, uint8_t *image) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const auto *tri = faces + 3 * ids[i];
    double nn[3];
    for (int d = 0; d < 3; ++d)
      nn[d] = (weights[3 * i] * normals[3 * tri[0] + d] +
               weights[3 * i + 1] * normals[3 * tri[1] + d]) +
              weights[3 * i + 2] * normals[3 * tri[2] + d];
    double len = std::max(norm(nn), 1e-15);
    for (int d = 0; d < 3; ++d) {
      double feature = (nn[d] / len + 1) / 2;
      _Float16 half = static_cast<_Float16>(feature);
      float full = static_cast<float>(half);
      float scaled = std::clamp(full, 0.f, 1.f) * 255.f;
      image[3 * pixels[i] + d] = uint8_t(std::nearbyint(scaled));
    }
  }
}
}
