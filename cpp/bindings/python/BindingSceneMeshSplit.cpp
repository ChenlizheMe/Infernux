// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "BindingSceneInternal.h"
#include <core/threading/JobSystem.h>

#include <algorithm>
#include <array>
#include <assimp/contrib/earcut-hpp/earcut.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace infernux::scene_binding
{
namespace
{
using Vertex = std::array<float, 8>; // position, normal, UV
using Face = std::array<int32_t, 4>; // three indices and a material slot
using Point = std::array<double, 3>;

template <class T> using Input = py::array_t<T, py::array::c_style>;

// Indexed vertex streams carry normals and UVs after XYZ. Projected points
// carry only XYZ and use double precision for the oriented box fit.
template <class T> py::tuple PositionCenterSpan(const Input<T> &points)
{
    if (points.ndim() != 2 || points.shape(0) == 0 || points.shape(1) < 3)
        throw py::value_error("Expected at least one XYZ position");
    if (reinterpret_cast<uintptr_t>(points.data()) % alignof(T))
        throw py::value_error("Positions must be naturally aligned");

    const auto stride = points.shape(1);
    const auto count = points.shape(0);
    std::array<T, 3> lo{}, hi{};
    lo.fill((std::numeric_limits<T>::max)());
    hi.fill(std::numeric_limits<T>::lowest());
    for (py::ssize_t i = 0; i < count; ++i) {
        const T *p = points.data() + i * stride;
        for (int axis = 0; axis < 3; ++axis) {
            const T x = p[axis];
            if (!std::isfinite(x))
                throw py::value_error("Positions must be finite");
            lo[axis] = (std::min)(x, lo[axis]);
            hi[axis] = (std::max)(x, hi[axis]);
        }
    }
    py::array_t<T> center(3), span(3);
    for (int axis = 0; axis < 3; ++axis) {
        center.mutable_data()[axis] = (lo[axis] + hi[axis]) * T(0.5);
        span.mutable_data()[axis] = hi[axis] - lo[axis];
    }
    return py::make_tuple(std::move(center), std::move(span));
}

struct PositionHash
{
    size_t operator()(const Point &p) const noexcept
    {
        size_t h = 0;
        for (auto x : p)
            h ^= std::hash<double>{}(x) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct Crossing
{
    Point position;
    int32_t first;
    struct Link
    {
        int32_t next, slot;
    };
    Link links[2]{};
    int32_t forward = -1;
    int degree = 0;
    bool visited = false;

    void Connect(int32_t next, int32_t slot)
    {
        if (degree < 2)
            links[degree] = {next, slot};
        ++degree;
    }
};

class MeshSplit
{
  public:
    MeshSplit(const float *vertices, int32_t count, const double *distances)
        : m_vertices(vertices), m_count(count), m_distances(distances)
    {
    }

    // Preserve input order for intact faces, followed by the clipped faces.
    // Use one intersection per indexed edge but weld cap connectivity by
    // position, since UV seams and flat normals duplicate the same edge.
    bool Partition(const int32_t *indices, size_t count)
    {
        // Single calls own the input through Result(); the batch binding keeps
        // each input alive until the final parallel writes have completed.
        m_indices = indices;
        for (size_t row = 0; row < count; ++row) {
            const auto *f = indices + row * 4;
            auto i = f[0], j = f[1], k = f[2], slot = f[3];
            if (i < 0 || j < 0 || k < 0 || i >= m_count || j >= m_count || k >= m_count)
                throw py::index_error("Mesh triangle references a missing vertex");
            const bool si = m_distances[i] > 0, sj = m_distances[j] > 0, sk = m_distances[k] > 0;
            if (si == sj && si == sk) {
                m_sides[si].push_back(static_cast<uint32_t>(row));
                continue;
            }
            if (si == sj) {
                i = f[2];
                j = f[0];
                k = f[1];
            } else if (si == sk) {
                i = f[1];
                j = f[2];
                k = f[0];
            }
            const auto a = Intersect(i, j);
            const auto b = Intersect(i, k);
            if (a < 0 || b < 0)
                return false;
            const bool side = m_distances[i] > 0;
            m_extra[side].push_back({i, a, b, slot});
            m_extra[!side].push_back({a, j, k, slot});
            m_extra[!side].push_back({a, k, b, slot});
            const auto x = m_points[a - m_count].first, y = m_points[b - m_count].first;
            if (x != y) {
                // Orient the section edge from the original triangle winding.
                m_points[side ? x : y].forward = side ? y : x;
                Connect(x, y, slot);
                Connect(y, x, slot);
            }
        }
        return true;
    }

    struct Ring
    {
        std::vector<int32_t> points;
        Point center{};
        int32_t slot = 0;
        std::vector<std::array<double, 2>> uv;
        double area = 0.;
        std::vector<size_t> holes;
        bool hole = false;
        bool counterclockwise = false;
    };

    bool Close(const double *normal, const double *basis)
    {
        std::vector<Ring> rings;
        for (int32_t first : m_order) {
            if (m_points[first].visited || m_points[first].degree != 2)
                continue;
            Ring ring;
            int32_t previous = -1, current = first;
            while (!m_points[current].visited && m_points[current].degree == 2) {
                auto &p = m_points[current];
                p.visited = true;
                ring.points.push_back(current);
                for (int axis = 0; axis < 3; ++axis)
                    ring.center[axis] += p.position[axis];
                auto edge = p.links[p.links[0].next == previous];
                previous = current;
                current = edge.next;
                ring.slot = edge.slot;
            }
            if (current != first || ring.points.size() < 3)
                continue;
            for (auto &x : ring.center)
                x /= static_cast<double>(ring.points.size());
            rings.push_back(std::move(ring));
        }
        if (rings.size() > 1 && !GroupHoles(rings, basis))
            return false;
        for (const auto &ring : rings) {
            if (ring.hole)
                continue;
            if (ring.holes.empty()) {
                if (!Cap(ring.points, ring.slot, ring.center, normal, basis))
                    return false;
            } else if (!CapWithHoles(ring, rings, normal)) {
                return false;
            }
        }
        return true;
    }

    // Empty means that the plane missed. None from the binding requests
    // general polygon clipping on exact decimal weld ties.
    py::tuple Result()
    {
        if (Missed())
            return py::tuple(0);
        return py::make_tuple(Compact(0), Compact(1));
    }

  private:
    int32_t Intersect(int32_t i, int32_t j)
    {
        if (i > j)
            std::swap(i, j);
        const auto key = (uint64_t(i) << 32) | uint32_t(j);
        const auto [found, inserted] = m_edges.try_emplace(key, int32_t(m_new.size()));
        if (!inserted)
            return m_count + found->second;
        double t = m_distances[i] / (m_distances[i] - m_distances[j]);
        const auto *a = m_vertices + size_t(i) * 8, *b = m_vertices + size_t(j) * 8;
        std::array<double, 8> v;
        for (int k = 0; k < 8; ++k)
            v[k] = a[k] + (double(b[k]) - a[k]) * t;

        Point rounded;
        for (int k = 0; k < 3; ++k) {
            double scaled = v[k] * 1.e7;
            rounded[k] = std::nearbyint(scaled);
            // Exact decimal ties use the reference implementation's rounding.
            if (std::abs(scaled - rounded[k]) == .5 || !(std::abs(scaled) < 0x1p52))
                return -1;
        }
        const auto first = m_weld.try_emplace(rounded, found->second).first->second;
        m_points.push_back({{v[0], v[1], v[2]}, first});
        const auto &p = m_points[first].position;
        double length = std::sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]);
        if (length <= 1.e-9)
            length = 1.;
        m_new.push_back({float(p[0]), float(p[1]), float(p[2]), float(v[3] / length), float(v[4] / length),
                         float(v[5] / length), float(v[6]), float(v[7])});
        return m_count + found->second;
    }

    void Connect(int32_t i, int32_t j, int32_t slot)
    {
        if (!m_points[i].degree)
            m_order.push_back(i);
        m_points[i].Connect(j, slot);
    }

    using UV = std::array<double, 2>;

    static bool Contains(const std::vector<UV> &ring, const UV &p)
    {
        bool inside = false;
        auto a = ring.back();
        for (const auto &b : ring) {
            if ((a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]))
                inside = !inside;
            a = b;
        }
        return inside;
    }

    bool GroupHoles(std::vector<Ring> &rings, const double *basis) const
    {
        // Loop discovery order depends on the face order. Recover the winding
        // from the original clipped edges before comparing nested boundaries.
        bool mixed = false;
        for (auto &ring : rings) {
            ring.uv.reserve(ring.points.size());
            for (auto index : ring.points) {
                // Project the actual float positions shared by the walls and caps.
                // A diagonal intersection in a tapered wall can change sides of
                // its chord on conversion. Keep the projection itself in double.
                const auto &p = m_new[index];
                ring.uv.push_back({p[0] * basis[0] + p[1] * basis[2] + p[2] * basis[4],
                                   p[0] * basis[1] + p[1] * basis[3] + p[2] * basis[5]});
            }
            const auto &ids = ring.points;
            const bool forward = m_points[ids[0]].forward == ids[1];
            const auto origin = ring.uv.front();
            for (size_t i = 0; i < ids.size(); ++i) {
                const auto next = (i + 1) % ids.size();
                if (m_points[ids[i]].forward != ids[forward ? next : (i + ids.size() - 1) % ids.size()])
                    return false;
                const auto &a = ring.uv[i], &b = ring.uv[next];
                ring.area += (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0]);
            }
            ring.counterclockwise = ring.area > 0.;
            if (!forward)
                ring.area = -ring.area;
            mixed |= (ring.area < 0.) != (rings.front().area < 0.);
        }
        // Nested solids with the same winding (e.g. material layers) are
        // independent meshes. They must retain their individual caps.
        if (!mixed)
            return true;

        std::vector<size_t> order(rings.size());
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return std::abs(rings[a].area) > std::abs(rings[b].area); });
        for (size_t i = 1; i < order.size(); ++i) {
            auto &child = rings[order[i]];
            for (size_t j = i; j-- > 0;) {
                auto &parent = rings[order[j]];
                if (!Contains(parent.uv, child.uv.front()))
                    continue;
                // A solid island in a hole starts a new polygon.
                if (!parent.hole && (child.area < 0.) != (parent.area < 0.)) {
                    child.hole = true;
                    parent.holes.push_back(order[i]);
                }
                break;
            }
        }
        return true;
    }

    static double Turn(const UV &a, const UV &b, const UV &c)
    {
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    }

    // A lathed or extruded tube often has matching samples around both
    // contours. Try an O(n) strip. Equal counts alone do not prove that the
    // rings correspond: reject a folded or degenerate strip at any edge.
    static bool TryStrip(const Ring &outer, const Ring &hole, std::vector<int32_t> &indices)
    {
        const auto n = int32_t(outer.points.size());
        if (hole.points.size() != outer.points.size())
            return false;
        int32_t a = 0, c = 0;
        double nearest = std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < n; ++j) {
            const double x = outer.uv[0][0] - hole.uv[j][0], y = outer.uv[0][1] - hole.uv[j][1];
            if (x * x + y * y < nearest) {
                c = j;
                nearest = x * x + y * y;
            }
        }
        const int32_t stepA = outer.counterclockwise ? 1 : n - 1;
        const int32_t stepB = hole.counterclockwise ? 1 : n - 1;
        indices.reserve(size_t(n) * 6);
        for (int32_t j = 0; j < n; ++j) {
            const auto b = (a + stepA) % n, d = (c + stepB) % n;
            if (Turn(outer.uv[a], outer.uv[b], hole.uv[d]) > 0. && Turn(outer.uv[a], hole.uv[d], hole.uv[c]) > 0.)
                indices.insert(indices.end(), {a, b, n + d, a, n + d, n + c});
            else if (Turn(outer.uv[a], outer.uv[b], hole.uv[c]) > 0. && Turn(outer.uv[b], hole.uv[d], hole.uv[c]) > 0.)
                indices.insert(indices.end(), {a, b, n + c, b, n + d, n + c});
            else
                return false;
            a = b;
            c = d;
        }
        return true;
    }

    static bool TriangulateRims(const Ring &outer, const std::vector<Ring> &rings, size_t countRim,
                                std::vector<int32_t> &indices)
    {
        std::vector<std::vector<UV>> polygon;
        // Ear clipping can discard collinear intersections (e.g. a cut through
        // a quad diagonal). Tessellate the corners and split those boundary
        // edges back into the exact segments shared with the clipped walls.
        struct Rim
        {
            int32_t next, end;
        };
        std::vector<Rim> rim;
        std::vector<int32_t> corners;
        polygon.reserve(1 + outer.holes.size());
        rim.reserve(countRim);
        corners.reserve(countRim);
        auto append = [&](const Ring &ring) {
            auto &contour = polygon.emplace_back();
            const auto base = int32_t(rim.size());
            const auto first = corners.size();
            const auto n = int32_t(ring.points.size());
            contour.reserve(ring.points.size());
            for (int32_t i = 0; i < n; ++i) {
                const auto &uv = ring.uv[i];
                rim.push_back({base + (i + 1) % n, -1});
                const auto &a = ring.uv[(i + n - 1) % n], &b = ring.uv[(i + 1) % n];
                const double dx = uv[0] - a[0], dy = uv[1] - a[1], ex = b[0] - uv[0], ey = b[1] - uv[1];
                // These are double projections of already quantized positions.
                // Treat only round-off as collinear. Dropping a real bend can
                // invert a narrow triangle when the boundary is restored.
                constexpr double parallel = 64. * std::numeric_limits<double>::epsilon();
                if (std::abs(dx * ey - dy * ex) <= parallel * (dx * ex + dy * ey))
                    continue;
                corners.push_back(base + i);
                // Use an oblique orthogonal frame only for earcut's horizontal hole bridges.
                // Axis-aligned bridges can meet another rim at a collinear vertex.
                // The output positions and cap UVs stay in the caller's frame.
                contour.push_back({3. * uv[0] - 4. * uv[1], 4. * uv[0] + 3. * uv[1]});
            }
            if (contour.size() < 3)
                return false;
            int32_t current = corners.back();
            for (auto i = first; i < corners.size(); ++i) {
                while (current != corners[i]) {
                    rim[current].end = corners[i];
                    current = rim[current].next;
                }
            }
            return true;
        };
        if (!append(outer))
            return false;
        for (auto hole : outer.holes)
            if (!append(rings[hole]))
                return false;

        indices = mapbox::earcut<int32_t>(polygon);
        const auto bridges = 2 * (outer.holes.size() - 1);
        if (indices.size() != 3 * (corners.size() + bridges))
            return false;
        indices.reserve(3 * (rim.size() + bridges));
        for (auto &index : indices)
            index = corners[index];
        for (size_t i = 0; i < indices.size(); i += 3) {
            for (int j = 0; j < 3; ++j) {
                const auto a = indices[i + j], b = indices[i + (j + 1) % 3];
                const auto mid = rim[a].end == b ? rim[a].next : (rim[b].end == a ? rim[b].next : -1);
                if (mid < 0 || mid == a || mid == b)
                    continue;
                if (indices.size() >= 3 * (rim.size() + bridges))
                    return false;
                const auto c = indices[i + (j + 2) % 3];
                indices[i + (j + 1) % 3] = mid;
                indices.insert(indices.end(), {mid, b, c});
                // Either side of a corner can have more segments to split.
                j = -1;
            }
        }
        return indices.size() == 3 * (rim.size() + bridges);
    }

    bool CapWithHoles(const Ring &outer, const std::vector<Ring> &rings, const double *normal)
    {
        size_t countRim = outer.points.size();
        double expected = std::abs(outer.area);
        for (auto hole : outer.holes) {
            countRim += rings[hole].points.size();
            expected -= std::abs(rings[hole].area);
        }
        if (!(expected > 0.))
            return false;
        std::vector<int32_t> indices;
        if (outer.holes.size() != 1 || !TryStrip(outer, rings[outer.holes.front()], indices)) {
            if (!TriangulateRims(outer, rings, countRim, indices))
                return false;
        }
        const auto start = m_count + int32_t(m_new.size());
        const auto count = int32_t(countRim);
        std::vector<UV> projected;
        projected.reserve(countRim);
        auto append = [&](const Ring &ring) {
            for (size_t i = 0; i < ring.points.size(); ++i) {
                const auto &p = m_points[ring.points[i]].position;
                const auto &uv = ring.uv[i];
                m_new.push_back({float(p[0]), float(p[1]), float(p[2]), float(normal[0]), float(normal[1]),
                                 float(normal[2]), float(uv[0]), float(uv[1])});
                projected.push_back(uv);
            }
        };
        append(outer);
        for (auto hole : outer.holes)
            append(rings[hole]);
        for (int32_t i = 0; i < count; ++i) {
            auto other = m_new[start - m_count + i];
            for (int j = 3; j < 6; ++j)
                other[j] = -other[j];
            m_new.push_back(other);
        }
        double covered = 0.;
        for (size_t i = 0; i < indices.size(); i += 3) {
            const auto a = start + indices[i], b = start + indices[i + 1], c = start + indices[i + 2];
            const double area = Turn(projected[indices[i]], projected[indices[i + 1]], projected[indices[i + 2]]);
            if (area <= 0.)
                return false;
            covered += area;
            m_extra[0].push_back({a, b, c, outer.slot});
            m_extra[1].push_back({a + count, c + count, b + count, outer.slot});
        }
        return std::abs(covered - expected) <= 1.e-5 * expected;
    }

    bool Cap(const std::vector<int32_t> &loop, int32_t slot, const Point &center, const double *normal,
             const double *basis)
    {
        const auto project = [basis](const Point &p, int c) {
            return p[0] * basis[c] + p[1] * basis[2 + c] + p[2] * basis[4 + c];
        };
        const auto x = project(center, 0), y = project(center, 1);
        const auto count = int32_t(loop.size());
        std::vector<std::array<double, 2>> uv(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            const auto &p = m_points[loop[i]].position;
            uv[size_t(i)] = {project(p, 0), project(p, 1)};
        }

        double minArea = std::numeric_limits<double>::infinity();
        double maxArea = -std::numeric_limits<double>::infinity();
        for (int32_t i = 0; i < count; ++i) {
            const auto &prev = uv[size_t(i ? i - 1 : count - 1)];
            const auto &cur = uv[size_t(i)];
            const double area = (prev[0] - x) * (cur[1] - y) - (prev[1] - y) * (cur[0] - x);
            minArea = (std::min)(minArea, area);
            maxArea = (std::max)(maxArea, area);
        }

        const auto start = m_count + int32_t(m_new.size());
        if (minArea > 1.e-12 || maxArea < -1.e-12) {
            const bool reverse = maxArea < -1.e-12;
            for (int32_t i = 0; i <= count; ++i) {
                const auto &p = i == count ? center : m_points[loop[i]].position;
                const double s = i == count ? x : uv[size_t(i)][0];
                const double t = i == count ? y : uv[size_t(i)][1];
                m_new.push_back({float(p[0]), float(p[1]), float(p[2]), float(normal[0]), float(normal[1]),
                                 float(normal[2]), float(s), float(t)});
            }
            for (int32_t i = 0; i <= count; ++i) {
                auto other = m_new[start - m_count + i];
                for (int j = 3; j < 6; ++j)
                    other[j] = -other[j];
                m_new.push_back(other);
            }
            for (int32_t i = 0; i < count; ++i) {
                auto a = start + i, b = start + (i + 1) % count;
                if (reverse)
                    std::swap(a, b);
                m_extra[0].push_back({a, b, start + count, slot});
                m_extra[1].push_back({a + count + 1, start + count * 2 + 1, b + count + 1, slot});
            }
            return true;
        }

        // Concave or collinear sections use exact ear clipping while preserving
        // all boundary vertices for subsequent recursive fracture cuts.
        const auto turn = [](const std::array<double, 2> &a, const std::array<double, 2> &b,
                             const std::array<double, 2> &c) {
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        };
        double signedArea2 = 0.0;
        for (int32_t i = 0; i < count; ++i) {
            const auto &prev = uv[size_t(i ? i - 1 : count - 1)];
            signedArea2 += turn({0.0, 0.0}, prev, uv[size_t(i)]);
        }
        std::vector<int32_t> ids(static_cast<size_t>(count));
        std::iota(ids.begin(), ids.end(), 0);
        if (signedArea2 < 0.0)
            std::reverse(ids.begin(), ids.end());

        std::vector<std::array<int32_t, 3>> triangles;
        if (count > 2)
            triangles.reserve(size_t(count - 2));
        while (ids.size() > 2) {
            bool clipped = false;
            const size_t m = ids.size();
            for (size_t i = 0; i < m; ++i) {
                const int32_t a = ids[i ? i - 1 : m - 1];
                const int32_t b = ids[i];
                const int32_t c = ids[i + 1 < m ? i + 1 : 0];
                const auto &p = uv[size_t(a)];
                const auto &q = uv[size_t(b)];
                const auto &r = uv[size_t(c)];
                if (turn(p, q, r) <= 1.e-11)
                    continue;
                bool blocked = false;
                for (int32_t t : ids) {
                    if (t == a || t == b || t == c)
                        continue;
                    const auto &pt = uv[size_t(t)];
                    if (turn(p, q, pt) >= -1.e-11 && turn(q, r, pt) >= -1.e-11 && turn(r, p, pt) >= -1.e-11) {
                        blocked = true;
                        break;
                    }
                }
                if (blocked)
                    continue;
                triangles.push_back({a, b, c});
                ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(i));
                clipped = true;
                break;
            }
            if (!clipped)
                break;
        }

        for (int32_t i = 0; i < count; ++i) {
            const auto &p = m_points[loop[i]].position;
            const auto &t = uv[size_t(i)];
            m_new.push_back({float(p[0]), float(p[1]), float(p[2]), float(normal[0]), float(normal[1]),
                             float(normal[2]), float(t[0]), float(t[1])});
        }
        for (int32_t i = 0; i < count; ++i) {
            auto other = m_new[start - m_count + i];
            for (int j = 3; j < 6; ++j)
                other[j] = -other[j];
            m_new.push_back(other);
        }
        for (const auto &tri : triangles) {
            m_extra[0].push_back({start + tri[0], start + tri[1], start + tri[2], slot});
            m_extra[1].push_back({start + count + tri[0], start + count + tri[2], start + count + tri[1], slot});
        }
        return true;
    }

  public:
    // A batch keeps only the compact index plan between worker phases.
    // NumPy owns the final arrays; the workers never allocate Python objects.
    struct Half
    {
        std::vector<uint32_t> original;
        std::vector<Face> extra;
        std::vector<int32_t> remap;
        int32_t count = 0;
        float *vertices = nullptr;
        int32_t *faces = nullptr;

        template <class Visit> void ForEachFace(const int32_t *indices, Visit visit) const
        {
            for (auto row : original)
                visit(indices + size_t(row) * 4);
            for (const auto &face : extra)
                visit(face.data());
        }

        py::tuple Allocate()
        {
            py::array_t<float> v({count, 8});
            py::array_t<int32_t> f({int(original.size() + extra.size()), 4});
            vertices = v.mutable_data();
            faces = f.mutable_data();
            return py::make_tuple(std::move(v), std::move(f));
        }

        void Write(const float *input, size_t vertexCount, const int32_t *indices,
                   const std::vector<Vertex> &added) const
        {
            auto *v = vertices;
            for (size_t i = 0; i < remap.size(); ++i) {
                if (remap[i] >= 0) {
                    const auto *src = i < vertexCount ? input + i * 8 : added[i - vertexCount].data();
                    v = std::copy_n(src, 8, v);
                }
            }
            auto *out = faces;
            ForEachFace(indices, [&](const int32_t *f) {
                for (int j = 0; j < 3; ++j)
                    *out++ = remap[f[j]];
                *out++ = f[3];
            });
        }
    };

    Half PrepareHalf(int side)
    {
        Half half;
        half.original = std::move(m_sides[side]);
        half.extra = std::move(m_extra[side]);
        half.remap.assign(m_count + m_new.size(), -1);
        half.ForEachFace(m_indices,
                         [&](const int32_t *f) { half.remap[f[0]] = half.remap[f[1]] = half.remap[f[2]] = 0; });
        for (auto &index : half.remap)
            if (index == 0)
                index = half.count++;
        return half;
    }

    std::vector<Vertex> TakeNewVertices()
    {
        return std::move(m_new);
    }

    bool Missed() const noexcept
    {
        return m_points.empty() && (m_sides[0].empty() || m_sides[1].empty());
    }

  private:
    py::tuple Compact(int side)
    {
        auto half = PrepareHalf(side);
        auto result = half.Allocate();
        half.Write(m_vertices, size_t(m_count), m_indices, m_new);
        return result;
    }

    const float *m_vertices;
    int32_t m_count;
    const double *m_distances;
    std::vector<Vertex> m_new;
    const int32_t *m_indices = nullptr;
    std::vector<uint32_t> m_sides[2];
    std::vector<Face> m_extra[2];
    std::vector<Crossing> m_points;
    std::vector<int32_t> m_order;
    // Most cuts cross only a few dozen edges. Keep their hash nodes local to
    // this operation, allowing larger contours to spill to the upstream heap.
    alignas(std::max_align_t) std::byte m_storage[4096];
    std::pmr::monotonic_buffer_resource m_arena{m_storage, sizeof m_storage};
    std::pmr::unordered_map<uint64_t, int32_t> m_edges{&m_arena};
    std::pmr::unordered_map<Point, int32_t, PositionHash> m_weld{&m_arena};
};

void CheckMeshStreams(const Input<float> &vertices, const Input<int32_t> &faces)
{
    if (vertices.ndim() != 2 || vertices.shape(1) != 8 || faces.ndim() != 2 || faces.shape(1) != 4)
        throw py::value_error("Expected Nx8 vertices and Mx4 faces");
    if (reinterpret_cast<uintptr_t>(vertices.data()) % alignof(float) ||
        reinterpret_cast<uintptr_t>(faces.data()) % alignof(int32_t))
        throw py::value_error("Mesh section arrays must be naturally aligned");
}

// Keep the face order and float32 intermediates for the caller's existing
// area, closure and signed volume reductions. No expanded triangle soup.
py::tuple IndexedTriangleTerms(const Input<float> &vertices, const Input<int32_t> &faces, bool surfaceOnly)
{
    CheckMeshStreams(vertices, faces);
    const auto count = faces.shape(0);
    const auto rows = surfaceOnly ? py::ssize_t(0) : count;
    py::array_t<float> lengths(count);
    py::array_t<float> offsets({rows, py::ssize_t(3)}), vectors({rows, py::ssize_t(3)});
    auto *length = lengths.mutable_data(), *offset = offsets.mutable_data(), *cross = vectors.mutable_data();
    const auto *face = faces.data();
    const auto *origin = vertices.data();
    for (py::ssize_t i = 0; i < count; ++i, face += 4) {
        for (int k = 0; k < 3; ++k)
            if (face[k] < 0 || face[k] >= vertices.shape(0))
                throw py::index_error("Mesh triangle references a missing vertex");
        const auto *a = vertices.data() + size_t(face[0]) * 8;
        const auto *b = vertices.data() + size_t(face[1]) * 8;
        const auto *c = vertices.data() + size_t(face[2]) * 8;
        const float bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2];
        const float cx = c[0] - a[0], cy = c[1] - a[1], cz = c[2] - a[2];
        const float x = by * cz - bz * cy, y = bz * cx - bx * cz, z = bx * cy - by * cx;
        length[i] = std::sqrt(x * x + y * y + z * z);
        if (!surfaceOnly) {
            if (i == 0)
                origin = a;
            for (int k = 0; k < 3; ++k)
                *offset++ = a[k] - origin[k];
            *cross++ = x;
            *cross++ = y;
            *cross++ = z;
        }
    }
    return py::make_tuple(std::move(lengths), std::move(offsets), std::move(vectors));
}

void CheckSection(const Input<float> &vertices, const Input<int32_t> &faces, const Input<double> &values,
                  const Input<double> &normal)
{
    CheckMeshStreams(vertices, faces);
    if (values.ndim() != 1 || values.shape(0) != vertices.shape(0) || normal.ndim() != 1 || normal.shape(0) != 3)
        throw py::value_error("Expected one value per vertex and an XYZ normal");
    if (reinterpret_cast<uintptr_t>(values.data()) % alignof(double) ||
        reinterpret_cast<uintptr_t>(normal.data()) % alignof(double))
        throw py::value_error("Mesh section arrays must be naturally aligned");
    // Bound the interpolated stream and both sets of cap vertices before
    // converting indices to int32_t. Each crossing contributes one segment.
    constexpr auto limit = (std::numeric_limits<int32_t>::max)();
    if (vertices.shape(0) > limit || faces.shape(0) > (limit - vertices.shape(0)) / 8)
        throw py::value_error("Mesh section exceeds the index range");
}

py::object Split(const Input<float> &vertices, const Input<int32_t> &faces, const double *distances,
                 const double *normal, const double *basis)
{
    MeshSplit split(vertices.data(), int32_t(vertices.shape(0)), distances);
    if (!split.Partition(faces.data(), faces.shape(0)) || !split.Close(normal, basis))
        return py::none();
    return split.Result();
}

py::object SplitIndexedMesh(const Input<float> &vertices, const Input<int32_t> &faces, const Input<double> &distances,
                            const Input<double> &normal, const Input<double> &basis)
{
    CheckSection(vertices, faces, distances, normal);
    if (basis.ndim() != 2 || basis.shape(0) != 3 || basis.shape(1) != 2)
        throw py::value_error("Expected a 3x2 projection");
    if (reinterpret_cast<uintptr_t>(basis.data()) % alignof(double))
        throw py::value_error("Mesh section arrays must be naturally aligned");
    return Split(vertices, faces, distances.data(), normal.data(), basis.data());
}

void ComputeCanonicalBasis(const double *n, double (&basis)[6])
{
    int axis = 0;
    for (int i = 1; i < 3; ++i)
        if (std::abs(n[i]) < std::abs(n[axis]))
            axis = i;
    const int j = (axis + 1) % 3, k = (axis + 2) % 3;
    const double length = std::sqrt(n[j] * n[j] + n[k] * n[k]);
    Point u{};
    u[j] = -n[k] / length;
    u[k] = n[j] / length;
    basis[0] = u[0];
    basis[1] = n[1] * u[2] - n[2] * u[1];
    basis[2] = u[1];
    basis[3] = n[2] * u[0] - n[0] * u[2];
    basis[4] = u[2];
    basis[5] = n[0] * u[1] - n[1] * u[0];
}

// Reuse the exact projections that selected the cutting plane. The signed
// distance test and the cap UV frame then need no intermediate NumPy arrays.
py::object SplitProjectedMesh(const Input<float> &vertices, const Input<int32_t> &faces, const Input<double> &heights,
                              const Input<double> &normal, double offset, double epsilon)
{
    CheckSection(vertices, faces, heights, normal);
    const auto *n = normal.data();
    const double norm2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if (!std::isfinite(norm2) || std::abs(norm2 - 1.) > 1.e-6 || !std::isfinite(offset) || !std::isfinite(epsilon) ||
        epsilon < 0.)
        throw py::value_error("Expected a unit normal, finite offset and non-negative corner tolerance");

    std::vector<double> d(heights.size());
    bool nearCorner = false;
    for (size_t i = 0; i < d.size(); ++i) {
        d[i] = heights.data()[i] - offset;
        if (!std::isfinite(d[i]))
            throw py::value_error("Projected distances must be finite");
        nearCorner |= std::abs(d[i]) < epsilon;
    }
    if (nearCorner) {
        // Move the entire plane once, never just the coincident vertices.
        offset += 3. * epsilon;
        for (size_t i = 0; i < d.size(); ++i)
            d[i] = heights.data()[i] - offset;
    }

    double basis[6];
    ComputeCanonicalBasis(n, basis);
    return Split(vertices, faces, d.data(), n, basis);
}

py::list SplitProjectedMeshBatch(py::sequence jobs)
{
    struct BatchJob
    {
        const float *vertices = nullptr;
        int32_t vertexCount = 0;
        const int32_t *faces = nullptr;
        size_t faceCount = 0;
        const double *heights = nullptr;
        std::array<double, 3> normal{};
        double offset = 0.0;
        double epsilon = 0.0;
        enum class Outcome
        {
            Declined,
            Missed,
            Split,
            InvalidIndex,
            NonFiniteHeight
        } outcome = Outcome::Declined;
        MeshSplit::Half left, right;
        std::vector<Vertex> added;
    };

    const size_t jobCount = py::len(jobs);
    if (jobCount == 0)
        return py::list();

    std::vector<py::object> keepAlive;
    keepAlive.reserve(jobCount * 3);
    std::vector<BatchJob> tasks(jobCount);
    constexpr auto limit = (std::numeric_limits<int32_t>::max)();
    for (size_t idx = 0; idx < jobCount; ++idx) {
        py::sequence item = py::cast<py::sequence>(jobs[idx]);
        if (py::len(item) != 6)
            throw py::value_error(
                "Each _split_projected_mesh_batch item must be (vertices, faces, heights, normal, offset, epsilon)");
        auto vArr = py::cast<Input<float>>(item[0]);
        auto fArr = py::cast<Input<int32_t>>(item[1]);
        CheckMeshStreams(vArr, fArr);
        if (vArr.shape(0) > limit || fArr.shape(0) > (limit - vArr.shape(0)) / 8)
            throw py::value_error("Mesh section exceeds the index range");

        auto nArr = py::cast<Input<double>>(item[3]);
        if (nArr.ndim() != 1 || nArr.shape(0) != 3 || reinterpret_cast<uintptr_t>(nArr.data()) % alignof(double))
            throw py::value_error("Expected an aligned 3-element float64 normal");
        const double *n = nArr.data();
        const double norm2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        const double offset = py::cast<double>(item[4]);
        const double epsilon = py::cast<double>(item[5]);
        if (!std::isfinite(norm2) || std::abs(norm2 - 1.) > 1.e-6 || !std::isfinite(offset) ||
            !std::isfinite(epsilon) || epsilon < 0.)
            throw py::value_error("Expected a unit normal, finite offset and non-negative corner tolerance");

        const double *heightsPtr = nullptr;
        if (!item[2].is_none()) {
            auto hArr = py::cast<Input<double>>(item[2]);
            if (hArr.ndim() != 1 || hArr.shape(0) != vArr.shape(0) ||
                reinterpret_cast<uintptr_t>(hArr.data()) % alignof(double))
                throw py::value_error("Expected one aligned float64 height per vertex");
            heightsPtr = hArr.data();
            keepAlive.push_back(std::move(hArr));
        }

        auto &task = tasks[idx];
        task.vertices = vArr.data();
        task.vertexCount = static_cast<int32_t>(vArr.shape(0));
        task.faces = fArr.data();
        task.faceCount = static_cast<size_t>(fArr.shape(0));
        task.heights = heightsPtr;
        task.normal = {n[0], n[1], n[2]};
        task.offset = offset;
        task.epsilon = epsilon;
        keepAlive.push_back(std::move(vArr));
        keepAlive.push_back(std::move(fArr));
    }

    auto runOne = [&](size_t idx) {
        auto &task = tasks[idx];
        std::vector<double> d(static_cast<size_t>(task.vertexCount));
        double offset = task.offset;
        bool nearCorner = false;
        for (int32_t i = 0; i < task.vertexCount; ++i) {
            const double h = task.heights ? task.heights[static_cast<size_t>(i)]
                                          : (double(task.vertices[size_t(i) * 8]) * task.normal[0] +
                                             double(task.vertices[size_t(i) * 8 + 1]) * task.normal[1] +
                                             double(task.vertices[size_t(i) * 8 + 2]) * task.normal[2]);
            if (!std::isfinite(h)) {
                task.outcome = BatchJob::Outcome::NonFiniteHeight;
                return;
            }
            d[static_cast<size_t>(i)] = h - offset;
            nearCorner |= std::abs(d[static_cast<size_t>(i)]) < task.epsilon;
        }
        if (nearCorner) {
            const double shift = 3. * task.epsilon;
            for (double &val : d)
                val -= shift;
        }
        double basis[6];
        ComputeCanonicalBasis(task.normal.data(), basis);
        MeshSplit split(task.vertices, task.vertexCount, d.data());
        try {
            if (!split.Partition(task.faces, task.faceCount) || !split.Close(task.normal.data(), basis)) {
                task.outcome = BatchJob::Outcome::Declined;
                return;
            }
        } catch (const py::index_error &) {
            task.outcome = BatchJob::Outcome::InvalidIndex;
            return;
        }
        if (split.Missed()) {
            task.outcome = BatchJob::Outcome::Missed;
            return;
        }
        task.left = split.PrepareHalf(0);
        task.right = split.PrepareHalf(1);
        task.added = split.TakeNewVertices();
        task.outcome = BatchJob::Outcome::Split;
    };

    auto parallel = [&](auto &work) {
        py::gil_scoped_release release;
        if (jobCount >= 4 && JobSystem::IsAvailable()) {
            JobSystem::Get().ParallelFor(
                static_cast<uint32_t>(jobCount), [&](uint32_t idx) { work(static_cast<size_t>(idx)); },
                JobDomain::Physics);
        } else {
            for (size_t idx = 0; idx < jobCount; ++idx)
                work(idx);
        }
    };
    parallel(runOne);

    for (const auto &task : tasks) {
        if (task.outcome == BatchJob::Outcome::NonFiniteHeight)
            throw py::value_error("Projected distances must be finite");
        if (task.outcome == BatchJob::Outcome::InvalidIndex)
            throw py::index_error("Mesh triangle references a missing vertex");
    }

    // Keep the input arrays and all output owners alive across the second
    // GIL release. Each worker writes to its own arrays, without a staging
    // vector, zero fill or a serial memcpy back into Python.
    py::list results(jobCount);
    for (size_t idx = 0; idx < jobCount; ++idx) {
        auto &task = tasks[idx];
        py::object entry;
        if (task.outcome == BatchJob::Outcome::Declined)
            entry = py::none();
        else if (task.outcome == BatchJob::Outcome::Missed)
            entry = py::tuple(0);
        else
            entry = py::make_tuple(task.left.Allocate(), task.right.Allocate());
        PyList_SET_ITEM(results.ptr(), static_cast<py::ssize_t>(idx), entry.release().ptr());
    }
    auto write = [&](size_t idx) {
        const auto &task = tasks[idx];
        if (task.outcome == BatchJob::Outcome::Split) {
            task.left.Write(task.vertices, size_t(task.vertexCount), task.faces, task.added);
            task.right.Write(task.vertices, size_t(task.vertexCount), task.faces, task.added);
        }
    };
    parallel(write);
    return results;
}

void Eigh3Symmetric(double a00, double a01, double a02, double a11, double a12, double a22, double (&basis)[3][3])
{
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kTwoThirdsPi = 2.0 * kPi / 3.0;
    const double p1 = a01 * a01 + a02 * a02 + a12 * a12;
    const double scaleSq = a00 * a00 + a11 * a11 + a22 * a22;
    if (p1 <= 1.e-24 * scaleSq) {
        basis[0][0] = 1.0;
        basis[0][1] = 0.0;
        basis[0][2] = 0.0;
        basis[1][0] = 0.0;
        basis[1][1] = 1.0;
        basis[1][2] = 0.0;
        basis[2][0] = 0.0;
        basis[2][1] = 0.0;
        basis[2][2] = 1.0;
        return;
    }
    const double q = (a00 + a11 + a22) * (1.0 / 3.0);
    const double d00 = a00 - q, d11 = a11 - q, d22 = a22 - q;
    const double p = std::sqrt((d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * p1) * (1.0 / 6.0));
    const double invP = 1.0 / p;
    const double b00 = d00 * invP, b11 = d11 * invP, b22 = d22 * invP;
    const double b01 = a01 * invP, b02 = a02 * invP, b12 = a12 * invP;
    const double r =
        0.5 * (b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02));
    const double phi = r >= 1.0 ? 0.0 : (r <= -1.0 ? kPi * (1.0 / 3.0) : std::acos(r) * (1.0 / 3.0));
    const double eig2 = q + 2.0 * p * std::cos(phi);
    const double eig0 = q + 2.0 * p * std::cos(phi + kTwoThirdsPi);
    const double eig1 = 3.0 * q - eig0 - eig2;
    const bool firstIsMin = (eig1 - eig0) >= (eig2 - eig1);
    const double lam = firstIsMin ? eig0 : eig2;
    const double r00 = a00 - lam, r11 = a11 - lam, r22 = a22 - lam;
    const double c0x = a01 * a12 - a02 * r11, c0y = a02 * a01 - r00 * a12, c0z = r00 * r11 - a01 * a01;
    const double c1x = a01 * r22 - a02 * a12, c1y = a02 * a02 - r00 * r22, c1z = r00 * a12 - a01 * a02;
    const double c2x = r11 * r22 - a12 * a12, c2y = a12 * a02 - a01 * r22, c2z = a01 * a12 - r11 * a02;
    const double n0 = c0x * c0x + c0y * c0y + c0z * c0z;
    const double n1 = c1x * c1x + c1y * c1y + c1z * c1z;
    const double n2 = c2x * c2x + c2y * c2y + c2z * c2z;
    double ux, uy, uz, un;
    if (n0 >= n1 && n0 >= n2) {
        ux = c0x;
        uy = c0y;
        uz = c0z;
        un = n0;
    } else if (n1 >= n2) {
        ux = c1x;
        uy = c1y;
        uz = c1z;
        un = n1;
    } else {
        ux = c2x;
        uy = c2y;
        uz = c2z;
        un = n2;
    }
    if (un <= 1.e-30) {
        basis[0][0] = 1.0;
        basis[0][1] = 0.0;
        basis[0][2] = 0.0;
        basis[1][0] = 0.0;
        basis[1][1] = 1.0;
        basis[1][2] = 0.0;
        basis[2][0] = 0.0;
        basis[2][1] = 0.0;
        basis[2][2] = 1.0;
        return;
    }
    const double invU = 1.0 / std::sqrt(un);
    const double u0x = ux * invU, u0y = uy * invU, u0z = uz * invU;
    double tx, ty, tz;
    if (std::abs(u0x) < 0.9) {
        tx = 0.0;
        ty = -u0z;
        tz = u0y;
    } else {
        tx = u0z;
        ty = 0.0;
        tz = -u0x;
    }
    const double invT = 1.0 / std::sqrt(tx * tx + ty * ty + tz * tz);
    const double t1x = tx * invT, t1y = ty * invT, t1z = tz * invT;
    const double t2x = u0y * t1z - u0z * t1y;
    const double t2y = u0z * t1x - u0x * t1z;
    const double t2z = u0x * t1y - u0y * t1x;
    const double ct1x = a00 * t1x + a01 * t1y + a02 * t1z;
    const double ct1y = a01 * t1x + a11 * t1y + a12 * t1z;
    const double ct1z = a02 * t1x + a12 * t1y + a22 * t1z;
    const double m11 = t1x * ct1x + t1y * ct1y + t1z * ct1z;
    const double m12 = t2x * ct1x + t2y * ct1y + t2z * ct1z;
    const double m22 = t2x * (a00 * t2x + a01 * t2y + a02 * t2z) + t2y * (a01 * t2x + a11 * t2y + a12 * t2z) +
                       t2z * (a02 * t2x + a12 * t2y + a22 * t2z);
    const double theta = 0.5 * std::atan2(2.0 * m12, m11 - m22);
    const double ct = std::cos(theta), st = std::sin(theta);
    double vax = ct * t1x + st * t2x, vay = ct * t1y + st * t2y, vaz = ct * t1z + st * t2z;
    double vbx = -st * t1x + ct * t2x, vby = -st * t1y + ct * t2y, vbz = -st * t1z + ct * t2z;
    const double ea = ct * ct * m11 + 2.0 * ct * st * m12 + st * st * m22;
    const double eb = m11 + m22 - ea;
    if (ea > eb) {
        std::swap(vax, vbx);
        std::swap(vay, vby);
        std::swap(vaz, vbz);
    }
    double e0x, e0y, e0z, e1x, e1y, e1z;
    if (firstIsMin) {
        e0x = u0x;
        e0y = u0y;
        e0z = u0z;
        e1x = vax;
        e1y = vay;
        e1z = vaz;
    } else {
        e0x = vax;
        e0y = vay;
        e0z = vaz;
        e1x = vbx;
        e1y = vby;
        e1z = vbz;
    }
    const double e2x = e0y * e1z - e0z * e1y;
    const double e2y = e0z * e1x - e0x * e1z;
    const double e2z = e0x * e1y - e0y * e1x;
    basis[0][0] = e0x;
    basis[0][1] = e1x;
    basis[0][2] = e2x;
    basis[1][0] = e0y;
    basis[1][1] = e1y;
    basis[1][2] = e2y;
    basis[2][0] = e0z;
    basis[2][1] = e1z;
    basis[2][2] = e2z;
}

std::array<double, 4> MatrixToQuatXyzw(const double (&b)[3][3])
{
    const double trace = b[0][0] + b[1][1] + b[2][2];
    if (trace > 0.0) {
        const double s = 2.0 * std::sqrt(1.0 + trace);
        return {(b[2][1] - b[1][2]) / s, (b[0][2] - b[2][0]) / s, (b[1][0] - b[0][1]) / s, s * 0.25};
    }
    if (b[0][0] >= b[1][1] && b[0][0] >= b[2][2]) {
        const double s = 2.0 * std::sqrt(1.0 + b[0][0] - b[1][1] - b[2][2]);
        return {s * 0.25, (b[0][1] + b[1][0]) / s, (b[0][2] + b[2][0]) / s, (b[2][1] - b[1][2]) / s};
    }
    if (b[1][1] >= b[2][2]) {
        const double s = 2.0 * std::sqrt(1.0 + b[1][1] - b[2][2] - b[0][0]);
        return {(b[1][0] + b[0][1]) / s, s * 0.25, (b[1][2] + b[2][1]) / s, (b[0][2] - b[2][0]) / s};
    }
    const double s = 2.0 * std::sqrt(1.0 + b[2][2] - b[0][0] - b[1][1]);
    return {(b[2][0] + b[0][2]) / s, (b[2][1] + b[1][2]) / s, s * 0.25, (b[1][0] - b[0][1]) / s};
}

py::tuple FitFragmentSkin(py::array_t<float, py::array::c_style> vertices, const Input<int32_t> &faces,
                          bool surfaceOnly, bool fitObb, double minExtent, double obbVolumeRatio)
{
    CheckMeshStreams(vertices, faces);
    if (!vertices.writeable())
        throw py::value_error("_fit_fragment_skin requires a writable vertices array");
    const py::ssize_t vCount = vertices.shape(0);
    const py::ssize_t fCount = faces.shape(0);
    if (vCount == 0)
        throw py::value_error("Expected at least one vertex");

    float *vData = vertices.mutable_data();
    const int32_t *fData = faces.data();

    float lo[3] = {(std::numeric_limits<float>::max)(), (std::numeric_limits<float>::max)(),
                   (std::numeric_limits<float>::max)()};
    float hi[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                   std::numeric_limits<float>::lowest()};
    for (py::ssize_t i = 0; i < vCount; ++i) {
        const float *p = vData + i * 8;
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(p[axis]))
                throw py::value_error("Positions must be finite");
            lo[axis] = (std::min)(lo[axis], p[axis]);
            hi[axis] = (std::max)(hi[axis], p[axis]);
        }
    }
    double center[3] = {double(lo[0] + hi[0]) * 0.5, double(lo[1] + hi[1]) * 0.5, double(lo[2] + hi[2]) * 0.5};
    const double s0 = double(hi[0] - lo[0]), s1 = double(hi[1] - lo[1]), s2 = double(hi[2] - lo[2]);

    double lengthSum = 0.0;
    double crossSum[3] = {0.0, 0.0, 0.0};
    double dotSum = 0.0;
    const float *origin = vData;
    for (py::ssize_t i = 0; i < fCount; ++i) {
        const int32_t *f = fData + i * 4;
        if (f[0] < 0 || f[1] < 0 || f[2] < 0 || f[0] >= vCount || f[1] >= vCount || f[2] >= vCount)
            throw py::index_error("Mesh triangle references a missing vertex");
        const float *a = vData + size_t(f[0]) * 8;
        const float *b = vData + size_t(f[1]) * 8;
        const float *c = vData + size_t(f[2]) * 8;
        const float bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2];
        const float cx = c[0] - a[0], cy = c[1] - a[1], cz = c[2] - a[2];
        const float x = by * cz - bz * cy, y = bz * cx - bx * cz, z = bx * cy - by * cx;
        lengthSum += double(std::sqrt(x * x + y * y + z * z));
        if (!surfaceOnly) {
            if (i == 0)
                origin = a;
            const float ox = a[0] - origin[0], oy = a[1] - origin[1], oz = a[2] - origin[2];
            crossSum[0] += double(x);
            crossSum[1] += double(y);
            crossSum[2] += double(z);
            dotSum += double(ox) * double(x) + double(oy) * double(y) + double(oz) * double(z);
        }
    }
    const double area = lengthSum * 0.5;
    double volume = 0.0;
    if (!surfaceOnly) {
        const double residual =
            std::sqrt(crossSum[0] * crossSum[0] + crossSum[1] * crossSum[1] + crossSum[2] * crossSum[2]);
        if (residual < area * 1.e-4)
            volume = std::abs(dotSum) / 6.0;
    }

    double fs0 = (std::max)(minExtent, s0);
    double fs1 = (std::max)(minExtent, s1);
    double fs2 = (std::max)(minExtent, s2);
    std::optional<std::array<double, 4>> rotation;
    if (fitObb && s0 > 0.008 && s1 > 0.008 && s2 > 0.008) {
        double a00 = 0.0, a01 = 0.0, a02 = 0.0, a11 = 0.0, a12 = 0.0, a22 = 0.0;
        for (py::ssize_t i = 0; i < vCount; ++i) {
            const float *p = vData + i * 8;
            const double dx = double(p[0]) - center[0];
            const double dy = double(p[1]) - center[1];
            const double dz = double(p[2]) - center[2];
            a00 += dx * dx;
            a01 += dx * dy;
            a02 += dx * dz;
            a11 += dy * dy;
            a12 += dy * dz;
            a22 += dz * dz;
        }
        double basis[3][3];
        Eigh3Symmetric(a00, a01, a02, a11, a12, a22, basis);
        double lLo[3] = {(std::numeric_limits<double>::max)(), (std::numeric_limits<double>::max)(),
                         (std::numeric_limits<double>::max)()};
        double lHi[3] = {std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest(),
                         std::numeric_limits<double>::lowest()};
        for (py::ssize_t i = 0; i < vCount; ++i) {
            const float *p = vData + i * 8;
            const double dx = double(p[0]) - center[0];
            const double dy = double(p[1]) - center[1];
            const double dz = double(p[2]) - center[2];
            for (int col = 0; col < 3; ++col) {
                const double proj = dx * basis[0][col] + dy * basis[1][col] + dz * basis[2][col];
                lLo[col] = (std::min)(lLo[col], proj);
                lHi[col] = (std::max)(lHi[col], proj);
            }
        }
        const double ls0 = (std::max)(minExtent, lHi[0] - lLo[0]);
        const double ls1 = (std::max)(minExtent, lHi[1] - lLo[1]);
        const double ls2 = (std::max)(minExtent, lHi[2] - lLo[2]);
        if (ls0 * ls1 * ls2 < obbVolumeRatio * (fs0 * fs1 * fs2)) {
            fs0 = ls0;
            fs1 = ls1;
            fs2 = ls2;
            rotation = MatrixToQuatXyzw(basis);
            const double offset[3] = {(lLo[0] + lHi[0]) * 0.5, (lLo[1] + lHi[1]) * 0.5, (lLo[2] + lHi[2]) * 0.5};
            for (py::ssize_t i = 0; i < vCount; ++i) {
                float *p = vData + i * 8;
                const double dx = double(p[0]) - center[0];
                const double dy = double(p[1]) - center[1];
                const double dz = double(p[2]) - center[2];
                p[0] = float(dx * basis[0][0] + dy * basis[1][0] + dz * basis[2][0] - offset[0]);
                p[1] = float(dx * basis[0][1] + dy * basis[1][1] + dz * basis[2][1] - offset[1]);
                p[2] = float(dx * basis[0][2] + dy * basis[1][2] + dz * basis[2][2] - offset[2]);
                const double nx = double(p[3]), ny = double(p[4]), nz = double(p[5]);
                p[3] = float(nx * basis[0][0] + ny * basis[1][0] + nz * basis[2][0]);
                p[4] = float(nx * basis[0][1] + ny * basis[1][1] + nz * basis[2][1]);
                p[5] = float(nx * basis[0][2] + ny * basis[1][2] + nz * basis[2][2]);
            }
            for (int row = 0; row < 3; ++row)
                center[row] += basis[row][0] * offset[0] + basis[row][1] * offset[1] + basis[row][2] * offset[2];
        }
    }
    if (!rotation) {
        const float cx = float(center[0]), cy = float(center[1]), cz = float(center[2]);
        for (py::ssize_t i = 0; i < vCount; ++i) {
            float *p = vData + i * 8;
            p[0] -= cx;
            p[1] -= cy;
            p[2] -= cz;
        }
    }
    py::object rotObj = rotation
                            ? py::object(py::make_tuple((*rotation)[0], (*rotation)[1], (*rotation)[2], (*rotation)[3]))
                            : py::none();
    return py::make_tuple(area, volume, py::make_tuple(center[0], center[1], center[2]), py::make_tuple(fs0, fs1, fs2),
                          std::move(rotObj));
}
} // namespace

void BindMeshSplit(py::module_ &m)
{
    m.def("_position_center_span", &PositionCenterSpan<float>, py::arg("points"));
    m.def("_position_center_span", &PositionCenterSpan<double>, py::arg("points"));
    m.def("_indexed_triangle_terms", &IndexedTriangleTerms, py::arg("vertices"), py::arg("faces"),
          py::arg("surface_only"));
    m.def("_split_indexed_mesh", &SplitIndexedMesh, py::arg("vertices"), py::arg("faces"), py::arg("distances"),
          py::arg("normal"), py::arg("basis"));
    m.def("_split_projected_mesh", &SplitProjectedMesh, py::arg("vertices"), py::arg("faces"), py::arg("heights"),
          py::arg("normal"), py::arg("offset"), py::arg("corner_epsilon"));
    m.def("_split_projected_mesh_batch", &SplitProjectedMeshBatch, py::arg("jobs"));
    m.def("_fit_fragment_skin", &FitFragmentSkin, py::arg("vertices"), py::arg("faces"), py::arg("surface_only"),
          py::arg("fit_obb"), py::arg("min_extent") = 0.018, py::arg("obb_volume_ratio") = 0.80);
}

} // namespace infernux::scene_binding
