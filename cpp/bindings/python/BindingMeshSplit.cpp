// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: Apache-2.0

#include "BindingSceneInternal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory_resource>
#include <stdexcept>
#include <unordered_map>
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
        for (size_t row = 0; row < count; ++row) {
            const auto *f = indices + row * 4;
            auto i = f[0], j = f[1], k = f[2], slot = f[3];
            if (i < 0 || j < 0 || k < 0 || i >= m_count || j >= m_count || k >= m_count)
                throw py::index_error("Mesh triangle references a missing vertex");
            const bool si = m_distances[i] > 0, sj = m_distances[j] > 0, sk = m_distances[k] > 0;
            if (si == sj && si == sk) {
                m_sides[si].push_back({i, j, k, slot});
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
                Connect(x, y, slot);
                Connect(y, x, slot);
            }
        }
        return true;
    }

    bool Close(const double *normal, const double *basis)
    {
        std::vector<int32_t> loop;
        for (int32_t first : m_order) {
            if (m_points[first].visited || m_points[first].degree != 2)
                continue;
            loop.clear();
            int32_t previous = -1, current = first, slot = 0;
            Point center{};
            while (!m_points[current].visited && m_points[current].degree == 2) {
                auto &p = m_points[current];
                p.visited = true;
                loop.push_back(current);
                for (int axis = 0; axis < 3; ++axis)
                    center[axis] += p.position[axis];
                auto edge = p.links[p.links[0].next == previous];
                previous = current;
                current = edge.next;
                slot = edge.slot;
            }
            if (current != first || loop.size() < 3)
                continue;
            for (auto &x : center)
                x /= static_cast<double>(loop.size());
            if (!Cap(loop, slot, center, normal, basis))
                return false;
        }
        return true;
    }

    // Empty means that the plane missed. None from the binding requests
    // general polygon clipping, including decimal ties and concave caps.
    py::tuple Result()
    {
        if (m_points.empty() && (m_sides[0].empty() || m_sides[1].empty()))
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

    bool Cap(const std::vector<int32_t> &loop, int32_t slot, const Point &center, const double *normal,
             const double *basis)
    {
        const auto project = [basis](const Point &p, int c) {
            return p[0] * basis[c] + p[1] * basis[2 + c] + p[2] * basis[4 + c];
        };
        const auto x = project(center, 0), y = project(center, 1);
        const auto count = int32_t(loop.size());
        const auto start = m_count + int32_t(m_new.size());
        auto u = project(m_points[loop.back()].position, 0) - x;
        auto v = project(m_points[loop.back()].position, 1) - y;
        bool reverse = false;
        for (int32_t i = 0; i <= count; ++i) {
            const auto &p = i == count ? center : m_points[loop[i]].position;
            auto s = project(p, 0), t = project(p, 1);
            if (i != count) {
                double area = u * (t - y) - v * (s - x);
                // A non-star-shaped or degenerate contour needs ear clipping.
                if (std::abs(area) <= 1.e-12 || (i && (area < 0) != reverse))
                    return false;
                reverse = area < 0;
                u = s - x;
                v = t - y;
            }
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

    py::tuple Compact(int side) const
    {
        std::vector<int32_t> remap(m_count + m_new.size(), -1);
        const auto &original = m_sides[side], &extra = m_extra[side];
        for (auto *stream : {&original, &extra})
            for (const auto &f : *stream)
                remap[f[0]] = remap[f[1]] = remap[f[2]] = 0;
        int32_t count = 0;
        for (auto &index : remap)
            if (index == 0)
                index = count++;
        py::array_t<float> vertices({count, 8});
        py::array_t<int32_t> faces({int(original.size() + extra.size()), 4});
        auto *v = vertices.mutable_data();
        for (size_t i = 0; i < remap.size(); ++i) {
            if (remap[i] >= 0) {
                auto *src = i < size_t(m_count) ? m_vertices + i * 8 : m_new[i - m_count].data();
                v = std::copy_n(src, 8, v);
            }
        }
        auto *out = faces.mutable_data();
        for (auto *stream : {&original, &extra}) {
            for (const auto &f : *stream) {
                for (int j = 0; j < 3; ++j)
                    *out++ = remap[f[j]];
                *out++ = f[3];
            }
        }
        return py::make_tuple(std::move(vertices), std::move(faces));
    }

    const float *m_vertices;
    int32_t m_count;
    const double *m_distances;
    std::vector<Vertex> m_new;
    std::vector<Face> m_sides[2], m_extra[2];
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

    // Cross the least-aligned coordinate axis with the section normal.
    // Resolve ties in XYZ order so adjacent fragments keep their UVs.
    int axis = 0;
    for (int i = 1; i < 3; ++i)
        if (std::abs(n[i]) < std::abs(n[axis]))
            axis = i;
    const int j = (axis + 1) % 3, k = (axis + 2) % 3;
    const double length = std::sqrt(n[j] * n[j] + n[k] * n[k]);
    Point u{};
    u[j] = -n[k] / length;
    u[k] = n[j] / length;
    const double basis[] = {u[0], n[1] * u[2] - n[2] * u[1], u[1], n[2] * u[0] - n[0] * u[2],
                            u[2], n[0] * u[1] - n[1] * u[0]};
    return Split(vertices, faces, d.data(), n, basis);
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
}

} // namespace infernux::scene_binding
