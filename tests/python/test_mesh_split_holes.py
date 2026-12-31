"""A cut through a pipe must not seal its bore with two overlapping disks."""

import numpy as np
import pytest

from infernux.lib import _Infernux


def _pipe(n, *, shift=0., inner=.5, outer=1., eccentricity=0.):
    vertices = np.zeros((4 * n, 8), np.float32)
    faces = []
    theta = np.arange(n) * (2 * np.pi / n)
    for ring, (r, x) in enumerate(((outer, -1), (outer, 1), (inner, 1), (inner, -1))):
        rows = vertices[ring*n:(ring+1)*n]
        rows[:, 0] = x
        rows[:, 1] = r * np.cos(theta) + shift + (eccentricity if r == inner else 0.)
        rows[:, 2] = r * np.sin(theta)
        rows[:, 4:6] = np.column_stack((np.cos(theta), np.sin(theta))) * (1 if r == outer else -1)
        for j in range(n):
            a, b = ring*n+j, ((ring+1) % 4)*n+j
            d, c = ring*n+(j+1) % n, ((ring+1) % 4)*n+(j+1) % n
            faces.extend(((a, c, b, 2+ring), (a, d, c, 2+ring)))
    return vertices, np.array(faces, np.int32)


def _check(vertices, faces, expected, probes, *, project=False, offset=.125):
    normal = np.array([1., 0., 0.])
    heights = vertices[:, 0].astype(float)
    if project:
        result = _Infernux._split_projected_mesh(vertices, faces, heights, normal, offset, 1.e-6)
    else:
        result = _Infernux._split_indexed_mesh(vertices, faces, heights-offset, normal, np.eye(3)[:, 1:].copy())
    assert result is not None and len(result) == 2
    for (v, f), sign in zip(result, [1, -1]):
        tri = v[f[:, :3]]
        cut = np.all(tri[:, :, 0] == np.float32(offset), axis=1)
        cap = tri[cut]
        assert len(cap) > 0
        assert np.all(cap[:, :, 3:6] == sign * normal)
        assert np.isfinite(cap[:, :, 6:8]).all()
        assert set(f[cut, 3]) <= set(faces[:, 3])
        a, b, c = cap[:, :, :3].astype(float).transpose(1, 0, 2)
        area = np.cross(b-a, c-a)[:, 0] * sign * .5
        assert area.sum() == pytest.approx(expected, rel=2.e-6)
        assert (area > 0).all()
        for y, z in probes:
            rel = cap[:, :, 1:3].astype(float) - [y, z]
            nxt = np.roll(rel, -1, axis=1)
            sides = rel[:, :, 0]*nxt[:, :, 1] - rel[:, :, 1]*nxt[:, :, 0]
            assert not np.any(np.all(sides * sign >= -1.e-10, axis=1))
        # Match edges by position, including the intersections on the diagonals
        # of each side quad. Dropping collinear vertices would leave T-junctions.
        _, ids = np.unique(v[:, :3], axis=0, return_inverse=True)
        t = ids.ravel()[f[:, :3]]
        edges = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        assert np.all(counts == 2)
        assert len(np.unique(edges, axis=0)) == len(edges)


@pytest.mark.parametrize("n,hard_edges", [(4, False), (8, True), (32, False), (64, True)])
def test_cut_pipe_preserves_bore_and_both_rims(n, hard_edges):
    v, f = _pipe(n, eccentricity=.125)
    if hard_edges:
        v = v[f[:, :3]].reshape(-1, 8).copy()
        f[:, :3] = np.arange(len(v)).reshape(-1, 3)
    expected = n/2 * np.sin(2*np.pi/n) * (1-.5**2)
    _check(v, f, expected, [(.15, .03), (-.1, .08)], project=hard_edges)


@pytest.mark.parametrize("n", [64, 100, 128, 256])
@pytest.mark.parametrize("offset", [-.617, -.589, -.58702, -.640996])
def test_sloping_bottle_wall_keeps_diagonal_intersections(n, offset):
    # A short tapered section between two moulded ribs. Crossing each quad
    # diagonal introduces a point almost collinear with its two neighbours.
    v, f = _pipe(n)
    theta = np.arange(n) * (2 * np.pi / n)
    for rows, (r, x) in zip(v.reshape(4, n, 8), ((.629, -.641), (.633, -.587), (.607, -.587), (.603, -.641))):
        rows[:, 0] = x
        rows[:, 1] = r * np.cos(theta)
        rows[:, 2] = r * np.sin(theta)
    outer = .629 + .004 * (offset + .641) / .054
    expected = n/2 * np.sin(2*np.pi/n) * (outer**2 - (outer - .026)**2)
    _check(v, f, expected, [(.12, -.24), (.59, .01)], project=True, offset=offset)


def test_holes_are_assigned_to_their_immediate_parent():
    # Two disjoint tubes, another smaller tube nested inside the first bore.
    pieces = [_pipe(12), _pipe(12, shift=3.), _pipe(12, inner=.1, outer=.3)]
    v = np.vstack([p for p, _ in pieces])
    f = np.vstack([q + np.array([48*i]*3+[0], np.int32) for i, (_, q) in enumerate(pieces)])
    # Swap input order so the inner wall is discovered before its container.
    np.random.default_rng(19).shuffle(f)
    expected = 3 * (2*(1-.5**2) + .3**2 - .1**2)
    _check(v, f, expected, [(.01, .03), (.41, 0.), (3.2, -.03)], project=True)


def test_intact_faces_keep_input_order_attributes_and_materials():
    v, f = _pipe(12)
    v[:, 6:] = v[:, 1:3]
    np.random.default_rng(7).shuffle(f)
    f[:, 3] = np.arange(len(f)) % 7
    heights = v[:, 0].astype(float)
    result = _Infernux._split_projected_mesh(v, f, heights, np.array([1., 0., 0.]), .125, 1.e-6)
    assert result is not None and len(result) == 2
    for side, (points, faces) in enumerate(result):
        intact = f[np.all((heights[f[:, :3]] > .125) == bool(side), axis=1)]
        prefix = faces[:len(intact)]
        assert len(intact) == 24
        np.testing.assert_array_equal(prefix[:, 3], intact[:, 3])
        np.testing.assert_array_equal(points[prefix[:, :3]], v[intact[:, :3]])


@pytest.mark.parametrize("same_winding", [True, False])
def test_nested_shells_on_an_oblique_plane(same_winding):
    # Use just the three cylindrical walls. The cut plane intersects each
    # wall once, so the expected area is independent of their open ends.
    v, f = _pipe(32, inner=.2, eccentricity=.4)
    other = v[64:].copy()
    other[:, 1] -= .8
    v = np.vstack([v, other])
    inner = f[f[:, 3] == 4]
    f = np.vstack([f[f[:, 3] == 2], inner, inner + np.array([64, 64, 64, 0], np.int32)])
    if same_winding:
        f[64:, [1, 2]] = f[64:, [2, 1]]
    normal = np.array([1., -.4, .3])
    normal /= np.linalg.norm(normal)
    heights = v[:, :3] @ normal
    result = _Infernux._split_projected_mesh(v, f, heights, normal, .125, 1.e-6)
    assert result is not None
    expected = 16 * np.sin(np.pi/16) * (1 + (2 if same_winding else -2) * .2**2) / normal[0]
    for (vertices, faces), sign in zip(result, [1, -1]):
        triangles = vertices[faces[:, :3], :3].astype(float)
        cap = triangles[np.all(np.abs(triangles @ normal - .125) < 1.e-6, axis=1)]
        a, b, c = cap.transpose(1, 0, 2)
        area = np.cross(b-a, c-a) @ (sign * normal) * .5
        assert (area > 0).all()
        assert area.sum() == pytest.approx(expected, rel=2.e-6)


def test_batch_preserves_open_bores_and_intact_faces_with_mixed_jobs():
    # Exercise the worker's raw output path, including internal projection
    # and a missed cut interleaved with differently sized split results.
    normal = np.array([1., 0., 0.])
    jobs = []
    for i, n in enumerate((8, 12, 32, 64)):
        v, f = _pipe(n, eccentricity=.125)
        v[:, 6:8] = v[:, 1:3]
        np.random.default_rng(i).shuffle(f)
        f[:, 3] = np.arange(len(f)) % 7
        heights = None if i % 2 else v[:, 0].astype(float)
        jobs.append((v, f, heights, normal, .125, 1.e-6))
    jobs.insert(1, (v, f, None, normal, 2., 1.e-6))
    batch = _Infernux._split_projected_mesh_batch(jobs)
    assert len(batch) == 5 and batch[1] == ()
    for index in (0, 2, 3, 4):
        v, f, _, _, offset, eps = jobs[index]
        h = v[:, 0].astype(float)
        single = _Infernux._split_projected_mesh(v, f, h, normal, offset, eps)
        assert single is not None and len(single) == len(batch[index]) == 2
        for side, ((points, faces), (sv, sf)) in enumerate(zip(batch[index], single)):
            np.testing.assert_array_equal(points, sv)
            np.testing.assert_array_equal(faces, sf)
            intact = f[np.all((h[f[:, :3]] > offset) == bool(side), axis=1)]
            prefix = faces[:len(intact)]
            np.testing.assert_array_equal(prefix[:, 3], intact[:, 3])
            np.testing.assert_array_equal(points[prefix[:, :3]], v[intact[:, :3]])
            tri = points[faces[:, :3], :3].astype(float)
            cap = tri[np.all(tri[:, :, 0] == offset, axis=1)]
            a, b, c = cap.transpose(1, 0, 2)
            area = np.cross(b-a, c-a)[:, 0] * (.5 - side)
            n = len(v)//4
            assert area.sum() == pytest.approx(n/2 * np.sin(2*np.pi/n) * .75, rel=2.e-6)


def test_perforated_panel_keeps_square_windows():
    # Extrude a tiled 7 x 5 panel with six square bores. Each exposed quad
    # has separate vertex indices and adds collinear points along the rim.
    holes = {(y, z) for y in (1, 3, 5) for z in (1, 3)}
    cells = {(y, z) for y in range(7) for z in range(5)} - holes
    vertices, faces = [], []

    def quad(a, b, c, d):
        i = len(vertices)
        vertices.extend((a, b, c, d))
        faces.extend(((i, i+1, i+2, 0), (i, i+2, i+3, 0)))

    for y, z in sorted(cells):
        yz = [(y, z), (y+1, z), (y+1, z+1), (y, z+1)]
        left, right = [[(x, *p) for p in yz] for x in (-1, 1)]
        quad(*reversed(left))
        quad(*right)
        for i, neighbor in enumerate(((y, z-1), (y+1, z), (y, z+1), (y-1, z))):
            if neighbor not in cells:
                j = (i+1) % 4
                quad(left[i], left[j], right[j], right[i])
    v = np.zeros((len(vertices), 8), np.float32)
    v[:, :3] = vertices
    _check(v, np.asarray(faces, np.int32), len(cells),
           [(y+.371, z+.427) for y, z in holes], project=True)


@pytest.mark.parametrize("jobs", [1, 8])
def test_batch_owns_writable_independent_outputs(jobs):
    v, f = _pipe(16)
    normal = np.array([1., 0., 0.])
    h = v[:, 0].astype(float)
    job = (v, f, h, normal, .125, 1.e-6)
    expected = _Infernux._split_projected_mesh(*job)
    results = _Infernux._split_projected_mesh_batch([job] * jobs)
    assert len(results) == jobs
    for item in results:
        for points, faces in item:
            assert points.flags.owndata and points.flags.writeable and points.flags.c_contiguous
            assert faces.flags.owndata and faces.flags.writeable and faces.flags.c_contiguous
            assert not np.shares_memory(points, v)
            assert not np.shares_memory(faces, f)
    # Discard all but one pair, overwrite all inputs and reuse the worker pool.
    points, faces = results[-1][0]
    if jobs > 1:
        results[0][0][0][:] = 0
        results[0][0][1][:] = 0
    del results
    _Infernux._split_projected_mesh_batch([job] * jobs)
    v[:] = 0
    f[:] = 0
    h[:] = 0
    np.testing.assert_array_equal(points, expected[0][0])
    np.testing.assert_array_equal(faces, expected[0][1])


def test_batch_invalid_job_does_not_publish_partial_results():
    v, f = _pipe(8)
    normal = np.array([1., 0., 0.])
    job = (v, f, None, normal, .125, 1.e-6)
    bad = f.copy()
    bad[-1, 2] = len(v)
    with pytest.raises(IndexError, match="missing vertex"):
        _Infernux._split_projected_mesh_batch([job, job, (v, bad, *job[2:]), job])
    with pytest.raises(ValueError, match="finite"):
        _Infernux._split_projected_mesh_batch([job, (v, f, np.full(len(v), np.nan), *job[3:]), job, job])
    assert _Infernux._split_projected_mesh_batch([]) == []
    assert all(len(result) == 2 for result in _Infernux._split_projected_mesh_batch([job] * 4))


@pytest.mark.parametrize("dense", [False, True])
def test_rim_does_not_require_matching_sample_positions(dense):
    # The bore is sampled at a different rate or with a large angular skew.
    # Even equal vertex counts do not guarantee a non-folding correspondence.
    n = 20
    m = 2*n if dense else n
    outer, of = _pipe(n)
    inner, inf = _pipe(m)
    theta = np.arange(m) * (2*np.pi/m)
    theta += .89 * np.sin(theta)
    yz = .78 * np.column_stack([np.cos(theta), np.sin(theta)])
    inner[2*m:, 1:3] = np.tile(yz, (2, 1))
    v = np.vstack((outer[:2*n], inner[2*m:]))
    ends = []
    for side in (0, 1):
        base = 2*n+(1-side)*m
        i = j = 0
        while i < n or j < m:
            a, c = side*n+i % n, base+j % m
            if i < n and (j+1 >= m or (i+1)*2*np.pi/n <= theta[j+1]):
                i += 1
                tri = (a, side*n+i % n, c)
            else:
                j += 1
                tri = (a, base+j % m, c)
            ends.append((*(tri if side else tri[::-1]), 5))
    bore = inf[inf[:, 3] == 4] + np.array([2*n-2*m]*3+[0], np.int32)
    f = np.vstack([of[of[:, 3] == 2], bore, np.asarray(ends, np.int32)])
    np.random.default_rng(710).shuffle(f)
    expected = n/2*np.sin(2*np.pi/n) - .78**2/2*np.sin(np.roll(theta, -1)-theta).sum()
    _check(v, f, expected, [(.21, .13), (.43, -.16)], project=True)
