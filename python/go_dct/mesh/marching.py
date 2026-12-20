"""Marching cubes over the observed voxels of a sparse grid."""

from functools import cache

import numpy as np
import torch
from jaxtyping import Bool, Float, Int64
from torch import Tensor

from . import _marching_tables
from .voxels import find, pack, unpack

# skimage's `FLT_EPSILON`, which is `numpy.spacing(1.0)`.
_EPS = float(np.spacing(1.0))

# Free high bits in voxel keys, for the vertex keys `4 * key + axis`.
_MARGIN = 2


class _Tiler:
    """Triangulates cells with the marching-cubes lookup tables.

    - Like `skimage.measure.marching_cubes`, the tiler resolves ambiguous
      cases with face and interior tests, but triangulates many cells at once.
    - `tiles` holds each tiling (the triangles of one case, configuration
      and subcase) in a row of up to 12 triangles, padded with -1.
      Triangles are given as edge numbers, where 12 is the cell's center.
    - `corner`, `corner_key`, `vertex_corners` and `vertex_key` describe
      where a cell's corners and vertices are.

    Args:
        device: torch device.
    """

    def __init__(self, device: torch.device) -> None:
        tables = _marching_tables.Tables.load()
        rows, ntri = [], []
        self.start: dict[str, int] = {}
        self.subcases: dict[str, int] = {}
        n = 0
        for name, t in tables.tilings.items():
            # [config][triangle][3] or [config][subcase][triangle][3]
            t = t.astype(np.int64)
            self.start[name] = n
            self.subcases[name] = t.shape[1] if t.ndim == 4 else 1
            t = t.reshape(-1, 3 * t.shape[-2])
            n += len(t)
            rows.append(np.pad(t, ((0, 0), (0, 36 - t.shape[1])),
                               constant_values=-1))
            ntri.append(np.full(len(t), t.shape[1] // 3))

        def tensor(x: np.ndarray | tuple) -> Tensor:
            return torch.as_tensor(
                np.asarray(x, dtype=np.int64), device=device)

        self.tiles = tensor(np.concatenate(rows))
        self.ntri = tensor(np.concatenate(ntri))
        self.cases = tensor(tables.cases)
        self.tests = {name: tensor(t) for name, t in tables.tests.items()}
        self.subconfig13 = tensor(tables.subconfig13)
        self.faces = tensor(tables.FACES)
        self.interior = tensor(tables.INTERIOR)

        corner = tensor(tables.CORNERS)
        self.edges = tensor(tables.EDGES)
        unit = torch.eye(3, dtype=torch.long, device=device)
        # Key offset of a step along each axis.
        self.stride = (pack(unit, _MARGIN)
                       - pack(torch.zeros_like(unit), _MARGIN))
        # Offset of each corner, as floats.
        self.corner = corner.double()
        # Key offset of each corner.
        self.corner_key = (corner * self.stride).sum(1)
        # Number of the corner at each offset.
        self._corner_at = torch.empty(2, 2, 2, dtype=torch.long, device=device)
        self._corner_at[tuple(corner.T)] = torch.arange(8, device=device)
        # For each vertex (edges 0 to 11, then 12 for the cell's center):
        # - The corners it is placed from: an edge's two ends, or all eight.
        # - Its key less 4 times its cell's key: 4 times the key offset of the
        #   edge's lower end, plus the edge's axis, or 3 for the center.
        a, b = self.edges.unbind(1)
        edge = torch.arange(12, device=device)
        self.vertex_corners = torch.ones(13, 8, dtype=torch.bool, device=device)
        self.vertex_corners[:12] = False
        self.vertex_corners[edge, a] = True
        self.vertex_corners[edge, b] = True
        axis = (corner[a] - corner[b]).abs().argmax(1)
        lower = torch.minimum(self.corner_key[a], self.corner_key[b])
        self.vertex_key = torch.cat([4 * lower + axis, axis.new_tensor([3])])

    def corner_of(self, offset: Int64[Tensor, "n 3"]) -> Int64[Tensor, "n"]:
        """Number of the corner at each offset."""
        return self._corner_at[tuple(offset.T)]

    def triangles(
        self, v: Float[Tensor, "n 8"],
    ) -> tuple[Int64[Tensor, "m"], Int64[Tensor, "m"]]:
        """Vertices of the triangles of cells with corner values `v`.

        Returns:
            For each vertex, three per triangle, its cell and its edge (12
                for the cell's center), wound as skimage's are.
        """
        dev = v.device
        row = self._rows(v)
        nt = torch.where(row >= 0, self.ntri[row.clamp_min(0)], 0)
        cell = torch.repeat_interleave(torch.arange(len(v), device=dev), nt)
        tri = torch.arange(len(cell), device=dev) - torch.repeat_interleave(
            nt.cumsum(0) - nt, nt)
        # skimage reverses the tables' winding.
        edge = self.tiles[
            row[cell, None],
            3 * tri[:, None] + torch.arange(2, -1, -1, device=dev)]
        return cell.repeat_interleave(3), edge.view(-1)

    def _row(
        self, name: str, cfg: Int64[Tensor, "n"],
        sub: Int64[Tensor, "n"] | int = 0,
    ) -> Int64[Tensor, "n"]:
        """Row of `tiles` of tiling `name` (such as "7_2")."""
        return self.start[name] + cfg * self.subcases[name] + sub

    def _face_test(
        self, v: Float[Tensor, "n 8"], face: Int64[Tensor, "n"],
    ) -> Bool[Tensor, "n"]:
        """Skimage's `test_face`."""
        a, b, c, d = v.gather(1, self.faces[face.abs() - 1]).unbind(1)
        ac_bd = a * c - b * d
        return torch.where(
            ac_bd.abs() < _EPS, face >= 0, face * a * ac_bd >= 0)

    def _interior_test(
        self, v: Float[Tensor, "n 8"], case: int, s: Int64[Tensor, "n"],
        edge: Int64[Tensor, "n"] | None = None,
    ) -> Bool[Tensor, "n"]:
        """Skimage's `test_internal`."""
        if case in (4, 10):
            v0, v1, v2, v3, v4, v5, v6, v7 = v.unbind(1)
            a = (v4 - v0) * (v6 - v2) - (v7 - v3) * (v5 - v1)
            b = (v2 * (v4 - v0) + v0 * (v6 - v2) - v1 * (v7 - v3)
                 - v3 * (v5 - v1))
            t = -b / (2 * a + _EPS)
            at = v0 + (v4 - v0) * t
            bt = v3 + (v7 - v3) * t
            ct = v2 + (v6 - v2) * t
            dt = v1 + (v5 - v1) * t
            outside = (t < 0) | (t > 1)
        else:
            assert edge is not None
            w = v.gather(1, self.interior[edge])
            t = w[:, 0] / (w[:, 0] - w[:, 1] + _EPS)
            at = torch.zeros_like(t)
            bt, ct, dt = (w[:, i] + (w[:, i + 1] - w[:, i]) * t
                          for i in (2, 4, 6))
            outside = torch.zeros_like(t, dtype=torch.bool)
        test = ((at >= 0).long() + 2 * (bt >= 0).long()
                + 4 * (ct >= 0).long() + 8 * (dt >= 0).long())
        det = at * ct - bt * dt
        pos = s > 0
        out = torch.where(
            (test == 7) | (test == 11) | (test >= 13), s < 0, pos)
        # The original code returns `s < 0` when these determinant tests fail;
        # skimage's port returns false.
        out = torch.where(test == 5, pos & (det < _EPS), out)
        out = torch.where(test == 10, pos & (det >= _EPS), out)
        return torch.where(outside, pos, out)

    def _rows(self, v: Float[Tensor, "n 8"]) -> Int64[Tensor, "n"]:
        """Row of `tiles` for cells with corner values `v`, or -1 if none.

        A corner is inside (bit set in the case index) where its value is
        positive.
        """
        bits = 1 << torch.arange(8, device=v.device)
        index = ((v > 0).long() * bits).sum(1)
        case, config = self.cases[index].unbind(1)
        out = torch.full_like(case, -1)
        for c in range(1, 15):
            sel = torch.nonzero(case == c).squeeze(1)
            if len(sel):
                out[sel] = self._case_rows(c, v[sel], config[sel])
        return out

    def _case_rows(
        self, case: int, v: Float[Tensor, "n 8"], cfg: Int64[Tensor, "n"],
    ) -> Int64[Tensor, "n"]:
        """Skimage's `the_big_switch` for the cells of one case."""
        row, face, interior = self._row, self._face_test, self._interior_test
        where = torch.where
        if case in (1, 2, 5, 8, 9, 11, 14):
            return row(str(case), cfg)
        if case == 3:
            return where(face(v, self.tests["3"][cfg]),
                         row("3_2", cfg), row("3_1", cfg))
        if case == 4:
            return where(interior(v, 4, self.tests["4"][cfg]),
                         row("4_1", cfg), row("4_2", cfg))
        if case == 6:
            t = self.tests["6"][cfg]
            return where(face(v, t[:, 0]), row("6_2", cfg),
                         where(interior(v, 6, t[:, 1], t[:, 2]),
                               row("6_1_1", cfg), row("6_1_2", cfg)))
        if case == 7:
            t = self.tests["7"][cfg]
            sub = sum(face(v, t[:, i]).long() << i for i in range(3))
            assert isinstance(sub, Tensor)
            last = where(interior(v, 7, t[:, 3], t[:, 4]),
                         row("7_4_2", cfg), row("7_4_1", cfg))
            options = torch.stack([
                row("7_1", cfg), row("7_2", cfg, 0), row("7_2", cfg, 1),
                row("7_3", cfg, 0), row("7_2", cfg, 2), row("7_3", cfg, 1),
                row("7_3", cfg, 2), last], dim=1)
            return options.gather(1, sub[:, None]).squeeze(1)
        if case in (10, 12):
            t = self.tests[str(case)][cfg]
            f0, f1 = face(v, t[:, 0]), face(v, t[:, 1])
            inner = interior(
                v, case, t[:, 2], t[:, 3] if case == 12 else None)
            return where(
                f0,
                where(f1, row(f"{case}_1_1_", cfg), row(f"{case}_2", cfg)),
                where(f1, row(f"{case}_2_", cfg),
                      where(inner, row(f"{case}_1_1", cfg),
                            row(f"{case}_1_2", cfg))))
        # Case 13: six face tests pick one of 46 subconfigurations.
        t = self.tests["13"][cfg]
        sub = sum(face(v, t[:, i]).long() << i for i in range(6))
        sc = self.subconfig13[sub]
        j = (sc - 23).clamp(0, 3)
        edge = self.tiles[row("13_5_1", cfg, j), 0]
        out = where(interior(v, 13, t[:, 6], edge),
                    row("13_5_1", cfg, j), row("13_5_2", cfg, j))
        out = where((sc >= 23) & (sc <= 26), out, -1)
        for lo, hi, name in ((0, 0, "13_1"), (1, 6, "13_2"), (7, 18, "13_3"),
                             (19, 22, "13_4"), (27, 38, "13_3_"),
                             (39, 44, "13_2_"), (45, 45, "13_1_")):
            out = where((sc >= lo) & (sc <= hi), row(name, cfg, sc - lo), out)
        return out


@cache
def _tiler(device: torch.device) -> _Tiler:
    """The tiler on a device, built once."""
    return _Tiler(device)


class _Field:
    """A field over observed voxels, sorted by key.

    Keys are packed with `_MARGIN`, relative to the smallest voxel index.

    Args:
        ijk: indices of the observed voxels, each at most once.
        values: the field at each voxel.
    """

    def __init__(
        self, ijk: Int64[Tensor, "vox 3"], values: Float[Tensor, "vox"],
    ) -> None:
        self.origin = ijk.min(0).values
        self.keys, order = pack(ijk - self.origin, _MARGIN).sort()
        self.values = values[order]

    def lookup(
        self, keys: Int64[Tensor, "*n"],
    ) -> tuple[Bool[Tensor, "*n"], Float[Tensor, "*n"]]:
        """Whether voxels are observed, and their values (1 if not)."""
        i, found = find(self.keys, keys)
        return found, torch.where(found, self.values[i], 1.0)

    def ijk(self, keys: Int64[Tensor, "*n"]) -> Int64[Tensor, "*n 3"]:
        """Voxel indices of keys."""
        return unpack(keys, _MARGIN) + self.origin


def _cells(
    field: _Field, tiler: _Tiler, snap: float,
) -> Int64[Tensor, "cell"]:
    """Keys of the cells that can hold a vertex.

    - Cells around each edge between observed voxels of opposite signs.
    - Cells around each observed voxel at zero, whose edges to unobserved
      voxels (at +1) have vertices within `snap` of it.
    """
    key, val = field.keys, field.values
    cells = []
    for axis in range(3):
        found, nb = field.lookup(key + tiler.stride[axis])
        start = key[found & ((nb > 0) != (val > 0))]
        # The cells that have the edge's lower end as a low corner on `axis`.
        around = tiler.corner_key[tiler.corner[:, axis] == 0]
        cells.append((start[:, None] - around).view(-1))
    zero = key[val.abs() < 2 * snap]
    cells.append((zero[:, None] - tiler.corner_key).view(-1))
    return torch.unique(torch.cat(cells))


def _vertices(
    tiler: _Tiler, v: Float[Tensor, "cell 8"], c: Int64[Tensor, "cell"],
    cell: Int64[Tensor, "m"], edge: Int64[Tensor, "m"],
) -> tuple[Float[Tensor, "m 3"], Int64[Tensor, "m"]]:
    """Positions and keys of vertices.

    - A vertex is the mean of the corners it is placed from, weighted by the
      inverse of their absolute values.
    - The cells around a vertex give it the same key.

    Args:
        tiler: the cells' geometry.
        v: corner values of each cell.
        c: key of each cell.
        cell: cell of each vertex.
        edge: edge of each vertex, or 12 for the cell's center.

    Returns:
        Each vertex's offset from its cell's lowest corner, and its key.
    """
    w = tiler.vertex_corners[edge] / (_EPS + v[cell].abs())
    p = (w @ tiler.corner) / w.sum(1, keepdim=True)
    return p, 4 * c[cell] + tiler.vertex_key[edge]


def _keep(
    tiler: _Tiler, seen: Bool[Tensor, "cell 8"], v: Float[Tensor, "cell 8"],
    cell: Int64[Tensor, "m"], edge: Int64[Tensor, "m"],
    p: Float[Tensor, "m 3"], snap: float, max_jump: float | None,
) -> Bool[Tensor, "m"]:
    """Whether each vertex's triangle is kept.

    - A triangle is dropped if one of its vertices is placed from an
      unobserved corner, or is on an edge whose ends differ by more than
      `max_jump`.
    - A vertex within `snap` of a corner is placed from that corner alone.
    """
    need = tiler.vertex_corners[edge].clone()
    r = p.round()
    at = torch.nonzero(((p - r).abs() < snap).all(1)).squeeze(1)
    need[at] = False
    need[at, tiler.corner_of(r[at].long())] = True
    ok = (seen[cell] | ~need).all(1)
    if max_jump is not None:
        a, b = tiler.edges[edge.clamp_max(11)].unbind(1)
        jump = (v[cell, a] - v[cell, b]).abs() > max_jump
        ok &= (edge == 12) | ~jump
    return ok.view(-1, 3).all(1).repeat_interleave(3)


def _unique(
    keys: Int64[Tensor, "m"], pos: Float[Tensor, "m 3"],
) -> tuple[Int64[Tensor, "v"], Float[Tensor, "v 3"], Int64[Tensor, "m"]]:
    """Merge vertices with the same key.

    Returns:
        The distinct keys, the position of each, and the index of each
            input vertex among them.
    """
    uk, inv = torch.unique(keys, return_inverse=True)
    out = torch.empty(len(uk), 3, dtype=pos.dtype, device=pos.device)
    out.index_copy_(0, inv, pos)
    return uk, out, inv


def marching_cubes(
    ijk: Int64[Tensor, "vox 3"], values: Float[Tensor, "vox"], voxel: float,
    max_jump: float | None = None, snap: float = 1e-6, batch: int = 1 << 21,
) -> tuple[Float[Tensor, "v 3"], Int64[Tensor, "f 3"]]:
    """Mesh the zero level set of a field over its observed voxels.

    1. Triangulate each cell like
       `skimage.measure.marching_cubes(values, 0.0)`.
        - A cell is the cube between eight neighbouring voxel centres, and an
          unobserved corner counts as +1.
        - To keep the mesh free of holes, use the lookup tables and ambiguity
          tests of Lewiner et al. (2003).
    2. Drop each vertex, with its faces, that:
        - is placed from an unobserved voxel (an end of its edge, or any
          corner of its cell for a vertex at the cell's center), or
        - is on an edge whose ends differ by more than `max_jump`, if given.
    3. Share the vertices on each edge between the cells around it, so the
       mesh has no duplicate vertices.

    A distance field changes by at most `voxel` between neighbouring voxels,
    so a sign change across a larger jump is not a surface; `1.5 * voxel`
    suits a decoded goDCT field.

    Args:
        ijk: indices of the observed voxels, each at most once, spanning
            fewer than `2^19` voxels along each axis.
        values: the field at each voxel, positive outside the surface.
        voxel: voxel edge, in the units of the output vertices.
        max_jump: largest difference across an edge that can hold a vertex.
        snap: distance, in voxels, within which a vertex counts as at a
            voxel centre.
        batch: cells per batch, to bound memory.

    Returns:
        Vertices and faces, wound as scikit-image's are.
    """
    dev = ijk.device
    empty = (torch.zeros(0, 3, dtype=torch.float64, device=dev),
             torch.zeros(0, 3, dtype=torch.long, device=dev))
    if len(ijk) == 0:
        return empty
    tiler = _tiler(dev)
    field = _Field(ijk, values)
    cells = _cells(field, tiler, snap)
    if len(cells) == 0:
        return empty

    keys, pos, faces = [], [], []
    n = 0
    for c in cells.split(batch):
        seen, v = field.lookup(c[:, None] + tiler.corner_key)
        v = v.double()
        cell, edge = tiler.triangles(v)
        p, vk = _vertices(tiler, v, c, cell, edge)
        keep = _keep(tiler, seen, v, cell, edge, p, snap, max_jump)
        uk, upos, inv = _unique(vk[keep], field.ijk(c[cell[keep]]) + p[keep])
        keys.append(uk)
        pos.append(upos)
        faces.append(inv.view(-1, 3) + n)
        n += len(uk)
    # Merge the vertices that several batches share.
    _, upos, inv = _unique(torch.cat(keys), torch.cat(pos))
    return (upos + 0.5) * voxel, inv[torch.cat(faces)]
