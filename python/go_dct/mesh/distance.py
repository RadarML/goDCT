"""Exact distances from the voxels of blocks to a triangle mesh."""

import numpy as np
import torch
from jaxtyping import Bool, Float, Int64
from torch import Tensor

from .voxels import block_voxels, pack

#: Side of the groups of voxels whose nearest centroids are found together,
#: in voxels.
_GROUP = 4


def closest_on_triangles(
    p: Float[Tensor, "n 3"], a: Float[Tensor, "n 3"], b: Float[Tensor, "n 3"],
    c: Float[Tensor, "n 3"],
) -> Float[Tensor, "n 3"]:
    """Closest point to `p` on each triangle `abc`.

    The region tests of Ericson, *Real-Time Collision Detection* (2005),
    Section 5.1.5.
    """
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-20

    # Interior by default.
    denom = 1 / (va + vb + vc).clamp_min(eps)
    v_ = vb * denom
    w_ = vc * denom
    q = a + ab * v_[:, None] + ac * w_[:, None]

    # Edges.
    t_bc = ((d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp_min(eps))
    q = torch.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None],
                    b + (c - b) * t_bc[:, None], q)
    t_ac = d2 / (d2 - d6).clamp_min(eps)
    q = torch.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None],
                    a + ac * t_ac[:, None], q)
    t_ab = d1 / (d1 - d3).clamp_min(eps)
    q = torch.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None],
                    a + ab * t_ab[:, None], q)

    # Vertices.
    q = torch.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
    q = torch.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
    q = torch.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
    return q


class _CentroidGrid:
    """Nearest triangle centroids, from centroids binned into cubic cells.

    Args:
        centroids: centroid of each triangle.
        size: side of a cell, in meters.
        budget: point-candidate pairs per batch, to bound memory.
    """

    def __init__(
        self, centroids: Float[Tensor, "f 3"], size: float,
        budget: int = 1 << 28,
    ) -> None:
        key, self.order = pack(torch.floor(centroids / size).long()).sort()
        self.centroids = centroids[self.order]
        self.key, self.count = torch.unique_consecutive(
            key, return_counts=True)
        self.start = self.count.cumsum(0) - self.count
        self.size = size
        self.budget = budget

    def knn(
        self, points: Float[Tensor, "group n 3"],
        cells: Int64[Tensor, "group 3"], k: int,
    ) -> Int64[Tensor, "group n k"]:
        """Indices of the `k` nearest centroids of each point, unordered.

        Finds the distance from the center of each group's cell to its
        `k`-th nearest centroid first. That distance plus a point's distance
        to the center bounds the distance to the point's `k`-th nearest, so
        searching the centroids within that bound of the cell is exact.

        Args:
            points: points, in groups that each lie in one cell.
            cells: cell of each group, in units of `size`.
            k: number of neighbours.
        """
        assert len(self.centroids) >= k, "fewer centroids than k"
        center = (cells.double() + 0.5) * self.size
        radius = self._kth(center, cells, k) + (
            points - center[:, None]).norm(dim=2).max(1).values
        return self._search(points, cells, radius * (1 + 1e-6), k)[0]

    def _kth(
        self, center: Float[Tensor, "group 3"],
        cells: Int64[Tensor, "group 3"], k: int,
    ) -> Float[Tensor, "group"]:
        """Distance from the center of each cell to its `k`-th centroid.

        Searches within a radius of the cell, from one cell upwards. The
        `k`-th nearest found is exact if it is within the radius; otherwise
        it bounds the exact one, so a second search within it is exact. The
        radius doubles while fewer than `k` are found.
        """
        out = torch.empty(len(center), dtype=torch.float64,
                          device=center.device)
        todo = torch.arange(len(center), device=center.device)
        radius = torch.full_like(out, self.size)
        while len(todo):
            kth = self._search(center[todo, None], cells[todo], radius, k)[1]
            kth = kth[:, 0]
            exact = kth <= radius
            out[todo[exact]] = kth[exact]
            radius = torch.where(kth.isfinite(), kth * (1 + 1e-6),
                                 2 * radius)[~exact]
            todo = todo[~exact]
        return out

    def _search(
        self, points: Float[Tensor, "group n 3"],
        cells: Int64[Tensor, "group 3"], radius: Float[Tensor, "group"],
        k: int,
    ) -> tuple[Int64[Tensor, "group n k"], Float[Tensor, "group n"]]:
        """The `k` nearest centroids among the cells within `radius`.

        Returns:
            The indices of the centroids and the distance to the farthest of
                them (infinite if fewer than `k` were found).
        """
        dev = points.device
        n = points.shape[1]
        idx = torch.zeros(*points.shape[:2], k, dtype=torch.long, device=dev)
        kth = torch.zeros(points.shape[:2], dtype=torch.float64, device=dev)

        # Groups by radius, in batches of bounded cell lookups.
        by_radius = radius.argsort()
        r_sorted = radius[by_radius].cpu().numpy()
        lo = 0
        while lo < len(by_radius):
            hi = len(by_radius)
            while True:
                r = int(np.ceil(r_sorted[hi - 1] / self.size))
                fit = max(1, (1 << 25) // (2 * r + 1) ** 3)
                if hi - lo <= fit:
                    break
                hi = lo + fit
            g = by_radius[lo:hi]
            count, start = self._cell_ranges(cells[g], radius[g], r)
            # Groups with similar numbers of candidates, in batches.
            m = count.sum(1)
            by_m = m.argsort()
            m_sorted = m[by_m].cpu().numpy()
            a = 0
            while a < len(by_m):
                b = len(by_m)
                while True:
                    width = max(int(m_sorted[b - 1]), k)
                    fit = max(1, self.budget // (n * width))
                    if b - a <= fit:
                        break
                    b = a + fit
                sel = by_m[a:b]
                idx[g[sel]], kth[g[sel]] = self._nearest(
                    points[g[sel]], cells[g[sel]], radius[g[sel]],
                    count[sel], start[sel], k)
                a = b
            lo = hi
        return idx, kth

    def _cell_ranges(
        self, cells: Int64[Tensor, "group 3"], radius: Float[Tensor, "group"],
        r: int,
    ) -> tuple[Int64[Tensor, "group cell"], Int64[Tensor, "group cell"]]:
        """Centroid ranges of the cells within `r` cells of each group's cell.

        Returns:
            The number of centroids in each cell and the index of its first
                centroid. A cell farther than the group's `radius` counts
                none.
        """
        o = torch.arange(-r, r + 1, device=cells.device)
        off = torch.cartesian_prod(o, o, o)
        gap = (off.abs() - 1).clamp_min(0).double().norm(dim=1)
        key = pack(cells[:, None] + off)
        i = torch.searchsorted(self.key, key).clamp_max(len(self.key) - 1)
        count = torch.where(
            (self.key[i] == key) & (gap * self.size <= radius[:, None]),
            self.count[i], 0)
        return count, self.start[i]

    def _nearest(
        self, points: Float[Tensor, "group n 3"],
        cells: Int64[Tensor, "group 3"], radius: Float[Tensor, "group"],
        count: Int64[Tensor, "group cell"], start: Int64[Tensor, "group cell"],
        k: int,
    ) -> tuple[Int64[Tensor, "group n k"], Float[Tensor, "group n"]]:
        """The `k` nearest of the centroids in the given ranges of cells."""
        dev = points.device
        g = len(points)

        # Candidates of each group, about the center of its cell, and only
        # those within its radius of the cell.
        count = count.reshape(-1)
        seg = torch.repeat_interleave(
            torch.arange(len(count), device=dev), count)
        cand = start.reshape(-1)[seg] + torch.arange(
            len(seg), device=dev) - (count.cumsum(0) - count)[seg]
        row = seg // start.shape[1]
        center = (cells.double() + 0.5) * self.size
        c = self.centroids[cand] - center[row]
        keep = ((c.abs() - self.size / 2).clamp_min(0).norm(dim=1)
                <= radius[row])
        cand, c, row = cand[keep], c[keep].float(), row[keep]

        # Squared distances in single precision, as one product of
        # `(p, |p|^2, 1)` and `(-2 c, 1, |c|^2)`; groups are padded to the
        # same number of candidates with far-away ones.
        m = torch.bincount(row, minlength=g)
        col = torch.arange(len(row), device=dev) - (m.cumsum(0) - m)[row]
        width = max(int(m.max()), k)
        cc = torch.zeros((g, width, 5), device=dev)
        cc[..., 4] = 1e8
        cc[row, col] = torch.cat(
            [-2 * c, torch.ones_like(c[:, :1]), c.square().sum(1, True)], 1)
        ci = torch.zeros((g, width), dtype=torch.long, device=dev)
        ci[row, col] = cand
        p = (points - center[:, None]).float()
        p = torch.cat(
            [p, p.square().sum(2, True), torch.ones_like(p[..., :1])], 2)
        d2k, nearest = (p @ cc.transpose(1, 2)).topk(
            k, dim=2, largest=False, sorted=False)
        found = ci.gather(1, nearest.view(g, -1)).view(nearest.shape)
        kth = d2k.max(2).values.clamp_min(0).double().sqrt()
        return (self.order[found],
                torch.where(m[:, None] < k, torch.inf, kth))


def _closest_candidate(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"],
    fn: Float[Tensor, "f 3"], p: Float[Tensor, "n 3"],
    tri: Int64[Tensor, "n k"],
) -> tuple[Float[Tensor, "n"], Bool[Tensor, "n"]]:
    """Distance from each point to the closest of its candidate triangles.

    Args:
        v: vertices.
        f: vertex indices of each triangle.
        fn: unit normal of each triangle.
        p: points.
        tri: candidate triangles of each point.

    Returns:
        The distance, and whether the point is on the side that the summed
            normal of the closest triangles points to.
    """
    # Triangles about each point, in single precision.
    corners = (v[f[tri]] - p.view(-1, 1, 1, 3)).float().view(-1, 3, 3)
    a, b, c = corners.unbind(1)
    q = closest_on_triangles(torch.zeros_like(a), a, b, c).view(len(tri), -1, 3)
    dd = q.norm(dim=2)
    dmin, j = dd.min(1)
    tie = dd <= dmin[:, None] + 1e-6
    n = (fn[tri] * tie[..., None]).sum(1)
    qmin = q[torch.arange(len(q), device=q.device), j]
    return dmin, (qmin * n).sum(1) <= 0


def distances(
    v: Float[Tensor, "v 3"], f: Int64[Tensor, "f 3"],
    blocks: Int64[Tensor, "block 3"], voxel: float, k: int = 16,
    batch: int = 2048,
) -> tuple[Float[Tensor, "block 512"], Bool[Tensor, "block 512"]]:
    """Distance from each voxel centre of `blocks` to the mesh `v`, `f`.

    - A voxel's distance is the smallest point-to-triangle distance over
      the `k` triangles with the nearest centroids.
    - The nearest centroids are found exactly, from a grid of cubic cells
      that bins them, for all the voxels of a cell together.
    - The nearest triangle is among the `k` when triangles are small next
      to the distances that matter, such as a mesh at the voxel size.

    Args:
        v: vertices.
        f: vertex indices of each triangle; face `(a, b, c)` has the normal
            `(b - a) x (c - a)`.
        blocks: block indices.
        voxel: voxel edge, in the units of `v`.
        k: candidate triangles per voxel, by centroid distance.
        batch: blocks per batch, to bound memory.

    Returns:
        The distance of each voxel of each block, in C order within a
            block, and whether the voxel is on the side its closest
            triangle's normal points to. Where several triangles share the
            closest point, their summed normal decides.
    """
    dev = blocks.device
    fn = torch.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]], dim=1)
    fn = (fn / fn.norm(dim=1, keepdim=True).clamp_min(1e-20)).float()
    grid = _CentroidGrid(v[f].mean(1), _GROUP * voxel)

    # The voxels of a block, grouped by cell.
    local = block_voxels(blocks.new_zeros(1, 3))
    perm = torch.argsort(pack(local // _GROUP), stable=True)
    dist = torch.empty(len(blocks), 512, device=dev)
    front = torch.empty(len(blocks), 512, dtype=torch.bool, device=dev)

    for s in range(0, len(blocks), batch):
        ijk = block_voxels(blocks[s:s + batch]).view(-1, 512, 3)[:, perm]
        ijk = ijk.reshape(-1, _GROUP ** 3, 3)
        p = (ijk.double() + 0.5) * voxel
        tri = grid.knn(p, ijk[:, 0] // _GROUP, k).view(-1, k)
        d, fr = _closest_candidate(v, f, fn, p.view(-1, 3), tri)
        dist[s:s + batch, perm] = d.view(-1, 512)
        front[s:s + batch, perm] = fr.view(-1, 512)

    return dist, front
