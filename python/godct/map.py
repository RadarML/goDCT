"""Reading and writing a map directory (`spec.md`, Sections 4 and 5).

A map is the static field of one trace: submaps in time order, each holding
tiles on the trace's world grid. Its directory holds `meta.yaml` (stream
parameters), `meta.npz` (index and entropy tables), and the `layer` and
`coefficients` blob files.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import yaml
from jaxtyping import Float64, Int8, Int16, Int64, UInt32, UInt64

from ._native import Tables

UNOCCUPIED = -1
"""Block not stored, seen empty."""
UNKNOWN = 0
"""Block not stored, not seen empty."""
OCCUPIED = 1
"""Block stored: it holds static surface."""

VERSION = 1
"""Format version this module reads and writes."""


@dataclass(frozen=True)
class MapParams:
    """Stream parameters of a map (`meta.yaml`).

    Attributes:
        voxel: voxel edge in metres.
        tile_blocks: tile edge in blocks; the tile edge `8 * tile_blocks *
            voxel` must be a whole multiple of 0.32 m.
        mu: normalization of values, in metres.
        step: quantizer step, in units of value / mu.
        k: DCT coefficients kept per block.
        version: format version.
    """

    voxel: float
    tile_blocks: int
    mu: float
    step: float
    k: int
    version: int = VERSION

    def __post_init__(self) -> None:
        if self.version != VERSION:
            raise ValueError(f"unsupported format version {self.version}")
        if not (self.voxel > 0 and self.mu > 0 and self.step > 0):
            raise ValueError("voxel, mu and step must be positive")
        if not 1 <= self.tile_blocks <= 4096:
            raise ValueError(f"tile_blocks = {self.tile_blocks}")
        if not 1 <= self.k <= 512:
            raise ValueError(f"K = {self.k}")
        units = self.tile_edge / 0.32
        if abs(units - round(units)) > 1e-6 or round(units) < 1:
            raise ValueError(
                f"tile edge {self.tile_edge} m is not a multiple of 0.32 m")

    @property
    def tile_edge(self) -> float:
        """Tile edge in metres."""
        return 8 * self.tile_blocks * self.voxel

    def to_yaml(self) -> dict:
        """The `meta.yaml` keys."""
        return {"version": self.version, "voxel": self.voxel,
                "tile_blocks": self.tile_blocks, "mu": self.mu,
                "step": self.step, "K": self.k}

    @classmethod
    def from_yaml(cls, d: dict) -> "MapParams":
        """Reads the keys of `meta.yaml`, ignoring ones it does not know."""
        return cls(voxel=float(d["voxel"]), tile_blocks=int(d["tile_blocks"]),
                   mu=float(d["mu"]), step=float(d["step"]), k=int(d["K"]),
                   version=int(d["version"]))


@dataclass
class Tile:
    """One decoded tile.

    Attributes:
        xyz: tile index on the world grid.
        layer: block-layer states, indexed [x, y, z] within the tile.
        coefs: quantized coefficients of each stored block, in the order of
            the OCCUPIED cells of `layer` (C order, z fastest).
    """

    xyz: tuple[int, int, int]
    layer: Int8[np.ndarray, "t t t"]
    coefs: Int16[np.ndarray, "n k"]

    def blocks(self) -> np.ndarray:
        """World block index (x, y, z) of each stored block, int64 [n, 3]."""
        t = self.layer.shape[0]
        local = np.argwhere(self.layer == OCCUPIED)
        return np.asarray(self.xyz, dtype=np.int64) * t + local


def cut_tiles(
    blocks: Int64[np.ndarray, "block 3"], coefs: Int16[np.ndarray, "block k"],
    layer: Int8[np.ndarray, "x y z"], lo: Int64[np.ndarray, "3"], t: int,
) -> list[Tile]:
    """Cut the blocks and block layer of a box into tiles of `t` blocks.

    Returns every tile that the box overlaps, on the world grid. Cells of a
    tile outside the box are UNKNOWN, so tiles that the box barely touches
    may be all UNKNOWN; [MapWriter.add_submap][godct.MapWriter.add_submap]
    drops those.

    Args:
        blocks: world index of each stored block, sorted with z fastest.
        coefs: the blocks' quantized coefficients, in the same order.
        layer: block-layer states of a box of cells, OCCUPIED exactly at
            `blocks`.
        lo: world block index of `layer[0, 0, 0]`.
        t: tile edge in blocks.
    """
    lo = np.asarray(lo, dtype=np.int64)
    hi = lo + np.array(layer.shape)
    first, last = lo // t, (hi - 1) // t
    tile_of = np.asarray(blocks, dtype=np.int64) // t
    # Sorted blocks stay sorted within each tile, which is the tile's C
    # order of its OCCUPIED cells.
    order = np.lexsort((tile_of[:, 2], tile_of[:, 1], tile_of[:, 0]))
    keys, starts = np.unique(tile_of[order], axis=0, return_index=True)
    ends = list(starts[1:]) + [len(order)]
    rows = {_index(key): order[a:b]
            for key, a, b in zip(keys.tolist(), starts, ends)}
    tiles = []
    for tx in range(first[0], last[0] + 1):
        for ty in range(first[1], last[1] + 1):
            for tz in range(first[2], last[2] + 1):
                origin = np.array([tx, ty, tz]) * t
                a = np.maximum(origin, lo)
                b = np.minimum(origin + t, hi)
                tl = np.full((t, t, t), UNKNOWN, np.int8)
                tl[a[0] - origin[0]:b[0] - origin[0],
                   a[1] - origin[1]:b[1] - origin[1],
                   a[2] - origin[2]:b[2] - origin[2]] = layer[
                    a[0] - lo[0]:b[0] - lo[0], a[1] - lo[1]:b[1] - lo[1],
                    a[2] - lo[2]:b[2] - lo[2]]
                r = rows.get((tx, ty, tz), np.zeros(0, np.int64))
                tiles.append(Tile(xyz=(tx, ty, tz), layer=tl, coefs=coefs[r]))
    return tiles


class MapWriter:
    """Writes a map directory, one submap at a time, in time order.

    Use as a context manager, or call [close][.] to write the index.

    Args:
        path: directory to create.
        params: stream parameters.
        extra: further `meta.yaml` keys recording how the map was made.
    """

    def __init__(
        self, path: str, params: MapParams, extra: dict | None = None,
    ) -> None:
        os.makedirs(path, exist_ok=False)
        self.path = path
        self.params = params
        self.extra = dict(extra or {})
        self._layer = open(os.path.join(path, "layer"), "wb")
        self._coefs = open(os.path.join(path, "coefficients"), "wb")
        self._t_start: list[float] = []
        self._t_stop: list[float] = []
        self._tile_offsets = [0]
        self._tables: list[bytes] = []
        self._xyz: list[tuple[int, int, int]] = []
        self._n_blocks: list[int] = []
        self._layer_offsets = [0]
        self._coef_offsets = [0]

    def add_submap(
        self, t_start: float, t_stop: float, tiles: Sequence[Tile],
    ) -> int:
        """Encodes and appends one submap.

        Tiles whose cells are all UNKNOWN carry nothing and are dropped;
        the rest are sorted by index with z fastest.

        Args:
            t_start: start of the submap's core interval, in seconds.
            t_stop: end of the core interval.
            tiles: the submap's tiles, each index at most once.

        Returns:
            The number of tiles stored.
        """
        if not t_start < t_stop:
            raise ValueError("t_start must be before t_stop")
        if self._t_stop and t_start < self._t_stop[-1]:
            raise ValueError("submaps must be in time order, not overlapping")
        p = self.params
        t = p.tile_blocks
        kept = []
        for tile in tiles:
            if tile.layer.shape != (t, t, t):
                raise ValueError(f"layer of shape {tile.layer.shape}")
            if not np.isin(tile.layer, (UNOCCUPIED, UNKNOWN, OCCUPIED)).all():
                raise ValueError("layer states must be -1, 0 or 1")
            n = int((tile.layer == OCCUPIED).sum())
            if tile.coefs.shape != (n, p.k):
                raise ValueError(
                    f"coefs of shape {tile.coefs.shape} for {n} blocks")
            if not all(-32768 <= int(v) <= 32767 for v in tile.xyz):
                raise ValueError(f"tile index {tile.xyz} out of int16 range")
            if (tile.layer != UNKNOWN).any():
                kept.append(tile)
        kept.sort(key=lambda tl: tuple(tl.xyz))
        for a, b in zip(kept, kept[1:]):
            if tuple(a.xyz) == tuple(b.xyz):
                raise ValueError(f"tile {a.xyz} appears twice")

        layers = [np.ascontiguousarray(tl.layer, dtype=np.int8)
                  for tl in kept]
        coefs = [np.ascontiguousarray(tl.coefs, dtype="<i2") for tl in kept]
        tables = Tables.build(
            b"".join(x.tobytes() for x in layers), t,
            b"".join(c.tobytes() for c in coefs), p.k)
        for tile, layer, c in zip(kept, layers, coefs):
            ls = tables.encode_layer(layer.tobytes(), t)
            cs = tables.encode_coefs(c.tobytes())
            self._layer.write(ls)
            self._coefs.write(cs)
            self._layer_offsets.append(self._layer_offsets[-1] + len(ls))
            self._coef_offsets.append(self._coef_offsets[-1] + len(cs))
            self._xyz.append(_index(tile.xyz))
            self._n_blocks.append(len(c))
        self._t_start.append(float(t_start))
        self._t_stop.append(float(t_stop))
        self._tile_offsets.append(self._tile_offsets[-1] + len(kept))
        self._tables.append(tables.to_bytes())
        return len(kept)

    def close(self) -> None:
        """Writes `meta.npz` and `meta.yaml` and closes the blob files."""
        self._layer.close()
        self._coefs.close()
        tables = b"".join(self._tables)
        table_offsets = np.cumsum([0] + [len(x) for x in self._tables])
        np.savez_compressed(
            os.path.join(self.path, "meta.npz"),
            t_start=np.array(self._t_start, dtype=np.float64),
            t_stop=np.array(self._t_stop, dtype=np.float64),
            tile_offsets=np.array(self._tile_offsets, dtype=np.uint32),
            tables=np.frombuffer(tables, dtype=np.uint8),
            table_offsets=table_offsets.astype(np.uint64),
            xyz=np.array(self._xyz, dtype=np.int16).reshape(-1, 3),
            n_blocks=np.array(self._n_blocks, dtype=np.uint32),
            layer_offsets=np.array(self._layer_offsets, dtype=np.uint64),
            coef_offsets=np.array(self._coef_offsets, dtype=np.uint64))
        with open(os.path.join(self.path, "meta.yaml"), "w") as f:
            yaml.safe_dump({**self.params.to_yaml(), **self.extra}, f,
                           sort_keys=False)

    def __enter__(self) -> "MapWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _index(v: Sequence[int] | np.ndarray) -> tuple[int, int, int]:
    x, y, z = (int(a) for a in v)
    return x, y, z


def _blob(path: str) -> np.ndarray:
    if os.path.getsize(path) == 0:
        return np.zeros(0, dtype=np.uint8)
    return np.memmap(path, dtype=np.uint8, mode="r")


class Map:
    """Reads a map directory.

    Args:
        path: the map directory.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        with open(os.path.join(path, "meta.yaml")) as f:
            self.params = MapParams.from_yaml(yaml.safe_load(f))
        with np.load(os.path.join(path, "meta.npz")) as z:
            self.t_start: Float64[np.ndarray, "S"] = z["t_start"]
            self.t_stop: Float64[np.ndarray, "S"] = z["t_stop"]
            self.tile_offsets: UInt32[np.ndarray, "S1"] = z["tile_offsets"]
            self._tables = z["tables"]
            self._table_offsets: UInt64[np.ndarray, "S1"] = z["table_offsets"]
            self.xyz: Int16[np.ndarray, "N 3"] = z["xyz"]
            self.n_blocks: UInt32[np.ndarray, "N"] = z["n_blocks"]
            self._layer_offsets: UInt64[np.ndarray, "N1"] = z["layer_offsets"]
            self._coef_offsets: UInt64[np.ndarray, "N1"] = z["coef_offsets"]
        self._layer = _blob(os.path.join(path, "layer"))
        self._coefs = _blob(os.path.join(path, "coefficients"))
        self._parsed: dict[int, Tables] = {}

    @property
    def n_submaps(self) -> int:
        """Number of submaps."""
        return len(self.t_start)

    @property
    def n_tiles(self) -> int:
        """Number of tiles over all submaps."""
        return len(self.xyz)

    def submap_at(self, t: float) -> int | None:
        """The submap whose core interval contains time `t`, if any."""
        s = int(np.searchsorted(self.t_start, t, side="right")) - 1
        if s >= 0 and t < self.t_stop[s]:
            return s
        return None

    def tiles(self, s: int) -> range:
        """Indices of submap `s`'s tiles."""
        return range(int(self.tile_offsets[s]), int(self.tile_offsets[s + 1]))

    @cached_property
    def _submap_of_tile(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_submaps),
                         np.diff(self.tile_offsets.astype(np.int64)))

    def tables(self, s: int) -> Tables:
        """Submap `s`'s entropy tables (parsed once, then cached)."""
        if s not in self._parsed:
            a, b = self._table_offsets[s], self._table_offsets[s + 1]
            self._parsed[s] = Tables(self._tables[a:b].tobytes(), self.params.k)
        return self._parsed[s]

    def layer(self, n: int) -> Int8[np.ndarray, "t t t"]:
        """Tile `n`'s block layer, indexed [x, y, z]."""
        t = self.params.tile_blocks
        a, b = self._layer_offsets[n], self._layer_offsets[n + 1]
        tables = self.tables(int(self._submap_of_tile[n]))
        raw = tables.decode_layer(self._layer[a:b].tobytes(), t)
        return np.frombuffer(raw, dtype=np.int8).reshape(t, t, t)

    def coefs(self, n: int) -> Int16[np.ndarray, "n k"]:
        """Tile `n`'s quantized coefficients, one row per stored block."""
        a, b = self._coef_offsets[n], self._coef_offsets[n + 1]
        tables = self.tables(int(self._submap_of_tile[n]))
        raw = tables.decode_coefs(self._coefs[a:b].tobytes(),
                                  int(self.n_blocks[n]))
        return np.frombuffer(raw, dtype="<i2").reshape(-1, self.params.k)

    def tile(self, n: int) -> Tile:
        """Tile `n`, decoded."""
        return Tile(xyz=_index(self.xyz[n]), layer=self.layer(n),
                    coefs=self.coefs(n))
