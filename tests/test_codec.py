import numpy as np
import pytest
from helpers import OCCUPIED, K, random_coefs, random_layer

import godct
from godct import dct


def test_dct_basis() -> None:
    b = dct.basis(512)
    assert np.allclose(b @ b.T, np.eye(512), atol=1e-12)
    assert dct.zigzag(4).tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 0],
                                      [1, 0, 0]]
    # Voxel index 64 x + 8 y + z: coefficient (0, 0, 1) varies along z.
    v = b[1].reshape(8, 8, 8)
    assert np.allclose(v[0, 0], v[5, 3]) and not np.allclose(v[0, 0, 0],
                                                             v[0, 0, 7])


def test_fit_and_decode_a_plane() -> None:
    mu, step, voxel = 0.08, 0.08, 0.02
    x, y, z = np.meshgrid(*[np.arange(8)] * 3, indexing="ij")
    d = ((z + 0.5) * voxel - 0.07 + 0.01 * (x - y) * voxel)
    d = d.reshape(1, 512)
    q = godct.encode_blocks(d, mu, step, K)
    back = godct.decode_blocks(q, mu, step)
    assert np.abs(back - d).max() < 0.5 * step * mu


def test_map_round_trip(tmp_path) -> None:
    rng = np.random.default_rng(3)
    params = godct.MapParams(voxel=0.02, tile_blocks=8, mu=0.08, step=0.08,
                             k=K)
    t = params.tile_blocks

    def tile(xyz: tuple[int, int, int]) -> godct.Tile:
        layer = random_layer(rng, t)
        n = int((layer == OCCUPIED).sum())
        return godct.Tile(xyz=xyz, layer=layer, coefs=random_coefs(rng, n))

    first = [tile((1, 0, 0)), tile((0, 1, -1)), tile((0, 1, -2))]
    unknown = godct.Tile(xyz=(5, 5, 5),
                         layer=np.zeros((t, t, t), np.int8),
                         coefs=np.zeros((0, K), np.int16))
    second = [tile((0, 1, -1))]
    path = str(tmp_path / "map")
    with godct.MapWriter(path, params, extra={"source": "test"}) as w:
        assert w.add_submap(10.0, 20.0, first + [unknown]) == 3
        assert w.add_submap(20.0, 25.0, second) == 1
        with pytest.raises(ValueError):
            w.add_submap(24.0, 30.0, second)

    m = godct.Map(path)
    assert m.params == params
    assert (m.n_submaps, m.n_tiles) == (2, 4)
    assert m.xyz[:3].tolist() == [[0, 1, -2], [0, 1, -1], [1, 0, 0]]
    assert m.submap_at(9.9) is None
    assert m.submap_at(10.0) == 0 and m.submap_at(20.0) == 1
    assert m.submap_at(25.0) is None
    by_xyz = {tl.xyz: tl for tl in first}
    for n in m.tiles(0):
        got, want = m.tile(n), by_xyz[m.tile(n).xyz]
        assert np.array_equal(got.layer, want.layer)
        assert np.array_equal(got.coefs, want.coefs)
        assert len(got.blocks()) == len(got.coefs) == m.n_blocks[n]
    got = m.tile(3)
    assert np.array_equal(got.coefs, second[0].coefs)


def test_params_validation() -> None:
    with pytest.raises(ValueError):
        godct.MapParams(voxel=0.02, tile_blocks=1, mu=0.08, step=0.08, k=K)
    godct.MapParams(voxel=0.02, tile_blocks=2, mu=0.08, step=0.08, k=K)


def test_cut_tiles() -> None:
    rng = np.random.default_rng(4)
    t = 4
    lo = np.array([-3, 5, -9])
    layer = rng.choice(np.array([-1, 0, 1], np.int8), size=(7, 6, 11))
    blocks = np.argwhere(layer == OCCUPIED) + lo
    coefs = random_coefs(rng, len(blocks))
    tiles = godct.cut_tiles(blocks, coefs, layer, lo, t)
    # Tiles -1..0 by 1..2 by -3..0 overlap the box.
    assert len(tiles) == 2 * 2 * 4
    got_blocks = np.concatenate([tl.blocks() for tl in tiles])
    got_coefs = np.concatenate([tl.coefs for tl in tiles])
    order = np.lexsort(got_blocks.T[::-1])
    assert np.array_equal(got_blocks[order], blocks)
    assert np.array_equal(got_coefs[order], coefs)
    for tl in tiles:
        cells = np.argwhere(np.ones((t, t, t), bool)) + np.array(tl.xyz) * t
        inside = np.all((cells >= lo) & (cells < lo + layer.shape), axis=1)
        states = tl.layer.reshape(-1)
        assert (states[~inside] == godct.UNKNOWN).all()
        c = cells[inside] - lo
        assert np.array_equal(states[inside], layer[c[:, 0], c[:, 1], c[:, 2]])
