import numpy as np
import pytest
import torch

from go_dct import Tables
from go_dct.codec import Codec
from go_dct.transform import Transform
from go_dct.types import Blocks, Coefficients, State

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def sphere_chunk(device: str) -> Blocks[torch.Tensor]:
    """The distance to a sphere, stored in the blocks along it."""
    n = 6
    ijk = torch.stack(torch.meshgrid(
        *[torch.arange(8 * n)] * 3, indexing="ij"), -1).float()
    d = ((ijk + 0.5) * 0.02 - 0.48).norm(dim=-1) - 0.3
    cells = d.view(n, 8, n, 8, n, 8).permute(0, 2, 4, 1, 3, 5).reshape(
        n, n, n, 512)
    near = cells.abs().amin(-1) < 0.04
    layer = torch.where(near, State.STORED, torch.where(
        cells.amin(-1) > 0, State.EMPTY, State.UNKNOWN)).to(torch.int8)
    return Blocks(layer=layer.to(device), values=cells[near].to(device))


@pytest.mark.parametrize("device", DEVICES)
def test_encode_and_decode(device: str) -> None:
    blocks = sphere_chunk(device)
    t = Transform(k=56, mu=0.08, step=0.08)
    coefs = t.encode(blocks)
    cpu = Coefficients(coefs.layer.cpu().numpy(), coefs.coefs.cpu().numpy())
    codec = Codec(t, Tables.fit([cpu]))
    stream = codec.encode(blocks)
    assert stream.n_blocks == len(blocks.values)
    back = codec.decode(stream, device)
    assert back.values.device.type == device
    assert torch.equal(back.layer, blocks.layer)
    assert torch.allclose(back.values, t.decode(coefs).values)
    near = blocks.values.abs() <= t.mu
    err = (back.values - blocks.values)[near].abs()
    assert float(err.mean()) < 0.002


def test_rebuild_from_parameters() -> None:
    blocks = sphere_chunk("cpu")
    t = Transform(k=20, mu=0.05, step=0.1)
    coefs = t.encode(blocks)
    tables = Tables.fit([Coefficients(coefs.layer.numpy(),
                                      coefs.coefs.numpy())])
    codec = Codec(t, tables)
    again = Codec(Transform(k=20, mu=0.05, step=0.1),
                  Tables.from_bytes(tables.to_bytes(), 20))
    stream = codec.encode(blocks)
    assert np.array_equal(again.decode(stream).values.numpy(),
                          codec.decode(stream).values.numpy())


def test_k_must_match() -> None:
    blocks = sphere_chunk("cpu")
    coefs = Transform(k=20).encode(blocks)
    tables = Tables.fit([Coefficients(coefs.layer.numpy(),
                                      coefs.coefs.numpy())])
    with pytest.raises(ValueError):
        Codec(Transform(k=56), tables)
