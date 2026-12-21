import pytest
import torch

from go_dct.mesh import voxels

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("margin", [0, 2, 5])
def test_pack_round_trip_and_order(device: str, margin: int) -> None:
    gen = torch.Generator().manual_seed(0)
    lim = 1 << ((63 - margin) // 3 - 1)
    if margin == 0:
        assert lim == voxels.OFFSET
    ijk = torch.randint(-lim, lim, (1000, 3), generator=gen).to(device)
    ijk[0] = torch.tensor([-lim, -lim, -lim])
    ijk[1] = torch.tensor([lim - 1, lim - 1, lim - 1])
    keys = voxels.pack(ijk, margin)
    assert torch.equal(voxels.unpack(keys, margin), ijk)
    assert int(keys.min()) >= 0
    assert int(keys.max()) < 1 << (63 - margin)
    # Keys sort as indices do, with z fastest.
    by_key = ijk[torch.argsort(keys)].cpu().tolist()
    assert by_key == sorted(ijk.cpu().tolist())


@pytest.mark.parametrize("margin", [-1, 61])
def test_pack_rejects_margin(margin: int) -> None:
    with pytest.raises(ValueError):
        voxels.pack(torch.zeros(3, dtype=torch.long), margin)


@pytest.mark.parametrize("device", DEVICES)
def test_find(device: str) -> None:
    keys = torch.tensor([2, 5, 9], device=device)
    i, found = voxels.find(keys, torch.tensor([[5, 0], [9, 10]], device=device))
    assert found.tolist() == [[True, False], [True, False]]
    assert i[found].tolist() == [1, 2]
    i, found = voxels.find(keys[:0], torch.tensor([1, 2], device=device))
    assert not found.any()


@pytest.mark.parametrize("device", DEVICES)
def test_block_voxels_and_find_voxels(device: str) -> None:
    blocks = torch.tensor([[-1, 0, 2], [0, 0, 0], [3, -2, 1]], device=device)
    order = torch.argsort(voxels.pack(blocks))
    blocks = blocks[order]
    ijk = voxels.block_voxels(blocks)
    assert ijk.shape == (3 * 512, 3)
    # Voxel 64 x + 8 y + z of block b.
    assert ijk[512 + 64 * 1 + 8 * 2 + 3].tolist() == [
        8 * int(blocks[1, 0]) + 1, 8 * int(blocks[1, 1]) + 2,
        8 * int(blocks[1, 2]) + 3]
    flat = voxels.find_voxels(voxels.pack(blocks), ijk)
    assert torch.equal(flat, torch.arange(len(ijk), device=device))
    outside = torch.tensor([[100, 100, 100], [-9, 0, 16]], device=device)
    assert voxels.find_voxels(voxels.pack(blocks), outside).tolist() == [
        -1, -1]
