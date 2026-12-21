import numpy as np
import pytest
from helpers import K, random_chunk

from go_dct import Tables
from go_dct.types import Coefficients, State, Stream


def test_round_trip_boxes() -> None:
    rng = np.random.default_rng(0)
    chunks = [random_chunk(rng, s) for s in [(16, 16, 16), (5, 9, 13),
                                             (1, 7, 2), (20, 3, 1)]]
    tables = Tables.fit(iter(chunks))
    assert tables.k == K
    for chunk in chunks:
        stream = tables.compress(chunk)
        assert stream.shape == chunk.layer.shape
        assert stream.n_blocks == len(chunk.coefs)
        back = tables.decompress(stream)
        assert np.array_equal(back.layer, chunk.layer)
        assert np.array_equal(back.coefs, chunk.coefs)


def test_bytes_round_trip() -> None:
    rng = np.random.default_rng(1)
    chunk = random_chunk(rng, (8, 6, 4))
    tables = Tables.fit([chunk])
    data = tables.to_bytes()
    again = Tables.from_bytes(data, K)
    assert again.to_bytes() == data
    assert again.decompress(tables.compress(chunk)).coefs.tolist() == (
        chunk.coefs.tolist())
    with pytest.raises(ValueError):
        Tables.from_bytes(data + b"\x00", K)
    with pytest.raises(ValueError):
        Tables.from_bytes(data, K + 1)


def test_single_symbol_model() -> None:
    # Every cell empty: each used model has one symbol of frequency 4096,
    # which must neither overflow the encoder nor emit words.
    layer = np.full((4, 4, 4), State.EMPTY, np.int8)
    chunk = Coefficients(layer=layer, coefs=np.zeros((0, K), np.int16))
    tables = Tables.fit([chunk])
    stream = tables.compress(chunk)
    assert len(stream.layer) == 4 and stream.coefs == b""
    assert (tables.decompress(stream).layer == State.EMPTY).all()


def test_invalid_input_is_rejected() -> None:
    rng = np.random.default_rng(2)
    chunk = random_chunk(rng, (8, 8, 8))
    tables = Tables.fit([chunk])
    with pytest.raises(ValueError):
        Tables.fit([])
    bad = Coefficients(chunk.layer, chunk.coefs.copy())
    bad.coefs[0, 3] = -32768
    with pytest.raises(ValueError):
        tables.compress(bad)
    with pytest.raises(ValueError):
        tables.compress(Coefficients(chunk.layer, chunk.coefs[1:]))
    with pytest.raises(ValueError):
        tables.compress(Coefficients(chunk.layer, chunk.coefs[:, :K - 1]))
    with pytest.raises(ValueError):
        tables.compress(Coefficients(
            np.full((8, 8, 8), 2, np.int8), np.zeros((0, K), np.int16)))
    stream = tables.compress(chunk)
    for broken in [
        Stream(stream.shape, stream.n_blocks, stream.layer,
               stream.coefs[:-2]),
        Stream(stream.shape, stream.n_blocks, stream.layer,
               stream.coefs + b"\x00\x00"),
        Stream(stream.shape, stream.n_blocks + 1, stream.layer,
               stream.coefs),
        Stream((0, 8, 8), 0, stream.layer, b""),
    ]:
        with pytest.raises(ValueError):
            tables.decompress(broken)


def test_constructor_refuses() -> None:
    with pytest.raises(TypeError):
        Tables()
