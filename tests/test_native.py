import numpy as np
import pytest
from helpers import OCCUPIED, UNOCCUPIED, K, build, random_coefs, random_layer

import godct
from godct import Tables


def test_native_module_loads() -> None:
    assert godct.__version__ == "0.1.0"


def test_layer_and_coefs_round_trip() -> None:
    rng = np.random.default_rng(0)
    t = 16
    layers = [random_layer(rng, t) for _ in range(3)]
    coefs = [random_coefs(rng, int((x == OCCUPIED).sum())) for x in layers]
    tables = build(layers, coefs)
    for layer, c in zip(layers, coefs):
        ls = tables.encode_layer(layer.tobytes(), t)
        back = np.frombuffer(tables.decode_layer(ls, t), np.int8)
        assert np.array_equal(back.reshape(t, t, t), layer)
        cs = tables.encode_coefs(c.astype("<i2").tobytes())
        back_c = np.frombuffer(tables.decode_coefs(cs, len(c)), "<i2")
        assert np.array_equal(back_c.reshape(-1, K), c)


def test_tables_bytes_round_trip() -> None:
    rng = np.random.default_rng(1)
    layer = random_layer(rng, 8)
    tables = build([layer], [random_coefs(rng, 10)])
    data = tables.to_bytes()
    assert Tables(data, K).to_bytes() == data
    with pytest.raises(ValueError):
        Tables(data + b"\x00", K)
    with pytest.raises(ValueError):
        Tables(data, K + 1)


def test_single_symbol_model() -> None:
    # Every cell unoccupied: each used model has one symbol of frequency
    # 4096, which must neither overflow the encoder nor emit words.
    t = 4
    layer = np.full((t, t, t), UNOCCUPIED, np.int8)
    tables = build([layer], [np.zeros((0, K), np.int16)])
    ls = tables.encode_layer(layer.tobytes(), t)
    assert len(ls) == 4
    back = np.frombuffer(tables.decode_layer(ls, t), np.int8)
    assert (back == UNOCCUPIED).all()


def test_empty_coefficient_stream() -> None:
    t = 4
    layer = np.full((t, t, t), UNOCCUPIED, np.int8)
    tables = build([layer], [np.zeros((0, K), np.int16)])
    assert tables.encode_coefs(b"") == b""
    assert tables.decode_coefs(b"", 0) == b""
    with pytest.raises(ValueError):
        tables.decode_coefs(b"\x00\x00\x01\x00", 0)


def test_invalid_input_is_rejected() -> None:
    rng = np.random.default_rng(2)
    t = 8
    layer = random_layer(rng, t)
    coefs = random_coefs(rng, int((layer == OCCUPIED).sum()))
    tables = build([layer], [coefs])
    bad = coefs.copy()
    bad[0, 3] = -32768
    with pytest.raises(ValueError):
        tables.encode_coefs(bad.astype("<i2").tobytes())
    with pytest.raises(ValueError):
        tables.encode_layer(np.full(t**3, 2, np.int8).tobytes(), t)
    stream = tables.encode_coefs(coefs.astype("<i2").tobytes())
    with pytest.raises(ValueError):
        tables.decode_coefs(stream[:-2], len(coefs))
    with pytest.raises(ValueError):
        tables.decode_coefs(stream + b"\x00\x00", len(coefs))
