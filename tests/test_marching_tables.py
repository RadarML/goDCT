import importlib.util
from pathlib import Path

import numpy as np

from go_dct.mesh import _marching_tables


def test_tables_match_generator() -> None:
    """The shipped tables are those of `scripts/marching_tables.py`."""
    script = Path(__file__).parents[1] / "scripts" / "marching_tables.py"
    spec = importlib.util.spec_from_file_location("marching_tables", script)
    assert spec is not None and spec.loader is not None
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    tables = _marching_tables.Tables.load()
    shipped = {"cases": tables.cases, "subconfig13": tables.subconfig13}
    shipped |= {f"tiling_{k}": v for k, v in tables.tilings.items()}
    shipped |= {f"test_{k}": v for k, v in tables.tests.items()}
    expected = gen.arrays()
    assert shipped.keys() == expected.keys()
    for name, a in expected.items():
        assert shipped[name].dtype == a.dtype, name
        assert np.array_equal(shipped[name], a), name
