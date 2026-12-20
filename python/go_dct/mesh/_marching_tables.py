"""Marching cubes lookup tables."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

import numpy as np


@dataclass(frozen=True)
class Tables:
    """Marching-cubes lookup tables, as `int8` arrays.

    The tables triangulate a cell in three steps:

    1. `cases` maps the cell's sign pattern, with bit `n` set where corner
       `n` is positive, to a case and a configuration. A case is one of 15
       shapes of the surface, up to rotation, reflection and sign flip; a
       configuration is its orientation.
    2. If the case is ambiguous, the face and interior tests in `tests` pick
       its subcase. Case 13 maps its six face tests to a subconfiguration
       through `subconfig13`.
    3. `tilings` gives the triangles of the case or subcase (such as "7_2"),
       as edge numbers, where 12 stands for the cell's center.

    Corners, edges and faces are numbered as in `CORNERS`, `EDGES` and
    `FACES`.

    Attributes:
        cases: case and configuration of each sign pattern, `[pattern][2]`.
        tilings: triangles of each tiling, `[config][triangle][3]` or
            `[config][subcase][triangle][3]`.
        tests: arguments of each ambiguous case's tests, `[config]` or
            `[config][argument]`.
        subconfig13: subconfiguration of case 13 for each outcome of its
            face tests (bit `i` for test `i`), or -1 for outcomes that
            cannot occur.
    """

    PATH: ClassVar[Path] = Path(__file__).with_name("_marching_tables.npz")
    CORNERS: ClassVar[tuple[tuple[int, ...], ...]] = (
        (0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
        (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0),
    )
    EDGES: ClassVar[tuple[tuple[int, ...], ...]] = (
        (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    FACES: ClassVar[tuple[tuple[int, ...], ...]] = (
        (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0),
        (0, 3, 2, 1), (4, 7, 6, 5),
    )
    INTERIOR: ClassVar[tuple[tuple[int, ...], ...]] = (
        (0, 1, 3, 2, 7, 6, 4, 5), (1, 2, 0, 3, 4, 7, 5, 6),
        (2, 3, 1, 0, 5, 4, 6, 7), (3, 0, 2, 1, 6, 5, 7, 4),
        (4, 5, 7, 6, 3, 2, 0, 1), (5, 6, 4, 7, 0, 3, 1, 2),
        (6, 7, 5, 4, 1, 0, 2, 3), (7, 4, 6, 5, 2, 1, 3, 0),
        (0, 4, 3, 7, 2, 6, 1, 5), (1, 5, 0, 4, 3, 7, 2, 6),
        (2, 6, 1, 5, 0, 4, 3, 7), (3, 7, 2, 6, 1, 5, 0, 4),
    )

    cases: np.ndarray
    tilings: dict[str, np.ndarray]
    tests: dict[str, np.ndarray]
    subconfig13: np.ndarray

    @classmethod
    def load(cls) -> Self:
        """Read the tables from `PATH`."""
        with np.load(cls.PATH) as f:

            def group(prefix: str) -> dict[str, np.ndarray]:
                return {
                    name.removeprefix(prefix): f[name]
                    for name in f.files if name.startswith(prefix)}

            return cls(
                f["cases"], group("tiling_"), group("test_"),
                f["subconfig13"])
