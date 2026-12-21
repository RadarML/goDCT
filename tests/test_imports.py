import go_dct


def test_public_names_exist() -> None:
    missing = [name for name in go_dct.__all__ if not hasattr(go_dct, name)]
    assert not missing, f"go_dct.__all__ names missing: {missing}"
