"""Regressões para a matriz e para o runner isolado de exemplos."""

from pathlib import Path

import pytest

from tools.run_examples import example_chunks, select_chunks
from tools.test_matrix import GROUPS, _validate_matrix


def test_matrix_is_complete_and_example_chunk_ids_are_stable() -> None:
    _validate_matrix()
    assert "integration-docs" in GROUPS
    assert "examples" in GROUPS
    assert "reference-projects" in GROUPS

    paths = [Path(f"example-{index}.py") for index in range(8)]
    chunks = example_chunks(paths, chunk_size=3)
    assert [chunk_id for chunk_id, _ in chunks] == [0, 1, 2]
    assert [path.name for path in chunks[2][1]] == ["example-6.py", "example-7.py"]


def test_example_chunk_selection_preserves_ids_and_rejects_invalid_indices() -> None:
    chunks = example_chunks([Path(f"example-{index}.py") for index in range(8)], 3)
    assert select_chunks(chunks, None) == chunks
    assert select_chunks(chunks, 2) == [chunks[2]]
    for invalid in (-1, 3, True):
        with pytest.raises(ValueError):
            select_chunks(chunks, invalid)


def test_example_chunk_size_must_be_positive_integer() -> None:
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            example_chunks([], invalid)
