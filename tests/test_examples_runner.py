"""Contracts of the isolated examples runner."""

from pathlib import Path

import pytest

from tools.run_examples import example_chunks, select_chunks


def test_example_chunks_have_stable_sorted_ids():
    paths = [Path(f"example-{index}.py") for index in range(8)]
    chunks = example_chunks(paths, chunk_size=3)
    assert [index for index, _ in chunks] == [0, 1, 2]
    assert [path.name for path in chunks[2][1]] == ["example-6.py", "example-7.py"]


def test_select_example_chunk_preserves_id_and_rejects_invalid_values():
    chunks = example_chunks([Path(f"example-{index}.py") for index in range(8)], 3)
    assert select_chunks(chunks, 2) == [chunks[2]]
    assert select_chunks(chunks, None) == chunks
    for invalid in (-1, 3, True):
        with pytest.raises(ValueError):
            select_chunks(chunks, invalid)


def test_example_chunk_size_must_be_positive_integer():
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            example_chunks([], invalid)
