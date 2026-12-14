"""Vocabulário BPE com tokens repetidos é recusado ao carregar (merges inconsistentes)."""

import pytest

from minitorch.text import BPETokenizer


def test_duplicate_merge_is_rejected():
    with pytest.raises(ValueError, match="repetidos"):
        BPETokenizer(["a", "b"], [("a", "b"), ("a", "b")])


def test_train_roundtrip_still_works():
    tok = BPETokenizer.train("abababcbc" * 4, vocab_size=8)
    assert len(set(tok.itos)) == len(tok.itos)
    assert tok.decode(tok.encode("abababcbc")) == "abababcbc"
