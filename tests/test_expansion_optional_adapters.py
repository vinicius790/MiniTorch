from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minitorch.rl import GymnasiumAdapter, adapt_gymnasium
from minitorch.tokenizers import HuggingFaceTokenizer


class FakeBackend:
    def __init__(self):
        self.vocab = {"[UNK]": 0, "ola": 1, "mundo": 2}

    def encode(self, sequence, pair=None, **kwargs):
        class Encoded:
            ids = [self.vocab.get(item, 0) for item in sequence.split()]
        return Encoded()

    def decode(self, ids, skip_special_tokens=True):
        reverse = {value: key for key, value in self.vocab.items()}
        return " ".join(reverse[index] for index in ids)

    def get_vocab_size(self, with_added_tokens=True):
        return len(self.vocab)

    def get_vocab(self, with_added_tokens=True):
        return dict(self.vocab)

    def save(self, path, pretty=True):
        Path(path).write_text(json.dumps(self.vocab), encoding="utf-8")


class FakeDiscrete:
    n = 2


class FakeBox:
    low = np.array([-1.0, -1.0])
    high = np.array([1.0, 1.0])
    shape = (2,)


class FakeEnv:
    action_space = FakeDiscrete()
    observation_space = FakeBox()

    def __init__(self):
        self.seed = None
        self.closed = False

    def reset(self, seed=None):
        self.seed = seed
        return np.zeros(2), {"seed": seed}

    def step(self, action):
        return np.ones(2), 1.5, False, True, {"action": action}

    def render(self):
        return "frame"

    def close(self):
        self.closed = True


def test_huggingface_tokenizer_adapter_contract_and_local_save(tmp_path):
    tokenizer = HuggingFaceTokenizer(FakeBackend())
    ids = tokenizer.encode("ola mundo")
    assert ids.dtype == np.int64
    assert ids.tolist() == [1, 2]
    assert tokenizer.decode(ids) == "ola mundo"
    assert tokenizer.vocab_size == 3
    assert tokenizer.get_vocab()["mundo"] == 2
    target = tmp_path / "nested" / "tokenizer.json"
    tokenizer.save(target)
    assert json.loads(target.read_text(encoding="utf-8"))["ola"] == 1
    assert tokenizer.decode([]) == ""


def test_huggingface_tokenizer_rejects_invalid_input():
    tokenizer = HuggingFaceTokenizer(FakeBackend())
    with pytest.raises(TypeError):
        tokenizer.encode(123)
    with pytest.raises(TypeError):
        tokenizer.decode([1.2])
    with pytest.raises(ValueError):
        tokenizer.decode([-1])
    with pytest.raises(TypeError):
        tokenizer.decode([True, 1])
    with pytest.raises(TypeError):
        HuggingFaceTokenizer(object())


def test_huggingface_from_file_reports_optional_dependency_or_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        HuggingFaceTokenizer.from_file(tmp_path / "missing.json")
    file = tmp_path / "tokenizer.json"
    file.write_text("{}", encoding="utf-8")
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="minitorch\\[tokenizers\\]"):
            HuggingFaceTokenizer.from_file(file)


def test_gymnasium_adapter_converts_spaces_and_preserves_terminal_flags():
    env = FakeEnv()
    adapter = GymnasiumAdapter(env)
    obs, info = adapter.reset(seed=123)
    assert obs.shape == (2,)
    assert info == {"seed": 123}
    assert env.seed == 123
    obs, reward, terminated, truncated, info = adapter.step(1)
    assert reward == 1.5
    assert not terminated and truncated
    assert info == {"action": 1}
    assert adapter.render() == "frame"
    adapter.close()
    assert env.closed
    assert repr(adapt_gymnasium(FakeEnv())).startswith("GymnasiumAdapter(")


def test_gymnasium_adapter_rejects_old_api_and_invalid_action():
    class OldEnv(FakeEnv):
        def step(self, action):
            return np.ones(2), 1.0, True, {}

    adapter = GymnasiumAdapter(FakeEnv())
    with pytest.raises(ValueError):
        adapter.step(7)
    with pytest.raises(TypeError, match="observation, reward, terminated, truncated, info"):
        GymnasiumAdapter(OldEnv()).step(0)


def test_gymnasium_adapter_validates_spaces_reward_and_flags():
    class BadRewardEnv(FakeEnv):
        def step(self, action):
            return np.ones(2), np.nan, False, False, {}

    class BadFlagEnv(FakeEnv):
        def step(self, action):
            return np.ones(2), 1.0, 1, False, {}

    class UnsupportedEnv(FakeEnv):
        action_space = object()

    with pytest.raises(ValueError, match="finito"):
        GymnasiumAdapter(BadRewardEnv()).step(0)
    with pytest.raises(TypeError, match="booleanos"):
        GymnasiumAdapter(BadFlagEnv()).step(0)
    with pytest.raises(TypeError, match="Discrete e Box"):
        GymnasiumAdapter(UnsupportedEnv())


def test_gymnasium_box_action_validation():
    env = FakeEnv()
    env.action_space = FakeBox()
    adapter = GymnasiumAdapter(env)
    with pytest.raises(ValueError, match="ação inválida"):
        adapter.step([2.0, 0.0])


def test_real_huggingface_tokenizers_json_round_trip(tmp_path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    backend = Tokenizer(models.BPE(unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.train_from_iterator(
        ["minitorch aprende redes neurais", "redes neurais treinam modelos"],
        trainers.BpeTrainer(vocab_size=32, special_tokens=["[UNK]"]),
    )
    path = tmp_path / "tokenizer.json"
    backend.save(str(path))
    adapter = HuggingFaceTokenizer.from_file(path)
    ids = adapter.encode("minitorch aprende")
    assert ids.dtype == np.int64
    assert adapter.decode(ids) == "minitorch aprende"


def test_real_gymnasium_cartpole_adapter():
    gymnasium = pytest.importorskip("gymnasium")
    env = gymnasium.make("CartPole-v1")
    adapter = GymnasiumAdapter(env)
    try:
        observation, info = adapter.reset(seed=123)
        assert np.asarray(observation).shape == (4,)
        assert isinstance(info, dict)
        result = adapter.step(0)
        assert len(result) == 5
        assert isinstance(result[1], float)
        assert isinstance(result[2], bool) and isinstance(result[3], bool)
    finally:
        adapter.close()
