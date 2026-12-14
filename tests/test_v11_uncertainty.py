"""Testes de incerteza: temperature scaling e predição conforme."""
import numpy as np

from minitorch import functional as F
from minitorch.tensor import Tensor
from minitorch.uncertainty import SplitConformalClassifier, TemperatureScaler


def _softmax(z):
    """Softmax estável em NumPy."""
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _dados(n, rng, k=4):
    """Gera logits sintéticos e rótulos amostrados deles."""
    z = rng.normal(size=(n, k)) * 1.5
    p = _softmax(z)
    y = np.array([rng.choice(k, p=pi) for pi in p])
    return z, y


def test_cobertura_empirica():
    """A cobertura empírica deve ser >= 0.85 com alpha=0.1."""
    rng = np.random.default_rng(0)
    zc, yc = _dados(300, rng)
    zt, yt = _dados(500, rng)
    cp = SplitConformalClassifier(alpha=0.1)
    cp.calibrate(_softmax(zc), yc)
    r = cp.evaluate(_softmax(zt), yt)
    assert r["empirical_coverage"] >= 0.85
    assert r["average_set_size"] >= 1.0


def test_fit_reduz_nll_e_preserva_argmax():
    """Logits superconfiantes têm NLL reduzida e argmax inalterado."""
    rng = np.random.default_rng(1)
    z, y = _dados(500, rng)
    z4 = z * 4
    ts = TemperatureScaler()
    nll0 = F.cross_entropy(Tensor(z4, requires_grad=False), y).item()
    T = ts.fit(z4, y)
    out = ts(Tensor(z4, requires_grad=False))
    nll1 = F.cross_entropy(out, y).item()
    assert nll1 < nll0
    assert T > 1.0
    assert np.array_equal(out.data.argmax(1), z4.argmax(1))
