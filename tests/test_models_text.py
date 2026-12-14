"""Zoo de modelos (MLP, LeNet-5, ResNet, autoencoders, VAE, GPT), texto e make_shapes."""

from __future__ import annotations

import numpy as np
import pytest

import minitorch as mt
from minitorch import data, models, nn, optim, text
from minitorch.autograd import gradcheck
from minitorch.tensor import Tensor


def rng(seed=0):
    return np.random.default_rng(seed)


# ----------------------------------------------------------------- modelos
def test_mlp_variants():
    m = models.MLP(4, [8, 8], 3, activation="gelu", dropout=0.1, batch_norm=True, rng=rng())
    assert m(Tensor(np.ones((5, 4)))).shape == (5, 3)
    types = [type(x).__name__ for x in m.net]
    assert types.count("BatchNorm1d") == 2 and types.count("Dropout") == 2
    with pytest.raises(ValueError):
        models.MLP(4, [8], 3, activation="swish")


def test_lenet_and_resnet_shapes_and_gradients():
    lenet = models.LeNet5(rng=rng())
    assert lenet(Tensor(np.zeros((2, 784)))).shape == (2, 10)
    assert lenet(Tensor(np.zeros((2, 1, 28, 28)))).shape == (2, 10)
    assert lenet.num_parameters() == 61706  # mesma contagem da LeNet-5 clássica (com bias)
    resnet = models.ResNet((1, 1), (4, 8), num_classes=3, rng=rng(1))
    x = Tensor(rng(2).standard_normal((2, 1, 12, 12)))
    out = resnet(x)
    assert out.shape == (2, 3)
    out.sum().backward()
    assert all(p.grad is not None for p in resnet.parameters())
    block = models.BasicBlock(4, 4, rng=rng(3))
    assert isinstance(block.shortcut, nn.Identity)
    down = models.BasicBlock(4, 8, stride=2, rng=rng(4))
    assert down(Tensor(np.zeros((1, 4, 6, 6)))).shape == (1, 8, 3, 3)
    with pytest.raises(ValueError):
        models.ResNet((1,), (4, 8))
    with pytest.raises(ValueError):
        lenet(Tensor(np.zeros((2, 5))))


def test_resnet_learns_synthetic_shapes():
    X, y = mt.datasets.make_shapes(300, size=12, seed=0)
    model = models.ResNet((1, 1), (8, 16), num_classes=3, rng=rng(5))
    opt = optim.Adam(model.parameters(), lr=3e-3)
    loader = data.DataLoader(data.TensorDataset(X, y), batch_size=32, shuffle=True, seed=0)
    for _ in range(6):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            mt.F.cross_entropy(model(xb), yb).backward()
            opt.step()
    model.eval()
    with mt.no_grad():
        acc = mt.metrics.accuracy(model(Tensor(X)), y)
    assert acc >= 0.9


def test_autoencoder_and_vae():
    X = (rng(6).random((64, 16)) > 0.5).astype(float)
    ae = models.Autoencoder(16, 12, 4, rng=rng(7))
    rec = ae(Tensor(X))
    assert rec.shape == (64, 16) and (rec.data > 0).all() and (rec.data < 1).all()
    assert ae.encode(Tensor(X)).shape == (64, 4)
    vae = models.VAE(16, 12, 3, rng=rng(8))
    logits, mu, logvar = vae(Tensor(X))
    assert logits.shape == (64, 16) and mu.shape == logvar.shape == (64, 3)
    loss = models.VAE.loss(logits, X, mu, logvar)
    assert loss.item() > 0
    vae.eval()
    _, mu2, _ = vae(Tensor(X))
    assert np.allclose(vae.reparameterize(mu2, mu2).data, mu2.data)  # eval: z = μ
    assert vae.sample(5, rng=rng(9)).shape == (5, 16)
    # KL analítica: para μ = 0 e log σ² = 0 o termo KL é zero
    zero = Tensor(np.zeros((2, 3)))
    only_rec = models.VAE.loss(Tensor(np.zeros((2, 16))), np.zeros((2, 16)), zero, zero)
    assert np.isclose(only_rec.item(), 16 * np.log(2))
    lv = Tensor(rng(10).standard_normal((2, 3)), requires_grad=True)
    m = Tensor(rng(11).standard_normal((2, 3)), requires_grad=True)
    assert gradcheck(lambda a, b: models.VAE.loss(Tensor(np.zeros((2, 16))), np.zeros((2, 16)), a, b),
                     [m, lv])  # fmt: skip


def test_vae_training_reduces_loss():
    X = np.repeat(np.eye(4), 16, axis=0)  # 4 padrões one-hot
    vae = models.VAE(4, 16, 2, rng=rng(12))
    opt = optim.Adam(vae.parameters(), lr=0.02)
    losses = []
    for _ in range(150):
        opt.zero_grad()
        logits, mu, logvar = vae(Tensor(X))
        loss = models.VAE.loss(logits, X, mu, logvar)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    # o ELBO mínimo para 4 padrões equiprováveis é ~log(4) ≈ 1.39 (a KL precisa codificar 2 bits)
    assert np.mean(losses[-10:]) < 0.7 * losses[0]


def test_gpt_forward_causality_and_generate():
    gpt = models.GPT(vocab_size=11, block_size=8, d_model=16, n_heads=2, n_layers=2, rng=rng(13))
    idx = rng(14).integers(0, 11, size=(2, 6))
    logits = gpt(idx)
    assert logits.shape == (2, 6, 11)
    changed = idx.copy()
    changed[:, -1] = (changed[:, -1] + 1) % 11
    # mudar o último token não altera as previsões das posições anteriores (atenção causal)
    assert np.allclose(gpt(changed).data[:, :-1], logits.data[:, :-1])
    loss = gpt.loss(idx[:, :-1], idx[:, 1:])
    assert np.isclose(loss.item(), np.log(11), atol=0.3)  # inicialização quase uniforme
    out = gpt.generate(idx[0], max_new_tokens=10, temperature=0.0)
    assert out.shape == (1, 16) and np.array_equal(out[0, :6], idx[0])
    greedy_again = gpt.generate(idx[0], 10, temperature=0.0)
    assert np.array_equal(out, greedy_again)  # greedy é determinístico
    sampled = gpt.generate(idx, 3, temperature=1.0, top_k=3, rng=rng(15))
    assert sampled.shape == (2, 9) and gpt.training
    with pytest.raises(ValueError):
        gpt(np.zeros((1, 9), dtype=np.int64))  # excede block_size
    with pytest.raises(ValueError):
        gpt(np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError):
        models.GPT(0, 8)


def test_gpt_learns_a_repeating_pattern():
    pattern = np.tile(np.array([0, 1, 2, 3, 4]), 40)
    ds = text.make_lm_dataset(pattern, block_size=8)
    gpt = models.GPT(5, 8, d_model=16, n_heads=2, n_layers=1, rng=rng(16))
    opt = optim.Adam(gpt.parameters(), lr=0.01)
    loader = data.DataLoader(ds, batch_size=32, shuffle=True, seed=0)
    for _ in range(4):
        for xb, yb in loader:
            opt.zero_grad()
            gpt.loss(xb, yb).backward()
            opt.step()
    out = gpt.generate([0, 1, 2], 7, temperature=0.0)
    assert out[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]


# ------------------------------------------------------------------- texto
def test_char_tokenizer_roundtrip_and_unknown():
    tok = text.CharTokenizer.fit("banana!")
    assert tok.vocab_size == 4 and tok.decode(tok.encode("nab")) == "nab"
    with pytest.raises(KeyError):
        tok.encode("x")
    tok2 = text.CharTokenizer.fit("ab", unk="?")
    assert tok2.decode(tok2.encode("abc")) == "ab?"
    clone = text.CharTokenizer.from_dict(tok2.to_dict())
    assert clone.itos == tok2.itos and clone.unk == "?"
    with pytest.raises(ValueError):
        text.CharTokenizer([])


def test_bpe_tokenizer():
    corpus = "o rato roeu a roupa do rei de roma " * 5
    bpe = text.BPETokenizer.train(corpus, vocab_size=40)
    assert bpe.vocab_size <= 40 and len(bpe.merges) > 0
    ids = bpe.encode("o rato roeu")
    assert bpe.decode(ids) == "o rato roeu"
    assert len(ids) < len("o rato roeu")  # comprime: fusões viram tokens
    assert "ro" in bpe.itos or any(len(t) > 1 for t in bpe.itos)
    again = text.BPETokenizer.from_dict(bpe.to_dict())
    assert np.array_equal(again.encode(corpus), bpe.encode(corpus))
    with pytest.raises(KeyError):
        bpe.encode("xyz")
    with pytest.raises(ValueError):
        text.BPETokenizer.train("abc", vocab_size=2)
    with pytest.raises(ValueError):
        text.BPETokenizer.train("", 10)
    assert text.BPETokenizer.train("abcd", 100).merges == []  # nenhum par repetido


def test_make_lm_dataset_and_sampling():
    ds = text.make_lm_dataset(np.arange(10), block_size=4, stride=2)
    x, y = ds[1]
    assert x.tolist() == [2, 3, 4, 5] and y.tolist() == [3, 4, 5, 6] and len(ds) == 3
    with pytest.raises(ValueError):
        text.make_lm_dataset(np.arange(3), block_size=4)
    logits = np.array([[0.0, 5.0, 1.0], [2.0, 0.0, 9.0]])
    assert text.sample_next(logits, temperature=0).tolist() == [1, 2]
    draws = {int(text.sample_next(logits[:1], top_k=1, rng=rng(i))[0]) for i in range(20)}
    assert draws == {1}
    nucleus = {int(text.sample_next(np.array([[5.0, 4.9, -9.0]]), top_p=0.9, rng=rng(i))[0])
               for i in range(50)}  # fmt: skip
    assert nucleus == {0, 1}  # o token improvável é cortado
    with pytest.raises(ValueError):
        text.sample_next(logits, top_k=0)
    with pytest.raises(ValueError):
        text.sample_next(logits, top_p=1.5)


# ------------------------------------------------------------ make_shapes
def test_make_shapes():
    X, y = mt.datasets.make_shapes(30, size=10, seed=0)
    assert X.shape == (30, 1, 10, 10) and set(y.tolist()) == {0, 1, 2}
    assert 0 <= X.min() and X.max() <= 1
    X2, _ = mt.datasets.make_shapes(30, size=10, seed=0)
    assert np.array_equal(X, X2)
    assert len(mt.datasets.SHAPE_CLASSES) == 3
    with pytest.raises(ValueError):
        mt.datasets.make_shapes(10, size=5)
