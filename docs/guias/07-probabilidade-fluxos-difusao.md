# Guia 7 — Probabilidade, fluxos e difusão

## 1. Distribuições diferenciáveis

`minitorch.distributions` segue a API do `torch.distributions`: parâmetros podem
ser `Tensor` com gradiente, `log_prob`/`entropy`/`mean` são diferenciáveis e
`rsample` faz amostragem **reparametrizada**.

```python
import numpy as np
import minitorch as mt
from minitorch import distributions as D

mu = mt.Tensor(np.array(0.5), requires_grad=True)
sigma = mt.Tensor(np.array(1.2), requires_grad=True)
normal = D.Normal(mu, sigma)

x = normal.rsample((10_000,), rng=np.random.default_rng(0))
(x * x).mean().backward()  # ∂E[x²]/∂μ = 2μ, ∂E[x²]/∂σ = 2σ
print(round(mu.grad.item(), 2), round(sigma.grad.item(), 2))

print(normal.log_prob(0.0).item(), normal.entropy().item())
cat = D.Categorical(logits=np.log([0.2, 0.5, 0.3]))
print(cat.sample((5,), rng=np.random.default_rng(1)).data, cat.entropy().item())
```

Disponíveis: `Normal`, `LogNormal`, `Uniform`, `Exponential`, `Laplace`,
`Gumbel`, `Bernoulli`, `Categorical`, `OneHotCategorical` e `Independent`
(trata dimensões de lote como evento: uma gaussiana diagonal é
`Independent(Normal(m, s), 1)`).

## 2. KL analítica e registro

```python
p, q = D.Normal(0.0, 1.0), D.Normal(1.0, 2.0)
print("KL(p‖q) =", D.kl_divergence(p, q).item())


@D.register_kl(D.Laplace, D.Normal)
def kl_laplace_normal(p, q):  # pares novos entram pelo registro
    return p.loc * 0.0 + 0.123


print(D.kl_divergence(D.Laplace(0.0, 1.0), D.Normal(0.0, 1.0)).item())
```

## 3. Gumbel-softmax

Amostras **relaxadas** de uma categórica, diferenciáveis em relação aos logits;
com `hard=True` o forward é one-hot e o backward usa o gradiente suave:

```python
logits = mt.Tensor(np.log([[0.1, 0.6, 0.3]]), requires_grad=True)
amostra = mt.F.gumbel_softmax(logits, tau=0.5, hard=True, rng=np.random.default_rng(0))
(amostra * mt.Tensor(np.array([[1.0, 2.0, 3.0]]))).sum().backward()
print(amostra.data, logits.grad.round(3))
```

## 4. Fluxos normalizadores (RealNVP)

Um fluxo é uma bijeção com Jacobiano barato; a densidade é **exata**:
`log p(x) = log p_Z(f(x)) + log|det ∂f/∂x|`.

```python
from minitorch import optim
from minitorch.flows import RealNVP

X, _ = mt.datasets.make_moons(256, noise=0.05, seed=0)
X = (X - X.mean(0)) / X.std(0)
fluxo = RealNVP(2, n_layers=4, hidden=16, rng=np.random.default_rng(0))
opt = optim.Adam(fluxo.parameters(), lr=5e-3)
for _ in range(40):
    opt.zero_grad()
    nll = -fluxo.log_prob(mt.Tensor(X)).mean()
    nll.backward()
    opt.step()
print(
    "NLL:", round(nll.item(), 3), "| amostras:", fluxo.sample(3, rng=np.random.default_rng(1)).shape
)
```

## 5. Difusão (DDPM e DDIM)

O processo direto adiciona ruído: `x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε`. Uma rede aprende a
prever ε; a amostragem remove o ruído passo a passo.

```python
from minitorch.diffusion import GaussianDiffusion, TimeMLP

rede = TimeMLP(2, hidden=32, time_dim=16, n_layers=2, rng=np.random.default_rng(0))
difusao = GaussianDiffusion(rede, timesteps=50, schedule="cosine")
opt = optim.Adam(rede.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
for _ in range(30):
    opt.zero_grad()
    perda = difusao.loss(mt.Tensor(X), rng=rng)
    perda.backward()
    opt.step()

ddpm = difusao.sample(100, rng=np.random.default_rng(1))  # 50 passos
ddim = difusao.ddim_sample(100, steps=10, clip_denoised=(-3, 3))  # 10 passos
print(ddpm.shape, ddim.shape)
```

`clip_denoised` recorta a previsão de x₀ ao intervalo dos dados — importante com
modelos imperfeitos, pois nos primeiros passos o erro de ε é amplificado por 1/√ᾱ_t.
Exemplos completos: `examples/flow_moons.py`, `examples/diffusion_2d.py`,
`examples/variational_inference.py`.
