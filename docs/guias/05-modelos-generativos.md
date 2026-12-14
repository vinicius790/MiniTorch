# Guia 5 — Modelos generativos

Autoencoder, autoencoder variacional (VAE) e rede adversária generativa (GAN).

## 1. Autoencoder

Comprime a entrada num código pequeno e reconstrói:

```python
import numpy as np
import minitorch as mt
from minitorch import models, optim

X, _ = mt.datasets.make_shapes(200, size=12, seed=0)
X = X.reshape(200, -1)
ae = models.Autoencoder(144, hidden=64, latent=8, rng=np.random.default_rng(0))
opt = optim.Adam(ae.parameters(), lr=3e-3)
for _ in range(30):
    opt.zero_grad()
    perda = mt.F.binary_cross_entropy(ae(mt.Tensor(X)), X)
    perda.backward()
    opt.step()
print("reconstrução (BCE):", round(perda.item(), 3), "| código:", ae.encode(mt.Tensor(X[:1])).shape)
```

## 2. VAE: um autoencoder que aprende uma distribuição

O encoder produz `μ` e `log σ²` de uma gaussiana `q(z|x)`; o decoder reconstrói
a partir de `z = μ + σ·ε` (ε ~ N(0, I)) — o **truque da reparametrização**
torna a amostragem diferenciável. A perda é o ELBO negativo:

    perda = BCE(reconstrução, x) + β · KL(q(z|x) ‖ N(0, I))
    KL = ½ Σ (σ² + μ² - log σ² - 1)

```python
vae = models.VAE(144, hidden=64, latent=4, rng=np.random.default_rng(1))
opt = optim.Adam(vae.parameters(), lr=3e-3)
for _ in range(40):
    opt.zero_grad()
    logits, mu, logvar = vae(mt.Tensor(X))
    elbo = models.VAE.loss(logits, X, mu, logvar)
    elbo.backward()
    opt.step()
novas = vae.sample(3, rng=np.random.default_rng(2))  # decodifica z ~ N(0, I)
print("-ELBO:", round(elbo.item(), 1), "| amostras:", novas.shape)
```

Em `eval()`, `reparameterize` devolve `μ` (sem ruído). `examples/vae_shapes.py`
desenha original, reconstrução e uma forma gerada em ASCII.

## 3. GAN: dois modelos em competição

O discriminador `D` aprende a separar dados reais de falsos; o gerador `G`
aprende a enganá-lo. O detalhe técnico central é o `detach()`: no passo do
discriminador o gradiente **não** deve chegar ao gerador.

```python
nn = mt.nn
g = np.random.default_rng(2)
G = nn.Sequential(nn.Linear(4, 16, rng=g), nn.ReLU(), nn.Linear(16, 1, rng=g))
D = nn.Sequential(nn.Linear(1, 16, rng=g), nn.LeakyReLU(0.2), nn.Linear(16, 1, rng=g))
opt_g = optim.Adam(G.parameters(), lr=2e-3, betas=(0.5, 0.999))
opt_d = optim.Adam(D.parameters(), lr=2e-3, betas=(0.5, 0.999))
bce = mt.F.binary_cross_entropy_with_logits
um, zero = np.ones((64, 1)), np.zeros((64, 1))
for _ in range(300):
    real = mt.Tensor(g.normal(3.0, 0.5, (64, 1)))
    falso = G(mt.Tensor(g.standard_normal((64, 4))))
    opt_d.zero_grad()
    (bce(D(real), um) + bce(D(falso.detach()), zero)).backward()  # treina só D
    opt_d.step()
    opt_g.zero_grad()
    bce(D(falso), um).backward()  # G quer que D diga "real"
    opt_g.step()
with mt.no_grad():
    print("média gerada:", round(float(G(mt.Tensor(g.standard_normal((1000, 4)))).data.mean()), 2))
```

GANs são instáveis por natureza (podem colapsar num modo); `betas=(0.5, 0.999)`
no Adam e `LeakyReLU` no discriminador são heurísticas clássicas (DCGAN).
`examples/gan_1d.py` treina 1500 passos e mostra o histograma do que foi gerado.
