# `minitorch.diffusion` — Modelos de difusão

Modelos de difusão (DDPM, Ho et al., 2020) e amostragem DDIM (Song et al., 2021).

| Nome | Tipo | Descrição |
|---|---|---|
| [`make_beta_schedule`](#make_beta_schedule) | função | Agenda de variâncias β_1..β_T: ``"linear"`` (Ho et al.) ou ``"cosine"`` (Nichol & Dhariwal, 2021: ᾱ_t segue um cosseno, β limitado a 0.999). |
| [`sinusoidal_embedding`](#sinusoidal_embedding) | função | Embedding senoidal de passos inteiros (como as posições do Transformer). |
| [`TimeMLP`](#timemlp) | classe | Rede de ruído ``ε_θ(x, t)``: MLP com SiLU sobre ``[x, embedding(t)]``. |
| [`GaussianDiffusion`](#gaussiandiffusion) | classe | Processo de difusão gaussiano em torno de uma rede de ruído. |

## Detalhes

### make_beta_schedule

```python
make_beta_schedule(timesteps: 'int', kind: 'str' = 'cosine', beta_start: 'float' = 0.0001, beta_end: 'float' = 0.02) -> 'np.ndarray'
```

Agenda de variâncias β_1..β_T: ``"linear"`` (Ho et al.) ou ``"cosine"`` (Nichol & Dhariwal, 2021: ᾱ_t segue um cosseno, β limitado a 0.999).

### sinusoidal_embedding

```python
sinusoidal_embedding(t: 'np.ndarray', dim: 'int', max_period: 'float' = 10000.0) -> 'np.ndarray'
```

Embedding senoidal de passos inteiros (como as posições do Transformer).

### TimeMLP

```python
TimeMLP(dim: 'int', hidden: 'int' = 128, time_dim: 'int' = 32, n_layers: 'int' = 3, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Rede de ruído ``ε_θ(x, t)``: MLP com SiLU sobre ``[x, embedding(t)]``.

### GaussianDiffusion

```python
GaussianDiffusion(model: 'Denoiser', timesteps: 'int' = 100, schedule: 'Union[str, np.ndarray]' = 'cosine') -> 'None'
```

Processo de difusão gaussiano em torno de uma rede de ruído.
