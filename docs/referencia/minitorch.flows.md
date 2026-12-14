# `minitorch.flows` — Fluxos normalizadores

Fluxos normalizadores: densidade exata por mudança de variáveis.

| Nome | Tipo | Descrição |
|---|---|---|
| [`AffineCoupling`](#affinecoupling) | classe | Acoplamento afim com máscara binária ``mask`` (1 = coordenada condicionante). |
| [`RealNVP`](#realnvp) | classe | Pilha de acoplamentos com máscaras alternadas sobre base N(0, I). |

## Detalhes

### AffineCoupling

```python
AffineCoupling(mask: 'np.ndarray', hidden: 'int' = 64, layers: 'int' = 2, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Acoplamento afim com máscara binária ``mask`` (1 = coordenada condicionante).

### RealNVP

```python
RealNVP(dim: 'int', n_layers: 'int' = 6, hidden: 'int' = 64, mlp_layers: 'int' = 2, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Pilha de acoplamentos com máscaras alternadas sobre base N(0, I).
