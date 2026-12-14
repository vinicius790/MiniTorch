# `minitorch.nn.ssm` — SSM seletivo (Mamba) e SparseMoE

Modelos de espaço de estados seletivo (Mamba/SSM) e camadas Sparse Mixture-of-Experts.

| Nome | Tipo | Descrição |
|---|---|---|
| [`SelectiveSSM`](#selectivessm) | classe | Bloco de espaço de estados seletivo (estilo Mamba) sobre sequências ``(B, L, d_model)``. |
| [`SparseMoE`](#sparsemoe) | classe | Camada Mixture-of-Experts esparsa com ``TopKRouter`` e perda auxiliar de balanceamento. |

## Detalhes

### SelectiveSSM

```python
SelectiveSSM(d_model: int, d_state: int = 8, expand: int = 2, dt_rank: Optional[int] = None, rng: Optional[np.random.Generator] = None)
```

Bloco de espaço de estados seletivo (estilo Mamba) sobre sequências ``(B, L, d_model)``.

### SparseMoE

```python
SparseMoE(d_model: int, d_ff: int, num_experts: int = 4, top_k: int = 2, shared_expert: bool = False, aux_loss_coef: float = 0.01, rng: Optional[np.random.Generator] ...)
```

Camada Mixture-of-Experts esparsa com ``TopKRouter`` e perda auxiliar de balanceamento.
