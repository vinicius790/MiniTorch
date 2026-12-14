# `minitorch.nn.prune` — Poda

Poda (pruning) de pesos no estilo ``torch.nn.utils.prune``.

| Nome | Tipo | Descrição |
|---|---|---|
| [`l1_unstructured`](#l1_unstructured) | função | Poda os pesos de menor \|valor\| (``amount``: fração ou quantidade dos vivos). |
| [`random_unstructured`](#random_unstructured) | função | Poda pesos vivos escolhidos ao acaso. |
| [`global_unstructured`](#global_unstructured) | função | Poda por magnitude considerando **todos** os tensores juntos (limiar global): camadas com pesos menores perdem proporcionalmente mais. |
| [`remove`](#remove) | função | Torna a poda permanente: ``weight`` volta a ser um Parameter (o mesmo objeto de ``weight_orig``) com os zeros gravados; máscara e hook são removidos. |
| [`is_pruned`](#is_pruned) | função | Se ``module.name`` (ou, sem ``name``, algum submódulo) está podado. |
| [`sparsity`](#sparsity) | função | Fração de zeros: num tensor/array, ou nos pesos efetivos de um módulo podado (considera ``weight`` = orig·máscara). |

## Detalhes

### l1_unstructured

```python
l1_unstructured(module: 'Module', name: 'str' = 'weight', amount: 'Amount' = 0.5) -> 'Module'
```

Poda os pesos de menor |valor| (``amount``: fração ou quantidade dos vivos).

### random_unstructured

```python
random_unstructured(module: 'Module', name: 'str' = 'weight', amount: 'Amount' = 0.5, rng: 'Optional[np.random.Generator]' = None) -> 'Module'
```

Poda pesos vivos escolhidos ao acaso.

### global_unstructured

```python
global_unstructured(parameters: 'Iterable[Tuple[Module, str]]', amount: 'Amount') -> 'None'
```

Poda por magnitude considerando **todos** os tensores juntos (limiar global): camadas com pesos menores perdem proporcionalmente mais.

### remove

```python
remove(module: 'Module', name: 'str' = 'weight') -> 'Module'
```

Torna a poda permanente: ``weight`` volta a ser um Parameter (o mesmo objeto de ``weight_orig``) com os zeros gravados; máscara e hook são removidos.

### is_pruned

```python
is_pruned(module: 'Module', name: 'Optional[str]' = None) -> 'bool'
```

Se ``module.name`` (ou, sem ``name``, algum submódulo) está podado.

### sparsity

```python
sparsity(obj: 'Union[Module, Tensor, np.ndarray]') -> 'float'
```

Fração de zeros: num tensor/array, ou nos pesos efetivos de um módulo podado (considera ``weight`` = orig·máscara).
