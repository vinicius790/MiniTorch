# `minitorch.nn.tabular` — Deep learning tabular (FT-Transformer e TabResNet)

Blocos de Deep Learning tabular: Tokenizers de features, TabResNet e FT-Transformer.

| Nome | Tipo | Descrição |
|---|---|---|
| [`NumericalFeatureTokenizer`](#numericalfeaturetokenizer) | classe | Converte ``(N, F_num)`` em tokens ``(N, F_num, d_token)`` via projeção por coluna. |
| [`CategoricalFeatureTokenizer`](#categoricalfeaturetokenizer) | classe | Converte colunas categóricas inteiras ``(N, F_cat)`` em tokens ``(N, F_cat, d_token)``. |
| [`TabResNetBlock`](#tabresnetblock) | classe | Bloco residual tabular (BatchNorm -> Linear -> ReLU -> Dropout -> Linear + resíduo). |
| [`FTTransformer`](#fttransformer) | classe | Feature Tokenizer + Transformer para dados tabulares numéricos e categóricos. |

## Detalhes

### NumericalFeatureTokenizer

```python
NumericalFeatureTokenizer(n_features: int, d_token: int, bias: bool = True, rng: Optional[np.random.Generator] = None)
```

Converte ``(N, F_num)`` em tokens ``(N, F_num, d_token)`` via projeção por coluna.

### CategoricalFeatureTokenizer

```python
CategoricalFeatureTokenizer(cardinalities: Sequence[int], d_token: int, bias: bool = True, rng: Optional[np.random.Generator] = None)
```

Converte colunas categóricas inteiras ``(N, F_cat)`` em tokens ``(N, F_cat, d_token)``.

### TabResNetBlock

```python
TabResNetBlock(d_main: int, d_hidden: int, dropout: float = 0.0, rng: Optional[np.random.Generator] = None)
```

Bloco residual tabular (BatchNorm -> Linear -> ReLU -> Dropout -> Linear + resíduo).

### FTTransformer

```python
FTTransformer(n_num_features: int, d_token: int = 32, n_heads: int = 4, n_layers: int = 2, n_classes: int = 2, cardinalities: Sequence[int] = (), ff_mult: int = 2, dropou...)
```

Feature Tokenizer + Transformer para dados tabulares numéricos e categóricos.
