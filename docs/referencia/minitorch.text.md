# `minitorch.text` — Tokenizadores didáticos e texto

Texto: tokenizadores (caracteres e BPE), janelas de treino e amostragem de tokens.

| Nome | Tipo | Descrição |
|---|---|---|
| [`CharTokenizer`](#chartokenizer) | classe | Um token por caractere. ``unk`` (opcional) substitui caracteres desconhecidos. |
| [`BPETokenizer`](#bpetokenizer) | classe | Byte-Pair Encoding em nível de caracteres (Sennrich et al., 2016). |
| [`make_lm_dataset`](#make_lm_dataset) | função | Janelas (X, Y) para modelagem de linguagem: Y é X deslocado um token à frente. |
| [`sample_next`](#sample_next) | função | Sorteia um token por linha de ``logits`` (N, V). |

## Detalhes

### CharTokenizer

```python
CharTokenizer(chars: 'Sequence[str]', unk: 'Optional[str]' = None) -> 'None'
```

Um token por caractere. ``unk`` (opcional) substitui caracteres desconhecidos.

### BPETokenizer

```python
BPETokenizer(base_chars: 'Sequence[str]', merges: 'Sequence[Tuple[str, str]]') -> 'None'
```

Byte-Pair Encoding em nível de caracteres (Sennrich et al., 2016).

### make_lm_dataset

```python
make_lm_dataset(ids: 'Sequence[int]', block_size: 'int', stride: 'int' = 1) -> 'TensorDataset'
```

Janelas (X, Y) para modelagem de linguagem: Y é X deslocado um token à frente.

### sample_next

```python
sample_next(logits: 'np.ndarray', temperature: 'float' = 1.0, top_k: 'Optional[int]' = None, top_p: 'Optional[float]' = None, rng: 'Optional[np.random.Generator]' = Non...)
```

Sorteia um token por linha de ``logits`` (N, V).
