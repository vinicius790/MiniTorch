# `minitorch.tokenizers` — Adaptadores opcionais de tokenizers externos

Adaptador opcional para tokenizers JSON do ecossistema Hugging Face.

| Nome | Tipo | Descrição |
|---|---|---|
| [`HuggingFaceTokenizer`](#huggingfacetokenizer) | classe | Adaptador semântico de tokenizers JSON com IDs preservados. |

## Detalhes

### HuggingFaceTokenizer

```python
HuggingFaceTokenizer(backend: '_TokenizerBackend') -> 'None'
```

Adaptador semântico de tokenizers JSON com IDs preservados.
