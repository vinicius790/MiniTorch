# `minitorch.export` — Export para NumPy

Exporta modelos para **inferência em NumPy puro** (sem MiniTorch instalado).

| Nome | Tipo | Descrição |
|---|---|---|
| [`export_numpy`](#export_numpy) | função | Gera ``path`` (.py) e ``path`` com sufixo .npz; devolve os dois caminhos. |
| [`load_exported`](#load_exported) | função | Importa e executa o módulo Python indicado; use somente arquivos confiáveis. |
| [`UnsupportedLayerError`](#unsupportedlayererror) | classe | Camada sem tradução para NumPy. |

## Detalhes

### export_numpy

```python
export_numpy(model: 'nn.Module', path: 'Union[str, os.PathLike]') -> 'Tuple[Path, Path]'
```

Gera ``path`` (.py) e ``path`` com sufixo .npz; devolve os dois caminhos.

### load_exported

```python
load_exported(path: 'Union[str, os.PathLike]') -> 'Callable[[np.ndarray], np.ndarray]'
```

Importa e executa o módulo Python indicado; use somente arquivos confiáveis.

### UnsupportedLayerError

```python
UnsupportedLayerError
```

Camada sem tradução para NumPy.
