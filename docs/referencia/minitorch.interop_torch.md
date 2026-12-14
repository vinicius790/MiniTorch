# `minitorch.interop_torch` — Interoperabilidade opcional e paridade com PyTorch

Interoperabilidade opcional com PyTorch: ponte de tensores, pesos e paridade.

| Nome | Tipo | Descrição |
|---|---|---|
| [`to_torch_tensor`](#to_torch_tensor) | função | Converte ``minitorch.Tensor`` (ou ``ndarray``) em ``torch.Tensor`` preservando dtype. |
| [`from_torch_tensor`](#from_torch_tensor) | função | Converte um ``torch.Tensor`` (CPU ou GPU) em ``minitorch.Tensor``. |
| [`export_state_dict_to_torch`](#export_state_dict_to_torch) | função | Exporta ``module.state_dict()`` do MiniTorch para um dicionário de ``torch.Tensor``. |
| [`load_torch_state_dict`](#load_torch_state_dict) | função | Importa um ``state_dict`` do PyTorch diretamente em um ``minitorch.nn.Module``. |
| [`verify_forward_backward_parity`](#verify_forward_backward_parity) | função | Compara saída forward e gradientes backward entre MiniTorch e PyTorch como oráculo. |
| [`save_torch_checkpoint`](#save_torch_checkpoint) | função | Salva o ``state_dict`` do MiniTorch em formato ``.pt`` compatível com PyTorch. |
| [`load_torch_checkpoint`](#load_torch_checkpoint) | função | Carrega um checkpoint ``.pt`` do PyTorch com ``weights_only=True`` por segurança. |

## Detalhes

### to_torch_tensor

```python
to_torch_tensor(t: Union[Tensor, np.ndarray], *, device: Optional[str] = None, requires_grad: Optional[bool] = None, torch_module: Any = None) -> Any
```

Converte ``minitorch.Tensor`` (ou ``ndarray``) em ``torch.Tensor`` preservando dtype.

### from_torch_tensor

```python
from_torch_tensor(t: Any, *, requires_grad: Optional[bool] = None) -> Tensor
```

Converte um ``torch.Tensor`` (CPU ou GPU) em ``minitorch.Tensor``.

### export_state_dict_to_torch

```python
export_state_dict_to_torch(module: Module, *, device: Optional[str] = None, torch_module: Any = None) -> Dict[str, Any]
```

Exporta ``module.state_dict()`` do MiniTorch para um dicionário de ``torch.Tensor``.

### load_torch_state_dict

```python
load_torch_state_dict(module: Module, torch_state: Mapping[str, Any], *, strict: bool = True) -> Any
```

Importa um ``state_dict`` do PyTorch diretamente em um ``minitorch.nn.Module``.

### verify_forward_backward_parity

```python
verify_forward_backward_parity(mt_fn: Callable[..., Tensor], torch_fn: Callable[..., Any], inputs: Sequence[np.ndarray], *, atol: float = 1e-05, rtol: float = 0.0001, torch_module: Any = ...)
```

Compara saída forward e gradientes backward entre MiniTorch e PyTorch como oráculo.

### save_torch_checkpoint

```python
save_torch_checkpoint(module: Module, path: Union[str, Path], *, torch_module: Any = None) -> Path
```

Salva o ``state_dict`` do MiniTorch em formato ``.pt`` compatível com PyTorch.

### load_torch_checkpoint

```python
load_torch_checkpoint(module: Module, path: Union[str, Path], *, strict: bool = True, torch_module: Any = None) -> Any
```

Carrega um checkpoint ``.pt`` do PyTorch com ``weights_only=True`` por segurança.
