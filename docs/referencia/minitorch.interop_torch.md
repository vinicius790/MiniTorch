# `minitorch.interop_torch` — Interoperabilidade opcional e paridade com PyTorch

Interoperabilidade avançada com PyTorch: tensores, tradutor de arquiteturas e paridade.

| Nome | Tipo | Descrição |
|---|---|---|
| [`to_torch_tensor`](#to_torch_tensor) | função | Converte ``minitorch.Tensor`` (ou ``ndarray``) em ``torch.Tensor``. |
| [`from_torch_tensor`](#from_torch_tensor) | função | Converte um ``torch.Tensor`` (CPU, CUDA ou MPS) em ``minitorch.Tensor``. |
| [`export_state_dict_to_torch`](#export_state_dict_to_torch) | função | Exporta ``module.state_dict()`` do MiniTorch para um dicionário de ``torch.Tensor``. |
| [`load_torch_state_dict`](#load_torch_state_dict) | função | Importa um ``state_dict`` do PyTorch diretamente em um ``minitorch.nn.Module``. |
| [`convert_module_to_torch`](#convert_module_to_torch) | função | Converte recursivamente um ``minitorch.nn.Module`` em ``torch.nn.Module``. |
| [`convert_module_from_torch`](#convert_module_from_torch) | função | Converte recursivamente um ``torch.nn.Module`` em ``minitorch.nn.Module``. |
| [`verify_forward_backward_parity`](#verify_forward_backward_parity) | função | Compara saída forward e gradientes backward entre MiniTorch e PyTorch como oráculo. |
| [`verify_module_parity`](#verify_module_parity) | função | Verifica paridade forward e backward de saída, entradas e todos os parâmetros nomeados. |
| [`verify_optimizer_step_parity`](#verify_optimizer_step_parity) | função | Executa ``K`` passos idênticos em ambos os otimizadores e compara as trajetórias. |
| [`save_torch_checkpoint`](#save_torch_checkpoint) | função | Salva o ``state_dict`` do MiniTorch em formato ``.pt`` compatível com PyTorch. |
| [`load_torch_checkpoint`](#load_torch_checkpoint) | função | Carrega um checkpoint ``.pt`` do PyTorch com ``weights_only=True`` por segurança. |
| [`export_torchscript`](#export_torchscript) | função | Converte ``mt_module`` para PyTorch, faz trace TorchScript e salva em ``path``. |
| [`export_onnx_via_torch`](#export_onnx_via_torch) | função | Converte ``mt_module`` para PyTorch e exporta o grafo para ONNX em ``path``. |
| [`benchmark_vs_pytorch`](#benchmark_vs_pytorch) | função | Mede latência forward do MiniTorch vs PyTorch equivalente e valida concordância. |

## Detalhes

### to_torch_tensor

```python
to_torch_tensor(t: Union[Tensor, np.ndarray, Any], *, device: Optional[str] = None, dtype: Any = None, requires_grad: Optional[bool] = None, torch_module: Any = None) -> Any
```

Converte ``minitorch.Tensor`` (ou ``ndarray``) em ``torch.Tensor``.

### from_torch_tensor

```python
from_torch_tensor(t: Any, *, requires_grad: Optional[bool] = None) -> Tensor
```

Converte um ``torch.Tensor`` (CPU, CUDA ou MPS) em ``minitorch.Tensor``.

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

### convert_module_to_torch

```python
convert_module_to_torch(module: Module, *, device: Optional[str] = None, merge_peft: bool = True, torch_module: Any = None) -> Any
```

Converte recursivamente um ``minitorch.nn.Module`` em ``torch.nn.Module``.

### convert_module_from_torch

```python
convert_module_from_torch(torch_module: Any) -> Module
```

Converte recursivamente um ``torch.nn.Module`` em ``minitorch.nn.Module``.

### verify_forward_backward_parity

```python
verify_forward_backward_parity(mt_fn: Callable[..., Tensor], torch_fn: Callable[..., Any], inputs: Sequence[np.ndarray], *, atol: float = 1e-05, rtol: float = 0.0001, torch_module: Any = ...)
```

Compara saída forward e gradientes backward entre MiniTorch e PyTorch como oráculo.

### verify_module_parity

```python
verify_module_parity(mt_module: Module, torch_module: Any, inputs: Union[np.ndarray, Tensor, Sequence[Any]], *, sync_weights: bool = True, atol: float = 1e-05, rtol: float = 0.0...)
```

Verifica paridade forward e backward de saída, entradas e todos os parâmetros nomeados.

### verify_optimizer_step_parity

```python
verify_optimizer_step_parity(mt_opt_factory: Callable[[List[Parameter]], Any], torch_opt_factory: Callable[[List[Any]], Any], initial_params: Sequence[Union[np.ndarray, Tensor]], grad_s...)
```

Executa ``K`` passos idênticos em ambos os otimizadores e compara as trajetórias.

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

### export_torchscript

```python
export_torchscript(mt_module: Module, example_input: Any, path: Union[str, Path], *, torch_module: Any = None) -> Path
```

Converte ``mt_module`` para PyTorch, faz trace TorchScript e salva em ``path``.

### export_onnx_via_torch

```python
export_onnx_via_torch(mt_module: Module, example_input: Any, path: Union[str, Path], *, opset_version: int = 17, input_names: Sequence[str] = ('input',), output_names: Sequence[s...)
```

Converte ``mt_module`` para PyTorch e exporta o grafo para ONNX em ``path``.

### benchmark_vs_pytorch

```python
benchmark_vs_pytorch(mt_module: Module, inputs: Union[np.ndarray, Tensor, Sequence[Any]], *, repeats: int = 10, warmup: int = 2, device: str = 'cpu', torch_module: Any = None) -...)
```

Mede latência forward do MiniTorch vs PyTorch equivalente e valida concordância.
