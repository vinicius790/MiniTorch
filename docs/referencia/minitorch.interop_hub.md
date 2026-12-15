# `minitorch.interop_hub` — Orquestrador TriadSession e tradutor estendido para PyTorch

Hub unificado da tríade NumPy ↔ Pandas ↔ PyTorch e tradutor estendido de arquiteturas.

| Nome | Tipo | Descrição |
|---|---|---|
| [`ecosystem_capabilities`](#ecosystem_capabilities) | função | Sonda pacotes opcionais e aceleradores disponíveis no ecossistema MiniTorch. |
| [`predictions_to_dataframe`](#predictions_to_dataframe) | função | Converte logits ou probabilidades em um ``DataFrame`` analítico completo. |
| [`convert_extended_module_to_torch`](#convert_extended_module_to_torch) | função | Converte arquiteturas padrão e avançadas do MiniTorch em ``torch.nn.Module``. |
| [`export_rl_policy_to_torch`](#export_rl_policy_to_torch) | função | Extrai a rede de política/ator/Q de um agente RL e traduz para PyTorch. |
| [`TriadSession`](#triadsession) | classe | Orquestrador unificado de fluxos NumPy ↔ Pandas ↔ PyTorch no MiniTorch. |

## Detalhes

### ecosystem_capabilities

```python
ecosystem_capabilities() -> Dict[str, Any]
```

Sonda pacotes opcionais e aceleradores disponíveis no ecossistema MiniTorch.

### predictions_to_dataframe

```python
predictions_to_dataframe(logits_or_probs: Any, *, targets: Optional[Any] = None, conformal: Optional[Any] = None, scaler: Optional[Any] = None, class_names: Optional[Sequence[str]] ...)
```

Converte logits ou probabilidades em um ``DataFrame`` analítico completo.

### convert_extended_module_to_torch

```python
convert_extended_module_to_torch(module: Module, *, device: Optional[str] = None, merge_peft: bool = True, torch_module: Any = None) -> Any
```

Converte arquiteturas padrão e avançadas do MiniTorch em ``torch.nn.Module``.

### export_rl_policy_to_torch

```python
export_rl_policy_to_torch(agent_or_module: Any, *, device: Optional[str] = None, torch_module: Any = None) -> Any
```

Extrai a rede de política/ator/Q de um agente RL e traduz para PyTorch.

### TriadSession

```python
TriadSession(name: str = 'triad-session', *, dtype: Optional[Any] = None, device: str = 'cpu', seed: Optional[int] = None, pandas_module: Any = None, torch_module: Any =...)
```

Orquestrador unificado de fluxos NumPy ↔ Pandas ↔ PyTorch no MiniTorch.
