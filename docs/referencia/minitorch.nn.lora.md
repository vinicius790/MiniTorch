# `minitorch.nn.lora` — LoRA

LoRA — adaptação de baixo posto (Hu et al., 2021).

| Nome | Tipo | Descrição |
|---|---|---|
| [`LoRALinear`](#loralinear) | classe | Envolve uma ``Linear`` congelada com um adaptador de posto ``r``. |
| [`apply_lora`](#apply_lora) | função | Troca cada ``Linear`` cujo nome casa com ``target_modules`` por ``LoRALinear``. |
| [`mark_only_lora_as_trainable`](#mark_only_lora_as_trainable) | função | Deixa treináveis só ``lora_A``/``lora_B`` (``bias="all"`` libera todos os bias). |
| [`lora_state_dict`](#lora_state_dict) | função | Só os pesos dos adaptadores (para salvar/compartilhar o ajuste fino). |
| [`merge_lora`](#merge_lora) | função | Mescla todos os adaptadores do modelo; devolve quantos foram mesclados. |
| [`unmerge_lora`](#unmerge_lora) | função | Desfaz ``merge_lora`` em todos os adaptadores; devolve quantos. |

## Detalhes

### LoRALinear

```python
LoRALinear(base: 'Linear', r: 'int' = 8, alpha: 'float' = 16.0, dropout: 'float' = 0.0, rng: 'Optional[np.random.Generator]' = None) -> 'None'
```

Envolve uma ``Linear`` congelada com um adaptador de posto ``r``.

### apply_lora

```python
apply_lora(model: 'Module', target_modules: 'Sequence[str]' = ('q_proj', 'v_proj'), r: 'int' = 8, alpha: 'float' = 16.0, dropout: 'float' = 0.0, rng: 'Optional[np.rand...)
```

Troca cada ``Linear`` cujo nome casa com ``target_modules`` por ``LoRALinear``.

### mark_only_lora_as_trainable

```python
mark_only_lora_as_trainable(model: 'Module', bias: 'str' = 'none') -> 'None'
```

Deixa treináveis só ``lora_A``/``lora_B`` (``bias="all"`` libera todos os bias).

### lora_state_dict

```python
lora_state_dict(model: 'Module') -> 'Dict[str, np.ndarray]'
```

Só os pesos dos adaptadores (para salvar/compartilhar o ajuste fino).

### merge_lora

```python
merge_lora(model: 'Module') -> 'int'
```

Mescla todos os adaptadores do modelo; devolve quantos foram mesclados.

### unmerge_lora

```python
unmerge_lora(model: 'Module') -> 'int'
```

Desfaz ``merge_lora`` em todos os adaptadores; devolve quantos.
