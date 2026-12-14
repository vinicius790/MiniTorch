# Guia 8 — Blocos de LLMs modernos

O `models.GPT` segue o GPT-2 (LayerNorm, posições aprendidas, FFN com GELU). Os
LLMs atuais trocam essas peças por **RMSNorm**, **RoPE**, **SwiGLU** e atenção com
**grupos de K/V**, e geram texto com **KV-cache**. Todas estão em `minitorch.nn`.

## 1. RMSNorm

Normaliza pela raiz da média dos quadrados, sem centralizar nem bias:

```python
import numpy as np
import minitorch as mt
from minitorch import nn

x = mt.Tensor(np.random.default_rng(0).normal(size=(2, 8)))
y = nn.RMSNorm(8)(x)
print(np.sqrt((y.data**2).mean(-1)).round(4))  # ≈ 1 em cada linha
```

## 2. RoPE: posição por rotação

Cada par de dimensões de Q/K é girado por um ângulo proporcional à posição. O
produto escalar passa a depender só da **distância** entre as posições:

```python
rope = nn.RotaryEmbedding(8)
q = mt.Tensor(np.random.default_rng(1).normal(size=(1, 8)))
k = mt.Tensor(np.random.default_rng(2).normal(size=(1, 8)))
escore = lambda m, n: (rope(q, offset=m).data @ rope(k, offset=n).data.T).item()
print(round(escore(5, 2), 6), "==", round(escore(13, 10), 6))
```

## 3. SwiGLU e atenção com grupos de K/V

```python
ffn = nn.SwiGLU(16)  # W₂(SiLU(W₁x) ⊙ W₃x)
attn = nn.GroupedQueryAttention(16, n_heads=4, n_kv_heads=2)  # 2 grupos de K/V
h = mt.Tensor(np.random.default_rng(3).normal(size=(2, 5, 16)))
print(ffn(h).shape, attn(h).shape, "| K/V:", attn.k_proj.out_features, "de", 16)
```

`n_kv_heads=1` é *multi-query attention*; `n_kv_heads=n_heads`, a atenção comum.

## 4. KV-cache

Na geração, as chaves/valores do prefixo não mudam. O cache guarda-os e cada
token novo custa O(T) em vez de O(T²) — com resultado idêntico:

```python
from minitorch.nn import KVCache

cache = KVCache()
passo_a_passo = [attn(h[:, :3], cache=cache).data]  # "prefill" de 3 tokens
for t in range(3, 5):
    passo_a_passo.append(attn(h[:, t : t + 1], cache=cache).data)
print(np.allclose(np.concatenate(passo_a_passo, 1), attn(h).data), cache)
```

## 5. TransformerLM

Junta tudo (pré-norm, pesos de entrada/saída compartilhados, geração com cache):

```python
from minitorch import models, optim

lm = models.TransformerLM(
    vocab_size=6,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    n_layers=2,
    max_seq_len=16,
    rng=np.random.default_rng(0),
)
seq = np.tile(np.arange(6), 5)
xb = np.stack([seq[i : i + 8] for i in range(20)])
yb = np.stack([seq[i + 1 : i + 9] for i in range(20)])
opt = optim.AdamW(lm.parameters(), lr=1e-2)
for _ in range(40):
    opt.zero_grad()
    perda = lm.loss(xb, yb)
    perda.backward()
    opt.step()
print("perda:", round(perda.item(), 4), "| gera:", lm.generate([0, 1], 8, top_k=1)[0])
```

## 6. LoRA: ajuste fino com poucos parâmetros

`apply_lora` congela o modelo e adiciona `ΔW = (α/r)·B·A` às camadas escolhidas.
`B` começa em zero (modelo inicial idêntico); `merge_lora` incorpora `ΔW` nos pesos:

```python
from minitorch.nn.lora import apply_lora, lora_state_dict, merge_lora

nomes = apply_lora(lm, target_modules=("q_proj", "v_proj"), r=4, alpha=8)
treinaveis = lm.num_parameters(trainable_only=True)
print(
    len(nomes), "camadas adaptadas;", treinaveis, "de", lm.num_parameters(), "parâmetros treináveis"
)
merge_lora(lm)
print(sorted(lora_state_dict(lm))[:2])
```

Exemplo completo: `examples/tiny_llm_lora.py`.
