# Guia 4 — Sequências, atenção e texto

RNNs, atenção, Transformer e um mini-GPT de caracteres.

## 1. Redes recorrentes

```python
import numpy as np
import minitorch as mt
from minitorch import nn

x = mt.Tensor(np.random.default_rng(0).standard_normal((4, 10, 3)))  # (N, T, D)
lstm = nn.LSTM(3, 16, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
out, (h_n, c_n) = lstm(x)
print(out.shape, h_n.shape)  # (4, 10, 32) e (2 camadas · 2 direções, 4, 16)
```

As células (`RNNCell`, `LSTMCell`, `GRUCell`) são composições de `matmul`,
`sigmoid` e `tanh`; o laço no tempo é Python puro e a **retropropagação no
tempo** sai de graça do grafo define-by-run. Os estados seguem o PyTorch:
`(num_layers · direções, N, H)`.

## 2. Atenção

`softmax(Q·Kᵀ/√d + máscara)·V`:

```python
from minitorch import functional as F

q = k = v = mt.Tensor(np.random.default_rng(1).standard_normal((2, 5, 8)))
causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # posição t vê só ≤ t
mha = nn.MultiheadAttention(8, num_heads=2, batch_first=True)
saida, pesos = mha(q, k, v, key_padding_mask=np.array([[False] * 4 + [True]] * 2))
print(causal.shape, saida.shape, pesos.shape)  # pesos médios entre as cabeças: (2, 5, 5)
```

Convenções de máscara (as mesmas do PyTorch): em
`F.scaled_dot_product_attention`, booleano **True = participa**; em
`nn.MultiheadAttention`, booleano **True = bloqueado** (e `key_padding_mask`
True = padding). Máscaras float são somadas aos scores.

## 3. Transformer

```python
modelo = nn.Transformer(
    d_model=16,
    nhead=2,
    num_encoder_layers=1,
    num_decoder_layers=1,
    dim_feedforward=32,
    dropout=0.0,
    batch_first=True,
)
src = mt.Tensor(np.zeros((2, 7, 16)))
tgt = mt.Tensor(np.zeros((2, 5, 16)))
mascara = nn.Transformer.generate_square_subsequent_mask(5)  # aditiva: -inf acima da diagonal
print(modelo(src, tgt, tgt_mask=mascara).shape)  # (2, 5, 16)
```

Há também `TransformerEncoderLayer`/`Encoder`, `TransformerDecoderLayer`/`Decoder`
(pós-norm ou pré-norm, ReLU ou GELU) e `PositionalEncoding` senoidal.

## 4. Tokenização

```python
from minitorch import text

corpus = "o rato roeu a roupa do rei de roma " * 10
chars = text.CharTokenizer.fit(corpus)
bpe = text.BPETokenizer.train(corpus, vocab_size=40)  # funde os pares mais frequentes
print(chars.vocab_size, bpe.vocab_size, bpe.tokenize("o rato roeu")[:6])
print(bpe.decode(bpe.encode("o rato roeu")))
```

## 5. Um mini-GPT

```python
from minitorch import data, models, optim

ds = text.make_lm_dataset(chars.encode(corpus), block_size=16)  # Y = X deslocado
gpt = models.GPT(
    chars.vocab_size, block_size=16, d_model=32, n_heads=2, n_layers=1, rng=np.random.default_rng(0)
)
opt = optim.AdamW(gpt.parameters(), lr=1e-2)
for xb, yb in data.DataLoader(ds, batch_size=32, shuffle=True, seed=0):
    opt.zero_grad()
    perda = gpt.loss(xb, yb)
    perda.backward()
    opt.step()
print("perda:", round(perda.item(), 2))
amostra = gpt.generate(
    chars.encode("o rato"), 20, temperature=0.8, top_k=5, rng=np.random.default_rng(1)
)
print(chars.decode(amostra[0]))
```

`GPT` = embeddings de tokens e posições → blocos Transformer pré-norm com
atenção **causal** → LayerNorm → projeção no vocabulário. `generate` amostra
token a token com `temperature`, `top_k` e `top_p` (*nucleus*);
`temperature=0` é greedy.

Para treinar num arquivo de texto seu (e salvar modelo + tokenizador):

```bash
python -m minitorch train-lm --text meu_texto.txt --steps 2000 --prompt "Era uma vez" --save gpt.npz
```
