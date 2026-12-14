# Convenções de subgradiente

O MiniTorch implementa backward em NumPy e precisa escolher uma convenção nos pontos em que a derivada clássica não existe. Essas escolhas fazem parte do contrato numérico e são protegidas por `tests/test_subgradients.py`.

| Operação | Ponto não diferenciável | Gradiente adotado |
|---|---|---|
| `relu(x)` | `x = 0` | `0` |
| `abs(x)` | `x = 0` | `0` |
| `clamp(x, lo, hi)` | `x = lo` ou `x = hi` | passa o gradiente nas bordas; fora do intervalo, `0` |
| `max(x, axis=...)` | empate entre máximos | divide igualmente entre todos os máximos |
| `min(x, axis=...)` | empate entre mínimos | divide igualmente entre todos os mínimos |
| `maximum(a, b)` | `a = b` elemento a elemento | divide `0.5` para cada operando |
| `minimum(a, b)` | `a = b` elemento a elemento | divide `0.5` para cada operando |

## Consequências

- `gradcheck` por diferenças finitas não deve avaliar exatamente os pontos de quina para decidir se o subgradiente escolhido é válido. Nesses pontos, os testes verificam diretamente a convenção documentada.
- Fora dos pontos de quina, os gradientes são verificados pelos testes numéricos e gradchecks existentes.
- `max`/`min` reduzem ao longo dos eixos e dividem empates; isso difere de APIs que escolhem um único índice.
- `clamp` inclui as duas fronteiras no conjunto de gradiente unitário (`lo <= x <= hi`).

Não se promete que essas convenções coincidam com todos os frameworks externos; elas são o contrato explícito do MiniTorch 5.x.
