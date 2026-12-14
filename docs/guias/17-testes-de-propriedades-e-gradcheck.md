# 17. Testes de propriedades, invariantes e gradcheck

Este guia transforma a estratégia M2 do Plano Mestre em uma rotina de validação prática. O objetivo não é substituir os testes unitários ou os gradchecks existentes: é cobrir combinações de shapes, dtypes e valores que são difíceis de enumerar manualmente.

## 1. Três camadas de evidência

1. **Teste de exemplo:** fixa uma entrada e uma saída esperada. É ideal para regressões conhecidas e mensagens de erro.
2. **Teste de propriedade:** descreve uma relação que deve valer para muitas entradas, como `sum(x + c) = sum(x) + c * n`, quando as dimensões e o broadcasting são válidos.
3. **Gradcheck:** compara uma derivada calculada pelo autograd com uma aproximação numérica em um ponto diferenciável. Ele testa a regra de derivação, não todas as possíveis entradas da operação.

As três camadas são complementares. Uma propriedade algébrica pode detectar um erro de broadcasting sem provar que o backward está certo; um gradcheck pode validar o backward numérico em uma amostra sem cobrir todos os layouts.

## 2. Propriedades prioritárias para o MiniTorch

| Área | Invariante | Casos que merecem atenção |
|---|---|---|
| Shapes | A saída possui o shape definido pelo contrato da operação. | Dimensões unitárias, escalares, dimensões vazias quando suportadas e broadcasts incompatíveis. |
| Broadcasting | O resultado coincide com a operação NumPy equivalente dentro da tolerância. | Prefixos/sufixos, operandos com ranks diferentes e arrays não contíguos. |
| Reduções | `sum` e `mean` respeitam `axis`, `keepdims` e o dtype documentado. | Um eixo, tupla de eixos, eixo negativo, eixo inválido. |
| Gradientes | Diferenças finitas e derivadas analíticas concordam em pontos suaves. | Magnitudes pequenas/grandes, múltiplas entradas e gradiente acumulado. |
| Serialização | Salvar e carregar preserva pesos, shapes e dtypes aceitos. | Arquivo truncado, metadados ausentes, chaves inesperadas e incompatibilidade de modelo. |
| Reprodutibilidade | O mesmo seed e estado inicial reproduzem a mesma sequência documentada. | Sampler, transforms com RNG próprio e retomada em fronteira de época. |

## 3. Hypothesis é opcional

A dependência pertence ao extra de desenvolvimento (`pip install -e '.[dev]'`). O pacote de runtime continua dependendo apenas de NumPy. Estratégias devem gerar dados pequenos e válidos, limitar o número de exemplos no CI e registrar o seed/contraexemplo produzido quando uma propriedade falhar.

```python
try:
    from hypothesis import given, settings, strategies as st
except ImportError:
    print("Instale minitorch[dev] para executar propriedades geradas.")
else:
    @settings(max_examples=12, deadline=None, derandomize=True)
    @given(st.lists(st.floats(-10, 10, allow_nan=False, allow_infinity=False), min_size=1, max_size=12))
    def soma_preserva_o_tipo_de_shape(values):
        import numpy as np
        import minitorch as mt

        x = mt.Tensor(np.asarray(values, dtype=np.float64), requires_grad=True)
        result = x.sum()
        result.backward()
        assert result.shape == ()
        assert np.allclose(x.grad.data, np.ones_like(x.data))

    soma_preserva_o_tipo_de_shape()
```

### Regras para estratégias

- Gere primeiro casos pequenos; aumente as dimensões apenas quando o custo for previsível.
- Separe entradas válidas de entradas inválidas. A primeira família verifica resultados; a segunda verifica exceções específicas.
- Evite gerar NaN/infinito por padrão. Crie uma propriedade própria para esses valores quando fizerem parte do contrato.
- Não use tolerância ampla para fazer um teste passar. Registre `rtol`, `atol`, dtype e razão numérica para cada tolerância.
- Em propriedades de gradiente, evite pontos não diferenciáveis. Para ReLU, `abs`, `max`, `min` e `clamp`, teste separadamente as convenções de subgradiente documentadas em `SUBGRADIENTS.md`.

## 4. Gradcheck numérico

Diferenças finitas são uma aproximação e dependem do passo `eps`, do dtype e da escala da entrada. Use float64 nos testes de referência sempre que possível. Compare a derivada analítica e a numérica com tolerância proporcional ao condicionamento da operação; não reutilize automaticamente uma única tolerância para todas as funções.

Checklist de uma operação nova:

1. Testar o forward com valores conhecidos e com uma referência NumPy quando aplicável.
2. Testar shape, dtype, broadcasting e erros de entrada.
3. Testar cada argumento diferenciável individualmente.
4. Testar gradiente acumulado quando uma entrada aparece mais de uma vez no grafo.
5. Testar gradientes com batch e redução diferentes.
6. Testar valores extremos sem produzir overflow silencioso.
7. Adicionar regressão determinística para todo contraexemplo encontrado pelo Hypothesis.

## 5. Execução reproduzível

A matriz do repositório está em `tools/test_matrix.py`. As partições isolam o custo dos grupos e dão uma falha mais fácil de diagnosticar:

```bash
python tools/test_matrix.py --no-coverage --group core-autograd
python tools/test_matrix.py --no-coverage --group training-data-optim
python tools/test_matrix.py --no-coverage --group specialized
```

Uma execução ignorada por falta do extra `dev` não é uma aprovação. O relatório deve registrar o nome do teste, a dependência ausente e o job que o executará com a dependência instalada.

## 6. Critério de aceitação M2

M2 só pode ser considerada concluída quando as propriedades previstas estiverem executadas com Hypothesis instalado, os seeds/contraexemplos forem reproduzíveis, os gradchecks tradicionais continuarem passando e as falhas/limites de domínio estiverem documentados. A existência de um teste opcional no repositório, isoladamente, não satisfaz esse critério.
