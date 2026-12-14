# 18. Benchmarking, profiling e otimização guiada por evidência

Este guia operacionaliza a fase M3. O MiniTorch é educacional e NumPy-first; portanto, otimizações devem preservar clareza didática e semântica numérica. A primeira pergunta não é “qual função parece lenta?”, mas “qual cenário reproduzível mede o custo percebido?”.

## 1. Smoke test não é benchmark científico

O modo `--smoke` do harness executa aquecimento e poucas amostras no processo atual. Ele confirma que os cenários são executáveis e produz uma referência exploratória. Não controla frequência e temperatura da CPU, carga do sistema, threads de BLAS ou variação entre processos. O pico do `tracemalloc` representa alocações Python rastreadas, não toda a memória nativa de NumPy/BLAS.

A coleta 5.1.0 de 26/11/2026 está em [`benchmarks/baseline-5.1.0-smoke-2026-11-26.json`](../benchmarks/baseline-5.1.0-smoke-2026-11-26.json). Ela foi executada em Python 3.13.5 e NumPy 2.3.5. É um ponto de partida, não uma comparação de performance com 5.0.0 ou com outro framework.

## 2. Executar o smoke baseline

```bash
python tools/bench_pyperf.py --smoke --output docs/benchmarks/meu-smoke.json
```

O JSON guarda versão do MiniTorch, Python, implementação, NumPy, plataforma, arquitetura, número de CPUs, dtype e informação disponível sobre BLAS. Cada caso registra amostras, mediana, mínimo, máximo e pico Python observado.

## 3. Executar medição rigorosa

Instale o extra de desenvolvimento e rode o runner pyperf:

```bash
python -m pip install -e '.[dev]'
python tools/bench_pyperf.py --rigorous --output pyperf-results.json
```

O workflow manual `Benchmarks` executa o mesmo tipo de coleta em runner GitHub e publica o JSON como artefato. Uma execução local e uma remota não devem ser comparadas sem conferir os metadados de hardware e software.

## 4. Casos medidos

O harness atual inclui:

- matmul forward/backward 128×128;
- conv2d forward/backward com batch 4, 8 canais de entrada, 16 de saída e kernel 3×3;
- max-pooling forward/backward;
- atenção escalada causal forward/backward;
- cross-entropy forward/backward;
- softmax forward;
- um passo de treinamento de MLP com Adam.

Esses cenários são sentinelas para hotspots representativos; não equivalem a um benchmark abrangente de todos os módulos.

## 5. Antes de otimizar

1. Defina a operação, shapes, dtype, parâmetros, seed e ambiente.
2. Colete uma distribuição de tempos em runner controlado, não apenas uma mediana isolada.
3. Use profiler para localizar o custo dentro do cenário; não extrapole um caso pequeno para todo o projeto.
4. Identifique se o custo está em Python, NumPy, alocação, cópia, BLAS ou construção do grafo.
5. Formule uma hipótese de otimização e o risco numérico.
6. Mantenha uma implementação de referência ou um teste de equivalência.

## 6. Depois de otimizar

A mudança só é aceita quando: a suíte funcional e os gradchecks afetados passam; há ganho repetível acima do ruído do runner; o pico de memória foi medido com uma ferramenta adequada ao tipo de alocação; a API e a documentação continuam verdadeiras; e o benchmark antes/depois, com metadados, está preservado.

Não crie limites absolutos de milissegundos universais no CI. Hardware hospedado varia. Um gate de desempenho só deve comparar runners equivalentes e ser resistente a ruído.

## 7. Decisões atuais

Nenhum kernel foi otimizado especulativamente no roadmap 5.1.0. A medição smoke de 26/11/2026 melhora a observabilidade local; o marco M3-01 rigoroso continua dependente da instalação/execução de pyperf. A fase M3 não deve ser marcada como concluída antes da comparação controlada.

## 8. Conferir os cenários do harness

O código abaixo lista os nomes dos cenários sem executar uma medição longa:

```python
from tools.bench_pyperf import _cases

cases = _cases()
assert "matmul.forward_backward.128x128" in cases
assert "training.mlp.forward_backward_adam.b64" in cases
print(f"{len(cases)} cenários configurados")
```
