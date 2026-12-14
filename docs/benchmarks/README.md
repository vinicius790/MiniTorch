# Benchmarks MiniTorch

## Baselines exploratórios

`baseline-5.0.0-smoke.json` (linha 5.0.0) e `baseline-5.1.0-smoke-2026-11-26.json` (linha 5.1.0) são medições rápidas nesta máquina (Python 3.13.5, NumPy 2.3.5). Cada caso executou uma chamada de aquecimento e três amostras temporizadas; foi usado `time.perf_counter`. O arquivo contém metadados de ambiente, forma/dtype implícitos no nome de cada caso, amostras, mediana e pico capturado por `tracemalloc`.

**Não é benchmark científico nem comparação histórica**: não controla frequência/temperatura da CPU, BLAS threads, carga do sistema ou variação entre processos. `tracemalloc` não captura todas as alocações nativas do NumPy/BLAS. Não use esses números para afirmar uma melhoria de desempenho.

## Protocolo recomendado

Instale `.[dev]` e rode:

```bash
python tools/bench_pyperf.py --rigorous --output pyperf-results.json
```

O runner pyperf calibra e mede em subprocessos. Compare somente execuções com a mesma CPU, governor/frequência, sistema operacional, Python, NumPy, BLAS, dtype, formas e parâmetros do runner. Armazene os JSONs brutos; compare distribuições, não apenas uma mediana.

O workflow `Benchmarks` é manual e guarda o JSON como artifact. Otimizações de kernels devem incluir benchmark antes/depois e a suíte de correção correspondente. Nenhum kernel foi alterado apenas com base no smoke baseline desta versão.


## Corpus sintético de carga

O pacote complementar `benchmark_data/generated/` contém arrays `.npy` para
regressão tabular, previsão temporal multivariada e classificação visual
sintética. São exemplos de carga/estresse, não dados reais nem benchmark de
qualidade preditiva. Consulte [`../../benchmark_data/README.md`](../../benchmark_data/README.md).

Verifique a integridade antes de usar:

```bash
python tools/benchmark_corpus.py verify
python tools/benchmark_corpus.py info
python benchmarks/profile_corpus.py --dataset tabular_regression --prefetch 2 --limit-batches 64
```

O perfilador abre os arrays em modo memory-map e mede apenas a preparação de
mini-lotes pelo `DataLoader`. Salve o JSON resultante junto ao manifesto e aos
metadados da máquina. Não compare resultados de smoke entre máquinas diferentes.
