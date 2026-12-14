# Benchmarks e protocolos de medição

O MiniTorch separa três níveis de validação:

1. **Correção:** suíte determinística, gradchecks, testes de regressão e
   verificação do corpus sintético.
2. **Smoke/perfilagem local:** `python tools/bench_pyperf.py --smoke`, útil para
   detectar regressões grosseiras, mas não para publicar comparações.
3. **Medição rigorosa:** `python tools/bench_pyperf.py --rigorous --output
   pyperf-results.json`, com o extra `dev` instalado. Compare apenas execuções
   no mesmo hardware, sistema, Python, NumPy, BLAS, dtype, parâmetros e carga.

## Corpus de carga

O corpus grande é documentado em [`../benchmark_data/README.md`](../benchmark_data/README.md).
Valide o manifesto antes de medir:

```bash
python tools/benchmark_corpus.py verify
python tools/benchmark_corpus.py info
```

Os `.npy` são abertos por memory mapping e não devem ser copiados para o wheel
ou sdist. Eles permitem medir separadamente leitura, amostragem, transferência
para Tensor e passos de treino. Registre o manifesto, a versão do MiniTorch e os
metadados de hardware junto aos resultados.

## Boas práticas

- Fixe seeds, mas registre também versões e hashes dos artefatos.
- Faça aquecimento antes de medir e repita em processos independentes.
- Não interprete `tracemalloc` como memória total do NumPy/BLAS.
- Registre CPU, threads BLAS, frequência, SO, Python e NumPy.
- Não misture medições de smoke com resultados `pyperf`.
- Não ajuste kernels sem um teste de correção e uma medição antes/depois.
